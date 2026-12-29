//! Kalshi's trade API: request signing, the REST calls the engine makes and the websocket connection.

use std::path::Path;

use anyhow::{anyhow, Context, Result};
use base64::Engine as _;
use ed25519_dalek::pkcs8::DecodePrivateKey;
use ed25519_dalek::{Signer as _, SigningKey};
use tokio::net::TcpStream;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream};

pub const API: &str = "/trade-api/v2";
pub const WS_PATH: &str = "/trade-api/ws/v2";

pub use crate::clock::now_us;

/// An API key: its ID and its Ed25519 private key.
pub struct Signer {
    id: String,
    key: SigningKey,
}

impl Signer {
    pub fn load(path: &Path, id: &str) -> Result<Signer> {
        let pem = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let key = SigningKey::from_pkcs8_pem(pem.trim()).map_err(|e| anyhow!("{}: not an Ed25519 PKCS#8 key: {e}", path.display()))?;
        Ok(Signer { id: id.to_string(), key })
    }

    /// The three authentication headers for `<METHOD> <path>`; the path includes `/trade-api/v2` and has no query.
    pub fn headers(&self, method: &str, path: &str) -> [(&'static str, String); 3] {
        let ts = (now_us() / 1000).to_string();
        let sig = self.key.sign(format!("{ts}{method}{path}").as_bytes());
        [("KALSHI-ACCESS-KEY", self.id.clone()), ("KALSHI-ACCESS-TIMESTAMP", ts), ("KALSHI-ACCESS-SIGNATURE", base64::engine::general_purpose::STANDARD.encode(sig.to_bytes()))]
    }
}

pub type Socket = WebSocketStream<MaybeTlsStream<TcpStream>>;

/// An authenticated websocket to `host`.
pub async fn connect(host: &str, signer: &Signer) -> Result<Socket> {
    let mut req = format!("wss://{host}{WS_PATH}").into_client_request()?;
    for (k, v) in signer.headers("GET", WS_PATH) {
        req.headers_mut().insert(k, v.parse()?);
    }
    let (ws, _) = tokio_tungstenite::connect_async(req).await.with_context(|| format!("connecting to {host}"))?;
    Ok(ws)
}
