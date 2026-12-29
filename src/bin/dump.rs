//! Print raw websocket messages, a few of each type: for looking at what a feed sends.
//!
//!     dump kalshi <host> <key file> <key id> <seconds> '<subscribe json>' ...
//!     dump plain <url> <seconds> '<subscribe json>' ...

use std::collections::HashMap;
use std::path::Path;
use std::time::Duration;

use anyhow::Result;
use chud_engine::kalshi;
use futures_util::{SinkExt, StreamExt};
use tokio_tungstenite::tungstenite::Message;

#[tokio::main]
async fn main() -> Result<()> {
    #[allow(deprecated)]
    rustls::crypto::ring::default_provider().install_default().ok();
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (mut ws, rest) = if a[0] == "kalshi" {
        (kalshi::connect(&a[1], &kalshi::Signer::load(Path::new(&a[2]), &a[3])?).await?, &a[4..])
    } else {
        (tokio_tungstenite::connect_async(a[1].as_str()).await?.0, &a[2..])
    };
    let seconds: f64 = rest[0].parse()?;
    for sub in &rest[1..] {
        ws.send(Message::Text(sub.clone().into())).await?;
    }
    let mut seen: HashMap<String, u32> = HashMap::new();
    let mut lat: HashMap<String, Vec<f64>> = HashMap::new();
    let end = tokio::time::Instant::now() + Duration::from_secs_f64(seconds);
    while let Ok(Some(m)) = tokio::time::timeout_at(end, ws.next()).await {
        let Message::Text(t) = m? else { continue };
        let now = chud_engine::clock::now_us();
        let v: serde_json::Value = serde_json::from_str(t.as_str())?;
        let kind = v["type"].as_str().or(v["channel"].as_str()).unwrap_or("?").to_string();
        // Our receipt time less every timestamp the message carries, ms.
        let m = &v["msg"];
        let mut stamps: Vec<(&str, i64)> = Vec::new();
        for (name, x) in [("engine ts_ms", &m["ts_ms"]), ("gateway sending_ts_ms", &v["sending_ts_ms"]), ("index source_ts_ms", &m["source_ts_ms"]), ("kalshi received_at", &m["received_at"])] {
            stamps.extend(x.as_i64().map(|t| (name, t * 1000)));
        }
        if let Some(raw) = m["data"].as_str().and_then(|d| serde_json::from_str::<serde_json::Value>(d).ok()) {
            stamps.extend(raw["time"].as_i64().map(|t| ("index time", t * 1000)));
        }
        stamps.extend(v["timestamp"].as_str().and_then(chud_engine::clock::parse_rfc3339).map(|t| ("message timestamp", t)));
        let newest = v["events"].as_array().into_iter().flatten().filter(|e| e["type"] != "snapshot").flat_map(|e| e["updates"].as_array().into_iter().flatten())
            .filter_map(|u| u["event_time"].as_str().and_then(chud_engine::clock::parse_rfc3339)).max();
        stamps.extend(newest.map(|t| ("newest event_time", t)));
        let product = v["events"][0]["product_id"].as_str().or(v["events"][0]["tickers"][0]["product_id"].as_str()).unwrap_or("");
        for (name, t) in stamps {
            lat.entry(format!("{kind} {product}: {name}")).or_default().push((now - t) as f64 / 1e3);
        }
        let n = seen.entry(kind).or_default();
        *n += 1;
        if *n <= 2 && std::env::var("QUIET").is_err() {
            println!("{}", &t.as_str()[..t.len().min(1500)]);
        }
    }
    eprintln!("{seen:?}");
    let mut keys: Vec<_> = lat.keys().cloned().collect();
    keys.sort();
    for k in keys {
        let v = lat.get_mut(&k).unwrap();
        v.sort_by(|a, b| a.total_cmp(b));
        let q = |p: f64| v[((v.len() - 1) as f64 * p) as usize];
        eprintln!("{k:<58} n={:<7} min {:8.1}  p50 {:8.1}  p90 {:8.1}  p99 {:8.1}  max {:8.1} ms", v.len(), v[0], q(0.5), q(0.9), q(0.99), v[v.len() - 1]);
    }
    Ok(())
}
