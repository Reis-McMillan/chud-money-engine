//! The service's settings, read from a TOML file. See `deploy/engine.example.toml`.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::Deserialize;

#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// "paper": decide and log, send nothing. "live": send orders (also needs `--live` on the command line).
    pub mode: Mode,
    pub kalshi: Kalshi,
    #[serde(default)]
    pub coinbase: Coinbase,
    pub model: Model,
    pub policy: Policy,
    pub risk: Risk,
    #[serde(default)]
    pub paper: Paper,
    /// Where to record what the engine does. Left out: nothing is recorded.
    #[serde(default)]
    pub record: Option<Record>,
}

#[derive(Deserialize, Clone, Copy, Debug, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Paper,
    Live,
}

#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct Kalshi {
    pub key_file: PathBuf,
    pub key_id: String,
    #[serde(default = "series")]
    pub series: String,
    /// Market data: book, trades and the index.
    #[serde(default = "data_ws")]
    pub data_ws: String,
    /// Our own orders and fills.
    #[serde(default = "user_ws")]
    pub user_ws: String,
    #[serde(default = "write_url")]
    pub write_url: String,
    #[serde(default = "read_url")]
    pub read_url: String,
    /// "cfbenchmarks_value_5hz" (BRTI five times a second, what the model was trained on) or "cfbenchmarks_value" (once a second).
    #[serde(default = "index_channel")]
    pub index_channel: String,
}

#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct Coinbase {
    #[serde(default = "coinbase_ws")]
    pub ws: String,
    #[serde(default = "spot")]
    pub spot: String,
    #[serde(default = "perp")]
    pub perp: String,
}

impl Default for Coinbase {
    fn default() -> Self {
        Coinbase { ws: coinbase_ws(), spot: spot(), perp: perp() }
    }
}

#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct Model {
    /// Weights exported by `tools/export.py`.
    pub weights: PathBuf,
}

#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct Policy {
    /// Contracts per entry order.
    pub size: f64,
    /// Largest net position in contracts, yes minus no.
    pub max_position: f64,
    /// Which fill horizon counts: an index into the weights' `fill_ms`. The model of 1 Jan has 250, 500, 750 and
    /// 1000 ms, and the default is its 500 ms. (The model of 30 Dec had 100, 300, 1000, 3000 and 10000 ms.)
    #[serde(default = "one")]
    pub fill: usize,
    /// Which value an entry is judged on and which an exit: an index into the weights' marks. The model of 1 Jan has
    /// 1s, 2s, 3s, 4s, 5s and exit5, and the default entry is on exit5. (The model of 30 Dec had 1s, 3s, 5s, 10s, out5, exit5.)
    #[serde(default = "five_marks")]
    pub entry_mark: usize,
    #[serde(default)]
    pub exit_mark: usize,
    /// An order stays at its price until another price is better by this share of the gain.
    #[serde(default = "margin")]
    pub margin: f32,
    /// Gain, in cents, an entry must reach to be sent; it then stays while its gain is above zero. The replays' `place 0.5` is 0.05.
    #[serde(default)]
    pub place: f32,
    /// Yes mid, in cents, outside which no entry rests: `[10.0, 90.0]`. Exits and forced sales are not held to it.
    #[serde(default)]
    pub band: Option<[f64; 2]>,
    /// The round trip the model is told about, ms. The release of 28 Dec was trained on 10 to 110, the models of 30 Dec and 1 Jan on 1 to 20.
    pub delay_ms: f32,
    /// No quoting this soon after the open or this close to the close.
    #[serde(default = "thirty")]
    pub skip_first_s: f64,
    #[serde(default = "ten")]
    pub skip_last_s: f64,
    /// Contracts held this long are sold into the book. 0: never.
    pub max_hold_s: f64,
    /// How far through the best price the forced sale may reach, in ticks. 0: as far as it takes.
    #[serde(default = "five")]
    pub flatten_ticks: i32,
}

/// How paper trading stands in for the exchange.
#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct Paper {
    /// A paper order or cancel takes effect this long after the exchange's time of the event that caused it:
    /// the replay's data delay plus order delay.
    #[serde(default = "sixty")]
    pub round_trip_ms: f64,
}

impl Default for Paper {
    fn default() -> Self {
        Paper { round_trip_ms: sixty() }
    }
}

/// The SQLite record of the engine's log lines (`record.rs`). It is never a reason for the engine to stop.
#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct Record {
    /// The database file; made if missing. Under the systemd unit only `/var/lib/chud-engine` is writable.
    pub db: PathBuf,
    /// Recording pauses while the database's disk has less than this free.
    #[serde(default = "min_free_mb")]
    pub min_free_mb: u64,
}

#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct Risk {
    /// Stop quoting once balance plus position value has fallen this far below where the service started.
    pub max_loss_usd: f64,
    /// Stop quoting below this balance.
    pub min_balance_usd: f64,
    /// Entry orders sent per market before quoting stops for that market. 0: no limit.
    pub max_orders_per_market: u32,
    /// Stop quoting when the index is older than this.
    #[serde(default = "stale")]
    pub index_stale_ms: i64,
    /// Quote only while Coinbase's spot quote is fresh.
    #[serde(default = "yes")]
    pub require_coinbase: bool,
    /// Send no new order on news older than this.
    #[serde(default = "lag")]
    pub max_lag_ms: i64,
    /// Our share of Kalshi's write budget, tokens per second and bucket size. A create costs 10, a cancel 2.
    pub write_tokens_per_s: f64,
    pub write_bucket: f64,
}

fn series() -> String { "KXBTC15M".into() }
fn data_ws() -> String { "external-api-ws.kalshi.com".into() }
fn user_ws() -> String { "user-ws.kalshi.com".into() }
fn write_url() -> String { "https://external-api.kalshi.com".into() }
fn read_url() -> String { "https://external-api-read.kalshi.com".into() }
fn index_channel() -> String { "cfbenchmarks_value_5hz".into() }
fn coinbase_ws() -> String { "wss://advanced-trade-ws.coinbase.com".into() }
fn spot() -> String { "BTC-USD".into() }
fn perp() -> String { "BIP-20DEC30-CDE".into() }
fn one() -> usize { 1 }
fn five_marks() -> usize { 5 }
fn ten() -> f64 { 10.0 }
fn five() -> i32 { 5 }
fn margin() -> f32 { 0.2 }
fn thirty() -> f64 { 30.0 }
fn sixty() -> f64 { 60.0 }
fn stale() -> i64 { 3000 }
fn yes() -> bool { true }
fn lag() -> i64 { 50 }
fn min_free_mb() -> u64 { 1024 }

impl Config {
    pub fn read(path: &Path) -> Result<Config> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))
    }
}
