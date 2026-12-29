//! Everything that arrives from outside, parsed into `Msg` and handed to the engine's thread in order of
//! arrival: Kalshi's book, trades and index, our own orders and fills, and Coinbase's quotes.
//!
//! Each connection is a task that reconnects for ever. A gap in a feed's sequence numbers means a message was
//! lost, and is treated as a disconnect: the book is only right again after a new snapshot.

use std::collections::HashMap;
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, bail, Result};
use futures_util::{SinkExt, StreamExt};
use serde_json::{json, Value};
use tokio::sync::watch;
use tokio_tungstenite::tungstenite::Message;

use crate::book::SpotBook;
use crate::clock::{now_us, parse_rfc3339};
use crate::config::Config;
use crate::kalshi::{self, Signer};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Feed {
    KalshiData,
    KalshiUser,
    Coinbase,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Product {
    Spot,
    Perp,
}

/// A market of the series, from the REST listing.
#[derive(Debug, Clone, PartialEq)]
pub struct MarketInfo {
    pub ticker: String,
    pub open_us: i64,
    pub close_us: i64,
    pub strike: f64,
    pub exchange_index: i64,
}

/// One of our orders as the exchange reports it.
#[derive(Debug, Clone)]
pub struct OrderUpdate {
    pub ticker: String,
    pub order_id: String,
    pub client_order_id: String,
    /// "resting", "canceled" or "executed".
    pub status: String,
    /// 0.01 contract.
    pub remaining: i64,
}

#[derive(Debug, Clone)]
pub struct FillMsg {
    pub ticker: String,
    pub trade_id: String,
    pub order_id: String,
    pub client_order_id: String,
    /// Did we buy yes (a `bid`); otherwise we sold yes, which is buying no.
    pub bought_yes: bool,
    /// The yes price, $0.001.
    pub yes_price: i32,
    /// 0.01 contract.
    pub size: i64,
    pub taker: bool,
    pub ts: i64,
    pub fee_usd: f64,
}

/// What came of an order request. `http` is 0 if no response came.
#[derive(Debug, Clone)]
pub struct Reply {
    pub ticker: String,
    pub client_order_id: String,
    pub http: u16,
    pub order_id: String,
    /// 0.01 contract: filled at once and left resting, for a create.
    pub filled: i64,
    pub remaining: i64,
    pub error: String,
    /// When the request was sent and when the exchange's engine handled it, µs.
    pub sent: i64,
    pub engine_ts: i64,
}

#[derive(Debug)]
pub enum Msg {
    Snapshot { ticker: String, ts: i64, recv: i64, yes: Vec<(i32, i64)>, no: Vec<(i32, i64)> },
    Delta { ticker: String, ts: i64, recv: i64, side: usize, price: i32, delta: i64, client_order_id: Option<String> },
    Trade { ticker: String, ts: i64, size: i64, taker_yes: bool, yes_price: i32 },
    Index { recv: i64, ts: i64, value: f64 },
    Quote { product: Product, recv: i64, ts: i64, bid: f64, ask: f64, bid_size: f64, ask_size: f64, depth: Option<[f64; 4]> },
    Order(OrderUpdate),
    Fill(FillMsg),
    Created(Reply),
    Cancelled(Reply),
    Decreased(Reply),
    /// The open markets of the series, and (once, at the start and after a reconnect) our resting orders in them.
    Markets(Vec<MarketInfo>),
    Resting(Vec<OrderUpdate>),
    /// Net yes position per market, 0.01 contract.
    Positions(Vec<(String, i64)>),
    /// `shard_usd`: the cash on the exchange shard asked about, which is what orders there can spend.
    Balance { cash_usd: f64, positions_usd: f64, shard_usd: Option<f64> },
    /// A request that failed and has nothing to report.
    Failed,
    Up(Feed),
    Down(Feed),
    Stop,
}

/// "0.5100" dollars as $0.001; "40.20" contracts as 0.01 contract.
fn fixed(v: &Value, scale: f64) -> Option<i64> {
    Some((v.as_str()?.parse::<f64>().ok()? * scale).round() as i64)
}

fn levels(v: &Value) -> Vec<(i32, i64)> {
    v.as_array().map(|a| a.iter().filter_map(|l| Some((fixed(&l[0], 1000.0)? as i32, fixed(&l[1], 100.0)?))).collect()).unwrap_or_default()
}

/// One message of Kalshi's market data or user connection. `None` for acknowledgements and anything unknown.
pub fn parse_kalshi(v: &Value, recv: i64) -> Option<Msg> {
    let m = &v["msg"];
    let ticker = || m["market_ticker"].as_str().or(m["ticker"].as_str()).map(str::to_string);
    Some(match v["type"].as_str()? {
        "orderbook_snapshot" => Msg::Snapshot {
            ticker: ticker()?, ts: v["sending_ts_ms"].as_i64().map_or(recv, |t| t * 1000), recv, yes: levels(&m["yes_dollars_fp"]), no: levels(&m["no_dollars_fp"]),
        },
        "orderbook_delta" => Msg::Delta {
            ticker: ticker()?, ts: m["ts_ms"].as_i64()? * 1000, recv, side: (m["side"].as_str()? == "no") as usize, price: fixed(&m["price_dollars"], 1000.0)? as i32,
            delta: fixed(&m["delta_fp"], 100.0)?, client_order_id: m["client_order_id"].as_str().filter(|s| !s.is_empty()).map(str::to_string),
        },
        "trade" => Msg::Trade {
            ticker: ticker()?, ts: m["ts_ms"].as_i64()? * 1000, size: fixed(&m["count_fp"], 100.0)?, taker_yes: m["taker_side"].as_str()? == "yes",
            yes_price: fixed(&m["yes_price_dollars"], 1000.0)? as i32,
        },
        "cfbenchmarks_value_5hz" => Msg::Index { recv, ts: m["source_ts_ms"].as_i64()? * 1000, value: m["value_usd"].as_str()?.parse().ok()? },
        "cfbenchmarks_value" => {
            let raw: Value = serde_json::from_str(m["data"].as_str()?).ok()?;
            Msg::Index { recv, ts: raw["time"].as_i64()? * 1000, value: raw["value"].as_str()?.parse().ok()? }
        }
        "user_order" => Msg::Order(OrderUpdate {
            ticker: ticker()?, order_id: m["order_id"].as_str()?.to_string(), client_order_id: m["client_order_id"].as_str().unwrap_or("").to_string(),
            status: m["status"].as_str()?.to_string(), remaining: fixed(&m["remaining_count_fp"], 100.0)?,
        }),
        "fill" => Msg::Fill(FillMsg {
            ticker: ticker()?, trade_id: m["trade_id"].as_str()?.to_string(), order_id: m["order_id"].as_str()?.to_string(),
            client_order_id: m["client_order_id"].as_str().unwrap_or("").to_string(),
            bought_yes: match m["book_side"].as_str() {
                Some(s) => s == "bid",
                None => m["purchased_side"].as_str()? == "yes",
            },
            yes_price: fixed(&m["yes_price_dollars"], 1000.0)? as i32, size: fixed(&m["count_fp"], 100.0)?, taker: m["is_taker"].as_bool().unwrap_or(false),
            ts: m["ts_ms"].as_i64()? * 1000, fee_usd: m["fee_cost"].as_str().and_then(|s| s.parse().ok()).unwrap_or(0.0),
        }),
        _ => return None,
    })
}

/// Checks that each subscription's sequence numbers have no gap.
#[derive(Default)]
struct Sequence(HashMap<u64, u64>);

impl Sequence {
    fn check(&mut self, v: &Value) -> Result<()> {
        let (Some(sid), Some(seq)) = (v["sid"].as_u64(), v["seq"].as_u64()) else { return Ok(()) };
        // A snapshot for a market added to a subscription carries on the subscription's numbering.
        if let Some(last) = self.0.insert(sid, seq) {
            if seq != last + 1 {
                bail!("subscription {sid} went from message {last} to {seq}");
            }
        }
        Ok(())
    }
}

async fn text(ws: &mut kalshi::Socket) -> Result<Option<String>> {
    match ws.next().await.ok_or_else(|| anyhow!("closed"))?? {
        Message::Text(t) => Ok(Some(t.as_str().to_string())),
        Message::Close(f) => bail!("closed: {f:?}"),
        _ => Ok(None),
    }
}

/// Runs `connection` for ever, telling the engine when the feed comes up and goes down.
async fn forever<F: std::future::Future<Output = Result<()>>>(feed: Feed, tx: Sender<Msg>, mut connection: impl FnMut() -> F) {
    loop {
        let e = connection().await.err().unwrap_or_else(|| anyhow!("ended"));
        eprintln!("{feed:?}: {e:#}; reconnecting");
        if tx.send(Msg::Down(feed)).is_err() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
}

/// Kalshi's book and trades for every market in `markets`, and the index.
pub async fn kalshi_data(cfg: Arc<Config>, signer: Arc<Signer>, markets: watch::Receiver<Vec<String>>, tx: Sender<Msg>) {
    forever(Feed::KalshiData, tx.clone(), || {
        let (cfg, signer, mut markets, tx) = (cfg.clone(), signer.clone(), markets.clone(), tx.clone());
        async move {
            let mut ws = kalshi::connect(&cfg.kalshi.data_ws, &signer).await?;
            ws.send(Message::Text(json!({"id": 1, "cmd": "subscribe", "params": {"channels": [cfg.kalshi.index_channel], "index_ids": ["BRTI"]}}).to_string().into())).await?;
            tx.send(Msg::Up(Feed::KalshiData))?;
            let (mut id, mut have, mut seq) = (1, Vec::<String>::new(), Sequence::default());
            markets.mark_changed();
            loop {
                tokio::select! {
                    r = markets.changed() => {
                        r?;
                        let want = markets.borrow_and_update().clone();
                        for t in want.iter().filter(|t| !have.contains(t)) {
                            // One subscription per market and channel, so each has its own sequence.
                            for channel in ["orderbook_delta", "trade"] {
                                id += 1;
                                ws.send(Message::Text(json!({"id": id, "cmd": "subscribe", "params": {"channels": [channel], "market_tickers": [t]}}).to_string().into())).await?;
                            }
                        }
                        have = want;
                    }
                    m = text(&mut ws) => {
                        let recv = now_us();
                        let Some(t) = m? else { continue };
                        let v: Value = serde_json::from_str(&t)?;
                        if v["type"] == "error" {
                            eprintln!("KalshiData: {t}");
                            continue;
                        }
                        seq.check(&v)?;
                        if let Some(msg) = parse_kalshi(&v, recv) {
                            tx.send(msg)?;
                        }
                    }
                }
            }
        }
    })
    .await
}

/// Our own orders and fills.
pub async fn kalshi_user(cfg: Arc<Config>, signer: Arc<Signer>, tx: Sender<Msg>) {
    forever(Feed::KalshiUser, tx.clone(), || {
        let (cfg, signer, tx) = (cfg.clone(), signer.clone(), tx.clone());
        async move {
            let mut ws = kalshi::connect(&cfg.kalshi.user_ws, &signer).await?;
            ws.send(Message::Text(json!({"id": 1, "cmd": "subscribe", "params": {"channels": ["user_orders", "fill"]}}).to_string().into())).await?;
            let mut subscribed = 0;
            loop {
                let Some(t) = text(&mut ws).await? else { continue };
                let v: Value = serde_json::from_str(&t)?;
                match v["type"].as_str() {
                    Some("error") => bail!("{t}"),
                    Some("subscribed") => {
                        subscribed += 1;
                        if subscribed == 2 {
                            tx.send(Msg::Up(Feed::KalshiUser))?;
                        }
                    }
                    _ => {
                        if let Some(msg) = parse_kalshi(&v, now_us()) {
                            tx.send(msg)?;
                        }
                    }
                }
            }
        }
    })
    .await
}

/// Coinbase's best quotes for spot and futures: the ticker, and the book, which also gives the depth near the mid.
pub async fn coinbase(cfg: Arc<Config>, tx: Sender<Msg>) {
    forever(Feed::Coinbase, tx.clone(), || {
        let (cfg, tx) = (cfg.clone(), tx.clone());
        async move {
            let (mut ws, _) = tokio_tungstenite::connect_async(cfg.coinbase.ws.as_str()).await?;
            let products = [cfg.coinbase.spot.as_str(), cfg.coinbase.perp.as_str()];
            for channel in ["level2", "ticker", "heartbeats"] {
                let sub = if channel == "heartbeats" { json!({"type": "subscribe", "channel": channel}) } else { json!({"type": "subscribe", "channel": channel, "product_ids": products}) };
                ws.send(Message::Text(sub.to_string().into())).await?;
            }
            let which = |p: &Value| if p == products[0] { Some(Product::Spot) } else if p == products[1] { Some(Product::Perp) } else { None };
            let mut books = [SpotBook::default(), SpotBook::default()];
            let (mut next, mut up) = (None::<u64>, false);
            loop {
                let Some(t) = text(&mut ws).await? else { continue };
                let recv = now_us();
                let v: Value = serde_json::from_str(&t)?;
                if let Some(n) = v["sequence_num"].as_u64() {
                    if next.is_some_and(|want| n != want) {
                        bail!("message {n} came where {} was due", next.unwrap());
                    }
                    next = Some(n + 1);
                }
                let stamp = v["timestamp"].as_str().and_then(parse_rfc3339).unwrap_or(recv);
                let f = |x: &Value| x.as_str().and_then(|s| s.parse::<f64>().ok());
                for e in v["events"].as_array().map(Vec::as_slice).unwrap_or_default() {
                    match v["channel"].as_str() {
                        Some("l2_data") => {
                            let Some(product) = which(&e["product_id"]) else { continue };
                            let updates = e["updates"].as_array().map(Vec::as_slice).unwrap_or_default();
                            let rows = updates.iter().filter_map(|u| Some((u["side"].as_str()? == "offer", (f(&u["price_level"])? * 100.0).round() as i64, f(&u["new_quantity"])?)));
                            // The exchange's time for a book message is that of its newest change.
                            let ts = updates.iter().filter_map(|u| u["event_time"].as_str().and_then(parse_rfc3339)).max().unwrap_or(stamp);
                            if let Some(q) = books[product as usize].apply(e["type"] == "snapshot", rows) {
                                let d = q.depth;
                                tx.send(Msg::Quote { product, recv, ts, bid: q.bid as f64 / 100.0, ask: q.ask as f64 / 100.0, bid_size: q.bid_size, ask_size: q.ask_size,
                                                     depth: Some([d[0][0], d[0][1], d[1][0], d[1][1]]) })?;
                            }
                            if !up {
                                up = true;
                                tx.send(Msg::Up(Feed::Coinbase))?;
                            }
                        }
                        Some("ticker") => {
                            for k in e["tickers"].as_array().map(Vec::as_slice).unwrap_or_default() {
                                let (Some(product), Some(bid), Some(ask)) = (which(&k["product_id"]), f(&k["best_bid"]), f(&k["best_ask"])) else { continue };
                                if bid > 0.0 && bid < ask {
                                    tx.send(Msg::Quote { product, recv, ts: stamp, bid, ask, bid_size: f(&k["best_bid_quantity"]).unwrap_or(0.0),
                                                         ask_size: f(&k["best_ask_quantity"]).unwrap_or(0.0), depth: None })?;
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    })
    .await
}

/// Kalshi's REST API: reads go to one host, order writes to another.
pub struct Rest {
    http: reqwest::Client,
    signer: Arc<Signer>,
    read: String,
    write: String,
}

/// An order to send. Prices are yes prices in $0.001, sizes 0.01 contract.
#[derive(Debug, Clone)]
pub struct NewOrder {
    pub ticker: String,
    pub exchange_index: i64,
    pub client_order_id: String,
    /// Buy yes (`bid`) or sell yes (`ask`).
    pub buy_yes: bool,
    pub yes_price: i32,
    pub size: i64,
    /// Rest post-only; otherwise take what is there at once and cancel the rest, never growing the position.
    pub resting: bool,
}

impl Rest {
    pub fn new(cfg: &Config, signer: Arc<Signer>) -> Result<Rest> {
        let http = reqwest::Client::builder().tcp_nodelay(true).pool_idle_timeout(Duration::from_secs(90)).timeout(Duration::from_secs(5)).build()?;
        Ok(Rest { http, signer, read: cfg.kalshi.read_url.clone(), write: cfg.kalshi.write_url.clone() })
    }

    async fn get(&self, path: &str, query: &[(&str, &str)]) -> Result<Value> {
        let path = format!("{}{path}", kalshi::API);
        let mut req = self.http.get(format!("{}{path}", self.read)).query(query);
        for (k, v) in self.signer.headers("GET", &path) {
            req = req.header(k, v);
        }
        let r = req.send().await?;
        let status = r.status();
        let body = r.text().await?;
        if !status.is_success() {
            bail!("GET {path}: {status} {}", &body[..body.len().min(300)]);
        }
        Ok(serde_json::from_str(&body)?)
    }

    /// The open markets of a series, soonest to close first.
    pub async fn markets(&self, series: &str) -> Result<Vec<MarketInfo>> {
        let v = self.get("/markets", &[("series_ticker", series), ("status", "open"), ("limit", "20")]).await?;
        let mut out: Vec<MarketInfo> = v["markets"].as_array().map(Vec::as_slice).unwrap_or_default().iter().filter_map(|m| {
            Some(MarketInfo {
                ticker: m["ticker"].as_str()?.to_string(), open_us: parse_rfc3339(m["open_time"].as_str()?)?, close_us: parse_rfc3339(m["close_time"].as_str()?)?,
                strike: m["floor_strike"].as_f64()?, exchange_index: m["exchange_index"].as_i64().unwrap_or(-1),
            })
        }).collect();
        out.sort_by_key(|m| m.close_us);
        Ok(out)
    }

    /// Cash in the whole account, the value of its positions, and the cash on exchange shard `shard`.
    pub async fn balance(&self, shard: i64) -> Result<(f64, f64, Option<f64>)> {
        let v = self.get("/portfolio/balance", &[]).await?;
        let usd = |k: &str| v[k].as_str().and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
        let on = v["balance_breakdown"].as_array().and_then(|a| a.iter().find(|b| b["exchange_index"] == shard)).and_then(|b| b["balance"].as_str()?.parse().ok());
        Ok((usd("balance_dollars"), usd("portfolio_value_dollars"), on))
    }

    /// Our resting orders, in every market.
    pub async fn resting(&self) -> Result<Vec<OrderUpdate>> {
        let v = self.get("/portfolio/orders", &[("status", "resting"), ("limit", "200")]).await?;
        Ok(v["orders"].as_array().map(Vec::as_slice).unwrap_or_default().iter().filter_map(|o| {
            Some(OrderUpdate {
                ticker: o["ticker"].as_str()?.to_string(), order_id: o["order_id"].as_str()?.to_string(), client_order_id: o["client_order_id"].as_str().unwrap_or("").to_string(),
                status: "resting".into(), remaining: fixed(&o["remaining_count_fp"], 100.0).unwrap_or(0),
            })
        }).collect())
    }

    /// Net yes position per market of an event's series, 0.01 contract.
    pub async fn positions(&self, series: &str) -> Result<Vec<(String, i64)>> {
        let v = self.get("/portfolio/positions", &[("limit", "200"), ("count_filter", "position")]).await?;
        Ok(v["market_positions"].as_array().map(Vec::as_slice).unwrap_or_default().iter().filter_map(|p| {
            let ticker = p["ticker"].as_str()?;
            ticker.starts_with(series).then(|| Some((ticker.to_string(), fixed(&p["position_fp"], 100.0)?)))?
        }).collect())
    }

    async fn write(&self, method: reqwest::Method, path: &str, query: &[(&str, String)], body: Option<Value>, mut reply: Reply) -> Reply {
        let path = format!("{}{path}", kalshi::API);
        let mut req = self.http.request(method.clone(), format!("{}{path}", self.write)).query(query);
        for (k, v) in self.signer.headers(method.as_str(), &path) {
            req = req.header(k, v);
        }
        if let Some(b) = body {
            req = req.json(&b);
        }
        reply.sent = now_us();
        match req.send().await {
            Err(e) => reply.error = format!("{e:#}"),
            Ok(r) => {
                reply.http = r.status().as_u16();
                let text = r.text().await.unwrap_or_default();
                let v: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
                if reply.http / 100 == 2 {
                    reply.order_id = v["order_id"].as_str().unwrap_or(&reply.order_id).to_string();
                    reply.filled = fixed(&v["fill_count"], 100.0).unwrap_or(0);
                    reply.remaining = fixed(&v["remaining_count"], 100.0).unwrap_or(0);
                    reply.engine_ts = v["ts_ms"].as_i64().unwrap_or(0) * 1000;
                } else {
                    reply.error = text[..text.len().min(300)].to_string();
                }
            }
        }
        reply
    }

    pub async fn create(&self, o: NewOrder) -> Reply {
        let dollars = format!("{:.4}", o.yes_price as f64 / 1000.0);
        let mut body = json!({
            "ticker": o.ticker, "client_order_id": o.client_order_id, "side": if o.buy_yes { "bid" } else { "ask" }, "count": format!("{:.2}", o.size as f64 / 100.0),
            "price": dollars, "self_trade_prevention_type": "taker_at_cross", "exchange_index": o.exchange_index,
        });
        if o.resting {
            body["time_in_force"] = json!("good_till_canceled");
            body["post_only"] = json!(true);
        } else {
            body["time_in_force"] = json!("immediate_or_cancel");
            body["reduce_only"] = json!(true);
        }
        let reply = Reply { ticker: o.ticker, client_order_id: o.client_order_id, http: 0, order_id: String::new(), filled: 0, remaining: 0, error: String::new(), sent: 0, engine_ts: 0 };
        self.write(reqwest::Method::POST, "/portfolio/events/orders", &[], Some(body), reply).await
    }

    /// Cuts an order's resting size to `to` (0.01 contract); it keeps its place in the queue.
    pub async fn decrease(&self, ticker: String, exchange_index: i64, client_order_id: String, order_id: String, to: i64) -> Reply {
        let body = json!({"reduce_to": format!("{:.2}", to as f64 / 100.0), "exchange_index": exchange_index});
        let reply = Reply { ticker, client_order_id, http: 0, order_id: order_id.clone(), filled: 0, remaining: 0, error: String::new(), sent: 0, engine_ts: 0 };
        self.write(reqwest::Method::POST, &format!("/portfolio/events/orders/{order_id}/decrease"), &[], Some(body), reply).await
    }

    pub async fn cancel(&self, ticker: String, exchange_index: i64, client_order_id: String, order_id: String) -> Reply {
        let query = [("exchange_index", exchange_index.to_string()), ("market_ticker", ticker.clone())];
        let reply = Reply { ticker, client_order_id, http: 0, order_id: order_id.clone(), filled: 0, remaining: 0, error: String::new(), sent: 0, engine_ts: 0 };
        self.write(reqwest::Method::DELETE, &format!("/portfolio/events/orders/{order_id}"), &query, None, reply).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_real_messages() {
        let v: Value = serde_json::from_str(r#"{"type":"orderbook_delta","sid":1,"seq":2,"msg":{"market_ticker":"KXBTC15M-26DEC291245-45","market_id":"x","clock":46306930230,"price_dollars":"0.5100","delta_fp":"-10.00","side":"no","ts":"2026-12-29T17:38:31.469Z","ts_ms":1798565911469},"sending_ts_ms":1798565911469}"#).unwrap();
        let Some(Msg::Delta { ts, side, price, delta, client_order_id, .. }) = parse_kalshi(&v, 7) else { panic!() };
        assert_eq!((ts, side, price, delta, client_order_id), (1798565911469000, 1, 510, -1000, None));

        let v: Value = serde_json::from_str(r#"{"type":"trade","sid":2,"seq":1,"msg":{"trade_id":"t","market_ticker":"M","yes_price_dollars":"0.4700","no_price_dollars":"0.5300","count_fp":"40.20","taker_side":"yes","taker_book_side":"bid","ts":1798565911,"ts_ms":1798565911480},"sending_ts_ms":1798565911480}"#).unwrap();
        let Some(Msg::Trade { ts, size, taker_yes, yes_price, .. }) = parse_kalshi(&v, 7) else { panic!() };
        assert_eq!((ts, size, taker_yes, yes_price), (1798565911480000, 4020, true, 470));

        let v: Value = serde_json::from_str(r#"{"type":"cfbenchmarks_value","sid":3,"seq":1,"msg":{"index_id":"BRTI","received_at":1798565912066,"data":"{\"type\":\"value\",\"time\":1798565912000,\"id\":\"BRTI\",\"value\":\"48157.46\"}"},"sending_ts_ms":1798565912070}"#).unwrap();
        let Some(Msg::Index { ts, value, .. }) = parse_kalshi(&v, 7) else { panic!() };
        assert_eq!((ts, value), (1798565912000000, 48157.46));

        let v: Value = serde_json::from_str(r#"{"type":"orderbook_snapshot","sid":1,"seq":1,"msg":{"market_ticker":"M","yes_dollars_fp":[["0.0010","3913256.05"],["0.4600","12.00"]],"no_dollars_fp":[["0.5300","7.50"]]},"sending_ts_ms":5}"#).unwrap();
        let Some(Msg::Snapshot { ts, yes, no, .. }) = parse_kalshi(&v, 7) else { panic!() };
        assert_eq!((ts, yes, no), (5000, vec![(1, 391325605), (460, 1200)], vec![(530, 750)]));

        let v: Value = serde_json::from_str(r#"{"type":"fill","sid":13,"msg":{"trade_id":"d","order_id":"e","client_order_id":"c","market_ticker":"M","is_taker":true,"side":"yes","yes_price_dollars":"0.7500","count_fp":"278.00","fee_cost":"0.010000","action":"buy","ts_ms":1671899397000,"purchased_side":"yes","book_side":"bid"}}"#).unwrap();
        let Some(Msg::Fill(f)) = parse_kalshi(&v, 7) else { panic!() };
        assert_eq!((f.bought_yes, f.yes_price, f.size, f.taker, f.fee_usd), (true, 750, 27800, true, 0.01));
    }

    #[test]
    fn a_sequence_gap_is_an_error() {
        let mut s = Sequence::default();
        for (seq, ok) in [(1, true), (2, true), (4, false)] {
            assert_eq!(s.check(&json!({"sid": 1, "seq": seq})).is_ok(), ok);
        }
        assert!(s.check(&json!({"sid": 2, "seq": 9})).is_ok());
    }
}
