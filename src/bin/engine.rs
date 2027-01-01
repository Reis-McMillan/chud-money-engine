//! The trading service.
//!
//!     engine <config.toml> [--live]
//!
//! Network tasks parse what arrives and hand it to one thread, which owns the books, the model on the GPU and
//! our orders. On each new touch event of a market that thread scores the candidate orders and creates or
//! cancels ours. Without `--live` and `mode = "live"` in the config it trades on paper: the same decisions,
//! no order sent, fills guessed from the public trades.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use chud_engine::clock::now_us;
use chud_engine::config::{Config, Mode};
use chud_engine::features::{Market, ORDER_FEATURES};
use chud_engine::feed::{self, Feed, FillMsg, MarketInfo, Msg, NewOrder, OrderUpdate, Product, Rest};
use chud_engine::kalshi::Signer;
use chud_engine::own::{Order, Own, Slot};
use chud_engine::policy::{self, Ladder, Settings, Want, OFFSETS};
use chud_engine::record;
use chud_engine::series::World;
use chud_engine::{Model, Tensors};
use serde_json::json;
use tokio::runtime::Handle;
use tokio::sync::watch;

const US: i64 = 1_000_000;
const CREATE_TOKENS: f64 = 10.0;
const CANCEL_TOKENS: f64 = 2.0;
/// Every order of ours carries this in its client order ID; the engine cancels strays that do, and no others.
const PREFIX: &str = "ce-";

fn log(event: &str, mut fields: serde_json::Value) {
    let at_us = now_us();
    fields["at"] = json!(at_us as f64 / 1e6);
    fields["event"] = json!(event);
    let line = fields.to_string();
    println!("{line}");
    let text = |key: &str| fields[key].as_str().map(str::to_string);
    record::push(record::Row { at_us, event: event.to_string(), market: text("market"), cid: text("cid"), data: line });
}

/// A forced sale in flight.
struct Flat {
    cid: String,
    sent: i64,
    /// What the exchange said it filled, once it has answered; and what the fill feed has shown so far.
    filled: Option<i64>,
    got: i64,
}

struct Mkt {
    info: MarketInfo,
    m: Market,
    own: Own,
    ladder: Ladder,
    /// The exchange's time of the newest book or trade message.
    engine_ts: i64,
    /// The newest row that was scored.
    scored: Option<(i32, i32, i32)>,
    want: [Option<Want>; 2],
    flat: Option<Flat>,
    /// Orders of ours the exchange did not list at the last check.
    missing: HashSet<String>,
    scores: u64,
    /// The model's last scores: per side and offset, P(fill), entry value and exit value in cents.
    last: Vec<[f32; 3]>,
    /// Scores that wanted an order, per side.
    wanted: [u64; 2],
}

struct Engine {
    cfg: Arc<Config>,
    live: bool,
    settings: Settings,
    world: World,
    model: Model,
    markets: HashMap<String, Mkt>,
    up: HashMap<Feed, bool>,
    rest: Arc<Rest>,
    rt: Handle,
    tx: Sender<Msg>,
    tokens: f64,
    refilled: i64,
    seq: u64,
    run_id: String,
    /// Why quoting has stopped for good, if it has.
    halted: Option<String>,
    index_recv: i64,
    /// Arrival of the oldest market message not yet acted on.
    batch_recv: Option<i64>,
    /// µs from a message's arrival to our order leaving, and to a decision without an order.
    react: Vec<i64>,
    decide: Vec<i64>,
    balance: Option<(f64, f64)>,
    /// Cash on the shard our markets trade on.
    shard_usd: Option<f64>,
    start_equity: Option<f64>,
    closed_pnl: f64,
    /// Positions the exchange last reported, and whether its next report replaces ours.
    positions: HashMap<String, i64>,
    sync_positions: bool,
    last_status: i64,
    last_check: i64,
    /// Orders of ours on the exchange's list that we did not know at the last check.
    strays: HashSet<String>,
    /// Paper trading: µs from the event to an order or cancel taking effect.
    paper_delay: i64,
    /// Write the next run to the CHUD_DUMP file (one a status period).
    dump_due: bool,
}

impl Engine {
    fn spawn_reply<F: std::future::Future<Output = Msg> + Send + 'static>(&self, f: F) {
        let tx = self.tx.clone();
        self.rt.spawn(async move {
            let _ = tx.send(f.await);
        });
    }

    fn take(&mut self, tokens: f64, reserve: f64) -> bool {
        let now = now_us();
        let r = &self.cfg.risk;
        self.tokens = (self.tokens + (now - self.refilled) as f64 / 1e6 * r.write_tokens_per_s).min(r.write_bucket);
        self.refilled = now;
        if self.tokens < tokens + reserve {
            return false;
        }
        self.tokens -= tokens;
        true
    }

    fn next_cid(&mut self) -> String {
        self.seq += 1;
        format!("{PREFIX}{}-{}", self.run_id, self.seq)
    }

    fn pnl(&self) -> f64 {
        self.closed_pnl + self.markets.values().map(|k| k.own.pnl(mid(k))).sum::<f64>()
    }

    /// Checks our orders and positions against the exchange's own lists.
    fn reconcile(&mut self) {
        if !self.live {
            return;
        }
        let (rest, series) = (self.rest.clone(), self.cfg.kalshi.series.clone());
        self.spawn_reply(async move {
            match rest.resting().await {
                Ok(orders) => Msg::Resting(orders),
                Err(e) => {
                    eprintln!("listing resting orders: {e:#}");
                    Msg::Failed
                }
            }
        });
        let rest = self.rest.clone();
        self.spawn_reply(async move {
            match rest.positions(&series).await {
                Ok(p) => Msg::Positions(p),
                Err(e) => {
                    eprintln!("listing positions: {e:#}");
                    Msg::Failed
                }
            }
        });
    }

    fn apply(&mut self, msg: Msg) -> bool {
        match msg {
            Msg::Snapshot { ticker, ts, recv, yes, no } => {
                if let Some(k) = self.markets.get_mut(&ticker) {
                    paper_advance(k, ts, self.live);
                    k.m.snapshot(&self.world, ts, recv, &yes, &no);
                    self.batch_recv.get_or_insert(recv);
                }
            }
            Msg::Delta { ticker, ts, recv, side, price, delta, client_order_id } => {
                if let Some(k) = self.markets.get_mut(&ticker) {
                    paper_advance(k, ts, self.live);
                    k.own.book_change(k.m.book(), side, price, delta, client_order_id.as_deref());
                    k.m.delta(&self.world, ts, recv, side, price, delta);
                    self.batch_recv.get_or_insert(recv);
                }
            }
            Msg::Trade { ticker, ts, size, taker_yes, yes_price } => {
                if let Some(k) = self.markets.get_mut(&ticker) {
                    paper_advance(k, ts, self.live);
                    k.m.trade(ts, size, taker_yes);
                    if !self.live {
                        for f in paper_fills(k, ts, size, taker_yes, yes_price) {
                            self.fill(f);
                        }
                    }
                }
            }
            Msg::Index { recv, ts, value } => {
                self.world.index.push(recv, ts, value);
                self.index_recv = recv;
            }
            Msg::Quote { product, recv, ts, bid, ask, bid_size, ask_size, depth } => {
                let series = if product == Product::Spot { &mut self.world.spot } else { &mut self.world.perp };
                series.push(recv, ts, bid, ask, bid_size, ask_size, depth);
            }
            Msg::Order(u) => {
                if let Some(k) = self.markets.get_mut(&u.ticker) {
                    let creating = (0..2).find(|&s| matches!(&k.own.slots[s], Slot::Creating { cid, .. } if *cid == u.client_order_id));
                    k.own.update(&u);
                    if let Some(side) = creating.filter(|&s| k.own.slots[s] == Slot::Idle) {
                        // The exchange turned it away before the reply came: not again until the next decision.
                        log("order refused", json!({"market": u.ticker, "cid": u.client_order_id, "status": u.status}));
                        k.want[side] = None;
                    }
                }
            }
            Msg::Fill(f) => self.fill(f),
            Msg::Created(r) => {
                log("created", json!({"market": r.ticker, "cid": r.client_order_id, "http": r.http, "order": r.order_id, "filled": r.filled as f64 / 100.0,
                                      "resting": r.remaining as f64 / 100.0, "error": r.error, "reply_ms": (now_us() - r.sent) as f64 / 1e3, "send_to_engine_ms": if r.engine_ts > 0 { json!((r.engine_ts - r.sent) as f64 / 1e3) } else { json!(null) }}));
                if r.http == 429 {
                    self.tokens = 0.0;
                }
                if r.http == 0 {
                    self.reconcile();                       // no answer: the order may be resting all the same
                }
                if let Some(k) = self.markets.get_mut(&r.ticker) {
                    match &mut k.flat {
                        Some(f) if f.cid == r.client_order_id => {
                            if r.http / 100 == 2 { f.filled = Some(r.filled) } else { k.flat = None }
                        }
                        _ => {
                            let side = (0..2).find(|&s| k.own.slots[s].cid() == Some(&r.client_order_id));
                            k.own.created(&r);
                            if let Some(side) = side.filter(|_| r.http / 100 != 2) {
                                k.want[side] = None;        // refused: not again until the next decision
                            }
                        }
                    }
                }
            }
            Msg::Cancelled(r) => {
                if r.http / 100 != 2 {
                    log("cancel failed", json!({"market": r.ticker, "cid": r.client_order_id, "http": r.http, "error": r.error}));
                }
                if r.http == 429 {
                    self.tokens = 0.0;
                }
                if let Some(k) = self.markets.get_mut(&r.ticker) {
                    k.own.cancelled(&r);
                }
            }
            Msg::Decreased(r) => {
                if r.http == 429 {
                    self.tokens = 0.0;
                }
                if r.http / 100 != 2 {
                    // We no longer know the order's size: cancel it.
                    log("decrease failed", json!({"market": r.ticker, "cid": r.client_order_id, "http": r.http, "error": r.error}));
                    if let Some(mut k) = self.markets.remove(&r.ticker) {
                        for side in 0..2 {
                            if let Slot::Resting(o) = k.own.slots[side].clone() {
                                if o.cid == r.client_order_id && self.take(CANCEL_TOKENS, 0.0) {
                                    self.cancel(&mut k, side, o, now_us(), None);
                                }
                            }
                        }
                        self.markets.insert(r.ticker.clone(), k);
                    }
                }
            }
            Msg::Markets(list) => self.set_markets(list),
            Msg::Resting(orders) => self.check_orders(orders),
            Msg::Positions(p) => {
                // The exchange's word is taken only when ours may have missed fills: at the start and after the
                // user feed reconnects.
                self.positions = p.into_iter().collect();
                if std::mem::take(&mut self.sync_positions) {
                    let now = now_us();
                    for (t, k) in &mut self.markets {
                        k.own.set_position(self.positions.get(t).copied().unwrap_or(0), now);
                    }
                }
            }
            Msg::Balance { cash_usd, positions_usd, shard_usd } => {
                self.shard_usd = shard_usd;
                self.balance = Some((cash_usd, positions_usd));
                self.start_equity.get_or_insert(cash_usd + positions_usd);
            }
            Msg::Up(f) => {
                log("feed up", json!({"feed": format!("{f:?}")}));
                self.up.insert(f, true);
                if f == Feed::KalshiUser {
                    self.sync_positions = self.live;
                    self.reconcile();
                }
            }
            Msg::Down(f) => {
                log("feed down", json!({"feed": format!("{f:?}")}));
                self.up.insert(f, false);
                if f == Feed::KalshiData {
                    // The books are stale until their next snapshots: start each market's history again.
                    for k in self.markets.values_mut() {
                        k.m = Market::new(k.info.open_us, k.info.strike);
                        (k.scored, k.want) = (None, [None; 2]);
                    }
                }
            }
            Msg::Failed => {}
            Msg::Stop => return true,
        }
        false
    }

    fn fill(&mut self, f: FillMsg) {
        let Some(k) = self.markets.get_mut(&f.ticker) else {
            log("fill in an unknown market", json!({"market": f.ticker, "cid": f.client_order_id}));
            return;
        };
        if !k.own.fill(&f) {
            return;
        }
        if let Some(flat) = k.flat.as_mut().filter(|x| x.cid == f.client_order_id) {
            flat.got += f.size;
        }
        // What was wanted was decided for the old position: decide again before sending anything.
        (k.want, k.scored) = ([None; 2], None);
        log("fill", json!({"market": f.ticker, "cid": f.client_order_id, "bought": if f.bought_yes { "yes" } else { "no" },
                           "price": if f.bought_yes { f.yes_price } else { 1000 - f.yes_price } as f64 / 1000.0, "size": f.size as f64 / 100.0, "taker": f.taker,
                           "fee": f.fee_usd, "position": k.own.position as f64 / 100.0, "market_pnl": k.own.pnl(mid(k))}));
    }

    fn set_markets(&mut self, list: Vec<MarketInfo>) {
        let now = now_us();
        for info in list {
            if !self.markets.contains_key(&info.ticker) && info.close_us > now {
                log("market", json!({"market": info.ticker, "strike": info.strike, "opens_in_s": (info.open_us - now) as f64 / 1e6, "closes_in_s": (info.close_us - now) as f64 / 1e6}));
                let mut own = Own::default();
                own.paper = !self.live;
                if let Some(p) = self.positions.get(&info.ticker).filter(|_| self.live) {
                    own.set_position(*p, now);
                }
                let m = Market::new(info.open_us, info.strike);
                self.markets.insert(info.ticker.clone(), Mkt { info, m, own, engine_ts: 0, ladder: Ladder::default(), scored: None, want: [None; 2], flat: None, missing: HashSet::new(), scores: 0, last: Vec::new(), wanted: [0; 2] });
            }
        }
        // A market is dropped a little after its close, once nothing of ours is left in it.
        let done: Vec<String> = self.markets.iter().filter(|(_, k)| now > k.info.close_us + 20 * US && k.own.idle()).map(|(t, _)| t.clone()).collect();
        for t in done {
            let k = self.markets.remove(&t).unwrap();
            let pnl = k.own.pnl(mid(&k));
            self.closed_pnl += pnl;
            log("market closed", json!({"market": t, "scores": k.scores, "entries": k.own.entries_sent, "fills": k.own.fills, "bought_yes": k.own.bought[0] as f64 / 100.0,
                                        "bought_no": k.own.bought[1] as f64 / 100.0, "left": k.own.position as f64 / 100.0, "pnl": pnl, "session_pnl": self.closed_pnl}));
        }
    }

    /// The exchange's list of our resting orders: cancel those of ours we do not know, and forget those we
    /// think rest but which were not listed twice running.
    fn check_orders(&mut self, orders: Vec<OrderUpdate>) {
        let listed: HashSet<&str> = orders.iter().map(|o| o.client_order_id.as_str()).collect();
        for k in self.markets.values_mut() {
            for s in 0..2 {
                if let Slot::Resting(o) = &k.own.slots[s] {
                    if listed.contains(o.cid.as_str()) {
                        k.missing.remove(&o.cid);
                    } else if !k.missing.insert(o.cid.clone()) {
                        log("order gone", json!({"market": k.info.ticker, "cid": o.cid}));
                        k.missing.remove(&o.cid.clone());
                        k.own.slots[s] = Slot::Idle;
                    }
                }
            }
        }
        let mut strays = HashSet::new();
        for o in orders {
            if !o.client_order_id.starts_with(PREFIX) || !o.ticker.starts_with(&self.cfg.kalshi.series) {
                continue;
            }
            let known = self.markets.get(&o.ticker).is_some_and(|k| k.own.slots.iter().any(|s| s.cid() == Some(&o.client_order_id)));
            if known {
                continue;
            }
            strays.insert(o.client_order_id.clone());
            // The listing lags our own cancels by a moment: an order counts as stray at its second sighting.
            if self.strays.contains(&o.client_order_id) && self.take(CANCEL_TOKENS, 0.0) {
                log("cancelling a stray order", json!({"market": o.ticker, "cid": o.client_order_id, "order": o.order_id}));
                let rest = self.rest.clone();
                self.spawn_reply(async move { Msg::Cancelled(rest.cancel(o.ticker, -1, o.client_order_id, o.order_id).await) });
            }
        }
        self.strays = strays;
    }

    /// Why nothing may be quoted in any market right now.
    fn blocked(&self, now: i64) -> Option<&'static str> {
        let (r, up) = (&self.cfg.risk, |f| self.up.get(&f).copied().unwrap_or(false));
        if self.halted.is_some() {
            Some("halted")
        } else if !up(Feed::KalshiData) {
            Some("market data is down")
        } else if self.live && !up(Feed::KalshiUser) {
            Some("the user feed is down")
        } else if now - self.index_recv > r.index_stale_ms * 1000 {
            Some("the index is stale")
        } else if r.require_coinbase && self.world.spot.fresh(now).is_none() {
            Some("Coinbase is stale")
        } else if self.live && self.balance.is_none() {
            Some("no balance yet")
        } else {
            None
        }
    }

    fn act(&mut self) {
        let now = now_us();
        let blocked = self.blocked(now);
        let recv = self.batch_recv.take();
        let lagging = recv.is_some_and(|r| now - r > self.cfg.risk.max_lag_ms * 1000);
        let tickers: Vec<String> = self.markets.keys().cloned().collect();
        let p = self.cfg.policy.clone();
        for t in tickers {
            let mut k = self.markets.remove(&t).unwrap();
            let hold = (p.max_hold_s * 1e6) as i64;
            let due = if hold > 0 { k.own.due(now, hold).min(k.own.position.abs()) } else { 0 };
            let state = k.m.now();
            let quoting = blocked.is_none() && due == 0 && k.flat.is_none() && state.is_some_and(|(t, ..)| {
                let at = k.info.open_us + t as i64;
                t as f64 >= p.skip_first_s * 1e6 && (k.info.close_us - at.max(now)) as f64 > p.skip_last_s * 1e6
            });
            // Every event the model can score is scored, quoting or not: where an order would rest carries over
            // from one event to the next, as it did in the replay.
            if k.m.ready() && k.m.warm() && self.halted.is_none() && state != k.scored {
                let (_, bid, ask) = state.unwrap();
                if self.score(&k) {
                    k.want = k.ladder.decide(&self.settings, self.model.out(), bid, ask, k.own.position, quoting);
                    k.scored = state;
                    k.scores += 1;
                    if self.dump_due {
                        self.dump();
                    }
                    let (out, width) = (self.model.out(), self.model.out().len() / (2 * OFFSETS));
                    k.last = out.chunks(width).map(|o| [1.0 / (1.0 + (-o[p.fill]).exp()), o[self.settings.fills + p.entry_mark], o[self.settings.fills + p.exit_mark]]).collect();
                    for s in 0..2 {
                        k.wanted[s] += k.want[s].is_some() as u64;
                    }
                    if let Some(r) = recv {
                        self.decide.push(now_us() - r);
                    }
                }
            }
            if !quoting || !k.m.ready() {
                k.want = [None; 2];
            }
            self.manage(&mut k, now, due, lagging, recv);
            self.markets.insert(t, k);
        }
    }

    /// Appends the model's inputs and outputs of the run just made to the file named by CHUD_DUMP, as float32:
    /// events, globals, order features, scores. For comparing with PyTorch.
    fn dump(&mut self) {
        self.dump_due = false;
        let Ok(path) = std::env::var("CHUD_DUMP") else { return };
        let (c, n) = (self.model.config.clone(), self.model.max_orders);
        let mut bytes = Vec::new();
        let (events, glob, orders) = (self.model.events()[..c.channels * c.context].to_vec(), self.model.glob().to_vec(), self.model.orders()[..n * c.features].to_vec());
        for v in events.iter().chain(&glob).chain(&orders).chain(self.model.out()) {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
            let _ = f.write_all(&bytes);
        }
    }

    /// Runs the model for a market's newest row and the eight candidate orders.
    fn score(&mut self, k: &Mkt) -> bool {
        let (channels, context) = (self.model.config.channels, self.model.config.context);
        let mut glob = [0f32; chud_engine::features::GLOBALS];
        if !k.m.render(&mut self.model.events()[..channels * context], &mut glob) {
            return false;
        }
        self.model.glob().copy_from_slice(&glob);
        let delay = self.cfg.policy.delay_ms;
        for (i, row) in self.model.orders().chunks_mut(ORDER_FEATURES).enumerate() {
            k.m.order_features(i / OFFSETS, -1.0, (i % OFFSETS) as i32, delay, row);
        }
        match self.model.run() {
            Ok(()) => true,
            Err(e) => {
                self.halted = Some(format!("the model failed: {e:#}"));
                false
            }
        }
    }

    /// Brings a market's orders to what is wanted.
    fn manage(&mut self, k: &mut Mkt, now: i64, due: i64, lagging: bool, recv: Option<i64>) {
        // A forced sale is over when its fills are in, or after two seconds whatever happened.
        if k.flat.as_ref().is_some_and(|f| f.filled.is_some_and(|n| f.got >= n) || now - f.sent > 2 * US) {
            k.flat = None;
        }
        for side in 0..2 {
            match (k.own.slots[side].clone(), k.want[side]) {
                (Slot::Idle, Some(w)) => {
                    // The cap is checked again here against the position as it is now.
                    let after = k.own.position + if side == 0 { w.size } else { -w.size };
                    let fits = after.abs() <= self.settings.max_position.max(k.own.position.abs());
                    let allowed = !lagging && fits && (w.exit || self.cfg.risk.max_orders_per_market == 0 || k.own.entries_sent < self.cfg.risk.max_orders_per_market);
                    if allowed && self.take(CREATE_TOKENS, 2.0 * CANCEL_TOKENS) {
                        self.create(k, side, w, now, recv);
                    }
                }
                (Slot::Resting(o), w) => {
                    // An order at the wanted price stays, cut down if it would buy more than is wanted: a
                    // decrease keeps its place in the queue. It is not topped up.
                    match w.filter(|w| w.price == o.price) {
                        Some(w) if o.left > w.size => {
                            if self.take(CREATE_TOKENS, 0.0) {
                                self.decrease(k, side, o, w.size);
                            }
                        }
                        Some(_) => {}
                        None => {
                            if self.take(CANCEL_TOKENS, 0.0) {
                                self.cancel(k, side, o, now, recv);
                            }
                        }
                    }
                }
                // Replies time out after five seconds, so these are requests whose answer was lost.
                (Slot::Creating { sent, cid, .. }, _) if now - sent > 10 * US => {
                    log("create unanswered", json!({"market": k.info.ticker, "cid": cid}));
                    k.own.slots[side] = Slot::Idle;
                    self.reconcile();
                }
                (Slot::Cancelling { order, sent }, _) if now - sent > 10 * US => k.own.slots[side] = Slot::Resting(order),
                _ => {}
            }
        }
        if due > 0 && k.flat.is_none() && k.own.idle() {
            self.flatten(k, due, now);
        }
    }

    fn create(&mut self, k: &mut Mkt, side: usize, w: Want, now: i64, recv: Option<i64>) {
        let cid = self.next_cid();
        if !w.exit {
            k.own.entries_sent += 1;
        }
        let react = recv.map(|r| now_us() - r);
        log("create", json!({"market": k.info.ticker, "cid": cid, "side": if side == 0 { "yes" } else { "no" }, "price": w.price as f64 / 1000.0, "size": w.size as f64 / 100.0,
                             "exit": w.exit, "position": k.own.position as f64 / 100.0, "react_us": react, "paper": !self.live}));
        if !self.live {
            // It joins the book when the exchange's clock reaches `sent`.
            k.own.slots[side] = Slot::Creating { cid, price: w.price, size: w.size, exit: w.exit, sent: k.engine_ts + 1000 + self.paper_delay };
            return;
        }
        k.own.slots[side] = Slot::Creating { cid: cid.clone(), price: w.price, size: w.size, exit: w.exit, sent: now };
        let order = NewOrder {
            ticker: k.info.ticker.clone(), exchange_index: k.info.exchange_index, client_order_id: cid, buy_yes: side == 0,
            yes_price: if side == 0 { w.price } else { 1000 - w.price }, size: w.size, resting: true,
        };
        let rest = self.rest.clone();
        self.spawn_reply(async move { Msg::Created(rest.create(order).await) });
        self.react.extend(recv.map(|r| now_us() - r));
    }

    fn cancel(&mut self, k: &mut Mkt, side: usize, o: Order, now: i64, recv: Option<i64>) {
        log("cancel", json!({"market": k.info.ticker, "cid": o.cid, "price": o.price as f64 / 1000.0, "left": o.left as f64 / 100.0, "paper": !self.live}));
        if !self.live {
            // Until then it can still be filled.
            k.own.slots[side] = Slot::Cancelling { order: o, sent: k.engine_ts + 1000 + self.paper_delay };
            return;
        }
        let (rest, ticker, index, cid, id) = (self.rest.clone(), k.info.ticker.clone(), k.info.exchange_index, o.cid.clone(), o.id.clone());
        k.own.slots[side] = Slot::Cancelling { order: o, sent: now };
        self.spawn_reply(async move { Msg::Cancelled(rest.cancel(ticker, index, cid, id).await) });
        self.react.extend(recv.map(|r| now_us() - r));
    }

    fn decrease(&mut self, k: &mut Mkt, side: usize, o: Order, to: i64) {
        log("decrease", json!({"market": k.info.ticker, "cid": o.cid, "price": o.price as f64 / 1000.0, "from": o.left as f64 / 100.0, "to": to as f64 / 100.0, "paper": !self.live}));
        if let Slot::Resting(mine) = &mut k.own.slots[side] {
            mine.left = to;
        }
        if self.live {
            let (rest, ticker, index) = (self.rest.clone(), k.info.ticker.clone(), k.info.exchange_index);
            self.spawn_reply(async move { Msg::Decreased(rest.decrease(ticker, index, o.cid, o.id, to).await) });
        }
    }

    /// Sells `size` of the position into the book: it has been held too long.
    fn flatten(&mut self, k: &mut Mkt, size: i64, now: i64) {
        let touch = k.m.book().touch();
        if touch.bid <= 0 || touch.ask >= 1000 {
            return;
        }
        let long = k.own.position > 0;
        let ticks = self.cfg.policy.flatten_ticks;
        let reach = if ticks > 0 { ticks * policy::tick(touch.bid, touch.ask) } else { 1000 };
        let yes_price = if long { (touch.bid - reach).max(1) } else { (touch.ask + reach).min(999) };
        let cid = self.next_cid();
        if !self.live {
            // On paper it walks down the bids it sells into, as the replay did, paying the taker fee.
            let (into, best) = if long { (0, touch.bid) } else { (1, 1000 - touch.ask) };
            let (mut left, mut price, mut n) = (size, best, 0);
            while left > 0 && price > 0 && best - price <= reach {
                let here = k.m.book().size_at(into, price).min(left);
                if here > 0 {
                    let yes = if long { price } else { 1000 - price };
                    let pr = yes as f64 / 1000.0;
                    // Kalshi charged 1.71 cents on one contract at 42 cents: rounded up to a hundredth of a cent.
                    let fee = (0.07 * here as f64 / 100.0 * pr * (1.0 - pr) * 10_000.0 - 1e-9).ceil() / 10_000.0;
                    let id = format!("{cid}-{n}");
                    let f = FillMsg { ticker: k.info.ticker.clone(), trade_id: id.clone(), order_id: id, client_order_id: cid.clone(), bought_yes: !long, yes_price: yes, size: here, taker: true, ts: now, fee_usd: fee };
                    k.own.fill(&f);
                    log("fill", json!({"market": f.ticker, "cid": cid, "sold": if long { "yes" } else { "no" }, "price": price as f64 / 1000.0, "size": here as f64 / 100.0, "taker": true, "fee": fee,
                                       "position": k.own.position as f64 / 100.0, "market_pnl": k.own.pnl(mid(k))}));
                    left -= here;
                    n += 1;
                }
                price -= 1;
            }
            return;
        }
        log("flatten", json!({"market": k.info.ticker, "cid": cid, "sell": if long { "yes" } else { "no" }, "size": size as f64 / 100.0, "limit_yes_price": yes_price as f64 / 1000.0}));
        if !self.take(CREATE_TOKENS, 0.0) {
            return;
        }
        k.flat = Some(Flat { cid: cid.clone(), sent: now, filled: None, got: 0 });
        let order = NewOrder { ticker: k.info.ticker.clone(), exchange_index: k.info.exchange_index, client_order_id: cid, buy_yes: !long, yes_price, size, resting: false };
        let rest = self.rest.clone();
        self.spawn_reply(async move { Msg::Created(rest.create(order).await) });
    }

    fn housekeeping(&mut self) {
        let now = now_us();
        let r = self.cfg.risk.clone();
        if self.halted.is_none() {
            let pnl = self.pnl();
            let equity_drop = self.live.then_some(()).and_then(|_| Some(self.start_equity? - self.balance.map(|b| b.0 + b.1)?));
            if pnl < -r.max_loss_usd {
                self.halted = Some(format!("the session has lost ${:.2}", -pnl));
            } else if equity_drop.is_some_and(|d| d > r.max_loss_usd) {
                self.halted = Some(format!("the account is down ${:.2} since the start", equity_drop.unwrap()));
            } else if self.live && self.balance.is_some_and(|b| self.shard_usd.unwrap_or(b.0) < r.min_balance_usd) {
                self.halted = Some(format!("the balance ${:.2} on the markets' shard is under the minimum", self.shard_usd.unwrap_or(self.balance.unwrap().0)));
            }
            if let Some(why) = &self.halted {
                log("HALTED", json!({"why": why}));
            }
        }
        if now - self.last_check > 15 * US {
            self.last_check = now;
            self.reconcile();
            let rest = self.rest.clone();
            let shard = self.markets.values().next().map_or(-1, |k| k.info.exchange_index);
            self.spawn_reply(async move {
                match rest.balance(shard).await {
                    Ok((cash_usd, positions_usd, shard_usd)) => Msg::Balance { cash_usd, positions_usd, shard_usd },
                    Err(e) => {
                        eprintln!("balance: {e:#}");
                        Msg::Failed
                    }
                }
            });
        }
        if now - self.last_status > 10 * US {
            self.last_status = now;
            self.dump_due = true;
            let q = |v: &mut Vec<i64>| {
                v.sort_unstable();
                let out = if v.is_empty() { json!(null) } else { json!({"n": v.len(), "p50": v[v.len() / 2], "p99": v[(v.len() - 1) * 99 / 100], "max": v[v.len() - 1]}) };
                v.clear();
                out
            };
            let markets: Vec<_> = self.markets.values().map(|k| {
                let slot = |s: usize| match &k.own.slots[s] {
                    Slot::Idle => json!(null),
                    Slot::Creating { price, .. } => json!({"creating": *price as f64 / 1000.0}),
                    Slot::Resting(o) => json!({"price": o.price as f64 / 1000.0, "left": o.left as f64 / 100.0, "ahead": k.own.share(k.m.book(), s)}),
                    Slot::Cancelling { order, .. } => json!({"cancelling": order.price as f64 / 1000.0}),
                };
                json!({"market": k.info.ticker, "events": k.m.events(), "ready": k.m.ready(), "warm": k.m.warm(), "touch": k.m.now().map(|n| [n.1, n.2]), "scores": k.scores, "wanted": k.wanted, "last_scores": k.last,
                       "position": k.own.position as f64 / 100.0, "yes": slot(0), "no": slot(1), "entries": k.own.entries_sent, "fills": k.own.fills, "pnl": k.own.pnl(mid(k))})
            }).collect();
            let (decide, react) = (q(&mut self.decide), q(&mut self.react));
            log("status", json!({"mode": if self.live { "live" } else { "paper" }, "blocked": self.blocked(now), "halted": self.halted, "session_pnl": self.pnl(), "shard_balance": self.shard_usd, "balance": self.balance.map(|b| b.0),
                                 "index": self.world.index.at(now), "decide_us": decide, "react_us": react,
                                 "record": record::stats().map(|(written, dropped, state)| json!({"written": written, "dropped": dropped, "state": state})), "markets": markets}));
        }
    }

    /// Cancels everything resting and waits a moment for the answers.
    fn shutdown(&mut self, rx: &Receiver<Msg>) {
        self.halted.get_or_insert("stopping".into());
        let end = now_us() + 4 * US;
        loop {
            for k in self.markets.values_mut() {
                k.want = [None; 2];
            }
            let tickers: Vec<String> = self.markets.keys().cloned().collect();
            for t in tickers {
                let mut k = self.markets.remove(&t).unwrap();
                self.manage(&mut k, now_us(), 0, false, None);
                self.markets.insert(t, k);
            }
            if self.markets.values().all(|k| k.own.idle()) || now_us() > end {
                break;
            }
            if let Ok(m) = rx.recv_timeout(Duration::from_millis(20)) {
                self.apply(m);
            }
        }
        for k in self.markets.values() {
            log("stopped", json!({"market": k.info.ticker, "orders_left": !k.own.idle(), "position": k.own.position as f64 / 100.0}));
        }
    }
}

/// The yes mid in $0.001; one half while the book is empty.
fn mid(k: &Mkt) -> f64 {
    let t = k.m.book().touch();
    if t.bid > 0 && t.ask < 1000 { (t.bid + t.ask) as f64 / 2.0 } else { 500.0 }
}

/// Paper trading: the exchange's clock has reached `ts`. Orders and cancels sent long enough ago take effect,
/// before the message stamped `ts` is applied. A post-only order that would cross is rejected.
fn paper_advance(k: &mut Mkt, ts: i64, live: bool) {
    k.engine_ts = k.engine_ts.max(ts);
    if live {
        return;
    }
    for side in 0..2 {
        match k.own.slots[side].clone() {
            Slot::Creating { cid, price, size, exit, sent } if sent <= ts => {
                let t = k.m.book().touch();
                let crosses = if side == 0 { price >= t.ask } else { t.bid > 0 && price >= 1000 - t.bid };
                k.own.slots[side] = if crosses {
                    log("rejected", json!({"market": k.info.ticker, "cid": cid, "why": "post-only order would cross", "paper": true}));
                    Slot::Idle
                } else {
                    let ahead = k.m.book().size_at(side, price) as f64;
                    Slot::Resting(Order { cid, id: "paper".into(), price, left: size, exit, ahead: Some(ahead) })
                };
            }
            Slot::Cancelling { sent, .. } if sent <= ts => k.own.slots[side] = Slot::Idle,
            _ => {}
        }
    }
}

/// Paper trading: a public trade fills our resting order once the size that was at its price when we joined
/// has traded. Our place never improves through cancellations, so this errs towards too few fills.
fn paper_fills(k: &mut Mkt, ts: i64, size: i64, taker_yes: bool, yes_price: i32) -> Vec<FillMsg> {
    // A taker buying yes trades with the no bids, at 1 - price.
    let (side, price) = if taker_yes { (1, 1000 - yes_price) } else { (0, yes_price) };
    // An order whose cancel has not landed yet can still be filled.
    let (Slot::Resting(o) | Slot::Cancelling { order: o, .. }) = &mut k.own.slots[side] else { return Vec::new() };
    let ahead = o.ahead.unwrap_or(0.0);
    let fill = if price < o.price {
        size.min(o.left)                                    // traded through our price
    } else if price == o.price {
        o.ahead = Some((ahead - size as f64).max(0.0));
        ((size as f64 - ahead).max(0.0) as i64).min(o.left)
    } else {
        0
    };
    if fill == 0 {
        return Vec::new();
    }
    let id = format!("paper-{ts}-{}", k.own.fills);
    vec![FillMsg { ticker: k.info.ticker.clone(), trade_id: id.clone(), order_id: id, client_order_id: o.cid.clone(), bought_yes: side == 0, yes_price: if side == 0 { o.price } else { 1000 - o.price },
                   size: fill, taker: false, ts, fee_usd: 0.0 }]
}

async fn follow_markets(cfg: Arc<Config>, rest: Arc<Rest>, tickers: watch::Sender<Vec<String>>, tx: Sender<Msg>) {
    loop {
        match rest.markets(&cfg.kalshi.series).await {
            Ok(list) => {
                let now = now_us();
                let open: Vec<String> = list.iter().filter(|m| m.close_us > now).map(|m| m.ticker.clone()).collect();
                tickers.send_if_modified(|t| *t != open && { *t = open.clone(); true });
                if tx.send(Msg::Markets(list)).is_err() {
                    return;
                }
            }
            Err(e) => eprintln!("listing markets: {e:#}"),
        }
        // Markets open on the quarter hour: look often just after one, less often otherwise.
        let into = (now_us() / US) % 900;
        tokio::time::sleep(Duration::from_millis(if into < 20 { 500 } else { 5000 })).await;
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(path) = args.iter().find(|a| !a.starts_with("--")) else { bail!("usage: engine <config.toml> [--live]") };
    let cfg = Arc::new(Config::read(Path::new(path))?);
    let flag = args.iter().any(|a| a == "--live");
    if flag && cfg.mode != Mode::Live {
        bail!("--live was given but the config says mode = \"paper\"");
    }
    let live = flag && cfg.mode == Mode::Live;
    let p = &cfg.policy;
    if p.size <= 0.0 || p.max_position < p.size || !(0.0..1.0).contains(&p.margin) || p.place < 0.0 || p.band.is_some_and(|[lo, hi]| !(0.0 <= lo && lo < hi && hi <= 100.0)) {
        bail!("the policy settings make no sense");
    }
    #[allow(deprecated)]
    rustls::crypto::ring::default_provider().install_default().ok();

    let weights = Tensors::read(&cfg.model.weights).context("reading the weights")?;
    let c = &weights.config;
    if c.features != ORDER_FEATURES || c.channels != chud_engine::features::CHANNELS || c.globals != chud_engine::features::GLOBALS || c.context != chud_engine::features::CONTEXT || p.entry_mark >= c.marks || p.exit_mark >= c.marks || p.fill >= c.fills {
        bail!("the weights do not fit the engine's inputs: {c:?}");
    }
    let model = Model::load(&weights, 2 * OFFSETS)?;
    let signer = Arc::new(Signer::load(&cfg.kalshi.key_file, &cfg.kalshi.key_id)?);
    let rest = Arc::new(Rest::new(&cfg, signer.clone())?);
    let settings = Settings { fills: c.fills, size: (p.size * 100.0).round() as i64, max_position: (p.max_position * 100.0).round() as i64, fill: p.fill, entry_mark: p.entry_mark, exit_mark: p.exit_mark, margin: p.margin, place: p.place,
                              band: p.band.map(|[lo, hi]| ((lo * 20.0).round() as i32, (hi * 20.0).round() as i32)) };
    let run_id = format!("{:x}", now_us() / US);
    if let Some(r) = &cfg.record {
        record::start(r, &run_id);
    }
    log("start", json!({"run": run_id, "mode": if live { "live" } else { "paper" }, "size": p.size, "max_position": p.max_position, "delay_ms": p.delay_ms, "max_hold_s": p.max_hold_s, "fill": p.fill, "entry_mark": p.entry_mark, "exit_mark": p.exit_mark, "margin": p.margin, "skip_last_s": p.skip_last_s, "place": p.place, "band": p.band, "max_orders_per_market": cfg.risk.max_orders_per_market, "model": format!("{c:?}")}));

    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build()?;
    let (tx, rx) = mpsc::channel();
    let (tickers_tx, tickers_rx) = watch::channel(Vec::new());
    rt.spawn(feed::kalshi_data(cfg.clone(), signer.clone(), tickers_rx, tx.clone()));
    rt.spawn(feed::kalshi_user(cfg.clone(), signer.clone(), tx.clone()));
    rt.spawn(feed::coinbase(cfg.clone(), tx.clone()));
    rt.spawn(follow_markets(cfg.clone(), rest.clone(), tickers_tx, tx.clone()));
    let stop = tx.clone();
    rt.spawn(async move {
        let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).unwrap();
        tokio::select! { _ = term.recv() => {}, _ = tokio::signal::ctrl_c() => {} }
        let _ = stop.send(Msg::Stop);
    });

    let mut e = Engine {
        cfg: cfg.clone(), live, settings, world: World::default(), model, markets: HashMap::new(), up: HashMap::new(), rest, rt: rt.handle().clone(), tx, tokens: 0.0, refilled: now_us(), seq: 0, run_id,
        halted: None, index_recv: 0, batch_recv: None, react: Vec::new(), decide: Vec::new(), balance: None, shard_usd: None, start_equity: None, closed_pnl: 0.0, positions: HashMap::new(), sync_positions: live, last_status: now_us(), last_check: 0, dump_due: false, strays: HashSet::new(), paper_delay: (cfg.paper.round_trip_ms * 1000.0) as i64,
    };
    loop {
        let mut stop = match rx.recv_timeout(Duration::from_millis(20)) {
            Ok(m) => e.apply(m),
            Err(RecvTimeoutError::Timeout) => false,
            Err(RecvTimeoutError::Disconnected) => true,
        };
        // Everything that has arrived is applied before deciding: only the newest state is worth scoring.
        while let Ok(m) = rx.try_recv() {
            stop |= e.apply(m);
        }
        if stop {
            break;
        }
        e.act();
        e.housekeeping();
    }
    e.shutdown(&rx);
    record::flush(Duration::from_secs(3));
    Ok(())
}
