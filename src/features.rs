//! The model's inputs, built live from feed messages.
//!
//! This reproduces, number for number, what training read: `chud_replay.touch_events`, the columns of
//! `chud_predictor.dataset`, `Store.inputs` and `orders.order_features`, for a model with all four extra input
//! groups (`seen`, `flow`, `spot`, `perp`). `tools/golden_features.py` and `src/bin/check_features.rs` hold the
//! two against each other.
//!
//! One row is one touch event: the book after an exchange millisecond that changed the best bid or ask, price
//! or size. Live, a millisecond is not known to be over until a later message arrives, so the newest row is
//! `pending`: it is rebuilt on every message of its millisecond and can be scored at once, and it becomes
//! final when the next millisecond starts.
//!
//! Units: time µs, prices $0.001, sizes 0.01 contract. Sides: 0 = yes, 1 = no.

use std::collections::VecDeque;
use std::sync::OnceLock;

use half::f16;

use crate::book::{Book, Touch, NO, YES};
use crate::series::{bp, World, US};

pub const CONTEXT: usize = 256;
pub const DEPTH: usize = 10;
pub const CHANNELS: usize = 65;
pub const GLOBALS: usize = 26;
pub const ORDER_FEATURES: usize = 12;
const WINDOW_S: f32 = 900.0;
const INDEX_LOOKBACK_S: [i64; 3] = [1, 5, 30];
const SPOT_LOOKBACK_US: [i64; 4] = [200_000, US, 5 * US, 30 * US];
const PERP_LOOKBACK_US: [i64; 3] = [200_000, US, 5 * US];
const FLOW_WINDOWS_US: [i64; 2] = [5 * US, 60 * US];
const VOL_WINDOWS_S: [usize; 2] = [60, 300];

// Channel layout of one event, as `Store.inputs` concatenates it.
const C_SIZE: usize = 20;       // 20: level sizes
const C_GAP: usize = 40;        // time since the previous event
const C_AGE: usize = 41;        // time before the origin
const C_FIXED: usize = 42;      // from here on a row's channels do not depend on the origin

/// The cache stored values as float16, clipped; the model saw them after that rounding.
fn stored(v: f64) -> f32 {
    f16::from_f64(v.clamp(-6e4, 6e4)).to_f32()
}

/// Round half to even, as torch.round.
fn round_even(v: f32) -> f32 {
    v.round_ties_even()
}

/// Tick size in $0.001 at a mid price: 0.1 cent below 10 and above 90 cents, else 1 cent.
fn tick(mid: f32) -> f32 {
    if mid < 100.0 || mid > 900.0 { 1.0 } else { 10.0 }
}

/// asinh(distance to the mid in ticks) / 2 for every distance, in half $0.001 from -1000 to 1000, per tick size
/// (10, then 1).
fn price_table() -> &'static [Vec<f32>; 2] {
    static TABLE: OnceLock<[Vec<f32>; 2]> = OnceLock::new();
    TABLE.get_or_init(|| [10.0f32, 1.0].map(|tk| (-2000..=2000).map(|d| (d as f32 / 2.0 / tk).asinh() / 2.0).collect()))
}

fn logit(p: f32) -> f32 {
    (p / (1.0 - p)).ln()
}

/// A plain fair value: distance to the strike in standard deviations of the time left, and how far its
/// probability is from the market's, in log odds.
fn odds(dist: f32, vol: f32, left: f32, p: f32) -> (f32, f32) {
    let z = dist / (vol * left.max(5.0).sqrt());
    let fair = (0.5 * libm::erfc(-(z as f64) / std::f64::consts::SQRT_2) as f32).clamp(0.001, 0.999);
    (z.asinh() / 2.0, (logit(fair) - logit(p)) / 3.0)
}

#[derive(Clone)]
struct Row {
    t: i32,                         // µs since the market opened
    bid: i16,
    ask: i16,
    price: [[f32; DEPTH]; 2],       // own side's level prices as the store unpacks them, 0 where empty
    size: [[f32; DEPTH]; 2],        // log1p(contracts), as the store holds them
    index: f32,                     // BRTI against the strike, bp
    vol: [f32; 2],
    flow_long: [f32; 4],
    spot: [f32; 9],
    perp: [f32; 6],
    live: [bool; 2],
    chan: [f32; CHANNELS],          // the channels from C_SIZE on, bar gap and age
}

/// BRTI volatility per root second over the last 60 s and 300 s, from squared one-second returns on a grid
/// that starts when the first index value of the market's history arrived.
#[derive(Default)]
struct Vol {
    anchor: Option<i64>,
    late: bool,                     // the history began after the grid should have
    points: usize,                  // grid points taken
    prev: f64,
    squares: VecDeque<f64>,         // the last 300 squared returns
    value: [f64; 2],
}

impl Vol {
    fn at(&mut self, w: &World, open_us: i64, now: i64, warm: &mut bool) -> [f64; 2] {
        if self.anchor.is_none() {
            let Some((recv, older)) = w.index.first_from(open_us - 300 * US) else { return [0.0; 2] };
            self.anchor = Some(recv);
            self.late = !older;
        }
        // A history that began late is as good once it fills the longest window.
        *warm = !self.late || self.squares.len() >= VOL_WINDOWS_S[1];
        let anchor = self.anchor.unwrap();
        let k = if now < anchor { 0 } else { ((now - anchor) / US) as usize + 1 };
        if k == self.points {
            return self.value;
        }
        for i in self.points..k {
            let v = w.index.at(anchor + i as i64 * US);
            if i > 0 {
                let r = bp(v, self.prev);
                self.squares.push_back(r * r);
                if self.squares.len() > VOL_WINDOWS_S[1] {
                    self.squares.pop_front();
                }
            }
            self.prev = v;
        }
        self.points = k;
        let n = self.squares.len();
        for (out, s) in self.value.iter_mut().zip(VOL_WINDOWS_S) {
            let sum: f64 = self.squares.iter().skip(n.saturating_sub(s)).sum();
            *out = (sum / (k - 1).clamp(1, s) as f64).sqrt();
        }
        self.value
    }
}

/// The last `CONTEXT` final rows, one array per channel. Every value is written twice, `CONTEXT` apart, so
/// that any run of `CONTEXT` consecutive rows is contiguous and `render` can copy it.
struct Ring {
    chan: Vec<f32>,                 // (CHANNELS, 2 * CONTEXT); the price, gap and age channels are unused
    price: Vec<i16>,                // (20, 2 * CONTEXT): twice the level's price in yes terms, 0 where empty
    t: Vec<f32>,                    // ms since the open
}

impl Ring {
    fn new() -> Self {
        Ring { chan: vec![0.0; CHANNELS * 2 * CONTEXT], price: vec![0; 2 * DEPTH * 2 * CONTEXT], t: vec![0.0; 2 * CONTEXT] }
    }

    fn price_code(r: &Row, c: usize) -> i16 {
        let (side, p) = (c / DEPTH, r.price[c / DEPTH][c % DEPTH] as i16);
        if p == 0 { 0 } else if side == YES { 2 * p } else { 2 * (1000 - p) }
    }

    /// Stores final row number `n`.
    fn push(&mut self, n: usize, r: &Row) {
        for at in [n % CONTEXT, n % CONTEXT + CONTEXT] {
            for c in 0..CHANNELS {
                self.chan[c * 2 * CONTEXT + at] = r.chan[c];
            }
            for c in 0..2 * DEPTH {
                self.price[c * 2 * CONTEXT + at] = Self::price_code(r, c);
            }
            self.t[at] = r.t as f32 / 1000.0;
        }
    }
}

/// One Kalshi market: its book, its last `CONTEXT` touch events and what is needed to extend them.
pub struct Market {
    open_us: i64,
    strike: f64,
    book: Book,
    /// The touch of the last final row.
    last: Touch,
    step: Option<(i64, bool)>,      // the exchange millisecond being applied, and whether it is a snapshot
    pending: Option<Box<Row>>,
    newest: Option<Box<Row>>,       // the last final row
    final_rows: u64,
    ring: Ring,
    // Trades: contracts takers bought and sold. `queue` holds those no final row has counted yet; `tape` all
    // of them by exchange time, with running totals.
    queue: Vec<(i64, i64, bool)>,
    tape: Vec<(i64, [i64; 2])>,     // (ts, totals up to and including this trade)
    vol: Vol,
    warm: bool,
}

impl Market {
    /// `open_us`: the market's open time; `strike`: its floor strike in dollars.
    pub fn new(open_us: i64, strike: f64) -> Self {
        Market {
            open_us, strike, book: Book::default(), last: Touch::default(), step: None, pending: None, newest: None, final_rows: 0, ring: Ring::new(), queue: Vec::new(), tape: Vec::new(), vol: Vol::default(), warm: true,
        }
    }

    /// A book snapshot: `(price, size)` levels per side. `ts` is the exchange's time, `recv` ours.
    pub fn snapshot(&mut self, w: &World, ts: i64, recv: i64, yes: &[(i32, i64)], no: &[(i32, i64)]) {
        self.begin(ts, true);
        self.book.clear();
        self.book.ready = true;
        for (side, levels) in [(YES, yes), (NO, no)] {
            for &(p, s) in levels {
                self.book.set(side, p, s);
            }
        }
        self.refresh(w, ts, recv);
    }

    /// A change of `delta` in the size at `price` on `side`. Ignored until a snapshot has come.
    pub fn delta(&mut self, w: &World, ts: i64, recv: i64, side: usize, price: i32, delta: i64) {
        self.begin(ts, false);
        if self.book.ready {
            self.book.add(side, price, delta);
        }
        self.refresh(w, ts, recv);
    }

    /// A public trade of `size`, stamped `ts` by the exchange. A trade counts towards the row of its own
    /// millisecond if it arrives before that row is final, else towards the next row.
    pub fn trade(&mut self, ts: i64, size: i64, taker_yes: bool) {
        self.queue.push((ts, size, taker_yes));
        let (at, side) = (self.tape.partition_point(|t| t.0 <= ts), !taker_yes as usize);
        let mut total = if at > 0 { self.tape[at - 1].1 } else { [0; 2] };
        total[side] += size;
        self.tape.insert(at, (ts, total));
        for later in &mut self.tape[at + 1..] {
            later.1[side] += size;
        }
        if let (Some(row), Some((step, _))) = (self.pending.as_deref_mut(), self.step) {
            let (flow, long) = (Self::flow(&self.queue, step), Self::flow_long(&self.tape, step));
            row.flow_long = long;
            row.chan[46] = flow[0] / 5.0;
            row.chan[47] = flow[1] / 5.0;
        }
    }

    /// Rows made final so far.
    pub fn events(&self) -> u64 {
        self.final_rows
    }

    /// Is there a full context to score. False too while the book is one-sided.
    pub fn ready(&self) -> bool {
        self.final_rows as usize + self.pending.is_some() as usize >= CONTEXT && self.origin().is_some_and(|r| r.bid > 0 && r.ask < 1000)
    }

    /// False while the index history is too short for this market's volatility inputs.
    pub fn warm(&self) -> bool {
        self.warm
    }

    /// The newest row's time since the open in µs, best yes bid and best yes ask.
    pub fn now(&self) -> Option<(i32, i32, i32)> {
        self.origin().map(|r| (r.t, r.bid as i32, r.ask as i32))
    }

    pub fn book(&self) -> &Book {
        &self.book
    }

    fn origin(&self) -> Option<&Row> {
        self.pending.as_deref().or(self.newest.as_deref())
    }

    /// A message stamped `ts` is about to be applied: if it starts a new step, the pending row is final.
    fn begin(&mut self, ts: i64, snapshot: bool) {
        if self.step == Some((ts, false)) && !snapshot {
            return;
        }
        if let (Some(row), Some((step, _))) = (self.pending.take(), self.step) {
            self.last = self.book.touch();
            self.queue.retain(|t| t.0 >= step + 1000);
            self.ring.push(self.final_rows as usize, &row);
            self.newest = Some(row);
            self.final_rows += 1;
        }
        self.step = Some((ts, snapshot));
    }

    /// After a change to the book: the step is a touch event if the touch differs from the last final row's.
    fn refresh(&mut self, w: &World, ts: i64, recv: i64) {
        let touch = self.book.touch();
        self.pending = (self.book.ready && touch != self.last).then(|| Box::new(self.row(w, ts, recv, touch)));
    }

    /// log1p(contracts) bought and sold by takers since the last final row, up to the end of millisecond `step`.
    fn flow(queue: &[(i64, i64, bool)], step: i64) -> [f32; 2] {
        let mut n = [0i64; 2];
        for &(ts, size, yes) in queue {
            if ts < step + 1000 {
                n[!yes as usize] += size;
            }
        }
        n.map(|v| stored((v as f64 / 100.0).ln_1p()))
    }

    /// The same over the last 5 s and 60 s.
    fn flow_long(tape: &[(i64, [i64; 2])], step: i64) -> [f32; 4] {
        let total = |before: i64| {
            let i = tape.partition_point(|t| t.0 < before);
            if i > 0 { tape[i - 1].1 } else { [0; 2] }
        };
        let upto = total(step + 1000);
        let mut out = [0.0; 4];
        for (k, window) in FLOW_WINDOWS_US.iter().enumerate() {
            let from = total(step + 1000 - window);
            for s in 0..2 {
                out[2 * k + s] = stored(((upto[s] - from[s]) as f64 / 100.0).ln_1p());
            }
        }
        out
    }

    fn row(&mut self, w: &World, ts: i64, now: i64, touch: Touch) -> Row {
        let mut r = Row {
            t: (ts - self.open_us) as i32, bid: touch.bid as i16, ask: touch.ask as i16, price: [[0.0; DEPTH]; 2], size: [[0.0; DEPTH]; 2],
            index: 0.0, vol: [0.0; 2], flow_long: [0.0; 4], spot: [0.0; 9], perp: [0.0; 6], live: [false; 2], chan: [0.0; CHANNELS],
        };
        // Levels, through the store's packing: prices exact to 12.7 cents below the best and to a cent beyond;
        // sizes exact at the best price and to a twentieth of a log unit behind it.
        for side in 0..2 {
            let levels: [(i32, i64); DEPTH] = self.book.top(side);
            let best = levels[0].0;
            for (l, &(p, s)) in levels.iter().enumerate() {
                if p > 0 {
                    let off = best - p;
                    let off = if off <= 127 { off as f32 } else { 130.0 + 10.0 * round_even((off - 130) as f32 / 10.0).clamp(0.0, 126.0) };
                    r.price[side][l] = best as f32 - off;
                }
                let v = stored((s as f64 / 100.0).ln_1p());
                r.size[side][l] = if l == 0 { v } else { round_even(v * 20.0).clamp(0.0, 255.0) / 20.0 };
                r.chan[C_SIZE + side * DEPTH + l] = r.size[side][l] / 5.0;
            }
        }

        // The index as it had arrived.
        let mut index = [0.0f32; 4];
        let brti = w.index.at(now);
        if brti.is_nan() {
            self.warm = false;
        } else {
            index[0] = stored(bp(brti, self.strike));
            for (k, s) in INDEX_LOOKBACK_S.iter().enumerate() {
                index[k + 1] = stored(bp(brti, w.index.at(now - s * US)));
            }
            r.vol = self.vol.at(w, self.open_us, now, &mut self.warm).map(stored);
        }
        r.index = index[0];
        for k in 0..4 {
            r.chan[C_FIXED + k] = index[k].asinh() / 2.0;
        }

        let flow = Self::flow(&self.queue, ts);
        r.flow_long = Self::flow_long(&self.tape, ts);
        r.chan[46] = flow[0] / 5.0;
        r.chan[47] = flow[1] / 5.0;

        // Coinbase spot: live if a quote is fresh now and one was fresh 30 s ago.
        let spot = w.spot.fresh(now).filter(|_| w.spot.fresh(now - SPOT_LOOKBACK_US[3]).is_some());
        if let Some(q) = spot {
            let back = |s: i64| w.spot.at(now - s).map_or(q.mid, |(old, _)| old.mid);
            let v = [
                bp(q.mid, self.strike), bp(q.mid, back(SPOT_LOOKBACK_US[0])), bp(q.mid, back(SPOT_LOOKBACK_US[1])), bp(q.mid, back(SPOT_LOOKBACK_US[2])),
                bp(q.mid, back(SPOT_LOOKBACK_US[3])), bp(q.mid, brti), q.touch, q.near[0], q.near[1],
            ];
            r.spot = v.map(stored);
            r.live[0] = true;
        }
        for k in 0..6 {
            r.chan[48 + k] = r.spot[k].asinh() / 2.0;
        }
        for k in 0..3 {
            r.chan[54 + k] = 2.0 * r.spot[6 + k];
        }
        r.chan[57] = r.live[0] as u8 as f32;

        // Coinbase futures: live if spot is, and both were fresh a minute ago too.
        let minute = (w.perp.fresh(now - 60 * US), w.spot.fresh(now - 60 * US));
        if let (Some(spot), Some(q), (Some(perp_old), Some(spot_old))) = (spot, w.perp.fresh(now), minute) {
            let back = |s: i64| w.perp.at(now - s).map_or(q.mid, |(old, _)| old.mid);
            let premium = bp(q.mid, spot.mid) - bp(perp_old.mid, spot_old.mid);
            let v = [bp(q.mid, back(PERP_LOOKBACK_US[0])), bp(q.mid, back(PERP_LOOKBACK_US[1])), bp(q.mid, back(PERP_LOOKBACK_US[2])), premium, q.touch, q.near[1]];
            r.perp = v.map(stored);
            r.live[1] = true;
        }
        for k in 0..4 {
            r.chan[58 + k] = r.perp[k].asinh() / 2.0;
        }
        for k in 0..2 {
            r.chan[62 + k] = 2.0 * r.perp[4 + k];
        }
        r.chan[64] = r.live[1] as u8 as f32;
        r
    }

    /// Writes the model's inputs for the newest row: `events` is (CHANNELS, CONTEXT), `glob` is GLOBALS.
    /// Returns false, writing nothing, without a full context.
    pub fn render(&self, events: &mut [f32], glob: &mut [f32]) -> bool {
        if self.final_rows as usize + (self.pending.is_some() as usize) < CONTEXT {
            return false;
        }
        assert!(events.len() == CHANNELS * CONTEXT && glob.len() == GLOBALS);
        let o = self.origin().unwrap();
        let (bid, ask) = (o.bid as f32, o.ask as f32);
        let mid = (bid + ask) / 2.0;
        let tk = tick(mid);
        let (table, twice_mid) = (&price_table()[(tk == 1.0) as usize], o.bid as i32 + o.ask as i32);
        // The final rows of the window sit side by side in the ring; a pending row goes after them.
        let m = CONTEXT - self.pending.is_some() as usize;
        let from = (self.final_rows as usize - 1) % CONTEXT + CONTEXT + 1 - m;
        let mut t = [0f32; CONTEXT];
        t[..m].copy_from_slice(&self.ring.t[from..from + m]);
        for c in 0..CHANNELS {
            let out = &mut events[c * CONTEXT..(c + 1) * CONTEXT];
            if c < C_SIZE {
                // Twice the distance to the mid is a whole number of $0.001: look its asinh up.
                let code = |v: i16| if v > 0 { table[(v as i32 - twice_mid + 2000) as usize] } else { 0.0 };
                for (x, &v) in out.iter_mut().zip(&self.ring.price[c * 2 * CONTEXT + from..][..m]) {
                    *x = code(v);
                }
                if let Some(p) = &self.pending {
                    out[m] = code(Ring::price_code(p, c));
                }
            } else if c != C_GAP && c != C_AGE {
                out[..m].copy_from_slice(&self.ring.chan[c * 2 * CONTEXT + from..][..m]);
                if let Some(p) = &self.pending {
                    out[m] = p.chan[c];
                }
            }
        }
        if let Some(p) = &self.pending {
            t[m] = p.t as f32 / 1000.0;
        }
        let t_last = t[CONTEXT - 1];
        for j in 0..CONTEXT {
            let gap = if j > 0 { t[j] - t[j - 1] } else { 0.0 };
            events[C_GAP * CONTEXT + j] = gap.max(0.0).ln_1p() / 3.0;
            events[C_AGE * CONTEXT + j] = (t_last - t[j]).max(0.0).ln_1p() / 5.0;
        }

        let left = WINDOW_S - o.t as f32 / 1e6;
        let p = (mid / 1000.0).clamp(0.001, 0.999);
        let ret = o.index;
        let vol = o.vol.map(|v| v.max(0.02));
        let spot_odds = odds(o.spot[0], vol[1], left, p);
        let index_odds = odds(ret, vol[1], left, p);
        let on = o.live[0] as u8 as f32;
        let g = [
            logit(p) / 3.0, left / WINDOW_S, left.max(1.0).ln() / 5.0, ((ask - bid) / tk).ln_1p(), (tk == 1.0) as u8 as f32,
            ret.asinh() / 3.0, ret / left.max(1.0).sqrt(), o.size[0][0] / 5.0 - o.size[1][0] / 5.0,
            vol[0].ln(), vol[1].ln(), index_odds.0, index_odds.1,
            o.flow_long[0] / 10.0, o.flow_long[1] / 10.0, o.flow_long[2] / 10.0, o.flow_long[3] / 10.0,
            on, o.spot[4].asinh() / 3.0, o.spot[5].asinh(), on * spot_odds.0, on * spot_odds.1,
            o.live[1] as u8 as f32, o.perp[1].asinh(), o.perp[2].asinh() / 2.0, o.perp[3].asinh(), 2.0 * o.perp[5],
        ];
        glob.copy_from_slice(&g);
        true
    }

    /// The model's inputs for one candidate buy order against the newest row, ORDER_FEATURES of them.
    /// `share`: the part of the level's size ahead of an order already resting, or negative for a new order.
    /// `offset`: ticks behind the side's best price. `delay_ms`: our round trip to the exchange.
    pub fn order_features(&self, side: usize, share: f32, offset: i32, delay_ms: f32, out: &mut [f32]) -> bool {
        let Some(o) = self.origin() else { return false };
        let (bid, ask) = (o.bid as f32, o.ask as f32);
        let tk = tick((bid + ask) / 2.0);
        let best = if side == YES { bid } else { 1000.0 - ask };
        let price = best - offset as f32 * tk;
        let depth = |s: usize, l: usize| o.size[s][l].exp_m1();
        let own: f32 = (0..DEPTH).filter(|&l| o.price[side][l] == price).map(|l| depth(side, l)).sum();
        let (front, other) = (depth(side, 0), depth(1 - side, 0));
        let new = share < 0.0;
        let sh = if new { 1.0 } else { share };
        out.copy_from_slice(&[
            side as f32, new as u8 as f32, sh, (sh * own).ln_1p() / 5.0, own.ln_1p() / 5.0, other.ln_1p() / 5.0, front / (front + other + 1e-6), offset as f32,
            delay_ms / 100.0, ((ask - bid) / tk).ln_1p(), (tk == 1.0) as u8 as f32, price / 1000.0,
        ]);
        true
    }
}

const _: () = assert!(NO == 1);
