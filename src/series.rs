//! What the engine has heard from outside Kalshi's book, in order of arrival: the BRTI index and the best
//! quotes of Coinbase spot and futures. Lookups are "the newest value that had arrived by time t", as in
//! `chud_predictor.dataset.extra_columns`. Times are µs since the epoch.

use std::collections::VecDeque;

pub const US: i64 = 1_000_000;
/// A Coinbase quote older than this is treated as missing.
pub const STALE_US: i64 = 3 * US;

/// Basis points between two prices.
pub fn bp(a: f64, b: f64) -> f64 {
    1e4 * (a / b).ln()
}

/// BRTI values. A message that is older news than one already seen is dropped.
#[derive(Default)]
pub struct IndexSeries {
    rows: VecDeque<(i64, i64, f64)>,          // received, index time, value
    newest: i64,
}

impl IndexSeries {
    /// History kept: a market's volatility reaches back to five minutes before it opened.
    const KEEP_US: i64 = 1300 * US;

    pub fn push(&mut self, recv: i64, ts: i64, value: f64) {
        if !self.rows.is_empty() && ts < self.newest {
            return;
        }
        self.newest = ts;
        self.rows.push_back((recv, ts, value));
        while self.rows.front().is_some_and(|r| r.0 < recv - Self::KEEP_US) {
            self.rows.pop_front();
        }
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// The newest value that had arrived by `t`; the oldest kept if none had. NaN while empty.
    pub fn at(&self, t: i64) -> f64 {
        let i = self.rows.partition_point(|r| r.0 <= t);
        self.rows.get(i.saturating_sub(1)).map_or(f64::NAN, |r| r.2)
    }

    /// When the first value stamped at or after `ts` arrived, and whether an older one is kept too (if not,
    /// the history may start too late to tell).
    pub fn first_from(&self, ts: i64) -> Option<(i64, bool)> {
        let i = self.rows.partition_point(|r| r.1 < ts);
        self.rows.get(i).map(|r| (r.0, i > 0))
    }
}

/// One Coinbase product's best quote and near depth, merged from its ticker (no depth) and its book.
#[derive(Default)]
pub struct QuoteSeries {
    rows: VecDeque<Quote>,
    newest: i64,
    depth: [f64; 4],
}

#[derive(Clone, Copy, Debug)]
pub struct Quote {
    pub recv: i64,
    pub mid: f64,
    /// Share of the touch size on the bid, less a half.
    pub touch: f64,
    /// The same for the size within 1 and 5 basis points of the mid.
    pub near: [f64; 2],
}

fn share(x: f64, y: f64) -> f64 {
    if x + y > 0.0 { x / (x + y).max(1e-12) - 0.5 } else { 0.0 }
}

impl QuoteSeries {
    const KEEP_US: i64 = 70 * US;

    /// `depth`: bid and ask size within 1 bp, then within 5 bp, from a book message; `None` from a ticker,
    /// which keeps the last depth seen. A message older than one already seen is dropped, but its depth is
    /// still remembered, as the training data did.
    pub fn push(&mut self, recv: i64, ts: i64, bid: f64, ask: f64, bid_size: f64, ask_size: f64, depth: Option<[f64; 4]>) {
        if let Some(d) = depth {
            self.depth = d;
        }
        if !self.rows.is_empty() && ts < self.newest {
            return;
        }
        self.newest = ts;
        let d = self.depth;
        self.rows.push_back(Quote { recv, mid: (bid + ask) / 2.0, touch: share(bid_size, ask_size), near: [share(d[0], d[1]), share(d[2], d[3])] });
        while self.rows.front().is_some_and(|r| r.recv < recv - Self::KEEP_US) {
            self.rows.pop_front();
        }
    }

    /// The last quote received by `t` and how long before `t` that was.
    pub fn at(&self, t: i64) -> Option<(&Quote, i64)> {
        let i = self.rows.partition_point(|r| r.recv <= t);
        let q = self.rows.get(i.checked_sub(1)?)?;
        Some((q, t - q.recv))
    }

    /// The last quote received by `t`, if it was fresh then.
    pub fn fresh(&self, t: i64) -> Option<&Quote> {
        self.at(t).filter(|(_, age)| *age < STALE_US).map(|(q, _)| q)
    }
}

/// Everything shared between markets.
#[derive(Default)]
pub struct World {
    pub index: IndexSeries,
    pub spot: QuoteSeries,
    pub perp: QuoteSeries,
}
