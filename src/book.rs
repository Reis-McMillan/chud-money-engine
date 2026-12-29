//! Order books rebuilt from feed messages: Kalshi's (both sides are bids, on a dense price grid) and
//! Coinbase's. Ported from `chud-money-predictor/rust/src/{book,spot}.rs`, which built the training data.

use std::collections::BTreeMap;

pub const ONE: i32 = 1000;
const N: usize = ONE as usize + 1;
pub const YES: usize = 0;
pub const NO: usize = 1;

/// One Kalshi market. Prices in $0.001 (1..=999), sizes in 0.01 contract. A no bid at `q` is a yes offer
/// at `ONE - q`.
#[derive(Clone)]
pub struct Book {
    size: [Box<[i64; N]>; 2],
    /// Best bid per side, 0 if that side is empty.
    pub best: [i32; 2],
    /// Has a snapshot been applied.
    pub ready: bool,
    /// Deltas that took more than the level held: a sign of lost messages.
    pub underflows: u64,
}

impl Default for Book {
    fn default() -> Self {
        Book { size: [Box::new([0; N]), Box::new([0; N])], best: [0, 0], ready: false, underflows: 0 }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Touch {
    pub bid: i32,
    pub bid_size: i64,
    pub ask: i32,
    pub ask_size: i64,
}

impl Book {
    pub fn clear(&mut self) {
        for s in 0..2 {
            self.size[s].fill(0);
            self.best[s] = 0;
        }
    }

    pub fn set(&mut self, side: usize, price: i32, size: i64) {
        self.size[side][price as usize] = size.max(0);
        if size > 0 {
            self.best[side] = self.best[side].max(price);
        } else if price == self.best[side] {
            let mut p = price;
            while p > 0 && self.size[side][p as usize] == 0 {
                p -= 1;
            }
            self.best[side] = p;
        }
    }

    pub fn add(&mut self, side: usize, price: i32, delta: i64) {
        let new = self.size[side][price as usize] + delta;
        if new < 0 {
            self.underflows += 1;
        }
        self.set(side, price, new);
    }

    pub fn size_at(&self, side: usize, price: i32) -> i64 {
        self.size[side][price as usize]
    }

    /// Best yes bid and yes ask; the ask is `ONE` when no one offers.
    pub fn touch(&self) -> Touch {
        let (b, n) = (self.best[YES], self.best[NO]);
        Touch { bid: b, bid_size: self.size[YES][b as usize], ask: ONE - n, ask_size: self.size[NO][n as usize] }
    }

    /// Top non-empty levels of `side` as (own price, size), best first, padded with zeros.
    pub fn top<const K: usize>(&self, side: usize) -> [(i32, i64); K] {
        let mut out = [(0, 0); K];
        let (mut p, mut n) = (self.best[side], 0);
        while p > 0 && n < K {
            let s = self.size[side][p as usize];
            if s > 0 {
                out[n] = (p, s);
                n += 1;
            }
            p -= 1;
        }
        out
    }
}

/// Bid depth and ask depth are summed within these distances of the mid, in basis points.
pub const BANDS_BPS: [f64; 2] = [1.0, 5.0];

/// A Coinbase book. Sizes are set, not added; a snapshot replaces the whole book. Prices are integer cents.
#[derive(Default)]
pub struct SpotBook {
    bids: BTreeMap<i64, f64>,
    asks: BTreeMap<i64, f64>,
    ready: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpotQuote {
    pub bid: i64,
    pub ask: i64,
    pub bid_size: f64,
    pub ask_size: f64,
    /// `[bids, asks]` per band.
    pub depth: [[f64; 2]; 2],
}

impl SpotBook {
    /// Applies one whole message, `(is ask, price, size)` per level, and returns the book after it once a
    /// snapshot was seen. A book left crossed or one-sided yields nothing.
    pub fn apply(&mut self, snapshot: bool, levels: impl IntoIterator<Item = (bool, i64, f64)>) -> Option<SpotQuote> {
        if snapshot {
            self.bids.clear();
            self.asks.clear();
            self.ready = true;
        }
        for (ask, price, size) in levels {
            let side = if ask { &mut self.asks } else { &mut self.bids };
            if size > 0.0 {
                side.insert(price, size);
            } else {
                side.remove(&price);
            }
        }
        if !self.ready {
            return None;
        }
        let (&bid, &bid_size) = self.bids.last_key_value()?;
        let (&ask, &ask_size) = self.asks.first_key_value()?;
        if bid >= ask {
            return None;
        }
        let mid = (bid + ask) as f64 / 2.0;
        let mut depth = [[0.0; 2]; 2];
        for (k, bps) in BANDS_BPS.iter().enumerate() {
            let reach = mid * bps / 1e4;
            depth[k][0] = self.bids.range((mid - reach).ceil() as i64..).map(|(_, s)| s).sum();
            depth[k][1] = self.asks.range(..=(mid + reach).floor() as i64).map(|(_, s)| s).sum();
        }
        Some(SpotQuote { bid, ask, bid_size, ask_size, depth })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn touch_follows_both_sides() {
        let mut b = Book::default();
        b.set(YES, 470, 100);
        b.set(YES, 460, 50);
        b.set(NO, 510, 70);
        assert_eq!(b.touch(), Touch { bid: 470, bid_size: 100, ask: 490, ask_size: 70 });
        b.add(YES, 470, -100);
        assert_eq!(b.touch().bid, 460);
        b.add(NO, 520, 5);
        assert_eq!(b.touch().ask, 480);
        b.add(YES, 460, -60);
        assert_eq!((b.underflows, b.touch().bid), (1, 0));
        assert_eq!(b.top::<3>(NO), [(520, 5), (510, 70), (0, 0)]);
    }

    #[test]
    fn spot_messages_apply_whole_and_snapshots_replace() {
        let mut b = SpotBook::default();
        assert_eq!(b.apply(false, [(false, 5, 1.0)]), None);
        let q = b.apply(true, [(false, 1_000_000, 2.0), (false, 999_950, 3.0), (true, 1_000_100, 4.0), (true, 1_000_700, 5.0)]).unwrap();
        assert_eq!(q, SpotQuote { bid: 1_000_000, ask: 1_000_100, bid_size: 2.0, ask_size: 4.0, depth: [[5.0, 4.0], [5.0, 4.0]] });
        let q = b.apply(false, [(false, 1_000_000, 0.0)]).unwrap();
        assert_eq!((q.bid, q.bid_size), (999_950, 3.0));
        assert_eq!(b.apply(false, [(false, 1_000_200, 1.0)]), None);                    // crossed
        assert_eq!(b.apply(false, [(false, 1_000_200, 0.0)]).unwrap().bid, 999_950);
        let q = b.apply(true, [(false, 10, 1.0), (true, 12, 1.0)]).unwrap();
        assert_eq!((q.bid, q.ask), (10, 12));
    }
}
