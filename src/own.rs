//! Our own orders in one market: at most one resting buy a side, the position they built, and when each part
//! of it was bought.
//!
//! The exchange tells us about an order three ways, in no fixed order: the reply to our request, the
//! `user_orders` feed and the `fill` feed. Each is applied when it comes; an order is matched by the
//! client order ID we gave it.

use std::collections::{HashSet, VecDeque};

use crate::book::Book;
use crate::feed::{FillMsg, OrderUpdate, Reply};

#[derive(Debug, Clone, PartialEq)]
pub enum Slot {
    Idle,
    /// Sent, not yet acknowledged.
    Creating { cid: String, price: i32, size: i64, exit: bool, sent: i64 },
    Resting(Order),
    /// A cancel was sent.
    Cancelling { order: Order, sent: i64 },
}

#[derive(Debug, Clone, PartialEq)]
pub struct Order {
    pub cid: String,
    pub id: String,
    /// In the side's own terms, $0.001.
    pub price: i32,
    /// 0.01 contract still resting.
    pub left: i64,
    pub exit: bool,
    /// Our estimate of the size ahead of us at this price, 0.01 contract; None until we have seen the order
    /// join the book.
    pub ahead: Option<f64>,
}

#[derive(Default)]
pub struct Own {
    pub slots: [Slot; 2],
    /// Net yes contracts, 0.01 contract.
    pub position: i64,
    /// The position as (when bought, size), oldest first.
    pub lots: VecDeque<(i64, i64)>,
    /// Paper trading: orders are not in the exchange's book, so the book says nothing about our queue.
    pub paper: bool,
    seen_fills: HashSet<(String, String)>,
    pub entries_sent: u32,
    pub fills: u32,
    pub bought: [i64; 2],
    /// Dollars received less dollars paid, counting a purchase of no as a sale of yes, and fees paid.
    pub cash_usd: f64,
    pub fees_usd: f64,
}

impl Default for Slot {
    fn default() -> Self {
        Slot::Idle
    }
}

impl Slot {
    pub fn cid(&self) -> Option<&str> {
        match self {
            Slot::Idle => None,
            Slot::Creating { cid, .. } => Some(cid),
            Slot::Resting(o) | Slot::Cancelling { order: o, .. } => Some(&o.cid),
        }
    }
}

impl Own {
    fn side_of(&self, cid: &str) -> Option<usize> {
        (0..2).find(|&s| self.slots[s].cid() == Some(cid))
    }

    pub fn idle(&self) -> bool {
        self.slots.iter().all(|s| *s == Slot::Idle)
    }

    /// The reply to a create.
    pub fn created(&mut self, r: &Reply) {
        let Some(s) = self.side_of(&r.client_order_id) else { return };
        if let Slot::Creating { cid, price, exit, .. } = &self.slots[s] {
            self.slots[s] = if r.http / 100 == 2 && r.remaining > 0 {
                Slot::Resting(Order { cid: cid.clone(), id: r.order_id.clone(), price: *price, left: r.remaining, exit: *exit, ahead: None })
            } else {
                Slot::Idle
            };
        }
    }

    /// The reply to a cancel. Not found means it was gone already: filled or cancelled.
    pub fn cancelled(&mut self, r: &Reply) {
        let Some(s) = self.side_of(&r.client_order_id) else { return };
        if let Slot::Cancelling { order, .. } = &self.slots[s] {
            self.slots[s] = if r.http / 100 == 2 || r.http == 404 { Slot::Idle } else { Slot::Resting(order.clone()) };
        }
    }

    /// An order's state from the `user_orders` feed.
    pub fn update(&mut self, u: &OrderUpdate) {
        let Some(s) = self.side_of(&u.client_order_id) else { return };
        if u.status != "resting" || u.remaining <= 0 {
            self.slots[s] = Slot::Idle;
            return;
        }
        match &mut self.slots[s] {
            // The feed can be ahead of the reply to our request.
            Slot::Creating { cid, price, exit, .. } => {
                self.slots[s] = Slot::Resting(Order { cid: cid.clone(), id: u.order_id.clone(), price: *price, left: u.remaining, exit: *exit, ahead: None });
            }
            Slot::Resting(o) | Slot::Cancelling { order: o, .. } => o.left = u.remaining,
            Slot::Idle => {}
        }
    }

    /// A fill. Returns false if it was seen before.
    pub fn fill(&mut self, f: &FillMsg) -> bool {
        if !self.seen_fills.insert((f.trade_id.clone(), f.order_id.clone())) {
            return false;
        }
        if let Some(s) = self.side_of(&f.client_order_id) {
            if let Slot::Resting(o) | Slot::Cancelling { order: o, .. } = &mut self.slots[s] {
                o.left -= f.size;
                o.ahead = Some(0.0);
                if o.left <= 0 {
                    self.slots[s] = Slot::Idle;
                }
            }
        }
        self.fills += 1;
        self.bought[!f.bought_yes as usize] += f.size;
        self.cash_usd += f.size as f64 / 100.0 * f.yes_price as f64 / 1000.0 * if f.bought_yes { -1.0 } else { 1.0 };
        self.fees_usd += f.fee_usd;
        self.buy(f.ts, if f.bought_yes { f.size } else { -f.size });
        true
    }

    /// Position and lots after buying `signed` (yes positive) at `ts`: a purchase against the position uses
    /// up its oldest lots first.
    fn buy(&mut self, ts: i64, signed: i64) {
        let mut left = signed.abs();
        if self.position != 0 && (self.position > 0) != (signed > 0) {
            while left > 0 {
                let Some(front) = self.lots.front_mut() else { break };
                let take = front.1.min(left);
                front.1 -= take;
                left -= take;
                if front.1 == 0 {
                    self.lots.pop_front();
                }
            }
        }
        if left > 0 {
            self.lots.push_back((ts, left));
        }
        self.position += signed;
    }

    /// The position as the exchange has it, when ours cannot be trusted (at the start, after a reconnect).
    pub fn set_position(&mut self, position: i64, now: i64) {
        if position != self.position {
            self.position = position;
            self.lots.clear();
            if position != 0 {
                self.lots.push_back((now, position.abs()));
            }
        }
    }

    /// Profit so far in dollars with the position valued at `yes_mid` ($0.001).
    pub fn pnl(&self, yes_mid: f64) -> f64 {
        self.cash_usd + self.position as f64 / 100.0 * yes_mid / 1000.0 - self.fees_usd
    }

    /// Contracts (0.01) held at least `hold` by `now`.
    pub fn due(&self, now: i64, hold: i64) -> i64 {
        self.lots.iter().take_while(|l| l.0 + hold <= now).map(|l| l.1).sum()
    }

    /// The book is about to change by `delta` at `price` on `side`, perhaps through one of our own orders
    /// (`cid`). Keeps each resting order's estimate of the size ahead of it: set when the order joins, and a
    /// decrease at its price is taken to come from ahead of it and behind it in proportion.
    pub fn book_change(&mut self, book: &Book, side: usize, price: i32, delta: i64, cid: Option<&str>) {
        if self.paper {
            return;
        }
        let level = book.size_at(side, price);
        if let Some(cid) = cid {
            if let Some(s) = self.side_of(cid) {
                if let (Slot::Resting(o) | Slot::Cancelling { order: o, .. }, true) = (&mut self.slots[s], delta > 0) {
                    o.ahead = Some(level as f64);
                }
            }
            return;
        }
        if let Slot::Resting(o) | Slot::Cancelling { order: o, .. } = &mut self.slots[side] {
            if let (Some(ahead), true, true) = (o.ahead, o.price == price, delta < 0) {
                let others = (level - o.left).max(1) as f64;
                o.ahead = Some((ahead + delta as f64 * (ahead / others).min(1.0)).max(0.0));
            }
        }
    }

    /// The share of the level ahead of a side's resting order, for `Market::order_features`.
    pub fn share(&self, book: &Book, side: usize) -> Option<f32> {
        let Slot::Resting(o) = &self.slots[side] else { return None };
        let others = (book.size_at(side, o.price) - o.left).max(1) as f64;
        Some((o.ahead? / others).clamp(0.0, 1.0) as f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fill(id: &str, cid: &str, yes: bool, price: i32, size: i64, ts: i64) -> FillMsg {
        FillMsg { ticker: "M".into(), trade_id: id.into(), order_id: "o".into(), client_order_id: cid.into(), bought_yes: yes, yes_price: price, size, taker: false, ts, fee_usd: 0.0 }
    }

    fn reply(cid: &str, http: u16, remaining: i64) -> Reply {
        Reply { ticker: "M".into(), client_order_id: cid.into(), http, order_id: "o".into(), filled: 0, remaining, error: String::new(), sent: 0, engine_ts: 0 }
    }

    #[test]
    fn an_order_lives_through_replies_feed_and_fills_in_any_order() {
        let mut own = Own::default();
        own.slots[0] = Slot::Creating { cid: "a".into(), price: 470, size: 1000, exit: false, sent: 0 };
        // The feed is first; the reply then changes nothing.
        own.update(&OrderUpdate { ticker: "M".into(), order_id: "o".into(), client_order_id: "a".into(), status: "resting".into(), remaining: 1000 });
        own.created(&reply("a", 201, 1000));
        assert!(matches!(&own.slots[0], Slot::Resting(o) if o.left == 1000 && o.id == "o"));
        assert!(own.fill(&fill("t1", "a", true, 470, 400, 10)));
        assert!(!own.fill(&fill("t1", "a", true, 470, 400, 10)), "a repeated fill counts once");
        assert!(matches!(&own.slots[0], Slot::Resting(o) if o.left == 600));
        assert!(own.fill(&fill("t2", "a", true, 470, 600, 20)));
        assert_eq!((own.slots[0].clone(), own.position), (Slot::Idle, 1000));
        // A rejected create frees the side; a cancel that finds nothing does too.
        own.slots[1] = Slot::Creating { cid: "b".into(), price: 510, size: 1000, exit: false, sent: 0 };
        own.created(&reply("b", 400, 0));
        assert_eq!(own.slots[1], Slot::Idle);
        own.slots[1] = Slot::Cancelling { order: Order { cid: "c".into(), id: "o".into(), price: 510, left: 5, exit: false, ahead: None }, sent: 0 };
        own.cancelled(&reply("c", 404, 0));
        assert_eq!(own.slots[1], Slot::Idle);
    }

    #[test]
    fn lots_are_used_oldest_first() {
        let mut own = Own::default();
        own.fill(&fill("1", "", true, 470, 300, 1_000_000));
        own.fill(&fill("2", "", true, 470, 500, 3_000_000));
        assert_eq!((own.due(6_000_000, 5_000_000), own.due(8_000_000, 5_000_000)), (300, 800));
        own.fill(&fill("3", "", false, 480, 400, 4_000_000));          // sells 4: all of the first lot, one of the second
        assert_eq!((own.position, own.lots.clone()), (400, VecDeque::from([(3_000_000, 400)])));
        own.fill(&fill("4", "", false, 480, 600, 5_000_000));          // through flat to short 2
        assert_eq!((own.position, own.lots.clone()), (-200, VecDeque::from([(5_000_000, 200)])));
    }

    #[test]
    fn the_queue_ahead_shrinks_with_the_level() {
        let (mut own, mut book) = (Own::default(), Book::default());
        book.set(0, 470, 5000);
        own.slots[0] = Slot::Resting(Order { cid: "a".into(), id: "o".into(), price: 470, left: 1000, exit: false, ahead: None });
        own.book_change(&book, 0, 470, 1000, Some("a"));               // our order joins behind 50 contracts
        book.add(0, 470, 1000);
        assert_eq!(own.share(&book, 0), Some(1.0));
        own.book_change(&book, 0, 470, 3000, None);                    // others join behind us
        book.add(0, 470, 3000);
        assert_eq!(own.share(&book, 0), Some(0.625));
        own.book_change(&book, 0, 470, -4000, None);                   // half of the others leave, from both ends alike
        book.add(0, 470, -4000);
        assert_eq!(own.share(&book, 0), Some(0.625));
    }
}
