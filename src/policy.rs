//! What to rest, given the model's scores: the "ladder" entry with the "peak" exit of the predictor's backtest
//! (`chud_predictor.strategy.exit_prices` and the wants of `rust/src/sim.rs`).
//!
//! For each side the model scores a new buy order at the best price and one, two and three ticks behind it.
//! An entry rests where the chance of a fill times the fill's value after selling 5 s later is highest, if that
//! is positive. A side that would reduce the position rests instead where the chance times the value against the
//! mid a second later is highest. Prices are in the side's own terms, $0.001.

pub const OFFSETS: usize = 4;
pub const FILLS: usize = 5;

/// The side's price to rest at, kept from one decision to the next: 0 for none.
#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub struct Rest(pub i32);

impl Rest {
    /// `gain[k]`: expected gain of an order `k` ticks behind `best`. The order stays where it is until another
    /// price beats it by `margin` of the gain, since moving gives up its place in the queue.
    pub fn update(&mut self, best: i32, tick: i32, gain: &[f32; OFFSETS], margin: f32) -> i32 {
        let (mut top, mut at) = (f32::NEG_INFINITY, 0);
        for (k, &g) in gain.iter().enumerate() {
            let g = if g.is_nan() { -1.0 } else { g };
            if g > top {
                (top, at) = (g, k);
            }
        }
        if top <= 0.0 {
            self.0 = 0;
        } else {
            let (off, rest) = ((best - self.0).div_euclid(tick), (best - self.0).rem_euclid(tick));
            let stays = self.0 != 0 && rest == 0 && (0..OFFSETS as i32).contains(&off) && gain[off as usize] >= top * (1.0 - margin);
            if !stays {
                self.0 = (best - at as i32 * tick).max(0);
            }
        }
        self.0
    }
}

/// Tick size in $0.001 from the best yes bid and ask.
pub fn tick(bid: i32, ask: i32) -> i32 {
    if bid + ask < 200 || bid + ask > 1800 { 1 } else { 10 }
}

/// An order a side should have resting.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Want {
    /// In the side's own terms, $0.001.
    pub price: i32,
    /// 0.01 contract.
    pub size: i64,
    /// Closes a position: must not buy more than that.
    pub exit: bool,
}

pub struct Settings {
    pub size: i64,
    pub max_position: i64,
    pub fill: usize,
    pub entry_mark: usize,
    pub exit_mark: usize,
    pub margin: f32,
}

/// Per market: where each side's entry and exit would rest.
#[derive(Default)]
pub struct Ladder {
    entry: [Rest; 2],
    exit: [Rest; 2],
}

impl Ladder {
    /// `out`: the model's output for 2 sides x OFFSETS new orders, side-major, each FILLS fill logits then the
    /// values. `position`: net yes contracts held, 0.01 contract. Returns what the yes bid and the no bid want.
    pub fn decide(&mut self, s: &Settings, out: &[f32], bid: i32, ask: i32, position: i64, quoting: bool) -> [Option<Want>; 2] {
        let width = out.len() / (2 * OFFSETS);
        let tk = tick(bid, ask);
        let best = [bid, 1000 - ask];
        let closes = [-position, position];
        let room = [position + s.size <= s.max_position, position - s.size >= -s.max_position];
        let mut want = [None; 2];
        for side in 0..2 {
            let (mut enter, mut leave) = ([0f32; OFFSETS], [0f32; OFFSETS]);
            for k in 0..OFFSETS {
                let o = &out[(side * OFFSETS + k) * width..][..width];
                let fill = 1.0 / (1.0 + (-o[s.fill]).exp());
                // A price that does not exist cannot be rested at.
                let real = best[side] - k as i32 * tk > 0;
                enter[k] = if real { fill * o[FILLS + s.entry_mark] } else { -1.0 };
                leave[k] = if real { fill * o[FILLS + s.exit_mark] } else { -1.0 };
            }
            let entry = self.entry[side].update(best[side], tk, &enter, s.margin);
            let exit = self.exit[side].update(best[side], tk, &leave, s.margin);
            let enter = (entry > 0 && room[side]).then_some(Want { price: entry, size: s.size, exit: false });
            let leave = (exit > 0 && closes[side] > 0).then_some(Want { price: exit, size: closes[side], exit: true });
            want[side] = match (leave, enter) {
                // One order does both jobs.
                (Some(l), Some(e)) if l.price == e.price => Some(Want { size: l.size.max(e.size), ..e }),
                (l, e) => l.or(e),
            }
            .filter(|_| quoting);
        }
        want
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rests_at_the_best_gain_and_stays_within_the_margin() {
        let mut r = Rest::default();
        assert_eq!(r.update(470, 10, &[0.1, 0.5, 0.2, 0.0], 0.1), 460);
        // Another price is better, but by less than the margin: stay.
        assert_eq!(r.update(470, 10, &[0.52, 0.5, 0.2, 0.0], 0.1), 460);
        assert_eq!(r.update(470, 10, &[0.6, 0.5, 0.2, 0.0], 0.1), 470);
        // The best price moved away: three ticks behind is still on the ladder, four is not.
        assert_eq!(r.update(500, 10, &[0.1, 0.1, 0.1, 0.1], 0.1), 470);
        assert_eq!(r.update(510, 10, &[0.1, 0.1, 0.1, 0.1], 0.1), 510);
        assert_eq!(r.update(510, 10, &[0.0, -0.1, f32::NAN, 0.0], 0.1), 0);
    }

    fn scores(entry: [[f32; 4]; 2], exit: [[f32; 4]; 2]) -> Vec<f32> {
        let mut out = vec![0.0; 2 * OFFSETS * 10];
        for side in 0..2 {
            for k in 0..OFFSETS {
                let o = &mut out[(side * OFFSETS + k) * 10..][..10];
                o[2] = 0.0;                                 // a fill chance of one half
                o[FILLS + 4] = entry[side][k] * 2.0;
                o[FILLS] = exit[side][k] * 2.0;
            }
        }
        out
    }

    #[test]
    fn exits_come_before_entries_and_respect_the_position() {
        let s = Settings { size: 1000, max_position: 10_000, fill: 2, entry_mark: 4, exit_mark: 0, margin: 0.1 };
        let out = scores([[0.3, 0.1, 0.0, 0.0], [-0.2; 4]], [[0.0, 0.4, 0.0, 0.0], [0.2, 0.0, 0.0, 0.0]]);
        let mut l = Ladder::default();
        // Flat: the yes bid enters at the best price; the no bid has no entry worth making and nothing to close.
        assert_eq!(l.decide(&s, &out, 470, 490, 0, true), [Some(Want { price: 470, size: 1000, exit: false }), None]);
        // Long 7 yes: the no bid closes them at its best exit price.
        assert_eq!(l.decide(&s, &out, 470, 490, 700, true)[1], Some(Want { price: 510, size: 700, exit: true }));
        // Short 7 (long no): the yes bid closes at its exit price, a tick behind, not at its entry price.
        assert_eq!(l.decide(&s, &out, 470, 490, -700, true)[0], Some(Want { price: 460, size: 700, exit: true }));
        // At the position limit there is no entry; and nothing at all when not quoting.
        assert_eq!(l.decide(&s, &out, 470, 490, 9500, true)[0], None);
        assert_eq!(l.decide(&s, &out, 470, 490, 0, false), [None, None]);
    }
}
