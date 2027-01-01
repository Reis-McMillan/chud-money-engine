//! What to rest, given the model's scores: the "ladder" entry with the "peak" exit of the predictor's backtest
//! (`chud_predictor.strategy.exit_prices` and the wants of `rust/src/sim.rs`).
//!
//! For each side the model scores a new buy order at the best price and one, two and three ticks behind it.
//! An entry rests where the chance of a fill times the fill's value (which value is a setting: `exit5` for the
//! model of 1 Jan) is highest, if that is positive. A side that would reduce the position rests instead where the chance times the value against the
//! mid a second later is highest. Prices are in the side's own terms, $0.001.
//!
//! Two options of `exit_prices`, for entries only: `place`, a gain an order must reach to be sent (it then stays
//! while its gain is above zero), and `band`, outside which no entry rests.

pub const OFFSETS: usize = 4;

/// The side's price to rest at, kept from one decision to the next: 0 for none.
#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub struct Rest(pub i32);

impl Rest {
    /// `gain[k]`: expected gain of an order `k` ticks behind `best`. The order stays where it is until another
    /// price beats it by `margin` of the gain, since moving gives up its place in the queue. With `place`, an
    /// order is first sent only at a gain of at least that, and then stays while its gain is above zero.
    pub fn update(&mut self, best: i32, tick: i32, gain: &[f32; OFFSETS], margin: f32, place: f32) -> i32 {
        let (mut top, mut at) = (f32::NEG_INFINITY, 0);
        for (k, &g) in gain.iter().enumerate() {
            let g = if g.is_nan() { -1.0 } else { g };
            if g > top {
                (top, at) = (g, k);
            }
        }
        if top <= 0.0 || (self.0 == 0 && top < place) {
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
    /// Fill horizons of the weights: each order's output is this many fill logits, then the values.
    pub fills: usize,
    pub size: i64,
    pub max_position: i64,
    pub fill: usize,
    pub entry_mark: usize,
    pub exit_mark: usize,
    pub margin: f32,
    /// Gain, in cents, an entry must reach to be sent.
    pub place: f32,
    /// No entry while twice the yes mid ($0.001) is outside this.
    pub band: Option<(i32, i32)>,
}

/// Per market: where each side's entry and exit would rest.
#[derive(Default)]
pub struct Ladder {
    entry: [Rest; 2],
    exit: [Rest; 2],
}

impl Ladder {
    /// `out`: the model's output for 2 sides x OFFSETS new orders, side-major, each `s.fills` fill logits then the
    /// values. `position`: net yes contracts held, 0.01 contract. Returns what the yes bid and the no bid want.
    pub fn decide(&mut self, s: &Settings, out: &[f32], bid: i32, ask: i32, position: i64, quoting: bool) -> [Option<Want>; 2] {
        let width = out.len() / (2 * OFFSETS);
        let tk = tick(bid, ask);
        let best = [bid, 1000 - ask];
        let closes = [-position, position];
        let room = [position + s.size <= s.max_position, position - s.size >= -s.max_position];
        let outside = s.band.is_some_and(|(lo, hi)| bid + ask < lo || bid + ask > hi);
        let mut want = [None; 2];
        for side in 0..2 {
            let (mut enter, mut leave) = ([0f32; OFFSETS], [0f32; OFFSETS]);
            for k in 0..OFFSETS {
                let o = &out[(side * OFFSETS + k) * width..][..width];
                let fill = 1.0 / (1.0 + (-o[s.fill]).exp());
                // A price that does not exist cannot be rested at.
                let real = best[side] - k as i32 * tk > 0;
                enter[k] = if real && !outside { fill * o[s.fills + s.entry_mark] } else { -1.0 };
                leave[k] = if real { fill * o[s.fills + s.exit_mark] } else { -1.0 };
            }
            let entry = self.entry[side].update(best[side], tk, &enter, s.margin, s.place);
            let exit = self.exit[side].update(best[side], tk, &leave, s.margin, 0.0);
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

    const FILLS: usize = 5;

    #[test]
    fn rests_at_the_best_gain_and_stays_within_the_margin() {
        let mut r = Rest::default();
        assert_eq!(r.update(470, 10, &[0.1, 0.5, 0.2, 0.0], 0.1, 0.0), 460);
        // Another price is better, but by less than the margin: stay.
        assert_eq!(r.update(470, 10, &[0.52, 0.5, 0.2, 0.0], 0.1, 0.0), 460);
        assert_eq!(r.update(470, 10, &[0.6, 0.5, 0.2, 0.0], 0.1, 0.0), 470);
        // The best price moved away: three ticks behind is still on the ladder, four is not.
        assert_eq!(r.update(500, 10, &[0.1, 0.1, 0.1, 0.1], 0.1, 0.0), 470);
        assert_eq!(r.update(510, 10, &[0.1, 0.1, 0.1, 0.1], 0.1, 0.0), 510);
        assert_eq!(r.update(510, 10, &[0.0, -0.1, f32::NAN, 0.0], 0.1, 0.0), 0);
    }

    #[test]
    fn an_order_is_sent_at_the_placing_gain_and_kept_above_zero() {
        // The cases of the predictor's `test_an_order_needs_more_gain_to_be_sent_than_to_stay`.
        let mut r = Rest::default();
        assert_eq!(r.update(470, 10, &[0.03, 0.0, 0.0, 0.0], 0.1, 0.05), 0);
        assert_eq!(r.update(470, 10, &[0.06, 0.0, 0.0, 0.0], 0.1, 0.05), 470);
        assert_eq!(r.update(470, 10, &[0.01, 0.0, 0.0, 0.0], 0.1, 0.05), 470);
        assert_eq!(r.update(470, 10, &[0.0, 0.0, 0.0, 0.0], 0.1, 0.05), 0);
        assert_eq!(r.update(470, 10, &[0.01, 0.0, 0.0, 0.0], 0.1, 0.05), 0);
    }

    #[test]
    fn no_entry_outside_the_band_but_exits_still_rest() {
        let s = Settings { fills: FILLS, size: 100, max_position: 1000, fill: 2, entry_mark: 4, exit_mark: 0, margin: 0.1, place: 0.0, band: Some((200, 1800)) };
        let out = scores([[0.3, 0.1, 0.0, 0.0], [-0.2; 4]], [[0.0; 4], [0.2, 0.0, 0.0, 0.0]]);
        let mut l = Ladder::default();
        assert_eq!(l.decide(&s, &out, 470, 490, 0, true)[0], Some(Want { price: 470, size: 100, exit: false }));
        // Mid 95 cents: the entry goes, and an order resting there loses its price.
        assert_eq!(l.decide(&s, &out, 940, 960, 0, true), [None, None]);
        assert_eq!(l.decide(&s, &out, 940, 960, 300, true), [None, Some(Want { price: 40, size: 300, exit: true })]);
        // The band's own edges are inside it.
        assert_eq!(l.decide(&s, &out, 890, 910, 0, true)[0], Some(Want { price: 890, size: 100, exit: false }));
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
    fn the_values_follow_as_many_fill_logits_as_the_weights_have() {
        // Four fill horizons and six values, as in the model of 1 Jan: entry on the sixth value, exit on the first.
        let s = Settings { fills: 4, size: 100, max_position: 1000, fill: 1, entry_mark: 5, exit_mark: 0, margin: 0.2, place: 0.0, band: None };
        let mut out = vec![0.0; 2 * OFFSETS * 10];
        out[4 + 5] = 0.6;                                   // yes, best price: worth entering
        out[OFFSETS * 10 + 10 + 4] = 0.4;                   // no, a tick behind: worth exiting at
        let mut l = Ladder::default();
        assert_eq!(l.decide(&s, &out, 470, 490, 0, true), [Some(Want { price: 470, size: 100, exit: false }), None]);
        assert_eq!(l.decide(&s, &out, 470, 490, 300, true)[1], Some(Want { price: 500, size: 300, exit: true }));
    }

    #[test]
    fn exits_come_before_entries_and_respect_the_position() {
        let s = Settings { fills: FILLS, size: 1000, max_position: 10_000, fill: 2, entry_mark: 4, exit_mark: 0, margin: 0.1, place: 0.0, band: None };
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
