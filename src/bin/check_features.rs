//! Replay the synthetic markets of `tools/golden_features.py` through the live feature code and compare with
//! the inputs the predictor's own code built from the same messages.
//!
//!     cargo run --release --bin check_features -- weights/golden_mid weights/golden_tail

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{ensure, Context, Result};
use chud_engine::features::{Market, CHANNELS, CONTEXT, GLOBALS, ORDER_FEATURES};
use chud_engine::series::World;
use serde_json::Value;

const NAMES: [(usize, &str); 12] = [
    (0, "level prices"), (20, "level sizes"), (40, "gap"), (41, "age"), (42, "index"), (46, "flow"), (48, "spot"), (57, "spot live"),
    (58, "futures"), (64, "futures live"), (65, "globals"), (65 + GLOBALS, "order features"),
];

fn check(base: &str) -> Result<bool> {
    let base = PathBuf::from(base);
    let v: Value = serde_json::from_slice(&std::fs::read(base.with_extension("json")).with_context(|| format!("reading {}.json", base.display()))?)?;
    let bin = std::fs::read(base.with_extension("bin"))?;
    let want: Vec<f32> = bin.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    let rows: Vec<u64> = v["rows"].as_array().unwrap().iter().map(|r| r.as_u64().unwrap()).collect();
    let orders: Vec<(usize, f32, i32)> = v["orders"].as_array().unwrap().iter().map(|o| (o[0].as_u64().unwrap() as usize, o[1].as_f64().unwrap() as f32, o[2].as_i64().unwrap() as i32)).collect();
    let delay = v["delay_ms"].as_f64().unwrap() as f32;
    ensure!(v["channels"] == CHANNELS && v["context"] == CONTEXT && v["globals"] == GLOBALS, "the predictor's input shape differs");
    let per = CHANNELS * CONTEXT + GLOBALS + orders.len() * ORDER_FEATURES;
    ensure!(want.len() == rows.len() * per, "{}.bin has the wrong size", base.display());
    let at: HashMap<u64, usize> = rows.iter().enumerate().map(|(k, &r)| (r, k)).collect();

    let mut world = World::default();
    let mut market = Market::new(v["open_us"].as_i64().unwrap(), v["strike"].as_f64().unwrap());
    let mut got = vec![0f32; per];
    let mut held: Option<(u64, Vec<f32>)> = None;          // the newest row's inputs, compared once it is final
    let (mut worst, mut compared, mut renders, mut spent) = ([0f32; NAMES.len()], 0, 0u32, 0.0);
    let (mut off, mut total) = ([0u32; NAMES.len()], [0u32; NAMES.len()]);
    let i = |x: &Value| x.as_i64().unwrap();
    let f = |x: &Value| x.as_f64().unwrap();
    let levels = |x: &Value| -> Vec<(i32, i64)> { x.as_array().unwrap().iter().map(|l| (i(&l[0]) as i32, i(&l[1]))).collect() };
    let messages = v["messages"].as_array().unwrap();
    for m in messages {
        let before = market.events();
        match m[0].as_str().unwrap() {
            "trade" => market.trade(i(&m[1]), i(&m[2]), m[3].as_bool().unwrap()),
            "index" => world.index.push(i(&m[1]), i(&m[2]), f(&m[3])),
            kind @ ("spot" | "perp") => {
                let depth = m[7].as_array().map(|d| [f(&d[0]), f(&d[1]), f(&d[2]), f(&d[3])]);
                let series = if kind == "spot" { &mut world.spot } else { &mut world.perp };
                series.push(i(&m[1]), i(&m[2]), f(&m[3]), f(&m[4]), f(&m[5]), f(&m[6]), depth);
            }
            "snapshot" => market.snapshot(&world, i(&m[1]), i(&m[2]), &levels(&m[3]), &levels(&m[4])),
            "delta" => market.delta(&world, i(&m[1]), i(&m[2]), i(&m[3]) as usize, i(&m[4]) as i32, i(&m[5])),
            other => anyhow::bail!("unknown message {other}"),
        }
        if market.events() > before {
            // A row became final: what was rendered for it while pending must be what training saw.
            if let Some((row, mine)) = held.take().filter(|h| h.0 == before) {
                let w = &want[at[&row] * per..][..per];
                for (k, (a, b)) in mine.iter().zip(w).enumerate() {
                    let channel = if k < CHANNELS * CONTEXT { k / CONTEXT } else { CHANNELS + k - CHANNELS * CONTEXT };
                    let group = NAMES.iter().rposition(|n| n.0 <= channel).unwrap();
                    worst[group] = worst[group].max((a - b).abs());
                    off[group] += ((a - b).abs() > 1e-5) as u32;
                    total[group] += 1;
                }
                compared += 1;
            }
        }
        // The pending row, if any, will be row number `events()`.
        if at.contains_key(&market.events()) && matches!(m[0].as_str(), Some("delta" | "snapshot" | "trade")) {
            let (ev, rest) = got.split_at_mut(CHANNELS * CONTEXT);
            let (glob, feats) = rest.split_at_mut(GLOBALS);
            let t = Instant::now();
            if market.render(ev, glob) {
                spent += t.elapsed().as_secs_f64();
                renders += 1;
                for (k, &(side, share, offset)) in orders.iter().enumerate() {
                    market.order_features(side, share, offset, delay, &mut feats[k * ORDER_FEATURES..][..ORDER_FEATURES]);
                }
                held = Some((market.events(), got.clone()));
            }
        }
    }
    println!("{}: {} messages, {} rows final (the predictor has {}), {compared} of {} sampled rows compared, warm {}", base.display(), messages.len(), market.events(),
             v["events"], rows.len(), market.warm());
    for (k, n) in NAMES.iter().enumerate() {
        println!("  {:<15} largest difference {:.2e}, {} of {} values differ by more than 1e-5", n.1, worst[k], off[k], total[k]);
    }
    println!("  render: {:.1} us each", 1e6 * spent / renders.max(1) as f64);
    let rows_match = market.events() + 1 >= v["events"].as_u64().unwrap();
    // Stored values were rounded to float16, and numpy's logarithm and ours can differ in the last bit, so now
    // and then a value rounds the other way. That moves an input by a float16 step (below 2e-3 after scaling),
    // or by 0.01 for a size behind the best price, which is then rounded again to a twentieth. Anything larger,
    // or more than one value in a thousand, is a real difference.
    let rare = off.iter().zip(&total).all(|(&o, &t)| o as f64 <= 1e-3 * t as f64);
    Ok(rows_match && compared == rows.len() && rare && worst.iter().all(|&d| d <= 0.0101))
}

fn main() -> Result<()> {
    let mut ok = true;
    for base in std::env::args().skip(1) {
        ok &= check(&base)?;
    }
    ensure!(ok, "the live features differ from the predictor's");
    println!("the live features match the predictor's");
    Ok(())
}
