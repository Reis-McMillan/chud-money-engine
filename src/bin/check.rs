//! Compare the CUDA graphs with PyTorch on an exported reference pair, and time them.
//!
//!     cargo run --release --bin check -- weights/random_m [runs]

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{ensure, Result};
use chud_engine::{Model, Tensors};

fn worst(got: &[f32], want: &[f32]) -> (f32, f32) {
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    let diff = got.iter().zip(want).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    (diff, scale)
}

fn timings(label: &str, runs: usize, mut f: impl FnMut() -> Result<()>) -> Result<()> {
    for _ in 0..200 {
        f()?;
    }
    let mut us = Vec::with_capacity(runs);
    for _ in 0..runs {
        let t = Instant::now();
        f()?;
        us.push(t.elapsed().as_secs_f64() * 1e6);
    }
    us.sort_by(|a, b| a.total_cmp(b));
    let q = |p: f64| us[((runs - 1) as f64 * p) as usize];
    println!("{label}: p50 {:.0} us  p90 {:.0}  p99 {:.0}  p99.9 {:.0}  max {:.0}  (n={runs})", q(0.5), q(0.9), q(0.99), q(0.999), us[runs - 1]);
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let base = PathBuf::from(args.next().expect("usage: check <weights base path> [runs]"));
    let runs: usize = args.next().map(|s| s.parse()).transpose()?.unwrap_or(5000);
    let weights = Tensors::read(&base.with_extension("weights"))?;
    let reference = Tensors::read(&base.with_extension("ref"))?;
    let orders = reference.shape("orders")?[0];
    println!("{:?}", weights.config);

    let t = Instant::now();
    let mut model = Model::load(&weights, orders)?;
    println!("loaded in {:.0} ms, {orders} orders per run", t.elapsed().as_secs_f64() * 1e3);
    model.events().copy_from_slice(reference.get("events")?);
    model.glob().copy_from_slice(reference.get("glob")?);
    model.orders().copy_from_slice(reference.get("orders")?);
    model.run()?;
    let (dz, sz) = worst(model.z(), reference.get("z")?);
    let (dout, sout) = worst(model.out(), reference.get("out")?);
    println!("encoded book: max abs difference {dz:.2e} (values up to {sz:.2})");
    println!("order scores: max abs difference {dout:.2e} (values up to {sout:.2})");
    let full = model.out().to_vec();
    model.run_head()?;
    let (dhead, _) = worst(model.out(), &full);
    println!("head graph against full graph: {dhead:.2e}");
    // The kernels multiply in half precision; the reference is float32.
    let tol = 5e-3;
    ensure!(dz <= tol * sz.max(1.0) && dout <= tol * sout.max(1.0) && dhead == 0.0, "the kernels disagree with PyTorch");

    timings("full graph", runs, || model.run())?;
    timings("head graph", runs, || model.run_head())?;
    println!("per kernel:");
    model.profile(200);
    Ok(())
}
