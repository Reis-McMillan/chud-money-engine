//! The order model on the GPU: weights exported by `tools/export.py`, run through the CUDA graphs in
//! `cuda/model.cu`.

pub mod book;
pub mod clock;
pub mod config;
pub mod features;
pub mod feed;
pub mod own;
pub mod policy;
pub mod record;
pub mod kalshi;
pub mod series;

use std::collections::BTreeMap;
use std::ffi::{c_char, c_int, CStr};
use std::path::Path;

use anyhow::{anyhow, bail, ensure, Context, Result};
use serde::Deserialize;

/// A `CHUDW001` file: a JSON header and named float32 tensors.
pub struct Tensors {
    pub config: Config,
    index: BTreeMap<String, Entry>,
    data: Vec<f32>,
}

#[derive(Deserialize)]
struct Entry {
    shape: Vec<usize>,
    offset: usize,
}

#[derive(Deserialize)]
struct Header {
    config: Config,
    tensors: BTreeMap<String, Entry>,
}

/// The model's shape, as `tools/export.py` writes it.
#[derive(Deserialize, Clone, Debug)]
pub struct Config {
    pub channels: usize,
    pub globals: usize,
    pub context: usize,
    pub extras: Vec<String>,
    pub width: usize,
    pub layers: usize,
    pub heads: usize,
    pub head_width: usize,
    pub features: usize,
    /// Fill horizons: the first `fills` outputs per order are logits of the share filled within each.
    pub fills: usize,
    /// The remaining outputs: the value of a fill in cents at each mark.
    pub marks: usize,
    pub fill_ms: Vec<u32>,
}

impl Tensors {
    pub fn read(path: &Path) -> Result<Tensors> {
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        ensure!(bytes.len() >= 16 && &bytes[..8] == b"CHUDW001", "{}: not a CHUDW001 file", path.display());
        let n = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
        ensure!(bytes.len() >= 16 + n, "{}: truncated header", path.display());
        let header: Header = serde_json::from_slice(&bytes[16..16 + n])?;
        let body = &bytes[16 + n..];
        ensure!(body.len() % 4 == 0, "{}: data is not whole floats", path.display());
        let data: Vec<f32> = body.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        for (name, e) in &header.tensors {
            ensure!(e.offset + e.shape.iter().product::<usize>() <= data.len(), "{}: tensor {name} runs past the end", path.display());
        }
        Ok(Tensors { config: header.config, index: header.tensors, data })
    }

    pub fn get(&self, name: &str) -> Result<&[f32]> {
        let e = self.index.get(name).ok_or_else(|| anyhow!("no tensor {name}"))?;
        Ok(&self.data[e.offset..e.offset + e.shape.iter().product::<usize>()])
    }

    pub fn shape(&self, name: &str) -> Result<&[usize]> {
        Ok(&self.index.get(name).ok_or_else(|| anyhow!("no tensor {name}"))?.shape)
    }
}

/// Parameter names in the order `cuda/model.cu` reads them.
fn parameter_order(layers: usize) -> Vec<String> {
    let mut prefixes: Vec<String> = vec!["enc.embed".into()];
    for i in 0..3 {
        for part in ["norm", "conv", "mix"] {
            prefixes.push(format!("enc.stem.{i}.{part}"));
        }
    }
    prefixes.extend(["enc.glob.0".into(), "enc.glob.2".into(), "enc.pos".into()]);
    for i in 0..layers {
        for part in ["n1", "qkv", "out", "n2", "mlp.0", "mlp.2"] {
            prefixes.push(format!("enc.blocks.{i}.{part}"));
        }
    }
    prefixes.extend(["enc.norm", "pool", "order", "mlp.0", "mlp.1", "mlp.3", "out"].map(String::from));
    prefixes
        .into_iter()
        .flat_map(|p| if p == "enc.pos" { vec![p] } else { vec![format!("{p}.weight"), format!("{p}.bias")] })
        .collect()
}

#[repr(C)]
struct CmeConfig {
    channels: c_int,
    globals: c_int,
    context: c_int,
    width: c_int,
    layers: c_int,
    heads: c_int,
    head_width: c_int,
    features: c_int,
    outputs: c_int,
    max_orders: c_int,
}

#[repr(C)]
struct CmeModel {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn cme_create(config: *const CmeConfig, weights: *const f32, n: usize, err: *mut c_char, err_len: usize) -> *mut CmeModel;
    fn cme_destroy(m: *mut CmeModel);
    fn cme_events(m: *mut CmeModel) -> *mut f32;
    fn cme_glob(m: *mut CmeModel) -> *mut f32;
    fn cme_orders(m: *mut CmeModel) -> *mut f32;
    fn cme_out(m: *mut CmeModel) -> *const f32;
    fn cme_z(m: *mut CmeModel) -> *const f32;
    fn cme_run(m: *mut CmeModel, graph: c_int) -> c_int;
    fn cme_profile(m: *mut CmeModel, runs: c_int);
    fn cme_error(code: c_int) -> *const c_char;
}

/// The model on the GPU. Write the inputs into the buffers, call `run` or `run_head`, read `out`.
pub struct Model {
    raw: *mut CmeModel,
    pub config: Config,
    pub max_orders: usize,
}

// The model owns its stream and buffers; it is used from one thread at a time.
unsafe impl Send for Model {}

impl Model {
    /// `max_orders` candidate orders are scored on every run.
    pub fn load(weights: &Tensors, max_orders: usize) -> Result<Model> {
        let c = &weights.config;
        let mut flat = Vec::new();
        for name in parameter_order(c.layers) {
            flat.extend_from_slice(weights.get(&name)?);
        }
        let cfg = CmeConfig {
            channels: c.channels as c_int,
            globals: c.globals as c_int,
            context: c.context as c_int,
            width: c.width as c_int,
            layers: c.layers as c_int,
            heads: c.heads as c_int,
            head_width: c.head_width as c_int,
            features: c.features as c_int,
            outputs: (c.fills + c.marks) as c_int,
            max_orders: max_orders as c_int,
        };
        let mut err = [0 as c_char; 256];
        let raw = unsafe { cme_create(&cfg, flat.as_ptr(), flat.len(), err.as_mut_ptr(), err.len()) };
        if raw.is_null() {
            bail!("creating the model: {}", unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy());
        }
        Ok(Model { raw, config: c.clone(), max_orders })
    }

    /// (channels, context), channel-major.
    pub fn events(&mut self) -> &mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(cme_events(self.raw), self.config.channels * self.config.context) }
    }

    pub fn glob(&mut self) -> &mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(cme_glob(self.raw), self.config.globals) }
    }

    /// (max_orders, features).
    pub fn orders(&mut self) -> &mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(cme_orders(self.raw), self.max_orders * self.config.features) }
    }

    /// (max_orders, fills + marks): fill logits, then values in cents.
    pub fn out(&self) -> &[f32] {
        unsafe { std::slice::from_raw_parts(cme_out(self.raw), self.max_orders * (self.config.fills + self.config.marks)) }
    }

    /// The encoded book of the last `run`.
    pub fn z(&self) -> &[f32] {
        unsafe { std::slice::from_raw_parts(cme_z(self.raw), self.config.head_width) }
    }

    /// Encode the book in `events` and `glob` and score `orders`.
    pub fn run(&mut self) -> Result<()> {
        self.launch(0)
    }

    /// Score `orders` against the book of the last `run`.
    pub fn run_head(&mut self) -> Result<()> {
        self.launch(1)
    }

    /// Print the mean time per kind of kernel, from `runs` passes that wait after every kernel.
    pub fn profile(&mut self, runs: usize) {
        unsafe { cme_profile(self.raw, runs as c_int) }
    }

    fn launch(&mut self, graph: c_int) -> Result<()> {
        let code = unsafe { cme_run(self.raw, graph) };
        if code != 0 {
            bail!("CUDA: {}", unsafe { CStr::from_ptr(cme_error(code)) }.to_string_lossy());
        }
        Ok(())
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        unsafe { cme_destroy(self.raw) }
    }
}
