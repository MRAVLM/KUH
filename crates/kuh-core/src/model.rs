//! KUH inference engine: hybrid attention (global + local sliding window) with
//! mixture-of-experts feed-forward layers, RoPE, GQA, quantized KV cache.

use crate::format::{self, TensorMeta};
use crate::tensor::{quantize_vec_for_cache, DType, Tensor};
use crate::tokenizer::{self, Tokenizer};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
#[cfg(feature = "disk")]
use std::fs::File;
#[cfg(feature = "disk")]
#[cfg(feature = "disk")]
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Config {
    pub vocab_size: usize,
    pub dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub ffn_dim: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub layer_types: Vec<String>,
    pub window: usize,
    pub rope_theta: f32,
    pub norm_eps: f32,
    pub max_seq: usize,
    #[serde(default)]
    pub name: String,
}

#[derive(Clone, Debug)]
pub struct GenOpts {
    pub max_new: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub repeat_penalty: f32,
    pub seed: u64,
    pub stop: Vec<String>,
}

impl Default for GenOpts {
    fn default() -> Self {
        GenOpts {
            max_new: 256,
            temperature: 0.7,
            top_p: 0.9,
            top_k: 40,
            repeat_penalty: 1.1,
            seed: 42,
            stop: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct GenOut {
    pub text: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub finish_reason: String,
    pub seconds: f64,
}

impl GenOut {
    pub fn tokens_per_sec(&self) -> f64 {
        if self.seconds > 0.0 {
            self.completion_tokens as f64 / self.seconds
        } else {
            0.0
        }
    }
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }
}

struct LayerPlan {
    wq: Arc<Tensor>,
    wk: Arc<Tensor>,
    wv: Arc<Tensor>,
    wo: Arc<Tensor>,
    router: Arc<Tensor>,
}

struct KvHead {
    k: Vec<i8>,
    v: Vec<i8>,
    ks: Vec<f32>,
    vs: Vec<f32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelStats {
    pub name: String,
    pub total_params: u64,
    pub active_params: u64,
    pub file_bytes: u64,
    pub quantized_tensors: usize,
    pub f32_tensors: usize,
    /// True when expert tensors stay in the model file and are read on demand.
    pub offload: bool,
    pub hot_experts: usize,
    pub cache_tensors: usize,
    pub disk_reads: u64,
    pub disk_bytes: u64,
}

/// Memory options for loading a model.
///
/// Default: every weight is loaded into RAM.
/// `low_ram`: expert weights stay in the `.kuh` file on disk and are read
/// per use through a small LRU cache; embeddings, attention, norms, routers
/// and the output head stay in RAM. `hot_experts` keeps the first N experts of
/// each layer resident too (a faster mode with slightly more RAM). Output is
/// the same in every mode; only memory and speed change.
#[derive(Clone, Debug)]
pub struct MemOpts {
    pub low_ram: bool,
    pub hot_experts: usize,
    pub cache_tensors: usize,
}

impl Default for MemOpts {
    fn default() -> Self {
        MemOpts { low_ram: false, hot_experts: 0, cache_tensors: 8 }
    }
}

#[cfg(feature = "disk")]
struct DiskStore {
    file: File,
    meta: HashMap<String, TensorMeta>,
    cache: HashMap<String, Arc<Tensor>>,
    order: VecDeque<String>,
    cap: usize,
    reads: u64,
    bytes: u64,
}

#[cfg(not(feature = "disk"))]
struct DiskStore {}

#[cfg(feature = "disk")]
impl DiskStore {
    fn read(&mut self, name: &str) -> Result<Arc<Tensor>, String> {
        if self.cap > 0 {
            if let Some(t) = self.cache.get(name) {
                let t = t.clone();
                if let Some(i) = self.order.iter().position(|n| n == name) {
                    self.order.remove(i);
                }
                self.order.push_back(name.to_string());
                return Ok(t);
            }
        }
        let m = self
            .meta
            .get(name)
            .ok_or_else(|| format!("model is missing tensor `{name}`"))?
            .clone();
        let mut buf = vec![0u8; m.nbytes];
        self.file
            .read_exact_at(&mut buf, m.offset)
            .map_err(|e| format!("read tensor {name}: {e}"))?;
        let t = Arc::new(Tensor { shape: m.shape, dtype: m.dtype, data: buf });
        self.reads += 1;
        self.bytes += m.nbytes as u64;
        if self.cap > 0 {
            if self.order.len() >= self.cap {
                if let Some(old) = self.order.pop_front() {
                    self.cache.remove(&old);
                }
            }
            self.order.push_back(name.to_string());
            self.cache.insert(name.to_string(), t.clone());
        }
        Ok(t)
    }
}

pub struct Model {
    pub cfg: Config,
    pub tok: Tokenizer,
    w: HashMap<String, Arc<Tensor>>,
    #[cfg(feature = "disk")]
    disk: Option<DiskStore>,
    mem: MemOpts,
    attn_norms: Vec<Vec<f32>>,
    ffn_norms: Vec<Vec<f32>>,
    final_norm: Vec<f32>,
    rope_inv: Vec<f32>,
    kv: Vec<KvHead>,
    layer_plans: Vec<LayerPlan>,
    file_bytes: u64,
    total_params: u64,
    quantized_tensors: usize,
    f32_tensors: usize,
    pub load_ms: f64,
}

/// Expert index of a tensor name like `blk.0.experts.2.w1`, or None.
fn expert_index(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("blk.")?;
    let (_l, rest) = rest.split_once('.')?;
    let rest = rest.strip_prefix("experts.")?;
    let (e, _) = rest.split_once('.')?;
    e.parse().ok()
}

fn required_names(cfg: &Config) -> Vec<String> {
    let mut need = vec![
        "tok_embeddings".to_string(),
        "lm_head".to_string(),
        "norm".to_string(),
    ];
    for l in 0..cfg.n_layers {
        for s in ["attn_norm", "ffn_norm", "wq", "wk", "wv", "wo", "router"] {
            need.push(format!("blk.{}.{}", l, s));
        }
        for e in 0..cfg.n_experts {
            for s in ["w1", "w2", "w3"] {
                need.push(format!("blk.{}.experts.{}.{}", l, e, s));
            }
        }
    }
    need
}

fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    let ms = x.iter().map(|v| v * v).sum::<f32>() / n as f32;
    let rstd = 1.0 / (ms + eps).sqrt();
    (0..n).map(|i| x[i] * rstd * w[i]).collect()
}

fn softmax_inplace(v: &mut [f32]) {
    let m = v.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let mut sum = 0.0f32;
    for x in v.iter_mut() {
        *x = (*x - m).exp();
        sum += *x;
    }
    if sum > 0.0 {
        for x in v.iter_mut() {
            *x /= sum;
        }
    }
}

fn apply_rope(v: &mut [f32], pos: usize, inv: &[f32]) {
    let half = v.len() / 2;
    for i in 0..half {
        let ang = pos as f32 * inv[i];
        let (s, c) = ang.sin_cos();
        let x0 = v[2 * i];
        let x1 = v[2 * i + 1];
        v[2 * i] = x0 * c - x1 * s;
        v[2 * i + 1] = x0 * s + x1 * c;
    }
}

impl Model {
    pub fn load(path: &Path) -> Result<Model, String> {
        Model::load_opts(path, &MemOpts::default())
    }

    #[cfg(feature = "disk")]
    /// Load a model. With `opts.low_ram`, expert tensors stay in the `.kuh`
    /// file and are read on demand; the other tensors stay in RAM.
    pub fn load_opts(path: &Path, opts: &MemOpts) -> Result<Model, String> {
        let t0 = Instant::now();
        let hdr = format::read_header(path)?;
        let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let len = file.metadata().map(|m| m.len()).unwrap_or(0);
        let mut w: HashMap<String, Arc<Tensor>> = HashMap::new();
        let mut disk_meta: HashMap<String, TensorMeta> = HashMap::new();
        for m in hdr.tensors {
            if m.offset + m.nbytes as u64 > len {
                return Err(format!("tensor {}: data out of range", m.name));
            }
            // Experts above the hot count stay on disk; everything else is resident.
            let on_disk = opts.low_ram
                && expert_index(&m.name).map(|e| e >= opts.hot_experts).unwrap_or(false);
            if on_disk {
                disk_meta.insert(m.name.clone(), m);
            } else {
                let mut buf = vec![0u8; m.nbytes];
                file.read_exact_at(&mut buf, m.offset)
                    .map_err(|e| format!("read tensor {}: {e}", m.name))?;
                w.insert(m.name, Arc::new(Tensor { shape: m.shape, dtype: m.dtype, data: buf }));
            }
        }
        let disk = if opts.low_ram {
            Some(DiskStore {
                file,
                meta: disk_meta,
                cache: HashMap::new(),
                order: VecDeque::new(),
                cap: opts.cache_tensors,
                reads: 0,
                bytes: 0,
            })
        } else {
            None
        };
        let mut m = Model::from_store(hdr.config, hdr.tokenizer, w, disk, opts.clone())?;
        m.file_bytes = len;
        m.load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(m)
    }

    pub fn load_bytes(data: &[u8]) -> Result<Model, String> {
        Model::load_bytes_opts(data, &MemOpts::default())
    }

    pub fn load_bytes_opts(data: &[u8], opts: &MemOpts) -> Result<Model, String> {
        #[cfg(not(target_arch = "wasm32"))]
        let t0 = Instant::now();
        let hdr = format::read_header_bytes(data)?;
        let len = data.len() as u64;
        let mut w: HashMap<String, Arc<Tensor>> = HashMap::new();
        for m in hdr.tensors {
            let off = m.offset as usize;
            if off + m.nbytes > data.len() {
                return Err(format!("tensor {}: data out of range", m.name));
            }
            let buf = data[off..off + m.nbytes].to_vec();
            w.insert(m.name, Arc::new(Tensor { shape: m.shape, dtype: m.dtype, data: buf }));
        }
        let mut m = Model::from_store(hdr.config, hdr.tokenizer, w, None, opts.clone())?;
        m.file_bytes = len;
        #[cfg(not(target_arch = "wasm32"))]
        { m.load_ms = t0.elapsed().as_secs_f64() * 1000.0; }
        Ok(m)
    }

    #[cfg(not(feature = "disk"))]
    pub fn load_opts(_path: &std::path::Path, _opts: &MemOpts) -> Result<Model, String> {
        Err("disk feature disabled; use load_bytes".into())
    }

    pub fn from_parts(
        cfg: Config,
        tok: Tokenizer,
        w: HashMap<String, Tensor>,
    ) -> Result<Model, String> {
        let w = w.into_iter().map(|(k, v)| (k, Arc::new(v))).collect();
        Model::from_store(cfg, tok, w, None, MemOpts::default())
    }

    fn from_store(
        cfg: Config,
        tok: Tokenizer,
        w: HashMap<String, Arc<Tensor>>,
        disk: Option<DiskStore>,
        mem: MemOpts,
    ) -> Result<Model, String> {
        for n in required_names(&cfg) {
            let in_mem = w.contains_key(&n);
            #[cfg(feature = "disk")]
            let on_disk = disk.as_ref().map(|d| d.meta.contains_key(&n)).unwrap_or(false);
            #[cfg(not(feature = "disk"))]
            let on_disk = false;
            if !in_mem && !on_disk {
                return Err(format!("model is missing tensor `{n}`"));
            }
        }
        if cfg.n_heads % cfg.n_kv_heads != 0 || cfg.n_heads * cfg.head_dim != cfg.dim {
            return Err("invalid attention config".into());
        }
        let get = |name: &str| -> Vec<f32> { w[name].to_f32() };
        let attn_norms: Vec<Vec<f32>> =
            (0..cfg.n_layers).map(|l| get(&format!("blk.{}.attn_norm", l))).collect();
        let ffn_norms: Vec<Vec<f32>> =
            (0..cfg.n_layers).map(|l| get(&format!("blk.{}.ffn_norm", l))).collect();
        let final_norm = get("norm");
        let half = cfg.head_dim / 2;
        let rope_inv: Vec<f32> = (0..half)
            .map(|i| 1.0 / cfg.rope_theta.powf((2 * i) as f32 / cfg.head_dim as f32))
            .collect();
        let cap = cfg.max_seq * cfg.head_dim;
        let mut kv = Vec::new();
        for _ in 0..cfg.n_layers * cfg.n_kv_heads {
            kv.push(KvHead {
                k: vec![0; cap],
                v: vec![0; cap],
                ks: vec![0.0; cfg.max_seq],
                vs: vec![0.0; cfg.max_seq],
            });
        }
        #[cfg(feature = "disk")]
        let disk_params: u64 = disk
            .as_ref()
            .map(|d| d.meta.values().map(|m| m.shape.iter().product::<usize>() as u64).sum())
            .unwrap_or(0);
        #[cfg(not(feature = "disk"))]
        let disk_params: u64 = 0;
        let total_params = w.values().map(|t| t.numel() as u64).sum::<u64>() + disk_params;
        let mut quantized_tensors = w.values().filter(|t| t.dtype != DType::F32).count();
        let mut f32_tensors = w.values().filter(|t| t.dtype == DType::F32).count();
        #[cfg(feature = "disk")]
        if let Some(d) = &disk {
            quantized_tensors += d.meta.values().filter(|m| m.dtype != DType::F32).count();
            f32_tensors += d.meta.values().filter(|m| m.dtype == DType::F32).count();
        }
        let mut model = Model {
            cfg,
            tok,
            w,
            #[cfg(feature = "disk")]
            disk,
            mem,
            attn_norms,
            ffn_norms,
            final_norm,
            rope_inv,
            kv,
            layer_plans: Vec::new(),
            file_bytes: 0,
            total_params,
            quantized_tensors,
            f32_tensors,
            load_ms: 0.0,
        };
        model.build_layer_plans();
        Ok(model)
    }

    /// Pre-fetch the hot per-layer tensors once, so `forward_token` does not
    /// build names or hit the map for every token.
    fn build_layer_plans(&mut self) {
        self.layer_plans = (0..self.cfg.n_layers).map(|l| {
            LayerPlan {
                wq: self.get(&format!("blk.{}.wq", l)),
                wk: self.get(&format!("blk.{}.wk", l)),
                wv: self.get(&format!("blk.{}.wv", l)),
                wo: self.get(&format!("blk.{}.wo", l)),
                router: self.get(&format!("blk.{}.router", l)),
            }
        }).collect();
    }

    /// Fetch a tensor by name: resident, then disk cache, then disk read.
    fn get(&mut self, name: &str) -> Arc<Tensor> {
        if let Some(t) = self.w.get(name) {
            return t.clone();
        }
        #[cfg(feature = "disk")]
        {
            if let Some(t) = self.disk.as_mut().and_then(|d| d.read(name).ok()) {
                return t;
            }
        }
        panic!("model is missing tensor `{name}`")
    }

    pub fn reset(&mut self) {
        // kv_len is implicit in the position argument; nothing to clear.
    }

    pub fn stats(&self) -> ModelStats {
        let dim = self.cfg.dim as u64;
        let hd = self.cfg.head_dim as u64;
        let nh = self.cfg.n_heads as u64;
        let nkv = self.cfg.n_kv_heads as u64;
        let f = self.cfg.ffn_dim as u64;
        let e = self.cfg.n_experts as u64;
        let k = self.cfg.top_k as u64;
        let per_layer = nh * hd * dim + 2 * nkv * hd * dim + dim * nh * hd + dim * e + k * 3 * f * dim + 2 * dim;
        let active_params = self.cfg.vocab_size as u64 * dim + dim + per_layer * self.cfg.n_layers as u64;
        ModelStats {
            name: self.cfg.name.clone(),
            total_params: self.total_params,
            active_params,
            file_bytes: self.file_bytes,
            quantized_tensors: self.quantized_tensors,
            f32_tensors: self.f32_tensors,
            offload: self.mem.low_ram,
            hot_experts: self.mem.hot_experts,
            cache_tensors: self.mem.cache_tensors,
            #[cfg(feature = "disk")]
            disk_reads: self.disk.as_ref().map(|d| d.reads).unwrap_or(0),
            #[cfg(not(feature = "disk"))]
            disk_reads: 0,
            #[cfg(feature = "disk")]
            disk_bytes: self.disk.as_ref().map(|d| d.bytes).unwrap_or(0),
            #[cfg(not(feature = "disk"))]
            disk_bytes: 0,
        }
    }

    /// Run one token through the network and return the next-token logits.
    /// `pos` is the absolute position in the current sequence (0-based).
    pub fn forward_token(&mut self, token: u32, pos: usize) -> Vec<f32> {
        let dim = self.cfg.dim;
        let hd = self.cfg.head_dim;
        let nh = self.cfg.n_heads;
        let nkv = self.cfg.n_kv_heads;
        let g = nh / nkv;
        let ffn = self.cfg.ffn_dim;
        let eps = self.cfg.norm_eps;
        let n_layers = self.cfg.n_layers;

        let emb = self.get("tok_embeddings");
        let lm_head = self.get("lm_head");
        let mut x = emb.row_f32(token as usize);
        let scale = 1.0 / (hd as f32).sqrt();

        for l in 0..n_layers {
            let p = format!("blk.{}.", l);
            // ---- attention ----
            let h = rmsnorm(&x, &self.attn_norms[l], eps);
            let mut q = vec![0.0f32; nh * hd];
            let plan = &self.layer_plans[l];
            let wq = plan.wq.clone();
            wq.matvec(&h, &mut q);
            let mut k = vec![0.0f32; nkv * hd];
            let wk = plan.wk.clone();
            wk.matvec(&h, &mut k);
            let mut v = vec![0.0f32; nkv * hd];
            let wv = plan.wv.clone();
            wv.matvec(&h, &mut v);
            for hi in 0..nh {
                apply_rope(&mut q[hi * hd..(hi + 1) * hd], pos, &self.rope_inv);
            }
            for hi in 0..nkv {
                apply_rope(&mut k[hi * hd..(hi + 1) * hd], pos, &self.rope_inv);
            }
            for kh in 0..nkv {
                let (kq, ks) = quantize_vec_for_cache(&k[kh * hd..(kh + 1) * hd]);
                let (vq, vs) = quantize_vec_for_cache(&v[kh * hd..(kh + 1) * hd]);
                let head = &mut self.kv[l * nkv + kh];
                let base = pos * hd;
                head.k[base..base + hd].copy_from_slice(&kq);
                head.v[base..base + hd].copy_from_slice(&vq);
                head.ks[pos] = ks;
                head.vs[pos] = vs;
            }
            let local = self
                .cfg
                .layer_types
                .get(l)
                .map(|s| s == "local")
                .unwrap_or(false);
            let start = if local {
                (pos + 1).saturating_sub(self.cfg.window)
            } else {
                0
            };
            let mut attn = vec![0.0f32; nh * hd];
            let mut scores_buf: Vec<f32> = Vec::new();
            for hi in 0..nh {
                let kh = hi / g;
                let head = &self.kv[l * nkv + kh];
                let qh = &q[hi * hd..(hi + 1) * hd];
                scores_buf.clear();
                for t in start..=pos {
                    let base = t * hd;
                    let mut dot = 0.0f32;
                    for (d, k) in qh.iter().zip(head.k[base..base + hd].iter()) {
                        dot += d * (*k as f32);
                    }
                    scores_buf.push(dot * head.ks[t] * scale);
                }
                softmax_inplace(&mut scores_buf);
                let out = &mut attn[hi * hd..(hi + 1) * hd];
                for (i, t) in (start..=pos).enumerate() {
                    let wgt = scores_buf[i];
                    if wgt == 0.0 {
                        continue;
                    }
                    let base = t * hd;
                    let vs = head.vs[t];
                    for (d, v) in out.iter_mut().zip(head.v[base..base + hd].iter()) {
                        *d += wgt * (*v as f32) * vs;
                    }
                }
            }
            let mut ao = vec![0.0f32; dim];
            let wo = self.layer_plans[l].wo.clone();
            wo.matvec(&attn, &mut ao);
            for i in 0..dim {
                x[i] += ao[i];
            }

            // ---- mixture of experts ----
            let h2 = rmsnorm(&x, &self.ffn_norms[l], eps);
            let ne = self.cfg.n_experts;
            let mut rlog = vec![0.0f32; ne];
            let router = self.layer_plans[l].router.clone();
            router.matvec(&h2, &mut rlog);
            softmax_inplace(&mut rlog);
            let mut order: Vec<usize> = (0..ne).collect();
            order.sort_by(|&a, &b| {
                rlog[b]
                    .partial_cmp(&rlog[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.cmp(&b))
            });
            let ktop = self.cfg.top_k.min(ne);
            let tot: f32 = order[..ktop].iter().map(|&e| rlog[e]).sum();
            let mut moe = vec![0.0f32; dim];
            for &ex in &order[..ktop] {
                let wt = if tot > 0.0 { rlog[ex] / tot } else { 0.0 };
                let ep = format!("{}experts.{}.", p, ex);
                let mut gate = vec![0.0f32; ffn];
                let w1 = self.get(&format!("{}w1", ep));
                w1.matvec(&h2, &mut gate);
                let mut up = vec![0.0f32; ffn];
                let w3 = self.get(&format!("{}w3", ep));
                w3.matvec(&h2, &mut up);
                let act: Vec<f32> = (0..ffn)
                    .map(|i| {
                        let s = 1.0 / (1.0 + (-gate[i]).exp());
                        gate[i] * s * up[i]
                    })
                    .collect();
                let mut ye = vec![0.0f32; dim];
                let w2 = self.get(&format!("{}w2", ep));
                w2.matvec(&act, &mut ye);
                for i in 0..dim {
                    moe[i] += wt * ye[i];
                }
            }
            for i in 0..dim {
                x[i] += moe[i];
            }
        }
        let hf = rmsnorm(&x, &self.final_norm, eps);
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        lm_head.matvec(&hf, &mut logits);
        logits
    }

    /// Autoregressive generation. Special markers such as `<|think|>` are
    /// decoded literally so callers can split reasoning from the answer.
    pub fn generate(&mut self, prompt: &[u32], opts: &GenOpts) -> GenOut {
        #[cfg(not(target_arch = "wasm32"))]
        let t0 = Instant::now();
        let max_seq = self.cfg.max_seq;
        let mut ids: Vec<u32> = prompt.to_vec();
        if ids.len() >= max_seq {
            let keep = max_seq - 1;
            ids = ids[ids.len() - keep..].to_vec();
        }
        let room = max_seq.saturating_sub(ids.len());
        let max_new = opts.max_new.min(room);
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        for (pos, &t) in ids.iter().enumerate() {
            let idx = (t as usize).min(self.cfg.vocab_size - 1) as u32;
            logits = self.forward_token(idx, pos);
        }
        let eos = self.tok.special_id(tokenizer::EOS).unwrap_or(u32::MAX);
        let mut rng = Rng::new(opts.seed);
        let mut out_ids: Vec<u32> = Vec::new();
        let mut finish = "length".to_string();
        let mut stop_hit = false;
        for _ in 0..max_new {
            let mut seen = ids.clone();
            seen.extend_from_slice(&out_ids);
            let next = self.sample(&logits, opts, &seen, &mut rng);
            if next == eos {
                finish = "stop".into();
                break;
            }
            out_ids.push(next);
            let pos = ids.len() + out_ids.len() - 1;
            logits = self.forward_token(next, pos);
            if !opts.stop.is_empty() {
                let txt = self.tok.decode(&out_ids, false);
                if let Some(s) = opts.stop.iter().find(|s| !s.is_empty() && txt.contains(s.as_str())) {
                    let _ = s;
                    finish = "stop".into();
                    stop_hit = true;
                    break;
                }
            }
            if pos + 1 >= max_seq {
                break;
            }
        }
        let mut text = self.tok.decode(&out_ids, false);
        if stop_hit {
            for s in &opts.stop {
                if let Some(i) = text.find(s.as_str()) {
                    text.truncate(i);
                    break;
                }
            }
        }
        #[cfg(target_arch = "wasm32")]
        let seconds = 0.0f64;
        #[cfg(not(target_arch = "wasm32"))]
        let seconds = t0.elapsed().as_secs_f64();
        GenOut {
            text,
            prompt_tokens: ids.len(),
            completion_tokens: out_ids.len(),
            finish_reason: finish,
            seconds,
        }
    }

    fn sample(&self, logits: &[f32], opts: &GenOpts, seen: &[u32], rng: &mut Rng) -> u32 {
        let mut l = logits.to_vec();
        if opts.repeat_penalty != 1.0 {
            let p = opts.repeat_penalty;
            for &t in seen {
                let i = t as usize;
                if i < l.len() {
                    if l[i] > 0.0 {
                        l[i] /= p;
                    } else {
                        l[i] *= p;
                    }
                }
            }
        }
        if opts.temperature <= 0.0 {
            let mut best = 0usize;
            for i in 1..l.len() {
                if l[i] > l[best] {
                    best = i;
                }
            }
            return best as u32;
        }
        let inv_t = 1.0 / opts.temperature;
        let mut cand: Vec<(usize, f32)> = l
            .iter()
            .enumerate()
            .map(|(i, &v)| (i, v * inv_t))
            .collect();
        let k = if opts.top_k == 0 { cand.len() } else { opts.top_k.min(cand.len()) };
        cand.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(&b.0))
        });
        cand.truncate(k);
        let m = cand[0].1;
        let mut sum = 0.0f32;
        for c in cand.iter_mut() {
            c.1 = (c.1 - m).exp();
            sum += c.1;
        }
        for c in cand.iter_mut() {
            c.1 /= sum;
        }
        // top-p (nucleus) truncation
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for (i, c) in cand.iter().enumerate() {
            cum += c.1;
            keep = i + 1;
            if cum >= opts.top_p {
                break;
            }
        }
        cand.truncate(keep.max(1));
        let total: f32 = cand.iter().map(|c| c.1).sum();
        let mut r = rng.next_f32() * total;
        for (idx, p) in &cand {
            r -= *p;
            if r <= 0.0 {
                return *idx as u32;
            }
        }
        cand.last().map(|c| c.0 as u32).unwrap_or(0)
    }
}

/// Build the chat prompt used by the trainer.
/// `messages` are (role, text) with role in "system" | "user" | "assistant".
pub fn format_chat(tok: &Tokenizer, messages: &[(String, String)]) -> Vec<u32> {
    let mut ids = Vec::new();
    if let Some(bos) = tok.special_id(tokenizer::BOS) {
        ids.push(bos);
    }
    let eos = tok.special_id(tokenizer::EOS);
    for (role, text) in messages {
        let marker = match role.as_str() {
            "system" => tokenizer::SYSTEM,
            "assistant" => tokenizer::ASSISTANT,
            _ => tokenizer::USER,
        };
        if let Some(id) = tok.special_id(marker) {
            ids.push(id);
        }
        ids.extend(tok.encode(text));
        if let Some(e) = eos {
            ids.push(e);
        }
    }
    if let Some(id) = tok.special_id(tokenizer::ASSISTANT) {
        ids.push(id);
    }
    ids
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "disk")]
    #[test]
    fn offload_modes_match_full() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/kuh-tiny-q4_0.kuh");
        let mut full = Model::load(&path).unwrap();
        let low = MemOpts { low_ram: true, hot_experts: 0, cache_tensors: 0 };
        let mut disk = Model::load_opts(&path, &low).unwrap();
        let fast = MemOpts { low_ram: true, hot_experts: 2, cache_tensors: 24 };
        let mut fastm = Model::load_opts(&path, &fast).unwrap();
        let ids = format_chat(&full.tok, &[("user".to_string(), "What is 2 + 3?".to_string())]);
        let opts = GenOpts { max_new: 16, temperature: 0.0, ..Default::default() };
        let a = full.generate(&ids, &opts);
        let b = disk.generate(&ids, &opts);
        let c = fastm.generate(&ids, &opts);
        assert_eq!(a.text, b.text);
        assert_eq!(a.text, c.text);
        let st = disk.stats();
        assert!(st.offload && st.disk_reads > 0);
        assert_eq!(st.total_params, full.stats().total_params);
    }
}
