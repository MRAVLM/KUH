//! KUH inference engine: hybrid attention (global + local sliding window) with
//! mixture-of-experts feed-forward layers, RoPE, GQA, quantized KV cache.

use crate::format;
use crate::tensor::{quantize_vec_for_cache, DType, Tensor};
use crate::tokenizer::{self, Tokenizer};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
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
}

pub struct Model {
    pub cfg: Config,
    pub tok: Tokenizer,
    w: HashMap<String, Tensor>,
    attn_norms: Vec<Vec<f32>>,
    ffn_norms: Vec<Vec<f32>>,
    final_norm: Vec<f32>,
    rope_inv: Vec<f32>,
    kv: Vec<KvHead>,
    file_bytes: u64,
    pub load_ms: f64,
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
        let t0 = Instant::now();
        let mf = format::load(path)?;
        let mut m = Model::from_parts(mf.config, mf.tokenizer, mf.tensors)?;
        let meta = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        m.file_bytes = meta;
        m.load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(m)
    }

    pub fn from_parts(
        cfg: Config,
        tok: Tokenizer,
        w: HashMap<String, Tensor>,
    ) -> Result<Model, String> {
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
        for n in &need {
            if !w.contains_key(n) {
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
        Ok(Model {
            cfg,
            tok,
            w,
            attn_norms,
            ffn_norms,
            final_norm,
            rope_inv,
            kv,
            file_bytes: 0,
            load_ms: 0.0,
        })
    }

    pub fn reset(&mut self) {
        // kv_len is implicit in the position argument; nothing to clear.
    }

    pub fn stats(&self) -> ModelStats {
        let total_params: u64 = self.w.values().map(|t| t.numel() as u64).sum();
        let dim = self.cfg.dim as u64;
        let hd = self.cfg.head_dim as u64;
        let nh = self.cfg.n_heads as u64;
        let nkv = self.cfg.n_kv_heads as u64;
        let f = self.cfg.ffn_dim as u64;
        let e = self.cfg.n_experts as u64;
        let k = self.cfg.top_k as u64;
        let per_layer = nh * hd * dim + 2 * nkv * hd * dim + dim * nh * hd + dim * e + k * 3 * f * dim + 2 * dim;
        let active_params = self.cfg.vocab_size as u64 * dim + dim + per_layer * self.cfg.n_layers as u64;
        let quantized_tensors = self.w.values().filter(|t| t.dtype != DType::F32).count();
        let f32_tensors = self.w.values().filter(|t| t.dtype == DType::F32).count();
        ModelStats {
            name: self.cfg.name.clone(),
            total_params,
            active_params,
            file_bytes: self.file_bytes,
            quantized_tensors,
            f32_tensors,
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

        let mut x = self.w["tok_embeddings"].row_f32(token as usize);
        let scale = 1.0 / (hd as f32).sqrt();

        for l in 0..n_layers {
            let p = format!("blk.{}.", l);
            // ---- attention ----
            let h = rmsnorm(&x, &self.attn_norms[l], eps);
            let mut q = vec![0.0f32; nh * hd];
            self.w[&format!("{}wq", p)].matvec(&h, &mut q);
            let mut k = vec![0.0f32; nkv * hd];
            self.w[&format!("{}wk", p)].matvec(&h, &mut k);
            let mut v = vec![0.0f32; nkv * hd];
            self.w[&format!("{}wv", p)].matvec(&h, &mut v);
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
            for hi in 0..nh {
                let kh = hi / g;
                let head = &self.kv[l * nkv + kh];
                let qh = &q[hi * hd..(hi + 1) * hd];
                let n = pos + 1 - start;
                let mut scores = Vec::with_capacity(n);
                for t in start..=pos {
                    let base = t * hd;
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += qh[d] * head.k[base + d] as f32;
                    }
                    scores.push(dot * head.ks[t] * scale);
                }
                softmax_inplace(&mut scores);
                let out = &mut attn[hi * hd..(hi + 1) * hd];
                for (i, t) in (start..=pos).enumerate() {
                    let wgt = scores[i];
                    if wgt == 0.0 {
                        continue;
                    }
                    let base = t * hd;
                    let vs = head.vs[t];
                    for d in 0..hd {
                        out[d] += wgt * head.v[base + d] as f32 * vs;
                    }
                }
            }
            let mut ao = vec![0.0f32; dim];
            self.w[&format!("{}wo", p)].matvec(&attn, &mut ao);
            for i in 0..dim {
                x[i] += ao[i];
            }

            // ---- mixture of experts ----
            let h2 = rmsnorm(&x, &self.ffn_norms[l], eps);
            let ne = self.cfg.n_experts;
            let mut rlog = vec![0.0f32; ne];
            self.w[&format!("{}router", p)].matvec(&h2, &mut rlog);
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
                self.w[&format!("{}w1", ep)].matvec(&h2, &mut gate);
                let mut up = vec![0.0f32; ffn];
                self.w[&format!("{}w3", ep)].matvec(&h2, &mut up);
                let act: Vec<f32> = (0..ffn)
                    .map(|i| {
                        let s = 1.0 / (1.0 + (-gate[i]).exp());
                        gate[i] * s * up[i]
                    })
                    .collect();
                let mut ye = vec![0.0f32; dim];
                self.w[&format!("{}w2", ep)].matvec(&act, &mut ye);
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
        self.w["lm_head"].matvec(&hf, &mut logits);
        logits
    }

    /// Autoregressive generation. Special markers such as `<|think|>` are
    /// decoded literally so callers can split reasoning from the answer.
    pub fn generate(&mut self, prompt: &[u32], opts: &GenOpts) -> GenOut {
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
