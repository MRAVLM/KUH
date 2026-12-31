//! Byte-level BPE tokenizer.
//!
//! The format is compatible with the Python trainer in `train/tokenizer.py`:
//! special tokens first, then the 256 GPT-2 byte symbols, then BPE merges.
//! Because it is byte-level, it can encode every language and every byte
//! sequence without unknown tokens.

use serde_json::Value;
use std::collections::HashMap;

pub const PAD: &str = "<|pad|>";
pub const BOS: &str = "<|bos|>";
pub const EOS: &str = "<|eos|>";
pub const USER: &str = "<|user|>";
pub const ASSISTANT: &str = "<|assistant|>";
pub const SYSTEM: &str = "<|system|>";
pub const THINK: &str = "<|think|>";
pub const ENDTHINK: &str = "<|endthink|>";

pub const DEFAULT_SPECIALS: [&str; 8] = [PAD, BOS, EOS, USER, ASSISTANT, SYSTEM, THINK, ENDTHINK];

#[derive(Clone)]
pub struct Tokenizer {
    specials: Vec<String>,
    vocab: HashMap<String, u32>,
    id_to_token: Vec<String>,
    rank: HashMap<String, u32>,
    byte_enc: Vec<char>,
    byte_dec: HashMap<char, u8>,
}

fn build_byte_tables() -> (Vec<char>, HashMap<char, u8>) {
    // GPT-2 bytes-to-unicode: printable bytes map to themselves, the rest to
    // code points 256.. so every byte becomes a visible character.
    let mut bs: Vec<u32> = Vec::new();
    bs.extend(33..=126u32);
    bs.extend(161..=172u32);
    bs.extend(174..=255u32);
    let mut cs: Vec<u32> = bs.clone();
    let mut n = 0u32;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut enc = vec!['\0'; 256];
    let mut dec = HashMap::new();
    for (b, c) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(*c).unwrap();
        enc[*b as usize] = ch;
        dec.insert(ch, *b as u8);
    }
    (enc, dec)
}

impl Tokenizer {
    pub fn from_json(v: &Value) -> Result<Self, String> {
        let specials: Vec<String> = v["specials"]
            .as_array()
            .ok_or("tokenizer: missing specials")?
            .iter()
            .map(|x| x.as_str().unwrap_or_default().to_string())
            .collect();
        let vocab_obj = v["vocab"].as_object().ok_or("tokenizer: missing vocab")?;
        let mut vocab = HashMap::new();
        let mut max_id = 0u32;
        for (k, val) in vocab_obj {
            let id = val.as_u64().ok_or("tokenizer: bad vocab id")? as u32;
            max_id = max_id.max(id);
            vocab.insert(k.clone(), id);
        }
        let mut id_to_token = vec![String::new(); max_id as usize + 1];
        for (k, id) in &vocab {
            id_to_token[*id as usize] = k.clone();
        }
        let mut rank = HashMap::new();
        if let Some(merges) = v["merges"].as_array() {
            for (i, m) in merges.iter().enumerate() {
                let a = m[0].as_str().unwrap_or_default();
                let b = m[1].as_str().unwrap_or_default();
                rank.insert(format!("{}\u{0}{}", a, b), i as u32);
            }
        }
        let (byte_enc, byte_dec) = build_byte_tables();
        Ok(Tokenizer { specials, vocab, id_to_token, rank, byte_enc, byte_dec })
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    pub fn special_id(&self, name: &str) -> Option<u32> {
        self.vocab.get(name).copied()
    }

    /// Match a special token at the start of `s`; returns (id, char length).
    fn match_special(&self, s: &str) -> Option<(u32, usize)> {
        let mut best: Option<(u32, usize)> = None;
        for sp in &self.specials {
            if s.starts_with(sp.as_str()) {
                let n = sp.chars().count();
                if best.map_or(true, |(_, bn)| n > bn) {
                    best = Some((self.vocab[sp], n));
                }
            }
        }
        best
    }

    fn encode_chunk(&self, chunk: &str) -> Vec<u32> {
        if chunk.is_empty() {
            return Vec::new();
        }
        let mut syms: Vec<String> = chunk
            .bytes()
            .map(|b| self.byte_enc[b as usize].to_string())
            .collect();
        while syms.len() > 1 {
            let mut best: Option<(u32, usize)> = None;
            for k in 0..syms.len() - 1 {
                let key = format!("{}\u{0}{}", syms[k], syms[k + 1]);
                if let Some(&r) = self.rank.get(&key) {
                    if best.map_or(true, |(br, _)| r < br) {
                        best = Some((r, k));
                    }
                }
            }
            let Some((_, pos)) = best else { break };
            let merged = format!("{}{}", syms[pos], syms[pos + 1]);
            let mut out = Vec::with_capacity(syms.len() - 1);
            let mut k = 0;
            while k < syms.len() {
                if k + 1 < syms.len() && k == pos {
                    out.push(merged.clone());
                    k += 2;
                } else {
                    out.push(syms[k].clone());
                    k += 1;
                }
            }
            syms = out;
        }
        syms.iter().filter_map(|s| self.vocab.get(s).copied()).collect()
    }

    /// Encode text. Special token strings inside the text become their ids.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let chars: Vec<char> = text.chars().collect();
        let mut buf = String::new();
        let mut i = 0;
        while i < chars.len() {
            if chars[i] == '<' {
                let rest: String = chars[i..chars.len().min(i + 16)].iter().collect();
                if let Some((id, len)) = self.match_special(&rest) {
                    if !buf.is_empty() {
                        ids.extend(self.encode_chunk(&buf));
                        buf.clear();
                    }
                    ids.push(id);
                    i += len;
                    continue;
                }
            }
            buf.push(chars[i]);
            i += 1;
        }
        if !buf.is_empty() {
            ids.extend(self.encode_chunk(&buf));
        }
        ids
    }

    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut bytes: Vec<u8> = Vec::new();
        for &id in ids {
            let idx = id as usize;
            if idx >= self.id_to_token.len() {
                continue;
            }
            let tok = &self.id_to_token[idx];
            if self.specials.iter().any(|s| s == tok) {
                if !skip_special {
                    bytes.extend_from_slice(tok.as_bytes());
                }
            } else {
                for ch in tok.chars() {
                    if let Some(b) = self.byte_dec.get(&ch) {
                        bytes.push(*b);
                    }
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn token_str(&self, id: u32) -> &str {
        self.id_to_token.get(id as usize).map(|s| s.as_str()).unwrap_or("")
    }

    /// Serialize back to the Python-compatible tokenizer JSON.
    pub fn export_json(&self) -> Value {
        let mut vocab = serde_json::Map::new();
        for (i, tok) in self.id_to_token.iter().enumerate() {
            if !tok.is_empty() {
                vocab.insert(tok.clone(), serde_json::json!(i as u32));
            }
        }
        let mut by_rank: Vec<(u32, &String)> = self.rank.iter().map(|(k, v)| (*v, k)).collect();
        by_rank.sort_by_key(|(r, _)| *r);
        let merges: Vec<Value> = by_rank
            .iter()
            .map(|(_, k)| {
                let mut it = k.splitn(2, '\u{0}');
                let a = it.next().unwrap_or("");
                let b = it.next().unwrap_or("");
                serde_json::json!([a, b])
            })
            .collect();
        serde_json::json!({
            "specials": self.specials,
            "vocab": Value::Object(vocab),
            "merges": merges,
        })
    }
}

/// Split a raw generated string into (thinking, answer) using the think
/// markers the model was trained on. If there is no closing marker, all text
/// is treated as the answer.
pub fn split_thinking(raw: &str) -> (Option<String>, String) {
    if let Some(start) = raw.find(THINK) {
        let after = &raw[start + THINK.len()..];
        if let Some(end) = after.find(ENDTHINK) {
            let think = after[..end].trim().to_string();
            let mut ans = String::new();
            ans.push_str(&raw[..start]);
            ans.push_str(after[end + ENDTHINK.len()..].trim_start());
            return (Some(think), ans.trim().to_string());
        }
        let think = after.trim().to_string();
        return (Some(think), String::new());
    }
    (None, raw.trim().to_string())
}
