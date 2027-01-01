//! KUH native model format (`.kuh`).
//!
//! Layout: magic `KUH1` | u32 header length (LE) | JSON header | tensor data.
//! The JSON header holds config, tokenizer and a tensor table (name, shape,
//! dtype, offset, nbytes). Offsets are relative to the start of tensor data.

use crate::model::Config;
use crate::tensor::{DType, Tensor};
use crate::tokenizer::Tokenizer;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::Path;

pub const MAGIC: &[u8; 4] = b"KUH1";

pub struct ModelFile {
    pub config: Config,
    pub tokenizer: Tokenizer,
    pub tensors: HashMap<String, Tensor>,
}

/// One entry of the tensor table. `offset` is absolute in the file.
#[derive(Clone)]
pub struct TensorMeta {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: DType,
    pub offset: u64,
    pub nbytes: usize,
}

pub struct Header {
    pub config: Config,
    pub tokenizer: Tokenizer,
    pub tensors: Vec<TensorMeta>,
}

/// Read only the JSON header (config, tokenizer, tensor table) and do not load
/// any weight bytes. Used by the low-RAM mode, which reads tensors on demand.
pub fn read_header(path: &Path) -> Result<Header, String> {
    use std::io::Read;
    let mut f = fs::File::open(path).map_err(|e| format!("open {}: {}", path.display(), e))?;
    let mut pre = [0u8; 8];
    f.read_exact(&mut pre).map_err(|e| format!("read {}: {}", path.display(), e))?;
    if &pre[0..4] != MAGIC {
        return Err(format!("{} is not a KUH model (bad magic)", path.display()));
    }
    let hlen = u32::from_le_bytes([pre[4], pre[5], pre[6], pre[7]]) as usize;
    if hlen > 64 * 1024 * 1024 {
        return Err("KUH header too large".into());
    }
    let mut hb = vec![0u8; hlen];
    f.read_exact(&mut hb).map_err(|e| format!("read {} header: {}", path.display(), e))?;
    let header: Value =
        serde_json::from_slice(&hb).map_err(|e| format!("bad KUH header JSON: {}", e))?;
    let config: Config =
        serde_json::from_value(header["config"].clone()).map_err(|e| format!("bad config: {}", e))?;
    let tokenizer = Tokenizer::from_json(&header["tokenizer"])?;
    let data_start = (8 + hlen) as u64;
    let list = header["tensors"].as_array().ok_or("missing tensor table")?;
    let mut tensors = Vec::with_capacity(list.len());
    for t in list {
        let name = t["name"].as_str().ok_or("tensor without name")?.to_string();
        let shape: Vec<usize> = t["shape"]
            .as_array()
            .ok_or("tensor without shape")?
            .iter()
            .map(|x| x.as_u64().unwrap_or(0) as usize)
            .collect();
        let dtype = DType::parse(t["dtype"].as_str().unwrap_or(""))
            .ok_or_else(|| format!("tensor {name}: unknown dtype"))?;
        let rel = t["offset"].as_u64().unwrap_or(0);
        let nbytes = t["nbytes"].as_u64().unwrap_or(0) as usize;
        tensors.push(TensorMeta { name, shape, dtype, offset: data_start + rel, nbytes });
    }
    Ok(Header { config, tokenizer, tensors })
}

/// Read only the JSON header from an in-memory buffer.
pub fn read_header_bytes(data: &[u8]) -> Result<Header, String> {
    if data.len() < 8 || &data[0..4] != MAGIC {
        return Err("not a KUH model (bad magic)".into());
    }
    let hlen = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
    if data.len() < 8 + hlen {
        return Err("truncated KUH header".into());
    }
    if hlen > 64 * 1024 * 1024 {
        return Err("KUH header too large".into());
    }
    let hb = &data[8..8 + hlen];
    let header: Value = serde_json::from_slice(hb).map_err(|e| format!("bad KUH header JSON: {e}"))?;
    let config: Config = serde_json::from_value(header["config"].clone())
        .map_err(|e| format!("bad config: {e}"))?;
    let tokenizer = Tokenizer::from_json(&header["tokenizer"])?;
    let data_start = (8 + hlen) as u64;
    let list = header["tensors"].as_array().ok_or("missing tensor table")?;
    let mut tensors = Vec::with_capacity(list.len());
    for t in list {
        let name = t["name"].as_str().ok_or("tensor without name")?.to_string();
        let shape: Vec<usize> = t["shape"]
            .as_array()
            .ok_or("tensor without shape")?
            .iter()
            .map(|x| x.as_u64().unwrap_or(0) as usize)
            .collect();
        let dtype = DType::parse(t["dtype"].as_str().unwrap_or(""))
            .ok_or_else(|| format!("tensor {name}: unknown dtype"))?;
        let rel = t["offset"].as_u64().unwrap_or(0);
        let nbytes = t["nbytes"].as_u64().unwrap_or(0) as usize;
        tensors.push(TensorMeta {
            name,
            shape,
            dtype,
            offset: data_start + rel,
            nbytes,
        });
    }
    Ok(Header { config, tokenizer, tensors })
}

pub fn load(path: &Path) -> Result<ModelFile, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {}", path.display(), e))?;
    if bytes.len() < 8 || &bytes[0..4] != MAGIC {
        return Err(format!("{} is not a KUH model (bad magic)", path.display()));
    }
    let hlen = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    if bytes.len() < 8 + hlen {
        return Err("truncated KUH header".into());
    }
    let header: Value = serde_json::from_slice(&bytes[8..8 + hlen])
        .map_err(|e| format!("bad KUH header JSON: {}", e))?;
    let config: Config =
        serde_json::from_value(header["config"].clone()).map_err(|e| format!("bad config: {}", e))?;
    let tokenizer = Tokenizer::from_json(&header["tokenizer"])?;
    let data = &bytes[8 + hlen..];
    let mut tensors = HashMap::new();
    let list = header["tensors"].as_array().ok_or("missing tensor table")?;
    for t in list {
        let name = t["name"].as_str().ok_or("tensor without name")?.to_string();
        let shape: Vec<usize> = t["shape"]
            .as_array()
            .ok_or("tensor without shape")?
            .iter()
            .map(|x| x.as_u64().unwrap_or(0) as usize)
            .collect();
        let dtype = DType::parse(t["dtype"].as_str().unwrap_or(""))
            .ok_or_else(|| format!("tensor {name}: unknown dtype"))?;
        let offset = t["offset"].as_u64().unwrap_or(0) as usize;
        let nbytes = t["nbytes"].as_u64().unwrap_or(0) as usize;
        if offset + nbytes > data.len() {
            return Err(format!("tensor {name}: data out of range"));
        }
        tensors.insert(
            name,
            Tensor { shape, dtype, data: data[offset..offset + nbytes].to_vec() },
        );
    }
    Ok(ModelFile { config, tokenizer, tensors })
}

pub fn save(
    path: &Path,
    config: &Config,
    tokenizer: &Tokenizer,
    tensors: &HashMap<String, Tensor>,
) -> Result<(), String> {
    let mut names: Vec<&String> = tensors.keys().collect();
    names.sort();
    let mut table = Vec::new();
    let mut offset = 0usize;
    for name in &names {
        let t = &tensors[*name];
        table.push(json!({
            "name": name,
            "shape": t.shape,
            "dtype": t.dtype.as_str(),
            "offset": offset,
            "nbytes": t.data.len(),
        }));
        offset += t.data.len();
    }
    let tok_json = tokenizer_to_json(tokenizer);
    let header = json!({
        "format": "kuh",
        "version": 1,
        "config": config,
        "tokenizer": tok_json,
        "tensors": table,
    });
    let hb = serde_json::to_vec(&header).map_err(|e| e.to_string())?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir: {e}"))?;
        }
    }
    let mut f = fs::File::create(path).map_err(|e| format!("create {}: {}", path.display(), e))?;
    f.write_all(MAGIC).map_err(|e| e.to_string())?;
    f.write_all(&(hb.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
    f.write_all(&hb).map_err(|e| e.to_string())?;
    for name in &names {
        f.write_all(&tensors[*name].data).map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Serialize the tokenizer back into the JSON layout used by the Python trainer.
fn tokenizer_to_json(tok: &Tokenizer) -> Value {
    tok.export_json()
}

/// Quantize every 2D+ tensor in `src` to `target` and write `dst`.
pub fn quantize_file(src: &Path, dst: &Path, target: DType) -> Result<(), String> {
    let mf = load(src)?;
    let mut out = HashMap::new();
    for (name, t) in &mf.tensors {
        // Leave 1D tensors (norm weights) in f32: they are tiny.
        let q = if t.shape.len() >= 2 { t.quantize(target) } else { t.clone() };
        out.insert(name.clone(), q);
    }
    save(dst, &mf.config, &mf.tokenizer, &out)?;
    Ok(())
}

/// Quantize like `quantize_file`, but also keep the embedding and LM head
/// tensors in f32 (per-piece precision policy, cf. LookAtMyQuant/KQuant).
/// Quantize like `quantize_file`, but keep tensors whose name contains any of
/// `keep` substrings in f32 (per-piece precision policy, cf. LookAtMyQuant/KQuant).
pub fn quantize_file_mixed(src: &Path, dst: &Path, target: DType, keep: &[&str]) -> Result<(), String> {
    let mf = load(src)?;
    let mut out = HashMap::new();
    for (name, t) in &mf.tensors {
        let keep_f32 = t.shape.len() < 2 || keep.iter().any(|k| !k.is_empty() && name.contains(k));
        let q = if keep_f32 { t.clone() } else { t.quantize(target) };
        out.insert(name.clone(), q);
    }
    save(dst, &mf.config, &mf.tokenizer, &out)?;
    Ok(())
}
