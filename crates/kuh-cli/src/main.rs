//! KUH (کوه) command line interface.

use kuh_core::format;
use kuh_core::model::{format_chat, GenOpts, MemOpts, Model};
use kuh_core::tensor::DType;
use kuh_core::tokenizer;
use kuh_server::{Agent, ChatMessage, ChatReq};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

fn kb_dir(args: &[String]) -> PathBuf {
    if let Some(d) = flag(args, "--dir") {
        return PathBuf::from(d);
    }
    if let Ok(d) = std::env::var("KUH_KB") {
        if !d.trim().is_empty() {
            return PathBuf::from(d);
        }
    }
    PathBuf::from("knowledge")
}

fn cmd_kb(args: &[String]) -> Result<(), String> {
    let dir = kb_dir(args);
    let kb = kuh_tools::kb::KnowledgeBase::load_dir(&dir);
    if kb.is_empty() {
        return Err(format!("no knowledge documents found in {}", dir.display()));
    }
    let query = args
        .iter()
        .enumerate()
        .filter(|(i, a)| {
            !a.starts_with("--")
                && !(*i > 0 && args[i - 1] == "--dir")
                && !(*i > 0 && args[i - 1] == "--max")
        })
        .map(|(_, a)| a.clone())
        .collect::<Vec<_>>()
        .join(" ");
    let max: usize = flag(args, "--max").and_then(|v| v.parse().ok()).unwrap_or(3);
    let hits = kb.search(&query, max);
    println!("query: {query}\nknowledge: {} documents in {}", kb.len(), dir.display());
    if hits.is_empty() {
        println!("no match");
    }
    for (i, h) in hits.iter().enumerate() {
        println!(
            "[{}] {} ({}, coverage {:.2}, score {:.2}) — {}\n    {}",
            i + 1,
            h.title,
            h.lang,
            h.coverage,
            h.score,
            h.source,
            h.text
        );
    }
    Ok(())
}

fn default_model() -> PathBuf {
    if let Ok(m) = std::env::var("KUH_MODEL") {
        if !m.trim().is_empty() {
            return PathBuf::from(m);
        }
    }
    for c in ["models/kuh-tiny.kuh", "models/kuh-tiny-q8_0.kuh", "models/kuh-tiny-q4_0.kuh"] {
        if Path::new(c).exists() {
            return PathBuf::from(c);
        }
    }
    PathBuf::from("models/kuh-tiny.kuh")
}

fn flag(args: &[String], name: &str) -> Option<String> {
    let mut i = 0;
    while i < args.len() {
        if args[i] == name && i + 1 < args.len() {
            return Some(args[i + 1].clone());
        }
        i += 1;
    }
    None
}

fn has_flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn model_path(args: &[String]) -> PathBuf {
    flag(args, "--model").map(PathBuf::from).unwrap_or_else(default_model)
}

/// Low-RAM / SSD-offload flags shared by all model commands.
/// `--low-ram` keeps experts on disk; `--fast` also keeps the first experts
/// of each layer in RAM (`--hot N`) and uses a larger cache (`--cache N`).
fn mem_opts(args: &[String]) -> MemOpts {
    let mut o = MemOpts::default();
    if has_flag(args, "--low-ram") {
        o.low_ram = true;
    }
    if has_flag(args, "--fast") {
        o.low_ram = true;
        o.hot_experts = 2;
        o.cache_tensors = 24;
    }
    if let Some(v) = flag(args, "--hot").and_then(|v| v.parse::<usize>().ok()) {
        o.low_ram = true;
        o.hot_experts = v;
    }
    if let Some(v) = flag(args, "--cache").and_then(|v| v.parse::<usize>().ok()) {
        o.low_ram = true;
        o.cache_tensors = v;
    }
    o
}

fn mode_desc(o: &MemOpts) -> String {
    if o.low_ram {
        format!(
            "low-ram: experts on disk, {} hot experts/layer in RAM, cache {} tensors",
            o.hot_experts, o.cache_tensors
        )
    } else {
        "full: all weights in RAM".to_string()
    }
}

fn help() {
    println!(
        r#"KUH (کوه) — local AI runtime

USAGE:
  kuh serve    [--model PATH] [--host 127.0.0.1] [--port 8080] [--system TEXT] [--kb DIR]
  kuh chat     [--model PATH] [--web] [--think] [--temperature 0.7] [--max-tokens 160]
  kuh generate [--model PATH] --prompt TEXT [--max-tokens 160] [--temperature 0.0]
  kuh info     [--model PATH]
  kuh quantize --in model.kuh --out model-q4.kuh --dtype q4_0|q8_0|f32|per
  kuh bench    [--model PATH] [--tokens 64] [--low-ram | --fast] [--hot N] [--cache N]

Low-RAM mode (all model commands):
  --low-ram           keep expert weights in the .kuh file on disk; read on demand
  --fast              low-ram + keep 2 hot experts per layer in RAM, cache 24
  --hot N             keep the first N experts of each layer in RAM
  --cache N           number of expert tensors kept in the disk-read cache (default 8)
  kuh kb       "query" [--dir knowledge] [--max 3]
  kuh search   "query" [--max 5]
  kuh extract  FILE
  kuh calc     "2 + 3 * 4"

Environment:
  KUH_MODEL             default model path
  KUH_KB                knowledge directory (default: knowledge)
  KUH_WHISPER_BIN       whisper.cpp binary (default: whisper-cli / whisper)
  KUH_WHISPER_MODEL     GGML whisper model path (default: models/ggml-base.bin)
  KUH_ESPEAK_BIN        espeak-ng binary
  KUH_TESSERACT_BIN     tesseract binary

Default model: models/kuh-tiny.kuh, then the q8_0 and q4_0 variants."#
    );
}

fn cmd_info(args: &[String]) -> Result<(), String> {
    let p = model_path(args);
    let mo = mem_opts(args);
    let m = Model::load_opts(&p, &mo)?;
    let st = m.stats();
    println!("model      : {}", p.display());
    println!("name       : {}", if st.name.is_empty() { "KUH" } else { &st.name });
    println!("parameters : {:.3}M total, {:.3}M active per token", st.total_params as f64 / 1e6, st.active_params as f64 / 1e6);
    println!("file size  : {:.2} MB", st.file_bytes as f64 / 1e6);
    println!("tensors    : {} quantized, {} f32", st.quantized_tensors, st.f32_tensors);
    println!("layers     : {} (types: {:?})", m.cfg.n_layers, m.cfg.layer_types);
    println!("attention  : {} heads, {} kv heads, head_dim {}", m.cfg.n_heads, m.cfg.n_kv_heads, m.cfg.head_dim);
    println!("experts    : {} per layer, top-{} active, ffn_dim {}", m.cfg.n_experts, m.cfg.top_k, m.cfg.ffn_dim);
    println!("context    : {} tokens, window {} (local layers: {})", m.cfg.max_seq, m.cfg.window, m.cfg.layer_types.iter().filter(|t| *t == "local").count());
    println!("vocab      : {} tokens", m.tok.vocab_size());
    println!("load time  : {:.1} ms", m.load_ms);
    println!("memory mode: {}", mode_desc(&mo));
    if st.offload {
        println!("disk reads : {} tensors, {:.2} MB", st.disk_reads, st.disk_bytes as f64 / 1e6);
    }
    Ok(())
}

fn cmd_generate(args: &[String]) -> Result<(), String> {
    let p = model_path(args);
    let mut m = Model::load_opts(&p, &mem_opts(args))?;
    let prompt = flag(args, "--prompt").ok_or("generate needs --prompt TEXT")?;
    let max_new: usize = flag(args, "--max-tokens").and_then(|v| v.parse().ok()).unwrap_or(160);
    let temperature: f32 = flag(args, "--temperature").and_then(|v| v.parse().ok()).unwrap_or(0.0);
    let msgs = vec![("user".to_string(), prompt)];
    let ids = format_chat(&m.tok, &msgs);
    let opts = GenOpts { max_new, temperature, top_p: 0.9, top_k: 40, repeat_penalty: 1.1, seed: 42, stop: vec![] };
    let out = m.generate(&ids, &opts);
    let (thinking, answer) = tokenizer::split_thinking(&out.text);
    if has_flag(args, "--think") {
        if let Some(t) = &thinking {
            println!("[think] {t}");
        }
    }
    println!("{answer}");
    eprintln!(
        "[{} prompt tokens, {} generated tokens, {:.2} tok/s]",
        out.prompt_tokens,
        out.completion_tokens,
        out.tokens_per_sec()
    );
    Ok(())
}

fn cmd_chat(args: &[String]) -> Result<(), String> {
    let p = model_path(args);
    let model = Model::load_opts(&p, &mem_opts(args))?;
    let web_default = has_flag(args, "--web");
    let think_default = has_flag(args, "--think");
    let mut kb = !has_flag(args, "--no-kb");
    let temperature = flag(args, "--temperature").and_then(|v| v.parse().ok()).unwrap_or(0.7);
    let max_tokens = flag(args, "--max-tokens").and_then(|v| v.parse().ok()).unwrap_or(160);
    let mut agent = Agent::new(model, flag(args, "--system"));
    println!("KUH chat ({}) — /web web search, /kb offline knowledge base, /think reasoning view, /exit quits", p.display());
    let mut history: Vec<ChatMessage> = Vec::new();
    let mut web = web_default;
    let mut think = think_default;
    let stdin = std::io::stdin();
    loop {
        print!("شما> ");
        let _ = std::io::stdout().flush();
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        match line {
            "/exit" | "/quit" | "exit" => break,
            "/web" => {
                web = !web;
                println!("[web = {web}]");
                continue;
            }
            "/think" => {
                think = !think;
                println!("[think = {think}]");
                continue;
            }
            "/kb" => {
                kb = !kb;
                println!("[kb = {kb}]");
                continue;
            }
            "/clear" => {
                history.clear();
                println!("[history cleared]");
                continue;
            }
            _ => {}
        }
        history.push(ChatMessage { role: "user".into(), content: line.to_string() });
        let req = ChatReq {
            messages: history.clone(),
            web,
            think,
            kb: Some(kb),
            temperature: Some(temperature),
            max_tokens: Some(max_tokens),
            seed: None,
        };
        let res = agent.chat(&req);
        if let Some(t) = &res.thinking {
            println!("[تفکر] {t}");
        }
        if res.grounding == "kb" {
            println!("[پایگاه دانش آفلاین]");
        }
        println!("کوه> {}", res.answer);
        for s in &res.sources {
            println!("  [{}] {} — {}", s.index, s.title, s.url);
        }
        eprintln!("  ({} tokens, {:.1} tok/s)", res.completion_tokens, res.tokens_per_sec);
        history.push(ChatMessage { role: "assistant".into(), content: res.answer });
    }
    Ok(())
}

fn cmd_quantize(args: &[String]) -> Result<(), String> {
    let src = flag(args, "--in").ok_or("quantize needs --in FILE")?;
    let dst = flag(args, "--out").ok_or("quantize needs --out FILE")?;
    let dt = flag(args, "--dtype").unwrap_or_else(|| "q8_0".to_string());
    if dt == "per" {
        // Per-piece policy: tensors whose name contains a --keep substring stay f32, the rest quantize to --target (default q8_0).
        let tdt = flag(args, "--target").unwrap_or_else(|| "q8_0".to_string());
        let target = DType::parse(&tdt).ok_or_else(|| format!("unknown target dtype: {tdt} (use f32, q8_0 or q4_0)"))?;
        let keep_str = flag(args, "--keep").unwrap_or_else(|| "embed,lm_head".to_string());
        let keep: Vec<&str> = keep_str.split(',').map(|s| s.trim()).collect();
        format::quantize_file_mixed(Path::new(&src), Path::new(&dst), target, &keep)?;
        println!("quantized {src} -> {dst} (per-tensor policy: keep [{}] in f32, rest {target:?})", keep_str);
        return Ok(());
    }
    let dtype = DType::parse(&dt).ok_or_else(|| format!("unknown dtype: {dt} (use f32, q8_0 or q4_0)"))?;
    format::quantize_file(Path::new(&src), Path::new(&dst), dtype)?;
    let a = std::fs::metadata(&src).map(|m| m.len()).unwrap_or(0);
    let b = std::fs::metadata(&dst).map(|m| m.len()).unwrap_or(0);
    println!("quantized {src} ({:.2} MB) -> {dst} ({:.2} MB, {dtype:?})", a as f64 / 1e6, b as f64 / 1e6);
    Ok(())
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    let p = model_path(args);
    let mo = mem_opts(args);
    let mut m = Model::load_opts(&p, &mo)?;
    let n: usize = flag(args, "--tokens").and_then(|v| v.parse().ok()).unwrap_or(64);
    let ids = format_chat(&m.tok, &[("user".to_string(), "Hello".to_string())]);
    let opts = GenOpts { max_new: n, temperature: 0.0, top_p: 0.9, top_k: 40, repeat_penalty: 1.0, seed: 1, stop: vec![] };
    // warm up
    let _ = m.generate(&ids, &GenOpts { max_new: 8, ..opts.clone() });
    let mut times = Vec::new();
    for _ in 0..3 {
        let out = m.generate(&ids, &opts);
        times.push(out.tokens_per_sec());
    }
    let best = times.iter().cloned().fold(0.0f64, f64::max);
    let avg = times.iter().sum::<f64>() / times.len() as f64;
    let st = m.stats();
    println!("model     : {}", p.display());
    println!("tokens    : {}", n);
    println!("mode      : {}", mode_desc(&mo));
    println!("tok/s     : {:.2} avg, {:.2} best", avg, best);
    if st.offload {
        println!("disk      : {} reads, {:.2} MB (warmup + 3 runs)", st.disk_reads, st.disk_bytes as f64 / 1e6);
    }
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if line.starts_with("VmHWM") || line.starts_with("VmRSS") {
                println!("memory    : {}", line.split_whitespace().skip(1).collect::<Vec<_>>().join(" "));
            }
        }
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        help();
        return;
    }
    let cmd = args[0].as_str();
    let rest = &args[1..];
    let result = match cmd {
        "help" | "--help" | "-h" => {
            help();
            Ok(())
        }
        "serve" => {
            let p = model_path(rest);
            let host = flag(rest, "--host").unwrap_or_else(|| "127.0.0.1".to_string());
            let port: u16 = flag(rest, "--port").and_then(|v| v.parse().ok()).unwrap_or(8080);
            kuh_server::serve_opts(&p, &host, port, flag(rest, "--system"), &mem_opts(rest))
        }
        "info" => cmd_info(rest),
        "kb" => cmd_kb(rest),
        "generate" => cmd_generate(rest),
        "chat" => cmd_chat(rest),
        "quantize" => cmd_quantize(rest),
        "bench" => cmd_bench(rest),
        "search" => {
            let q: Vec<String> = rest.iter().filter(|a| !a.starts_with("--")).cloned().collect();
            let q = q.join(" ");
            let n: usize = flag(rest, "--max").and_then(|v| v.parse().ok()).unwrap_or(5);
            kuh_tools::net::search(&q, n).map(|rs| {
                for (i, r) in rs.iter().enumerate() {
                    println!("[{}] {}\n    {}\n    {}", i + 1, r.title, r.url, r.snippet);
                }
            })
        }
        "extract" => {
            let path = rest.iter().find(|a| !a.starts_with("--")).ok_or_else(|| "extract needs a FILE".to_string());
            path.and_then(|p| {
                let bytes = std::fs::read(p).map_err(|e| format!("read {p}: {e}"))?;
                let name = Path::new(p).file_name().and_then(|s| s.to_str()).unwrap_or(p);
                kuh_tools::docs::extract(name, &bytes).map(|t| println!("{t}"))
            })
        }
        "calc" => {
            let expr = rest.iter().filter(|a| !a.starts_with("--")).cloned().collect::<Vec<_>>().join(" ");
            kuh_tools::calc::eval(&expr).map(|v| println!("{v}"))
        }
        other => Err(format!("unknown command: {other}\nRun `kuh help`.")),
    };
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
