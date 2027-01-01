//! KUH HTTP server: web UI, JSON API and an OpenAI-compatible endpoint.
//! Uses only the standard library for networking (one thread per connection).

mod agent;

pub use agent::{Agent, ChatMessage, ChatReq, ChatRes, Source};
use kuh_core::model::{MemOpts, Model};
use kuh_tools::{docs, media};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const INDEX_HTML: &str = include_str!("index.html");
const LOGO_SVG: &str = include_str!("../../../assets/logo.svg");

struct Request {
    method: String,
    path: String,
    query: HashMap<String, String>,
    body: Vec<u8>,
}

struct Response {
    status: u16,
    content_type: String,
    body: Vec<u8>,
}

fn json_resp(status: u16, v: Value) -> Response {
    Response { status, content_type: "application/json; charset=utf-8".into(), body: v.to_string().into_bytes() }
}

fn err_resp(status: u16, msg: impl Into<String>) -> Response {
    json_resp(status, json!({"error": msg.into()}))
}

fn find_subslice(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

fn url_decode_plus(s: &str) -> String {
    kuh_tools::net::percent_decode(s)
}

fn parse_query(q: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for part in q.split('&') {
        if part.is_empty() {
            continue;
        }
        let (k, v) = part.split_once('=').unwrap_or((part, ""));
        map.insert(url_decode_plus(k), url_decode_plus(v));
    }
    map
}

fn read_request(stream: &mut TcpStream) -> Result<Request, String> {
    stream.set_read_timeout(Some(Duration::from_secs(60))).ok();
    let mut buf: Vec<u8> = Vec::new();
    let mut tmp = [0u8; 16384];
    let header_end;
    loop {
        let n = stream.read(&mut tmp).map_err(|e| format!("read: {e}"))?;
        if n == 0 {
            return Err("connection closed".into());
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(p) = find_subslice(&buf, b"\r\n\r\n") {
            header_end = p;
            break;
        }
        if buf.len() > 128 * 1024 {
            return Err("request headers too large".into());
        }
    }
    let head = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let mut lines = head.split("\r\n");
    let first = lines.next().unwrap_or("");
    let mut parts = first.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let target = parts.next().unwrap_or("/").to_string();
    let mut headers = HashMap::new();
    for l in lines {
        if let Some((k, v)) = l.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }
    let clen: usize = headers.get("content-length").and_then(|v| v.parse().ok()).unwrap_or(0);
    if clen > 64 * 1024 * 1024 {
        return Err("request body too large".into());
    }
    let mut body = buf[header_end + 4..].to_vec();
    while body.len() < clen {
        let n = stream.read(&mut tmp).map_err(|e| format!("read body: {e}"))?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&tmp[..n]);
    }
    body.truncate(clen);
    let (path, query) = match target.split_once('?') {
        Some((p, q)) => (p.to_string(), parse_query(q)),
        None => (target, HashMap::new()),
    };
    Ok(Request { method, path, query, body })
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        500 => "Internal Server Error",
        _ => "OK",
    }
}

fn write_response(stream: &mut TcpStream, resp: Response) {
    let headers = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n\r\n",
        resp.status,
        reason(resp.status),
        resp.content_type,
        resp.body.len()
    );
    let _ = stream.write_all(headers.as_bytes());
    let _ = stream.write_all(&resp.body);
    let _ = stream.flush();
}

fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn model_id(a: &Agent) -> String {
    let nm = a.model.cfg.name.to_lowercase();
    if nm.is_empty() {
        "kuh".to_string()
    } else if nm.starts_with("kuh") {
        nm
    } else {
        format!("kuh-{nm}")
    }
}

fn handle(agent: &Arc<Mutex<Agent>>, req: &Request) -> Response {
    let m = req.method.as_str();
    let p = req.path.as_str();
    match (m, p) {
        ("OPTIONS", _) => Response { status: 204, content_type: "text/plain".into(), body: vec![] },
        ("GET", "/") | ("GET", "/index.html") => {
            Response { status: 200, content_type: "text/html; charset=utf-8".into(), body: INDEX_HTML.as_bytes().to_vec() }
        }
        ("GET", "/logo.svg") => {
            Response { status: 200, content_type: "image/svg+xml".into(), body: LOGO_SVG.as_bytes().to_vec() }
        }
        ("GET", "/api/status") => {
            let a = agent.lock().unwrap();
            let st = a.model.stats();
            json_resp(
                200,
                json!({
                    "name": if st.name.is_empty() { "KUH".to_string() } else { st.name.clone() },
                    "version": env!("CARGO_PKG_VERSION"),
                    "config": a.model.cfg,
                    "stats": st,
                    "tools": {
                        "web_search": true,
                        "file_extract": ["txt","md","html","pdf","docx","xlsx","pptx","csv","json","code"],
                        "image": "decode + metadata + OCR via tesseract (optional)",
                        "audio": "ASR via whisper.cpp (optional), TTS via espeak-ng (optional)",
                        "calculator": true,
                        "knowledge_base": {
                            "documents": a.kb.len(),
                            "dir": a.kb.dir,
                            "mode": "offline BM25 retrieval; strong matches answer directly without the model"
                        }
                    }
                }),
            )
        }
        ("GET", "/v1/models") => {
            let a = agent.lock().unwrap();
            let id = model_id(&a);
            json_resp(200, json!({"object": "list", "data": [{"id": id, "object": "model", "created": now_secs(), "owned_by": "kuh"}]}))
        }
        ("POST", "/api/chat") => {
            let Ok(v) = serde_json::from_slice::<Value>(&req.body) else {
                return err_resp(400, "invalid JSON body");
            };
            let req: ChatReq = match serde_json::from_value(v) {
                Ok(r) => r,
                Err(e) => return err_resp(400, format!("bad chat request: {e}")),
            };
            let mut a = agent.lock().unwrap();
            let res = a.chat(&req);
            json_resp(200, serde_json::to_value(res).unwrap_or(json!({})))
        }
        ("POST", "/v1/chat/completions") => {
            let Ok(v) = serde_json::from_slice::<Value>(&req.body) else {
                return err_resp(400, "invalid JSON body");
            };
            let mut msgs = Vec::new();
            if let Some(arr) = v["messages"].as_array() {
                for m in arr {
                    let role = m["role"].as_str().unwrap_or("user").to_string();
                    let content = match &m["content"] {
                        Value::String(s) => s.clone(),
                        Value::Array(parts) => parts
                            .iter()
                            .filter_map(|p| p["text"].as_str())
                            .collect::<Vec<_>>()
                            .join("\n"),
                        _ => String::new(),
                    };
                    msgs.push(ChatMessage { role, content });
                }
            }
            let creq = ChatReq {
                messages: msgs,
                web: v["kuh_web"].as_bool().unwrap_or(false),
                think: true,
                kb: v["kuh_kb"].as_bool(),
                temperature: v["temperature"].as_f64().map(|x| x as f32),
                max_tokens: v["max_tokens"].as_u64().map(|x| x as usize),
                seed: v["seed"].as_u64(),
            };
            let mut a = agent.lock().unwrap();
            let res = a.chat(&creq);
            let id = format!("chatcmpl-kuh-{}", now_secs());
            let model_id = model_id(&a);
            json_resp(
                200,
                json!({
                    "id": id,
                    "object": "chat.completion",
                    "created": now_secs(),
                    "model": model_id,
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": res.answer},
                        "finish_reason": if res.finish_reason.is_empty() { "stop" } else { res.finish_reason.as_str() }
                    }],
                    "usage": {
                        "prompt_tokens": res.prompt_tokens,
                        "completion_tokens": res.completion_tokens,
                        "total_tokens": res.prompt_tokens + res.completion_tokens
                    }
                }),
            )
        }
        ("POST", "/api/extract") => {
            let name = req
                .query
                .get("name")
                .cloned()
                .unwrap_or_else(|| "upload.txt".to_string());
            match docs::extract(&name, &req.body) {
                Ok(text) => json_resp(200, json!({"name": name, "chars": text.chars().count(), "text": text})),
                Err(e) => err_resp(400, e),
            }
        }
        ("POST", "/api/speech") => {
            let name = req.query.get("name").cloned().unwrap_or_else(|| "audio.wav".to_string());
            match media::transcribe_audio(&name, &req.body) {
                Ok(text) => json_resp(200, json!({"text": text})),
                Err(e) => err_resp(400, e),
            }
        }
        ("POST", "/api/speak") => {
            let Ok(v) = serde_json::from_slice::<Value>(&req.body) else {
                return err_resp(400, "invalid JSON body");
            };
            let text = v["text"].as_str().unwrap_or("");
            let lang = v["lang"].as_str().unwrap_or("en");
            if text.trim().is_empty() {
                return err_resp(400, "empty text");
            }
            match media::synthesize_speech(text, lang) {
                Ok(wav) => Response { status: 200, content_type: "audio/wav".into(), body: wav },
                Err(e) => err_resp(400, e),
            }
        }
        ("POST", "/api/calc") => {
            let Ok(v) = serde_json::from_slice::<Value>(&req.body) else {
                return err_resp(400, "invalid JSON body");
            };
            let expr = v["expr"].as_str().unwrap_or("");
            match kuh_tools::calc::eval(expr) {
                Ok(x) => json_resp(200, json!({"expr": expr, "value": x})),
                Err(e) => err_resp(400, e),
            }
        }
        ("POST", "/api/kb") => {
            let Ok(v) = serde_json::from_slice::<Value>(&req.body) else {
                return err_resp(400, "invalid JSON body");
            };
            let q = v["query"].as_str().unwrap_or("");
            let n = v["max"].as_u64().unwrap_or(3) as usize;
            let a = agent.lock().unwrap();
            let hits = a.kb.search(q, n);
            json_resp(200, json!({"query": q, "documents": a.kb.len(), "results": hits}))
        }
        ("POST", "/api/search") => {
            let Ok(v) = serde_json::from_slice::<Value>(&req.body) else {
                return err_resp(400, "invalid JSON body");
            };
            let q = v["query"].as_str().unwrap_or("");
            let n = v["max"].as_u64().unwrap_or(5) as usize;
            match kuh_tools::net::search(q, n) {
                Ok(r) => json_resp(200, json!({"query": q, "results": r})),
                Err(e) => err_resp(400, e),
            }
        }
        _ => err_resp(404, format!("no route: {} {}", m, p)),
    }
}

pub fn serve(model_path: &Path, host: &str, port: u16, system: Option<String>) -> Result<(), String> {
    serve_opts(model_path, host, port, system, &MemOpts::default())
}

/// Like `serve`, with explicit memory options (low-RAM disk offload).
pub fn serve_opts(
    model_path: &Path,
    host: &str,
    port: u16,
    system: Option<String>,
    mem: &MemOpts,
) -> Result<(), String> {
    let model = Model::load_opts(model_path, mem)?;
    let stats = model.stats();
    let cfg = model.cfg.clone();
    let agent = Arc::new(Mutex::new(Agent::new(model, system)));
    let listener = TcpListener::bind((host, port)).map_err(|e| format!("bind {host}:{port}: {e}"))?;
    println!("KUH server listening on http://{host}:{port}");
    println!(
        "model: {} | {:.2}M total params, {:.2}M active | {} layers | {} experts (top-{}) | ctx {} | {:.2} MB | loaded in {:.0} ms",
        if stats.name.is_empty() { "KUH".to_string() } else { stats.name.clone() },
        stats.total_params as f64 / 1e6,
        stats.active_params as f64 / 1e6,
        cfg.n_layers,
        cfg.n_experts,
        cfg.top_k,
        cfg.max_seq,
        stats.file_bytes as f64 / 1e6,
        {
            let a = agent.lock().unwrap();
            a.model.load_ms
        }
    );
    if stats.offload {
        println!(
            "memory mode: low-ram (experts on disk, {} hot experts/layer in RAM, cache {} tensors); output is the same as full mode",
            stats.hot_experts, stats.cache_tensors
        );
    }
    for stream in listener.incoming() {
        match stream {
            Ok(mut s) => {
                let agent = Arc::clone(&agent);
                std::thread::spawn(move || {
                    let resp = match read_request(&mut s) {
                        Ok(req) => handle(&agent, &req),
                        Err(_) => err_resp(400, "bad request"),
                    };
                    write_response(&mut s, resp);
                });
            }
            Err(e) => eprintln!("accept error: {e}"),
        }
    }
    Ok(())
}

/// Test helper: handle one raw HTTP request (used by unit tests and embedders).
pub fn serve_once(agent: &Arc<Mutex<Agent>>, raw: &[u8]) -> Vec<u8> {
    // Parse from memory and return the serialized response.
    let split = find_subslice(raw, b"\r\n\r\n").unwrap_or(raw.len());
    let head = String::from_utf8_lossy(&raw[..split]).into_owned();
    let mut lines = head.split("\r\n");
    let first = lines.next().unwrap_or("");
    let mut parts = first.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let target = parts.next().unwrap_or("/").to_string();
    let mut clen = 0usize;
    for l in lines {
        if let Some((k, v)) = l.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                clen = v.trim().parse().unwrap_or(0);
            }
        }
    }
    let body = raw[split + 4..].to_vec();
    let body = if body.len() > clen && clen > 0 { body[..clen].to_vec() } else { body };
    let (path, query) = match target.split_once('?') {
        Some((p, q)) => (p.to_string(), parse_query(q)),
        None => (target, HashMap::new()),
    };
    let req = Request { method, path, query, body };
    let resp = handle(agent, &req);
    let headers = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        resp.status,
        reason(resp.status),
        resp.content_type,
        resp.body.len()
    );
    let mut out = headers.into_bytes();
    out.extend_from_slice(&resp.body);
    out
}
