//! Web tools: DuckDuckGo HTML search (no API key) and page text extraction.

use serde::{Deserialize, Serialize};
use std::io::Read;
use std::time::Duration;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResult {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(8))
        .timeout(Duration::from_secs(15))
        .user_agent("Mozilla/5.0 (X11; Linux x86_64) KUH/0.1 (+https://github.com/MRAVLM/KUH)")
        .build()
}

pub fn http_get(url: &str) -> Result<String, String> {
    let resp = agent().get(url).call().map_err(|e| format!("GET {url}: {e}"))?;
    let mut s = resp.into_string().map_err(|e| format!("read {url}: {e}"))?;
    if s.len() > 2_000_000 {
        s.truncate(2_000_000);
    }
    Ok(s)
}

pub fn http_get_bytes(url: &str) -> Result<Vec<u8>, String> {
    let resp = agent().get(url).call().map_err(|e| format!("GET {url}: {e}"))?;
    let mut buf = Vec::new();
    resp.into_reader()
        .take(8 * 1024 * 1024)
        .read_to_end(&mut buf)
        .map_err(|e| format!("read {url}: {e}"))?;
    Ok(buf)
}

pub fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(if b[i] == b'+' { b' ' } else { b[i] });
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Decode the common HTML entities (named and numeric).
pub fn decode_entities(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '&' {
            let mut j = i + 1;
            while j < chars.len() && j < i + 12 && chars[j] != ';' && chars[j] != '&' && !chars[j].is_whitespace() {
                j += 1;
            }
            if j < chars.len() && chars[j] == ';' {
                let ent: String = chars[i + 1..j].iter().collect();
                let rep: Option<String> = match ent.as_str() {
                    "amp" => Some("&".into()),
                    "lt" => Some("<".into()),
                    "gt" => Some(">".into()),
                    "quot" => Some("\"".into()),
                    "apos" => Some("'".into()),
                    "nbsp" => Some(" ".into()),
                    "zwnj" => Some("\u{200c}".into()),
                    "zwj" => Some("\u{200d}".into()),
                    _ => {
                        if let Some(hex) = ent.strip_prefix("#x").or_else(|| ent.strip_prefix("#X")) {
                            u32::from_str_radix(hex, 16).ok().and_then(char::from_u32).map(|c| c.to_string())
                        } else if let Some(dec) = ent.strip_prefix('#') {
                            dec.parse::<u32>().ok().and_then(char::from_u32).map(|c| c.to_string())
                        } else {
                            None
                        }
                    }
                };
                if let Some(r) = rep {
                    out.push_str(&r);
                    i = j + 1;
                    continue;
                }
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn strip_range(s: &str, open: &str, close: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    loop {
        // case-insensitive search for the opening tag
        let lower = rest.to_ascii_lowercase();
        match lower.find(open) {
            Some(i) => {
                out.push_str(&rest[..i]);
                let after = &lower[i..];
                match after.find(close) {
                    Some(j) => rest = &rest[i + j + close.len()..],
                    None => break,
                }
            }
            None => {
                out.push_str(rest);
                break;
            }
        }
    }
    out
}

/// Convert HTML to readable plain text.
pub fn html_to_text(html: &str) -> String {
    let mut s = strip_range(html, "<script", "</script>");
    s = strip_range(&s, "<style", "</style>");
    s = strip_range(&s, "<noscript", "</noscript>");
    s = strip_range(&s, "<!--", "-->");
    let mut out = String::with_capacity(s.len());
    let mut in_tag = false;
    let mut tag = String::new();
    for ch in s.chars() {
        if ch == '<' {
            in_tag = true;
            tag.clear();
        } else if ch == '>' && in_tag {
            in_tag = false;
            let t = tag.trim().to_ascii_lowercase();
            if t.starts_with("br") || t.starts_with("/p") || t.starts_with("/div") || t.starts_with("/li")
                || t.starts_with("/tr") || t.starts_with("/h1") || t.starts_with("/h2") || t.starts_with("/h3")
                || t.starts_with("/h4") || t.starts_with("/section") || t.starts_with("/article")
            {
                out.push('\n');
            } else if t.starts_with("li") || t.starts_with("td") || t.starts_with("th") {
                out.push(' ');
            }
        } else if in_tag {
            tag.push(ch);
        } else {
            out.push(ch);
        }
    }
    let decoded = decode_entities(&out);
    // collapse whitespace, keep paragraphs
    let mut lines: Vec<String> = Vec::new();
    for line in decoded.lines() {
        let l = line.split_whitespace().collect::<Vec<_>>().join(" ");
        if !l.is_empty() {
            lines.push(l);
        }
    }
    lines.join("\n")
}

/// Search the web with DuckDuckGo (HTML endpoint, no API key needed).
pub fn search(query: &str, max_results: usize) -> Result<Vec<SearchResult>, String> {
    let q = query.trim();
    if q.is_empty() {
        return Err("empty search query".into());
    }
    let encoded: String = url_encode(q);
    let url = format!("https://html.duckduckgo.com/html/?q={}", encoded);
    let mut results = match http_get(&url) {
        Ok(html) => parse_ddg(&html, max_results),
        Err(_) => Vec::new(),
    };
    if results.is_empty() {
        // DuckDuckGo sometimes answers datacenter IPs with a bot challenge.
        // Fall back to the Bing RSS endpoint, which needs no API key.
        let rss_url = format!("https://www.bing.com/search?format=rss&count={}&q={}", max_results.max(5), encoded);
        if let Ok(xml) = http_get(&rss_url) {
            results = parse_bing_rss(&xml, max_results);
        }
    }
    results.truncate(max_results);
    Ok(results)
}

fn xml_tag(block: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let start = block.find(&open)? + open.len();
    let end = block[start..].find(&close)? + start;
    let raw = &block[start..end];
    let raw = raw.trim_start_matches("<![CDATA[").trim_end_matches("]]>").trim();
    Some(decode_entities(&html_to_text(raw)))
}

fn parse_bing_rss(xml: &str, max_results: usize) -> Vec<SearchResult> {
    let mut out = Vec::new();
    let mut rest = xml;
    while out.len() < max_results {
        let Some(i) = rest.find("<item>") else { break };
        let after = &rest[i + 6..];
        let Some(j) = after.find("</item>") else { break };
        let block = &after[..j];
        if let (Some(title), Some(url)) = (xml_tag(block, "title"), xml_tag(block, "link")) {
            let snippet = xml_tag(block, "description").unwrap_or_default();
            out.push(SearchResult { title, url, snippet });
        }
        rest = &after[j + 7..];
    }
    out
}

pub fn url_encode(s: &str) -> String {
    let mut out = String::new();
    for b in s.as_bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => out.push(*b as char),
            b' ' => out.push('+'),
            _ => out.push_str(&format!("%{:02X}", b)),
        }
    }
    out
}

fn parse_ddg(html: &str, max_results: usize) -> Vec<SearchResult> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while out.len() < max_results {
        let rest = &html[pos..];
        let Some(i) = rest.find("class=\"result__a\"") else { break };
        let abs = pos + i;
        // find the enclosing <a ...> start (search backwards for '<')
        let open = html[..abs].rfind('<').unwrap_or(abs);
        let Some(gt) = html[open..].find('>') else { break };
        let tag = &html[open..open + gt];
        let href = extract_attr(tag, "href").unwrap_or_default();
        let url = if let Some(u) = extract_param(&href, "uddg") {
            percent_decode(&u)
        } else if href.starts_with("//") {
            format!("https:{}", href)
        } else if href.starts_with('/') {
            format!("https://duckduckgo.com{}", href)
        } else {
            href.clone()
        };
        let title_start = open + gt + 1;
        let Some(end_a) = html[title_start..].find("</a>") else { break };
        let title = decode_entities(&html_to_text(&html[title_start..title_start + end_a]));
        // snippet follows
        let after = title_start + end_a;
        let snippet = if let Some(si) = html[after..].find("result__snippet") {
            let sabs = after + si;
            if let Some(sgt) = html[sabs..].find('>') {
                let sstart = sabs + sgt + 1;
                let snippet_len = html[sstart..].find("</a>").unwrap_or(300);
                decode_entities(&html_to_text(&html[sstart..sstart + snippet_len]))
            } else {
                String::new()
            }
        } else {
            String::new()
        };
        let overlap = html[after..].find("class=\"result__a\"").map(|k| after + k).unwrap_or(html.len());
        if !url.is_empty() && !title.is_empty() {
            out.push(SearchResult { title, url, snippet });
        }
        pos = overlap.max(title_start + end_a + 1);
    }
    out
}

fn extract_attr(tag: &str, name: &str) -> Option<String> {
    let lower = tag.to_ascii_lowercase();
    let key = format!("{}=\"", name.to_ascii_lowercase());
    let i = lower.find(&key)?;
    let start = i + key.len();
    let end = tag[start..].find('"')?;
    Some(decode_entities(&tag[start..start + end]))
}

fn extract_param(href: &str, name: &str) -> Option<String> {
    let q = href.split('?').nth(1)?;
    for part in q.split('&') {
        if let Some(v) = part.strip_prefix(&format!("{}=", name)) {
            return Some(v.to_string());
        }
    }
    None
}

/// Fetch a URL and return readable plain text.
pub fn fetch_page(url: &str, max_chars: usize) -> Result<String, String> {
    let body = http_get(url)?;
    let text = if body.contains("<html") || body.contains("<body") || body.contains("<div") {
        html_to_text(&body)
    } else {
        body
    };
    Ok(truncate_chars(&text, max_chars))
}

pub fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max_chars).collect();
    out.push('…');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn html_text_and_entities() {
        let h = "<html><head><style>x{}</style></head><body><h1>Hi &amp; سلام</h1><p>Line <b>one</b></p><script>bad()</script></body></html>";
        let t = html_to_text(h);
        assert!(t.contains("Hi & سلام"));
        assert!(t.contains("Line one"));
        assert!(!t.contains("bad()"));
        assert!(!t.contains("x{}"));
    }

    #[test]
    fn parse_results() {
        let html = r#"<div><a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fa%3Fb%3D1&amp;rut=xx">Example &amp; Title</a><a class="result__snippet">Some <b>snippet</b> here.</a></div><div><a class="result__a" href="https://rust-lang.org/">Rust</a><a class="result__snippet">Lang</a></div>"#;
        let r = parse_ddg(html, 5);
        assert_eq!(r.len(), 2);
        assert_eq!(r[0].url, "https://example.com/a?b=1");
        assert_eq!(r[0].title, "Example & Title");
        assert_eq!(r[0].snippet, "Some snippet here.");
        assert_eq!(r[1].url, "https://rust-lang.org/");
    }
}
