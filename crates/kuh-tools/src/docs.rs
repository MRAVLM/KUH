//! File understanding: plain text, HTML, PDF, DOCX, XLSX, PPTX, images, audio.

use crate::media;
use crate::net::{decode_entities, html_to_text};
use flate2::read::ZlibDecoder;
use std::io::{Cursor, Read};

pub fn extension(filename: &str) -> String {
    filename.rsplit('.').next().unwrap_or("").to_ascii_lowercase()
}

/// Extract readable text from a file. `filename` is used to pick the parser.
pub fn extract(filename: &str, bytes: &[u8]) -> Result<String, String> {
    let ext = extension(filename);
    match ext.as_str() {
        "txt" | "md" | "markdown" | "csv" | "tsv" | "json" | "jsonl" | "xml" | "yaml" | "yml" | "toml"
        | "rs" | "py" | "js" | "ts" | "tsx" | "jsx" | "c" | "h" | "cpp" | "go" | "java" | "sh" | "sql"
        | "css" | "log" | "ini" | "conf" => Ok(String::from_utf8_lossy(bytes).into_owned()),
        "html" | "htm" | "xhtml" => Ok(html_to_text(&String::from_utf8_lossy(bytes))),
        "pdf" => pdf_text(bytes),
        "docx" => docx_text(bytes),
        "xlsx" => xlsx_text(bytes),
        "pptx" => pptx_text(bytes),
        "png" | "jpg" | "jpeg" | "webp" | "gif" | "bmp" => media::image_to_text(filename, bytes),
        "wav" | "mp3" | "ogg" | "m4a" | "flac" | "webm" | "opus" => media::transcribe_audio(filename, bytes),
        _ => {
            if bytes.iter().take(4096).all(|b| *b == 0 || *b == 9 || *b == 10 || *b == 13 || *b >= 32) {
                Ok(String::from_utf8_lossy(bytes).into_owned())
            } else {
                Err(format!("unsupported file type: .{}", ext))
            }
        }
    }
}

// ---------------------------------------------------------------- PDF

fn temp_path(ext: &str) -> std::path::PathBuf {
    use std::time::{SystemTime, UNIX_EPOCH};
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    std::env::temp_dir().join(format!("kuh-{}-{}.{}", std::process::id(), nanos, ext))
}

fn pdf_text(bytes: &[u8]) -> Result<String, String> {
    // Prefer poppler's pdftotext when installed: it handles CID fonts.
    let tmp = temp_path("pdf");
    if std::fs::write(&tmp, bytes).is_ok() {
        if let Ok(out) = std::process::Command::new("pdftotext")
            .args(["-layout", tmp.to_str().unwrap_or(""), "-"])
            .output()
        {
            let _ = std::fs::remove_file(&tmp);
            if out.status.success() {
                let t = String::from_utf8_lossy(&out.stdout).into_owned();
                if !t.trim().is_empty() {
                    return Ok(t);
                }
            }
        } else {
            let _ = std::fs::remove_file(&tmp);
        }
    }
    let t = builtin_pdf_text(bytes);
    if t.trim().is_empty() {
        return Err("could not extract text from PDF (install poppler-utils for pdftotext for complex PDFs)".into());
    }
    Ok(t)
}

fn builtin_pdf_text(bytes: &[u8]) -> String {
    let mut out = String::new();
    let mut i = 0usize;
    while i + 6 < bytes.len() {
        if &bytes[i..i + 6] == b"stream" {
            let mut s = i + 6;
            if s < bytes.len() && bytes[s] == b'\r' {
                s += 1;
            }
            if s < bytes.len() && bytes[s] == b'\n' {
                s += 1;
            }
            // find endstream
            let mut e = s;
            while e + 9 <= bytes.len() && &bytes[e..e + 9] != b"endstream" {
                e += 1;
            }
            if e + 9 > bytes.len() {
                break;
            }
            let raw = &bytes[s..e];
            let mut dec = Vec::new();
            if ZlibDecoder::new(raw).read_to_end(&mut dec).is_ok() && !dec.is_empty() {
                let txt = strings_from_content(&dec);
                if !txt.trim().is_empty() {
                    out.push_str(&txt);
                    out.push('\n');
                }
            } else {
                let txt = strings_from_content(raw);
                if !txt.trim().is_empty() {
                    out.push_str(&txt);
                    out.push('\n');
                }
            }
            i = e + 9;
        } else {
            i += 1;
        }
    }
    out
}

/// Pull literal strings out of a PDF content stream: `(text) Tj` and `[(a) -20 (b)] TJ`.
fn strings_from_content(content: &[u8]) -> String {
    let mut out = String::new();
    let mut i = 0usize;
    let mut last_was_text = false;
    while i < content.len() {
        if content[i] == b'(' {
            let mut j = i + 1;
            let mut depth = 1;
            let mut buf = Vec::new();
            while j < content.len() && depth > 0 {
                match content[j] {
                    b'\\' if j + 1 < content.len() => {
                        let n = content[j + 1];
                        match n {
                            b'n' => buf.push(b'\n'),
                            b'r' => buf.push(b'\r'),
                            b't' => buf.push(b'\t'),
                            b'(' | b')' | b'\\' => buf.push(n),
                            b'0'..=b'7' => {
                                let mut v = 0u32;
                                let mut k = 0;
                                while k < 3 && j + 1 + k < content.len() && (b'0'..=b'7').contains(&content[j + 1 + k]) {
                                    v = v * 8 + (content[j + 1 + k] - b'0') as u32;
                                    k += 1;
                                }
                                buf.push(v as u8);
                                j += k;
                            }
                            _ => buf.push(n),
                        }
                        j += 2;
                    }
                    b'(' => {
                        depth += 1;
                        buf.push(b'(');
                        j += 1;
                    }
                    b')' => {
                        depth -= 1;
                        if depth > 0 {
                            buf.push(b')');
                        }
                        j += 1;
                    }
                    b => {
                        buf.push(b);
                        j += 1;
                    }
                }
            }
            let text = decode_pdf_string(&buf);
            if !text.is_empty() {
                if !last_was_text && !out.ends_with('\n') && !out.is_empty() && !out.ends_with(' ') {
                    out.push(' ');
                }
                out.push_str(&text);
                last_was_text = true;
            }
            i = j;
        } else if content[i] == b'T' && i + 1 < content.len() && (content[i + 1] == b'd' || content[i + 1] == b'D' || content[i + 1] == b'*') {
            out.push('\n');
            last_was_text = false;
            i += 2;
        } else {
            i += 1;
        }
    }
    out
}

fn decode_pdf_string(buf: &[u8]) -> String {
    if buf.len() >= 2 && buf[0] == 0xFE && buf[1] == 0xFF {
        let units: Vec<u16> = buf[2..]
            .chunks_exact(2)
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        return String::from_utf16_lossy(&units);
    }
    // PDFDocEncoding is close enough to Latin-1 for the ASCII range.
    buf.iter().map(|b| if *b >= 32 || *b == b'\n' || *b == b'\t' { *b as char } else { ' ' }).collect()
}

// ---------------------------------------------------------------- OOXML

fn open_zip(bytes: &[u8]) -> Result<zip::ZipArchive<Cursor<&[u8]>>, String> {
    zip::ZipArchive::new(Cursor::new(bytes)).map_err(|e| format!("bad zip container: {e}"))
}

fn read_zip_string<'a>(archive: &mut zip::ZipArchive<Cursor<&'a [u8]>>, name: &str) -> Result<String, String> {
    let mut f = archive.by_name(name).map_err(|e| format!("missing {name}: {e}"))?;
    let mut s = String::new();
    f.read_to_string(&mut s).map_err(|e| format!("read {name}: {e}"))?;
    Ok(s)
}

/// Collect the text of `<tag ...>text</tag>` runs inside `xml`.
fn collect_runs(xml: &str, tag: &str) -> Vec<String> {
    let open = format!("<{}", tag);
    let close = format!("</{}>", tag);
    let mut runs = Vec::new();
    let mut rest = xml;
    while let Some(i) = rest.find(&open) {
        let after = &rest[i + open.len()..];
        // skip to end of the opening tag; ignore self-closing tags
        let Some(gt) = after.find('>') else { break };
        if after[..gt].ends_with('/') {
            rest = &after[gt + 1..];
            continue;
        }
        let body = &after[gt + 1..];
        let Some(end) = body.find(&close) else { break };
        runs.push(decode_entities(&body[..end]));
        rest = &body[end + close.len()..];
    }
    runs
}

fn docx_text(bytes: &[u8]) -> Result<String, String> {
    let mut ar = open_zip(bytes)?;
    let xml = read_zip_string(&mut ar, "word/document.xml")?;
    let mut paragraphs = Vec::new();
    let mut rest = xml.as_str();
    while let Some(i) = rest.find("<w:p") {
        let after = &rest[i + 4..];
        let Some(gt) = after.find('>') else { break };
        if after[..gt].ends_with('/') {
            rest = &after[gt + 1..];
            continue;
        }
        let body = &after[gt + 1..];
        let Some(end) = body.find("</w:p>") else { break };
        let para = &body[..end];
        let mut line = String::new();
        for t in collect_runs(para, "w:t") {
            line.push_str(&t);
        }
        // tabs and breaks
        let line = line.replace('\u{0}', "");
        if !line.trim().is_empty() {
            paragraphs.push(line);
        }
        rest = &body[end + 6..];
    }
    Ok(paragraphs.join("\n"))
}

fn xlsx_text(bytes: &[u8]) -> Result<String, String> {
    let mut ar = open_zip(bytes)?;
    let shared: Vec<String> = match read_zip_string(&mut ar, "xl/sharedStrings.xml") {
        Ok(xml) => {
            let mut out = Vec::new();
            let mut rest = xml.as_str();
            while let Some(i) = rest.find("<si") {
                let after = &rest[i + 3..];
                let Some(gt) = after.find('>') else { break };
                if after[..gt].ends_with('/') {
                    rest = &after[gt + 1..];
                    continue;
                }
                let body = &after[gt + 1..];
                let Some(end) = body.find("</si>") else { break };
                out.push(collect_runs(&body[..end], "t").join(""));
                rest = &body[end + 5..];
            }
            out
        }
        Err(_) => Vec::new(),
    };
    let mut sheet_names: Vec<String> = (0..ar.len())
        .filter_map(|i| ar.by_index(i).ok().map(|f| f.name().to_string()))
        .filter(|n| n.starts_with("xl/worksheets/sheet") && n.ends_with(".xml"))
        .collect();
    sheet_names.sort();
    let mut out = String::new();
    for (si, name) in sheet_names.iter().enumerate() {
        let xml = read_zip_string(&mut ar, name)?;
        if sheet_names.len() > 1 {
            out.push_str(&format!("## Sheet {}\n", si + 1));
        }
        let mut rest = xml.as_str();
        while let Some(ri) = rest.find("<row") {
            let after = &rest[ri + 4..];
            let Some(gt) = after.find('>') else { break };
            let row = &after[gt + 1..];
            let Some(end) = row.find("</row>") else { break };
            let row_xml = &row[..end];
            let mut cells: Vec<String> = Vec::new();
            let mut crest = row_xml;
            while let Some(ci) = crest.find("<c") {
                let cafter = &crest[ci + 2..];
                let Some(cgt) = cafter.find('>') else { break };
                let attrs = &cafter[..cgt];
                let cbody = &cafter[cgt + 1..];
                let (inner, next) = if attrs.ends_with('/') {
                    ("", cbody)
                } else {
                    match cbody.find("</c>") {
                        Some(ce) => (&cbody[..ce], &cbody[ce + 4..]),
                        None => ("", cbody),
                    }
                };
                let is_shared = attrs.contains("t=\"s\"");
                let is_inline = attrs.contains("t=\"inlineStr\"") || attrs.contains("t=\"str\"");
                let val = if is_inline {
                    collect_runs(inner, "t").join("")
                } else if let Some(v) = collect_runs(inner, "v").first() {
                    if is_shared {
                        v.trim().parse::<usize>().ok().and_then(|k| shared.get(k).cloned()).unwrap_or_default()
                    } else {
                        v.clone()
                    }
                } else {
                    String::new()
                };
                cells.push(val.replace(['\n', '\r', '\t'], " "));
                crest = next;
            }
            out.push_str(&cells.join("\t"));
            out.push('\n');
            rest = &row[end + 6..];
        }
    }
    Ok(out)
}

fn pptx_text(bytes: &[u8]) -> Result<String, String> {
    let mut ar = open_zip(bytes)?;
    let mut slides: Vec<String> = (0..ar.len())
        .filter_map(|i| ar.by_index(i).ok().map(|f| f.name().to_string()))
        .filter(|n| n.starts_with("ppt/slides/slide") && n.ends_with(".xml"))
        .collect();
    slides.sort_by_key(|n| {
        n.trim_start_matches("ppt/slides/slide")
            .trim_end_matches(".xml")
            .parse::<usize>()
            .unwrap_or(0)
    });
    let mut out = String::new();
    for (i, name) in slides.iter().enumerate() {
        let xml = read_zip_string(&mut ar, name)?;
        out.push_str(&format!("## Slide {}\n", i + 1));
        for t in collect_runs(&xml, "a:t") {
            out.push_str(&t);
            out.push('\n');
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs() {
        let xml = r#"<w:p><w:r><w:t>Hello </w:t></w:r><w:r><w:t>world &amp; co</w:t></w:r></w:p>"#;
        assert_eq!(collect_runs(xml, "w:t"), vec!["Hello ", "world & co"]);
    }

    #[test]
    fn pdf_literal_strings() {
        let content = b"BT /F1 12 Tf (Hello PDF) Tj T* [(Wor) -20 (ld)] TJ ET";
        let s = strings_from_content(content);
        assert!(s.contains("Hello PDF"));
        assert!(s.contains("World"));
    }

    #[test]
    fn plain_text() {
        assert_eq!(extract("a.md", b"# hi").unwrap(), "# hi");
    }
}
