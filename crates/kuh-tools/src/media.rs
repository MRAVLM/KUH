//! Image and audio tools.
//!
//! Image decoding runs in pure Rust (`image` crate). OCR, speech-to-text and
//! text-to-speech use local engines that the user installs once:
//!   * OCR  -> `tesseract`
//!   * ASR  -> whisper.cpp (`whisper-cli` or `whisper`) + a GGML model
//!   * TTS  -> `espeak-ng` (or `espeak`)
//! Nothing is sent to the network.

use std::io::Write;
use std::process::Command;

fn temp_path(ext: &str) -> std::path::PathBuf {
    use std::time::{SystemTime, UNIX_EPOCH};
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    std::env::temp_dir().join(format!("kuh-{}-{}.{}", std::process::id(), nanos, ext))
}

fn find_bin(env_key: &str, candidates: &[&str]) -> Option<String> {
    if let Ok(v) = std::env::var(env_key) {
        if !v.trim().is_empty() {
            return Some(v);
        }
    }
    for c in candidates {
        let ok = Command::new(c)
            .arg("--version")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map(|s| s.success() || s.code().is_some())
            .unwrap_or(false);
        if ok {
            return Some(c.to_string());
        }
    }
    None
}

/// Describe an image and run OCR when tesseract is available.
pub fn image_to_text(filename: &str, bytes: &[u8]) -> Result<String, String> {
    let img = image::load_from_memory(bytes).map_err(|e| format!("cannot decode image: {e}"))?;
    let (w, h) = (img.width(), img.height());
    let rgb = img.to_rgb8();
    let mut sum = [0u64; 3];
    let mut n = 0u64;
    let step = ((rgb.width() as usize * rgb.height() as usize) / 4096).max(1);
    for (i, p) in rgb.pixels().enumerate() {
        if i % step == 0 {
            sum[0] += p[0] as u64;
            sum[1] += p[1] as u64;
            sum[2] += p[2] as u64;
            n += 1;
        }
    }
    let avg = if n > 0 { [sum[0] / n, sum[1] / n, sum[2] / n] } else { [0, 0, 0] };
    let mut out = format!(
        "[image] file: {}\nsize: {}x{} px\nreduced size: {}x{}\naverage color: rgb({},{},{})\n",
        filename,
        w,
        h,
        w.min(768),
        (h as u64 * 768 / w.max(1) as u64).max(1),
        avg[0],
        avg[1],
        avg[2]
    );
    if let Some(bin) = find_bin("KUH_TESSERACT_BIN", &["tesseract"]) {
        let tmp = temp_path("png");
        if std::fs::write(&tmp, bytes).is_ok() {
            let mut text = String::new();
            for langs in ["eng+fas", "eng", "osd"] {
                if let Ok(o) = Command::new(&bin)
                    .args([tmp.to_str().unwrap_or(""), "stdout", "-l", langs])
                    .output()
                {
                    if o.status.success() {
                        let t = String::from_utf8_lossy(&o.stdout).trim().to_string();
                        if !t.is_empty() {
                            text = t;
                            break;
                        }
                    }
                }
            }
            let _ = std::fs::remove_file(&tmp);
            if !text.is_empty() {
                out.push_str("[ocr]\n");
                out.push_str(&text);
                out.push('\n');
            }
        }
    } else {
        out.push_str("[ocr] tesseract is not installed; only image metadata is available.\n");
    }
    Ok(out)
}

/// Transcribe an audio file with whisper.cpp if installed.
pub fn transcribe_audio(filename: &str, bytes: &[u8]) -> Result<String, String> {
    let Some(bin) = find_bin("KUH_WHISPER_BIN", &["whisper-cli", "whisper", "main"]) else {
        return Err(
            "speech-to-text needs whisper.cpp. Install `whisper-cli` (or set KUH_WHISPER_BIN) and set KUH_WHISPER_MODEL to a GGML model, e.g. models/ggml-base.bin".into(),
        );
    };
    let model = std::env::var("KUH_WHISPER_MODEL").unwrap_or_else(|_| "models/ggml-base.bin".to_string());
    if !std::path::Path::new(&model).exists() {
        return Err(format!(
            "whisper model not found at {model}. Download a GGML model and set KUH_WHISPER_MODEL."
        ));
    }
    let ext = super::docs::extension(filename);
    let tmp = temp_path(if ext.is_empty() { "wav" } else { &ext });
    std::fs::write(&tmp, bytes).map_err(|e| format!("cannot write temp audio: {e}"))?;
    let output = Command::new(&bin)
        .args(["-m", &model, "-f", tmp.to_str().unwrap_or(""), "-nt", "-l", "auto"])
        .output();
    let _ = std::fs::remove_file(&tmp);
    let output = output.map_err(|e| format!("cannot run {bin}: {e}"))?;
    let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if !output.status.success() && text.is_empty() {
        return Err(format!(
            "whisper failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    Ok(format!("[transcript]\n{text}"))
}

/// Text-to-speech with espeak-ng. Returns WAV bytes.
pub fn synthesize_speech(text: &str, lang: &str) -> Result<Vec<u8>, String> {
    let Some(bin) = find_bin("KUH_ESPEAK_BIN", &["espeak-ng", "espeak"]) else {
        return Err(
            "text-to-speech needs espeak-ng (or espeak). Install it or set KUH_ESPEAK_BIN.".into(),
        );
    };
    let voice = match lang {
        "" | "auto" => "en",
        l => l,
    };
    let tmp = temp_path("wav");
    let mut child = Command::new(&bin)
        .args(["-v", voice, "-s", "150", "-w", tmp.to_str().unwrap_or(""), "--", text])
        .spawn()
        .map_err(|e| format!("cannot run {bin}: {e}"))?;
    let status = child.wait().map_err(|e| e.to_string())?;
    if !status.success() {
        let _ = std::fs::remove_file(&tmp);
        return Err("espeak-ng failed".into());
    }
    let bytes = std::fs::read(&tmp).map_err(|e| e.to_string())?;
    let _ = std::fs::remove_file(&tmp);
    if bytes.is_empty() {
        return Err("espeak-ng produced no audio".into());
    }
    Ok(bytes)
}

/// Run an external program and return its stdout, for tool-style commands.
pub fn run_program(program: &str, args: &[&str], stdin: Option<&[u8]>, timeout_secs: u64) -> Result<String, String> {
    let mut child = Command::new(program)
        .args(args)
        .stdin(if stdin.is_some() { std::process::Stdio::piped() } else { std::process::Stdio::null() })
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| format!("cannot run {program}: {e}"))?;
    if let Some(data) = stdin {
        if let Some(mut si) = child.stdin.take() {
            let _ = si.write_all(data);
        }
    }
    let start = std::time::Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {
                if start.elapsed().as_secs() > timeout_secs {
                    let _ = child.kill();
                    return Err("tool timed out".into());
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            Err(e) => return Err(e.to_string()),
        }
    }
    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    let mut s = String::from_utf8_lossy(&out.stdout).into_owned();
    if s.is_empty() {
        s = String::from_utf8_lossy(&out.stderr).into_owned();
    }
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_metadata_works_without_ocr() {
        // 2x2 red PNG
        let mut buf = Vec::new();
        {
            let img = image::RgbImage::from_pixel(2, 2, image::Rgb([255, 0, 0]));
            let mut cur = std::io::Cursor::new(&mut buf);
            image::DynamicImage::ImageRgb8(img)
                .write_to(&mut cur, image::ImageFormat::Png)
                .unwrap();
        }
        let text = image_to_text("x.png", &buf).unwrap();
        assert!(text.contains("2x2"));
    }
}
