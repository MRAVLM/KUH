//! Offline knowledge base: load local documents and search them with BM25.
//!
//! Supported files in the knowledge directory:
//!   - `.jsonl`: one JSON object per line with `title`, `text`, optional `id`,
//!     `lang` and `source`.
//!   - `.txt` / `.md`: one document per file; the title is the file name.
//!
//! The index is tiny: only token counts per document are kept in memory.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KbDoc {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub lang: String,
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub source: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct KbHit {
    pub id: String,
    pub title: String,
    pub lang: String,
    pub text: String,
    pub source: String,
    pub score: f32,
    /// Share of question keywords found in this document (0..1).
    pub coverage: f32,
    pub matched: usize,
}

#[derive(Debug, Clone)]
struct Entry {
    id: String,
    title: String,
    lang: String,
    text: String,
    source: String,
    tf: HashMap<String, u32>,
    len: usize,
}

pub struct KnowledgeBase {
    entries: Vec<Entry>,
    df: HashMap<String, u32>,
    avg_len: f32,
    pub dir: String,
}

const EN_STOP: &[&str] = &[
    "what", "is", "the", "of", "in", "a", "an", "to", "and", "how", "many", "which", "who", "are",
    "does", "do", "on", "for", "was", "were", "when", "where", "did", "at", "that", "this", "it",
    "its", "be", "by", "with", "from", "as", "or", "can", "you", "i", "we", "they", "he", "she",
    "there", "about", "tell", "me", "please", "s", "special", "planet", "body",
];

const FA_STOP: &[&str] = &[
    "چیست", "کجاست", "کدام", "چند", "است", "هستند", "هست", "بود", "که", "چه", "را", "از", "در",
    "به", "با", "برای", "این", "آن", "آیا", "های", "ها", "می", "هم", "تا", "بر", "و", "یا",
    "من", "تو", "او", "ما", "شما", "آنها", "خود", "هر", "همه", "لطفا", "بگو", "درباره",
    "ویژگی", "دارد", "دارند", "زمانی", "چقدر", "چگونه", "کجا", "شود", "میشود",
];

/// Convert a character to a normalized form for search comparison.
fn norm_char(c: char) -> Option<char> {
    let c = match c {
        c if c.is_whitespace() => return Some(' '),
        '\u{200C}' | '\u{200D}' | '\u{200E}' | '\u{200F}' => return Some(' '),
        '\u{0640}' => return None, // tatweel
        '\u{064B}'..='\u{065F}' | '\u{0670}' => return None, // diacritics
        '\u{06F0}'..='\u{06F9}' => char::from_u32('0' as u32 + (c as u32 - 0x06F0)).unwrap(),
        '\u{0660}'..='\u{0669}' => char::from_u32('0' as u32 + (c as u32 - 0x0660)).unwrap(),
        'ي' | 'ئ' => 'ی',
        'ك' => 'ک',
        'أ' | 'إ' | 'آ' | 'ٱ' => 'ا',
        'ة' => 'ه',
        'ؤ' => 'و',
        'ء' => return None,
        _ => c,
    };
    let lower = c.to_lowercase();
    let mut out = None;
    for lc in lower {
        if lc.is_alphanumeric() {
            out = Some(lc);
        }
    }
    out
}

fn normalize_into(s: &str, out: &mut String) {
    for c in s.chars() {
        match norm_char(c) {
            Some(' ') => {
                if !out.ends_with(' ') {
                    out.push(' ');
                }
            }
            Some(c) => out.push(c),
            None => {}
        }
    }
}

fn is_stop(t: &str) -> bool {
    EN_STOP.contains(&t) || FA_STOP.contains(&t)
}

fn tokens(s: &str) -> Vec<String> {
    let mut norm = String::with_capacity(s.len());
    normalize_into(s, &mut norm);
    norm.split_whitespace().map(|t| t.to_string()).collect()
}

/// Light Persian stemming: drop ezafe "ی" after a vowel (دریای -> دریا).
fn stem_token(t: &str) -> String {
    let is_fa = t.chars().any(|c| ('\u{0600}'..='\u{06FF}').contains(&c));
    if is_fa {
        let chars: Vec<char> = t.chars().collect();
        let n = chars.len();
        if n >= 4 && chars[n - 2] == 'ا' && chars[n - 1] == 'ی' {
            return chars[..n - 1].iter().collect();
        }
    }
    t.to_string()
}

fn content_tokens(s: &str) -> Vec<String> {
    tokens(s).into_iter()
        .filter(|t| t.len() > 1 && !is_stop(t))
        .map(|t| stem_token(&t))
        .collect()
}

fn detect_lang(query: &str) -> &'static str {
    if query.chars().any(|c| ('\u{0600}'..='\u{06FF}').contains(&c)) {
        "fa"
    } else {
        "en"
    }
}

impl KnowledgeBase {
    pub fn empty() -> KnowledgeBase {
        KnowledgeBase { entries: Vec::new(), df: HashMap::new(), avg_len: 1.0, dir: String::new() }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Load every `.jsonl`, `.txt` and `.md` file in `dir` (non-recursive).
    pub fn load_dir(dir: &Path) -> KnowledgeBase {
        let mut kb = KnowledgeBase::empty();
        kb.dir = dir.display().to_string();
        let Ok(rd) = std::fs::read_dir(dir) else {
            return kb;
        };
        let mut paths: Vec<_> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
        paths.sort();
        let mut docs: Vec<KbDoc> = Vec::new();
        for path in paths {
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
            if ext == "jsonl" {
                if let Ok(txt) = std::fs::read_to_string(&path) {
                    for (i, line) in txt.lines().enumerate() {
                        let line = line.trim();
                        if line.is_empty() {
                            continue;
                        }
                        match serde_json::from_str::<KbDoc>(line) {
                            Ok(mut d) => {
                                if d.id.is_empty() {
                                    d.id = format!("{}-{}", path.file_stem().and_then(|s| s.to_str()).unwrap_or("doc"), i);
                                }
                                if d.title.trim().is_empty() || d.text.trim().is_empty() {
                                    continue;
                                }
                                if d.lang.is_empty() {
                                    d.lang = detect_lang(&d.title).to_string();
                                }
                                if d.source.is_empty() {
                                    d.source = path.file_name().and_then(|s| s.to_str()).unwrap_or("file").to_string();
                                }
                                docs.push(d);
                            }
                            Err(e) => eprintln!("kb: skip {}:{}: {e}", path.display(), i + 1),
                        }
                    }
                }
            } else if ext == "txt" || ext == "md" {
                let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
                if stem.eq_ignore_ascii_case("readme") {
                    continue;
                }
                if let Ok(txt) = std::fs::read_to_string(&path) {
                    let text = txt.trim();
                    if text.is_empty() {
                        continue;
                    }
                    let title = path.file_stem().and_then(|s| s.to_str()).unwrap_or("doc").to_string();
                    docs.push(KbDoc {
                        id: format!("file-{}", title.to_lowercase().replace(' ', "-")),
                        title,
                        lang: detect_lang(text).to_string(),
                        text: text.to_string(),
                        source: path.file_name().and_then(|s| s.to_str()).unwrap_or("file").to_string(),
                    });
                }
            }
        }
        for d in docs {
            kb.insert(d);
        }
        kb.finish();
        kb
    }

    fn insert(&mut self, d: KbDoc) {
        let mut tf: HashMap<String, u32> = HashMap::new();
        let mut len = 0usize;
        // Title tokens count twice so the topic name has more weight.
        for _ in 0..2 {
            for t in content_tokens(&d.title) {
                *tf.entry(t).or_insert(0) += 1;
                len += 1;
            }
        }
        for t in content_tokens(&d.text) {
            *tf.entry(t).or_insert(0) += 1;
            len += 1;
        }
        self.entries.push(Entry {
            id: d.id,
            title: d.title,
            lang: d.lang,
            text: d.text,
            source: d.source,
            tf,
            len,
        });
    }

    fn finish(&mut self) {
        self.df.clear();
        let mut total = 0usize;
        for e in &self.entries {
            total += e.len;
            for t in e.tf.keys() {
                *self.df.entry(t.clone()).or_insert(0) += 1;
            }
        }
        self.avg_len = if self.entries.is_empty() { 1.0 } else { (total as f32 / self.entries.len() as f32).max(1.0) };
    }

    /// BM25 search. `strong` says whether the top hit likely answers the question.
    pub fn search(&self, query: &str, max: usize) -> Vec<KbHit> {
        let mut q = content_tokens(query);
        if q.is_empty() {
            // Query made only of stopwords (e.g. a translation of "one"): keep every token.
            q = tokens(query).into_iter().map(|t| stem_token(&t)).collect();
        }
        if q.is_empty() || self.entries.is_empty() {
            return vec![];
        }
        let qlang = detect_lang(query);
        let n = self.entries.len() as f32;
        let k1 = 1.2f32;
        let b = 0.75f32;
        let mut uniq: Vec<String> = Vec::new();
        for t in &q {
            if !uniq.contains(t) {
                uniq.push(t.clone());
            }
        }
        let mut hits: Vec<KbHit> = Vec::new();
        for e in &self.entries {
            let mut score = 0.0f32;
            let mut matched = 0usize;
            for t in &uniq {
                let f = *e.tf.get(t).unwrap_or(&0) as f32;
                if f > 0.0 {
                    matched += 1;
                    let df = *self.df.get(t).unwrap_or(&1) as f32;
                    let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln();
                    score += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * e.len as f32 / self.avg_len));
                }
            }
            if matched == 0 {
                continue;
            }
            let coverage = matched as f32 / uniq.len() as f32;
            if e.lang == qlang {
                score *= 1.25;
            }
            hits.push(KbHit {
                id: e.id.clone(),
                title: e.title.clone(),
                lang: e.lang.clone(),
                text: e.text.clone(),
                source: e.source.clone(),
                score,
                coverage,
                matched,
            });
        }
        hits.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        hits.truncate(max);
        hits
    }
}

/// True when the hit covers most of the question keywords.
pub fn is_strong(hit: &KbHit) -> bool {
    hit.coverage >= 0.66 && hit.matched >= 1
}

#[cfg(test)]
mod tests {
    use super::*;

    fn doc(id: &str, title: &str, lang: &str, text: &str) -> KbDoc {
        KbDoc { id: id.into(), title: title.into(), lang: lang.into(), text: text.into(), source: "test".into() }
    }

    fn sample() -> KnowledgeBase {
        let mut kb = KnowledgeBase::empty();
        kb.insert(doc("fr", "France", "en", "France is a country in Europe. Its capital is Paris."));
        kb.insert(doc("ir", "فرانسه", "fa", "فرانسه کشوری در اروپا است. پایتخت آن پاریس است."));
        kb.insert(doc("fe", "Iron", "en", "The chemical symbol of iron is Fe."));
        kb.finish();
        kb
    }

    #[test]
    fn finds_capital_en() {
        let kb = sample();
        let hits = kb.search("What is the capital of France?", 3);
        assert_eq!(hits[0].title, "France");
        assert!(is_strong(&hits[0]));
        assert!(hits[0].text.contains("Paris"));
    }

    #[test]
    fn finds_capital_fa_with_digits_and_arabic_letters() {
        let kb = sample();
        let hits = kb.search("پايتخت فرانسه كجاست؟", 3);
        assert_eq!(hits[0].title, "فرانسه");
        assert!(is_strong(&hits[0]));
    }

    #[test]
    fn unrelated_query_is_weak() {
        let kb = sample();
        let hits = kb.search("How do I bake a chocolate cake?", 3);
        assert!(hits.is_empty() || !is_strong(&hits[0]));
    }

    #[test]
    fn persian_ezafe_matches_stem() {
        let mut kb = KnowledgeBase::empty();
        kb.insert(doc("caspian", "دریای خزر", "fa", "دریای خزر در شمال ایران است."));
        kb.insert(doc("alborz", "البرز", "fa", "رشته‌کوه البرز در شمال ایران است."));
        kb.finish();
        let hits = kb.search("کدام دریا در شمال ایران است؟", 3);
        assert_eq!(hits[0].id, "caspian");
        assert!(is_strong(&hits[0]));
    }

    #[test]
    fn stopword_only_translation_query_still_finds_doc() {
        let mut kb = KnowledgeBase::empty();
        kb.insert(doc("one", "ترجمه به انگلیسی: یک", "fa", "one"));
        kb.insert(doc("please", "ترجمه به انگلیسی: لطفاً", "fa", "please"));
        kb.finish();
        let hits = kb.search("ترجمه به انگلیسی: یک", 3);
        assert_eq!(hits[0].id, "one");
        assert!(is_strong(&hits[0]));
    }

    #[test]
    fn generic_question_words_are_ignored() {
        let mut kb = KnowledgeBase::empty();
        kb.insert(doc("mercury", "Mercury", "en", "Mercury is closest to the Sun."));
        kb.insert(doc("gold", "Gold", "en", "Gold is a metal."));
        kb.finish();
        let hits = kb.search("What is special about the planet Mercury?", 3);
        assert_eq!(hits[0].id, "mercury");
        assert!(is_strong(&hits[0]));
    }
}
