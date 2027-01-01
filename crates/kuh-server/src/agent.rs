//! The KUH agent: turns a chat request into a prompt, optionally adds web
//! results and file/audio context, runs the model and splits reasoning.

use kuh_core::model::{format_chat, GenOpts, Model};
use kuh_core::tokenizer;
use kuh_tools::kb::{is_strong, KnowledgeBase};
use kuh_tools::net;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatReq {
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub web: bool,
    #[serde(default)]
    pub think: bool,
    /// Use the offline knowledge base when it can answer directly. Default: true.
    #[serde(default)]
    pub kb: Option<bool>,
    pub temperature: Option<f32>,
    pub max_tokens: Option<usize>,
    pub seed: Option<u64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Source {
    pub index: usize,
    pub title: String,
    pub url: String,
    pub snippet: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatRes {
    pub answer: String,
    pub thinking: Option<String>,
    pub sources: Vec<Source>,
    /// Where the answer came from: "kb" (offline knowledge base), "web" or "model".
    pub grounding: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub seconds: f64,
    pub tokens_per_sec: f64,
    pub finish_reason: String,
}

pub struct Agent {
    pub model: Model,
    pub system: Option<String>,
    pub kb: KnowledgeBase,
    pub last_prompt_preview: String,
}

fn load_kb() -> KnowledgeBase {
    let dir = std::env::var("KUH_KB")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("knowledge"));
    if dir.is_dir() {
        KnowledgeBase::load_dir(&dir)
    } else {
        KnowledgeBase::empty()
    }
}

fn last_user(messages: &[ChatMessage]) -> String {
    messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(|m| m.content.clone())
        .unwrap_or_default()
}

fn web_context(query: &str) -> (String, Vec<Source>) {
    let q: String = query.split_whitespace().collect::<Vec<_>>().join(" ");
    let q: String = q.chars().take(160).collect();
    let mut sources = Vec::new();
    let Ok(results) = net::search(&q, 4) else {
        return (String::new(), sources);
    };
    if results.is_empty() {
        return (String::new(), sources);
    }
    let mut ctx = String::new();
    for (i, r) in results.iter().take(3).enumerate() {
        let page = net::fetch_page(&r.url, 700).unwrap_or_default();
        let body = if page.trim().is_empty() { r.snippet.clone() } else { page };
        let body: String = body.chars().take(600).collect();
        let idx = i + 1;
        ctx.push_str(&format!("[{}] {}\n{}\n{}\n\n", idx, r.title, r.url, body));
        sources.push(Source { index: idx, title: r.title.clone(), url: r.url.clone(), snippet: r.snippet.clone() });
    }
    (ctx, sources)
}

impl Agent {
    pub fn new(model: Model, system: Option<String>) -> Agent {
        Agent { model, system, kb: load_kb(), last_prompt_preview: String::new() }
    }

    pub fn with_kb(mut self, kb: KnowledgeBase) -> Agent {
        self.kb = kb;
        self
    }

    /// Build prompt ids for the conversation, keeping it inside the model's
    /// context window (oldest turns are dropped first).
    fn build_prompt(
        &self,
        messages: &[(String, String)],
        max_new: usize,
    ) -> Vec<u32> {
        let max_seq = self.model.cfg.max_seq;
        let reserve = max_new.min(max_seq / 2).max(1);
        let budget = max_seq.saturating_sub(reserve).max(8);
        let mut start = 0usize;
        loop {
            let ids = format_chat(&self.model.tok, &messages[start..]);
            if ids.len() <= budget || start + 1 >= messages.len() {
                if ids.len() > budget {
                    // Last resort: keep the tail so the question survives.
                    return ids[ids.len() - budget..].to_vec();
                }
                return ids;
            }
            start += 1;
        }
    }

    pub fn chat(&mut self, req: &ChatReq) -> ChatRes {
        let started = Instant::now();
        let question = last_user(&req.messages);
        let mut sources = Vec::new();
        let mut turns: Vec<(String, String)> = Vec::new();
        if let Some(sys) = &self.system {
            if !sys.trim().is_empty() {
                turns.push(("system".into(), sys.clone()));
            }
        }
        for m in &req.messages {
            if m.role == "system" {
                continue;
            }
            if m.content.trim().is_empty() {
                continue;
            }
            let role = if m.role == "assistant" { "assistant" } else { "user" };
            turns.push((role.to_string(), m.content.clone()));
        }
        if turns.is_empty() {
            return ChatRes {
                answer: String::new(),
                thinking: None,
                sources: vec![],
                grounding: "model".into(),
                prompt_tokens: 0,
                completion_tokens: 0,
                seconds: 0.0,
                tokens_per_sec: 0.0,
                finish_reason: "empty".into(),
            };
        }
        // Offline-first: answer directly from the local knowledge base when it
        // matches the question well. This path does not run the small model.
        let use_kb = req.kb.unwrap_or(true);
        if use_kb && !self.kb.is_empty() && !question.trim().is_empty() {
            let hits = self.kb.search(&question, 3);
            if let Some(top) = hits.first() {
                if is_strong(top) {
                    let snippet: String = top.text.chars().take(160).collect();
                    let sources = vec![Source {
                        index: 1,
                        title: top.title.clone(),
                        url: format!("kb://{}", top.id),
                        snippet,
                    }];
                    let seconds = started.elapsed().as_secs_f64();
                    return ChatRes {
                        answer: top.text.clone(),
                        thinking: None,
                        sources,
                        grounding: "kb".into(),
                        prompt_tokens: 0,
                        completion_tokens: 0,
                        seconds,
                        tokens_per_sec: 0.0,
                        finish_reason: "knowledge".into(),
                    };
                }
            }
        }
        let mut grounding = "model";
        if req.web && !question.trim().is_empty() {
            let (ctx, srcs) = web_context(&question);
            if !ctx.is_empty() {
                // Replace the last user turn with a grounded prompt.
                if let Some(last) = turns.last_mut() {
                    last.1 = format!(
                        "Web results:\n{}\nAnswer the question using the results above and cite them like [1].\nQuestion: {}",
                        ctx, question
                    );
                }
                sources = srcs;
                grounding = "web";
            }
        }
        let max_new = req.max_tokens.unwrap_or(160).max(1);
        let ids = self.build_prompt(&turns, max_new);
        self.last_prompt_preview = self.model.tok.decode(&ids, false);
        let opts = GenOpts {
            max_new,
            temperature: req.temperature.unwrap_or(0.7),
            top_p: 0.9,
            top_k: 40,
            repeat_penalty: 1.1,
            seed: req.seed.unwrap_or(42),
            stop: vec![],
        };
        let out = self.model.generate(&ids, &opts);
        let raw = out.text.replace(tokenizer::BOS, "").replace(tokenizer::PAD, "");
        let (thinking, answer) = tokenizer::split_thinking(&raw);
        let thinking = if req.think { thinking } else { None };
        let mut answer = answer.replace(tokenizer::EOS, "").trim().to_string();
        if answer.is_empty() && thinking.is_none() {
            answer = raw.replace(tokenizer::THINK, "").replace(tokenizer::ENDTHINK, "").trim().to_string();
        }
        let seconds = started.elapsed().as_secs_f64();
        ChatRes {
            answer,
            thinking,
            sources,
            grounding: grounding.into(),
            prompt_tokens: out.prompt_tokens,
            completion_tokens: out.completion_tokens,
            seconds,
            tokens_per_sec: if seconds > 0.0 { out.completion_tokens as f64 / seconds } else { 0.0 },
            finish_reason: out.finish_reason,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_stays_in_context() {
        let model = Model::load(std::path::Path::new("../../models/kuh-tiny.kuh")).unwrap();
        let agent = Agent::new(model, Some("You are KUH.".into()));
        let mut turns = Vec::new();
        for i in 0..30 {
            turns.push(("user".to_string(), format!("question number {i} with some words")));
            turns.push(("assistant".to_string(), format!("answer number {i}")));
        }
        let ids = agent.build_prompt(&turns, 64);
        assert!(ids.len() <= agent.model.cfg.max_seq - 64);
    }
}
