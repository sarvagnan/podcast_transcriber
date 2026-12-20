//! Preserve raw transcript characters and spacing on existing timestamp anchors.
//! Single source of truth for `web/transcript.js` and `pipeline/transcript_text.py`.

use std::sync::OnceLock;

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct WordToken {
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub before: Option<String>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

fn gap_split_re() -> &'static Option<Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?s)^([^\s\p{Ps}\p{Pi}]*)(\s*)(.*)$").ok())
}

/// Join word tokens using each token's `before` separator (defaulting to one space).
pub fn words_text(words: &[WordToken]) -> String {
    let mut out = String::new();
    for (i, w) in words.iter().enumerate() {
        if i > 0 {
            match w.before.as_deref() {
                Some(sep) => out.push_str(sep),
                None => out.push(' '),
            }
        }
        out.push_str(&w.text);
    }
    out
}

/// Attach unaligned raw text characters (punctuation, omitted CJK chars, spacing)
/// onto neighbouring timed words without modifying any timestamps.
/// Returns `(words, changed)`.
pub fn restore_text_with_flag(words: &[WordToken], text: &str) -> (Vec<WordToken>, bool) {
    if words.is_empty() || text.is_empty() || words_text(words) == text {
        return (words.to_vec(), false);
    }
    let mut result: Vec<WordToken> = Vec::with_capacity(words.len());
    let mut cursor = 0usize;

    for word in words {
        let token = word.text.trim();
        if token.is_empty() {
            return (words.to_vec(), false);
        }
        let Some(rel_at) = text[cursor..].find(token) else {
            return (words.to_vec(), false);
        };
        let at = cursor + rel_at;
        let gap = &text[cursor..at];
        let mut prefix = gap;
        let mut next = word.clone();

        if let Some(prev) = result.last_mut()
            && let Some(re) = gap_split_re()
            && let Some(caps) = re.captures(gap)
        {
            let tail = caps.get(1).map_or("", |m| m.as_str());
            let space = caps.get(2).map_or("", |m| m.as_str());
            let head = caps.get(3).map_or("", |m| m.as_str());
            prev.text.push_str(tail);
            if space == " " {
                next.before = None;
            } else {
                next.before = Some(space.to_string());
            }
            prefix = head;
        }
        let mut combined = String::with_capacity(prefix.len() + token.len());
        combined.push_str(prefix);
        combined.push_str(token);
        next.text = combined;
        result.push(next);
        cursor = at + token.len();
    }

    if let Some(last) = result.last_mut() {
        last.text.push_str(&text[cursor..]);
    }
    (result, true)
}

pub fn restore_text(words: &[WordToken], text: &str) -> Vec<WordToken> {
    restore_text_with_flag(words, text).0
}

#[derive(Debug, Deserialize)]
pub struct RestoreTextRequest {
    pub words: Vec<WordToken>,
    #[serde(default)]
    pub text: String,
}

#[derive(Debug, Serialize)]
pub struct RestoreTextResponse {
    pub words: Vec<WordToken>,
    pub changed: bool,
}

#[derive(Debug, Deserialize)]
pub struct WordsTextRequest {
    pub words: Vec<WordToken>,
}

#[derive(Debug, Serialize)]
pub struct WordsTextResponse {
    pub text: String,
}
