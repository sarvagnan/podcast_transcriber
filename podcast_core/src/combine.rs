//! Word-to-speaker alignment, sentence-level flicker smoothing, and frozen-diarizer stall detection.
//! Single source of truth for `web/combine.js`, `pipeline/combine.py`, and `pipeline/speaker_recovery.py`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::transcript::{WordToken, words_text};

pub const UNKNOWN: i32 = -1;
const MAX_GAP: f64 = 2.0;
const MIN_LEAD: f64 = 0.8;

#[inline]
fn finite_or(v: f64, fallback: f64) -> f64 {
    if v.is_finite() { v } else { fallback }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TimedWord {
    pub text: String,
    pub start: f64,
    pub end: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub before: Option<String>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct StallsRequest {
    pub word_starts: Vec<f64>,
    pub frames: usize,
    #[serde(default = "default_num_speakers")]
    pub num_speakers: usize,
    #[serde(default = "default_frame_sec")]
    pub frame_sec: f64,
    #[serde(default = "default_min_prob")]
    pub min_prob: f64,
}

fn default_num_speakers() -> usize {
    8
}
fn default_frame_sec() -> f64 {
    0.01
}
fn default_min_prob() -> f64 {
    0.3
}
fn default_max_flip_run() -> usize {
    2
}

#[derive(Debug, Clone, Serialize)]
pub struct StallsResponse {
    pub regions: Vec<[f64; 2]>,
}

/// Detect >=10s regions where diarizer probabilities are completely frozen below `min_prob`
/// while at least 3 transcribed words fall inside the span.
pub fn speaker_stalls(
    word_starts: &[f64],
    probs: &[f32],
    frames: usize,
    num_speakers: usize,
    frame_sec: f64,
    min_prob: f64,
) -> Vec<[f64; 2]> {
    let mut regions = Vec::new();
    let Some(expected) = frames.checked_mul(num_speakers) else {
        return regions;
    };
    if frames == 0
        || num_speakers == 0
        || !frame_sec.is_finite()
        || frame_sec <= 0.0
        || probs.len() < expected
    {
        return regions;
    }

    let mut start = 0usize;
    for i in 1..=frames {
        let mut changed = i == frames;
        if !changed {
            let off = i * num_speakers;
            let prev_off = (i - 1) * num_speakers;
            for s in 0..num_speakers {
                if probs[off + s] != probs[prev_off + s] {
                    changed = true;
                    break;
                }
            }
        }
        if !changed {
            continue;
        }
        if ((i - start) as f64) * frame_sec >= 10.0 {
            let base = start * num_speakers;
            let mut max_p = f32::NEG_INFINITY;
            for s in 0..num_speakers {
                let p = probs[base + s];
                if p > max_p {
                    max_p = p;
                }
            }
            if (max_p as f64) < min_prob {
                let a = (start as f64) * frame_sec;
                let b = (i as f64) * frame_sec;
                let mut count = 0usize;
                for &ws in word_starts {
                    if ws >= a && ws < b {
                        count += 1;
                        if count >= 3 {
                            regions.push([a, b]);
                            break;
                        }
                    }
                }
            }
        }
        start = i;
    }
    regions
}

#[derive(Debug, Clone, Deserialize)]
pub struct ValidRecoveryRequest {
    pub word_starts: Vec<f64>,
    pub orig_frames: usize,
    pub fresh_frames: usize,
    pub regions: Vec<[f64; 2]>,
    #[serde(default = "default_num_speakers")]
    pub num_speakers: usize,
    #[serde(default = "default_frame_sec")]
    pub frame_sec: f64,
    #[serde(default = "default_min_prob")]
    pub min_prob: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ValidRecoveryResponse {
    pub valid: bool,
}

pub fn valid_recovery(req: &ValidRecoveryRequest, fresh_probs: &[f32]) -> bool {
    let Some(expected) = req.orig_frames.checked_mul(req.num_speakers) else {
        return false;
    };
    if req.fresh_frames != req.orig_frames
        || fresh_probs.len() != expected
        || !req.frame_sec.is_finite()
        || req.frame_sec <= 0.0
    {
        return false;
    }
    if !fresh_probs.iter().all(|p| p.is_finite()) {
        return false;
    }
    if !speaker_stalls(
        &req.word_starts,
        fresh_probs,
        req.fresh_frames,
        req.num_speakers,
        req.frame_sec,
        req.min_prob,
    )
    .is_empty()
    {
        return false;
    }
    for &[a, b] in &req.regions {
        let lo = ((a / req.frame_sec).round().max(0.0) as usize).min(req.fresh_frames);
        let hi = ((b / req.frame_sec).round().max(0.0) as usize).min(req.fresh_frames);
        if hi <= lo {
            return false;
        }
        let slice = &fresh_probs[lo * req.num_speakers..hi * req.num_speakers];
        if !slice.iter().any(|&p| (p as f64) >= req.min_prob) {
            return false;
        }
    }
    true
}

fn assign_word_speaker(
    start: f64,
    end: f64,
    probs: &[f32],
    req: &CombineRequest,
    measure_leads: bool,
) -> (Option<i32>, f64, f64) {
    let num_frames = req.frames;
    let num_speakers = req.num_speakers;
    let frame_sec = req.frame_sec;
    let min_prob = req.min_prob;
    if num_frames == 0 || num_speakers == 0 || !frame_sec.is_finite() || frame_sec <= 0.0 {
        return (None, 0.0, 0.0);
    }
    let s = finite_or(start, 0.0);
    let e = finite_or(end, s);
    // Round on the original timeline. Rebasing seconds first changes which
    // side of a 10 ms boundary some words land on.
    let offset = req.window.as_ref().map_or(0, |w| w.frame_offset);
    let local = |frame: f64| (frame as usize).saturating_sub(offset).min(num_frames);
    let i0 = local((s / frame_sec).floor());
    let mut i1 = local((e / frame_sec).ceil());
    if i1 <= i0 {
        i1 = (i0 + 1).min(num_frames);
    }
    if i0 >= num_frames || i1 <= i0 {
        return (None, 0.0, 0.0);
    }

    let count = (i1 - i0) as f64;
    let mut sums = vec![0.0f64; num_speakers];
    for f in i0..i1 {
        let off = f * num_speakers;
        for sp in 0..num_speakers {
            sums[sp] += probs[off + sp] as f64;
        }
    }
    let mut best_sp = 0usize;
    let mut best_mean = sums[0] / count;
    for (sp, &sum) in sums.iter().enumerate().skip(1) {
        let m = sum / count;
        if m > best_mean {
            best_mean = m;
            best_sp = sp;
        }
    }
    if !best_mean.is_finite() || best_mean < min_prob {
        return (
            None,
            if best_mean.is_finite() {
                best_mean
            } else {
                0.0
            },
            0.0,
        );
    }
    let lead = if measure_leads && num_speakers > 1 {
        let mut second = f64::NEG_INFINITY;
        for (sp, &sum) in sums.iter().enumerate() {
            if sp != best_sp {
                let m = sum / count;
                if m > second {
                    second = m;
                }
            }
        }
        best_mean - second.max(0.0)
    } else {
        0.0
    };
    (Some(best_sp as i32), best_mean, lead)
}

fn ends_sentence(text: &str, strip_quotes: bool) -> bool {
    let t = if strip_quotes {
        text.trim_end_matches(['"', '\'', '”', '’', ')', ']'])
    } else {
        text
    };
    t.ends_with(['.', '!', '?', '。', '！', '？', '؟'])
}

#[derive(Debug, Clone, Deserialize)]
pub struct CombineRequest {
    pub words: Vec<TimedWord>,
    pub frames: usize,
    #[serde(default = "default_num_speakers")]
    pub num_speakers: usize,
    #[serde(default = "default_frame_sec")]
    pub frame_sec: f64,
    #[serde(default = "default_min_prob")]
    pub min_prob: f64,
    #[serde(default = "default_max_flip_run")]
    pub max_flip_run: usize,
    /// `"confidence"` (default), `"baseline"`, or `"none"`.
    #[serde(default = "default_smoothing")]
    pub smoothing: String,
    /// Minimum majority fraction inside a sentence to trigger smoothing (0.65 in web, 0.0 in CLI).
    #[serde(default = "default_min_majority")]
    pub min_majority: f64,
    /// Max gap in seconds to merge adjacent same-speaker words into one turn (`None` = always merge).
    #[serde(default)]
    pub max_turn_gap: Option<f64>,
    #[serde(default = "default_true")]
    pub strip_closing_quotes: bool,
    #[serde(default)]
    pub legacy: bool,
    #[serde(default)]
    pub measure_leads: Option<bool>,
    #[serde(default)]
    pub unresolved: Option<Vec<[f64; 2]>>,
    #[serde(default)]
    pub window: Option<PrefixWindow>,
}

/// Only used for speculative joins with immutable scores and no recovery.
#[derive(Debug, Clone, Deserialize)]
pub struct PrefixWindow {
    pub frame_offset: usize,
    pub skip_words: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct Resume {
    pub keep_turns: usize,
    pub from_word: usize,
    pub skip_words: usize,
}

fn default_smoothing() -> String {
    "confidence".to_string()
}
fn default_min_majority() -> f64 {
    0.65
}
fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize)]
pub struct CombinedWord {
    pub text: String,
    pub start: f64,
    pub end: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub before: Option<String>,
    pub speaker: i32,
    #[serde(rename = "speakerProb")]
    pub speaker_prob: f64,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CombinedTurn {
    pub speaker: i32,
    pub start: f64,
    pub end: f64,
    pub text: String,
    pub words: Vec<CombinedWord>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CombineResponse {
    pub turns: Vec<CombinedTurn>,
    pub speakers: Vec<i32>,
    pub leads: Vec<f64>,
    #[serde(rename = "wordCount")]
    pub word_count: usize,
    #[serde(rename = "lowConfCount")]
    pub low_conf_count: usize,
    pub smoothed: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resume: Option<Resume>,
}

fn resume_at(
    req: &CombineRequest,
    window: &PrefixWindow,
    turns: &[CombinedTurn],
    probs: &[f64],
) -> Resume {
    let covered = window.frame_offset.saturating_add(req.frames) as f64;
    // Even a sentence terminator can have a clipped or zero-length word
    // at the current edge of the diarizer's committed scores.
    let safe = req
        .words
        .iter()
        .position(|w| {
            (w.start / req.frame_sec).floor() >= covered || (w.end / req.frame_sec).ceil() > covered
        })
        .unwrap_or(req.words.len());
    let sentence_start = |end| {
        req.words[..end]
            .iter()
            .rposition(|w| ends_sentence(&w.text, req.strip_closing_quotes))
            .map_or(0, |i| i + 1)
    };
    let stable = sentence_start(safe);
    // The turn touching the open sentence may still grow or merge.
    let mut start = window.skip_words.min(req.words.len());
    let mut keep_turns = 0;
    for t in turns {
        if start + t.words.len() >= stable {
            break;
        }
        start += t.words.len();
        keep_turns += 1;
    }
    // Replay the complete sentence containing the first retained word,
    // including the last confident assignment for low-confidence carry.
    let sentence = sentence_start(start);
    let from_word = probs[..sentence]
        .iter()
        .rposition(|&p| p >= req.min_prob)
        .unwrap_or(sentence);
    Resume {
        keep_turns,
        from_word,
        skip_words: start - from_word,
    }
}

pub fn combine_transcript(req: &CombineRequest, probs: &[f32]) -> CombineResponse {
    let n = req.words.len();
    let word_starts: Vec<f64> = req.words.iter().map(|w| w.start).collect();
    let unresolved = match &req.unresolved {
        Some(u) => u.clone(),
        None => speaker_stalls(
            &word_starts,
            probs,
            req.frames,
            req.num_speakers,
            req.frame_sec,
            req.min_prob,
        ),
    };

    let measure_leads = req.measure_leads.unwrap_or(req.smoothing == "confidence");
    let mut speakers = Vec::with_capacity(n);
    let mut leads = Vec::with_capacity(n);
    let mut word_probs = Vec::with_capacity(n);
    let mut last_speaker: Option<i32> = None;
    let mut last_end: Option<f64> = None;
    let mut low_conf_count = 0usize;

    for w in &req.words {
        let (sp_opt, prob, mut lead) =
            assign_word_speaker(w.start, w.end, probs, req, measure_leads);
        let in_unresolved = unresolved.iter().any(|&[a, b]| w.start >= a && w.start < b);
        let sp = if in_unresolved {
            low_conf_count += 1;
            lead = 0.0;
            last_speaker = None;
            last_end = None;
            UNKNOWN
        } else if let Some(found) = sp_opt {
            last_speaker = Some(found);
            last_end = Some(w.end);
            found
        } else {
            low_conf_count += 1;
            if req.legacy {
                last_speaker.unwrap_or(UNKNOWN)
            } else if let (Some(prev_sp), Some(prev_end)) = (last_speaker, last_end)
                && w.end <= prev_end + MAX_GAP
            {
                prev_sp
            } else {
                UNKNOWN
            }
        };
        speakers.push(sp);
        leads.push(lead);
        word_probs.push(prob);
    }

    let mut smoothed = 0usize;
    if req.smoothing != "none" && n > 0 {
        let use_leads = req.smoothing == "confidence";
        let mut sent_start = 0usize;
        for i in 0..n {
            if !ends_sentence(&req.words[i].text, req.strip_closing_quotes) && i + 1 < n {
                continue;
            }
            let sent_end = i + 1;
            let sent_len = sent_end - sent_start;
            let mut counts: BTreeMap<i32, usize> = BTreeMap::new();
            for &sp in &speakers[sent_start..sent_end] {
                if sp != UNKNOWN {
                    *counts.entry(sp).or_insert(0) += 1;
                }
            }
            if let Some((&maj, &maj_cnt)) = counts.iter().max_by_key(|&(_, &c)| c)
                && (maj_cnt as f64) / (sent_len as f64) >= req.min_majority
            {
                let mut r = sent_start;
                while r < sent_end {
                    let cur_sp = speakers[r];
                    if cur_sp == UNKNOWN || cur_sp == maj {
                        r += 1;
                        continue;
                    }
                    let mut e = r + 1;
                    while e < sent_end && speakers[e] == cur_sp {
                        e += 1;
                    }
                    let run_len = e - r;
                    let protected = use_leads && leads[r..e].iter().any(|&v| v >= MIN_LEAD);
                    if run_len <= req.max_flip_run && !protected {
                        for slot in &mut speakers[r..e] {
                            *slot = maj;
                        }
                        smoothed += run_len;
                    }
                    r = e;
                }
            }
            sent_start = sent_end;
        }
    }

    let mut turns: Vec<CombinedTurn> = Vec::new();
    let skip = req.window.as_ref().map_or(0, |w| w.skip_words.min(n));
    for (idx, w) in req.words.iter().enumerate().skip(skip) {
        let cw = CombinedWord {
            text: w.text.clone(),
            start: w.start,
            end: w.end,
            before: w.before.clone(),
            speaker: speakers[idx],
            speaker_prob: (word_probs[idx] * 1000.0).round() / 1000.0,
            extra: w.extra.clone(),
        };
        let can_merge = match (turns.last(), req.max_turn_gap) {
            (Some(prev), Some(max_gap)) => {
                prev.speaker == cw.speaker && (cw.start - prev.end) < max_gap
            }
            (Some(prev), None) => prev.speaker == cw.speaker,
            (None, _) => false,
        };
        if can_merge && let Some(prev) = turns.last_mut() {
            prev.end = cw.end;
            prev.words.push(cw);
        } else {
            turns.push(CombinedTurn {
                speaker: cw.speaker,
                start: cw.start,
                end: cw.end,
                text: String::new(),
                words: vec![cw],
            });
        }
    }

    for t in &mut turns {
        let toks: Vec<WordToken> = t
            .words
            .iter()
            .map(|w| WordToken {
                text: w.text.clone(),
                before: w.before.clone(),
                extra: Map::new(),
            })
            .collect();
        t.text = words_text(&toks);
    }

    let resume = req
        .window
        .as_ref()
        .map(|window| resume_at(req, window, &turns, &word_probs));
    CombineResponse {
        resume,
        turns,
        speakers,
        leads,
        word_count: n,
        low_conf_count,
        smoothed,
    }
}
