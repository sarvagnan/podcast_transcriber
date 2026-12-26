//! Show-notes chapter parsing, timestamped beat building, and O(N^2) Adaptive-Lambda DP chapterization.
//! Single source of truth for `web/chapters.js`, `pipeline/chapterize.py`, and `pipeline/published_chapters.py`.

use std::ops::Range;
use std::sync::OnceLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::transcript::{WordToken, words_text};

#[inline]
fn finite_or(v: f64, fallback: f64) -> f64 {
    if v.is_finite() { v } else { fallback }
}

struct ChapterRegexes {
    link_md: Option<Regex>,
    bullet_prefix: Option<Regex>,
    time_first: Option<Regex>,
    title_first: Option<Regex>,
    has_alnum: Option<Regex>,
}

fn chapter_regexes() -> &'static ChapterRegexes {
    static RE: OnceLock<ChapterRegexes> = OnceLock::new();
    RE.get_or_init(|| {
        let stamp = r"(?:\d{1,2}:[0-5]\d|\d{1,3}):[0-5]\d(?:\.\d{1,3})?";
        ChapterRegexes {
            link_md: Regex::new(r"(?i)\(https?://\S+\)").ok(),
            bullet_prefix: Regex::new(r"^(?:[-*•▪]|\d+[.)])\s+").ok(),
            time_first: Regex::new(&format!(
                r"^[(\[]?({stamp})(?:[)\]]|\s+|[-–—:|])\s*(?:[-–—:|]\s*)?(.+)$"
            ))
            .ok(),
            title_first: Regex::new(&format!(
                r"^(.+?)\s+(?:[-–—|]\s+[(\[]?|[(\[])({stamp})[)\]]?$"
            ))
            .ok(),
            has_alnum: Regex::new(r"[\p{L}\p{N}]").ok(),
        }
    })
}

fn parse_stamp(stamp: &str) -> Option<f64> {
    let mut total = 0.0f64;
    for part in stamp.split(':') {
        let v: f64 = part.parse().ok()?;
        if !v.is_finite() {
            return None;
        }
        total = total * 60.0 + v;
    }
    Some(total)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NoteChapter {
    #[serde(rename = "startTime")]
    pub start_time: f64,
    #[serde(rename = "endTime", skip_serializing_if = "Option::is_none")]
    pub end_time: Option<f64>,
    pub title: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct NotesChaptersRequest {
    #[serde(default)]
    pub notes: String,
    #[serde(default)]
    pub duration: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct NotesChaptersResponse {
    pub chapters: Vec<NoteChapter>,
}

/// Extract publisher-provided timestamped chapters from show notes (requires >= 2 increasing markers).
pub fn chapters_from_notes(notes: &str, duration: Option<f64>) -> Vec<NoteChapter> {
    let dur = duration.filter(|d| d.is_finite()).unwrap_or(f64::INFINITY);
    let re = chapter_regexes();
    let mut chapters: Vec<NoteChapter> = Vec::new();

    for raw in notes.lines() {
        let step1 = match &re.link_md {
            Some(rx) => rx.replace_all(raw, "").into_owned(),
            None => raw.to_string(),
        };
        let trimmed = step1.trim();
        let line = match &re.bullet_prefix {
            Some(rx) => rx.replace(trimmed, "").into_owned(),
            None => trimmed.to_string(),
        };

        let mut parsed: Option<(&str, &str)> = None;
        if let Some(rx) = &re.time_first
            && let Some(caps) = rx.captures(&line)
            && let (Some(tm), Some(ti)) = (caps.get(1), caps.get(2))
        {
            // Mimic `(?!:\d)` lookahead so `01:02:03:04` isn't misread as `01:02:03` + `:04`.
            let after_tm = &line[tm.end()..];
            let starts_colon_digit = after_tm.starts_with(':')
                && after_tm.as_bytes().get(1).is_some_and(u8::is_ascii_digit);
            if !starts_colon_digit {
                parsed = Some((tm.as_str(), ti.as_str()));
            }
        }
        if parsed.is_none()
            && let Some(rx) = &re.title_first
            && let Some(caps) = rx.captures(&line)
            && let (Some(ti), Some(tm)) = (caps.get(1), caps.get(2))
        {
            parsed = Some((tm.as_str(), ti.as_str()));
        }

        let Some((time_str, title_raw)) = parsed else {
            continue;
        };
        let title = title_raw.trim();
        let Some(start_time) = parse_stamp(time_str) else {
            continue;
        };
        let has_alnum = re.has_alnum.as_ref().is_some_and(|rx| rx.is_match(title));
        if title.is_empty() || !has_alnum || start_time >= dur {
            continue;
        }
        if let Some(last) = chapters.last()
            && start_time <= last.start_time
        {
            continue;
        }
        chapters.push(NoteChapter {
            start_time,
            end_time: None,
            title: title.to_string(),
        });
    }

    if chapters.len() < 2 {
        return Vec::new();
    }
    let len = chapters.len();
    for i in 0..len {
        let end = if i + 1 < len {
            chapters[i + 1].start_time
        } else {
            dur
        };
        if end.is_finite() {
            chapters[i].end_time = Some(end);
        }
    }
    chapters
}

/// Split text into sentences at CJK terminators or Latin `.!?` followed by whitespace and sentence-start char.
pub fn split_sentences(text: &str) -> Vec<&str> {
    let s = text.trim();
    if s.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut iter = s.char_indices().peekable();

    while let Some((idx, ch)) = iter.next() {
        let after_ch = idx + ch.len_utf8();
        if matches!(ch, '。' | '！' | '？' | '؟') {
            let piece = s[start..after_ch].trim();
            if !piece.is_empty() {
                out.push(piece);
            }
            while let Some(&(_, ws)) = iter.peek() {
                if ws.is_whitespace() {
                    iter.next();
                } else {
                    break;
                }
            }
            start = iter.peek().map_or(s.len(), |&(ni, _)| ni);
        } else if matches!(ch, '.' | '!' | '?') {
            let rest = &s[after_ch..];
            let ws_len = rest
                .chars()
                .take_while(|c| c.is_whitespace())
                .map(char::len_utf8)
                .sum::<usize>();
            if ws_len > 0 {
                let next_ch = rest[ws_len..].chars().next();
                let is_starter = next_ch.is_some_and(|c| {
                    c.is_ascii_uppercase()
                        || c.is_ascii_digit()
                        || matches!(c, '"' | '\'' | '“' | '‘' | '(' | '[')
                });
                if is_starter {
                    let piece = s[start..after_ch].trim();
                    if !piece.is_empty() {
                        out.push(piece);
                    }
                    let next_start = after_ch + ws_len;
                    while let Some(&(ni, _)) = iter.peek() {
                        if ni < next_start {
                            iter.next();
                        } else {
                            break;
                        }
                    }
                    start = next_start;
                }
            }
        }
    }
    if start < s.len() {
        let tail = s[start..].trim();
        if !tail.is_empty() {
            out.push(tail);
        }
    }
    out
}

#[derive(Debug, Clone, Deserialize)]
pub struct BeatWord {
    pub text: String,
    #[serde(default)]
    pub start: Option<f64>,
    #[serde(default)]
    pub before: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BeatTurnInput {
    pub speaker: String,
    pub start: f64,
    pub end: f64,
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub words: Vec<BeatWord>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BuildBeatsRequest {
    pub turns: Vec<BeatTurnInput>,
    #[serde(default = "default_target_words")]
    pub target_words: usize,
}

fn default_target_words() -> usize {
    45
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChapterBeat {
    pub id: usize,
    pub turn: usize,
    pub speaker: String,
    pub start: f64,
    pub end: f64,
    pub text: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct BuildBeatsResponse {
    pub beats: Vec<ChapterBeat>,
}

fn char_len(s: &str) -> usize {
    s.chars().count()
}

/// Flatten diarized turns into ~45-word / ~18s timestamped beats for semantic segmentation.
pub fn build_beats(turns: &[BeatTurnInput], target_words: usize) -> Vec<ChapterBeat> {
    let mut beats: Vec<ChapterBeat> = Vec::new();
    let target = target_words.max(1);

    for (tidx, turn) in turns.iter().enumerate() {
        let text = turn.text.trim();
        if text.is_empty() {
            continue;
        }
        let t_start = finite_or(turn.start, 0.0);
        let t_end = finite_or(turn.end, t_start);
        let dur = t_end - t_start;
        let count = if !turn.words.is_empty() {
            turn.words.len()
        } else {
            text.split_whitespace().count()
        };

        if dur <= 25.0 && count <= target + 15 {
            beats.push(ChapterBeat {
                id: beats.len(),
                turn: tidx,
                speaker: turn.speaker.clone(),
                start: t_start,
                end: t_end,
                text: text.to_string(),
            });
            continue;
        }

        let sentences = split_sentences(text);
        if sentences.len() <= 1 {
            beats.push(ChapterBeat {
                id: beats.len(),
                turn: tidx,
                speaker: turn.speaker.clone(),
                start: t_start,
                end: t_end,
                text: text.to_string(),
            });
            continue;
        }

        let words = &turn.words;
        let word_tokens: Vec<WordToken> = words
            .iter()
            .map(|w| WordToken {
                text: w.text.clone(),
                before: w.before.clone(),
                extra: serde_json::Map::new(),
            })
            .collect();
        let aligned = !words.is_empty()
            && words.iter().all(|w| w.start.is_some_and(f64::is_finite))
            && words_text(&word_tokens) == text;

        let text_chars = char_len(text).max(1) as f64;
        let mut cursor_byte = 0usize;
        let mut word_idx = 0usize;
        let mut end_byte = 0usize;

        struct SpanMark {
            at_byte: usize,
            start: f64,
            word: usize,
        }

        let mut spans: Vec<SpanMark> = Vec::with_capacity(sentences.len());
        for sent in &sentences {
            let at_byte = text[cursor_byte..]
                .find(sent)
                .map_or(cursor_byte, |rel| cursor_byte + rel);
            cursor_byte = at_byte + sent.len();
            if !aligned {
                let at_chars = char_len(&text[..at_byte]) as f64;
                spans.push(SpanMark {
                    at_byte,
                    start: t_start + dur * (at_chars / text_chars),
                    word: 0,
                });
            } else {
                while end_byte <= at_byte && word_idx < words.len() {
                    let w = &words[word_idx];
                    let sep_len = if word_idx > 0 {
                        w.before.as_deref().map_or(1, str::len)
                    } else {
                        0
                    };
                    end_byte += sep_len + w.text.len();
                    word_idx += 1;
                }
                let wi = word_idx.saturating_sub(1).min(words.len() - 1);
                spans.push(SpanMark {
                    at_byte,
                    start: words[wi].start.unwrap_or(t_start),
                    word: wi,
                });
            }
        }

        let mut first = 0usize;
        let mut size = 0usize;
        for i in 0..spans.len() {
            let sw = if aligned {
                let next_w = if i + 1 < spans.len() {
                    spans[i + 1].word
                } else {
                    words.len()
                };
                next_w.saturating_sub(spans[i].word)
            } else {
                sentences[i].split_whitespace().count()
            };
            if i > first && (size + sw > target || spans[i].start - spans[first].start >= 18.0) {
                beats.push(ChapterBeat {
                    id: beats.len(),
                    turn: tidx,
                    speaker: turn.speaker.clone(),
                    start: spans[first].start,
                    end: spans[i].start,
                    text: text[spans[first].at_byte..spans[i].at_byte]
                        .trim_end()
                        .to_string(),
                });
                first = i;
                size = 0;
            }
            size += sw;
        }
        beats.push(ChapterBeat {
            id: beats.len(),
            turn: tidx,
            speaker: turn.speaker.clone(),
            start: spans[first].start,
            end: t_end,
            text: text[spans[first].at_byte..].to_string(),
        });
    }

    beats
}

#[derive(Debug, Clone, Deserialize)]
pub struct DpBeatMeta {
    pub start: f64,
    pub end: f64,
    #[serde(default)]
    pub speaker: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AdaptiveDpRequest {
    pub beats: Vec<DpBeatMeta>,
    #[serde(default = "default_dim")]
    pub dim: usize,
    #[serde(rename = "totalDuration")]
    pub total_duration: f64,
    #[serde(default = "default_lam_scale", rename = "lamScale")]
    pub lam_scale: f64,
    #[serde(default = "default_min_len", rename = "minLen")]
    pub min_len: usize,
    #[serde(default = "default_min_per_ch", rename = "minPerChapterMin")]
    pub min_per_chapter_min: f64,
    #[serde(default = "default_max_per_ch", rename = "maxPerChapterMin")]
    pub max_per_chapter_min: f64,
}

fn default_dim() -> usize {
    384
}
fn default_lam_scale() -> f64 {
    5.0
}
fn default_min_len() -> usize {
    3
}
fn default_min_per_ch() -> f64 {
    10.0
}
fn default_max_per_ch() -> f64 {
    3.0
}

#[derive(Debug, Clone, Serialize)]
pub struct AdaptiveDpResponse {
    pub cuts: Vec<usize>,
    #[serde(rename = "chosenLam")]
    pub chosen_lam: f64,
    #[serde(rename = "varEp")]
    pub var_ep: f64,
}

// Only the episode edges and legal interior cuts can occur on a path to n.
// Ranges index this compact list, but span checks still use original beat indices.
fn segment_rows(times: &[f64], min_len: usize, max_span: f64) -> (Vec<usize>, Vec<Range<usize>>) {
    let n = times.len() - 1;
    let mut cuts = vec![0];
    cuts.extend(
        (min_len..=n - min_len).filter(|&i| times[i] >= 30.0 && times[n] - times[i] >= 25.0),
    );
    cuts.push(n);

    let mut rows = Vec::with_capacity(cuts.len() - 1);
    let mut first = 1;
    for &a in &cuts[..cuts.len() - 1] {
        while cuts[first] < a + min_len {
            first += 1;
        }
        // Enforce the limit only once a legal split fits. Stop at the first
        // violation, even at a non-cut beat or if timestamps later go backwards.
        let limit = (cuts[first] + min_len..=n)
            .find(|&b| times[b] - times[a] > max_span)
            .unwrap_or(n + 1);
        let end = cuts.partition_point(|&b| b < limit);
        rows.push(first..end);
    }
    (cuts, rows)
}

// When processing start i, every prefix we have visited is strictly before
// i + width. Only the last width cut prefixes can still be needed.
struct PrefixWindow {
    values: Vec<f32>,
    sum: Vec<f32>,
    through: usize,
}

impl PrefixWindow {
    fn new(rows: &[Range<usize>], dim: usize) -> Self {
        let width = rows
            .iter()
            .enumerate()
            .map(|(i, row)| row.end - i)
            .max()
            .unwrap_or(1);
        Self {
            values: vec![0.0; width * dim],
            sum: vec![0.0; dim],
            through: 0,
        }
    }

    fn reset(&mut self) {
        self.through = 0;
        self.sum.fill(0.0);
        self.values[..self.sum.len()].fill(0.0);
    }

    fn prefix(&self, i: usize) -> &[f32] {
        let dim = self.sum.len();
        let off = i * dim % self.values.len();
        &self.values[off..off + dim]
    }

    fn advance(&mut self, to: usize, cuts: &[usize], embs: &[f32]) {
        let dim = self.sum.len();
        while self.through < to {
            let from = cuts[self.through] * dim;
            self.through += 1;
            let end = cuts[self.through] * dim;
            // Include beats between legal cuts in the original f32 order.
            for beat in embs[from..end].chunks_exact(dim) {
                for (s, &v) in self.sum.iter_mut().zip(beat) {
                    if v.is_finite() {
                        *s += v;
                    }
                }
            }
            let off = self.through * dim % self.values.len();
            self.values[off..off + dim].copy_from_slice(&self.sum);
        }
    }
}

// Reserve the optional cache after the solver workspace. Repeated timestamps
// can make the legal graph quadratic, and even 16 MiB may exceed a WASM limit.
// A smaller (or empty) cache changes only which rows we recompute.
fn gain_cache(required: usize) -> Vec<f32> {
    const MAX_GAINS: usize = 16 * 1024 * 1024 / size_of::<f32>();
    let mut count = required.min(MAX_GAINS);
    let mut cache = Vec::new();
    while cache.try_reserve_exact(count).is_err() {
        count /= 2;
    }
    cache.resize(count, 0.0);
    cache
}

// A row of unrelated embeddings often has a small peak gain. For similar
// embeddings gain tends to grow with length, so also bound gain minus length.
// Round the difference upward: adding the same f32 length back cannot give
// less than the original gain, even when subtraction lost low bits.
fn gain_bounds(gains: &[f32], ends: &[usize], start: usize) -> [f32; 2] {
    let mut peak = 0.0f32;
    let mut excess = f32::NEG_INFINITY;
    for (&gain, &end) in gains.iter().zip(ends) {
        peak = peak.max(gain);
        excess = excess.max(gain - (end - start) as f32);
    }
    [peak, excess.next_up()]
}

fn segment_gain(start: &[f32], end: &[f32], len: usize) -> f32 {
    let mut sq = 0.0f32;
    for (&x, &y) in start.iter().zip(end) {
        let diff = y - x;
        sq += diff * diff;
    }
    sq / len as f32
}

/// Exact O(N^2) variance-prior penalized DP with monotonic density-bounded binary search.
pub fn adaptive_dp_segment(req: &AdaptiveDpRequest, flat_embs: &[f32]) -> AdaptiveDpResponse {
    let n = req.beats.len();
    let dim = req.dim;
    let min_len = req.min_len.max(1);
    let Some(expected) = n.checked_mul(dim) else {
        return AdaptiveDpResponse {
            cuts: Vec::new(),
            chosen_lam: 0.0,
            var_ep: 0.0,
        };
    };
    if min_len > n / 2 || dim == 0 || flat_embs.len() < expected {
        return AdaptiveDpResponse {
            cuts: Vec::new(),
            chosen_lam: 0.0,
            var_ep: 0.0,
        };
    }

    let total_duration = finite_or(req.total_duration, 0.0).max(0.0);

    // Mean embedding and episode variance: var_ep = max(0.05, 1 - ||mean(e)||^2)
    let mut mean = vec![0.0f32; dim];
    for i in 0..n {
        let off = i * dim;
        for d in 0..dim {
            let v = flat_embs[off + d];
            if v.is_finite() {
                mean[d] += v;
            }
        }
    }
    let mut mean_norm_sq = 0.0f64;
    for m in &mut mean {
        *m /= n as f32;
        mean_norm_sq += (*m as f64) * (*m as f64);
    }
    let var_ep = (1.0 - mean_norm_sq).max(0.05);
    let lam0 = req.lam_scale * var_ep;

    let mut times = Vec::with_capacity(n + 1);
    times.push(0.0);
    times.extend(
        req.beats
            .iter()
            .skip(1)
            .map(|beat| finite_or(beat.start, 0.0)),
    );
    times.push(total_duration);
    let (boundaries, rows) = segment_rows(&times, min_len, req.min_per_chapter_min * 60.0);

    let mut bonus = vec![0.0f32; n + 1];
    for i in 1..n {
        let gap = finite_or(req.beats[i].start, 0.0) - finite_or(req.beats[i - 1].end, 0.0);
        if gap >= 1.5 {
            bonus[i] += 0.15 * (gap.min(5.0) as f32);
        }
        let s0 = req.beats[i - 1].speaker.to_lowercase();
        let s1 = req.beats[i].speaker.to_lowercase();
        let m0 = s0.contains("music") || s0.contains("theme");
        let m1 = s1.contains("music") || s1.contains("theme");
        if m0 != m1 {
            bonus[i] += 0.4;
        }
    }

    let mut prefixes = PrefixWindow::new(&rows, dim);
    let mut scratch = vec![0.0; rows.iter().map(Range::len).max().unwrap_or(0)];
    let mut dp = vec![f32::NEG_INFINITY; boundaries.len()];
    let mut parent = vec![0usize; boundaries.len()];
    let max_cuts = (n / min_len - 1).min(boundaries.len() - 2);
    let mut cuts = Vec::with_capacity(max_cuts);
    let dur_min = total_duration / 60.0;
    let mut mid_cuts = Vec::new();
    let mut cache = Vec::new();
    let mut bound_slots = 0;
    if dur_min >= 8.0 {
        mid_cuts.reserve_exact(max_cuts);
        let required = rows.iter().map(Range::len).fold(0, usize::saturating_add);
        cache = gain_cache(required);
        // Share the existing cap. Small vectors cost little to recompute.
        if dim >= 16 && cache.len() < required && cache.len() >= 2 * rows.len() {
            bound_slots = 2 * rows.len();
        }
    }
    let (bounds, cache) = cache.split_at_mut(bound_slots);
    let (bounds, _) = bounds.as_chunks_mut::<2>();

    let mut first_pass = true;
    let mut solve = |lam: f64, path: &mut Vec<usize>| {
        let mut available = &mut *cache;
        dp.fill(f32::NEG_INFINITY);
        parent.fill(0);
        prefixes.reset();
        let lam32 = lam as f32;
        // Relax outgoing edges in ascending start order. Strict improvement
        // preserves the original earliest predecessor on ties.
        for (i, ends) in rows.iter().enumerate() {
            let a = boundaries[i];
            // Same row order and lengths on every pass, so the same rows
            // always fit. A miss uses one reusable row, with no allocation.
            let (gains, cached) = match available.split_off_mut(..ends.len()) {
                Some(row) => (row, true),
                None => (&mut scratch[..ends.len()], false),
            };
            let previous = dp[i];
            let score = |gain: f32| previous + gain + bonus[a] - lam32;
            if first_pass || !cached {
                prefixes.advance(ends.end - 1, &boundaries, flat_embs);
                let start = prefixes.prefix(i);
                if !first_pass
                    && i != 0
                    && let Some(&[peak, excess]) = bounds.get(i)
                {
                    // A tied upper bound cannot replace the earlier predecessor.
                    // Only a full-precision gain can change the chosen path.
                    for (j, gain) in ends.clone().zip(gains.iter_mut()) {
                        let len = boundaries[j] - a;
                        let upper = peak.min(excess + len as f32);
                        *gain = if score(upper) <= dp[j] {
                            f32::NEG_INFINITY
                        } else {
                            segment_gain(start, prefixes.prefix(j), len)
                        };
                    }
                } else {
                    for (j, gain) in ends.clone().zip(gains.iter_mut()) {
                        *gain = segment_gain(start, prefixes.prefix(j), boundaries[j] - a);
                    }
                    if !cached && let Some(bound) = bounds.get_mut(i) {
                        *bound = gain_bounds(gains, &boundaries[ends.clone()], a);
                    }
                }
            }
            for (j, &gain) in ends.clone().zip(gains.iter()) {
                if i == 0 {
                    dp[j] = gain;
                } else {
                    let sc = score(gain);
                    if sc > dp[j] {
                        dp[j] = sc;
                        parent[j] = i;
                    }
                }
            }
        }
        first_pass = false;
        path.clear();
        let mut cur = parent[boundaries.len() - 1];
        while cur > 0 {
            path.push(boundaries[cur]);
            cur = parent[cur];
        }
        path.reverse();
    };

    solve(lam0, &mut cuts);
    if dur_min < 8.0 {
        return AdaptiveDpResponse {
            cuts,
            chosen_lam: lam0,
            var_ep,
        };
    }

    let lo_ch = ((dur_min / req.min_per_chapter_min).round() as usize).max(2);
    let hi_ch = ((dur_min / req.max_per_chapter_min).round() as usize).max(lo_ch + 2);
    let n0 = cuts.len() + 1;
    let target = (lo_ch + hi_ch).div_ceil(2);
    if n0 > lo_ch && n0 < hi_ch {
        return AdaptiveDpResponse {
            cuts,
            chosen_lam: lam0,
            var_ep,
        };
    }

    let (mut lo, mut hi) = if n0 < target {
        (0.0, lam0)
    } else {
        (lam0, (2.0 * lam0).max(2.5))
    };
    let mut chosen_lam = lam0;
    let mut distance = n0.abs_diff(target);
    for _ in 0..12 {
        if distance == 0 {
            break;
        }
        let mid = 0.5 * (lo + hi);
        solve(mid, &mut mid_cuts);
        let nc = mid_cuts.len() + 1;
        let delta = nc.abs_diff(target);
        if delta < distance || (delta == distance && mid_cuts.len() > cuts.len()) {
            distance = delta;
            chosen_lam = mid;
            std::mem::swap(&mut cuts, &mut mid_cuts);
        }
        if nc < target {
            hi = mid;
        } else {
            lo = mid;
        }
    }

    AdaptiveDpResponse {
        cuts,
        chosen_lam,
        var_ep,
    }
}

#[cfg(test)]
mod tests {
    use super::gain_bounds;

    #[test]
    fn row_bounds_cover_gains_lost_to_f32_cancellation() {
        // Subtracting the segment length can lose the entire gain. Without
        // outward rounding this would prune a potential winner as a zero.
        let tiny = 0.00001f32;
        assert_eq!((tiny - 4096.0) + 4096.0, 0.0);
        let lengths = [4096, 4097, 4098];
        let gains = [tiny, 0.25, 1.0];
        let [peak, excess] = gain_bounds(&gains, &lengths, 0);
        for (len, gain) in lengths.into_iter().zip(gains) {
            assert!(peak.min(excess + len as f32) >= gain);
        }
    }
}
