//! Multimodal podcast DAI and external ad classifier (shared BGE-small + 16 kHz PCM + speaker/lexical features).

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;
use std::sync::{Mutex, OnceLock};

use regex::Regex;
use serde::{Deserialize, Serialize};

pub(crate) const FFT_N: usize = 512;
const FFT_BINS: usize = FFT_N / 2 + 1;
const AC_SCALES: [f64; 8] = [6.0, 4.0, 6.0, 0.05, 0.15, 0.15, 0.15, 0.08];
pub(crate) const SCALAR_DIM: usize = 29;

struct LexicalRegexes {
    patterns: [Option<Regex>; 6],
    house: Option<Regex>,
    title_with: Option<Regex>,
    title_the: Option<Regex>,
    sponsor_guess: Option<Regex>,
}

fn lex_regexes() -> &'static LexicalRegexes {
    static RE: OnceLock<LexicalRegexes> = OnceLock::new();
    RE.get_or_init(|| LexicalRegexes {
        patterns: [
            Regex::new(r"(?i)\b(?:wherever you get your podcasts|listen wherever you|on the iheartradio app|apple podcasts|new episodes every|available now on apple)\b").ok(),
            Regex::new(r"(?i)\b(?:brought to you by|sponsored by|support for [^.!?]{1,45} comes from|is a sponsor of|our sponsor(?:s)? today|presented by|for sponsoring)\b").ok(),
            Regex::new(r"(?i)\b(?:promo code|use code|discount code|offer code|redeem code|coupon code|\d{1,2}\s?(?:%|percent)\s+off|\$\d+\s+off)\b").ok(),
            Regex::new(r"(?i)\b(?:(?:go to|head (?:over )?to|visit|sign up at|check out)\s+[a-z0-9][a-z0-9-]*\.(?:com|co|io|ai|me|net|org|tv|fm|how)|[a-z0-9][a-z0-9-]*\.(?:com|co|io|ai|me|org|how)/[a-z0-9-]{2,}|dot\s+(?:com|co|io|ai|me)\s+slash|download the .{1,35} app|free trial|money[- ]back guarantee)\b").ok(),
            Regex::new(r"(?i)\b(?:1-?800-?gambler|gambling problem|gamblinghelpline|ccpg\.org|md ?gambling ?help|21\+|must be 21|21 or over|terms apply|restrictions apply)\b").ok(),
            Regex::new(r"(?i)\b(?:host of |co-?host(?:ing)? (?:of )?|is a new podcast|on my podcast|each week on |every week on |listen to [A-Z][^.!?]{2,40} on )\b").ok(),
        ],
        house: Regex::new(r"(?i)\b(?:patreon|membership|ad[- ]free|rate and review|five[- ]star|5[- ]star|our merch|shop\.npr|listener survey|feedback)\b").ok(),
        title_with: Regex::new(r"(?i)\s+with\s+.*$").ok(),
        title_the: Regex::new(r"(?i)^the\s+").ok(),
        sponsor_guess: Regex::new(r"\b(?:brought to you by|sponsored by|support for [^.!?]{1,40} comes from|listen to|welcome to)\s+([A-Z][A-Za-z0-9&'.\-]*(?:\s+[A-Z][A-Za-z0-9&'.\-]*){0,3})").ok(),
    })
}

fn hann_window() -> &'static [f64; FFT_N] {
    static HANN: OnceLock<[f64; FFT_N]> = OnceLock::new();
    HANN.get_or_init(|| {
        let mut w = [0.0f64; FFT_N];
        for (i, slot) in w.iter_mut().enumerate() {
            *slot = 0.5 * (1.0 - (2.0 * PI * (i as f64) / ((FFT_N - 1) as f64)).cos());
        }
        w
    })
}

#[derive(Debug, Clone, Deserialize)]
pub struct MlpHead {
    pub w1: Vec<Vec<f64>>,
    pub b1: Vec<f64>,
    pub w2: Vec<f64>,
    pub b2: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Heads {
    pub dai: MlpHead,
    pub all: MlpHead,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct Thresholds {
    pub dai_mask: Option<f64>,
    pub dai_tag: Option<f64>,
    pub all_tag: Option<f64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Weights {
    pub scaler_mean: Vec<f64>,
    pub scaler_scale: Vec<f64>,
    pub heads: Heads,
    #[serde(default)]
    pub thresholds: Thresholds,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BeatInput {
    pub start: f64,
    pub end: f64,
    #[serde(default)]
    pub text: String,
    #[serde(default = "default_speaker_id")]
    pub speaker_id: i32,
}

fn default_speaker_id() -> i32 {
    -1
}

#[derive(Debug, Clone, Deserialize)]
pub struct SponsorInput {
    #[serde(default)]
    pub name: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ClassifyRequest {
    pub beats: Vec<BeatInput>,
    #[serde(default = "default_dim")]
    pub dim: usize,
    #[serde(default)]
    pub duration: f64,
    #[serde(default)]
    pub show_title: String,
    #[serde(default)]
    pub sponsors: Vec<SponsorInput>,
    #[serde(default)]
    pub weights: Option<Weights>,
}

fn default_dim() -> usize {
    384
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Span {
    pub start: f64,
    pub end: f64,
    pub score: f64,
    pub beat_ids: Vec<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdEntry {
    pub id: usize,
    pub start: f64,
    pub end: f64,
    pub duration: f64,
    pub ad_type: String,
    pub sponsor: String,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassifyResponse {
    pub dai_probs: Vec<f32>,
    pub all_probs: Vec<f32>,
    pub dai_spans: Vec<Span>,
    pub ads: Vec<AdEntry>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TurnTiming {
    pub speaker: i32,
    #[serde(default)]
    pub start: f64,
    #[serde(default)]
    pub end: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SpanRange {
    pub start: f64,
    pub end: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MaskRequest {
    pub turns: Vec<TurnTiming>,
    pub dai_spans: Vec<SpanRange>,
    #[serde(default)]
    pub duration: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaskResponse {
    pub kept_indices: Vec<usize>,
    pub masked_turn_count: usize,
    pub masked_speakers: Vec<i32>,
}

static WEIGHTS_CACHE: OnceLock<Mutex<Option<Weights>>> = OnceLock::new();

pub(crate) fn weights_cache() -> &'static Mutex<Option<Weights>> {
    WEIGHTS_CACHE.get_or_init(|| Mutex::new(None))
}

#[inline]
pub(crate) fn finite_or(v: f64, fallback: f64) -> f64 {
    if v.is_finite() { v } else { fallback }
}

pub(crate) fn fft512_power(input: &[f64; FFT_N]) -> [f64; FFT_BINS] {
    let mut re = [0.0f64; FFT_N];
    for (dst, &src) in re.iter_mut().zip(input.iter()) {
        *dst = finite_or(src, 0.0);
    }
    let mut im = [0.0f64; FFT_N];

    let mut j = 0usize;
    for i in 1..FFT_N {
        let mut bit = FFT_N >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
        }
    }

    let mut len = 2usize;
    while len <= FFT_N {
        let half = len >> 1;
        let ang = -2.0 * PI / (len as f64);
        let w_re = ang.cos();
        let w_im = ang.sin();
        for i in (0..FFT_N).step_by(len) {
            let mut cur_re = 1.0f64;
            let mut cur_im = 0.0f64;
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let vr = re[i + k + half];
                let vi = im[i + k + half];
                let v_re = vr * cur_re - vi * cur_im;
                let v_im = vr * cur_im + vi * cur_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;
                let next_re = cur_re * w_re - cur_im * w_im;
                cur_im = cur_re * w_im + cur_im * w_re;
                cur_re = next_re;
            }
        }
        len <<= 1;
    }

    let mut pow = [0.0f64; FFT_BINS];
    for k in 0..FFT_BINS {
        pow[k] = re[k] * re[k] + im[k] * im[k] + 1e-12;
    }
    pow
}

pub(crate) fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let p_clamped = finite_or(p, 50.0).clamp(0.0, 100.0);
    let max_idx = sorted.len() - 1;
    let idx = (p_clamped / 100.0) * (max_idx as f64);
    let lo = (idx.floor() as usize).min(max_idx);
    let hi = (idx.ceil() as usize).min(max_idx);
    if lo == hi {
        sorted[lo]
    } else {
        (sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - (lo as f64))).clamp(sorted[lo], sorted[hi])
    }
}

pub(crate) fn sample_index(time_sec: f64, sr: usize, max_len: usize) -> usize {
    if !time_sec.is_finite() || time_sec <= 0.0 {
        return 0;
    }
    let scaled = (time_sec * (sr as f64)).floor();
    if scaled >= (max_len as f64) {
        max_len
    } else {
        scaled as usize
    }
}

#[derive(Default)]
struct BeatLevels {
    sum_sq: f64,
    peak: f64,
    crossings: usize,
    previous: f64,
}

impl BeatLevels {
    // Keep the sample loop small and hot enough for WASM engines to optimize
    // during the first classification. Return the power sum for this frame.
    #[inline(never)]
    fn add_frame(&mut self, frame: &[f32]) -> f64 {
        let mut frame_sq = 0.0;
        for &sample in frame {
            let v = finite_or(sample as f64, 0.0);
            self.sum_sq += v * v;
            frame_sq += v * v;
            if v.abs() > self.peak {
                self.peak = v.abs();
            }
            if self.previous * v < 0.0 {
                self.crossings += 1;
            }
            self.previous = v;
        }
        frame_sq
    }
}

const SAMPLE_RATE: usize = 16000;
const FRAME: usize = SAMPLE_RATE / 10;
pub(crate) const WINDOW: usize = 40 * FRAME;

/// Both the native slice and the browser feed the same sequence of bounded
/// windows. Retain the eight raw features per beat for episode-wide medians.
pub(crate) struct AcousticPass {
    pcm_len: usize,
    raw: Vec<f64>,
    valid_indices: Vec<usize>,
    levels: BeatLevels,
    fr_db: Vec<f64>,
    offset: usize,
    fft: usize,
    mean_p: [f64; FFT_BINS],
}

impl AcousticPass {
    pub(crate) fn new(pcm_len: usize) -> Self {
        Self {
            pcm_len,
            raw: Vec::new(),
            valid_indices: Vec::new(),
            levels: BeatLevels::default(),
            fr_db: Vec::new(),
            offset: 0,
            fft: 0,
            mean_p: [0.0; FFT_BINS],
        }
    }

    /// Supply the previous requested window (empty on the first call).
    pub(crate) fn advance(
        &mut self,
        beats: &[BeatInput],
        samples: &[f32],
    ) -> Option<std::ops::Range<usize>> {
        let mut input = samples;
        while let Some(b) = beats.get(self.raw.len() / 8) {
            let start = sample_index(b.start, SAMPLE_RATE, self.pcm_len);
            let end = sample_index(b.end, SAMPLE_RATE, self.pcm_len);
            let len = end.saturating_sub(start);
            if len < 800 {
                self.raw.extend([0.0; 8]);
                continue;
            }

            if !input.is_empty() {
                if self.offset < len {
                    // Read whole 100 ms frames except at the very end of the beat.
                    for frame in input.chunks(FRAME) {
                        let s2 = self.levels.add_frame(frame);
                        if frame.len() == FRAME {
                            self.fr_db.push(10.0 * (s2 / FRAME as f64 + 1e-10).log10());
                        }
                    }
                    self.offset += input.len();
                } else {
                    let mut frame = [0.0; FFT_N];
                    for ((slot, &sample), &hann) in frame.iter_mut().zip(input).zip(hann_window()) {
                        *slot = finite_or(sample as f64, 0.0) * hann;
                    }
                    for (bin, power) in self.mean_p.iter_mut().zip(fft512_power(&frame)) {
                        *bin += power;
                    }
                    self.fft += 1;
                }
                input = &[];
            }

            if self.offset < len {
                let pos = start + self.offset;
                return Some(pos..pos + WINDOW.min(end - pos));
            }
            let n_fft = (len / FFT_N).clamp(1, 32);
            if self.fft < n_fft {
                let max_start = len - FFT_N;
                let rel = if n_fft == 1 {
                    0
                } else {
                    ((self.fft as f64 * max_start as f64 / (n_fft - 1) as f64) as usize)
                        .min(max_start)
                };
                let pos = start + rel;
                return Some(pos..pos + FFT_N);
            }
            self.finish_beat(len);
        }
        None
    }

    fn finish_beat(&mut self, len: usize) {
        let rms = (self.levels.sum_sq / (len as f64) + 1e-10).sqrt();
        let rms_db = 20.0 * rms.log10();
        let crest = 20.0 * (self.levels.peak + 1e-10).log10() - rms_db;
        let zcr = (self.levels.crossings as f64) / ((len - 1).max(1) as f64);

        let dyn_range = if self.fr_db.len() >= 3 {
            self.fr_db.sort_by(|a, b| a.total_cmp(b));
            percentile_sorted(&self.fr_db, 90.0) - percentile_sorted(&self.fr_db, 10.0)
        } else {
            10.0
        };

        let hz_per_bin = SAMPLE_RATE as f64 / FFT_N as f64;
        let (low_r, mid_r, high_r, spec_flat) = {
            let mut tot = 0.0f64;
            let mut low_s = 0.0f64;
            let mut mid_s = 0.0f64;
            let mut high_s = 0.0f64;
            let mut log_sum = 0.0f64;
            let denom = self.fft as f64;
            for (k, &mp) in self.mean_p.iter().enumerate() {
                let v = (mp / denom).max(1e-12);
                tot += v;
                log_sum += v.ln();
                let hz = (k as f64) * hz_per_bin;
                if hz < 300.0 {
                    low_s += v;
                } else if hz <= 3000.0 {
                    mid_s += v;
                } else {
                    high_s += v;
                }
            }
            if tot > 0.0 && tot.is_finite() {
                let sf = (log_sum / (FFT_BINS as f64)).exp() / (tot / (FFT_BINS as f64));
                (low_s / tot, mid_s / tot, high_s / tot, finite_or(sf, 0.05))
            } else {
                (0.2, 0.7, 0.1, 0.05)
            }
        };
        if rms_db > -45.0 {
            self.valid_indices.push(self.raw.len() / 8);
        }
        self.raw.extend([
            finite_or(rms_db, 0.0),
            finite_or(crest, 0.0),
            finite_or(dyn_range, 10.0),
            finite_or(zcr, 0.0),
            finite_or(low_r, 0.2),
            finite_or(mid_r, 0.7),
            finite_or(high_r, 0.1),
            finite_or(spec_flat, 0.05),
        ]);
        self.levels = BeatLevels::default();
        self.fr_db.clear();
        self.offset = 0;
        self.fft = 0;
        self.mean_p.fill(0.0);
    }

    pub(crate) fn normalized(self, beats: &[BeatInput]) -> Vec<f32> {
        let n = beats.len();
        let mut out = vec![0.0f32; n * 9];
        let Self {
            raw, valid_indices, ..
        } = self;
        let mut med = [0.0f64; 8];
        if !valid_indices.is_empty() {
            let mut col_vals = Vec::with_capacity(valid_indices.len());
            for c in 0..8 {
                col_vals.clear();
                for &idx in &valid_indices {
                    col_vals.push(raw[idx * 8 + c]);
                }
                col_vals.sort_by(|a, b| a.total_cmp(b));
                med[c] = percentile_sorted(&col_vals, 50.0);
            }
        }

        for i in 0..n {
            for c in 0..8 {
                let v = finite_or((raw[i * 8 + c] - med[c]) / AC_SCALES[c], 0.0).clamp(-5.0, 5.0);
                out[i * 9 + c] = v as f32;
            }
            let b_start = finite_or(beats[i].start, 0.0);
            let b_end = finite_or(beats[i].end, b_start);
            let pb = if i > 0 {
                b_start - finite_or(beats[i - 1].end, 0.0)
            } else {
                b_start
            };
            let pa = if i + 1 < n {
                finite_or(beats[i + 1].start, b_end) - b_end
            } else {
                0.0
            };
            out[i * 9 + 8] = finite_or(pb.max(pa).max(0.0).ln_1p(), 0.0) as f32;
        }
        out
    }
}

fn compute_speaker_features(beats: &[BeatInput], duration: f64) -> Vec<f32> {
    let n = beats.len();
    let mut out = vec![0.0f32; n * 8];
    let mut spk_dur: BTreeMap<i32, f64> = BTreeMap::new();
    let mut spk_blocks: BTreeMap<i32, Vec<(f64, f64)>> = BTreeMap::new();

    for b in beats {
        let s = b.speaker_id;
        if s < 0 {
            continue;
        }
        let st = finite_or(b.start, 0.0);
        let en = finite_or(b.end, st);
        *spk_dur.entry(s).or_insert(0.0) += (en - st).max(0.0);
        let blocks = spk_blocks.entry(s).or_default();
        if let Some(last) = blocks.last_mut()
            && st - last.1 <= 6.0
        {
            last.1 = last.1.max(en);
        } else {
            blocks.push((st, en));
        }
    }

    let tot_talk = spk_dur.values().sum::<f64>().max(1.0);
    let dominant: BTreeSet<i32> = spk_dur
        .iter()
        .filter(|&(_, &d)| d / tot_talk >= 0.18)
        .map(|(&s, _)| s)
        .collect();

    let mut adj_tot: BTreeMap<i32, usize> = BTreeMap::new();
    let mut adj_dom: BTreeMap<i32, usize> = BTreeMap::new();
    for i in 0..n {
        let s = beats[i].speaker_id;
        if s < 0 {
            continue;
        }
        let st = finite_or(beats[i].start, 0.0);
        let en = finite_or(beats[i].end, st);
        let mut has_nbr = false;
        let mut has_dom_nbr = false;
        if i > 0 && beats[i - 1].speaker_id != s && st - finite_or(beats[i - 1].end, 0.0) <= 4.0 {
            has_nbr = true;
            if dominant.contains(&beats[i - 1].speaker_id) {
                has_dom_nbr = true;
            }
        }
        if i + 1 < n
            && beats[i + 1].speaker_id != s
            && finite_or(beats[i + 1].start, en) - en <= 4.0
        {
            has_nbr = true;
            if dominant.contains(&beats[i + 1].speaker_id) {
                has_dom_nbr = true;
            }
        }
        if has_nbr {
            *adj_tot.entry(s).or_insert(0) += 1;
            if has_dom_nbr {
                *adj_dom.entry(s).or_insert(0) += 1;
            }
        }
    }

    let dur = finite_or(duration, 1.0).max(1.0);
    for (i, b) in beats.iter().enumerate() {
        let s = b.speaker_id;
        let st = finite_or(b.start, 0.0);
        let en = finite_or(b.end, st);
        let sd = *spk_dur.get(&s).unwrap_or(&0.0);
        let frac = sd / tot_talk;
        let nblk = spk_blocks.get(&s).map_or(0, Vec::len);
        let is_orphan = if s >= 0 && sd / dur < 0.12 && sd <= 240.0 && nblk <= 5 {
            1.0
        } else {
            0.0
        };
        let main_adj = if dominant.contains(&s) {
            1.0
        } else {
            (*adj_dom.get(&s).unwrap_or(&0) as f64)
                / ((*adj_tot.get(&s).unwrap_or(&0)).max(1) as f64)
        };
        let pos_pre = if st < 210.0 { 1.0 } else { 0.0 };
        let pos_post = if en > dur - 150.0 { 1.0 } else { 0.0 };
        let pos_frac = (st / dur).clamp(0.0, 1.0);

        let off = i * 8;
        out[off] = finite_or(frac, 0.0) as f32;
        out[off + 1] = finite_or(sd.max(0.0).ln_1p() / 8.0, 0.0) as f32;
        out[off + 2] = (nblk.min(20) as f32) / 20.0;
        out[off + 3] = is_orphan;
        out[off + 4] = finite_or(main_adj, 0.0) as f32;
        out[off + 5] = pos_pre;
        out[off + 6] = pos_post;
        out[off + 7] = finite_or(pos_frac, 0.0) as f32;
    }
    out
}

fn compute_lexical_features(beats: &[BeatInput], show_title: &str) -> Vec<f32> {
    let re = lex_regexes();
    let t1 = match &re.title_with {
        Some(rx) => rx.replace(show_title, "").into_owned(),
        None => show_title.to_string(),
    };
    let t2 = t1.trim().to_lowercase();
    let clean_title = match &re.title_the {
        Some(rx) => rx.replace(&t2, "").trim().to_string(),
        None => t2,
    };

    let mut out = vec![0.0f32; beats.len() * 8];
    for (i, b) in beats.iter().enumerate() {
        let txt = b.text.as_str();
        let low = txt.to_lowercase();
        let off = i * 8;
        for (k, pat) in re.patterns.iter().enumerate() {
            out[off + k] = if pat.as_ref().is_some_and(|r| r.is_match(txt)) {
                1.0
            } else {
                0.0
            };
        }
        out[off + 6] = if clean_title.len() >= 4 && low.contains(&clean_title) {
            1.0
        } else {
            0.0
        };
        out[off + 7] = if re.house.as_ref().is_some_and(|r| r.is_match(txt)) {
            1.0
        } else {
            0.0
        };
    }
    out
}

fn compute_context_contrast(embeddings: &[f32], n: usize, dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n * 4];
    if n == 0 || dim == 0 {
        return out;
    }
    let mut mean = vec![0.0f64; dim];
    for i in 0..n {
        let row = &embeddings[i * dim..(i + 1) * dim];
        for d in 0..dim {
            mean[d] += finite_or(row[d] as f64, 0.0);
        }
    }
    let mut norm_sq = 0.0f64;
    for v in &mut mean {
        *v /= n as f64;
        norm_sq += *v * *v;
    }
    let norm = norm_sq.sqrt().max(1e-8);
    for v in &mut mean {
        *v /= norm;
    }

    let dot = |a: &[f32], b: &[f32]| -> f64 {
        let mut s = 0.0f64;
        for d in 0..dim {
            s += finite_or(a[d] as f64, 0.0) * finite_or(b[d] as f64, 0.0);
        }
        s
    };

    for i in 0..n {
        let row = &embeddings[i * dim..(i + 1) * dim];
        let mut cos_ep = 0.0f64;
        for d in 0..dim {
            cos_ep += finite_or(row[d] as f64, 0.0) * mean[d];
        }
        let c_prev = if i > 0 {
            dot(row, &embeddings[(i - 1) * dim..i * dim])
        } else {
            cos_ep
        };
        let c_next = if i + 1 < n {
            dot(row, &embeddings[(i + 1) * dim..(i + 2) * dim])
        } else {
            cos_ep
        };
        out[i * 4] = finite_or(cos_ep, 0.0) as f32;
        out[i * 4 + 1] = finite_or(c_prev, 0.0) as f32;
        out[i * 4 + 2] = finite_or(c_next, 0.0) as f32;
        out[i * 4 + 3] = finite_or(c_prev.min(c_next) - cos_ep, 0.0) as f32;
    }
    out
}

fn build_feature_matrix(
    beats: &[BeatInput],
    embeddings: &[f32],
    dim: usize,
    ac_f: &[f32],
    duration: f64,
    show_title: &str,
) -> (Vec<f32>, usize) {
    let n = beats.len();
    let ctx_f = compute_context_contrast(embeddings, n, dim);
    let spk_f = compute_speaker_features(beats, duration);
    let lex_f = compute_lexical_features(beats, show_title);

    let mut scalars = vec![0.0f32; n * SCALAR_DIM];
    for i in 0..n {
        let o = i * SCALAR_DIM;
        scalars[o..o + 4].copy_from_slice(&ctx_f[i * 4..i * 4 + 4]);
        scalars[o + 4..o + 13].copy_from_slice(&ac_f[i * 9..i * 9 + 9]);
        scalars[o + 13..o + 21].copy_from_slice(&spk_f[i * 8..i * 8 + 8]);
        scalars[o + 21..o + 29].copy_from_slice(&lex_f[i * 8..i * 8 + 8]);
    }

    let f_dim = dim + SCALAR_DIM * 3;
    let mut x = vec![0.0f32; n * f_dim];
    let mut nbrs = [0usize; 3];
    for i in 0..n {
        let row = i * f_dim;
        for d in 0..dim {
            let v = embeddings[i * dim + d];
            x[row + d] = if v.is_finite() { v } else { 0.0 };
        }
        x[row + dim..row + dim + SCALAR_DIM]
            .copy_from_slice(&scalars[i * SCALAR_DIM..(i + 1) * SCALAR_DIM]);

        let mut cnt = 1usize;
        nbrs[0] = i;
        let st = finite_or(beats[i].start, 0.0);
        let en = finite_or(beats[i].end, st);
        if i > 0 && st - finite_or(beats[i - 1].end, 0.0) <= 10.0 {
            nbrs[cnt] = i - 1;
            cnt += 1;
        }
        if i + 1 < n && finite_or(beats[i + 1].start, en) - en <= 10.0 {
            nbrs[cnt] = i + 1;
            cnt += 1;
        }
        for c in 0..SCALAR_DIM {
            let mut sum = 0.0f32;
            let mut mx = f32::NEG_INFINITY;
            for &j in &nbrs[..cnt] {
                let v = scalars[j * SCALAR_DIM + c];
                sum += v;
                if v > mx {
                    mx = v;
                }
            }
            x[row + dim + SCALAR_DIM + c] = sum / (cnt as f32);
            x[row + dim + 2 * SCALAR_DIM + c] = if mx.is_finite() { mx } else { 0.0 };
        }
    }
    (x, f_dim)
}

fn head_dims_valid(head: &MlpHead, f_dim: usize) -> bool {
    let h_dim = head.b1.len();
    h_dim > 0
        && head.w2.len() == h_dim
        && head.w1.len() == f_dim
        && head.w1.iter().all(|row| row.len() == h_dim)
}

fn run_mlp_head(
    x: &[f32],
    n: usize,
    f_dim: usize,
    mean: &[f64],
    scale: &[f64],
    head: &MlpHead,
) -> Vec<f32> {
    if !head_dims_valid(head, f_dim) || mean.len() != f_dim || scale.len() != f_dim {
        return vec![0.0f32; n];
    }
    let h_dim = head.b1.len();
    let mut probs = vec![0.0f32; n];
    let mut xs = vec![0.0f64; f_dim];
    let mut hidden = vec![0.0f64; h_dim];

    for i in 0..n {
        let row = &x[i * f_dim..(i + 1) * f_dim];
        for j in 0..f_dim {
            let sc = if scale[j] == 0.0 || !scale[j].is_finite() {
                1.0
            } else {
                scale[j]
            };
            xs[j] = finite_or(((row[j] as f64) - finite_or(mean[j], 0.0)) / sc, 0.0);
        }
        hidden.copy_from_slice(&head.b1);
        for j in 0..f_dim {
            let v = xs[j];
            let w_row = &head.w1[j];
            for k in 0..h_dim {
                hidden[k] += v * w_row[k];
            }
        }
        let mut z = finite_or(head.b2, 0.0);
        for k in 0..h_dim {
            if hidden[k] > 0.0 && hidden[k].is_finite() {
                z += hidden[k] * head.w2[k];
            }
        }
        let p = if !z.is_finite() {
            0.0
        } else if z >= 0.0 {
            1.0 / (1.0 + (-z).exp())
        } else {
            let ez = z.exp();
            ez / (1.0 + ez)
        };
        probs[i] = p.clamp(0.0, 1.0) as f32;
    }
    probs
}

pub fn smooth_and_extract_spans(
    probs: &[f32],
    beats: &[BeatInput],
    thresh: f64,
    min_dur: f64,
    merge_gap: f64,
    bridge_gap: f64,
) -> Vec<Span> {
    let n = beats.len().min(probs.len());
    if n == 0 {
        return Vec::new();
    }
    let min_dur = finite_or(min_dur, 0.0).max(0.0);
    let merge_gap = finite_or(merge_gap, 0.0).max(0.0);
    let bridge_gap = finite_or(bridge_gap, 0.0).max(0.0);
    let thresh = finite_or(thresh, 0.5).clamp(0.0, 1.0);

    let mut sm = vec![0.0f64; n];
    for i in 0..n {
        let p_i = finite_or(probs[i] as f64, 0.0).clamp(0.0, 1.0);
        let mut s = p_i * 2.0;
        let mut c = 2.0;
        let st = finite_or(beats[i].start, 0.0);
        let en = finite_or(beats[i].end, st).max(st);
        if i > 0 && st - finite_or(beats[i - 1].end, 0.0) <= 5.0 {
            s += finite_or(probs[i - 1] as f64, 0.0).clamp(0.0, 1.0);
            c += 1.0;
        }
        if i + 1 < n && finite_or(beats[i + 1].start, en) - en <= 5.0 {
            s += finite_or(probs[i + 1] as f64, 0.0).clamp(0.0, 1.0);
            c += 1.0;
        }
        sm[i] = (s / c).clamp(0.0, 1.0);
    }

    struct RawSpan {
        start: f64,
        end: f64,
        scores: Vec<f64>,
        beat_ids: Vec<usize>,
    }

    let mut raw: Vec<RawSpan> = Vec::new();
    let mut cur: Option<RawSpan> = None;
    for (i, b) in beats[..n].iter().enumerate() {
        let st = finite_or(b.start, 0.0);
        let en = finite_or(b.end, st).max(st);
        if sm[i] >= thresh {
            match &mut cur {
                None => {
                    cur = Some(RawSpan {
                        start: st,
                        end: en,
                        scores: vec![sm[i]],
                        beat_ids: vec![i],
                    });
                }
                Some(c) if st - c.end <= merge_gap => {
                    c.start = c.start.min(st);
                    c.end = c.end.max(en);
                    c.scores.push(sm[i]);
                    c.beat_ids.push(i);
                }
                Some(_) => {
                    if let Some(prev) = cur.replace(RawSpan {
                        start: st,
                        end: en,
                        scores: vec![sm[i]],
                        beat_ids: vec![i],
                    }) {
                        raw.push(prev);
                    }
                }
            }
        }
    }
    if let Some(c) = cur {
        raw.push(c);
    }

    let mut spans: Vec<Span> = raw
        .into_iter()
        .filter(|s| s.end - s.start >= min_dur)
        .map(|s| {
            let avg = if s.scores.is_empty() {
                0.0
            } else {
                (s.scores.iter().sum::<f64>() / (s.scores.len() as f64)).clamp(0.0, 1.0)
            };
            Span {
                start: s.start,
                end: s.end,
                score: avg,
                beat_ids: s.beat_ids,
            }
        })
        .collect();

    if bridge_gap > 0.0 && spans.len() > 1 {
        let mut iter = spans.into_iter();
        let mut bridged = Vec::new();
        if let Some(first) = iter.next() {
            bridged.push(first);
            for sp in iter {
                if let Some(prev) = bridged.last_mut()
                    && sp.start - prev.end <= bridge_gap
                {
                    prev.start = prev.start.min(sp.start);
                    prev.end = prev.end.max(sp.end);
                    prev.score = prev.score.max(sp.score);
                    prev.beat_ids.extend(sp.beat_ids);
                } else {
                    bridged.push(sp);
                }
            }
        }
        spans = bridged;
    }
    spans
}

fn guess_sponsor_label(text: &str, ad_type: &str, sponsors: &[SponsorInput]) -> String {
    let low = text.to_lowercase();
    for sp in sponsors {
        let name = sp.name.trim();
        if name.len() >= 3 && low.contains(&name.to_lowercase()) {
            return name.to_string();
        }
    }
    if let Some(rx) = &lex_regexes().sponsor_guess
        && let Some(cap) = rx.captures(text)
        && let Some(m) = cap.get(1)
    {
        return m.as_str().trim().to_string();
    }
    if ad_type == "dai_ad" {
        "Inserted Ad".to_string()
    } else {
        "Sponsor Read".to_string()
    }
}

pub fn classify_ads(
    req: &ClassifyRequest,
    embeddings: &[f32],
    pcm: &[f32],
    weights: &Weights,
) -> ClassifyResponse {
    classify_ads_with_features(req, embeddings, weights, || {
        let mut pass = AcousticPass::new(pcm.len());
        let mut input = &[][..];
        while let Some(range) = pass.advance(&req.beats, input) {
            input = &pcm[range];
        }
        pass.normalized(&req.beats)
    })
}

pub(crate) fn classify_ads_with_features(
    req: &ClassifyRequest,
    embeddings: &[f32],
    weights: &Weights,
    acoustic: impl FnOnce() -> Vec<f32>,
) -> ClassifyResponse {
    let n = req.beats.len();
    let dim = req.dim;
    let Some(expected_emb) = n.checked_mul(dim) else {
        return ClassifyResponse {
            dai_probs: Vec::new(),
            all_probs: Vec::new(),
            dai_spans: Vec::new(),
            ads: Vec::new(),
        };
    };
    if n == 0 || dim == 0 || embeddings.len() < expected_emb {
        return ClassifyResponse {
            dai_probs: Vec::new(),
            all_probs: Vec::new(),
            dai_spans: Vec::new(),
            ads: Vec::new(),
        };
    }

    let (x, f_dim) = build_feature_matrix(
        &req.beats,
        &embeddings[..expected_emb],
        dim,
        &acoustic(),
        req.duration,
        &req.show_title,
    );
    if weights.scaler_mean.len() != f_dim
        || weights.scaler_scale.len() != f_dim
        || !head_dims_valid(&weights.heads.dai, f_dim)
        || !head_dims_valid(&weights.heads.all, f_dim)
    {
        return ClassifyResponse {
            dai_probs: Vec::new(),
            all_probs: Vec::new(),
            dai_spans: Vec::new(),
            ads: Vec::new(),
        };
    }

    let dai_probs = run_mlp_head(
        &x,
        n,
        f_dim,
        &weights.scaler_mean,
        &weights.scaler_scale,
        &weights.heads.dai,
    );
    let all_probs = run_mlp_head(
        &x,
        n,
        f_dim,
        &weights.scaler_mean,
        &weights.scaler_scale,
        &weights.heads.all,
    );

    let dai_mask_th = weights.thresholds.dai_mask.unwrap_or(0.60);
    let all_tag_th = weights.thresholds.all_tag.unwrap_or(0.50);

    let dai_spans = smooth_and_extract_spans(&dai_probs, &req.beats, dai_mask_th, 12.0, 8.0, 45.0);
    let all_spans = smooth_and_extract_spans(&all_probs, &req.beats, all_tag_th, 12.0, 8.0, 0.0);

    let mut ads = Vec::with_capacity(all_spans.len());
    for (idx, sp) in all_spans.iter().enumerate() {
        let mut dai_sum = 0.0f64;
        let mut dai_cnt = 0usize;
        let mut text_parts = Vec::new();
        for (bi, b) in req.beats.iter().enumerate() {
            let st = finite_or(b.start, 0.0);
            let en = finite_or(b.end, st);
            if en >= sp.start && st <= sp.end {
                dai_sum += dai_probs[bi] as f64;
                dai_cnt += 1;
                text_parts.push(b.text.as_str());
            }
        }
        let dai_avg = if dai_cnt > 0 {
            dai_sum / (dai_cnt as f64)
        } else {
            0.0
        };
        let ad_type = if dai_avg >= 0.35 {
            "dai_ad"
        } else {
            "sponsor_read"
        };
        let text = text_parts.join(" ");
        let start = (sp.start * 100.0).round() / 100.0;
        let end = (sp.end * 100.0).round() / 100.0;
        let duration = ((end - start).max(0.0) * 100.0).round() / 100.0;
        ads.push(AdEntry {
            id: idx,
            start,
            end,
            duration,
            ad_type: ad_type.to_string(),
            sponsor: guess_sponsor_label(&text, ad_type, &req.sponsors),
            reason: format!("Multimodal classifier (p={:.2})", sp.score),
        });
    }

    ClassifyResponse {
        dai_probs,
        all_probs,
        dai_spans,
        ads,
    }
}

pub fn mask_dai_turns(req: &MaskRequest) -> MaskResponse {
    let n = req.turns.len();
    if n == 0 || req.dai_spans.is_empty() {
        return MaskResponse {
            kept_indices: (0..n).collect(),
            masked_turn_count: 0,
            masked_speakers: Vec::new(),
        };
    }

    let ep_dur = if req.duration.is_finite() && req.duration > 0.0 {
        req.duration
    } else {
        req.turns.last().map_or(0.0, |t| finite_or(t.end, 0.0))
    };

    let overlap = |a0: f64, a1: f64| -> f64 {
        let mut ov = 0.0;
        for sp in &req.dai_spans {
            let s0 = finite_or(sp.start, 0.0);
            let s1 = finite_or(sp.end, s0);
            let lo = a0.max(s0);
            let hi = a1.min(s1);
            if hi > lo {
                ov += hi - lo;
            }
        }
        ov
    };

    let mut spk_dur: BTreeMap<i32, f64> = BTreeMap::new();
    let mut spk_dai_dur: BTreeMap<i32, f64> = BTreeMap::new();
    let mut spk_blocks: BTreeMap<i32, Vec<(f64, f64)>> = BTreeMap::new();

    for t in &req.turns {
        let st = finite_or(t.start, 0.0);
        let en = finite_or(t.end, st).max(st);
        let d = (en - st).max(0.0);
        if t.speaker >= 0 {
            *spk_dur.entry(t.speaker).or_insert(0.0) += d;
            *spk_dai_dur.entry(t.speaker).or_insert(0.0) += overlap(st, en);
            let blocks = spk_blocks.entry(t.speaker).or_default();
            if let Some(last) = blocks.last_mut()
                && st - last.1 <= 6.0
            {
                last.1 = last.1.max(en);
            } else {
                blocks.push((st, en));
            }
        }
    }

    let mut dai_orphans = BTreeSet::new();
    for (&sid, &tot) in &spk_dur {
        let nblk = spk_blocks.get(&sid).map_or(0, Vec::len);
        let is_orphan = ep_dur > 0.0 && tot / ep_dur < 0.12 && tot <= 240.0 && nblk <= 5;
        let dai_d = *spk_dai_dur.get(&sid).unwrap_or(&0.0);
        if is_orphan && tot > 0.0 && dai_d / tot >= 0.5 {
            dai_orphans.insert(sid);
        }
    }

    let mut kept_indices = Vec::with_capacity(n);
    let mut tot_dur = 0.0f64;
    let mut kept_dur = 0.0f64;
    for (idx, t) in req.turns.iter().enumerate() {
        let st = finite_or(t.start, 0.0);
        let en = finite_or(t.end, st).max(st);
        let d = (en - st).max(1e-6);
        tot_dur += d;
        if overlap(st, en) / d >= 0.5 || dai_orphans.contains(&t.speaker) {
            continue;
        }
        kept_indices.push(idx);
        kept_dur += d;
    }

    if kept_indices.is_empty() || (tot_dur > 0.0 && kept_dur / tot_dur < 0.4) {
        return MaskResponse {
            kept_indices: (0..n).collect(),
            masked_turn_count: 0,
            masked_speakers: Vec::new(),
        };
    }

    let mut masked_speakers: Vec<i32> = dai_orphans.into_iter().collect();
    masked_speakers.sort_unstable();
    let masked_turn_count = n - kept_indices.len();
    MaskResponse {
        kept_indices,
        masked_turn_count,
        masked_speakers,
    }
}
