//! Single-source multimodal podcast DAI and external ad classifier.
//!
//! Compiles to both:
//! - `wasm32-unknown-unknown` (`web/ad_classifier.wasm`) for the browser & Node tests
//! - native `cdylib` (`libad_classifier.{dylib,so,dll}`) for Python via `ctypes`
//!
//! Both targets share the exact same `extern "C"` ABI and zero-copy `f32` slices for
//! BGE-small embeddings and 16 kHz mono PCM audio. All core DSP, feature extraction,
//! neural inference, smoothing, and DAI masking code is 100% safe Rust; `unsafe` is
//! strictly confined to the small `ffi` boundary module.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;
use std::sync::{Mutex, OnceLock};

use regex_lite::Regex;
use serde::{Deserialize, Serialize};

const FFT_N: usize = 512;
const FFT_BINS: usize = FFT_N / 2 + 1;
const AC_SCALES: [f64; 8] = [6.0, 4.0, 6.0, 0.05, 0.15, 0.15, 0.15, 0.08];
const SCALAR_DIM: usize = 29;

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

fn weights_cache() -> &'static Mutex<Option<Weights>> {
    WEIGHTS_CACHE.get_or_init(|| Mutex::new(None))
}

#[inline]
fn finite_or(v: f64, fallback: f64) -> f64 {
    if v.is_finite() { v } else { fallback }
}

fn fft512_power(input: &[f64; FFT_N]) -> [f64; FFT_BINS] {
    let mut re = [0.0f64; FFT_N];
    for (dst, &src) in re.iter_mut().zip(input.iter()) {
        *dst = finite_or(src, 0.0);
    }
    let mut im = [0.0f64; FFT_N];

    // Bit-reversal permutation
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

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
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

fn sample_index(time_sec: f64, sr: usize, max_len: usize) -> usize {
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

fn compute_acoustic_features(pcm: &[f32], beats: &[BeatInput], sr: usize) -> Vec<f32> {
    let n = beats.len();
    let mut out = vec![0.0f32; n * 9];
    if n == 0 {
        return out;
    }
    let mut raw = vec![0.0f64; n * 8];
    let mut valid_indices = Vec::new();

    if pcm.len() >= 800 && sr >= 10 {
        let hann = hann_window();
        let hz_per_bin = (sr as f64) / (FFT_N as f64);
        let mut frame_buf = [0.0f64; FFT_N];
        let mut mean_p = [0.0f64; FFT_BINS];
        let fr_len = sr / 10;

        for (i, b) in beats.iter().enumerate() {
            let i0 = sample_index(b.start, sr, pcm.len());
            let i1 = sample_index(b.end, sr, pcm.len());
            if i1 <= i0 || i1 - i0 < 800 {
                continue;
            }
            let seg = &pcm[i0..i1];
            let len = seg.len();

            let mut sum_sq = 0.0f64;
            let mut peak = 0.0f64;
            let mut zc = 0usize;
            let mut prev = finite_or(seg[0] as f64, 0.0);
            for (k, &sample) in seg.iter().enumerate() {
                let v = finite_or(sample as f64, 0.0);
                sum_sq += v * v;
                let av = v.abs();
                if av > peak {
                    peak = av;
                }
                if k > 0 && prev * v < 0.0 {
                    zc += 1;
                }
                prev = v;
            }
            let rms = (sum_sq / (len as f64) + 1e-10).sqrt();
            let rms_db = 20.0 * rms.log10();
            let crest = 20.0 * (peak + 1e-10).log10() - rms_db;
            let zcr = (zc as f64) / ((len - 1).max(1) as f64);

            let n_fr = len / fr_len;
            let dyn_range = if n_fr >= 3 {
                let mut fr_db = Vec::with_capacity(n_fr);
                for f in 0..n_fr {
                    let mut s2 = 0.0f64;
                    let slice_f = &seg[f * fr_len..(f + 1) * fr_len];
                    for &sample in slice_f {
                        let v = finite_or(sample as f64, 0.0);
                        s2 += v * v;
                    }
                    fr_db.push(10.0 * (s2 / (fr_len as f64) + 1e-10).log10());
                }
                fr_db.sort_by(|a, b| a.total_cmp(b));
                percentile_sorted(&fr_db, 90.0) - percentile_sorted(&fr_db, 10.0)
            } else {
                10.0
            };

            let (low_r, mid_r, high_r, spec_flat) = if len >= FFT_N {
                let max_start = len - FFT_N;
                let n_fft = (len / FFT_N).clamp(1, 32);
                mean_p.fill(0.0);
                for f in 0..n_fft {
                    let rel = if n_fft == 1 {
                        0
                    } else {
                        (((f as f64) * (max_start as f64) / ((n_fft - 1) as f64)) as usize)
                            .min(max_start)
                    };
                    for j in 0..FFT_N {
                        frame_buf[j] = finite_or(seg[rel + j] as f64, 0.0) * hann[j];
                    }
                    let pow = fft512_power(&frame_buf);
                    for k in 0..FFT_BINS {
                        mean_p[k] += pow[k];
                    }
                }
                let mut tot = 0.0f64;
                let mut low_s = 0.0f64;
                let mut mid_s = 0.0f64;
                let mut high_s = 0.0f64;
                let mut log_sum = 0.0f64;
                let denom = n_fft as f64;
                for (k, &mp) in mean_p.iter().enumerate() {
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
            } else {
                (0.2, 0.7, 0.1, 0.05)
            };

            let base = i * 8;
            raw[base] = finite_or(rms_db, 0.0);
            raw[base + 1] = finite_or(crest, 0.0);
            raw[base + 2] = finite_or(dyn_range, 10.0);
            raw[base + 3] = finite_or(zcr, 0.0);
            raw[base + 4] = finite_or(low_r, 0.2);
            raw[base + 5] = finite_or(mid_r, 0.7);
            raw[base + 6] = finite_or(high_r, 0.1);
            raw[base + 7] = finite_or(spec_flat, 0.05);
            if rms_db > -45.0 {
                valid_indices.push(i);
            }
        }
    }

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
    pcm: &[f32],
    duration: f64,
    show_title: &str,
) -> (Vec<f32>, usize) {
    let n = beats.len();
    let ctx_f = compute_context_contrast(embeddings, n, dim);
    let ac_f = compute_acoustic_features(pcm, beats, 16000);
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
        pcm,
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

    // Safety guard: never mask away more than 60% of the episode's speech.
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

// ---------------------------------------------------------------------------
// Shared C / WASM FFI boundary (only module permitted to use `unsafe`)
// ---------------------------------------------------------------------------
#[allow(unsafe_code)]
mod ffi {
    use std::slice;

    use super::{
        ClassifyRequest, MaskRequest, Weights, classify_ads, mask_dai_turns, weights_cache,
    };

    fn box_bytes_into_raw(bytes: Vec<u8>, out_len: *mut u32) -> *mut u8 {
        if bytes.is_empty() {
            if !out_len.is_null() {
                unsafe { *out_len = 0 };
            }
            return std::ptr::null_mut();
        }
        let Ok(len_u32) = u32::try_from(bytes.len()) else {
            if !out_len.is_null() {
                unsafe { *out_len = 0 };
            }
            return std::ptr::null_mut();
        };
        let boxed: Box<[u8]> = bytes.into_boxed_slice();
        let ptr = Box::into_raw(boxed) as *mut u8;
        if !out_len.is_null() {
            unsafe { *out_len = len_u32 };
        }
        ptr
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn ac_alloc_u8(len: usize) -> *mut u8 {
        if len == 0 {
            return std::ptr::null_mut();
        }
        let boxed: Box<[u8]> = vec![0u8; len].into_boxed_slice();
        Box::into_raw(boxed) as *mut u8
    }

    /// Free a byte buffer allocated by `ac_alloc_u8` or returned by an `ac_*_json` function.
    ///
    /// # Safety
    /// `ptr` must be null or a live pointer returned by this library with the exact matching `len`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ac_dealloc_u8(ptr: *mut u8, len: usize) {
        if !ptr.is_null() && len > 0 {
            unsafe {
                let _ = Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len));
            }
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn ac_alloc_f32(len: usize) -> *mut f32 {
        if len == 0 {
            return std::ptr::null_mut();
        }
        let boxed: Box<[f32]> = vec![0.0f32; len].into_boxed_slice();
        Box::into_raw(boxed) as *mut f32
    }

    /// Free an `f32` buffer allocated by `ac_alloc_f32`.
    ///
    /// # Safety
    /// `ptr` must be null or a live pointer returned by `ac_alloc_f32` with the exact matching `len`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ac_dealloc_f32(ptr: *mut f32, len: usize) {
        if !ptr.is_null() && len > 0 {
            unsafe {
                let _ = Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len));
            }
        }
    }

    /// Parse and cache classifier weights from UTF-8 JSON bytes.
    ///
    /// # Safety
    /// If `ptr` is non-null, it must be valid for reads of `len` bytes.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ac_set_weights_json(ptr: *const u8, len: usize) -> i32 {
        if ptr.is_null() || len == 0 {
            return -1;
        }
        let bytes = unsafe { slice::from_raw_parts(ptr, len) };
        match serde_json::from_slice::<Weights>(bytes) {
            Ok(w) => {
                if let Ok(mut guard) = weights_cache().lock() {
                    *guard = Some(w);
                    0
                } else {
                    -2
                }
            }
            Err(_) => -1,
        }
    }

    /// Run multimodal ad classification from JSON request metadata and raw `f32` embedding/PCM slices.
    ///
    /// # Safety
    /// Non-null input pointers must be valid and properly aligned for reads of their given lengths,
    /// and if `out_len_ptr` is non-null it must be valid and aligned for a `u32` write.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ac_classify_json(
        req_ptr: *const u8,
        req_len: usize,
        emb_ptr: *const f32,
        emb_len: usize,
        pcm_ptr: *const f32,
        pcm_len: usize,
        out_len_ptr: *mut u32,
    ) -> *mut u8 {
        if req_ptr.is_null() || req_len == 0 {
            return std::ptr::null_mut();
        }
        let req_bytes = unsafe { slice::from_raw_parts(req_ptr, req_len) };
        let Ok(req) = serde_json::from_slice::<ClassifyRequest>(req_bytes) else {
            return std::ptr::null_mut();
        };
        let emb: &[f32] = if !emb_ptr.is_null() && emb_len > 0 {
            unsafe { slice::from_raw_parts(emb_ptr, emb_len) }
        } else {
            &[]
        };
        let pcm: &[f32] = if !pcm_ptr.is_null() && pcm_len > 0 {
            unsafe { slice::from_raw_parts(pcm_ptr, pcm_len) }
        } else {
            &[]
        };

        let res = if let Some(ref w) = req.weights {
            classify_ads(&req, emb, pcm, w)
        } else {
            let Ok(guard) = weights_cache().lock() else {
                return std::ptr::null_mut();
            };
            let Some(ref w) = *guard else {
                return std::ptr::null_mut();
            };
            classify_ads(&req, emb, pcm, w)
        };

        match serde_json::to_vec(&res) {
            Ok(bytes) => box_bytes_into_raw(bytes, out_len_ptr),
            Err(_) => std::ptr::null_mut(),
        }
    }

    /// Filter transcript turns overlapping predicted DAI blocks and majority-DAI promo voices.
    ///
    /// # Safety
    /// If `req_ptr` is non-null it must be valid for reads of `req_len` bytes, and if
    /// `out_len_ptr` is non-null it must be valid and aligned for a `u32` write.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ac_mask_dai_turns_json(
        req_ptr: *const u8,
        req_len: usize,
        out_len_ptr: *mut u32,
    ) -> *mut u8 {
        if req_ptr.is_null() || req_len == 0 {
            return std::ptr::null_mut();
        }
        let req_bytes = unsafe { slice::from_raw_parts(req_ptr, req_len) };
        let Ok(req) = serde_json::from_slice::<MaskRequest>(req_bytes) else {
            return std::ptr::null_mut();
        };
        let res = mask_dai_turns(&req);
        match serde_json::to_vec(&res) {
            Ok(bytes) => box_bytes_into_raw(bytes, out_len_ptr),
            Err(_) => std::ptr::null_mut(),
        }
    }
}

pub use ffi::{
    ac_alloc_f32, ac_alloc_u8, ac_classify_json, ac_dealloc_f32, ac_dealloc_u8,
    ac_mask_dai_turns_json, ac_set_weights_json,
};

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    fn tiny_weights(dim: usize) -> Weights {
        let f_dim = dim + SCALAR_DIM * 3;
        let head = MlpHead {
            w1: vec![vec![0.01, -0.02]; f_dim],
            b1: vec![0.1, -0.1],
            w2: vec![0.5, -0.5],
            b2: 0.0,
        };
        Weights {
            scaler_mean: vec![0.0; f_dim],
            scaler_scale: vec![1.0; f_dim],
            heads: Heads {
                dai: head.clone(),
                all: head,
            },
            thresholds: Thresholds {
                dai_mask: Some(0.5),
                dai_tag: Some(0.3),
                all_tag: Some(0.5),
            },
        }
    }

    #[test]
    fn fft_pure_tone_peaks_at_expected_bin() {
        let mut x = [0.0f64; FFT_N];
        let bin = 32usize; // 1000 Hz at 16 kHz / 512
        for (i, slot) in x.iter_mut().enumerate() {
            *slot = (2.0 * PI * (bin as f64) * (i as f64) / (FFT_N as f64)).sin();
        }
        let pow = fft512_power(&x);
        let peak_bin = pow
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert_eq!(peak_bin, bin);
    }

    #[test]
    fn dai_mask_drops_orphan_promo_and_preserves_hosts() {
        let req = MaskRequest {
            turns: vec![
                TurnTiming {
                    speaker: 3,
                    start: 0.0,
                    end: 25.0,
                },
                TurnTiming {
                    speaker: 3,
                    start: 26.0,
                    end: 34.0,
                },
                TurnTiming {
                    speaker: 0,
                    start: 40.0,
                    end: 600.0,
                },
                TurnTiming {
                    speaker: 1,
                    start: 601.0,
                    end: 1200.0,
                },
            ],
            dai_spans: vec![SpanRange {
                start: 0.0,
                end: 26.0,
            }],
            duration: 1200.0,
        };
        let res = mask_dai_turns(&req);
        assert_eq!(res.kept_indices, vec![2, 3]);
        assert_eq!(res.masked_turn_count, 2);
        assert_eq!(res.masked_speakers, vec![3]);
    }

    #[test]
    fn dai_mask_respects_60pct_safety_guard() {
        let req = MaskRequest {
            turns: vec![
                TurnTiming {
                    speaker: 0,
                    start: 0.0,
                    end: 500.0,
                },
                TurnTiming {
                    speaker: 1,
                    start: 500.0,
                    end: 600.0,
                },
            ],
            dai_spans: vec![SpanRange {
                start: 0.0,
                end: 500.0,
            }],
            duration: 600.0,
        };
        let res = mask_dai_turns(&req);
        assert_eq!(res.kept_indices, vec![0, 1]);
        assert_eq!(res.masked_turn_count, 0);
        assert!(res.masked_speakers.is_empty());
    }

    #[test]
    fn handles_nan_inf_and_malformed_weights_gracefully() {
        let req = ClassifyRequest {
            beats: vec![
                BeatInput {
                    start: f64::NAN,
                    end: f64::INFINITY,
                    text: "Sponsored by Acme".to_string(),
                    speaker_id: 0,
                },
                BeatInput {
                    start: 10.0,
                    end: 30.0,
                    text: "Normal talk".to_string(),
                    speaker_id: 1,
                },
            ],
            dim: 4,
            duration: f64::NAN,
            show_title: "Test Show".to_string(),
            sponsors: vec![],
            weights: None,
        };
        let emb = vec![f32::NAN, 1.0, f32::INFINITY, 0.0, 0.5, 0.5, 0.0, 0.0];
        let pcm = vec![f32::NAN; 1600];
        let w = tiny_weights(4);
        let res = classify_ads(&req, &emb, &pcm, &w);
        assert_eq!(res.dai_probs.len(), 2);
        assert!(
            res.dai_probs
                .iter()
                .all(|&p| p.is_finite() && (0.0..=1.0).contains(&p))
        );
        assert!(
            res.all_probs
                .iter()
                .all(|&p| p.is_finite() && (0.0..=1.0).contains(&p))
        );

        // Malformed head dimensions return empty without panicking
        let mut bad_w = w;
        bad_w.heads.dai.w2.pop();
        let bad_res = classify_ads(&req, &emb, &pcm, &bad_w);
        assert!(bad_res.dai_probs.is_empty());
    }

    // FFI boundary tests — exercised directly under Miri to verify zero UB / leaks.
    #[test]
    #[allow(unsafe_code)]
    fn ffi_alloc_dealloc_and_null_guards() {
        assert!(ac_alloc_u8(0).is_null());
        assert!(ac_alloc_f32(0).is_null());
        unsafe {
            ac_dealloc_u8(std::ptr::null_mut(), 0);
            ac_dealloc_f32(std::ptr::null_mut(), 0);
        }

        let u8_ptr = ac_alloc_u8(64);
        assert!(!u8_ptr.is_null());
        unsafe {
            std::slice::from_raw_parts_mut(u8_ptr, 64).fill(42);
            ac_dealloc_u8(u8_ptr, 64);
        }

        let f32_ptr = ac_alloc_f32(16);
        assert!(!f32_ptr.is_null());
        unsafe {
            std::slice::from_raw_parts_mut(f32_ptr, 16).fill(1.25);
            ac_dealloc_f32(f32_ptr, 16);
        }

        let invalid_json = b"{not valid json";
        let mut out_len = 0u32;
        unsafe {
            assert_eq!(ac_set_weights_json(std::ptr::null(), 0), -1);
            assert_eq!(
                ac_set_weights_json(invalid_json.as_ptr(), invalid_json.len()),
                -1
            );
            assert!(
                ac_classify_json(
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    &mut out_len
                )
                .is_null()
            );
            assert!(ac_mask_dai_turns_json(std::ptr::null(), 0, &mut out_len).is_null());
            assert!(
                ac_mask_dai_turns_json(invalid_json.as_ptr(), invalid_json.len(), &mut out_len)
                    .is_null()
            );
        }
    }

    #[test]
    #[allow(unsafe_code)]
    fn ffi_classify_and_mask_roundtrip() {
        let w = tiny_weights(4);
        let w_json = serde_json::json!({
            "scaler_mean": w.scaler_mean,
            "scaler_scale": w.scaler_scale,
            "heads": {
                "dai": { "w1": w.heads.dai.w1, "b1": w.heads.dai.b1, "w2": w.heads.dai.w2, "b2": w.heads.dai.b2 },
                "all": { "w1": w.heads.all.w1, "b1": w.heads.all.b1, "w2": w.heads.all.w2, "b2": w.heads.all.b2 }
            },
            "thresholds": { "dai_mask": 0.5, "all_tag": 0.5 }
        })
        .to_string();

        let w_buf = ac_alloc_u8(w_json.len());
        unsafe {
            std::ptr::copy_nonoverlapping(w_json.as_ptr(), w_buf, w_json.len());
            assert_eq!(ac_set_weights_json(w_buf, w_json.len()), 0);
            ac_dealloc_u8(w_buf, w_json.len());
        }

        let req_json = serde_json::json!({
            "beats": [
                { "start": 0.0, "end": 18.0, "text": "Brought to you by Acme Corp.", "speaker_id": 2 },
                { "start": 20.0, "end": 40.0, "text": "Welcome back to the podcast.", "speaker_id": 0 }
            ],
            "dim": 4,
            "duration": 600.0,
            "show_title": "Test Show",
            "sponsors": [{ "name": "Acme Corp" }]
        })
        .to_string();

        let req_buf = ac_alloc_u8(req_json.len());
        let emb_buf = ac_alloc_f32(8);
        let pcm_buf = ac_alloc_f32(1600);
        let mut out_len = 0u32;
        let parsed: ClassifyResponse = unsafe {
            std::ptr::copy_nonoverlapping(req_json.as_ptr(), req_buf, req_json.len());
            std::slice::from_raw_parts_mut(emb_buf, 8)
                .copy_from_slice(&[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
            for (i, s) in std::slice::from_raw_parts_mut(pcm_buf, 1600)
                .iter_mut()
                .enumerate()
            {
                *s = ((i % 32) as f32 - 16.0) / 320.0;
            }
            let out_ptr = ac_classify_json(
                req_buf,
                req_json.len(),
                emb_buf,
                8,
                pcm_buf,
                1600,
                &mut out_len,
            );
            assert!(!out_ptr.is_null());
            assert!(out_len > 0);
            let bytes = std::slice::from_raw_parts(out_ptr, out_len as usize);
            let p = serde_json::from_slice(bytes).unwrap();
            ac_dealloc_u8(out_ptr, out_len as usize);
            ac_dealloc_u8(req_buf, req_json.len());
            ac_dealloc_f32(emb_buf, 8);
            ac_dealloc_f32(pcm_buf, 1600);
            p
        };
        assert_eq!(parsed.dai_probs.len(), 2);
        assert_eq!(parsed.all_probs.len(), 2);

        let mask_json = serde_json::json!({
            "turns": [
                { "speaker": 3, "start": 0.0, "end": 25.0 },
                { "speaker": 0, "start": 30.0, "end": 500.0 }
            ],
            "dai_spans": [{ "start": 0.0, "end": 25.0 }],
            "duration": 500.0
        })
        .to_string();
        let m_buf = ac_alloc_u8(mask_json.len());
        let mut m_out_len = 0u32;
        let m_parsed: MaskResponse = unsafe {
            std::ptr::copy_nonoverlapping(mask_json.as_ptr(), m_buf, mask_json.len());
            let m_out_ptr = ac_mask_dai_turns_json(m_buf, mask_json.len(), &mut m_out_len);
            assert!(!m_out_ptr.is_null());
            let bytes = std::slice::from_raw_parts(m_out_ptr, m_out_len as usize);
            let mp = serde_json::from_slice(bytes).unwrap();
            ac_dealloc_u8(m_out_ptr, m_out_len as usize);
            ac_dealloc_u8(m_buf, mask_json.len());
            mp
        };
        assert_eq!(m_parsed.kept_indices, vec![1]);
        assert_eq!(m_parsed.masked_speakers, vec![3]);
    }

    mod property_tests {
        use proptest::prelude::*;

        use super::*;

        proptest! {
            #![proptest_config(ProptestConfig::with_cases(64))]

            #[test]
            #[cfg_attr(miri, ignore)]
            fn fft_power_always_finite_and_positive(
                samples in prop::collection::vec(-1e4f64..1e4f64, FFT_N)
            ) {
                let mut arr = [0.0f64; FFT_N];
                arr.copy_from_slice(&samples);
                let pow = fft512_power(&arr);
                for &p in &pow {
                    prop_assert!(p.is_finite() && p > 0.0);
                }
            }

            #[test]
            #[cfg_attr(miri, ignore)]
            fn mask_dai_turns_preserves_safety_invariants(
                turn_specs in prop::collection::vec((-1i32..8, 0.0f64..1000.0, 0.1f64..120.0), 0..20),
                span_specs in prop::collection::vec((0.0f64..1000.0, 1.0f64..150.0), 0..6),
                duration in 0.0f64..1500.0,
            ) {
                let turns: Vec<TurnTiming> = turn_specs
                    .into_iter()
                    .map(|(spk, st, dt)| TurnTiming { speaker: spk, start: st, end: st + dt })
                    .collect();
                let dai_spans: Vec<SpanRange> = span_specs
                    .into_iter()
                    .map(|(st, dt)| SpanRange { start: st, end: st + dt })
                    .collect();
                let n = turns.len();
                let tot_dur: f64 = turns.iter().map(|t| (t.end - t.start).max(1e-6)).sum();

                let res = mask_dai_turns(&MaskRequest { turns: turns.clone(), dai_spans, duration });

                prop_assert_eq!(res.kept_indices.len() + res.masked_turn_count, n);
                for w in res.kept_indices.windows(2) {
                    prop_assert!(w[0] < w[1]);
                }
                for &idx in &res.kept_indices {
                    prop_assert!(idx < n);
                }
                for w in res.masked_speakers.windows(2) {
                    prop_assert!(w[0] < w[1]);
                }
                if res.masked_turn_count > 0 {
                    let kept_dur: f64 = res.kept_indices.iter().map(|&i| (turns[i].end - turns[i].start).max(1e-6)).sum();
                    prop_assert!(!res.kept_indices.is_empty());
                    prop_assert!(kept_dur / tot_dur >= 0.4 - 1e-9);
                }
            }

            #[test]
            #[cfg_attr(miri, ignore)]
            fn smooth_spans_always_ordered_and_bounded(
                probs in prop::collection::vec(0.0f32..=1.0f32, 0..25),
                thresh in 0.0f64..=1.0f64,
                min_dur in 0.0f64..30.0f64,
                merge_gap in 0.0f64..20.0f64,
                bridge_gap in 0.0f64..50.0f64,
            ) {
                let mut t = 0.0;
                let beats: Vec<BeatInput> = (0..probs.len())
                    .map(|i| {
                        let st = t;
                        t += 15.0;
                        BeatInput { start: st, end: t, text: format!("beat {i}"), speaker_id: (i % 3) as i32 }
                    })
                    .collect();
                let spans = smooth_and_extract_spans(&probs, &beats, thresh, min_dur, merge_gap, bridge_gap);
                for sp in &spans {
                    prop_assert!(sp.start <= sp.end);
                    prop_assert!(sp.end - sp.start >= min_dur - 1e-9);
                    prop_assert!(sp.score.is_finite() && (0.0..=1.0).contains(&sp.score));
                    prop_assert!(!sp.beat_ids.is_empty());
                }
            }

            #[test]
            #[cfg_attr(miri, ignore)]
            fn classify_ads_outputs_finite_unit_probs(
                n_beats in 1usize..10,
                pcm_vals in prop::collection::vec(-1.0f32..=1.0f32, 0..2000),
            ) {
                let dim = 4usize;
                let beats: Vec<BeatInput> = (0..n_beats)
                    .map(|i| BeatInput {
                        start: (i as f64) * 10.0,
                        end: ((i + 1) as f64) * 10.0,
                        text: if i == 0 { "Sponsored by Example. Use promo code TEST.".into() } else { "Discussion.".into() },
                        speaker_id: (i % 2) as i32,
                    })
                    .collect();
                let emb = vec![0.5f32; n_beats * dim];
                let w = tiny_weights(dim);
                let req = ClassifyRequest {
                    beats,
                    dim,
                    duration: (n_beats as f64) * 10.0,
                    show_title: "Prop Show".into(),
                    sponsors: vec![SponsorInput { name: "Example".into() }],
                    weights: None,
                };
                let res = classify_ads(&req, &emb, &pcm_vals, &w);
                prop_assert_eq!(res.dai_probs.len(), n_beats);
                prop_assert_eq!(res.all_probs.len(), n_beats);
                for (&dp, &ap) in res.dai_probs.iter().zip(res.all_probs.iter()) {
                    prop_assert!(dp.is_finite() && (0.0..=1.0).contains(&dp));
                    prop_assert!(ap.is_finite() && (0.0..=1.0).contains(&ap));
                }
            }
        }
    }
}

#[cfg(kani)]
mod verification {
    use super::*;

    #[kani::proof]
    fn verify_percentile_sorted_bounds() {
        let a: f64 = kani::any();
        let b: f64 = kani::any();
        let c: f64 = kani::any();
        let p: f64 = kani::any();
        kani::assume(a.is_finite() && b.is_finite() && c.is_finite());
        kani::assume(a >= -1e6 && c <= 1e6 && a <= b && b <= c);

        let arr = [a, b, c];
        let val = percentile_sorted(&arr, p);
        assert!(val.is_finite());
        assert!(val >= a && val <= c);
    }

    #[kani::proof]
    fn verify_sample_index_in_bounds() {
        let time_sec: f64 = kani::any();
        let sr: usize = kani::any();
        let max_len: usize = kani::any();
        kani::assume(sr <= 192_000);
        kani::assume(max_len <= 1_000_000_000);

        let idx = sample_index(time_sec, sr, max_len);
        assert!(idx <= max_len);
        if !time_sec.is_finite() || time_sec <= 0.0 {
            assert!(idx == 0);
        }
    }

    #[kani::proof]
    fn verify_finite_or_never_returns_non_finite() {
        let x: f64 = kani::any();
        let fb: f64 = kani::any();
        kani::assume(fb.is_finite());
        let out = finite_or(x, fb);
        assert!(out.is_finite());
    }
}
