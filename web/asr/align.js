// Adapted for Podcast Transcriber from rjwittams/earshot (Apache-2.0). See LICENSE.
// Word timestamps, ported from transformers' CohereAsrV2Processor.align_word_timestamps:
// CTC forced alignment of each word's labels on the word timestamp head (80 ms frames), then a dynamic
// program that refines every word's start/end to 10 ms frames with the word boundary head.
const SUBSAMPLING = 8;
const HOP_S = 0.01;
const WINDOW = 48; // processor_config: word_boundary_window_frames
const PENALTY = 0.05; // word_boundary_penalty
const MIN_DURATION = 6; // word_boundary_min_duration_frames
const NO_SPACE_LANGS = new Set(["ja", "zh"]);
export class CtcTokenizer {
    vocab;
    ranks;
    blank;
    cache;
    constructor({ vocab, merges, blank }) {
        this.vocab = new Map(Object.entries(vocab));
        this.ranks = new Map(merges.map((m, i) => [m, i]));
        this.blank = blank;
        this.cache = new Map();
    }
    static async load(url, signal) {
        return new CtcTokenizer((await (await fetch(url, { signal })).json()));
    }
    /** The alignment tokenizer's normalizer, after NFKC + casefold as the processor applies them. */
    static normalize(word) {
        let s = word.normalize("NFKC").toLowerCase().replace(/ß/g, "ss").replace(/ς/g, "σ");
        s = s.replace(/[\s\x1C-\x1F]+/g, " ");
        s = s.replace(/(?<=[\p{Nd}\p{No}])٫(?=[\p{Nd}\p{No}])/gu, ".");
        s = s.replace(/[\p{C}\p{P}\p{S}]/gu, (c) => (c === "." ? c : ""));
        s = s.replace(/\.(?![\p{Nd}\p{No}])|(?<![\p{Nd}\p{No}])\./gu, "");
        s = s.trim();
        return ("▁" + s).replace(/ /g, "▁");
    }
    bpe(text) {
        let parts = [...text];
        for (;;) {
            let best = Infinity, at = -1;
            for (let i = 0; i < parts.length - 1; i++) {
                const r = this.ranks.get(parts[i] + " " + parts[i + 1]);
                if (r !== undefined && r < best) {
                    best = r;
                    at = i;
                }
            }
            if (at < 0)
                return parts;
            const a = parts[at], b = parts[at + 1];
            const merged = [];
            for (let i = 0; i < parts.length; i++) {
                if (i < parts.length - 1 && parts[i] === a && parts[i + 1] === b) {
                    merged.push(a + b);
                    i++;
                }
                else
                    merged.push(parts[i]);
            }
            parts = merged;
        }
    }
    /** CTC labels of one word, without the blank ("▁"). */
    labels(word) {
        const key = word;
        const hit = this.cache.get(key);
        if (hit)
            return hit;
        const ids = [];
        for (const piece of this.bpe(CtcTokenizer.normalize(word))) {
            const id = this.vocab.get(piece);
            if (id !== undefined)
                ids.push(id);
            else
                for (const byte of new TextEncoder().encode(piece)) {
                    const b = this.vocab.get(`<0x${byte.toString(16).toUpperCase().padStart(2, "0")}>`);
                    if (b !== undefined)
                        ids.push(b);
                }
        }
        const out = ids.filter((i) => i !== this.blank);
        this.cache.set(key, out);
        return out;
    }
}
// ---------------------------------------------------------------- words to time
const isCJChar = (cp) => (cp >= 0x4e00 && cp <= 0x9fff) || (cp >= 0x3400 && cp <= 0x4dbf) || (cp >= 0x20000 && cp <= 0x2a6df) ||
    (cp >= 0x2a700 && cp <= 0x2ceaf) || (cp >= 0xf900 && cp <= 0xfaff) || (cp >= 0x2f800 && cp <= 0x2fa1f) ||
    (cp >= 0x3040 && cp <= 0x30ff) || (cp >= 0x31f0 && cp <= 0x31ff) || (cp >= 0xff66 && cp <= 0xff9f);
export function isChineseOrJapanese(text) {
    const letters = [...text].filter((c) => /\p{L}/u.test(c));
    return 2 * letters.filter((c) => isCJChar(c.codePointAt(0))).length > letters.length;
}
export function usesTokenTiming(text, language) {
    return language ? NO_SPACE_LANGS.has(language) : isChineseOrJapanese(text);
}
/**
 * The words to time. Spaced languages: original words (only CTC labels are normalized). Chinese and Japanese:
 * the generated tokens, as the processor times them token by token (byte-fallback tokens are grouped
 * until they form whole characters).
 */
export function splitWords(text, tokens, tokenizer, noSpace, { groupBytes = true } = {}) {
    if (!noSpace)
        return text.split(/\s+/).filter(Boolean);
    const words = [];
    let bytes = [];
    for (const t of tokens) {
        if (tokenizer.special.has(t))
            continue;
        const piece = tokenizer.vocab[t];
        const m = /^<0x([0-9A-Fa-f]{2})>$/.exec(piece);
        if (m && !groupBytes) {
            words.push("\uFFFD");
            continue;
        } // transformers: each byte token is its own (untimed) word
        if (m) {
            bytes.push(parseInt(m[1], 16));
            try {
                words.push(new TextDecoder("utf-8", { fatal: true }).decode(new Uint8Array(bytes)));
                bytes = [];
            }
            catch { /* incomplete character: wait for more bytes */ }
            continue;
        }
        bytes = [];
        words.push(piece.replaceAll("▁", " ").replace(/^ /, ""));
    }
    return words;
}
// ---------------------------------------------------------------- CTC forced alignment (Viterbi)
/**
 * logp: Float32Array [T * (L + 1)] row-major, column L is the blank. Returns the frame spans [start, end) of
 * each label, or null if the labels can't fit.
 */
export function forcedAlign(logp, T, L) {
    const C = L + 1, blank = L;
    const S = 2 * L + 1;
    const tok = (s) => (s % 2 === 0 ? blank : (s - 1) >> 1);
    const NEG = -Infinity;
    let alpha = new Float64Array(S).fill(NEG);
    const back = new Uint8Array(T * S);
    alpha[0] = logp[blank];
    if (S > 1)
        alpha[1] = logp[0];
    for (let t = 1; t < T; t++) {
        const next = new Float64Array(S).fill(NEG);
        // states that can still reach the end in the remaining frames, as torchaudio limits them
        const remaining = T - t;
        const start = Math.max(0, S - 2 * remaining);
        const end = Math.min(S, 2 * t + 2);
        for (let s = start; s < end; s++) {
            const x0 = alpha[s];
            const x1 = s > 0 ? alpha[s - 1] : NEG;
            const k = tok(s);
            const x2 = s > 1 && k !== blank && k !== tok(s - 2) ? alpha[s - 2] : NEG;
            let best = x0, ptr = 0;
            if (x1 > best) {
                best = x1;
                ptr = 1;
            }
            if (x2 > best) {
                best = x2;
                ptr = 2;
            }
            if (best === NEG)
                continue;
            next[s] = best + logp[t * C + k];
            back[t * S + s] = ptr;
        }
        alpha = next;
    }
    let s = S > 1 && alpha[S - 2] > alpha[S - 1] ? S - 2 : S - 1;
    if (alpha[s] === NEG)
        return null;
    const path = new Int32Array(T);
    for (let t = T - 1; t >= 0; t--) {
        path[t] = tok(s);
        if (t > 0)
            s -= back[t * S + s];
    }
    // merge consecutive frames of the same label (torchaudio merge_tokens)
    const spans = [];
    let t = 0;
    while (t < T) {
        if (path[t] === blank) {
            t++;
            continue;
        }
        let e = t + 1;
        while (e < T && path[e] === path[t])
            e++;
        spans.push([t, e]);
        t = e;
    }
    return spans.length === L ? spans : null;
}
// ---------------------------------------------------------------- word boundary placement
export function placeWordBoundaries(startScores, endScores, anchors, window = WINDOW, penalty = PENALTY, minDuration = MIN_DURATION) {
    if (!anchors.length)
        return [];
    const N = startScores.length;
    const UNR = -1e18;
    // prevBest and prevBestIdx are read only once prevValues is set
    let prevStart = 0, prevValues = null, prevBest = new Float64Array(0), prevBestIdx = new Int32Array(0);
    const backs = [];
    for (let b = 0; b < 2 * anchors.length; b++) {
        const anchor = anchors[b >> 1][b & 1];
        const low = Math.max(0, Math.floor(anchor - window));
        const high = Math.min(N - 1, Math.ceil(anchor + window));
        if (low > high)
            return null;
        const n = high - low + 1;
        const src = b % 2 === 0 ? startScores : endScores;
        const values = new Float64Array(n);
        const bp = new Int32Array(n);
        for (let i = 0; i < n; i++) {
            const score = src[low + i] - penalty * Math.abs(low + i - anchor);
            if (!prevValues) {
                values[i] = score;
                continue;
            }
            const gap = b % 2 === 1 ? minDuration : 0;
            let latest = Math.min(low + i - gap, prevStart + prevValues.length - 1) - prevStart;
            const reachable = latest >= 0;
            latest = Math.max(latest, 0);
            const best = reachable ? prevBest[latest] : UNR;
            values[i] = best > UNR / 2 ? score + best : UNR;
            bp[i] = reachable ? prevBestIdx[latest] : 0;
        }
        backs.push(prevValues ? [prevStart, bp] : null);
        let mx = -Infinity;
        for (const v of values)
            mx = Math.max(mx, v);
        if (mx < UNR / 2)
            return null;
        prevStart = low;
        prevValues = values;
        prevBest = new Float64Array(n);
        prevBestIdx = new Int32Array(n);
        let run = -Infinity, runIdx = 0;
        for (let i = 0; i < n; i++) {
            if (values[i] > run)
                run = values[i];
            prevBest[i] = run;
            if (values[i] >= run)
                runIdx = Math.max(runIdx, i);
            prevBestIdx[i] = runIdx;
        }
    }
    if (!prevValues)
        return null; // unreachable: anchors is not empty
    let arg = 0;
    for (let i = 1; i < prevValues.length; i++)
        if (prevValues[i] > prevValues[arg])
            arg = i;
    let pos = prevStart + arg;
    const path = [pos];
    let windowStart = prevStart;
    for (let b = 2 * anchors.length - 1; b > 0; b--) {
        const [start, idx] = backs[b]; // only backs[0] is null
        pos = start + idx[pos - windowStart];
        windowStart = start;
        path.push(pos);
    }
    path.reverse();
    return anchors.map((_, w) => [path[2 * w], path[2 * w + 1]]);
}
/** Which words get which labels: [{ text, labels }] and the flat label list. */
export function alignmentTargets(text, tokens, language, tokenizer, ctcTokenizer, opts) {
    const noSpace = usesTokenTiming(text, language);
    const words = splitWords(text, tokens, tokenizer, noSpace, opts).map((w) => ({ text: w, labels: ctcTokenizer.labels(w) }));
    const labels = words.flatMap((w) => w.labels);
    let repeats = 0;
    for (let i = 1; i < labels.length; i++)
        if (labels[i] === labels[i - 1])
            repeats++;
    return { words, labels, repeats };
}
/** How many 80 ms frames the CTC head has for `frames` spectrogram frames. */
export const ctcFrames = (frames) => Math.ceil(frames / SUBSAMPLING);
/**
 * Times the words. ctc: Float32Array [S * (L + 1)]; boundary: Float32Array [frames * 2] (log-sigmoid start/end).
 * Returns { words: [{ text, start, end }], error }.
 */
export function timeWords({ words, labels, repeats }, ctc, S, boundary, frames) {
    if (!labels.length)
        return { words: [], error: null };
    const L = labels.length;
    const split = [1, 2].find((p) => S * p >= L + repeats);
    if (!split)
        return { words: [], error: `${S} frames are too few for ${L} CTC labels` };
    let logp = ctc, T = S;
    if (split > 1) {
        T = S * 2;
        logp = new Float32Array(T * (L + 1));
        for (let t = 0; t < S; t++) {
            const row = ctc.subarray(t * (L + 1), (t + 1) * (L + 1));
            logp.set(row, 2 * t * (L + 1));
            logp.set(row, (2 * t + 1) * (L + 1));
        }
    }
    const spans = forcedAlign(logp, T, L);
    if (!spans)
        return { words: [], error: "forced alignment failed" };
    const step = SUBSAMPLING / split;
    let k = 0;
    const wordSpans = [];
    for (const w of words) {
        const ws = spans.slice(k, k + w.labels.length);
        k += w.labels.length;
        if (ws.length)
            wordSpans.push({ text: w.text, start: ws[0][0] * step, end: ws[ws.length - 1][1] * step });
    }
    const ctcTimed = wordSpans.map((w) => ({ text: w.text, start: w.start * HOP_S, end: Math.min(w.end, frames) * HOP_S }));
    const starts = new Float64Array(frames + 1), ends = new Float64Array(frames + 1);
    for (let i = 0; i < frames; i++) {
        starts[i] = boundary[2 * i];
        ends[i] = boundary[2 * i + 1];
    }
    starts[frames] = starts[frames - 1];
    ends[frames] = ends[frames - 1];
    const placed = placeWordBoundaries(starts, ends, wordSpans.map((w) => [w.start, w.end]));
    if (!placed)
        return { words: ctcTimed, error: "infeasible word boundary placement; kept CTC times" };
    return { words: wordSpans.map((w, i) => ({ text: w.text, start: placed[i][0] * HOP_S, end: placed[i][1] * HOP_S })), error: null };
}

// Both outputs are owned by this call. Keep their tensors alive until
// both downloads settle, even if one fails.
export async function readAlignment({ ctc, boundary }) {
    try {
        if (ctc.location === "cpu" && boundary.location === "cpu")
            return [ctc.data, boundary.data];
        const results = await Promise.allSettled([ctc.getData(), boundary.getData()]);
        for (const result of results)
            if (result.status === "rejected") throw result.reason;
        return results.map(result => result.value);
    } finally {
        ctc.dispose();
        boundary.dispose();
    }
}
