// Adapted for Podcast Transcriber from rjwittams/earshot (Apache-2.0). See LICENSE.
// Log-mel features matching transformers' CohereAsrFeatureExtractor (without dither).
// Input: 16 kHz mono Float32Array. Output: { data: Float32Array(frames * 128), frames }.
export { SAMPLE_RATE } from "./sample_rate.js";
const N_FFT = 512;
const WIN = 400;
const HOP = 160;
const N_MELS = 128;
const N_BINS = N_FFT / 2 + 1;
const PREEMPH = 0.97;
const LOG_GUARD = 2 ** -24;
const EPS = 1e-5;
// Symmetric Hann window (torch periodic=False), centred inside the n_fft frame.
const window = new Float32Array(N_FFT);
{
    const off = (N_FFT - WIN) / 2;
    for (let i = 0; i < WIN; i++)
        window[off + i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (WIN - 1));
}
// A 512-point real FFT done as a 256-point complex FFT of the even/odd samples plus one untangling pass.
const M = N_FFT / 2;
const LOG2M = Math.log2(M);
const rev = new Uint16Array(M);
for (let i = 0; i < M; i++) {
    let r = 0;
    for (let b = 0; b < LOG2M; b++)
        r |= ((i >> b) & 1) << (LOG2M - 1 - b);
    rev[i] = r;
}
const cosM = new Float64Array(M / 2), sinM = new Float64Array(M / 2); // twiddles of the 256-point FFT
for (let i = 0; i < M / 2; i++) {
    cosM[i] = Math.cos((2 * Math.PI * i) / M);
    sinM[i] = -Math.sin((2 * Math.PI * i) / M);
}
const cosN = new Float64Array(M + 1), sinN = new Float64Array(M + 1); // e^{-2πik/512} for the untangling
for (let k = 0; k <= M; k++) {
    cosN[k] = Math.cos((2 * Math.PI * k) / N_FFT);
    sinN[k] = -Math.sin((2 * Math.PI * k) / N_FFT);
}
function fftM(re, im) {
    for (let i = 0; i < M; i++) {
        const j = rev[i];
        if (j > i) {
            let t = re[i];
            re[i] = re[j];
            re[j] = t;
            t = im[i];
            im[i] = im[j];
            im[j] = t;
        }
    }
    for (let size = 2; size <= M; size <<= 1) {
        const half = size >> 1;
        const step = M / size;
        for (let start = 0; start < M; start += size) {
            for (let k = 0, t = 0; k < half; k++, t += step) {
                const c = cosM[t], s = sinM[t];
                const a = start + k, b = a + half;
                const tr = re[b] * c - im[b] * s;
                const ti = re[b] * s + im[b] * c;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
    }
}
/** |X[k]|^2 for k = 0..256 of the 512-point real signal frame[] */
function powerSpectrum(frame, re, im, power) {
    for (let n = 0; n < M; n++) {
        re[n] = frame[2 * n];
        im[n] = frame[2 * n + 1];
    }
    fftM(re, im);
    for (let k = 0; k <= M; k++) {
        const a = k % M, b = (M - k) % M; // Z[k] and Z[M-k]
        const ar = re[a], ai = im[a], br = re[b], bi = im[b];
        const er = (ar + br) / 2, ei = (ai - bi) / 2; // even part
        const or = (ai + bi) / 2, oi = (br - ar) / 2; // odd part
        const c = cosN[k], s = sinN[k];
        const xr = er + c * or - s * oi;
        const xi = ei + c * oi + s * or;
        power[k] = xr * xr + xi * xi;
    }
}
const sparseCache = new WeakMap();
function sparseMel(melFilters) {
    let sp = sparseCache.get(melFilters);
    if (sp)
        return sp;
    sp = [];
    for (let m = 0; m < N_MELS; m++) {
        const row = melFilters.subarray(m * N_BINS, (m + 1) * N_BINS);
        let lo = 0, hi = N_BINS;
        while (lo < N_BINS && row[lo] === 0)
            lo++;
        while (hi > lo && row[hi - 1] === 0)
            hi--;
        sp.push({ lo, w: Float64Array.from(row.subarray(lo, hi)) });
    }
    sparseCache.set(melFilters, sp);
    return sp;
}
const WIN_OFF = (N_FFT - WIN) / 2;
/** melFilters: [128 * 257] row-major */
export function logMel(audio, melFilters, { normalize = true } = {}) {
    const T = audio.length;
    const frames = Math.floor(T / HOP); // valid frames (the last STFT frame is masked out upstream)
    if (frames < 2)
        throw new Error("audio too short");
    const mel = sparseMel(melFilters);
    // pre-emphasis
    const x = new Float32Array(T);
    x[0] = audio[0];
    for (let i = 1; i < T; i++)
        x[i] = audio[i] - PREEMPH * audio[i - 1];
    const out = new Float32Array(frames * N_MELS);
    const frame = new Float64Array(N_FFT); // zeros outside the 400-sample window stay zero
    const re = new Float64Array(M), im = new Float64Array(M);
    const power = new Float64Array(N_BINS);
    for (let f = 0; f < frames; f++) {
        const start = f * HOP - N_FFT / 2 + WIN_OFF; // centre=True with zero padding
        if (start >= 0 && start + WIN <= T) {
            for (let k = 0; k < WIN; k++)
                frame[WIN_OFF + k] = x[start + k] * window[WIN_OFF + k];
        }
        else {
            for (let k = 0; k < WIN; k++) {
                const idx = start + k;
                frame[WIN_OFF + k] = idx >= 0 && idx < T ? x[idx] * window[WIN_OFF + k] : 0;
            }
        }
        powerSpectrum(frame, re, im, power);
        const o = f * N_MELS;
        for (let m = 0; m < N_MELS; m++) {
            const { lo, w } = mel[m];
            let s = 0;
            for (let j = 0; j < w.length; j++)
                s += w[j] * power[lo + j];
            out[o + m] = Math.log(s + LOG_GUARD);
        }
    }
    if (!normalize)
        return { data: out, frames };
    // per-mel-bin normalisation over time (unbiased std)
    const mean = new Float64Array(N_MELS), sq = new Float64Array(N_MELS);
    for (let f = 0; f < frames; f++)
        for (let m = 0; m < N_MELS; m++)
            mean[m] += out[f * N_MELS + m];
    for (let m = 0; m < N_MELS; m++)
        mean[m] /= frames;
    for (let f = 0; f < frames; f++)
        for (let m = 0; m < N_MELS; m++) {
            const d = out[f * N_MELS + m] - mean[m];
            sq[m] += d * d;
        }
    const inv = new Float64Array(N_MELS);
    for (let m = 0; m < N_MELS; m++)
        inv[m] = 1 / (Math.sqrt(sq[m] / (frames - 1)) + EPS);
    for (let f = 0; f < frames; f++)
        for (let m = 0; m < N_MELS; m++)
            out[f * N_MELS + m] = (out[f * N_MELS + m] - mean[m]) * inv[m];
    return { data: out, frames };
}
