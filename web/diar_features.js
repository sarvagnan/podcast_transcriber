import { logMel, SAMPLE_RATE } from "./asr/features.js";

export const HOP_SAMPLES = SAMPLE_RATE / 100;

// Speaker features are unnormalized. Two extra 10 ms frames on either side
// cover the centered 400-sample FFT window and one pre-emphasis sample.
export function logMelWindow(audio, filters, startFrame, endFrame) {
    const from = Math.max(0, startFrame - 2);
    const samples = audio.subarray(from * HOP_SAMPLES, (endFrame + 2) * HOP_SAMPLES);
    const { data } = logMel(samples, filters, { normalize: false });
    return data.subarray((startFrame - from) * 128, (endFrame - from) * 128);
}

// Reads advance in speaker-step order. Keep the tail of the previous block
// for overlapping steps and fill only whole model blocks (except the last).
// The returned view is valid until the next read.
export function embeddingWindow(count, width, block, span, fill) {
    const data = new Float32Array(Math.min(count, block + span) * width);
    let base = 0, loaded = 0;
    return async (start, end) => {
        if (end > loaded) {
            data.copyWithin(0, (start - base) * width, (loaded - base) * width);
            base = start;
            while (loaded < end) {
                const next = Math.min(count, loaded + block);
                await fill(loaded, data.subarray((loaded - base) * width, (next - base) * width));
                loaded = next;
            }
        }
        return data.subarray((start - base) * width, (end - base) * width);
    };
}
