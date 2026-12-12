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
