// Adapted for Podcast Transcriber from rjwittams/earshot (Apache-2.0). See LICENSE.
import { SAMPLE_RATE } from "./sample_rate.js";

const CHUNK_S = 35, OVERLAP_S = 5, ENERGY_WIN = 1600;
/** Split long audio at the quietest 0.1 s window in the last 5 s of each 35 s chunk (as transformers does). */
export function splitAudio(audio) {
    const size = CHUNK_S * SAMPLE_RATE, ctx = OVERLAP_S * SAMPLE_RATE;
    if (audio.length <= (CHUNK_S - OVERLAP_S) * SAMPLE_RATE)
        return [{ start: 0, audio }];
    const chunks = [];
    let idx = 0;
    while (idx < audio.length) {
        if (idx + size >= audio.length) {
            chunks.push([idx, audio.length]);
            break;
        }
        const s = Math.max(idx, idx + size - ctx), e = Math.min(idx + size, audio.length);
        let split = Math.floor((s + e) / 2);
        if (e - s > ENERGY_WIN) {
            let best = Infinity;
            for (let i = s; i < e - ENERGY_WIN; i += ENERGY_WIN) {
                let en = 0;
                for (let j = i; j < i + ENERGY_WIN; j++)
                    en += audio[j] * audio[j];
                if (en < best) {
                    best = en;
                    split = i;
                }
            }
        }
        split = Math.max(idx + 1, Math.min(split, audio.length));
        chunks.push([idx, split]);
        idx = split;
    }
    return chunks.map(([a, b]) => ({ start: a, audio: audio.subarray(a, b) }));
}

// The last cut needs the whole 35-second search window. Leave the tail
// and any incomplete decoder group for the next, longer input.
export function previewChunks(chunks, processed, slots) {
    const first = processed ? 0 : 1;
    const available = chunks.length - 1 - processed;
    if (available <= 0) return [];
    const count = first + Math.floor((available - first) / slots) * slots;
    return chunks.slice(processed, processed + count);
}
