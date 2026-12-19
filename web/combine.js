// Pure-JS port of pipeline/combine.py: align ASR words to Nemotron-3 10 ms frame probabilities
// and smooth stray 1–2 word speaker flickers inside sentences.

import { wordsText } from "./transcript.js";

const NUM_SPEAKERS = 8;
const FRAME_SEC = 0.01;
const MAX_GAP = 2;
const MIN_LEAD = 0.8;
export const UNKNOWN = -1;

// Match pipeline/speaker_recovery.py. A pause alone cannot trigger a retry.
export function speakerStalls(words, { probs, frames }) {
    const regions = [];
    let start = 0;
    for (let i = 1; i <= frames; i++) {
        let changed = i === frames;
        const off = i * NUM_SPEAKERS;
        for (let j = off; !changed && j < off + NUM_SPEAKERS; j++) {
            changed = probs[j] !== probs[j - NUM_SPEAKERS];
        }
        if (!changed) continue;
        if ((i - start) * FRAME_SEC >= 10 &&
                Math.max(...probs.subarray(start * NUM_SPEAKERS, (start + 1) * NUM_SPEAKERS)) < 0.3) {
            const a = start * FRAME_SEC, b = i * FRAME_SEC;
            let count = 0;
            for (const w of words) {
                if (w.start >= a && w.start < b && ++count >= 3) {
                    regions.push([a, b]);
                    break;
                }
            }
        }
        start = i;
    }
    return regions;
}

export function validRecovery(words, original, fresh, regions) {
    return fresh.frames === original.frames && fresh.probs.length === original.probs.length &&
        fresh.probs.every(Number.isFinite) && !speakerStalls(words, fresh).length &&
        regions.every(([a, b]) => fresh.probs.subarray(Math.round(a / FRAME_SEC) * NUM_SPEAKERS,
            Math.round(b / FRAME_SEC) * NUM_SPEAKERS).some(p => p >= 0.3));
}

function assignWordSpeaker(word, probs, numFrames, minProb = 0.3) {
    let i0 = Math.max(0, Math.floor(word.start / FRAME_SEC));
    let i1 = Math.min(numFrames, Math.ceil(word.end / FRAME_SEC));
    if (i1 <= i0) i1 = Math.min(numFrames, i0 + 1);
    if (i0 >= numFrames) return { speaker: null, prob: 0 };

    const sums = new Float64Array(NUM_SPEAKERS);
    const count = i1 - i0;
    for (let f = i0; f < i1; f++) {
        const off = f * NUM_SPEAKERS;
        for (let sp = 0; sp < NUM_SPEAKERS; sp++) sums[sp] += probs[off + sp];
    }
    let bestSp = 0;
    let bestMean = sums[0] / count;
    for (let sp = 1; sp < NUM_SPEAKERS; sp++) {
        const m = sums[sp] / count;
        if (m > bestMean) {
            bestMean = m;
            bestSp = sp;
        }
    }
    if (!Number.isFinite(bestMean) || bestMean < minProb) return { speaker: null, prob: bestMean };
    let second = 0;
    for (let sp = 0; sp < NUM_SPEAKERS; sp++) {
        if (sp !== bestSp) second = Math.max(second, sums[sp] / count);
    }
    return { speaker: bestSp, prob: bestMean, lead: bestMean - second };
}

function endsSentence(text) {
    const t = text.replace(/["'”’)\]]+$/, "");
    return /[.!?。！？؟]$/.test(t);
}

export function combineTranscript(words, diarResult, { minProb = 0.3, maxFlipRun = 2 } = {}) {
    const { probs, frames } = diarResult;
    const assigned = [];
    const leads = [];
    const unresolved = diarResult.unresolved ?? speakerStalls(words, diarResult);
    let lastSpeaker = UNKNOWN, lastEnd = -Infinity;
    let lowConfCount = 0;

    for (const w of words) {
        const { speaker, prob, lead = 0 } = assignWordSpeaker(w, probs, frames, minProb);
        let sp = speaker;
        leads.push(lead);
        if (unresolved.some(([a, b]) => w.start >= a && w.start < b)) {
            lowConfCount++;
            sp = lastSpeaker = UNKNOWN;
            lastEnd = -Infinity;
        } else if (sp === null) {
            lowConfCount++;
            sp = w.end <= lastEnd + MAX_GAP ? lastSpeaker : UNKNOWN;
        } else {
            lastSpeaker = sp;
            lastEnd = w.end;
        }
        assigned.push({ ...w, speaker: sp, speakerProb: Math.round(prob * 1000) / 1000 });
    }

    // Sentence-level smoothing for short 1–2 word flickers (matches pipeline/combine.py)
    let smoothed = 0;
    let sentStart = 0;
    for (let i = 0; i < assigned.length; i++) {
        if (!endsSentence(assigned[i].text) && i < assigned.length - 1) continue;
        const sent = assigned.slice(sentStart, i + 1);
        const counts = new Map();
        for (const w of sent) if (w.speaker !== UNKNOWN) counts.set(w.speaker, (counts.get(w.speaker) || 0) + 1);
        let maj = sent[0].speaker, majCnt = 0;
        for (const [sp, c] of counts) {
            if (c > majCnt) { maj = sp; majCnt = c; }
        }
        if (majCnt / sent.length >= 0.65) {
            // Reassign contiguous runs of length <= maxFlipRun that differ from sentence majority
            let r = 0;
            while (r < sent.length) {
                if (sent[r].speaker === UNKNOWN || sent[r].speaker === maj) { r++; continue; }
                let e = r + 1;
                while (e < sent.length && sent[e].speaker === sent[r].speaker) e++;
                if (e - r <= maxFlipRun && !leads.slice(sentStart + r, sentStart + e).some(v => v >= MIN_LEAD)) {
                    for (let k = r; k < e; k++) {
                        sent[k].speaker = maj;
                        smoothed++;
                    }
                }
                r = e;
            }
        }
        sentStart = i + 1;
    }

    // Merge consecutive words with the same speaker into turns
    const turns = [];
    for (const w of assigned) {
        const prev = turns[turns.length - 1];
        if (prev && prev.speaker === w.speaker && (w.start - prev.end) < 2.5) {
            prev.end = w.end;
            prev.words.push(w);
        } else {
            turns.push({
                speaker: w.speaker,
                start: w.start,
                end: w.end,
                words: [w],
            });
        }
    }
    for (const t of turns) {
        t.text = wordsText(t.words);
    }

    return { turns, wordCount: assigned.length, lowConfCount, smoothed };
}
