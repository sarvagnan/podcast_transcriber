// Pure-JS port of pipeline/combine.py: align ASR words to Nemotron-3 10 ms frame probabilities
// and smooth stray 1–2 word speaker flickers inside sentences.

const NUM_SPEAKERS = 8;
const FRAME_SEC = 0.01;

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
    if (bestMean < minProb) return { speaker: null, prob: bestMean };
    return { speaker: bestSp, prob: bestMean };
}

function endsSentence(text) {
    const t = text.replace(/["'”’)\]]+$/, "");
    return /[.!?]$/.test(t);
}

export function combineTranscript(words, diarResult, { minProb = 0.3, maxFlipRun = 2 } = {}) {
    const { probs, frames } = diarResult;
    const assigned = [];
    let lastSpeaker = 0;
    let lowConfCount = 0;

    for (const w of words) {
        const { speaker, prob } = assignWordSpeaker(w, probs, frames, minProb);
        let sp = speaker;
        if (sp === null) {
            lowConfCount++;
            sp = lastSpeaker;
        } else {
            lastSpeaker = sp;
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
        for (const w of sent) counts.set(w.speaker, (counts.get(w.speaker) || 0) + 1);
        let maj = sent[0].speaker, majCnt = 0;
        for (const [sp, c] of counts) {
            if (c > majCnt) { maj = sp; majCnt = c; }
        }
        if (majCnt / sent.length >= 0.65) {
            // Reassign contiguous runs of length <= maxFlipRun that differ from sentence majority
            let r = 0;
            while (r < sent.length) {
                if (sent[r].speaker === maj) { r++; continue; }
                let e = r + 1;
                while (e < sent.length && sent[e].speaker === sent[r].speaker) e++;
                if (e - r <= maxFlipRun) {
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
        t.text = t.words.map((w) => w.text).join(" ");
    }

    return { turns, wordCount: assigned.length, lowConfCount, smoothed };
}
