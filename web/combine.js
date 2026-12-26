// Thin ES module wrapper around the shared Rust/WASM word-to-speaker aligner,
// sentence flicker smoother, and frozen-diarizer stall detector (podcast_core/src/combine.rs).

import { callJsonF32 } from "./core_wasm.js";

const NUM_SPEAKERS = 8;
const FRAME_SEC = 0.01;
export const UNKNOWN = -1;

// Either speech task can lead. Only send complete transcription chunks covered
// by committed speaker scores. Keep the first prompt and batch cadence fixed.
export function speechPrefix(onPrefix) {
    let segments = [], scores, next = 480;
    function advance() {
        if (!scores || scores.frames * FRAME_SEC < next) return;
        const end = segments.findLastIndex(s => s.end <= scores.frames * FRAME_SEC);
        if (end < 0 || segments[end].end < next) return;
        const seconds = segments[end].end;
        next = seconds + 90;
        onPrefix(segments.slice(0, end + 1), seconds, scores);
    }
    return {
        transcript(items) { segments = items; advance(); },
        speakers(result) { scores = result; advance(); },
    };
}

export function speakerStalls(words, { probs, frames }) {
    if (!probs?.length || !frames) return [];
    const res = callJsonF32(
        "pc_speaker_stalls_json",
        {
            word_starts: (words || []).map((w) => Number(w.start || 0)),
            frames: Number(frames),
            num_speakers: NUM_SPEAKERS,
            frame_sec: FRAME_SEC,
            min_prob: 0.3,
        },
        probs,
    );
    return res?.regions || [];
}

export function validRecovery(words, original, fresh, regions) {
    if (!fresh?.probs?.length || !original) return false;
    const res = callJsonF32(
        "pc_valid_recovery_json",
        {
            word_starts: (words || []).map((w) => Number(w.start || 0)),
            orig_frames: Number(original.frames || 0),
            fresh_frames: Number(fresh.frames || 0),
            regions: regions || [],
            num_speakers: NUM_SPEAKERS,
            frame_sec: FRAME_SEC,
            min_prob: 0.3,
        },
        fresh.probs,
    );
    return !!res?.valid;
}

function align(words, diarResult, { minProb = 0.3, maxFlipRun = 2 } = {}, window) {
    const { probs, frames } = diarResult;
    const payload = {
        words: (words || []).map((w) => ({
            ...w,
            text: String(w.text ?? ""),
            start: Number(w.start || 0),
            end: Number(w.end || 0),
        })),
        frames: Number(frames || 0),
        num_speakers: NUM_SPEAKERS,
        frame_sec: FRAME_SEC,
        min_prob: minProb,
        max_flip_run: maxFlipRun,
        smoothing: "confidence",
        min_majority: 0.65,
        max_turn_gap: 2.5,
        strip_closing_quotes: true,
        legacy: false,
        window,
        ...(diarResult.unresolved !== undefined ? { unresolved: diarResult.unresolved } : {}),
    };
    return callJsonF32("pc_combine_transcript_json", payload, probs);
}

export function combineTranscript(words, diarResult, options) {
    const res = align(words, diarResult, options);
    return {
        turns: res?.turns || [],
        wordCount: res?.wordCount ?? 0,
        lowConfCount: res?.lowConfCount ?? 0,
        smoothed: res?.smoothed ?? 0,
    };
}

// Committed score frames and published ASR chunks are immutable. Keep closed
// turns, but recompute the open turn and its alignment context on each update.
// The final join (including any speaker recovery) always uses combineTranscript.
export function prefixTranscript() {
    let previous = [], closed = [], tail = [], skip = 0, priorBuffer;
    return (segments, { probs, frames }) => {
        // Shared scores arrive in new wrappers over the same committed data.
        // A replacement non-streaming result or inserted ASR chunk invalidates the cache.
        if ((priorBuffer instanceof ArrayBuffer && priorBuffer !== probs.buffer) ||
            previous.some((s, i) => s !== segments[i])) {
            previous = [];
            closed = [];
            tail = [];
            skip = 0;
        }
        const words = tail.concat(segments.slice(previous.length).flatMap(s => s.words || []));
        // Include a guard frame for decimal timestamp parsing and point words.
        let first = frames, last = 0;
        for (const w of words) {
            const start = Number(w.start || 0);
            first = Math.min(first, Math.floor(start / FRAME_SEC) - 1);
            last = Math.max(last, Math.ceil(Math.max(start, w.end || 0) / FRAME_SEC) + 2);
        }
        first = Math.max(0, first);
        last = Math.min(frames, Math.max(first, last));
        const result = align(words, {
            probs: probs.subarray(first * NUM_SPEAKERS, last * NUM_SPEAKERS),
            frames: last - first, unresolved: [],
        }, {}, { frame_offset: first, skip_words: skip });
        if (!result?.resume) throw new Error("Prefix alignment unavailable");
        const { keep_turns, from_word, skip_words } = result.resume;
        const unchanged = closed.length;
        const turns = closed.concat(result.turns);
        closed = turns.slice(0, unchanged + keep_turns);
        tail = words.slice(from_word);
        skip = skip_words;
        previous = segments.slice();
        priorBuffer = probs.buffer;
        return { turns, unchanged };
    };
}
