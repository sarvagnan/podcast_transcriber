// Thin ES module wrapper around the shared Rust/WASM word-to-speaker aligner,
// sentence flicker smoother, and frozen-diarizer stall detector (podcast_core/src/combine.rs).

import { callJsonF32 } from "./core_wasm.js";

const NUM_SPEAKERS = 8;
const FRAME_SEC = 0.01;
export const UNKNOWN = -1;

// Either speech task can lead. Only send complete transcription chunks covered
// by committed speaker scores. Throttle the repeated full-prefix joins.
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

export function combineTranscript(words, diarResult, { minProb = 0.3, maxFlipRun = 2 } = {}) {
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
        ...(diarResult.unresolved !== undefined ? { unresolved: diarResult.unresolved } : {}),
    };
    const res = callJsonF32("pc_combine_transcript_json", payload, probs);
    return {
        turns: res?.turns || [],
        wordCount: res?.wordCount ?? 0,
        lowConfCount: res?.lowConfCount ?? 0,
        smoothed: res?.smoothed ?? 0,
    };
}
