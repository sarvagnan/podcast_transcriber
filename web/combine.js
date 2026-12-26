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

// Keep a snapshot of the ASR fields used for alignment, text and timing.
// A segment or its word list can be corrected without changing its identity.
function matchesChunk(snapshot, segment) {
    const words = segment?.words ?? [];
    if (snapshot.segment !== segment || snapshot.words.length !== words.length) return false;
    for (let i = 0; i < words.length; i++) {
        const a = snapshot.words[i], b = words[i];
        if (a.text !== b.text || a.before !== b.before || a.start !== b.start || a.end !== b.end) return false;
    }
    return true;
}

// Compare two adjacent Float32 probabilities at a time without converting or
// rounding them. NaN pairs conservatively invalidate. A misaligned view uses
// individual scores. Either way we check every channel, including weak leads.
function scoreView(probs) {
    if (probs.byteOffset % 8) return probs;
    return new Float64Array(probs.buffer, probs.byteOffset, Math.floor(probs.length / 2));
}

function matchesScores(blocks, current) {
    let i = 0;
    for (const saved of blocks) {
        if (i + saved.length > current.length) return false;
        for (let j = 0; j < saved.length; j += 4, i += 4) {
            if (saved[j] !== current[i] || saved[j + 1] !== current[i + 1] ||
                saved[j + 2] !== current[i + 2] || saved[j + 3] !== current[i + 3]) return false;
        }
    }
    return true;
}

// Keep closed turns, but recompute the open turn and its alignment context.
// The final join (including any speaker recovery) always uses combineTranscript.
export function prefixTranscript() {
    let previous = [], closed = [], tail = [], skip = 0, prior, legacy = false;
    let blocks = [], savedFrames = 0;
    return (segments, { probs, frames, scoreStream }) => {
        function fullJoin() {
            const words = segments.flatMap(s => s.words || []);
            const { turns } = combineTranscript(words, { probs, frames, unresolved: [] });
            return { turns, unchanged: 0 };
        }
        if (legacy) return fullJoin();
        // A stream ID survives structured cloning but cannot detect corrections
        // within a pass. Check the actual scores before reusing any closed turn.
        const source = scoreStream ?? probs.buffer;
        const current = scoreView(probs);
        if (prior && (prior.source !== source || prior.offset !== probs.byteOffset ||
            frames < prior.frames || previous.some((s, i) => !matchesChunk(s, segments[i])) ||
            !matchesScores(blocks, current))) {
            previous = [];
            closed = [];
            tail = [];
            skip = 0;
            blocks = [];
            savedFrames = 0;
        }
        const added = segments.slice(previous.length);
        const words = tail.concat(added.flatMap(s => s.words || []));
        // Include a guard frame for decimal timestamp parsing and point words.
        let first = frames, last = 0;
        for (const w of words) {
            const start = Number(w.start || 0);
            first = Math.min(first, Math.floor(start / FRAME_SEC) - 1);
            last = Math.max(last, Math.ceil(Math.max(start, w.end || 0) / FRAME_SEC) + 2);
        }
        first = Math.max(0, first);
        last = Math.min(frames, Math.max(first, last));
        // Copy the same scores we pass to the aligner. A later write to a
        // shared buffer must never become part of the saved reference data.
        const start = Math.min(first, savedFrames);
        const window = probs.subarray(start * NUM_SPEAKERS, last * NUM_SPEAKERS).slice();
        const result = align(words, {
            probs: window.subarray((first - start) * NUM_SPEAKERS),
            frames: last - first, unresolved: [],
        }, {}, { frame_offset: first, skip_words: skip });
        // A cached older WASM ignores window offsets. Discard its result
        // and keep preparing complete batches via the original full join.
        if (!result?.resume) {
            legacy = true;
            return fullJoin();
        }
        const { keep_turns, from_word, skip_words } = result.resume;
        const unchanged = closed.length;
        const turns = closed.concat(result.turns);
        closed = turns.slice(0, unchanged + keep_turns);
        // Snapshot each newly covered frame once, without copying the
        // diarizer's lookahead or reallocating the growing prefix.
        if (keep_turns && last > savedFrames) {
            const addedScores = start === savedFrames ? window : window.slice((savedFrames - start) * NUM_SPEAKERS);
            blocks.push(current === probs ? addedScores : scoreView(addedScores));
            savedFrames = last;
        }
        tail = words.slice(from_word);
        skip = skip_words;
        for (const segment of added) {
            const words = (segment.words ?? []).map(({ text, before, start, end }) => ({ text, before, start, end }));
            previous.push({ segment, words });
        }
        prior = { source, offset: probs.byteOffset, frames };
        return { turns, unchanged };
    };
}
