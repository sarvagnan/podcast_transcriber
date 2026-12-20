// Thin ES module wrapper around the shared Rust/WASM speaker evidence selector
// (source: podcast_core/src/speakers.rs).

import { callJson } from "./core_wasm.js";

export function uniqueCreditedFirsts(candidates = []) {
    const res = callJson("pc_unique_credited_firsts_json", {
        candidates: (candidates || []).map((p) => ({
            name: String(p?.name || ""),
            role: String(p?.role || "host"),
        })),
    });
    return res?.firsts || [];
}

export function speakerEvidence(turns, candidates = []) {
    const res = callJson("pc_speaker_evidence_json", {
        turns: (turns || []).map((t) => ({
            speaker: Number.isFinite(Number(t?.speaker)) ? Number(t.speaker) : -1,
            text: String(t?.text || ""),
        })),
        candidates: (candidates || []).map((p) => ({
            name: String(p?.name || ""),
            role: String(p?.role || "host"),
        })),
    });
    const picks = new Map();
    for (const p of res?.picks || []) {
        picks.set(p.turn, p.utf16_offset);
    }
    return picks;
}
