// Thin ES module wrapper around the shared Rust/WASM speaker candidate extractor
// and evidence-ranked speaker name resolver (source: podcast_core/src/speakers.rs).

import { callJson } from "./core_wasm.js";

function normalizeContext(context) {
    const show = context?.show || {};
    const ep = context?.episode || {};
    return {
        show: {
            title: String(show.title || ""),
            author: String(show.author || ""),
            description: String(show.description || ""),
            people: (show.people || []).map((p) => ({
                name: String(p?.name || ""),
                role: String(p?.role || "host"),
            })),
        },
        episode: {
            title: String(ep.title || ""),
            author: String(ep.author || ""),
            description: String(ep.description || ""),
            show_notes: String(ep.show_notes || ""),
            people: (ep.people || []).map((p) => ({
                name: String(p?.name || ""),
                role: String(p?.role || "host"),
            })),
        },
    };
}

export function speakerCandidates(context) {
    const res = callJson("pc_speaker_candidates_json", {
        context: normalizeContext(context),
    });
    return res?.candidates || [];
}

export function resolveSpeakerName(entry, id, candidates, matchRole = true) {
    const res = callJson("pc_resolve_speaker_name_json", {
        entry: {
            id: Number(id),
            name: String(entry?.name || ""),
            role: String(entry?.role || "unknown"),
            ...(entry?.rssName != null ? { rssName: String(entry.rssName) } : {}),
        },
        id: Number(id),
        candidates: (candidates || []).map((p) => ({
            name: String(p?.name || ""),
            role: String(p?.role || "host"),
        })),
        match_role: !!matchRole,
    });
    return res?.name ?? `Speaker ${id}`;
}

export function resolveSpeakers(rows, people, turns, context = {}) {
    const res = callJson("pc_resolve_speakers_json", {
        rows: (rows || []).map((r) => ({
            id: Number(r.id),
            name: String(r?.name || ""),
            role: String(r?.role || "unknown"),
            ...(r?.rssName != null ? { rssName: String(r.rssName) } : {}),
            ...(r?.evidence !== undefined ? { evidence: r.evidence } : {}),
        })),
        people: (people || []).map((p) => ({
            name: String(p?.name || ""),
            role: String(p?.role || "host"),
        })),
        turns: (turns || []).map((t) => ({
            speaker: Number.isFinite(Number(t?.speaker)) ? Number(t.speaker) : -1,
            text: String(t?.text || ""),
        })),
        context: normalizeContext(context),
    });
    return res?.speakers || [];
}
