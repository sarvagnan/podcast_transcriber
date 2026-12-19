import { fmtTime, publicTitle } from "./rss.js";
import { speakerEvidence, uniqueCreditedFirsts } from "./speaker_evidence.js";

function chapterCreditSummary(chapters, candidates) {
    if (!Array.isArray(chapters) || !chapters.length) return [];
    const firsts = uniqueCreditedFirsts(candidates);
    if (!firsts.length) return [];
    const matched = [];
    for (const ch of chapters) {
        const title = String(ch?.title || "").trim();
        if (!title) continue;
        if (firsts.some(({ first }) => new RegExp(`(?<![\\p{L}\\p{N}_])${first.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}(?![\\p{L}\\p{N}_])`, "u").test(title))) {
            matched.push(ch);
            if (matched.length >= 5) break;
        }
    }
    return matched;
}

// Keep the feed credits and evidence for every voice when the full prompt
// doesn't fit. A prefix cut would preferentially drop later speakers.
export function compactSpeakerPrompt(context, candidates, turns, short = false, evidence = speakerEvidence(turns, candidates), chapters = []) {
    const { show = {}, episode = {} } = context || {};
    const clip = (text, n) => String(text || "").replace(/https?:\/\/\S+/g, "")
        .replace(/\s+/g, " ").trim().slice(0, n);
    const lines = [
        "Show: " + clip(publicTitle(show.title), 100),
        "Episode: " + clip(episode.title, 150),
        "RSS speaker candidates: " + candidates.map(p => `${p.name} (${p.role})`).join(", "),
    ];
    const notedChapters = chapterCreditSummary(chapters, candidates);
    if (notedChapters.length) {
        lines.push("Published chapters: " + notedChapters.map(c => `${fmtTime(c.startTime)} ${clip(c.title, 60)}`).join("; "));
    }
    if (!short) lines.push("Show description: " + clip(show.description, 350));
    lines.push("Episode notes: " + clip(episode.show_notes, short ? 250 : 1200), "## Speaker Summary");
    const voices = new Map();
    const picked = new Set(evidence.keys());
    for (const ch of notedChapters) {
        const idx = turns.findIndex(t => Number(t.speaker) >= 0 && Number(t.end) >= Number(ch.startTime));
        if (idx >= 0) picked.add(idx);
    }
    turns.forEach((turn, i) => {
        const id = Number(turn.speaker);
        if (id < 0) return;
        if (!voices.has(id)) voices.set(id, { seconds: 0, first: i });
        const v = voices.get(id);
        v.seconds += Math.max(0, turn.end - turn.start);
        if (i < (short ? 3 : 10)) picked.add(i);
    });
    for (const [id, v] of voices) {
        lines.push(`Speaker ${id}: ${Math.round(v.seconds)}s`);
        picked.add(v.first);
        if (!short && v.first > 0 && turns[v.first - 1].speaker >= 0) picked.add(v.first - 1);
    }
    lines.push("## Excerpts in order");
    for (const i of [...picked].sort((a, b) => a - b)) {
        const { text, speaker } = turns[i];
        const start = Math.max(0, (evidence.get(i) ?? 0) - (short ? 24 : 45));
        const excerpt = clip(text.slice(start), short ? 90 : 200);
        const tail = !short && text.length > start + 200 && turns[i+1]?.speaker !== speaker
            ? " … " + clip(text.slice(-130), 130) : "";
        lines.push(`[${i}] Speaker ${speaker}: ${excerpt}${tail}`);
    }
    return lines.join("\n");
}

// The default Qwen WebLLM configuration has a 4096-token window. Count
// the actual model tokens and leave room for chat formatting and the JSON.
export const SPEAKER_OUTPUT_TOKENS = 768;
export async function fittingPrompts(engine, system, prompts) {
    const limit = 4096 - SPEAKER_OUTPUT_TOKENS - 128;
    const choices = [];
    for (const prompt of prompts) {
        const text = system + "\n" + prompt;
        const size = typeof engine.tokenize === "function"
            ? (await engine.tokenize(text)).length
            : new TextEncoder().encode(text).length;
        if (size <= limit) choices.push(prompt);
    }
    return choices;
}

// Check the exact excerpts and voice IDs used by the preferred final prompt.
// Only the cumulative seconds for each voice may have changed.
export function sameSpeakerEvidence(selected, preferred) {
    const evidence = text => text.replace(/^Speaker (\d+): \d+s$/gm, "Speaker $1");
    return !!selected && !!preferred && evidence(selected) === evidence(preferred);
}
