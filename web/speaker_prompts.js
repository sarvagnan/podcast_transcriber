import { publicTitle } from "./rss.js";

export const fullIntro = /\b(?:I['’]m|I am|[Mm]y name is|[Ii]t is me,|[Ss]oy|[Mm]e llamo|[Jj]e suis|[Jj]e m[’']appelle|[Ii]ch bin|[Mm]ein Name ist|[Ss]ono|[Ee]u sou|[Ii]k ben|[Nn]azywam się) (?:your host[, ]+)?(?:Dr\. |Prof\. |Brigadier )?([A-Z][\p{L}’'-]+(?: [A-Z][\p{L}’'-]+){1,2})\b/u;

// Keep the feed credits and evidence for every voice when the full prompt
// doesn't fit. A prefix cut would preferentially drop later speakers.
export function compactSpeakerPrompt(context, candidates, turns, short = false) {
    const { show = {}, episode = {} } = context || {};
    const clip = (text, n) => String(text || "").replace(/https?:\/\/\S+/g, "")
        .replace(/\s+/g, " ").trim().slice(0, n);
    const lines = [
        "Show: " + clip(publicTitle(show.title), 100),
        "Episode: " + clip(episode.title, 150),
        "RSS speaker candidates: " + candidates.map(p => `${p.name} (${p.role})`).join(", "),
    ];
    if (!short) lines.push("Show description: " + clip(show.description, 350));
    lines.push("Episode notes: " + clip(episode.show_notes, short ? 250 : 1200), "## Speaker Summary");
    const voices = new Map();
    const picked = new Set();
    turns.forEach((turn, i) => {
        const id = Number(turn.speaker);
        if (id < 0) return;
        if (!voices.has(id)) voices.set(id, { seconds: 0, first: i });
        const v = voices.get(id);
        v.seconds += Math.max(0, turn.end - turn.start);
        if (v.named == null && fullIntro.test(turn.text)) v.named = i;
        if (v.intro == null && /\b(i['’]m|i am|my name is|this is|joined by|welcome back)\b/i.test(turn.text)) v.intro = i;
        if (i < (short ? 3 : 10)) picked.add(i);
    });
    for (const [id, v] of voices) {
        lines.push(`Speaker ${id}: ${Math.round(v.seconds)}s`);
        picked.add(v.first);
        if (v.named != null || v.intro != null) picked.add(v.named ?? v.intro);
        if (!short && v.first > 0 && turns[v.first - 1].speaker >= 0) picked.add(v.first - 1);
    }
    lines.push("## Excerpts in order");
    for (const i of [...picked].sort((a, b) => a - b)) {
        const { text, speaker } = turns[i];
        const cue = text.match(fullIntro)?.index ?? text.search(/\b(i['’]m|i am|my name is|this is|joined by)\b/i);
        const start = Math.max(0, cue - 45);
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
