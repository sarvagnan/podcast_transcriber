import { restoreText, wordsText } from "./transcript.js";
import { tagTurnsAndChaptersWithAds } from "./ads.js";
import { speakerLabel } from "./player.js";

export function chapterTime(value) {
    const parts = value.trim().split(":");
    if (parts.length > 3 || !parts.every((s, i) =>
        (i === parts.length - 1 ? /^\d+(\.\d+)?$/ : /^\d+$/).test(s) && (!i || Number(s) < 60))) return NaN;
    return parts.reduce((total, part) => 60 * total + Number(part), 0);
}

// Anchor unchanged words. Interpolate only the gaps between anchors. Bound the
// alignment matrix for very long monologues, keeping their common ends intact.
function matchedIndices(old, words) {
    const result = new Array(words.length);
    let a = 0, b = old.length, end = words.length;
    while (a < b && a < end && old[a] === words[a]) {
        result[a] = a;
        a++;
    }
    while (b > a && end > a && old[b - 1] === words[end - 1]) result[--end] = --b;
    if (b > a && end > a && (b - a) * (end - a) <= 1_000_000) {
        const width = end - a + 1, lengths = new Uint16Array((b - a + 1) * width);
        for (let i = a; i < b; i++) {
            for (let j = a; j < end; j++) {
                const k = (i - a + 1) * width + j - a + 1;
                lengths[k] = old[i] === words[j] ? 1 + lengths[k - width - 1]
                    : Math.max(lengths[k - 1], lengths[k - width]);
            }
        }
        for (let i = b, j = end; i > a && j > a;) {
            const k = (i - a) * width + j - a;
            if (old[i - 1] === words[j - 1]) result[--j] = --i;
            else if (lengths[k - 1] > lengths[k - width]) j--;
            else i--;
        }
    }
    return result;
}

// Map the original token boundaries through edits in a continuous run of
// text. A whitespace split alone would turn a whole paragraph into one word.
function editedTokens(old, text) {
    if (!old.some(w => w.before === "")) return text.split(/\s+/);
    const original = wordsText(old);
    const positions = matchedIndices(text, original);
    const tokens = [];
    let cursor = 0, offset = 0;
    for (const [i, word] of old.entries()) {
        if (i) offset += (word.before ?? " ").length;
        const start = positions[offset];
        offset += word.text.length;
        if (start == null || positions[offset - 1] !== start + word.text.length - 1 ||
            !text.startsWith(word.text, start)) continue;
        tokens.push(...(text.slice(cursor, start).match(/\S+/g) ?? []), word.text);
        cursor = start + word.text.length;
    }
    return tokens.concat(text.slice(cursor).match(/\S+/g) ?? []);
}

export function retime(turn, text) {
    const old = turn.words, words = editedTokens(old, text.trim());
    const matches = matchedIndices(old.map(w => w.text), words);
    const result = matches.map(i => old[i]);
    let source = 0;
    for (let i = 0; i < words.length;) {
        if (result[i]) {
            source = matches[i] + 1;
            i++;
            continue;
        }
        let j = i + 1;
        while (j < words.length && !result[j]) j++;
        const next = matches[j] ?? old.length;
        const replacing = next > source;
        const boundary = result[j]?.start ?? turn.end;
        const right = replacing ? Math.min(old[next - 1].end ?? boundary, boundary) : boundary;
        const prev = result[i - 1];
        const left = Math.min(right, replacing ? old[source].start : prev?.end ?? prev?.start ?? turn.start);
        const step = (right - left) / (j - i);
        for (let n = i; n < j; n++) {
            result[n] = { text: words[n], start: left + step * (n - i), end: left + step * (n - i + 1) };
        }
        source = next;
        i = j;
    }
    return restoreText(result, text.trim());
}

export function draftEpisode({ combined, speakerMap, chapters }) {
    const names = new Map();
    for (const t of combined.turns) {
        if (!names.has(t.speaker)) names.set(t.speaker,
            speakerLabel(new Set(), t.speaker, speakerMap.get(t.speaker)?.name || t.speaker_name));
    }
    return {
        names,
        texts: combined.turns.map(t => t.text),
        chapters: chapters.map(c => ({ startTime: c.startTime, title: c.title, is_ad: !!c.is_ad })),
    };
}

// Store only the changed text and editable fields, never a second copy of the audio or word timings.
export function editsFor(base, draft) {
    const texts = [];
    draft.texts.forEach((text, i) => {
        if (text !== base.combined.turns[i].text) texts.push([i, text]);
    });
    return { names: [...draft.names], texts, chapters: draft.chapters };
}

function editAdRange(ads, start, end, mark) {
    const kept = [];
    for (const ad of ads) {
        if (ad.end <= start || ad.start >= end) kept.push(ad);
        else {
            if (ad.start < start) kept.push({ ...ad, end: start, duration: start - ad.start });
            if (ad.end > end) kept.push({ ...ad, start: end, duration: ad.end - end });
        }
    }
    if (mark) kept.push({ start, end, duration: end - start, ad_type: "manual", sponsor: "", reason: "Marked as an ad" });
    return kept;
}

export function applyEdits(base, edits, duration) {
    const speakerMap = new Map(base.speakerMap);
    for (const [id, name] of edits.names) speakerMap.set(id, { ...speakerMap.get(id), name });
    const turns = base.combined.turns.map(t => ({ ...t }));
    for (const [index, text] of edits.texts) {
        const turn = turns[index];
        turn.words = retime(turn, text);
        turn.text = text;
    }
    const originals = new Map(base.chapters.map(c => [c.startTime, c]));
    let ads = base.ads;
    const chapters = edits.chapters.map(({ startTime, title, is_ad }, i) => {
        const original = originals.get(startTime);
        const boundary = edits.chapters[i + 1]?.startTime ?? duration;
        const endTime = original?.endTime > startTime ? Math.min(original.endTime, boundary) : boundary;
        const chapter = { ...original, startTime, endTime, title, is_ad };
        if (is_ad !== !!original?.is_ad) {
            ads = editAdRange(ads, startTime, endTime, is_ad);
            delete chapter.ad_sponsor;
            delete chapter.ad_type;
            if (is_ad) chapter.ad_type = "manual";
        }
        return chapter;
    });
    if (ads !== base.ads) {
        ads = ads.sort((a, b) => a.start - b.start).map((ad, id) => ({ ...ad, id }));
        tagTurnsAndChaptersWithAds(turns, [], ads);
    }
    const wordCount = turns.reduce((n, t) => n + t.words.length, 0);
    return { combined: { ...base.combined, turns, wordCount }, speakerMap, chapters, ads };
}

// Each action stores only the fields it touched. Chapter times are stable keys
// even when inserting another chapter earlier in the episode.
function difference(before, after) {
    const changes = [];
    for (const [id, name] of after.names) {
        const old = before.names.get(id);
        if (old !== name) changes.push(["name", id, old, name]);
    }
    after.texts.forEach((text, i) => {
        if (before.texts[i] !== text) changes.push(["text", i, before.texts[i], text]);
    });
    const byTime = chapters => new Map(chapters.map(c => [c.startTime, c]));
    const from = byTime(before.chapters), to = byTime(after.chapters);
    for (const time of new Set([...from.keys(), ...to.keys()])) {
        const a = from.get(time), b = to.get(time);
        if (a?.title !== b?.title || a?.is_ad !== b?.is_ad)
            changes.push(["chapter", time, a ?? null, b ?? null]);
    }
    return changes;
}

function replay(draft, action, direction) {
    const chapters = new Map(draft.chapters.map(c => [c.startTime, c]));
    for (const change of action) {
        const [type, key] = change, value = change[direction];
        if (type === "name") draft.names.set(key, value);
        if (type === "text") draft.texts[key] = value;
        if (type === "chapter") {
            if (value) chapters.set(key, { ...value });
            else chapters.delete(key);
        }
    }
    draft.chapters = [...chapters.values()].sort((a, b) => a.startTime - b.startTime);
}

export function editHistory(base, initial, saved) {
    const original = draftEpisode(base);
    let draft = structuredClone(initial);
    let actions = saved?.actions.slice() ?? [], cursor = saved?.cursor ?? 0;
    function replace(next) {
        const changes = difference(draft, next);
        if (!changes.length) return;
        actions = actions.slice(0, cursor);
        actions.push(changes);
        if (actions.length > 50) actions.shift();
        cursor = actions.length;
        draft = next;
        return changes;
    }
    function step(index, direction) {
        const changes = actions[index];
        replay(draft, changes, direction);
        return changes;
    }
    return {
        get draft() { return draft; },
        get canUndo() { return cursor > 0; },
        get canRedo() { return cursor < actions.length; },
        get isOriginal() { return !difference(original, draft).length; },
        get changed() { return !!difference(initial, draft).length; },
        replace,
        change(update) {
            const next = structuredClone(draft);
            update(next);
            replace(next);
        },
        undo() { if (cursor) return step(--cursor, 2); },
        redo() { if (cursor < actions.length) return step(cursor++, 3); },
        restore() { return replace(structuredClone(original)); },
        serialize() { return { ...editsFor(base, draft), history: { actions, cursor } }; },
    };
}
