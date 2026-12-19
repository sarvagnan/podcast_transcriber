import { fmtTime } from "./rss.js";

function speakerName(speakerMap, turn) {
    return speakerMap.get(turn.speaker)?.name || turn.speaker_name ||
        (turn.speaker < 0 ? "Unknown speaker" : "Speaker " + turn.speaker);
}

// Caption times are rounded once, in milliseconds, before formatting.
function stamp(ms, separator) {
    const pad = n => String(Math.floor(n)).padStart(2, "0");
    return [pad(ms / 3600000), pad(ms / 60000 % 60), pad(ms / 1000 % 60)].join(":")
        + separator + String(ms % 1000).padStart(3, "0");
}

const clean = value => String(value).replace(/\s+/g, " ").trim();
const escape = text => text.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");

function wrapCue(text) {
    const chars = Array.from(clean(text));
    if (chars.length <= 42) return chars.join("");
    const middle = Math.floor(chars.length / 2);
    for (let i = 0; i <= 12; i++) {
        for (const point of [middle + i, middle - i]) {
            if (chars[point] === " ") {
                chars[point] = "\n";
                return chars.join("");
            }
        }
    }
    // A passage can be a single token in languages without word spaces.
    if (/[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}]/u.test(text)) chars.splice(middle,0,"\n");
    return chars.join("");
}

export function captions({ combined, speakerMap, audioSeconds }, format) {
    const vtt = format === "vtt", sep = vtt ? "." : ",";
    const lines = vtt ? ["WEBVTT", ""] : [];
    const duration = Math.round(audioSeconds * 1000);
    let count = 0, last = 0;
    for (const turn of combined.turns) {
        const name = escape(clean(speakerName(speakerMap, turn)));
        const words = turn.words?.length ? turn.words : [turn];
        const limit = vtt ? 76 : Math.max(36, 76 - name.length - 2);
        for (let i = 0; i < words.length;) {
            const start = Math.max(last, Math.round(words[i].start * 1000));
            if (start >= duration) break;
            let chunk = words[i++].text;
            while (i < words.length) {
                const next = words[i];
                const separator = next.before ?? " ";
                if (chunk.length + separator.length + next.text.length > limit || next.start * 1000 - start >= 5500 ||
                    next.start - words[i-1].end >= 1 || (chunk.length >= 32 && /[.!?。！？]$/.test(words[i-1].text))) break;
                chunk += separator + next.text;
                i++;
            }
            const end = words[i-1].end ?? words[i]?.start ?? turn.end;
            last = Math.min(duration, Math.max(start + 1, Math.round(end * 1000)));
            if (!vtt) lines.push(String(++count));
            const text = escape(wrapCue(chunk));
            lines.push(stamp(start, sep) + " --> " + stamp(last, sep),
                vtt ? `<v ${name}>${text}</v>` : `${name}: ${text}`, "");
        }
    }
    return lines.join("\n") + "\n";
}

export function chapterList(chapters) {
    return chapters.map(c => stamp(Math.round(c.startTime * 1000), ".").split(".")[0]
        + " " + (c.is_ad ? "[Ad] " : "") + clean(c.title)).join("\n") + "\n";
}

function download(blob, filename) {
    const a = document.createElement("a");
    a.download = filename;
    a.href = URL.createObjectURL(blob);
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 60000);
}

export function exportMarkdown(state) {
    if (!state.combined) return;
    const lines = [];
    if (state.context?.episode?.title) lines.push(`# ${state.context.episode.title}\n`);
    if (state.chapters?.length) {
        lines.push("## Chapters\n");
        for (const ch of state.chapters) {
            lines.push(`- **${fmtTime(ch.startTime)}** — ${ch.is_ad ? "[Ad] " : ""}**${ch.title}**${ch.summary ? `: ${ch.summary}` : ""}`);
        }
        lines.push("\n## Transcript\n");
    }
    for (const t of state.combined.turns) {
        const name = speakerName(state.speakerMap, t);
        lines.push(`**[${fmtTime(t.start)}] ${name}:** ${t.text}\n`);
    }
    const blob = new Blob([lines.join("\n")], { type: "text/markdown" });
    download(blob, "transcript.md");
}

export function podcastChapters(state) {
    if (!state.chapters?.length) return;
    return {
        version: "1.2.0",
        method: state.chapterSource === "embedded" ? "embedded (ID3 CHAP)"
            : state.chapterSource === "native" ? "local-dp (native)"
            : state.chapterSource === "show-notes" ? "show notes"
            : state.chapterSource === "local" ? "local" : "local-dp (browser WebGPU/WASM)",
        duration: Math.round(state.audioSeconds * 100) / 100,
        chapters: state.chapters.map((c) => ({
            startTime: c.startTime,
            endTime: c.endTime,
            title: c.title,
            summary: c.summary || "",
            ...(c.is_ad ? { is_ad: true, ad_sponsor: c.ad_sponsor, ad_type: c.ad_type } : {}),
        })),
        ...(state.ads?.length ? { ads: state.ads } : {}),
    };
}

export function exportChaptersJson(state) {
    const payload = podcastChapters(state);
    if (!payload) return;
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json+chapters" });
    download(blob, "chapters.json");
}

export function setupExports(root, state, getAudio) {
    const button = document.createElement("button");
    button.dataset.id = "export";
    button.textContent = "Export";
    button.hidden = true;
    root.querySelector(".episode-text").append(button);
    const menu = document.createElement("dialog");
    menu.className = "exports";
    menu.setAttribute("aria-label", "Export episode");
    menu.innerHTML = `<div><h2>Export episode</h2><button aria-label="Close">×</button></div>
        <p>Includes saved corrections to this episode.</p>
        <h3>Transcript</h3><div><button data-file="md">Markdown</button>
        <button data-file="srt">SRT</button><button data-file="vtt">WebVTT</button></div>
        <section><h3>Chapters</h3><div><button data-file="json">Podcast JSON</button>
        <button data-file="txt">Timestamp list</button><button data-file="mp3">MP3 with chapters</button></div></section>
        <p role="alert"></p>`;
    root.append(menu);
    const alert = menu.querySelector('[role="alert"]');
    button.onclick = () => {
        alert.textContent = "";
        menu.querySelector("section").hidden = !state.chapters.length;
        menu.showModal();
    };
    menu.onclick = async event => {
        const target = event.target.closest("button");
        if (!target) return;
        const kind = target.dataset.file;
        if (!kind) return menu.close();
        target.disabled = true;
        alert.textContent = "";
        try {
            if (kind === "md") exportMarkdown(state);
            else if (kind === "json") exportChaptersJson(state);
            else if (kind === "mp3") {
                const { chapteredMP3 } = await import("./artwork.js");
                download(await chapteredMP3(getAudio(), state.chapters, state.audioSeconds), "episode.mp3");
            } else {
                const content = kind === "txt" ? chapterList(state.chapters) : captions(state, kind);
                download(new Blob([content], { type: kind === "vtt" ? "text/vtt" : "text/plain" }),
                    (kind === "txt" ? "chapters." : "transcript.") + kind);
            }
        } catch (err) {
            alert.textContent = err.message;
        } finally {
            target.disabled = false;
        }
    };
    return button;
}
