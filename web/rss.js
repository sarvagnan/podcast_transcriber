// Pure-JS podcast RSS XML parser (mirrors pipeline/rss.py) + speaker-prompt builder.

function stripHtml(raw) {
    if (!raw) return "";
    let text = raw.replace(
        /<a\s+[^>]*href="([^"]+)"[^>]*>([\s\S]*?)<\/a>/gi,
        (_, href, label) => {
            const l = label.replace(/<[^>]+>/g, "").trim();
            const h = href.trim();
            return l && l !== h ? `${l} (${h})` : h;
        },
    );
    text = text.replace(/<br\s*\/?>/gi, "\n");
    text = text.replace(/<li[^>]*>/gi, "- ");
    text = text.replace(/<\/(li|p|ul|ol|div|tr|h[1-6])>/gi, "\n");
    text = text.replace(/<\/t[dh]>/gi, " ");
    text = text.replace(/<[^>]+>/g, "");
    const div = document.createElement("div");
    div.innerHTML = text;
    const decoded = div.textContent || "";
    return decoded
        .split("\n")
        .map((l) => l.replace(/[ \t]+/g, " ").trim())
        .filter(Boolean)
        .join("\n")
        .replace(/\n{3,}/g, "\n\n")
        .trim();
}

function firstText(el, ...names) {
    for (const name of names) {
        const direct = [...el.children].find((c) => c.tagName === name || c.localName === name);
        if (direct?.textContent?.trim()) return direct.textContent.trim();
    }
    return "";
}

function people(element) {
    const result = [];
    for (const child of element.children) {
        if (child.localName !== "person") continue;
        const role = (child.getAttribute("role") || "host").toLowerCase();
        if (["host", "co-host", "cohost", "guest"].includes(role)) {
            result.push({ name: child.textContent.trim(), role: role === "guest" ? "guest" : "host" });
        }
    }
    return result;
}

function httpUrl(value, base) {
    if (!value?.trim()) return "";
    try {
        const url = new URL(value.trim(), base || undefined);
        if (["http:", "https:"].includes(url.protocol) && !url.username && !url.password) return url.href;
    } catch {}
    return "";
}

function artwork(el, base) {
    const image = [...el.children].find(c => c.localName === "image" && c.hasAttribute("href"));
    return httpUrl(image?.getAttribute("href") || el.querySelector("image > url")?.textContent, base);
}

function enclosure(item, base) {
    const candidates = [...item.children].filter(el =>
        el.localName === "enclosure" || (el.localName === "link" && el.getAttribute("rel") === "enclosure")
        || (el.localName === "content" && el.hasAttribute("url")));
    let fallback = "";
    for (const el of candidates) {
        const url = httpUrl(el.getAttribute("url") || el.getAttribute("href"), base);
        if (!url) continue;
        const type = (el.getAttribute("type") || "").toLowerCase();
        if (type.startsWith("audio/") || el.getAttribute("medium") === "audio") return url;
        if (!fallback && (!type || type.includes("octet-stream") || /\.(mp3|m4a|aac|ogg|opus|wav|flac)(?:[?#]|$)/i.test(url))) fallback = url;
    }
    return fallback;
}

export function publicTitle(title) {
    return (title || "").replace(/\s*[—–-]\s*Private to\s+.*$/i, "")
        .replace(/\s*\(private feed.*?\)$/i, "").trim();
}

export function parsePodcastFeed(xmlString, base = "") {
    const doc = new DOMParser().parseFromString(xmlString, "application/xml");
    if (doc.querySelector("parsererror")) throw new Error("The podcast feed contains invalid XML.");
    const channel = doc.querySelector("channel");
    if (!channel) throw new Error("This link isn’t a podcast RSS feed. Check the feed address.");
    const show = {
        language: firstText(channel, "language") || channel.getAttribute("xml:lang") || "",
        title: publicTitle(firstText(channel, "title")) || "Untitled podcast",
        people: people(channel),
        author: firstText(channel, "itunes:author", "author", "managingEditor"),
        description: stripHtml(firstText(channel, "description", "itunes:summary")),
        link: firstText(channel, "link"),
    };
    const items = [...channel.children].filter(el => el.localName === "item");
    if (!items.length) throw new Error("This feed has no episodes.");
    const episodes = items.map(item => {
        const episode = {
            language: firstText(item, "language") || item.getAttribute("xml:lang") || "",
            episode: firstText(item, "itunes:episode"),
            title: firstText(item, "title") || "Untitled episode",
            pub_date: firstText(item, "pubDate"),
            duration: firstText(item, "itunes:duration"),
        };
        // Capturing item in context() would keep the entire XML document alive.
        const author = firstText(item, "itunes:author", "author");
        const episodePeople = people(item);
        const notes = firstText(item, "content:encoded", "encoded", "description", "itunes:summary");
        return {
            ...episode, guid: firstText(item, "guid"), audio: enclosure(item, base), art: artwork(item, base),
            // Keep enclosure URLs out of model prompts. Only clean notes for the selected item.
            context: () => ({ show, episode: {
                ...episode, author, people: episodePeople.map(person => ({ ...person })),
                show_notes: stripHtml(notes),
            } }),
        };
    });
    return { show, art: artwork(channel, base), episodes };
}

export function parseRssXml(xmlString, episodeQuery = "") {
    const { episodes } = parsePodcastFeed(xmlString);
    const q = episodeQuery.trim().toLowerCase();
    if (!q) return episodes[0].context();
    const chosen = episodes.find(ep => ep.episode.toLowerCase() === q)
        || episodes.find(ep => ep.title.toLowerCase().startsWith(q + ":") || ep.title.toLowerCase().startsWith(q + " "))
        || episodes.find(ep => ep.title.toLowerCase().includes(q));
    if (!chosen) throw new Error("No episode matches that title or number.");
    return chosen.context();
}

export function formatContextBlock(ctx) {
    const show = ctx?.show || {};
    const ep = ctx?.episode || {};
    const parts = ["## Podcast General Information"];
    if (show.title) parts.push(`Title: ${publicTitle(show.title)}`);
    if (show.author) parts.push(`Hosts / Author: ${show.author}`);
    if (show.description) parts.push(`Description: ${show.description}`);
    parts.push("\n## Episode Show Notes");
    if (ep.title) parts.push(`Episode Title: ${ep.title}`);
    if (ep.author) parts.push(`Episode author: ${ep.author}`);
    if (ep.pub_date) parts.push(`Published: ${ep.pub_date}`);
    if (ep.show_notes) parts.push(ep.show_notes.slice(0, 3500));
    return parts.join("\n");
}

export function fmtTime(sec) {
    const s = Math.max(0, Math.floor(sec));
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const r = s % 60;
    return `${h}:${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
}

export function buildSpeakerPrompt(contextBlock, turns, evidence = new Map()) {
    const stats = new Map();
    turns.forEach((t, idx) => {
        const sp = Number(t.speaker);
        if (sp < 0) return;
        if (!stats.has(sp)) stats.set(sp, { turns: 0, seconds: 0, samples: [] });
        const st = stats.get(sp);
        st.turns++;
        st.seconds += Math.max(0, t.end - t.start);
        st.samples.push([idx, t]);
    });

    const lines = [contextBlock, "\n## Speaker Summary"];
    for (const sp of [...stats.keys()].sort((a, b) => a - b)) {
        const st = stats.get(sp);
        lines.push(`- Speaker ${sp}: ${st.turns} turns, ${st.seconds.toFixed(1)}s talk time`);
    }

    if (evidence.size) {
        lines.push("\n## Introductions and exchanges");
        for (const [i, at] of [...evidence].sort((a, b) => a[0] - b[0])) {
            const t = turns[i];
            lines.push("[" + i + "] Speaker " + t.speaker + ": " + t.text.slice(Math.max(0, at - 45), at + 160));
        }
    }
    lines.push("\n## Opening Turns");
    for (let i = 0; i < Math.min(20, turns.length); i++) {
        const t = turns[i];
        if (t.speaker < 0) continue;
        lines.push(`[turn ${i} | ${fmtTime(t.start)}] Speaker ${t.speaker}: ${t.text.slice(0, 350)}`);
    }

    lines.push("\n## Representative Turns Per Speaker");
    for (const sp of [...stats.keys()].sort((a, b) => a - b)) {
        const samps = stats.get(sp).samples;
        const picked = [];
        const seen = new Set();
        const add = (p) => {
            if (!seen.has(p[0])) { seen.add(p[0]); picked.push(p); }
        };
        add(samps[0]);
        for (const p of [...samps].sort((a, b) => b[1].text.length - a[1].text.length).slice(0, 3)) {
            add(p);
        }
        lines.push(`\n### Samples for Speaker ${sp}`);
        for (const [idx, t] of picked.sort((a, b) => a[0] - b[0])) {
            const prev = idx > 0 && turns[idx - 1].speaker >= 0 ? ` (after Speaker ${turns[idx - 1].speaker}: ...${turns[idx - 1].text.slice(-140)})` : "";
            lines.push(`[turn ${idx} | ${fmtTime(t.start)}]${prev}\nSpeaker ${sp}: ${t.text.slice(0, 500)}`);
        }
    }
    return lines.join("\n");
}
