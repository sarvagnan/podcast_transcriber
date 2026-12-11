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
    text = text.replace(/<\/(li|p|ul|ol|div|h[1-6])>/gi, "\n");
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

export function parseRssXml(xmlString, episodeQuery = "") {
    const doc = new DOMParser().parseFromString(xmlString, "application/xml");
    const channel = doc.querySelector("channel");
    if (!channel) throw new Error("Invalid RSS XML: missing <channel>");

    let showTitle = firstText(channel, "title");
    showTitle = showTitle
        .replace(/\s*[—–-]\s*Private to\s+.*$/i, "")
        .replace(/\s*\(private feed.*?\)$/i, "")
        .trim();

    const show = {
        title: showTitle,
        author: firstText(channel, "itunes:author", "author", "managingEditor"),
        description: stripHtml(firstText(channel, "description", "itunes:summary")),
        link: firstText(channel, "link"),
    };

    const items = [...channel.querySelectorAll(":scope > item")];
    if (!items.length) throw new Error("RSS feed contains no <item> entries");

    let chosen = items[0];
    if (episodeQuery && episodeQuery.trim()) {
        const q = episodeQuery.trim().toLowerCase();
        chosen =
            items.find((it) => firstText(it, "itunes:episode").toLowerCase() === q) ||
            items.find((it) => {
                const t = firstText(it, "title").toLowerCase();
                return t.startsWith(`${q}:`) || t.startsWith(`${q} `);
            }) ||
            items.find((it) => firstText(it, "title").toLowerCase().includes(q)) ||
            items[0];
    }

    const rawNotes = firstText(chosen, "content:encoded", "encoded", "description", "itunes:summary");
    const episode = {
        episode: firstText(chosen, "itunes:episode"),
        title: firstText(chosen, "title"),
        pub_date: firstText(chosen, "pubDate"),
        duration: firstText(chosen, "itunes:duration"),
        show_notes: stripHtml(rawNotes),
    };
    return { show, episode };
}

export function formatContextBlock(ctx) {
    const show = ctx?.show || {};
    const ep = ctx?.episode || {};
    const parts = ["## Podcast General Information"];
    if (show.title) parts.push(`Title: ${show.title}`);
    if (show.author) parts.push(`Hosts / Author: ${show.author}`);
    if (show.description) parts.push(`Description: ${show.description}`);
    parts.push("\n## Episode Show Notes");
    if (ep.title) parts.push(`Episode Title: ${ep.title}`);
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

export function buildSpeakerPrompt(contextBlock, turns) {
    const stats = new Map();
    turns.forEach((t, idx) => {
        const sp = Number(t.speaker);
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

    lines.push("\n## Opening Turns");
    for (let i = 0; i < Math.min(20, turns.length); i++) {
        const t = turns[i];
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
            const prev = idx > 0 ? ` (after Speaker ${turns[idx - 1].speaker}: ...${turns[idx - 1].text.slice(-140)})` : "";
            lines.push(`[turn ${idx} | ${fmtTime(t.start)}]${prev}\nSpeaker ${sp}: ${t.text.slice(0, 500)}`);
        }
    }
    return lines.join("\n");
}
