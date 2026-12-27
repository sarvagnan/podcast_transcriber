import { languageCode, showHint } from "./language.js";
import { episodeId } from "./library.js";
import { parsePodcastFeed } from "./rss.js";

const $ = id => document.getElementById(id);
const maxBytes = 512 * 1024 * 1024;
const mb = bytes => (bytes / 1e6).toFixed(1) + " MB";

async function request(kind, url, signal) {
    // Resolve under the app's mount path. Keep feed and enclosure URLs out of access logs.
    const response = await fetch(new URL("./api/" + kind, import.meta.url), {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url }), signal, credentials: "omit", referrerPolicy: "origin",
    });
    if (!response.ok) {
        const detail = await response.json().catch(() => null);
        throw new Error(detail?.error || "Could not load " + (kind === "rss" ? "feed" : "audio") + " (HTTP " + response.status + ").");
    }
    return response;
}

async function download(item, signal) {
    const response = await request("audio", item.audio, signal);
    const type = response.headers.get("Content-Type") || "audio/mpeg";
    if (/^(text\/|application\/(json|xml))/i.test(type)) throw new Error("The episode link did not return audio.");
    const total = response.headers.has("Content-Encoding") ? 0 : Number(response.headers.get("Content-Length"));
    let received = 0;
    const progress = new TransformStream({
        transform(chunk, controller) {
            received += chunk.byteLength;
            if (received > maxBytes) throw new Error("This episode exceeds the 512 MiB download limit.");
            $("download-message").textContent = "Downloading audio · " + mb(received) + (total ? " of " + mb(total) : "");
            controller.enqueue(chunk);
        },
    });
    let blob;
    try {
        blob = await new Response(response.body.pipeThrough(progress)).blob();
    } catch (err) {
        if (err instanceof TypeError) throw new Error("Download interrupted or too large. The limit is 512 MiB.");
        throw err;
    }
    if (!blob.size || (total && total !== blob.size)) throw new Error("The audio download was incomplete. Please retry.");
    return new File([blob], item.title, { type });
}

function duration(value) {
    if (!value || !/^\d+(?::\d+){0,2}$/.test(value)) return "";
    const seconds = value.split(":").reduce((n, t) => n * 60 + Number(t), 0);
    if (seconds < 60) return seconds + " sec";
    const hours = Math.floor(seconds / 3600);
    const minutes = Math.floor(seconds % 3600 / 60);
    return [hours && hours + " hr", minutes && minutes + " min", !hours && seconds % 60 && seconds % 60 + " sec"].filter(Boolean).join(" ");
}

export function dateLabel(date) {
    const value = Date.parse(date);
    return Number.isFinite(value) ? new Date(value).toLocaleDateString(undefined, {
        month: "short", day: "numeric", year: "numeric",
    }) : "";
}

export function setupFeed({ setBusy, prepare, transcribe, recent, play }) {
    const input = $("rss-url"), search = $("episode-search"), results = $("feed-results");
    const list = $("episode-list"), more = $("more-episodes"), message = $("feed-message");
    let feed, matches, shown;
    function status(text, error = false) {
        message.hidden = !text;
        message.classList.toggle("error", error);
        message.textContent = text;
    }

    async function select(item, row) {
        const controller = new AbortController();
        list.querySelector(".download-error")?.remove();
        const panel = $("download-panel");
        $("download-title").textContent = item.title;
        $("download-message").textContent = "Connecting to the podcast host…";
        $("cancel-download").onclick = () => controller.abort();
        panel.hidden = false;
        setBusy(true);
        $("cancel-download").focus({ preventScroll: true });
        let file, selection;
        try {
            $("download-model").textContent = "Preparing transcription model…";
            selection = prepare?.(controller.signal, () => {
                $("download-model").textContent = "Transcription model ready";
            });
            if (!selection) $("download-model").textContent = "";
            file = await download(item, controller.signal);
            selection?.downloaded();
        } catch (err) {
            if (!controller.signal.aborted) {
                const error = document.createElement("p");
                error.className = "download-error";
                error.setAttribute("role", "alert");
                error.textContent = "Could not download this episode. " + err.message;
                row.after(error);
                error.scrollIntoView({ block: "nearest" });
            }
        } finally {
            panel.hidden = true;
            $("cancel-download").onclick = null;
            setBusy(false);
            row.focus({ preventScroll: true });
        }
        try {
            if (file && !controller.signal.aborted)
                await transcribe(file, item.context(), item.art || feed.art, item.id, selection);
        } finally {
            // Includes failed downloads and early exits before model handoff.
            controller.abort();
        }
    }

    function showMore() {
        const fragment = document.createDocumentFragment();
        for (const ep of matches.slice(shown, shown + 40)) {
            const row = document.createElement("button");
            row.type = "button";
            row.innerHTML = `<span><b></b><small></small></span><span class="transcribe">Transcribe
                <svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round">
                  <path d="M3 10v4m4-8v12m5-16v20m5-15v10m4-7v4"/></svg></span>`;
            row.querySelector("b").textContent = ep.title;
            const code = languageCode(ep.language);
            const language = code && code !== languageCode(feed.show.language)
                ? new Intl.DisplayNames(["en"], {type:"language"}).of(code) : null;
            row.querySelector("small").textContent = [dateLabel(ep.pub_date), duration(ep.duration), language].filter(Boolean).join(" · ");
            row.disabled = true;
            ep.key ??= episodeId(feed.url, ep).catch(() => null);
            Promise.all([recent.ready, ep.key]).then(async ([, id]) => {
                if (recent.has(id)) await recent.playable;
                ep.id = id;
                if (id) row.dataset.id = id;
                if (recent.has(id)) row.querySelector(".transcribe").firstChild.data = "Play";
                row.disabled = false;
            });
            row.onclick = () => recent.has(ep.id) ? play(ep.id) : select(ep, row);
            fragment.append(row);
            shown++;
        }
        list.append(fragment);
        more.hidden = shown >= matches.length;
    }

    function filter() {
        const query = search.value.trim().toLowerCase();
        matches = feed.episodes.filter(ep => ep.audio && (!query ||
            ep.title.toLowerCase().includes(query) || ep.episode.includes(query.replace(/^#/, ""))));
        list.replaceChildren();
        shown = 0;
        $("episode-count").textContent = matches.length === 0 ? "No matching episodes" :
            matches.length + (matches.length === 1 ? " episode" : " episodes");
        showMore();
    }

    async function loadFeed() {
        if ($("feed-card").inert) return;
        let url;
        try {
            url = new URL(input.value.trim());
            if (!["http:", "https:"].includes(url.protocol) || url.username || url.password) throw new Error();
        } catch {
            status("Paste an RSS feed URL that starts with https:// or http://.", true);
            input.focus();
            return;
        }
        results.hidden = true;
        showHint(null);
        status("Loading episodes…");
        setBusy(true);
        try {
            const response = await request("rss", url.href, AbortSignal.timeout(95000));
            const base = response.headers.get("X-Feed-URL");
            const xml = await response.text().catch(err => {
                if (err.name === "TimeoutError") throw err;
                throw new Error("Feed download interrupted or too large. The limit is 64 MiB.");
            });
            feed = parsePodcastFeed(xml, base ? decodeURIComponent(base) : url.href);
            feed.url = url.href;
            showHint(feed);
            if (!feed.episodes.some(ep => ep.audio)) throw new Error("This feed has no episodes with downloadable audio.");
            const art = $("feed-art");
            art.hidden = !feed.art;
            art.onerror = () => { art.hidden = true; };
            if (feed.art) art.src = feed.art;
            else art.removeAttribute("src");
            $("feed-title").textContent = feed.show.title;
            $("feed-meta").textContent = feed.show.author;
            search.value = "";
            filter();
            results.hidden = false;
            status("");
        } catch (err) {
            status(err.name === "TimeoutError" ? "The feed took too long to respond. Try again." : err.message, true);
        } finally {
            setBusy(false);
        }
    }

    const shows = $("show-results"), term = $("show-search"), country = $("country");
    const region = new Intl.Locale(navigator.language).region;
    if (!country.dataset.edited && /^[A-Z]{2}$/.test(region)) country.value = region;
    $("directory").onsubmit = async event => {
        event.preventDefault();
        const query = term.value.trim();
        if (/^https?:\/\//i.test(query)) {
            input.value = query;
            shows.replaceChildren();
            return loadFeed();
        }
        if (query.length < 2) {
            shows.textContent = "Enter at least two characters to search.";
            return;
        }
        const code = country.value.trim().toLowerCase();
        if (!/^[a-z]{2}$/.test(code)) {
            shows.textContent = "Enter a two-letter country code.";
            country.focus();
            return;
        }
        shows.textContent = "Searching…";
        results.hidden = true;
        status("");
        setBusy(true);
        try {
            const params = new URLSearchParams({
                term: query, country: code, media: "podcast", entity: "podcast", limit: "12",
            });
            const response = await fetch("https://itunes.apple.com/search?" + params, {
                credentials: "omit", referrerPolicy: "no-referrer", signal: AbortSignal.timeout(15000),
            });
            if ([403, 429].includes(response.status)) {
                shows.textContent = "Directory busy. Try again later or paste the RSS feed.";
                return;
            }
            if (!response.ok) {
                shows.textContent = "Directory unavailable. Paste the RSS feed instead.";
                return;
            }
            const payload = await response.json().catch(() => null);
            if (!Array.isArray(payload?.results)) {
                shows.textContent = "Invalid directory response. Try a direct RSS feed.";
                return;
            }
            shows.replaceChildren();
            const seen = new Set();
            for (const show of payload.results) {
                if (!/^https:\/\//i.test(show?.feedUrl) || seen.has(show.feedUrl)) continue;
                seen.add(show.feedUrl);
                const choice = document.createElement("button");
                choice.type = "button";
                choice.innerHTML = "<b></b><small></small>";
                choice.firstChild.textContent = show.collectionName || show.trackName || show.feedUrl;
                choice.lastChild.textContent = [show.artistName,show.trackCount && show.trackCount + " episodes"].filter(Boolean).join(" · ");
                choice.onclick = () => {
                    input.value = show.feedUrl;
                    term.value = choice.firstChild.textContent;
                    shows.replaceChildren();
                    loadFeed();
                };
                shows.append(choice);
            }
            if (!shows.childElementCount) shows.textContent = "No public feeds found. Try another country or paste an RSS link.";
        } catch (err) {
            shows.textContent = err.name === "TimeoutError" ? "Search timed out. Try again or paste an RSS feed." :
                "Search unavailable. Check your connection or paste an RSS feed.";
        } finally { setBusy(false); }
    };
    term.oninput = country.oninput = () => shows.replaceChildren();
    $("feed-form").onsubmit = e => { e.preventDefault(); loadFeed(); };
    input.oninput = e => {
        shows.replaceChildren();
        results.hidden = true;
        status("");
        if (e.inputType === "insertFromPaste") loadFeed();
    };
    search.oninput = filter;
    more.onclick = showMore;
}
