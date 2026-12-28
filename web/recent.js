import { fmtTime } from "./rss.js";
import { dateLabel } from "./feed.js";
import { recentPage, removeEpisode, saveEdits, savePosition } from "./library.js";

const $ = id => document.getElementById(id);

export function setupRecent({ audio, preparePlayer, play, message }) {
    const save = $("save-episode");
    const preference = "podcast-transcriber.save-episodes";
    try { save.checked = localStorage.getItem(preference) !== "false"; } catch {}
    save.onchange = () => {
        try { localStorage.setItem(preference, String(save.checked)); } catch {}
    };
    const list = $("recent-list");
    const more = $("more-recent");
    const urls = [];
    let playable;
    let rows = [], ids = new Set(), current, limit = 5;
    function render() {
        for (const url of urls.splice(0)) URL.revokeObjectURL(url);
        list.replaceChildren();
        $("recent").hidden = !rows.length;
        more.hidden = rows.length >= ids.size;
        for (const row of rows) {
            const item = document.createElement("div");
            item.innerHTML = `<button class="replay"><img alt=""><span><b></b><small></small></span>
                <strong></strong></button><button class="remove">Remove</button>`;
            const art = row.art && URL.createObjectURL(row.art);
            if (art) urls.push(art);
            item.querySelector("img").src = art || "./assets/icon.svg";
            item.querySelector("b").textContent = row.title;
            item.querySelector("small").textContent = [row.show, dateLabel(new Date(row.processedAt)),
                fmtTime(row.duration), Math.ceil(row.size / 1e6) + " MB"].filter(Boolean).join(" · ");
            item.querySelector("strong").textContent = row.position > 0 ? "Resume " + fmtTime(row.position) : "Play";
            item.querySelector(".replay").onclick = () => play(row.id);
            const remove = item.querySelector(".remove");
            remove.setAttribute("aria-label", "Remove " + row.title);
            remove.onclick = async () => {
                if (!confirm(`Remove “${row.title}” and its audio and transcript from this browser?`)) return;
                try {
                    await removeEpisode(row.id);
                    if (current?.id === row.id) current = null;
                    await refresh();
                } catch { message("Could not remove the saved episode."); }
            };
            list.append(item);
        }
        for (const button of document.querySelectorAll("#episode-list [data-id]")) {
            button.querySelector(".transcribe").firstChild.data = ids.has(button.dataset.id) ? "Play" : "Transcribe";
        }
    }
    async function refresh() {
        ({ rows, ids } = await recentPage(limit));
        // Keep unrelated feed choices usable while saved playback loads.
        // Reveal Play only after preparation, or let the listener retry on failure.
        if (rows.length && !audio) {
            playable = preparePlayer().catch(error => message(error.message)).then(render);
        } else render();
    }
    more.onclick = async () => {
        more.disabled = true;
        limit += 5;
        try { await refresh(); }
        catch {
            limit -= 5;
            message("Could not load more saved episodes.");
        } finally { more.disabled = false; }
    };
    const ready = refresh().catch(error => message(error.name === "BlockedError" ? error.message :
        "Browser storage unavailable. Export your results before leaving."));
    function failed() {
        message("Could not update this saved episode. Export changes before leaving.");
    }
    function remember(force) {
        if (!current || !audio.readyState) return;
        const position = audio.ended ? 0 : Math.floor(audio.currentTime);
        if (position === current.position || (!force && Math.abs(position - current.position) < 5)) return;
        current.position = position;
        savePosition(current).catch(failed);
        const row = rows.find(r => r.id === current.id);
        if (row?.processedAt === current.processedAt) row.position = position;
        if (!$("studio").hidden && force) render();
    }
    function watchAudio(element) {
        audio = element;
        for (const event of ["seeked", "pause", "ended"]) audio.addEventListener(event, () => remember(true));
        audio.addEventListener("timeupdate", () => remember(false));
    }
    if (audio) watchAudio(audio);
    window.addEventListener("pagehide", () => remember(true));
    document.addEventListener("visibilitychange", () => { if (document.hidden) remember(true); });
    return {
        ready, refresh, watchAudio,
        get playable() { return playable; },
        get saved() { return !!current; },
        save(changes) { if (current) return saveEdits(current, changes); },
        has: id => ids.has(id),
        track(row) { current = row; },
        leavePlayer() { remember(true); render(); },
        reset() { remember(true); current = null; },
    };
}
