import { wordsText } from "./transcript.js";
import { showHint, languageHint } from "./language.js";
import { setupExports, exportMarkdown, exportChaptersJson } from "./exports.js";
import { readEpisode, saveEpisode } from "./library.js";
import { setupRecent } from "./recent.js";
import { errorDetails } from "./error_details.js";
import { runSpeechTasks } from "./speech.js";
import { prepareAudio, prepareSelectedModel, sameOpening } from "./startup.js";
import { setupFeed, dateLabel } from "./feed.js";
import { createPlayer, speakerLabel } from "./player.js";
import { applyEdits, draftEpisode, editHistory } from "./edits.js";
import { editEpisode } from "./editor.js";
import { embeddedMetadata } from "./artwork.js";
import { canOverlapSpeech, desktopWithoutHints } from "./asr/desktop.js";
import { playFileClip } from "./audio.js";
import { SAMPLE_RATE } from "./asr/sample_rate.js";
import { LANGUAGES } from "./asr/modelstore.js";
import { combineTranscript, prefixTranscript, speakerStalls, speechPrefix, UNKNOWN } from "./combine.js";
import { benchmarkReadback, DEFAULT_BATCH, SLOW_BATCH } from "./asr/readback.js";
import { fmtTime, parseRssXml } from "./rss.js";
import { runLlmTasksInBrowser } from "./speaker_id.js";
import { buildChapterTitlePrompts, chaptersFromNotes, embedBeatsInBrowser, segmentChaptersFromBeats, startChapterEmbeddings } from "./chapters.js";
import { classifyAdsFromBeats, maskDaiTurnsForSpeakerId } from "./ad_classifier.js";
import {
    adsFromPublishedChapters,
    extractShowNotesSponsors,
    tagTurnsAndChaptersWithAds,
} from "./ads.js";

const COLORS = ["#2563eb", "#059669", "#d97706", "#9333ea", "#dc2626", "#0891b2", "#4f46e5", "#be185d"];

const DEFAULT_HF_ASR_DIR = "https://huggingface.co/rjwittams/cohere-transcribe-2-nano-onnx-q4/resolve/main/";
const DEFAULT_HF_DIAR_DIR = "https://huggingface.co/NealCaren/Nemotron-3-Diarization-ONNX/resolve/main/";

const $ = (id) => document.getElementById(id);
const languageNames = new Intl.DisplayNames(["en"], { type: "language" });
for (const code of [...LANGUAGES].sort((a, b) => languageNames.of(a).localeCompare(languageNames.of(b), "en"))) {
    $("speech-language").add(new Option(languageNames.of(code), code));
}

const localServer = ["localhost", "127.0.0.1"].includes(location.hostname)
    && new URL(".", import.meta.url).pathname === "/";

function ensureSlash(url) {
    return url.endsWith("/") ? url : `${url}/`;
}

async function urlExists(url) {
    try {
        const r = await fetch(url, { method: "HEAD", cache: "no-store" });
        return r.ok;
    } catch {
        return false;
    }
}

async function resolveModelDirs() {
    const params = new URLSearchParams(localServer ? location.search : "");
    const cfg = window.MODEL_CONFIG || {};
    const modelsBase = params.get("modelsBase") || cfg.modelsBase || "";
    let asrDir = params.get("asrBase") || cfg.asrBase || (modelsBase ? `${ensureSlash(modelsBase)}cohere-nano/` : "");
    let diarDir = params.get("diarBase") || cfg.diarBase || (modelsBase ? `${ensureSlash(modelsBase)}nemotron-diar/` : "");

    if (!asrDir) {
        asrDir = localServer && (await urlExists("/models/cohere-nano/manifest.json"))
            ? "/models/cohere-nano/"
            : DEFAULT_HF_ASR_DIR;
    }
    if (!diarDir) {
        diarDir = localServer && (await urlExists("/models/nemotron-diar/mel_filters.bin"))
            ? "/models/nemotron-diar/"
            : DEFAULT_HF_DIAR_DIR;
    }
    return { asrDir: ensureSlash(asrDir), diarDir: ensureSlash(diarDir) };
}

function setBusy(busy) {
    for (const area of document.querySelectorAll("#studio > .card")) area.inert = busy;
    $("run-btn").disabled = busy;
    $("return-player").disabled = busy;
}

const state = {
    audioFile: null,
    audioBuffer16k: null, // Float32Array at 16 kHz mono
    audioSeconds: 0,
    context: null,
    asrResult: null,
    diarResult: null,
    diarProgress: 0,
    combined: null,
    speakerMap: new Map(), // id -> { name, role, evidence }
    llmResult: null,
    chapters: [],
    chapterSource: null,
    ads: [],
    playCtx: null,
    playSrc: null,
};

let episodeUrl, artworkUrl, recording;
function episodePath(slug) {
    const url = new URL(location.href);
    if (slug) url.searchParams.set("episode", slug);
    else url.searchParams.delete("episode");
    history.replaceState(null, "", url);
}

async function episodeMedia(file, signal) {
    const { cover, chapters, id3Bytes } = await embeddedMetadata(file).catch(() => ({ chapters: [] }));
    signal?.throwIfAborted();
    artworkUrl = cover ? URL.createObjectURL(cover) : null;
    recording = file;
    episodeUrl = URL.createObjectURL(file);
    return { src: episodeUrl, art: artworkUrl, cover, id3Bytes, ...(chapters.length ? { chapters } : {}) };
}

function inputMessage(message) {
    $("input-message").hidden = !message;
    $("input-message").textContent = message;
}

function prepareSaved(data) {
    resetEpisode();
    state.audioFile = null;
    state.context = null;
    $("audio-file").value = "";
    $("rss-file").value = "";
    $("audio-label").textContent = "Choose audio";
    $("rss-label").textContent = "none";
    showHint(null);
    state.audioSeconds = data.duration;
    state.context = { show: { title: data.show }, episode: { title: data.title, show_notes: data.notes } };
    state.combined = { turns: data.turns };
    state.speakerMap = new Map(Object.entries(data.speakers || {}).map(([id, info]) => [Number(id), info]));
    state.ads = data.adReport?.ads || [];
    state.llmResult = { nativeAdReport: data.adReport };
    const talkTime = {};
    for (const turn of data.turns) {
        turn.text ??= wordsText(turn.words);
        if (turn.speaker_name && !state.speakerMap.has(turn.speaker)) {
            state.speakerMap.set(turn.speaker, { name: turn.speaker_name });
        }
        talkTime[turn.speaker] = (talkTime[turn.speaker] || 0) + turn.end - turn.start;
    }
    state.diarResult = { talkTime };
    return { title: data.title, show: data.show, notes: data.notes,
        date: data.date, number: data.number, duration: data.duration };
}

let readingWhileLoading;
function openSaved(slug) {
    const controller = new AbortController();
    // A resumed native job releases the studio controls when this returns.
    // Let it finish on leave, even if a Blob read is still parsing ID3 tags.
    const cancelled = new Promise(resolve =>
        controller.signal.addEventListener("abort", () => resolve(), { once: true }));
    return Promise.race([loadSaved(slug, controller), cancelled]);
}

async function loadSaved(slug, controller) {
    const { signal } = controller;
    setBusy(true);
    inputMessage("Opening episode…");
    try {
        const id = encodeURIComponent(slug);
        async function request(path) {
            const response = await fetch(path, { signal });
            if (!response.ok) throw new Error("Saved episode unavailable. Try generating a transcript.");
            return response;
        }
        // Preserve an existing session on download failure. Saved corrections
        // also need the final chapter base before we show any transcript.
        const canPreview = player.attachMedia && !recording && !state.audioFile && !state.context;
        let editVersion;
        const transcript = request(`/api/episodes/${id}`).then(async response => {
            editVersion = response.headers.get("X-Edit-Version");
            const data = await response.json();
            if (canPreview && !signal.aborted && !data.edits) {
                const info = prepareSaved(data);
                player.load({ ...info, chapters: data.native ? data.chapters : [] });
                showTranscript();
                player.status(["Downloading audio for playback…", ...(data.warnings || [])].join(" "));
                readingWhileLoading = controller;
                episodePath(slug);
                openPlayer();
            }
            return data;
        });
        const audio = request(`/samples/${id}/episode.mp3`).then(response => response.blob());
        const [data, file] = await Promise.all([transcript, audio]);
        signal.throwIfAborted();
        const preview = readingWhileLoading === controller;
        const info = preview ? null : prepareSaved(data);
        const media = await episodeMedia(file, signal);
        const published = data.native ? [] : media.chapters ?? chaptersFromNotes(data.notes, data.duration);
        state.chapters = published.length ? published : data.chapters;
        state.chapterSource = published.length ? (media.chapters ? "embedded" : "show-notes")
            : data.method === "local-dp" ? "native" : data.method || "local";
        if (preview) player.attachMedia(media);
        else player.load({ ...media, ...info });
        enableEditing(data.edits, id, undefined, editVersion);
        renderEpisode({ keepTranscript: preview });
        player.status((data.warnings || []).join(" "));
        readingWhileLoading = null;
        if (!preview) {
            episodePath(slug);
            openPlayer();
        }
    } catch (error) {
        if (signal.aborted) return;
        controller.abort();
        if (readingWhileLoading === controller) {
            player.status("Audio download failed. Use Open episode to try again.");
        } else inputMessage(error.message);
    }
    setBusy(false);
}
$("open-saved").onclick = () => openSaved($("sample-select").value);

const player = createPlayer($("player"), () => {
    player.pause();
    recent.leavePlayer();
    $("player").hidden = true;
    $("studio").hidden = false;
    document.title = "Podcast Transcriber · Open episode";
    if (readingWhileLoading) {
        readingWhileLoading.abort();
        readingWhileLoading = null;
        resetEpisode();
        state.context = null;
        setBusy(false);
        $("sample-controls").open = true;
        // An on-demand library may still be fetching the selected episode.
        const open = $("open-saved");
        (open.hidden ? $("sample-controls").querySelector("summary") : open).focus();
        return;
    }
    $("return-player").focus();
}, openEditor);

const audio = $("player").querySelector("audio");
const recent = setupRecent({ audio, play: playRecent, message: inputMessage });

const exportButton = setupExports($("player"), state, () => recording);
let editSession;
// Processing details can be edited while another model is still running.
const beforeQuickEdit = new WeakMap();
function quickEdit(entry, key, value) {
    if (!editSession && !beforeQuickEdit.has(entry)) beforeQuickEdit.set(entry, entry[key]);
    entry[key] = value;
}

function episodeBase() {
    const speakerMap = new Map();
    for (const [id, info] of state.speakerMap) {
        speakerMap.set(id, { ...info, name: beforeQuickEdit.get(info) ?? info.name });
    }
    const chapters = state.chapters.map(c => ({ ...c, title: beforeQuickEdit.get(c) ?? c.title }));
    return { combined: state.combined, ads: state.ads, speakerMap, chapters };
}

function enableEditing(edits, localId, base = episodeBase(), version) {
    editSession = { base, localId, history: edits?.history, version };
    if (edits) Object.assign(state, applyEdits(base, edits, state.audioSeconds));
    editSession.saved = draftEpisode(state);
    player.enableEditing();
    exportButton.hidden = false;
}

function renderEpisode(options) {
    renderSpeakersAndTranscript(options);
    renderChapters("No chapters yet. Add one in Edit episode.");
    renderAds();
}

const conflictMessage = "This episode changed elsewhere. Your draft is still here. Copy your changes before reloading.";

async function persistEdits(changes) {
    const session = editSession;
    if (!session.localId) return recent.save(changes);
    // Quick edits can arrive before a previous save has returned its version.
    const body = JSON.stringify(changes);
    session.pending = (session.pending ?? Promise.resolve()).catch(() => {}).then(async () => {
        const headers = { "Content-Type": "application/json" };
        if (session.version) headers["X-Edit-Version"] = session.version;
        const response = await fetch(`/api/episodes/${session.localId}/edits`, { method: "POST", headers, body });
        if (response.status === 409) throw new Error(conflictMessage);
        if (!response.ok) throw new Error("Unable to save local edits. Check the local server and try again.");
        session.version = response.headers.get("X-Edit-Version") || session.version;
    });
    return session.pending;
}

function openEditor() {
    const { base, localId, history } = editSession;
    editEpisode($("player"), player, state, {
        base, history,
        storage: localId ? "Saved with this local episode" : recent.saved ? "Saved in this browser"
            : "Session only. Export before leaving.",
        async save(changes) {
            const updated = applyEdits(base, changes, state.audioSeconds);
            await persistEdits(changes);
            Object.assign(state, updated);
            editSession.history = changes.history;
            editSession.saved = draftEpisode(state);
        },
        close: renderEpisode,
    });
}

// A quick edit in Processing details is also one undoable action.
$("studio").addEventListener("change", event => {
    if (!editSession || !event.target.matches(".sp-input, .ch-title")) return;
    const { base, history, saved } = editSession;
    const current = draftEpisode(state);
    const next = editHistory(base, saved, history);
    next.replace(current);
    const changes = next.serialize();
    editSession.saved = current;
    editSession.history = changes.history;
    persistEdits(changes).catch(error => inputMessage(error.message === conflictMessage
        ? conflictMessage : "Could not update this saved episode. Export changes before leaving."));
});

async function playRecent(id) {
    setBusy(true);
    inputMessage("Opening saved episode…");
    try {
        const [row, data, file, edits] = await readEpisode(id);
        if (!row || !data || !file) {
            await recent.refresh();
            throw new Error("This recording is no longer saved. Choose the episode again to transcribe it.");
        }
        resetEpisode();
        Object.assign(state, data, { audioSeconds: row.duration, audioFile: file });
        $("audio-label").textContent = file.name;
        $("rss-label").textContent = row.show || "none";
        recording = file;
        episodeUrl = URL.createObjectURL(file);
        artworkUrl = row.art ? URL.createObjectURL(row.art) : null;
        const ep = data.context?.episode;
        player.load({ src: episodeUrl, art: artworkUrl, title: row.title, show: row.show,
            duration: row.duration, date: dateLabel(ep?.pub_date), notes: ep?.show_notes });
        enableEditing(edits);
        renderEpisode();
        player.status(row.warning);
        if (row.position) audio.currentTime = row.position;
        recent.track(row);
        openPlayer();
        audio.play().catch(() => player.status("Press Play to start the saved audio."));
    } catch (error) {
        inputMessage(error.message);
    } finally {
        setBusy(false);
    }
}

async function saveCover(url) {
    if (!url) return null;
    try {
        const r = await fetch(url, { credentials: "omit", referrerPolicy: "no-referrer", signal: AbortSignal.timeout(4000) });
        if (!r.ok || !/^image\/(jpeg|png|webp)/i.test(r.headers.get("Content-Type"))) return null;
        const size = Number(r.headers.get("Content-Length"));
        if (!size || size > 4 * 1024 * 1024) return null;
        return await r.blob();
    } catch { return null; }
}

function openPlayer() {
    if (state.playSrc) state.playSrc.stop();
    $("studio").hidden = true;
    $("player").hidden = false;
    $("return-player").hidden = false;
    $("return-player").disabled = false;
    document.title = $("player").querySelector("h1").textContent + " · Podcast Transcriber";
    $("player").focus();
    player.refresh();
}
$("return-player").onclick = openPlayer;

function resetEpisode() {
    editSession = null;
    recent.reset();
    player.pause();
    inputMessage("");
    episodePath(null);
    if (artworkUrl) URL.revokeObjectURL(artworkUrl);
    if (episodeUrl) URL.revokeObjectURL(episodeUrl);
    episodeUrl = recording = null;
    exportButton.hidden = true;
    if (state.playSrc) state.playSrc.stop();
    Object.assign(state, { combined: null, audioBuffer16k: null, audioSeconds: 0,
        asrResult: null, diarResult: null, speakerMap: new Map(), chapters: [], chapterSource: null, ads: [], llmResult: null });
    for (const id of ["return-player", "results-card", "ads-card", "chapters-card"]) $(id).hidden = true;
    $("diagnostics").hidden = !!native?.enabled();
    $("search-box").value = "";
    $("hide-ads").checked = false;
    for (const stage of ["decode","asr","diar","llm","chapters","ads"]) setStage(stage, 0, "Idle");
}

function showTranscript() {
    player.transcript(state.combined.turns.map(t => ({
        ...t, speaker_name: state.speakerMap.get(t.speaker)?.name,
    })), "No speech was detected.");
}

function log(msg) {
    const ts = new Date().toLocaleTimeString();
    if (/error|please choose/i.test(msg)) $("diagnostics").open = true;
    const el = $("log-box");
    el.textContent += `[${ts}] ${msg}\n`;
    el.scrollTop = el.scrollHeight;
    console.log(`[podcast-web] ${msg}`);
}

function setStage(stage, pct, label) {
    $(`prog-${stage}`).style.width = `${Math.max(0, Math.min(100, pct * 100)).toFixed(1)}%`;
    $(`status-${stage}`).textContent = label;
    if (stage === "diar") state.diarProgress = pct;
    if (pct < 1 && episodeUrl && (stage !== "diar" || state.asrResult)) {
        const prefix = state.asrResult ? "Transcript ready · " : "";
        player.status(prefix + label);
    }
}

function memSnapshot() {
    if (performance.memory) {
        return {
            usedHeapMB: Math.round(performance.memory.usedJSHeapSize / 1e6),
            totalHeapMB: Math.round(performance.memory.totalJSHeapSize / 1e6),
            limitMB: Math.round(performance.memory.jsHeapSizeLimit / 1e6),
        };
    }
    return null;
}

let q4Choice, tuneDuringLoad = false;
let decoderBatch = DEFAULT_BATCH;
async function detectEnv() {
    const hasGpu = "gpu" in navigator;
    let info = "WebGPU: unavailable (WASM fallback)";
    let details = { webgpu: false, shaderF16: false, crossOriginIsolated: self.crossOriginIsolated };
    const adapter = hasGpu && await navigator.gpu.requestAdapter().catch(() => null);
    if (adapter) {
        const f16 = adapter.features?.has("shader-f16") || false;
        const ai = adapter.info || {};
        const gpuName = [ai.vendor, ai.architecture, ai.description].filter(Boolean).join(" ") || "WebGPU Adapter";
        info = `WebGPU OK (${gpuName}${f16 ? ", shader-f16" : ""}) · COI=${self.crossOriginIsolated}`;
        details = { webgpu: true, shaderF16: f16, gpuName, crossOriginIsolated: self.crossOriginIsolated };
    }
    $("env-badge").textContent = info;
    window.__podcastBench ??= { stages: {}, memory: {} };
    window.__podcastBench.env = details;
    log(info);
    // Readback latency matters even on GPUs without FP16 or subgroups.
    if (adapter) {
        details.readback = { status: "pending", batch: DEFAULT_BATCH };
        benchmarkReadback(adapter).then(result => {
            details.readback = result;
            decoderBatch = result.batch;
        });
    }
    if (details.shaderF16 && (adapter.features.has("subgroups") || adapter.features.has("timestamp-query"))) {
        // Selecting an episode never waits for tuning. The default is ORT
        // until a verified result is available, even on a slow first visit.
        details.q4 = { status: "pending" };
        try {
            const { selectQ4 } = await import("./asr/q4_benchmark.js");
            tuneDuringLoad = !adapter.features.has("subgroups") && desktopWithoutHints(navigator);
            q4Choice = await selectQ4(adapter, verified => { q4Choice = verified; });
            details.q4 = q4Choice;
        } catch {
            details.q4 = { status: "unavailable", kernel: "ort" };
        }
    }
}

function playClipAt(startSec, maxDur = 5.0) {
    if (state.playSrc) {
        try { state.playSrc.stop(); } catch {}
        state.playSrc = null;
    }
    if (!state.audioBuffer16k) {
        if (episodeUrl) state.playSrc = playFileClip(episodeUrl, Math.max(0, startSec), maxDur,
            () => inputMessage("Could not play this preview. Open the episode to listen."));
        return;
    }
    const i0 = Math.max(0, Math.floor(startSec * SAMPLE_RATE));
    const i1 = Math.min(state.audioBuffer16k.length, Math.floor((startSec + maxDur) * SAMPLE_RATE));
    if (i1 <= i0) return;
    if (!state.playCtx) state.playCtx = new AudioContext({ sampleRate: SAMPLE_RATE });
    const buf = state.playCtx.createBuffer(1, i1 - i0, SAMPLE_RATE);
    buf.getChannelData(0).set(state.audioBuffer16k.subarray(i0, i1));
    const src = state.playCtx.createBufferSource();
    src.buffer = buf;
    src.connect(state.playCtx.destination);
    src.start();
    state.playSrc = src;
}

function playSpeakerClip(speakerId) {
    if (!state.combined) return;
    // Find longest turn for this speaker to give a clear 5-second preview
    const spTurns = state.combined.turns.filter((t) => t.speaker === speakerId);
    if (!spTurns.length) return;
    const best = [...spTurns].sort((a, b) => (b.end - b.start) - (a.end - a.start))[0];
    const durSec = Math.min(5.0, Math.max(1.5, best.end - best.start));
    playClipAt(best.start, durSec);
}

function applyChapterTitle(chapter, result) {
    if (!chapter || typeof result?.title !== "string" || !result.title) return;
    // Keep a quick edit visible and use the generated title as its undo target.
    if (beforeQuickEdit.has(chapter)) beforeQuickEdit.set(chapter, result.title);
    else chapter.title = result.title;
    chapter.summary = typeof result.summary === "string" ? result.summary : "";
}

function renderChapters(emptyMessage) {
    const empty = $("enable-chapters").checked ? "Generating chapters…" : "Chapter generation is off.";
    player.setChapters(state.chapters, emptyMessage || empty);
    const card = $("chapters-card");
    const list = $("chapters-list");
    if (!state.chapters || !state.chapters.length) {
        card.hidden = true;
        list.innerHTML = "";
        return;
    }
    list.innerHTML = "";
    for (let i = 0; i < state.chapters.length; i++) {
        const ch = state.chapters[i];
        const row = document.createElement("div");
        row.className = "chapter-row";
        row.innerHTML = `
            <button type="button" class="ch-ts" data-jump="${ch.startTime}">${fmtTime(ch.startTime)}</button>
            <input type="text" class="ch-title" data-ch="${i}" />
            ${ch.is_ad ? `<span class="ad-badge">AD${ch.ad_sponsor ? " · " + ch.ad_sponsor.replace(/</g, "&lt;") : ""}</span>` : ""}
            <button type="button" class="btn-mini" data-ch-play="${ch.startTime}">▶ 5s</button>
            <span class="ch-sum">${(ch.summary || "").replace(/</g, "&lt;")}</span>
        `;
        row.querySelector(".ch-title").value = ch.title || "";
        list.appendChild(row);
    }
    list.querySelectorAll(".ch-title").forEach((inp) => {
        inp.addEventListener("input", (e) => {
            const idx = Number(e.target.dataset.ch);
            if (state.chapters[idx]) quickEdit(state.chapters[idx], "title", e.target.value);
            player.setChapters(state.chapters);
        });
    });
    list.querySelectorAll("[data-ch-play]").forEach((btn) => {
        btn.addEventListener("click", () => playClipAt(Number(btn.dataset.chPlay), 5.0));
    });
    list.querySelectorAll("[data-jump]").forEach((btn) => {
        btn.addEventListener("click", () => {
            const t = Number(btn.dataset.jump);
            const turns = $("transcript-list").querySelectorAll(".turn");
            for (const el of turns) {
                if (Number(el.dataset.start) >= t - 1.0) {
                    el.scrollIntoView({ behavior: "smooth", block: "start" });
                    break;
                }
            }
        });
    });
    card.hidden = false;
}

function renderAds() {
    const card = $("ads-card");
    const list = $("ads-list");
    if (!state.ads || !state.ads.length) {
        card.hidden = true;
        list.innerHTML = "";
        return;
    }
    list.innerHTML = "";
    for (const ad of state.ads) {
        const row = document.createElement("div");
        row.className = "ad-row";
        row.innerHTML = `
            <button type="button" class="ch-ts" data-ad-jump="${ad.start}">${fmtTime(ad.start)}–${fmtTime(ad.end)}</button>
            <span class="ad-badge">${ad.ad_type === "manual" ? "AD" : ad.ad_type === "dai_ad" ? "DAI AD" : "SPONSOR"}${ad.sponsor ? " · " + ad.sponsor.replace(/</g, "&lt;") : ""}</span>
            <span class="muted">(${Math.round(ad.duration)}s)</span>
            <button type="button" class="btn-mini" data-ad-play="${ad.start}">▶ 5s</button>
            <span class="ch-sum">${(ad.reason || "").replace(/</g, "&lt;")}</span>
        `;
        list.appendChild(row);
    }
    list.querySelectorAll("[data-ad-play]").forEach((btn) => {
        btn.addEventListener("click", () => playClipAt(Number(btn.dataset.adPlay), 5.0));
    });
    list.querySelectorAll("[data-ad-jump]").forEach((btn) => {
        btn.addEventListener("click", () => {
            const t = Number(btn.dataset.adJump);
            const turns = $("transcript-list").querySelectorAll(".turn");
            for (const el of turns) {
                if (Number(el.dataset.end) >= t + 0.5) {
                    el.scrollIntoView({ behavior: "smooth", block: "start" });
                    break;
                }
            }
        });
    });
    card.hidden = false;
}

function exportAdsJson() {
    const adSec = Math.round((state.ads || []).reduce((a, x) => a + (x.duration || 0), 0) * 100) / 100;
    const original = state.llmResult?.nativeAdReport;
    const payload = {
        ...original,
        method: editSession && state.ads !== editSession.base.ads ? "edited"
            : original?.method || (state.chapterSource === "embedded" || state.chapterSource === "show-notes"
                ? `published chapters (${state.chapterSource})` : "hybrid (browser WebGPU)"),
        duration: Math.round(state.audioSeconds * 100) / 100,
        failed_candidates: original?.failed_candidates || state.llmResult?.failedAdWindows || [],
        ad_count: (state.ads || []).length,
        ad_seconds: adSec,
        ad_fraction: state.audioSeconds > 0 ? Math.round((adSec / state.audioSeconds) * 10000) / 10000 : 0,
        ads: state.ads || [],
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "ads.json";
    a.click();
}

function renderSpeakersAndTranscript({ namesOnly = false, keepTranscript = false } = {}) {
    if (!state.combined) return;
    $("diagnostics").hidden = false;
    if (namesOnly) player.setSpeakerNames(state.speakerMap);
    else if (!keepTranscript) showTranscript();
    const spIds = [...new Set(state.combined.turns.map((t) => t.speaker))].sort((a, b) => a - b);
    const spContainer = $("speakers-list");
    spContainer.innerHTML = "";

    for (const sp of spIds) {
        if (sp === UNKNOWN) continue;
        const entry = state.speakerMap.get(sp) || { name: `Speaker ${sp}`, role: "unknown", evidence: "" };
        const talkSec = state.diarResult?.talkTime?.[sp] ?? 0;
        const row = document.createElement("div");
        row.className = "speaker-row";
        row.innerHTML = `
            <span class="dot" style="background:${COLORS[sp % COLORS.length]}"></span>
            <span class="sp-id">S${sp}</span>
            <input type="text" class="sp-input" data-sp="${sp}" />
            <span class="sp-role"></span>
            <span class="sp-time">${talkSec.toFixed(1)}s</span>
            <button type="button" class="btn-mini" data-play="${sp}">▶ 5s</button>
            <span class="sp-ev"></span>
        `;
        row.querySelector(".sp-input").value = entry.name;
        row.querySelector(".sp-role").textContent = entry.role || "unknown";
        row.querySelector(".sp-ev").textContent = entry.evidence || "";
        spContainer.appendChild(row);
    }

    spContainer.querySelectorAll(".sp-input").forEach((inp) => {
        inp.addEventListener("input", (e) => {
            const sp = Number(e.target.dataset.sp);
            const cur = state.speakerMap.get(sp) || { name: "", role: "unknown", evidence: "" };
            quickEdit(cur, "name", e.target.value);
            state.speakerMap.set(sp, cur);
            player.setSpeakerNames(state.speakerMap);
            renderTranscriptOnly();
        });
    });
    spContainer.querySelectorAll("[data-play]").forEach((btn) => {
        btn.addEventListener("click", () => playSpeakerClip(Number(btn.dataset.play)));
    });

    renderTranscriptOnly();
    $("results-card").hidden = false;
}

function renderTranscriptOnly() {
    if (!state.combined) return;
    const q = ($("search-box").value || "").trim().toLowerCase();
    const hideAds = $("hide-ads")?.checked ?? false;
    const out = $("transcript-list");
    const html = [];
    const seen = new Set();
    for (const t of state.combined.turns) {
        const name = state.speakerMap.get(t.speaker)?.name || `Speaker ${t.speaker}`;
        const label = speakerLabel(seen, t.speaker, name);
        if (hideAds && t.is_ad) continue;
        if (q && !t.text.toLowerCase().includes(q) && !name.toLowerCase().includes(q)) continue;
        const color = t.speaker === UNKNOWN ? "inherit" : COLORS[t.speaker % COLORS.length];
        let adBadges = "";
        if (t.is_ad && t.ad) {
            adBadges = `<span class="ad-badge">AD · ${(t.ad.sponsor || "Sponsor").replace(/</g, "&lt;")}</span>`;
        } else if (t.ad_spans?.length) {
            adBadges = t.ad_spans
                .map((s) => `<span class="ad-badge">AD ${fmtTime(s.start)}–${fmtTime(s.end)} · ${(s.sponsor || "Sponsor").replace(/</g, "&lt;")}</span>`)
                .join(" ");
        }
        html.push(
            `<div class="turn${t.is_ad ? " turn-ad" : ""}" data-start="${t.start}" data-end="${t.end}">
                <div class="turn-head">
                    <span class="ts">${fmtTime(t.start)}</span>
                    <span class="spk" style="color:${color}">${label.replaceAll("&", "&amp;").replaceAll("<", "&lt;")}</span>
                    ${adBadges}
                </div>
                <div class="turn-text">${t.text.replaceAll("&", "&amp;").replaceAll("<", "&lt;")}</div>
            </div>`,
        );
    }
    out.innerHTML = html.join("");
}

async function loadSample(slug) {
    log(`Loading local sample "${slug}"...`);
    const [audioResp, rssResp] = await Promise.all([
        fetch(`/samples/${slug}/episode.mp3`),
        fetch(`/samples/${slug}/feed.xml`),
    ]);
    if (!audioResp.ok) throw new Error(`Failed to fetch sample audio: ${audioResp.status}`);
    const audioBuf = await audioResp.blob();
    resetEpisode();
    state.context = null;
    $("rss-label").textContent = "none";
    state.audioFile = new File([audioBuf], `${slug}/episode.mp3`, { type: "audio/mpeg" });
    $("audio-label").textContent = `${slug}/episode.mp3 (${(audioBuf.size / 1e6).toFixed(1)} MB)`;

    if (rssResp.ok) {
        const xml = await rssResp.text();
        state.context = parseRssXml(xml);
        $("rss-label").textContent = `${state.context.show.title} — ${state.context.episode.title}`;
        log(`Parsed RSS: ${state.context.show.title} — ${state.context.episode.title}`);
    }
}

async function loadNano(asrDir, { autoQ4 = true }, bench, signal) {
    if (!signal) setStage("asr", 0.05, "Loading transcription model…");
    const tAsrLoad0 = performance.now();
    const { Transcriber } = await import("./asr/asr.js");
    const initialQ4 = q4Choice;
    const transcriber = await Transcriber.load({
        base: "./",
        dir: asrDir,
        signal,
        // The benchmark may finish while the model files are loading.
        get q4Choice() {
            if (!autoQ4) return undefined;
            return tuneDuringLoad ? q4Choice : initialQ4;
        },
        parallelAlignment: decoderBatch === SLOW_BATCH,
        onProgress: (loaded, total) => {
            if (signal?.aborted || bench.error || bench !== window.__podcastBench) return;
            if (total > 0) setStage("asr", 0.05 + 0.15 * (loaded / total), `Loading Nano Q4: ${(loaded / 1e6).toFixed(0)}/${(total / 1e6).toFixed(0)} MB`);
        },
    });
    // Freeze the choice for both the preview and the full transcript.
    if (transcriber.gpuDecoder) transcriber.gpuDecoder.batch = decoderBatch;
    return { transcriber, asrLoadMs: performance.now() - tAsrLoad0 };
}

async function transcribeAudio(dec, loaded, bench, tTotal0, deferGpu, { prefetch, decoderSlots }, onPartial, language, profileAsr) {
    const { transcriber, asrLoadMs, opening } = await loaded;
    try {
        log(`ASR loaded: device=${transcriber.device}, decoder=${transcriber.decoderDevice}, encoder=${transcriber.encoderFile}, source=${transcriber.source} (fetch ${(transcriber.loadMs / 1000).toFixed(1)}s, init ${(transcriber.initMs / 1000).toFixed(1)}s)`);

        const reuse = opening && sameOpening(opening, dec.pcm);
        // Release the preview buffer before the much longer full pass.
        if (opening) opening.pcm = null;
        const preview = bench.stages.preview;
        if (preview) {
            preview.verified = !!reuse;
            if (!reuse) player.transcript();
        }
        const resume = performance.now();
        const tAsrRun0 = reuse ? opening.start : resume;
        const audioWaitMs = reuse ? opening.waitMs + resume - opening.end : 0;
        let firstWordsMs = preview && reuse ? preview.firstWordsMs + tTotal0 - tAsrRun0 : null;
        function append(seg) {
            if (!seg.words?.length) return;
            firstWordsMs ??= performance.now() - tAsrRun0;
            player.append(seg);
        }
        // The last group may have finished after the full decode. It is
        // already transcribed, but it has not yet appeared in the reader.
        if (reuse) opening.segments.slice(opening.shown).forEach(append);
        let doneSec = 0;
        const segments = await transcriber.transcribe(dec.pcm, {
            prefetch,
            decoderSlots,
            opening: reuse ? opening.segments : undefined,
            language: language === "auto" ? null : language,
            mode: "verbatim",
            timestamps: true,
            onSegment: (seg, segments) => {
                onPartial(segments);
                append(seg);
                doneSec = Math.max(doneSec, seg.end);
                const frac = Math.min(1, doneSec / Math.max(1, dec.duration));
                const elapsed = (performance.now() - tAsrRun0 - audioWaitMs) / 1000;
                const remaining = Math.ceil(elapsed * (1 - frac) / Math.max(frac, 0.001));
                const eta = elapsed >= 5 && remaining > 0 ? ` · about ${fmtTime(remaining)} left for speech` : "";
                const backend = transcriber.device === "wasm" ? " (CPU)" : "";
                const speakers = state.diarProgress >= 1 ? "Speakers separated"
                    : deferGpu && transcriber.device === "webgpu" ? "Speaker labels after transcription"
                    : `Separating speakers ${Math.floor(state.diarProgress * 100)}%`;
                setStage("asr", 0.2 + 0.8 * frac, `Transcribing${backend} · ${fmtTime(doneSec)} / ${fmtTime(dec.duration)}${eta} · ${speakers}`);
            },
        });
        const asrRunMs = performance.now() - tAsrRun0;
        const profile = profileAsr(segments, asrRunMs - audioWaitMs, tAsrRun0);
        const words = segments.flatMap((s) => s.words || []);
        const asrRtf = dec.duration / Math.max(0.01, asrRunMs / 1000);
        state.asrResult = { segments, words, device: transcriber.device, decoderDevice: transcriber.decoderDevice };
        const languages = [...new Set(segments.map(s => s.language).filter(Boolean))];
        const summary = languages.length ? " · " + languages.map(code => languageNames.of(code)).join(", ") : "";
        setStage("asr", 1, `${words.length.toLocaleString()} words in ${(asrRunMs / 1000).toFixed(1)}s (${asrRtf.toFixed(1)}x RT)${summary}`);
        bench.stages.asr = {
            language, languages,
            runStartMs: Math.round(tAsrRun0 - tTotal0),
            device: transcriber.device,
            decoderDevice: transcriber.decoderDevice,
            decoderKernel: transcriber.gpuDecoder?.fast ? "subgroup32" : transcriber.decoderDevice,
            decoderBatch: transcriber.gpuDecoder?.batch,
            decoderSlots: Math.max(1, ...segments.map(s => s.timing?.decoderSlots ?? 1)),
            encoderFile: transcriber.encoderFile,
            encoderKernel: transcriber.encoderKernel,
            encoderAttention: transcriber.encoderAttention,
            source: transcriber.source,
            fetchMs: transcriber.loadMs,
            initMs: transcriber.initMs,
            releasedWeightBytes: transcriber.releasedWeightBytes,
            firstWordsMs,
            firstWordsFromStartMs: firstWordsMs == null ? null : tAsrRun0 - tTotal0 + firstWordsMs,
            opening: reuse ? "reused" : opening ? "mismatch" : "none",
            openingChunks: reuse ? opening.segments.length : 0,
            audioWaitMs,
            profile,
            loadMs: Math.round(asrLoadMs),
            runMs: Math.round(asrRunMs),
            rtf: Math.round(asrRtf * 10) / 10,
            wordCount: words.length,
        };
        const seconds = ms => (ms / 1000).toFixed(2) + "s";
        const startup = bench.stages.startup;
        if (startup) {
            startup.transcriptionMs = startup.pipelineStartMs + (tAsrRun0 - tTotal0);
            const first = bench.stages.asr.firstWordsFromStartMs;
            startup.firstWordsMs = first == null ? null : startup.pipelineStartMs + first;
            const wordsAt = startup.firstWordsMs == null ? "" : `, first words ${seconds(startup.firstWordsMs)}`;
            log(`From selection · episode ${seconds(startup.downloadMs)}, Nano ready ${seconds(startup.modelReadyMs)}, transcription started ${seconds(startup.transcriptionMs)}${wordsAt}`);
        }
        bench.memory.afterAsr = memSnapshot();
        const { decoderKernel, decoderSlots: width, firstWordsFromStartMs } = bench.stages.asr;
        if (firstWordsFromStartMs != null) log(`First words after ${seconds(firstWordsFromStartMs)} including startup`);
        if (opening) log(reuse
            ? `Verified ${opening.segments.length} opening chunks · ${seconds(audioWaitMs)} waiting for the rest of the audio`
            : "Opening audio differed · Reprocessed from the full recording");
        const batch = transcriber.gpuDecoder ? `, ${transcriber.gpuDecoder.batch} tokens/read` : "";
        log(`Nano · ${segments.length} chunks · features ${seconds(profile.featuresMs)}, encoder ${seconds(profile.encoderMs)} (${transcriber.encoderKernel}), decoder ${seconds(profile.decoderMs)} (${decoderKernel}, width ${width}${batch}), alignment ${seconds(profile.alignmentMs)}, other ${seconds(profile.otherMs)}`);
        if (profile.prefetchedChunks) log(`Prepared ${profile.prefetchedChunks} chunks ahead · ${seconds(profile.prefetchedMs)} of feature extraction overlapped transcription`);
        log(`ASR done: ${words.length} words in ${(asrRunMs / 1000).toFixed(1)}s (${asrRtf.toFixed(1)}x RT). Releasing ASR WebGPU buffers...`);
        player.status(state.diarProgress < 1 ? "Transcript ready · Finishing speaker separation…" : "Transcript ready · Assigning speakers…");
        return words;
    } finally {
        await transcriber.dispose();
    }
}

async function runPipeline(cover = "", { id = null, optimizeStep = false, autoDiarKernels = true, selection, ...asrOptions } = {}) {
    if (!state.audioFile) {
        inputMessage("Choose an audio file or a local episode first.");
        return;
    }
    if ($("run-btn").disabled) return;
    resetEpisode();
    setBusy(true);
    const bench = window.__podcastBench = selection?.bench ?? { env: window.__podcastBench?.env };
    bench.startedAt = new Date().toISOString();
    bench.stages = {};
    bench.memory = { start: memSnapshot() };
    const tTotal0 = performance.now();
    const controller = new AbortController();
    let embeddings, naming;

    if (selection) {
        bench.stages.startup = selection.timings;
        selection.timings.pipelineStartMs = tTotal0 - selection.started;
    }
    let pendingNano;
    try {
        const media = await episodeMedia(state.audioFile);
        const ep = state.context?.episode;
        const save = $("save-episode").checked;
        const artwork = save && (media.cover || saveCover(cover));
        player.load({
            ...media, title: ep?.title || state.audioFile.name, show: state.context?.show?.title,
            art: media.art || cover, date: dateLabel(ep?.pub_date), notes: ep?.show_notes,
        });
        openPlayer();
        function usePublishedChapters(chapters, source) {
            state.chapters = chapters;
            state.chapterSource = source;
            renderChapters();
            const count = chapters.length;
            const label = source === "embedded" ? "the MP3" : "show notes";
            setStage("chapters", 1, `${count} chapters from ${label}`);
            bench.stages.chapters = { source, count, chapters };
            log(`Using ${count} chapters from ${label}. Skipping chapter generation.`);
        }
        if (media.chapters) usePublishedChapters(media.chapters, "embedded");
        // 0. Audio decode
        setStage("decode", 0.2, "Decoding audio to 16 kHz mono...");
        let dirs = selection?.dirs;
        const modelDirs = () => dirs ??= resolveModelDirs();
        const language = $("speech-language").value;
        const prepared = await prepareAudio(state.audioFile, {
            id3Bytes: media.id3Bytes,
            language: language === "auto" ? null : language,
            prefetch: asrOptions.prefetch,
            decoderSlots: asrOptions.decoderSlots,
            load: async () => selection?.take() ?? loadNano((await modelDirs()).asrDir, asrOptions, bench),
            show: result => {
                const ms = performance.now() - tTotal0;
                const preview = bench.stages.preview ??= { firstWordsMs: ms, words: 0 };
                if (preview.words) preview.secondWordsMs ??= ms;
                preview.words += result.words.length;
                player.append(result);
                player.status("Opening transcript · Decoding the rest of the episode…");
            },
        });
        pendingNano = prepared.early;
        const dec = prepared.dec;
        state.audioBuffer16k = dec.pcm;
        state.audioSeconds = dec.duration;
        setStage("decode", 1, `${fmtTime(dec.duration)} decoded in ${(dec.ms / 1000).toFixed(2)}s`);
        bench.audioSeconds = Math.round(dec.duration * 100) / 100;
        bench.stages.decode = { ms: Math.round(dec.ms) };
        log(`Decoded ${fmtTime(dec.duration)} (${dec.pcm.length.toLocaleString()} samples) in ${(dec.ms / 1000).toFixed(2)}s`);

        if (!media.chapters) {
            const chapters = chaptersFromNotes(ep?.show_notes, dec.duration);
            if (chapters.length) usePublishedChapters(chapters, "show-notes");
        }

        const wantSpeakerId = $("enable-llm").checked;
        const wantChapters = !state.chapterSource && $("enable-chapters").checked;
        const wantAds = $("enable-ads")?.checked ?? false;
        const chapterAds = !!state.chapterSource;
        const wantEmbeddings = wantChapters || wantSpeakerId || (wantAds && !chapterAds);
        const modelId = $("llm-model").value;
        let dpRes = null;
        const llmOptions = {
            context: state.context || { show: {}, episode: {} },
            publishedChapters: state.chapterSource ? state.chapters : [],
            signal: controller.signal,
            modelId,
            onProgress: (msg, frac) => {
                if (!state.asrResult) return;
                if (wantSpeakerId) setStage("llm", frac, msg);
                else if (wantChapters) setStage("chapters", 0.5 + 0.15 * frac, msg);
            },
            onSpeakers(llmRes) {
                if (controller.signal.aborted || state.combined !== combined || bench.stages.speakerId) return;
                for (const s of llmRes.speakers) {
                    state.speakerMap.set(Number(s.id), {
                        name: s.name || `Speaker ${s.id}`,
                        role: s.role || "unknown",
                        evidence: s.evidence || "",
                    });
                }
                const named = llmRes.speakers.filter(s => ["host", "guest"].includes(s.role)).length;
                setStage("llm", 1, llmRes.speakerError ? "Could not identify names · Kept speaker numbers" :
                    `Named ${named} of ${llmRes.speakers.length} voices in ${(llmRes.genMs / 1000).toFixed(1)}s`);
                bench.stages.speakerId = {
                    modelId: llmRes.modelId,
                    compact: llmRes.compact,
                    early: llmRes.early,
                    error: llmRes.speakerError,
                    device: llmRes.device,
                    loadMs: Math.round(llmRes.loadMs),
                    genMs: Math.round(llmRes.genMs),
                    inputTokens: llmRes.inputTokens,
                    outputTokens: llmRes.outputTokens,
                    decodeTokPerSec: llmRes.decodeTokPerSec,
                    proposals: llmRes.speakerProposals,
                    speakers: llmRes.speakers,
                };
                log(`Speaker ID complete: ${llmRes.speakers.map((s) => `S${s.id}=${s.name} (${s.role})`).join(", ")}`);
                renderSpeakersAndTranscript({ namesOnly: true });
                post.namesReadyMs = elapsedPost();
                bench.stages.speakerId.visibleMs = Math.round(performance.now() - tTotal0);
            },
            onChapterProgress: (msg, frac) => setStage("chapters", frac, msg),
            onChapterTitle: (i, title) => {
                if (controller.signal.aborted || dpRes?.chapters !== state.chapters ||
                    !Number.isInteger(i) || !state.chapters[i]) return;
                post.firstTitleMs ??= elapsedPost();
                post.lastTitleMs = elapsedPost();
                applyChapterTitle(state.chapters[i], title);
                player.setChapters(state.chapters);
            },
            onLog: log,
        };

        const webLLM = modelId.startsWith("webllm:");
        let stalled = false, namingReady;
        const joinPrefix = prefixTranscript();
        const prefix = speechPrefix((segments, seconds, separated) => {
            const canName = wantSpeakerId && !naming && webLLM;
            const remaining = dec.duration - seconds;
            if (stalled || dec.duration < 900 || seconds >= dec.duration ||
                (!embeddings && remaining < 90) || !(wantEmbeddings || canName)) return;
            try {
                if (!bench.stages.overlap && speakerStalls(segments.flatMap(s => s.words || []), separated).length) {
                    stalled = true;
                    return;
                }
                const { turns, unchanged } = joinPrefix(segments, separated);
                bench.stages.overlap ??= { startMs: Math.round(performance.now() - tTotal0), seconds };
                if (embeddings) embeddings.update(turns, unchanged);
                else if (wantEmbeddings) embeddings = startChapterEmbeddings(turns, log, new Map([[UNKNOWN, { name: "Unknown speaker" }]]));
                const startNaming = canName && turns.length > 20 && remaining >= 90;
                if (startNaming) {
                    const final = Promise.withResolvers(), chapters = Promise.withResolvers();
                    const result = namingReady.then(finished => {
                        if (!finished || finished.error || controller.signal.aborted || stalled) return null;
                        log("Loading the language model for speaker naming.");
                        return runLlmTasksInBrowser({
                            ...llmOptions, turns: turns.slice(0, -1), doSpeakerId: wantSpeakerId,
                            finalInputs: final.promise, chapterPrompts: chapters.promise,
                        });
                    }).catch(error => {
                        if (controller.signal.aborted) return null;
                        if (bench.stages.speakerId) throw error;
                        log("Early language model work failed. Retrying after transcription. " + error.message);
                        return null;
                    });
                    naming = { result, final, chapters };
                }
            } catch (error) {
                log("Waiting for the complete transcript. " + error.message);
            }
        });

        // Speaker separation needs the full recording. Nano may already have the opening.
        const [{ asrDir, diarDir }, { profileAsr, profileSpeechOverlap }] = await Promise.all([
            modelDirs(), import("./asr/profile.js"),
        ]);
        log(`Model sources: ASR=${asrDir} | Diarize=${diarDir}`);
        const diarMode = $("diar-backend")?.value || "webgpu";
        const deferGpu = diarMode === "transcript-first";
        const diarBackend = diarMode === "wasm" ? "wasm" : "webgpu";
        const stepMode = diarMode === "fused" ? "fused" : optimizeStep;
        const streamScores = wantEmbeddings && !deferGpu && dec.duration >= 900 &&
            canOverlapSpeech(navigator);
        setStage("diar", 0.01, "Loading speaker model…");
        const result = await runSpeechTasks(
            dec.pcm, { dir: diarDir, backend: diarBackend, deferGpu, optimizeStep: stepMode, autoDiarKernels, streamScores },
            speakers => {
                speakers.then(result => prefix.speakers(result.diarRes));
                const loaded = pendingNano ?? selection?.take() ?? loadNano(asrDir, asrOptions, bench);
                pendingNano = null; // transcribeAudio owns disposal from here
                const transcription = transcribeAudio(dec, loaded, bench, tTotal0, deferGpu, asrOptions, prefix.transcript, language, profileAsr);
                // BGE uses the CPU. Wait for a GPU slot before adding WebLLM
                // to the two speech models, which can exhaust device memory.
                namingReady = Promise.race([speakers, transcription]).catch(() => null);
                return transcription;
            },
            (msg, frac, scores) => {
                setStage("diar", frac, msg);
                if (scores) prefix.speakers(scores);
            },
            err => {
                stalled = true;
                embeddings?.cancel();
                log(`Speaker worker unavailable (${err.message}). Retrying after transcription.`);
            },
        );
        const { words, diarRes, loadMs: diarLoadMs, runMs: diarRunMs } = result;
        const diarRtf = dec.duration / Math.max(0.01, diarRunMs / 1000);
        state.diarResult = diarRes;
        const spkSummary = Object.entries(diarRes.talkTime).map(([k, v]) => `S${k}=${v}s`).join(", ");
        setStage("diar", 1, `${Object.keys(diarRes.talkTime).length} speakers (${diarRes.segments.length} segs) in ${(diarRunMs / 1000).toFixed(1)}s (${diarRtf.toFixed(1)}x RT)`);
        bench.stages.diarize = {
            runStartMs: Math.round(result.runStart - performance.timeOrigin - tTotal0),
            backend: result.backend,
            requestedMode: diarMode,
            profile: diarRes.profile,
            stepFile: result.stepFile,
            startup: result.startup,
            recovery: result.recovery,
            loadMs: Math.round(diarLoadMs),
            runMs: Math.round(diarRunMs),
            rtf: Math.round(diarRtf * 10) / 10,
            segments: diarRes.segments.length,
            talkTime: diarRes.talkTime,
        };
        bench.memory.afterDiarize = memSnapshot();
        if (result.backend === "webgpu" && diarRes.profile) log(`Nemotron · ${diarRes.profile.stepGraph} graph · ${(diarRes.profile.stepMs / 1000).toFixed(2)}s of speaker inference`);
        const overlap = profileSpeechOverlap(bench.stages.asr, bench.stages.diarize);
        bench.stages.speechOverlap = overlap;
        if (overlap) {
            const { encoderOverlapMs, speakerTailMs, transcriptTailMs } = overlap;
            const last = speakerTailMs > 0 ? "Speaker inference" : "Transcription";
            log(`Encoder and speaker inference overlapped for ${(encoderOverlapMs / 1000).toFixed(2)}s. ${last} finished ${(Math.max(speakerTailMs, transcriptTailMs) / 1000).toFixed(2)}s later.`);
        }
        if (diarRes.profile?.gpuWaitMs > 0) {
            log(`Transcript first · Speaker model waited ${(diarRes.profile.gpuWaitMs / 1000).toFixed(2)}s for Nano to release the GPU.`);
        }
        log(`Diarization done: ${spkSummary} in ${(diarRunMs / 1000).toFixed(1)}s (${diarRtf.toFixed(1)}x RT).`);

        // 3. Combine (pure JS)
        const tComb0 = performance.now();
        const combined = combineTranscript(words, diarRes);
        const combMs = performance.now() - tComb0;
        state.combined = combined;
        state.speakerMap = new Map();
        if (combined.turns.some(t => t.speaker === UNKNOWN)) {
            state.speakerMap.set(UNKNOWN, { name: "Unknown speaker", role: "unknown", evidence: "" });
        }
        for (const sp of Object.keys(diarRes.talkTime).map(Number)) {
            state.speakerMap.set(sp, { name: `Speaker ${sp}`, role: "unknown", evidence: "" });
        }
        bench.stages.combine = { ms: Math.round(combMs), turns: combined.turns.length, smoothed: combined.smoothed };
        log(`Combined into ${combined.turns.length} turns in ${combMs.toFixed(0)} ms (${combined.smoothed} smoothed)`);
        renderSpeakersAndTranscript();

        // 4a. Shared BGE-small beat embeddings (reused by chapters, DAI speaker masking, and opt-in external ads)
        if (!state.chapterSource) renderChapters();
        renderAds();

        const postStart = performance.now();
        const post = bench.stages.postprocess = {};
        const elapsedPost = () => Math.round(performance.now() - postStart);
        if (result.recovery) embeddings?.cancel();
        let embedError = null;
        const embedPromise = wantEmbeddings
            ? (async () => {
                if (wantChapters) setStage("chapters", 0.05, "Loading BGE-small embedder...");
                else if (wantAds && !chapterAds) setStage("ads", 0.1, "Loading beat embedder...");
                return embedBeatsInBrowser({
                    turns: combined.turns,
                    early: result.recovery ? null : embeddings,
                    speakerMap: state.speakerMap,
                    onProgress: (msg, frac) => {
                        if (wantChapters) setStage("chapters", 0.5 * frac, msg);
                        else if (wantAds && !chapterAds) setStage("ads", 0.1 + 0.6 * frac, msg);
                    },
                    onLog: log,
                });
            })().catch(err => {
                embedError = err;
                log(`Beat embeddings unavailable: ${err.message}`);
                return null;
            })
            : Promise.resolve(null);

        const sponsors = extractShowNotesSponsors(state.context);
        const adClassifierPromise = (wantSpeakerId || (wantAds && !chapterAds))
            ? embedPromise.then(async (embedded) => {
                if (!embedded?.beats?.length || !embedded.embeddings?.length) return null;
                const tCls0 = performance.now();
                const res = await classifyAdsFromBeats({
                    beats: embedded.beats,
                    turns: combined.turns,
                    embeddings: embedded.embeddings,
                    dim: embedded.dim,
                    pcm16k: dec.pcm,
                    duration: dec.duration,
                    showTitle: state.context?.show?.title || "",
                    sponsors,
                });
                return { ...res, ms: Math.round(performance.now() - tCls0) };
            }).catch(err => {
                log(`Ad classifier unavailable: ${err.message}`);
                return null;
            })
            : Promise.resolve(null);

        // The classifier is the last PCM consumer. Keep the Web Audio fallback
        // only if the local recording isn't available for review clips.
        adClassifierPromise.then(result => {
            if (result) post.adScanMs = result.ms;
            const audio = $("player").querySelector("audio");
            if (episodeUrl && audio?.readyState >= 1 && !audio.error && state.audioBuffer16k === dec.pcm) {
                bench.stages.decode.releasedPcmBytes = dec.pcm.byteLength;
                state.audioBuffer16k = dec.pcm = null;
            }
        });
        let adsTask = Promise.resolve();
        if (chapterAds) {
            const sourceLabel = state.chapterSource === "embedded" ? "the MP3" : "show notes";
            state.ads = adsFromPublishedChapters(state.chapters, dec.duration);
            tagTurnsAndChaptersWithAds(combined.turns, state.chapters, state.ads, dec.duration);
            const adSec = state.ads.reduce((a, x) => a + x.duration, 0);
            setStage("ads", 1, state.ads.length
                ? `${state.ads.length} ad(s) from ${sourceLabel} (${Math.round(adSec)}s)`
                : `0 ads in chapters from ${sourceLabel}`);
            bench.stages.ads = {
                source: state.chapterSource,
                candidates: state.chapters.length,
                failedCandidates: [],
                count: state.ads.length,
                adSeconds: Math.round(adSec * 10) / 10,
                ads: state.ads,
            };
            log(`Using ${state.ads.length} ad(s) from ${sourceLabel} chapters (${adSec.toFixed(0)}s total).`);
            renderAds();
            renderChapters();
            renderTranscriptOnly();
        } else if (wantAds) {
            setStage("ads", 0.15, "Classifying external ads...");
            adsTask = adClassifierPromise.then(clsRes => {
                if (!clsRes) {
                    setStage("ads", 1, "Ad classifier unavailable");
                    return;
                }
                state.ads = clsRes.ads;
                tagTurnsAndChaptersWithAds(combined.turns, state.chapters, state.ads, dec.duration);
                const adSec = state.ads.reduce((a, x) => a + x.duration, 0);
                setStage("ads", 1, state.ads.length
                    ? `${state.ads.length} external ad(s) (${Math.round(adSec)}s)`
                    : "0 external ads");
                bench.stages.ads = {
                    method: "classifier",
                    daiSpans: clsRes.daiSpans.length,
                    ms: clsRes.ms,
                    failedCandidates: [],
                    count: state.ads.length,
                    adSeconds: Math.round(adSec * 10) / 10,
                    ads: state.ads,
                };
                log(`External ads classified in ${clsRes.ms}ms: ${state.ads.length} ad(s) (${adSec.toFixed(0)}s total)`);
                renderAds();
                renderChapters();
                renderTranscriptOnly();
            });
        } else {
            setStage("ads", 1, "Skipped");
        }

        // The CPU can find chapter boundaries while the GPU loads and identifies speakers.
        async function prepareChapters() {
            if (!wantChapters) {
                if (!state.chapterSource) setStage("chapters", 1, "Skipped");
                return [];
            }
            const embedded = await embedPromise;
            if (!embedded) throw embedError || new Error("Chapter embeddings failed");
            dpRes = segmentChaptersFromBeats({ ...embedded, totalDuration: dec.duration });
            post.chapterReadyMs = elapsedPost();
            state.chapters = dpRes.chapters;
            if (state.ads.length) tagTurnsAndChaptersWithAds(combined.turns, state.chapters, state.ads, dec.duration);
            renderChapters();
            log(
                `BGE-small DP found ${dpRes.chapters.length} chapters ` +
                `(lam=${dpRes.chosenLam}, var=${dpRes.varEp}, ${dpRes.beatCount} beats, ` +
                `embed ${(dpRes.embedRunMs / 1000).toFixed(1)}s, DP ${dpRes.dpMs.toFixed(0)}ms)`,
            );
            setStage("chapters", 0.5, `${dpRes.chapters.length} chapters found · Preparing titles…`);
            return buildChapterTitlePrompts(dpRes.chapters, dec.duration, state.context);
        }
        const chapterPrompts = prepareChapters();

        // 4b. Single-load WebGPU LLM Worker for Speaker ID (with DAI masking) + per-chapter titling
        if (naming || wantSpeakerId || wantChapters) {
            if (wantSpeakerId) setStage("llm", 0.05, naming ? "Checking speaker names…" : `Loading ${modelId}...`);
            else setStage("llm", 1, "Skipped");

            let speakerTurns = combined.turns;
            let daiMasked = false;
            if (wantSpeakerId) {
                const clsRes = await adClassifierPromise;
                if (clsRes?.daiSpans?.length) {
                    const masked = await maskDaiTurnsForSpeakerId(combined.turns, clsRes.daiSpans, dec.duration);
                    if (masked.maskedTurnCount > 0) {
                        speakerTurns = masked.turns;
                        daiMasked = true;
                        const promoNote = masked.maskedSpeakers.length
                            ? ` (promo voices: ${masked.maskedSpeakers.map(s => `S${s}`).join(", ")})`
                            : "";
                        log(`DAI mask excluded ${masked.maskedTurnCount} turn(s)${promoNote} before Speaker ID.`);
                    }
                    bench.stages.daiMask = {
                        daiSpans: clsRes.daiSpans.length,
                        maskedTurns: masked.maskedTurnCount,
                        maskedSpeakers: masked.maskedSpeakers,
                        ms: clsRes.ms,
                    };
                }
            }

            const generate = () => runLlmTasksInBrowser({
                ...llmOptions, turns: speakerTurns, doSpeakerId: wantSpeakerId, chapterPrompts, adPrompts: [],
            });
            let generation;
            if (naming) {
                naming.final.resolve({ turns: speakerTurns, recovery: result.recovery || stalled || daiMasked, adPrompts: [] });
                naming.chapters.resolve(chapterPrompts);
                generation = naming.result.then(value => value || generate());
            } else {
                generation = generate();
            }
            // If generation fails early, let segmentation finish so clickable chapters survive.
            const [outcome] = await Promise.allSettled([generation, chapterPrompts, adsTask]);
            if (outcome.status === "rejected") throw outcome.reason;
            const llmRes = outcome.value;
            state.llmResult = llmRes;
            Object.assign(post, llmRes.generation, { modelLoadMs: Math.round(llmRes.loadMs) });

            if (wantChapters && dpRes && state.chapters === dpRes.chapters) {
                for (let i = 0; i < state.chapters.length; i++) {
                    applyChapterTitle(state.chapters[i], llmRes.chapterTitles?.[i]);
                }
                if (state.ads.length) tagTurnsAndChaptersWithAds(combined.turns, state.chapters, state.ads, dec.duration);
                const chTotalMs = dpRes.embedLoadMs + dpRes.embedRunMs + dpRes.dpMs + (llmRes.chapterGenMs || 0);
                setStage("chapters", 1, `${state.chapters.length} chapters in ${(chTotalMs / 1000).toFixed(1)}s (lam=${dpRes.chosenLam})`);
                bench.stages.chapters = {
                    source: "generated",
                    count: state.chapters.length,
                    chosenLam: dpRes.chosenLam,
                    varEp: dpRes.varEp,
                    beatCount: dpRes.beatCount,
                    embedWorkers: dpRes.embedWorkers,
                    reusedBeats: dpRes.reusedBeats || 0,
                    embedLoadMs: Math.round(dpRes.embedLoadMs),
                    embedRunMs: Math.round(dpRes.embedRunMs),
                    dpMs: Math.round(dpRes.dpMs),
                    titleGenMs: Math.round(llmRes.chapterGenMs || 0),
                    titleTokens: llmRes.chapterTokens || 0,
                    chapters: state.chapters.map((c) => ({ startTime: c.startTime, title: c.title, summary: c.summary })),
                };
                renderChapters();
            }
            bench.memory.afterLlm = memSnapshot();
        } else {
            setStage("llm", 1, "Skipped");
            await adsTask;
        }

        post.totalMs = elapsedPost();
        const warnings = [];
        if (result.recovery?.status === "unresolved") {
            warnings.push("Speaker separation was incomplete. Uncertain passages are marked Unknown speaker.");
        }
        const hint = languageHint(state.context);
        const { languages = [] } = bench.stages.asr ?? {};
        if (language === "auto" && hint.code && !hint.supported) {
            warnings.push("The feed reports an unsupported language. Check the transcript before using it.");
        } else if (language === "auto" && !languages.length) {
            warnings.push("Language unclear. Check the transcript or select the language manually.");
        } else if (language === "auto" && hint.supported && !languages.includes(hint.code)) {
            warnings.push("Speech differs from the feed language. Used " + languages.join(", ") + ".");
        }
        const missed = bench.stages.ads?.failedCandidates?.length;
        if (missed) warnings.push(`Ad detection incomplete. Could not check ${missed} of ${bench.stages.ads?.candidates ?? missed} passages.`);
        const base = episodeBase();
        const early = editHistory(base, draftEpisode(base));
        early.replace(draftEpisode(state));
        const changes = early.changed ? early.serialize() : undefined;
        if (save) {
            const start = performance.now();
            try {
                const row = { id: id || crypto.randomUUID(), title: ep?.title || state.audioFile.name,
                    show: state.context?.show?.title, processedAt: Date.now(), size: state.audioFile.size,
                    art: await artwork, duration: dec.duration, position: audio.ended ? 0 : Math.floor(audio.currentTime),
                    warning: warnings.join(" ") };
                await saveEpisode(row, { ...base, context: state.context, chapterSource: state.chapterSource,
                    diarResult: { talkTime: state.diarResult.talkTime } }, state.audioFile, changes);
                recent.track(row);
                await recent.refresh();
                bench.stages.save = { ms: Math.round(performance.now() - start) };
            } catch (error) {
                log("Episode history unavailable: " + error.message);
                warnings.push("Could not save this episode in your browser. Export the results before leaving.");
            }
        }
        enableEditing(changes, undefined, base);
        player.status(warnings.join(" "));
        const totalMs = performance.now() - tTotal0;
        bench.totalMs = Math.round(totalMs);
        if (selection) {
            bench.fromSelectionMs = Math.round(totalMs + selection.timings.pipelineStartMs);
            log(`Including episode download · ${(bench.fromSelectionMs / 1000).toFixed(2)}s from selection`);
        }
        bench.done = true;
        bench.transcriptPreview = combined.turns.slice(0, 5).map((t) => ({
            start: t.start,
            speaker: state.speakerMap.get(t.speaker)?.name || `Speaker ${t.speaker}`,
            text: t.text.slice(0, 200),
        }));
        log(`ALL DONE in ${(totalMs / 1000).toFixed(1)}s!`);
    } catch (err) {
        if (bench.stages.preview && !bench.stages.preview.verified) player.transcript();
        player.status(`Processing stopped. ${err.message || err} Use Open episode to try again.`);
        if (!state.chapters.length) player.setChapters([], "Chapters unavailable.");
        bench.error = errorDetails(err);
        log(`ERROR: ${err?.message || err}`);
        console.error(err);
    } finally {
        controller.abort();
        embeddings?.cancel();
        pendingNano?.then(({ transcriber }) => transcriber.dispose()).catch(() => {});
        setBusy(false);
    }
}

// Wire UI
$("audio-file").addEventListener("change", (e) => {
    const f = e.target.files?.[0];
    if (!f) return;
    const replace = state.audioFile || state.combined;
    resetEpisode();
    if (replace) {
        state.context = null;
        $("rss-file").value = "";
        $("rss-label").textContent = "none";
        showHint(null);
    }
    state.audioFile = f;
    $("audio-label").textContent = `${f.name} (${(f.size / 1e6).toFixed(1)} MB)`;
});

$("rss-file").addEventListener("change", async (e) => {
    const f = e.target.files?.[0];
    if (!f) return;
    const xml = await f.text();
    const epQuery = $("rss-episode")?.value || "";
    let context;
    try { context = parseRssXml(xml, epQuery); }
    catch (err) { inputMessage(err.message); return; }
    resetEpisode();
    state.context = context;
    showHint(context);
    $("rss-label").textContent = `${state.context.show.title} — ${state.context.episode.title}`;
    log(`Loaded RSS file: ${state.context.show.title} — ${state.context.episode.title}`);
});

let native;
function startProcessing(cover, id, selection) {
    if (!native?.enabled()) return runPipeline(cover, { id, selection });
    if (!state.audioFile) {
        inputMessage("Choose a recording first.");
        $("input-message").scrollIntoView({ block: "nearest" });
        return;
    }
    if ($("run-btn").disabled) return;
    resetEpisode();
    return native.start(state.audioFile, state.context);
}

setupFeed({
    setBusy,
    recent, play: playRecent,
    prepare(signal, onReady) {
        if (native?.enabled()) return;
        const bench = { env: window.__podcastBench?.env };
        const dirs = resolveModelDirs();
        const model = prepareSelectedModel(async () => {
            const { asrDir } = await dirs;
            signal.throwIfAborted();
            const loaded = await loadNano(asrDir, {}, bench, signal);
            if (!signal.aborted) onReady();
            return loaded;
        }, signal);
        return { ...model, dirs, bench };
    },
    transcribe(file, context, cover, id, selection) {
        state.audioFile = file;
        state.context = context;
        $("audio-label").textContent = file.name;
        $("rss-label").textContent = context.show.title + " — " + context.episode.title;
        return startProcessing(cover, id, selection);
    },
});

$("load-sample-btn").addEventListener("click", async () => {
    try {
        setBusy(true);
        await loadSample($("sample-select").value);
        $("new-episode").open = true;
        $("new-episode").scrollIntoView({ block: "nearest" });
    } catch (e) {
        inputMessage(e.message);
    } finally {
        setBusy(false);
    }
});

$("run-btn").addEventListener("click", () => startProcessing());
$("search-box").addEventListener("input", renderTranscriptOnly);
$("hide-ads")?.addEventListener("change", renderTranscriptOnly);
$("export-md-btn").addEventListener("click", () => exportMarkdown(state));
$("export-chapters-btn").addEventListener("click", () => exportChaptersJson(state));
$("export-ads-btn")?.addEventListener("click", exportAdsJson);

// Expose helper for automated browser testing
if (localServer) window.__runSample = async (slug, {
    enableLlm = true, enableChapters = true, enableAds = false,
    modelId = "webllm:Qwen3-1.7B-q4f16_1-MLC", diarBackend = "webgpu",
    prefetch = true, appleQ4, autoQ4 = appleQ4 ?? true, decoderSlots, optimizeStep = false, autoDiarKernels = true,
} = {}) => {
    $("enable-llm").checked = enableLlm;
    if ($("enable-chapters")) $("enable-chapters").checked = enableChapters;
    if ($("enable-ads")) $("enable-ads").checked = enableAds;
    $("llm-model").value = modelId;
    if ($("diar-backend")) $("diar-backend").value = diarBackend;
    await loadSample(slug);
    await runPipeline("", { prefetch, autoQ4, decoderSlots, optimizeStep, autoDiarKernels });
    return window.__podcastBench;
};

function setupLocalLibrary() {
    const controls = $("sample-controls"), select = $("sample-select");
    const status = $("sample-status"), retry = $("retry-samples");
    const urlEpisode = () => new URLSearchParams(location.search).get("episode");
    let selected, summaryRequest, listRequest;

    async function fetchSamples(query, signal) {
        const timeout = AbortSignal.timeout(query ? 15000 : 60000);
        const response = await fetch("/api/samples" + query, {
            signal: AbortSignal.any?.([signal, timeout]) ?? signal,
        });
        if (!response.ok) throw new Error();
        return response.json();
    }

    select.onchange = () => {
        selected = select.value;
        $("open-saved").hidden = select.selectedOptions[0]?.dataset.ready !== "true";
    };

    function listState(message, failed = false) {
        status.hidden = !message;
        status.textContent = message;
        retry.hidden = !failed;
        select.hidden = $("load-sample-btn").hidden = !!message;
        if (message) {
            select.replaceChildren();
            $("open-saved").hidden = true;
        }
    }

    async function loadList() {
        listRequest?.abort();
        listState("Loading local episodes…");
        if (!controls.open) return;
        listRequest = new AbortController();
        const { signal } = listRequest;
        try {
            const samples = await fetchSamples("", signal);
            if (signal.aborted || !controls.open) return;
            if (!Array.isArray(samples)) throw new Error();
            if (!samples.length) return listState("No local episodes found.", true);

            const options = document.createDocumentFragment();
            for (const sample of samples) {
                if (!sample.slug || typeof sample.slug !== "string") throw new Error();
                const option = new Option(sample.label, sample.slug);
                option.dataset.ready = String(sample.ready);
                option.selected = sample.slug === selected;
                options.append(option);
            }
            select.replaceChildren(options);
            listState("");
            select.onchange();
        } catch {
            if (!signal.aborted) listState("Could not load the local library.", true);
        }
    }
    controls.ontoggle = retry.onclick = loadList;

    return async function refresh(openId) {
        // Native completion supersedes both startup and any pre-save listing.
        summaryRequest?.abort();
        listRequest?.abort();
        summaryRequest = new AbortController();
        const { signal } = summaryRequest;
        const requested = openId || urlEpisode() || "";
        if (openId) selected = openId;
        if (controls.open) listState("Loading local episodes…");
        try {
            const data = await fetchSamples("?summary=" + encodeURIComponent(requested), signal);
            if (signal.aborted) return;
            // Older servers ignore the query and return the full array.
            const { available, ready } = Array.isArray(data)
                ? { available: !!data.length, ready: data.some(s => s.slug === requested && s.ready) }
                : data;
            if (typeof available !== "boolean" || typeof ready !== "boolean" || (openId && !ready)) {
                throw new Error();
            }
            controls.hidden = !available;
            const autoOpen = requested && ready && (openId || (!$("run-btn").disabled && requested === urlEpisode()));
            if (autoOpen) selected = requested;
            if (controls.open && available) loadList();
            if (autoOpen) await openSaved(requested);
        } catch {
            if (signal.aborted || !openId) return;
            inputMessage("Episode saved. Reload the local player to open it.");
            controls.hidden = false;
            if (controls.open) loadList();
        }
    };
}

detectEnv();
if (localServer) {
    const loadAvailableSamples = setupLocalLibrary();
    try {
        const response = await fetch("/api/native", { cache: "no-store" });
        const config = response.ok && await response.json();
        if (config.enabled) {
            const { setupNative } = await import("./native.js");
            native = setupNative({ setBusy, message: inputMessage, open: loadAvailableSamples,
                current: config.job, catalog: config.catalog });
        }
    } catch (error) {
        console.warn("Native processing unavailable", error);
    }
    loadAvailableSamples();
} else $("feed-hint").textContent = "Use a public HTTPS feed. This site retrieves the feed and selected audio. Transcription runs in your browser.";
