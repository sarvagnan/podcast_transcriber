import { Transcriber } from "./asr/asr.js";
import { SAMPLE_RATE } from "./asr/features.js";
import { Diarizer } from "./diarize.js";
import { combineTranscript } from "./combine.js";
import { fmtTime, parseRssXml } from "./rss.js";
import { runLlmTasksInBrowser } from "./speaker_id.js";
import { buildChapterTitlePrompts, segmentChaptersInBrowser } from "./chapters.js";
import {
    buildAdVerifyPrompts,
    extractShowNotesSponsors,
    mergeVerifiedAds,
    proposeAdCandidates,
    segmentSentences,
    tagTurnsAndChaptersWithAds,
} from "./ads.js";

const COLORS = ["#2563eb", "#059669", "#d97706", "#9333ea", "#dc2626", "#0891b2", "#4f46e5", "#be185d"];

const DEFAULT_HF_ASR_DIR = "https://huggingface.co/rjwittams/cohere-transcribe-2-nano-onnx-q4/resolve/main/";
const DEFAULT_HF_DIAR_DIR = "https://huggingface.co/NealCaren/Nemotron-3-Diarization-ONNX/resolve/main/";

const $ = (id) => document.getElementById(id);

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
    const params = new URLSearchParams(location.search);
    const cfg = window.MODEL_CONFIG || {};
    const modelsBase = params.get("modelsBase") || cfg.modelsBase || "";
    let asrDir = params.get("asrBase") || cfg.asrBase || (modelsBase ? `${ensureSlash(modelsBase)}cohere-nano/` : "");
    let diarDir = params.get("diarBase") || cfg.diarBase || (modelsBase ? `${ensureSlash(modelsBase)}nemotron-diar/` : "");

    const isLocal = location.hostname === "localhost" || location.hostname === "127.0.0.1";
    if (!asrDir) {
        asrDir = isLocal && (await urlExists("/models/cohere-nano/manifest.json"))
            ? "/models/cohere-nano/"
            : DEFAULT_HF_ASR_DIR;
    }
    if (!diarDir) {
        diarDir = isLocal && (await urlExists("/models/nemotron-diar/mel_filters.bin"))
            ? "/models/nemotron-diar/"
            : DEFAULT_HF_DIAR_DIR;
    }
    return { asrDir: ensureSlash(asrDir), diarDir: ensureSlash(diarDir) };
}

async function fetchRssFromUrl(rawUrl, episodeQuery = "") {
    const url = rawUrl.trim();
    if (!url) throw new Error("Enter an RSS feed URL first.");
    const proxyUrl = `/api/rss?url=${encodeURIComponent(url)}`;
    let resp = await fetch(proxyUrl).catch(() => null);
    if (!resp || resp.status === 404) {
        // Fallback for static hosts without Cloudflare Pages Functions (works on CORS-enabled feeds)
        resp = await fetch(url);
    }
    if (!resp.ok) {
        let detail = `HTTP ${resp.status}`;
        try {
            const j = await resp.json();
            if (j?.error) detail = j.error;
        } catch {}
        throw new Error(detail);
    }
    const xml = await resp.text();
    const ctx = parseRssXml(xml, episodeQuery);
    state.context = ctx;
    $("rss-label").textContent = `${ctx.show.title} — ${ctx.episode.title}`;
    log(`Fetched RSS: ${ctx.show.title} — ${ctx.episode.title}`);
    return ctx;
}

const state = {
    audioFile: null,
    audioBuffer16k: null, // Float32Array at 16 kHz mono
    audioSeconds: 0,
    context: null,
    asrResult: null,
    diarResult: null,
    combined: null,
    speakerMap: new Map(), // id -> { name, role, evidence }
    llmResult: null,
    chapters: [],
    ads: [],
    playCtx: null,
    playSrc: null,
};

function log(msg) {
    const ts = new Date().toLocaleTimeString();
    const el = $("log-box");
    el.textContent += `[${ts}] ${msg}\n`;
    el.scrollTop = el.scrollHeight;
    console.log(`[podcast-web] ${msg}`);
}

function setStage(stage, pct, label) {
    $(`prog-${stage}`).style.width = `${Math.max(0, Math.min(100, pct * 100)).toFixed(1)}%`;
    $(`status-${stage}`).textContent = label;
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

async function detectEnv() {
    const hasGpu = "gpu" in navigator;
    let info = "WebGPU: unavailable (WASM fallback)";
    let details = { webgpu: false, shaderF16: false, crossOriginIsolated: self.crossOriginIsolated };
    if (hasGpu) {
        const adapter = await navigator.gpu.requestAdapter().catch(() => null);
        if (adapter) {
            const f16 = adapter.features?.has("shader-f16") || false;
            const ai = adapter.info || {};
            const gpuName = [ai.vendor, ai.architecture, ai.description].filter(Boolean).join(" ") || "WebGPU Adapter";
            info = `WebGPU OK (${gpuName}${f16 ? ", shader-f16" : ""}) · COI=${self.crossOriginIsolated}`;
            details = { webgpu: true, shaderF16: f16, gpuName, crossOriginIsolated: self.crossOriginIsolated };
        }
    }
    $("env-badge").textContent = info;
    window.__podcastBench = { env: details, stages: {}, memory: {} };
    log(info);
}

async function decodeTo16kMono(arrayBuffer) {
    const t0 = performance.now();
    const ctx = new AudioContext();
    const decoded = await ctx.decodeAudioData(arrayBuffer.slice(0));
    const targetLen = Math.ceil(decoded.duration * SAMPLE_RATE);
    const offline = new OfflineAudioContext(1, targetLen, SAMPLE_RATE);
    const src = offline.createBufferSource();
    src.buffer = decoded;
    src.connect(offline.destination);
    src.start(0);
    const rendered = await offline.startRendering();
    await ctx.close();
    const pcm = rendered.getChannelData(0);
    return {
        pcm: new Float32Array(pcm),
        duration: decoded.duration,
        ms: performance.now() - t0,
    };
}

function playClipAt(startSec, maxDur = 5.0) {
    if (!state.audioBuffer16k) return;
    if (state.playSrc) {
        try { state.playSrc.stop(); } catch {}
        state.playSrc = null;
    }
    const i0 = Math.max(0, Math.floor(startSec * SAMPLE_RATE));
    const i1 = Math.min(state.audioBuffer16k.length, Math.floor((startSec + maxDur) * SAMPLE_RATE));
    if (i1 <= i0) return;
    if (!state.playCtx) state.playCtx = new AudioContext({ sampleRate: SAMPLE_RATE });
    const buf = state.playCtx.createBuffer(1, i1 - i0, SAMPLE_RATE);
    buf.copyToChannel(state.audioBuffer16k.subarray(i0, i1), 0);
    const src = state.playCtx.createBufferSource();
    src.buffer = buf;
    src.connect(state.playCtx.destination);
    src.start();
    state.playSrc = src;
}

function playSpeakerClip(speakerId) {
    if (!state.audioBuffer16k || !state.combined) return;
    // Find longest turn for this speaker to give a clear 5-second preview
    const spTurns = state.combined.turns.filter((t) => t.speaker === speakerId);
    if (!spTurns.length) return;
    const best = [...spTurns].sort((a, b) => (b.end - b.start) - (a.end - a.start))[0];
    const durSec = Math.min(5.0, Math.max(1.5, best.end - best.start));
    playClipAt(best.start, durSec);
}

function renderChapters() {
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
            <input type="text" class="ch-title" data-ch="${i}" value="${(ch.title || "").replace(/"/g, "&quot;")}" />
            ${ch.is_ad ? `<span class="ad-badge">AD · ${(ch.ad_sponsor || "Sponsor").replace(/</g, "&lt;")}</span>` : ""}
            <button type="button" class="btn-mini" data-ch-play="${ch.startTime}">▶ 5s</button>
            <span class="ch-sum">${(ch.summary || "").replace(/</g, "&lt;")}</span>
        `;
        list.appendChild(row);
    }
    list.querySelectorAll(".ch-title").forEach((inp) => {
        inp.addEventListener("input", (e) => {
            const idx = Number(e.target.dataset.ch);
            if (state.chapters[idx]) state.chapters[idx].title = e.target.value;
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
            <span class="ad-badge">${ad.ad_type === "dai_ad" ? "DAI AD" : "SPONSOR"} · ${(ad.sponsor || "Sponsor").replace(/</g, "&lt;")}</span>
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
    const payload = {
        method: "hybrid (browser WebGPU)",
        duration: Math.round(state.audioSeconds * 100) / 100,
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

function exportChaptersJson() {
    if (!state.chapters?.length) return;
    const payload = {
        version: "1.2.0",
        method: "local-dp (browser WebGPU/WASM)",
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
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "chapters.json";
    a.click();
}

function renderSpeakersAndTranscript() {
    if (!state.combined) return;
    const spIds = [...new Set(state.combined.turns.map((t) => t.speaker))].sort((a, b) => a - b);
    const spContainer = $("speakers-list");
    spContainer.innerHTML = "";

    for (const sp of spIds) {
        const entry = state.speakerMap.get(sp) || { name: `Speaker ${sp}`, role: "unknown", evidence: "" };
        const talkSec = state.diarResult?.talkTime?.[sp] ?? 0;
        const row = document.createElement("div");
        row.className = "speaker-row";
        row.innerHTML = `
            <span class="dot" style="background:${COLORS[sp % COLORS.length]}"></span>
            <span class="sp-id">S${sp}</span>
            <input type="text" class="sp-input" data-sp="${sp}" value="${entry.name.replace(/"/g, "&quot;")}" />
            <span class="sp-role">${entry.role || "unknown"}</span>
            <span class="sp-time">${talkSec.toFixed(1)}s</span>
            <button type="button" class="btn-mini" data-play="${sp}">▶ 5s</button>
            <span class="sp-ev">${entry.evidence || ""}</span>
        `;
        spContainer.appendChild(row);
    }

    spContainer.querySelectorAll(".sp-input").forEach((inp) => {
        inp.addEventListener("input", (e) => {
            const sp = Number(e.target.dataset.sp);
            const cur = state.speakerMap.get(sp) || { name: "", role: "unknown", evidence: "" };
            cur.name = e.target.value;
            state.speakerMap.set(sp, cur);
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
    for (const t of state.combined.turns) {
        if (hideAds && t.is_ad) continue;
        const name = state.speakerMap.get(t.speaker)?.name || `Speaker ${t.speaker}`;
        if (q && !t.text.toLowerCase().includes(q) && !name.toLowerCase().includes(q)) continue;
        const color = COLORS[t.speaker % COLORS.length];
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
                    <span class="spk" style="color:${color}">${name}</span>
                    ${adBadges}
                </div>
                <div class="turn-text">${t.text.replace(/</g, "&lt;")}</div>
            </div>`,
        );
    }
    out.innerHTML = html.join("");
}

function exportMarkdown() {
    if (!state.combined) return;
    const lines = [];
    if (state.context?.episode?.title) lines.push(`# ${state.context.episode.title}\n`);
    if (state.chapters?.length) {
        lines.push("## Chapters\n");
        for (const ch of state.chapters) {
            lines.push(`- **${fmtTime(ch.startTime)}** — **${ch.title}**${ch.summary ? `: ${ch.summary}` : ""}`);
        }
        lines.push("\n## Transcript\n");
    }
    for (const t of state.combined.turns) {
        const name = state.speakerMap.get(t.speaker)?.name || `Speaker ${t.speaker}`;
        lines.push(`**[${fmtTime(t.start)}] ${name}:** ${t.text}\n`);
    }
    const blob = new Blob([lines.join("\n")], { type: "text/markdown" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "transcript.md";
    a.click();
}

async function loadSample(slug) {
    log(`Loading local sample "${slug}"...`);
    const [audioResp, rssResp] = await Promise.all([
        fetch(`/samples/${slug}/episode.mp3`),
        fetch(`/samples/${slug}/feed.xml`),
    ]);
    if (!audioResp.ok) throw new Error(`Failed to fetch sample audio: ${audioResp.status}`);
    const audioBuf = await audioResp.arrayBuffer();
    state.audioFile = { name: `${slug}/episode.mp3`, arrayBuffer: async () => audioBuf };
    $("audio-label").textContent = `${slug}/episode.mp3 (${(audioBuf.byteLength / 1e6).toFixed(1)} MB)`;

    if (rssResp.ok) {
        const xml = await rssResp.text();
        state.context = parseRssXml(xml);
        $("rss-label").textContent = `${state.context.show.title} — ${state.context.episode.title}`;
        log(`Parsed RSS: ${state.context.show.title} — ${state.context.episode.title}`);
    }
}

async function runPipeline() {
    if (!state.audioFile) {
        log("Please choose an audio file or load a sample first.");
        return;
    }
    $("run-btn").disabled = true;
    const bench = window.__podcastBench;
    bench.startedAt = new Date().toISOString();
    bench.stages = {};
    bench.memory = { start: memSnapshot() };
    const tTotal0 = performance.now();

    try {
        // 0. Audio decode
        setStage("decode", 0.2, "Decoding audio to 16 kHz mono...");
        const rawBuf = await state.audioFile.arrayBuffer();
        const dec = await decodeTo16kMono(rawBuf);
        state.audioBuffer16k = dec.pcm;
        state.audioSeconds = dec.duration;
        setStage("decode", 1, `${fmtTime(dec.duration)} decoded in ${(dec.ms / 1000).toFixed(2)}s`);
        bench.audioSeconds = Math.round(dec.duration * 100) / 100;
        bench.stages.decode = { ms: Math.round(dec.ms) };
        log(`Decoded ${fmtTime(dec.duration)} (${dec.pcm.length.toLocaleString()} samples) in ${(dec.ms / 1000).toFixed(2)}s`);

        // 1. Transcription (Cohere Nano Q4 + align.onnx on WebGPU)
        const { asrDir, diarDir } = await resolveModelDirs();
        log(`Model sources: ASR=${asrDir} | Diarize=${diarDir}`);
        setStage("asr", 0.05, "Loading Cohere Nano Q4 (WebGPU)...");
        const tAsrLoad0 = performance.now();
        const transcriber = await Transcriber.load({
            base: "./",
            dir: asrDir,
            onProgress: (loaded, total) => {
                if (total > 0) setStage("asr", 0.05 + 0.15 * (loaded / total), `Loading Nano Q4: ${(loaded / 1e6).toFixed(0)}/${(total / 1e6).toFixed(0)} MB`);
            },
        });
        const asrLoadMs = performance.now() - tAsrLoad0;
        log(`ASR loaded: device=${transcriber.device}, decoder=${transcriber.decoderDevice}, encoder=${transcriber.encoderFile}, source=${transcriber.source} (fetch ${(transcriber.loadMs / 1000).toFixed(1)}s, init ${(transcriber.initMs / 1000).toFixed(1)}s)`);

        const tAsrRun0 = performance.now();
        let doneSec = 0;
        const segments = await transcriber.transcribe(dec.pcm, {
            language: "en",
            mode: "verbatim",
            timestamps: true,
            onSegment: (seg) => {
                doneSec = Math.max(doneSec, seg.end);
                const frac = Math.min(1, doneSec / Math.max(1, dec.duration));
                setStage("asr", 0.2 + 0.8 * frac, `Transcribing ${fmtTime(doneSec)} / ${fmtTime(dec.duration)}...`);
            },
        });
        const asrRunMs = performance.now() - tAsrRun0;
        const words = segments.flatMap((s) => s.words || []);
        const asrRtf = dec.duration / Math.max(0.01, asrRunMs / 1000);
        state.asrResult = { segments, words, device: transcriber.device, decoderDevice: transcriber.decoderDevice };
        setStage("asr", 1, `${words.length.toLocaleString()} words in ${(asrRunMs / 1000).toFixed(1)}s (${asrRtf.toFixed(1)}x RT)`);
        bench.stages.asr = {
            device: transcriber.device,
            decoderDevice: transcriber.decoderDevice,
            encoderFile: transcriber.encoderFile,
            loadMs: Math.round(asrLoadMs),
            runMs: Math.round(asrRunMs),
            rtf: Math.round(asrRtf * 10) / 10,
            wordCount: words.length,
        };
        bench.memory.afterAsr = memSnapshot();
        log(`ASR done: ${words.length} words in ${(asrRunMs / 1000).toFixed(1)}s (${asrRtf.toFixed(1)}x RT). Releasing ASR WebGPU buffers...`);
        await transcriber.dispose();

        // 2. Diarization (Nemotron-3 ONNX: WebGPU FP32 or WASM INT8)
        const diarBackend = $("diar-backend")?.value || "webgpu";
        setStage("diar", 0.05, `Loading Nemotron-3 Diarization (${diarBackend})...`);
        const tDiarLoad0 = performance.now();
        const diarizer = await Diarizer.load({
            dir: diarDir,
            backend: diarBackend,
            onProgress: (msg, frac) => setStage("diar", 0.2 * frac, msg),
        });
        const diarLoadMs = performance.now() - tDiarLoad0;
        log(`Diarizer loaded: backend=${diarizer.backend}, file=${diarizer.stepFile}, source=${diarizer.source || "network"} (fetch ${(diarizer.loadMs / 1000).toFixed(1)}s, init ${(diarizer.initMs / 1000).toFixed(1)}s)`);

        const tDiarRun0 = performance.now();
        const diarRes = await diarizer.diarize(dec.pcm, {
            onProgress: (msg, frac) => setStage("diar", 0.2 + 0.8 * frac, msg),
        });
        const diarRunMs = performance.now() - tDiarRun0;
        const diarRtf = dec.duration / Math.max(0.01, diarRunMs / 1000);
        state.diarResult = diarRes;
        const spkSummary = Object.entries(diarRes.talkTime).map(([k, v]) => `S${k}=${v}s`).join(", ");
        setStage("diar", 1, `${Object.keys(diarRes.talkTime).length} speakers (${diarRes.segments.length} segs) in ${(diarRunMs / 1000).toFixed(1)}s (${diarRtf.toFixed(1)}x RT)`);
        bench.stages.diarize = {
            backend: diarizer.backend,
            stepFile: diarizer.stepFile,
            loadMs: Math.round(diarLoadMs),
            runMs: Math.round(diarRunMs),
            rtf: Math.round(diarRtf * 10) / 10,
            segments: diarRes.segments.length,
            talkTime: diarRes.talkTime,
        };
        bench.memory.afterDiarize = memSnapshot();
        log(`Diarization done: ${spkSummary} in ${(diarRunMs / 1000).toFixed(1)}s (${diarRtf.toFixed(1)}x RT). Releasing diarizer...`);
        await diarizer.dispose();

        // 3. Combine (pure JS)
        const tComb0 = performance.now();
        const combined = combineTranscript(words, diarRes);
        const combMs = performance.now() - tComb0;
        state.combined = combined;
        state.speakerMap = new Map();
        for (const sp of Object.keys(diarRes.talkTime).map(Number)) {
            state.speakerMap.set(sp, { name: `Speaker ${sp}`, role: "unknown", evidence: "" });
        }
        bench.stages.combine = { ms: Math.round(combMs), turns: combined.turns.length, smoothed: combined.smoothed };
        log(`Combined into ${combined.turns.length} turns in ${combMs.toFixed(0)} ms (${combined.smoothed} smoothed)`);
        renderSpeakersAndTranscript();

        // 4a. Optional Adaptive BGE-small DP Chapter Segmentation (dedicated 33 MB WASM worker)
        const wantSpeakerId = $("enable-llm").checked;
        const wantChapters = $("enable-chapters")?.checked ?? false;
        const wantAds = $("enable-ads")?.checked ?? false;
        let dpRes = null;
        state.chapters = [];
        state.ads = [];
        renderChapters();
        renderAds();

        // Prepare fast Stage A external ad candidates (<50ms pure JS)
        let adSents = [];
        let adSponsors = [];
        let adPrompts = [];
        if (wantAds) {
            setStage("ads", 0.15, "Scanning ad candidates...");
            adSents = segmentSentences(combined.turns, state.speakerMap);
            adSponsors = extractShowNotesSponsors(state.context);
            const adWindows = proposeAdCandidates(adSents, dec.duration, adSponsors, {
                context: state.context,
                pcm16k: dec.pcm,
            });
            adPrompts = buildAdVerifyPrompts(adSents, adWindows, state.context, adSponsors);
            log(`Ad Stage A: ${adWindows.length} candidate window(s), ${adSponsors.length} show-notes sponsor(s)`);
            if (!adWindows.length) {
                setStage("ads", 1, "0 external ads");
            } else {
                setStage("ads", 0.25, `${adWindows.length} candidate(s) (waiting for LLM)...`);
            }
        } else {
            setStage("ads", 1, "Skipped");
        }

        if (wantChapters) {
            setStage("chapters", 0.05, "Loading BGE-small embedder...");
            dpRes = await segmentChaptersInBrowser({
                turns: combined.turns,
                totalDuration: dec.duration,
                speakerMap: state.speakerMap,
                onProgress: (msg, frac) => setStage("chapters", 0.5 * frac, msg),
                onLog: log,
            });
            state.chapters = dpRes.chapters;
            renderChapters();
            log(
                `BGE-small DP found ${dpRes.chapters.length} chapters ` +
                `(lam=${dpRes.chosenLam}, var=${dpRes.varEp}, ${dpRes.beatCount} beats, ` +
                `embed ${(dpRes.embedRunMs / 1000).toFixed(1)}s, DP ${dpRes.dpMs.toFixed(0)}ms)`,
            );
            if (!wantSpeakerId) {
                setStage("chapters", 0.55, `${dpRes.chapters.length} boundaries found — titling...`);
            } else {
                setStage("chapters", 0.5, `${dpRes.chapters.length} boundaries found (waiting for LLM)...`);
            }
        } else {
            setStage("chapters", 1, "Skipped");
        }

        // 4b. Single-load WebGPU LLM Worker for Speaker ID + per-chapter titling + external ad verification
        if (wantSpeakerId || wantChapters || (wantAds && adPrompts.length)) {
            const modelId = $("llm-model").value;
            const chapterPrompts = wantChapters && dpRes
                ? buildChapterTitlePrompts(dpRes.chapters, dec.duration, state.context)
                : [];
            if (wantSpeakerId) setStage("llm", 0.05, `Loading ${modelId}...`);
            else setStage("llm", 1, "Skipped");

            const llmRes = await runLlmTasksInBrowser({
                turns: combined.turns,
                context: state.context || { show: {}, episode: {} },
                doSpeakerId: wantSpeakerId,
                chapterPrompts,
                adPrompts,
                modelId,
                onProgress: (msg, frac) => {
                    if (wantSpeakerId) setStage("llm", frac, msg);
                    else if (wantChapters) setStage("chapters", 0.5 + 0.15 * frac, msg);
                    else if (wantAds) setStage("ads", 0.25 + 0.2 * frac, msg);
                },
                onChapterProgress: (msg, frac) => setStage("chapters", frac, msg),
                onAdProgress: (msg, frac) => setStage("ads", frac, msg),
                onLog: log,
            });
            state.llmResult = llmRes;

            if (wantSpeakerId) {
                for (const s of llmRes.speakers) {
                    state.speakerMap.set(Number(s.id), {
                        name: s.name || `Speaker ${s.id}`,
                        role: s.role || "unknown",
                        evidence: s.evidence || "",
                    });
                }
                setStage("llm", 1, `Named ${llmRes.speakers.length} speakers in ${(llmRes.genMs / 1000).toFixed(1)}s (load ${(llmRes.loadMs / 1000).toFixed(1)}s)`);
                bench.stages.speakerId = {
                    modelId: llmRes.modelId,
                    device: llmRes.device,
                    loadMs: Math.round(llmRes.loadMs),
                    genMs: Math.round(llmRes.genMs),
                    inputTokens: llmRes.inputTokens,
                    outputTokens: llmRes.outputTokens,
                    decodeTokPerSec: llmRes.decodeTokPerSec,
                    speakers: llmRes.speakers,
                };
                log(`Speaker ID complete: ${llmRes.speakers.map((s) => `S${s.id}=${s.name} (${s.role})`).join(", ")}`);
                renderSpeakersAndTranscript();
            }

            if (wantChapters && dpRes) {
                for (let i = 0; i < state.chapters.length; i++) {
                    const titled = llmRes.chapterTitles?.[i];
                    if (titled) {
                        state.chapters[i].title = titled.title || state.chapters[i].title;
                        state.chapters[i].summary = titled.summary || "";
                    }
                }
                const chTotalMs = dpRes.embedLoadMs + dpRes.embedRunMs + dpRes.dpMs + (llmRes.chapterGenMs || 0);
                setStage("chapters", 1, `${state.chapters.length} chapters in ${(chTotalMs / 1000).toFixed(1)}s (lam=${dpRes.chosenLam})`);
                bench.stages.chapters = {
                    count: state.chapters.length,
                    chosenLam: dpRes.chosenLam,
                    varEp: dpRes.varEp,
                    beatCount: dpRes.beatCount,
                    embedLoadMs: Math.round(dpRes.embedLoadMs),
                    embedRunMs: Math.round(dpRes.embedRunMs),
                    dpMs: Math.round(dpRes.dpMs),
                    titleGenMs: Math.round(llmRes.chapterGenMs || 0),
                    titleTokens: llmRes.chapterTokens || 0,
                    chapters: state.chapters.map((c) => ({ startTime: c.startTime, title: c.title, summary: c.summary })),
                };
                renderChapters();
            }

            if (wantAds && adPrompts.length) {
                state.ads = mergeVerifiedAds(llmRes.rawAds || [], adSents, adSponsors);
                tagTurnsAndChaptersWithAds(combined.turns, state.chapters, state.ads);
                const adSec = state.ads.reduce((a, x) => a + x.duration, 0);
                setStage("ads", 1, `${state.ads.length} external ad(s) (${Math.round(adSec)}s)`);
                bench.stages.ads = {
                    candidates: adPrompts.length,
                    count: state.ads.length,
                    adSeconds: Math.round(adSec * 10) / 10,
                    genMs: Math.round(llmRes.adGenMs || 0),
                    ads: state.ads,
                };
                log(`External ads tagged: ${state.ads.length} ad(s) (${adSec.toFixed(0)}s total)`);
                renderAds();
                renderChapters();
                renderTranscriptOnly();
            }
            bench.memory.afterLlm = memSnapshot();
        } else {
            setStage("llm", 1, "Skipped");
        }

        const totalMs = performance.now() - tTotal0;
        bench.totalMs = Math.round(totalMs);
        bench.done = true;
        bench.transcriptPreview = combined.turns.slice(0, 5).map((t) => ({
            start: t.start,
            speaker: state.speakerMap.get(t.speaker)?.name || `Speaker ${t.speaker}`,
            text: t.text.slice(0, 200),
        }));
        log(`ALL DONE in ${(totalMs / 1000).toFixed(1)}s!`);
    } catch (err) {
        bench.error = String(err?.stack || err);
        log(`ERROR: ${err?.message || err}`);
        console.error(err);
    } finally {
        $("run-btn").disabled = false;
    }
}

// Wire UI
$("audio-file").addEventListener("change", (e) => {
    const f = e.target.files?.[0];
    if (!f) return;
    state.audioFile = f;
    $("audio-label").textContent = `${f.name} (${(f.size / 1e6).toFixed(1)} MB)`;
});

$("rss-file").addEventListener("change", async (e) => {
    const f = e.target.files?.[0];
    if (!f) return;
    const xml = await f.text();
    const epQuery = $("rss-episode")?.value || "";
    state.context = parseRssXml(xml, epQuery);
    $("rss-label").textContent = `${state.context.show.title} — ${state.context.episode.title}`;
    log(`Loaded RSS file: ${state.context.show.title} — ${state.context.episode.title}`);
});

$("fetch-rss-btn")?.addEventListener("click", async () => {
    const btn = $("fetch-rss-btn");
    btn.disabled = true;
    try {
        await fetchRssFromUrl($("rss-url")?.value || "", $("rss-episode")?.value || "");
    } catch (e) {
        log(`RSS fetch error: ${e.message}`);
    } finally {
        btn.disabled = false;
    }
});

$("load-sample-btn").addEventListener("click", async () => {
    try {
        await loadSample($("sample-select").value);
    } catch (e) {
        log(`Sample load error: ${e.message}`);
    }
});

$("run-btn").addEventListener("click", runPipeline);
$("search-box").addEventListener("input", renderTranscriptOnly);
$("hide-ads")?.addEventListener("change", renderTranscriptOnly);
$("export-md-btn").addEventListener("click", exportMarkdown);
$("export-chapters-btn").addEventListener("click", exportChaptersJson);
$("export-ads-btn")?.addEventListener("click", exportAdsJson);

// Expose helper for automated browser testing
window.__runSample = async (slug, { enableLlm = true, enableChapters = true, enableAds = true, modelId = "webllm:Qwen3-1.7B-q4f16_1-MLC", diarBackend = "webgpu" } = {}) => {
    $("enable-llm").checked = enableLlm;
    if ($("enable-chapters")) $("enable-chapters").checked = enableChapters;
    if ($("enable-ads")) $("enable-ads").checked = enableAds;
    $("llm-model").value = modelId;
    if ($("diar-backend")) $("diar-backend").value = diarBackend;
    await loadSample(slug);
    await runPipeline();
    return window.__podcastBench;
};

async function loadAvailableSamples() {
    try {
        const resp = await fetch("/api/samples");
        if (!resp.ok) return;
        const samples = await resp.json();
        if (!Array.isArray(samples) || !samples.length) return;
        const sel = $("sample-select");
        sel.innerHTML = "";
        for (const s of samples) {
            const opt = document.createElement("option");
            opt.value = s.slug;
            opt.textContent = `Sample: ${s.label}`;
            sel.appendChild(opt);
        }
        $("sample-controls").hidden = false;
    } catch { /* static hosting without local samples */ }
}

detectEnv();
loadAvailableSamples();
