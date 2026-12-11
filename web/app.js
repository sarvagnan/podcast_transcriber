import { Transcriber } from "./asr/asr.js";
import { SAMPLE_RATE } from "./asr/features.js";
import { Diarizer } from "./diarize.js";
import { combineTranscript } from "./combine.js";
import { fmtTime, parseRssXml } from "./rss.js";
import { identifySpeakersInBrowser } from "./speaker_id.js";

const COLORS = ["#2563eb", "#059669", "#d97706", "#9333ea", "#dc2626", "#0891b2", "#4f46e5", "#be185d"];

const $ = (id) => document.getElementById(id);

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

function playSpeakerClip(speakerId) {
    if (!state.audioBuffer16k || !state.combined) return;
    if (state.playSrc) {
        try { state.playSrc.stop(); } catch {}
        state.playSrc = null;
    }
    // Find longest turn for this speaker to give a clear 5-second preview
    const spTurns = state.combined.turns.filter((t) => t.speaker === speakerId);
    if (!spTurns.length) return;
    const best = [...spTurns].sort((a, b) => (b.end - b.start) - (a.end - a.start))[0];
    const startSec = best.start;
    const durSec = Math.min(5.0, Math.max(1.5, best.end - best.start));
    const i0 = Math.floor(startSec * SAMPLE_RATE);
    const i1 = Math.min(state.audioBuffer16k.length, Math.floor((startSec + durSec) * SAMPLE_RATE));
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
    const out = $("transcript-list");
    const html = [];
    for (const t of state.combined.turns) {
        const name = state.speakerMap.get(t.speaker)?.name || `Speaker ${t.speaker}`;
        if (q && !t.text.toLowerCase().includes(q) && !name.toLowerCase().includes(q)) continue;
        const color = COLORS[t.speaker % COLORS.length];
        html.push(
            `<div class="turn">
                <div class="turn-head">
                    <span class="ts">${fmtTime(t.start)}</span>
                    <span class="spk" style="color:${color}">${name}</span>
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
        setStage("asr", 0.05, "Loading Cohere Nano Q4 (WebGPU)...");
        const tAsrLoad0 = performance.now();
        const transcriber = await Transcriber.load({
            base: "./",
            dir: "/models/cohere-nano/",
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
            dir: "/models/nemotron-diar/",
            backend: diarBackend,
            onProgress: (msg, frac) => setStage("diar", 0.2 * frac, msg),
        });
        const diarLoadMs = performance.now() - tDiarLoad0;
        log(`Diarizer loaded: backend=${diarizer.backend}, file=${diarizer.stepFile} (fetch ${(diarizer.loadMs / 1000).toFixed(1)}s, init ${(diarizer.initMs / 1000).toFixed(1)}s)`);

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

        // 4. Optional Speaker ID LLM in browser (WebGPU)
        if ($("enable-llm").checked) {
            const modelId = $("llm-model").value;
            setStage("llm", 0.05, `Loading ${modelId}...`);
            const llmRes = await identifySpeakersInBrowser({
                turns: combined.turns,
                context: state.context || { show: {}, episode: {} },
                modelId,
                onProgress: (msg, frac) => setStage("llm", frac, msg),
                onLog: log,
            });
            state.llmResult = llmRes;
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
            bench.memory.afterLlm = memSnapshot();
            log(`Speaker ID complete: ${llmRes.speakers.map((s) => `S${s.id}=${s.name} (${s.role})`).join(", ")}`);
            renderSpeakersAndTranscript();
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
    state.context = parseRssXml(xml);
    $("rss-label").textContent = `${state.context.show.title} — ${state.context.episode.title}`;
    log(`Loaded RSS file: ${state.context.show.title} — ${state.context.episode.title}`);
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
$("export-md-btn").addEventListener("click", exportMarkdown);

// Expose helper for automated browser testing
window.__runSample = async (slug, { enableLlm = true, modelId = "webllm:Qwen3-1.7B-q4f16_1-MLC", diarBackend = "webgpu" } = {}) => {
    $("enable-llm").checked = enableLlm;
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
