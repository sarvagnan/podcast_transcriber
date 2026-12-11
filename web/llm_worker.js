// Dedicated Web Worker for Stage 4 Browser Speaker ID.
// Supports:
//   - "webllm:<model_id>" via @mlc-ai/web-llm (sharded WebGPU weights, e.g. Qwen3-1.7B-q4f16_1-MLC)
//   - HuggingFace ONNX repos via @huggingface/transformers@4.3.2 (e.g. onnx-community/LFM3-1.7B-ONNX)
// Calling worker.terminate() from the main thread guarantees full WebGPU + WASM memory release.

const TRANSFORMERS_CDN = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
const WEBLLM_CDN = "https://esm.run/@mlc-ai/web-llm";

const SPEAKER_SYSTEM_PROMPT = `You are identifying speakers in a diarized podcast transcript using the podcast's general information and episode show notes.

Rules:
- Map every numeric speaker ID present in the transcript to their real full name (using the exact spelling from the podcast info / show notes when available) when clearly supported by the podcast info, show notes, self-introductions, or how other speakers address them.
- Pay strict attention to direct address: if Speaker A says "Hey Bob" or "Bob, what do you think?", Bob is the OTHER speaker being addressed, NOT Speaker A. Self-introductions ("I'm Alice") identify the current speaker.
- If a speaker is clearly a theme-song vocalist, jingle, ad read, or short clip, label them descriptively (e.g. "Theme Song" or "Clip") with role "music" or "clip".
- If a speaker cannot be identified with high confidence, keep "Speaker N" with role "unknown".
- You MUST include one entry in "speakers" for EVERY numeric speaker ID listed in Speaker Summary (do not omit any ID).
- Return ONLY valid JSON with no markdown fences and no extra prose, in this exact shape:
{"speakers":[{"id":0,"name":"Full Name","role":"host","evidence":"short reason"}]}`;

function extractJsonObject(text) {
    let s = (text || "").trim();
    s = s.replace(/<think>[\s\S]*?<\/think>/gi, "").trim();
    if (s.startsWith("```")) {
        s = s.replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/, "").trim();
    }
    const start = s.indexOf("{");
    if (start === -1) throw new Error(`No JSON object found in output: ${s.slice(0, 240)}`);
    let depth = 0, inStr = false, esc = false, end = -1;
    for (let i = start; i < s.length; i++) {
        const ch = s[i];
        if (inStr) {
            if (esc) esc = false;
            else if (ch === "\\") esc = true;
            else if (ch === "\"") inStr = false;
        } else {
            if (ch === "\"") inStr = true;
            else if (ch === "{") depth++;
            else if (ch === "}") {
                depth--;
                if (depth === 0) { end = i; break; }
            }
        }
    }
    const slice = end !== -1 ? s.slice(start, end + 1) : s.slice(start);
    try {
        return JSON.parse(slice);
    } catch (e) {
        throw new Error(`JSON parse error (${e.message}) on: ${slice.slice(0, 350)}`);
    }
}

function buildSpeakerSchema(speakerIds) {
    const props = {};
    const required = [];
    for (const id of speakerIds) {
        const key = `speaker_${id}`;
        required.push(key);
        props[key] = {
            type: "object",
            additionalProperties: false,
            required: ["name", "role", "evidence"],
            properties: {
                name: { type: "string" },
                role: { type: "string", enum: ["host", "guest", "music", "clip", "unknown"] },
                evidence: { type: "string" },
            },
        };
    }
    return {
        type: "object",
        additionalProperties: false,
        required,
        properties: props,
    };
}

function normalizeSpeakers(parsed, speakerIds) {
    if (Array.isArray(parsed?.speakers)) {
        return parsed.speakers.map((s) => ({
            id: Number(s.id),
            name: String(s.name || `Speaker ${s.id}`),
            role: String(s.role || "unknown"),
            evidence: String(s.evidence || ""),
        }));
    }
    const out = [];
    for (const id of speakerIds) {
        const entry = parsed?.[`speaker_${id}`];
        if (entry && typeof entry === "object") {
            out.push({
                id: Number(id),
                name: String(entry.name || `Speaker ${id}`),
                role: String(entry.role || "unknown"),
                evidence: String(entry.evidence || ""),
            });
        }
    }
    return out;
}

const WEBLLM_SYSTEM_PROMPT = `You are identifying speakers in a diarized podcast transcript using the podcast's general information and episode show notes.

Rules:
- Map every speaker key (speaker_0, speaker_1, ...) to their real full name (using the exact spelling from the podcast info / show notes when available) when clearly supported by the podcast info, show notes, self-introductions, or how other speakers address them.
- Pay strict attention to direct address: if Speaker A says "Hey Bob" or "Bob, what do you think?", Bob is the OTHER speaker being addressed, NOT Speaker A. Self-introductions ("I'm Alice") identify the current speaker.
- If a speaker is clearly a theme-song vocalist, jingle, ad read, or short clip, label them descriptively (e.g. "Theme Song" or "Clip") with role "music" or "clip".
- If a speaker cannot be identified with high confidence, keep "Speaker N" with role "unknown".
- Return ONLY JSON matching the provided schema.`;

async function runWebLLM(mlcModel, userPrompt, speakerIds) {
    const tLoad0 = performance.now();
    self.postMessage({ type: "progress", msg: `Loading WebLLM ${mlcModel}...`, frac: 0.05 });
    self.postMessage({ type: "log", msg: `Speaker ID worker (WebLLM): ${mlcModel}` });

    const { CreateMLCEngine } = await import(WEBLLM_CDN);
    const engine = await CreateMLCEngine(mlcModel, {
        initProgressCallback: (p) => {
            const frac = typeof p.progress === "number" ? p.progress : 0;
            self.postMessage({
                type: "progress",
                msg: p.text || `Loading ${mlcModel}...`,
                frac: 0.05 + 0.60 * frac,
            });
        },
    });
    const loadMs = performance.now() - tLoad0;

    try {
        const tGen0 = performance.now();
        self.postMessage({ type: "progress", msg: `Generating speaker map (${mlcModel})...`, frac: 0.72 });

        const isQwen3 = /qwen3/i.test(mlcModel);
        const content = isQwen3 ? `${userPrompt}\n\n/no_think` : userPrompt;
        const schemaStr = JSON.stringify(buildSpeakerSchema(speakerIds));

        const resp = await engine.chat.completions.create({
            messages: [
                { role: "system", content: WEBLLM_SYSTEM_PROMPT },
                { role: "user", content },
            ],
            temperature: 0.1,
            max_tokens: 768,
            response_format: { type: "json_object", schema: schemaStr },
            ...(isQwen3 ? { extra_body: { enable_thinking: false } } : {}),
        });

        const genMs = performance.now() - tGen0;
        const decoded = resp.choices?.[0]?.message?.content || "";
        const usage = resp.usage || {};
        const inTok = usage.prompt_tokens || 0;
        const outTok = usage.completion_tokens || 0;
        const tps = usage.extra?.decode_tokens_per_s || (outTok / Math.max(0.01, genMs / 1000));
        self.postMessage({
            type: "log",
            msg: `WebLLM prompt=${inTok} tok, generated=${outTok} tok in ${(genMs / 1000).toFixed(1)}s (${tps.toFixed(1)} tok/s)`,
        });

        const parsed = extractJsonObject(decoded);
        const speakers = normalizeSpeakers(parsed, speakerIds);

        return {
            modelId: `webllm:${mlcModel}`,
            device: "webgpu (WebLLM)",
            dtype: "q4f16_1",
            loadMs,
            genMs,
            inputTokens: inTok,
            outputTokens: outTok,
            decodeTokPerSec: Math.round(tps * 10) / 10,
            rawOutput: decoded,
            speakers,
        };
    } finally {
        await engine.unload?.().catch?.(() => {});
    }
}

async function runTransformersJs(modelId, dtype, userPrompt) {
    const tLoad0 = performance.now();
    self.postMessage({ type: "progress", msg: `Loading ${modelId} (${dtype}) in worker...`, frac: 0.05 });
    const { AutoTokenizer, AutoModelForCausalLM, env } = await import(TRANSFORMERS_CDN);
    env.allowLocalModels = false;
    env.useBrowserCache = true;

    const webgpu = "gpu" in navigator && (await navigator.gpu.requestAdapter().catch(() => null));
    const device = webgpu ? "webgpu" : "wasm";
    self.postMessage({ type: "log", msg: `Speaker ID worker (Transformers.js): ${modelId} (${dtype} on ${device})` });

    const fileProgress = new Map();
    const progress_callback = (p) => {
        if (p?.file && typeof p.loaded === "number" && typeof p.total === "number" && p.total > 0) {
            fileProgress.set(p.file, [p.loaded, p.total]);
            let loaded = 0, total = 0;
            for (const [l, t] of fileProgress.values()) { loaded += l; total += t; }
            self.postMessage({
                type: "progress",
                msg: `Downloading ${modelId}: ${(loaded / 1e6).toFixed(0)} / ${(total / 1e6).toFixed(0)} MB`,
                frac: 0.05 + 0.55 * (loaded / total),
            });
        } else if (p?.status === "ready") {
            self.postMessage({ type: "progress", msg: `Model ready (${modelId})`, frac: 0.65 });
        }
    };

    const tokenizer = await AutoTokenizer.from_pretrained(modelId, { progress_callback });
    const model = await AutoModelForCausalLM.from_pretrained(modelId, {
        dtype,
        device,
        progress_callback,
    });
    const loadMs = performance.now() - tLoad0;

    try {
        const tGen0 = performance.now();
        self.postMessage({ type: "progress", msg: `Generating speaker map (${modelId})...`, frac: 0.72 });

        const messages = [
            { role: "system", content: SPEAKER_SYSTEM_PROMPT },
            { role: "user", content: userPrompt },
        ];
        let promptText;
        try {
            promptText = tokenizer.apply_chat_template(messages, {
                add_generation_prompt: true,
                tokenize: false,
                enable_thinking: false,
            });
        } catch {
            promptText = tokenizer.apply_chat_template(messages, {
                add_generation_prompt: true,
                tokenize: false,
            });
        }

        const prefill = "{\"speakers\":[";
        const inputs = tokenizer(promptText + prefill, { return_tensors: "pt" });
        const inputLen = inputs.input_ids.dims[1];
        self.postMessage({ type: "log", msg: `Speaker ID prompt: ${inputLen} tokens` });

        const outputIds = await model.generate({
            ...inputs,
            max_new_tokens: 384,
            do_sample: false,
            repetition_penalty: 1.05,
        });

        const genSlice = outputIds.slice(null, [inputLen, null]);
        const decoded = prefill + (tokenizer.batch_decode(genSlice, { skip_special_tokens: true })[0] || "");
        const genMs = performance.now() - tGen0;
        const outTokens = outputIds.dims[1] - inputLen;
        const tps = outTokens / Math.max(0.01, genMs / 1000);
        self.postMessage({
            type: "log",
            msg: `Speaker ID generated ${outTokens} tokens in ${(genMs / 1000).toFixed(1)}s (${tps.toFixed(1)} tok/s)`,
        });

        const parsed = extractJsonObject(decoded);
        const speakers = Array.isArray(parsed.speakers) ? parsed.speakers : [];

        return {
            modelId,
            device,
            dtype,
            loadMs,
            genMs,
            inputTokens: inputLen,
            outputTokens: outTokens,
            decodeTokPerSec: Math.round(tps * 10) / 10,
            rawOutput: decoded,
            speakers,
        };
    } finally {
        await model.dispose?.().catch?.(() => {});
    }
}

self.onmessage = async (ev) => {
    const { userPrompt, speakerIds = [], modelId, dtype } = ev.data;
    try {
        const result = modelId.startsWith("webllm:")
            ? await runWebLLM(modelId.slice("webllm:".length), userPrompt, speakerIds)
            : await runTransformersJs(modelId, dtype, userPrompt);
        self.postMessage({ type: "done", result });
    } catch (err) {
        self.postMessage({ type: "error", error: String(err?.stack || err) });
    }
};
