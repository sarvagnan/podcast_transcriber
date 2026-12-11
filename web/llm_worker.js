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

const CHAPTER_TITLE_SYSTEM_PROMPT = `Write a concise podcast chapter title and 1-sentence summary for ONLY the specific topic discussed in the Transcript Excerpt.

Rules:
- "title": 3-7 words naming the SPECIFIC subject discussed in the Transcript Excerpt (like a human podcast producer).
- NEVER reuse the podcast's overall episode title or tagline, and never copy filler greetings ("Hello and welcome").
- "summary": one concise, concrete sentence describing what is discussed in this excerpt.
- If an Optional Spelling Reference appears after the excerpt, use it ONLY to spell names/products that actually appear in the excerpt.
- Return ONLY JSON matching the provided schema.`;

const CHAPTER_TITLE_SCHEMA = JSON.stringify({
    type: "object",
    additionalProperties: false,
    required: ["title", "summary"],
    properties: {
        title: { type: "string" },
        summary: { type: "string" },
    },
});

const AD_VERIFY_SYSTEM_PROMPT = `You are a strict podcast editor classifying whether a transcript excerpt contains an EXTERNAL ADVERTISEMENT.

First choose ONE "verdict":
- "external_ad": The excerpt contains ANY dedicated commercial/ad for an EXTERNAL brand, product, service, or a DIFFERENT podcast (not the podcast named in "Podcast:" above):
  * Host-read sponsor commercial (20-180s pitching an external product, offer, URL, or promo code). NOTE: Using the show's name in a promo code or URL (e.g. "squarespace.com/showname") is STILL an "external_ad", NOT a "house_promo".
  * Dynamically inserted / pre-recorded commercial or announcer spot.
  * Podcast cross-promotion for a DIFFERENT podcast ("listen to <Other Podcast> wherever you get your podcasts") — ALWAYS "external_ad" ("dai_ad"), NOT "house_promo".
  * Standalone sponsor legal disclaimer block (e.g. gambling helpline terms).
  * IMPORTANT: If the excerpt has BOTH an opening greeting/billboard AND a full external commercial, verdict MUST be "external_ad" (return ONLY the full commercial, not the 1-sentence greeting).
- "house_promo": Self-promotion ONLY for THIS exact podcast named in "Podcast:" above, its paid membership/Patreon/gift memberships, its own podcast network's membership drive, show merch, or feedback forms.
- "intro_billboard": ONLY when the entire sponsor mention is a 1-sentence opening credit with NO product pitch and NO commercial anywhere else in the excerpt.
- "editorial_content": Normal conversation, hosts discussing apps/products/sponsors/advertising as a topic, or brief jokes.
- "non_ad_clip": A news clip, TV/movie clip, parody skit, or theme song.

Then write a 1-sentence "explanation", and fill "ads":
- If verdict is NOT "external_ad", "ads" MUST be [].
- If verdict IS "external_ad", list ONE entry per external ad using the exact bracketed line numbers [0], [1], ... from the excerpt (start_id = first line of the ad, end_id = last line of the ad, ad_type = "sponsor_read" or "dai_ad", sponsor = 1-4 word brand/other-podcast name).
- Return ONLY JSON matching the schema.`;

const AD_VERIFY_SCHEMA = JSON.stringify({
    type: "object",
    additionalProperties: false,
    required: ["verdict", "explanation", "ads"],
    properties: {
        verdict: {
            type: "string",
            enum: ["external_ad", "house_promo", "intro_billboard", "editorial_content", "non_ad_clip"],
        },
        explanation: { type: "string" },
        ads: {
            type: "array",
            items: {
                type: "object",
                additionalProperties: false,
                required: ["start_id", "end_id", "ad_type", "sponsor"],
                properties: {
                    start_id: { type: "integer" },
                    end_id: { type: "integer" },
                    ad_type: { type: "string", enum: ["sponsor_read", "dai_ad"] },
                    sponsor: { type: "string" },
                },
            },
        },
    },
});

function mapWindowAdItems(parsed, win) {
    if (parsed?.verdict !== "external_ad" || !Array.isArray(parsed.ads)) return [];
    const expl = String(parsed.explanation || "").trim();
    const base = Number(win.startId || 0);
    const maxLocal = Math.max(0, Number(win.endId || base) - base);
    const out = [];
    for (const item of parsed.ads) {
        if (!item || typeof item !== "object") continue;
        const ls = Number(item.start_id);
        const le = Number(item.end_id);
        if (!Number.isFinite(ls) || !Number.isFinite(le)) continue;
        let gs, ge;
        if (base > 0 && ls >= base && ls <= win.endId && le >= base && le <= win.endId) {
            gs = ls;
            ge = le;
        } else {
            gs = base + Math.max(0, Math.min(maxLocal, Math.round(ls)));
            ge = base + Math.max(0, Math.min(maxLocal, Math.round(le)));
        }
        out.push({
            ...item,
            start_id: Math.min(gs, ge),
            end_id: Math.max(gs, ge),
            reason: expl,
        });
    }
    return out;
}

async function runWebLLM(mlcModel, userPrompt, speakerIds, chapterPrompts = [], adPrompts = []) {
    const tLoad0 = performance.now();
    self.postMessage({ type: "progress", msg: `Loading WebLLM ${mlcModel}...`, frac: 0.05 });
    self.postMessage({ type: "log", msg: `LLM worker (WebLLM): ${mlcModel}` });

    const { CreateMLCEngine } = await import(WEBLLM_CDN);
    const engine = await CreateMLCEngine(mlcModel, {
        initProgressCallback: (p) => {
            const frac = typeof p.progress === "number" ? p.progress : 0;
            self.postMessage({
                type: "progress",
                msg: p.text || `Loading ${mlcModel}...`,
                frac: 0.05 + 0.50 * frac,
            });
        },
    });
    const loadMs = performance.now() - tLoad0;

    try {
        const isQwen3 = /qwen3/i.test(mlcModel);
        let speakers = [];
        let rawOutput = "";
        let genMs = 0;
        let inTok = 0;
        let outTok = 0;
        let tps = 0;

        if (userPrompt && speakerIds.length) {
            const tGen0 = performance.now();
            self.postMessage({ type: "progress", msg: `Generating speaker map (${mlcModel})...`, frac: 0.60 });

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

            genMs = performance.now() - tGen0;
            rawOutput = resp.choices?.[0]?.message?.content || "";
            const usage = resp.usage || {};
            inTok = usage.prompt_tokens || 0;
            outTok = usage.completion_tokens || 0;
            tps = usage.extra?.decode_tokens_per_s || (outTok / Math.max(0.01, genMs / 1000));
            self.postMessage({
                type: "log",
                msg: `WebLLM Speaker ID: prompt=${inTok} tok, generated=${outTok} tok in ${(genMs / 1000).toFixed(1)}s (${tps.toFixed(1)} tok/s)`,
            });

            const parsed = extractJsonObject(rawOutput);
            speakers = normalizeSpeakers(parsed, speakerIds);
        }

        const chapterTitles = [];
        let chapterGenMs = 0;
        let chapterTokens = 0;
        if (Array.isArray(chapterPrompts) && chapterPrompts.length) {
            const tCh0 = performance.now();
            for (let i = 0; i < chapterPrompts.length; i++) {
                self.postMessage({
                    type: "chapter_progress",
                    msg: `Titling chapter ${i + 1}/${chapterPrompts.length}...`,
                    frac: 0.5 + 0.5 * (i / chapterPrompts.length),
                });
                const cContent = isQwen3 ? `${chapterPrompts[i]}\n\n/no_think` : chapterPrompts[i];
                try {
                    const resp = await engine.chat.completions.create({
                        messages: [
                            { role: "system", content: CHAPTER_TITLE_SYSTEM_PROMPT },
                            { role: "user", content: cContent },
                        ],
                        temperature: 0.1,
                        max_tokens: 96,
                        response_format: { type: "json_object", schema: CHAPTER_TITLE_SCHEMA },
                        ...(isQwen3 ? { extra_body: { enable_thinking: false } } : {}),
                    });
                    const u = resp.usage || {};
                    chapterTokens += (u.prompt_tokens || 0) + (u.completion_tokens || 0);
                    const parsed = extractJsonObject(resp.choices?.[0]?.message?.content || "");
                    chapterTitles.push({
                        title: String(parsed?.title || "").trim() || `Chapter ${i + 1}`,
                        summary: String(parsed?.summary || "").trim(),
                    });
                } catch (e) {
                    self.postMessage({ type: "log", msg: `Chapter ${i + 1} titling fallback: ${e.message}` });
                    chapterTitles.push({ title: `Chapter ${i + 1}`, summary: "" });
                }
            }
            chapterGenMs = performance.now() - tCh0;
            self.postMessage({
                type: "log",
                msg: `WebLLM titled ${chapterTitles.length} chapters in ${(chapterGenMs / 1000).toFixed(1)}s (${chapterTokens} tok)`,
            });
        }

        const rawAds = [];
        let adGenMs = 0;
        if (Array.isArray(adPrompts) && adPrompts.length) {
            const tAd0 = performance.now();
            for (let i = 0; i < adPrompts.length; i++) {
                const win = adPrompts[i];
                self.postMessage({
                    type: "ad_progress",
                    msg: `Verifying ad candidate ${i + 1}/${adPrompts.length}...`,
                    frac: 0.25 + 0.75 * (i / adPrompts.length),
                });
                const aContent = isQwen3 ? `${win.prompt}\n\n/no_think` : win.prompt;
                try {
                    const resp = await engine.chat.completions.create({
                        messages: [
                            { role: "system", content: AD_VERIFY_SYSTEM_PROMPT },
                            { role: "user", content: aContent },
                        ],
                        temperature: 0.0,
                        max_tokens: 256,
                        response_format: { type: "json_object", schema: AD_VERIFY_SCHEMA },
                        ...(isQwen3 ? { extra_body: { enable_thinking: false } } : {}),
                    });
                    const parsed = extractJsonObject(resp.choices?.[0]?.message?.content || "");
                    rawAds.push(...mapWindowAdItems(parsed, win));
                } catch (e) {
                    self.postMessage({ type: "log", msg: `Ad candidate ${i + 1} error: ${e.message}` });
                }
            }
            adGenMs = performance.now() - tAd0;
            self.postMessage({
                type: "log",
                msg: `WebLLM checked ${adPrompts.length} ad candidate(s) in ${(adGenMs / 1000).toFixed(1)}s (${rawAds.length} raw hits)`,
            });
        }

        return {
            modelId: `webllm:${mlcModel}`,
            device: "webgpu (WebLLM)",
            dtype: "q4f16_1",
            loadMs,
            genMs,
            inputTokens: inTok,
            outputTokens: outTok,
            decodeTokPerSec: Math.round(tps * 10) / 10,
            rawOutput,
            speakers,
            chapterTitles,
            chapterGenMs,
            chapterTokens,
            rawAds,
            adGenMs,
        };
    } finally {
        await engine.unload?.().catch?.(() => {});
    }
}

async function runTransformersJs(modelId, dtype, userPrompt, chapterPrompts = [], adPrompts = []) {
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
        let speakers = [];
        let decoded = "";
        let genMs = 0;
        let inputLen = 0;
        let outTokens = 0;
        let tps = 0;

        if (userPrompt) {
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
            inputLen = inputs.input_ids.dims[1];
            self.postMessage({ type: "log", msg: `Speaker ID prompt: ${inputLen} tokens` });

            const outputIds = await model.generate({
                ...inputs,
                max_new_tokens: 384,
                do_sample: false,
                repetition_penalty: 1.05,
            });

            const genSlice = outputIds.slice(null, [inputLen, null]);
            decoded = prefill + (tokenizer.batch_decode(genSlice, { skip_special_tokens: true })[0] || "");
            genMs = performance.now() - tGen0;
            outTokens = outputIds.dims[1] - inputLen;
            tps = outTokens / Math.max(0.01, genMs / 1000);
            self.postMessage({
                type: "log",
                msg: `Speaker ID generated ${outTokens} tokens in ${(genMs / 1000).toFixed(1)}s (${tps.toFixed(1)} tok/s)`,
            });

            const parsed = extractJsonObject(decoded);
            speakers = Array.isArray(parsed.speakers) ? parsed.speakers : [];
        }

        const chapterTitles = [];
        let chapterGenMs = 0;
        if (Array.isArray(chapterPrompts) && chapterPrompts.length) {
            const tCh0 = performance.now();
            for (let i = 0; i < chapterPrompts.length; i++) {
                self.postMessage({
                    type: "chapter_progress",
                    msg: `Titling chapter ${i + 1}/${chapterPrompts.length}...`,
                    frac: 0.5 + 0.5 * (i / chapterPrompts.length),
                });
                const msgs = [
                    { role: "system", content: CHAPTER_TITLE_SYSTEM_PROMPT },
                    { role: "user", content: chapterPrompts[i] },
                ];
                let pText;
                try {
                    pText = tokenizer.apply_chat_template(msgs, { add_generation_prompt: true, tokenize: false, enable_thinking: false });
                } catch {
                    pText = tokenizer.apply_chat_template(msgs, { add_generation_prompt: true, tokenize: false });
                }
                const pref = "{\"title\":\"";
                const inp = tokenizer(pText + pref, { return_tensors: "pt" });
                const inL = inp.input_ids.dims[1];
                try {
                    const oIds = await model.generate({ ...inp, max_new_tokens: 80, do_sample: false, repetition_penalty: 1.05 });
                    const gSlice = oIds.slice(null, [inL, null]);
                    const dec = pref + (tokenizer.batch_decode(gSlice, { skip_special_tokens: true })[0] || "");
                    const parsed = extractJsonObject(dec);
                    chapterTitles.push({
                        title: String(parsed?.title || "").trim() || `Chapter ${i + 1}`,
                        summary: String(parsed?.summary || "").trim(),
                    });
                } catch {
                    chapterTitles.push({ title: `Chapter ${i + 1}`, summary: "" });
                }
            }
            chapterGenMs = performance.now() - tCh0;
        }

        const rawAds = [];
        let adGenMs = 0;
        if (Array.isArray(adPrompts) && adPrompts.length) {
            const tAd0 = performance.now();
            for (let i = 0; i < adPrompts.length; i++) {
                const win = adPrompts[i];
                self.postMessage({
                    type: "ad_progress",
                    msg: `Verifying ad candidate ${i + 1}/${adPrompts.length}...`,
                    frac: 0.25 + 0.75 * (i / adPrompts.length),
                });
                const msgs = [
                    { role: "system", content: AD_VERIFY_SYSTEM_PROMPT },
                    { role: "user", content: win.prompt },
                ];
                let pText;
                try {
                    pText = tokenizer.apply_chat_template(msgs, { add_generation_prompt: true, tokenize: false, enable_thinking: false });
                } catch {
                    pText = tokenizer.apply_chat_template(msgs, { add_generation_prompt: true, tokenize: false });
                }
                const pref = "{\"verdict\":\"";
                const inp = tokenizer(pText + pref, { return_tensors: "pt" });
                const inL = inp.input_ids.dims[1];
                try {
                    const oIds = await model.generate({ ...inp, max_new_tokens: 220, do_sample: false, repetition_penalty: 1.05 });
                    const gSlice = oIds.slice(null, [inL, null]);
                    const dec = pref + (tokenizer.batch_decode(gSlice, { skip_special_tokens: true })[0] || "");
                    const parsed = extractJsonObject(dec);
                    rawAds.push(...mapWindowAdItems(parsed, win));
                } catch {}
            }
            adGenMs = performance.now() - tAd0;
        }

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
            chapterTitles,
            chapterGenMs,
            chapterTokens: 0,
            rawAds,
            adGenMs,
        };
    } finally {
        await model.dispose?.().catch?.(() => {});
    }
}

self.onmessage = async (ev) => {
    const { userPrompt, speakerIds = [], chapterPrompts = [], adPrompts = [], modelId, dtype } = ev.data;
    try {
        const result = modelId.startsWith("webllm:")
            ? await runWebLLM(modelId.slice("webllm:".length), userPrompt, speakerIds, chapterPrompts, adPrompts)
            : await runTransformersJs(modelId, dtype, userPrompt, chapterPrompts, adPrompts);
        self.postMessage({ type: "done", result });
    } catch (err) {
        self.postMessage({ type: "error", error: String(err?.stack || err) });
    }
};
