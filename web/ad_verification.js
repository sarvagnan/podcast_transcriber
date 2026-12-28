const instructions = `You are a strict podcast editor classifying whether a transcript excerpt contains an EXTERNAL ADVERTISEMENT.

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

Fill "ads" using only the lines in this excerpt.
- If verdict is NOT "external_ad", "ads" MUST be [].
- If verdict IS "external_ad", list ONE entry per external ad using the exact bracketed line numbers [0], [1], ... from the excerpt (start_id = first line of the ad, end_id = last line of the ad, ad_type = "sponsor_read" or "dai_ad", sponsor = 1-4 word brand/other-podcast name).
- Return ONLY JSON.`;

const schema = {
    type: "object",
    additionalProperties: false,
    required: ["verdict", "ads"],
    properties: {
        verdict: {
            type: "string",
            enum: ["external_ad", "house_promo", "intro_billboard", "editorial_content", "non_ad_clip"],
        },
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
};

function mapWindowAdItems(parsed, win) {
    if (!schema.properties.verdict.enum.includes(parsed?.verdict) || !Array.isArray(parsed.ads) ||
            (parsed.verdict === "external_ad") !== (parsed.ads.length > 0)) {
        throw new Error("Incomplete ad verdict");
    }
    const expl = String(parsed.explanation || "").trim();
    const base = Number(win.startId || 0);
    const maxLocal = Math.max(0, Number(win.endId || base) - base);
    const out = [];
    for (const item of parsed.ads) {
        const ls = item?.start_id, le = item?.end_id;
        if (!Number.isInteger(ls) || !Number.isInteger(le) || ls < 0 || le < ls || le > maxLocal ||
                !["sponsor_read", "dai_ad"].includes(item.ad_type) || typeof item.sponsor !== "string") {
            throw new Error("Invalid ad or line numbers");
        }
        // The prompt numbers each excerpt from zero, including overlapping windows.
        out.push({ ...item, start_id: base + ls, end_id: base + le, reason: expl });
    }
    return out;
}

// A long rationale can exhaust the reply before the model lists the ads.
// Retry only that window, with extra room and no free-form explanation.
const formats = [
    {
        system: instructions + ' Include an "explanation" of at most 12 words after "ads".',
        schema: JSON.stringify({
            ...schema, required: [...schema.required, "explanation"],
            properties: { ...schema.properties, explanation: { type: "string" } },
        }),
        tokens: 384,
    },
    {
        system: instructions + ' Include only "verdict" and "ads". Omit any explanation.',
        schema: JSON.stringify(schema),
        tokens: 640,
    },
];

// Line numbers in a verdict are relative to its excerpt. The absolute range
// must match too, since we cache the validated, mapped sentence indices.
function windowKey({ startId, endId, prompt }) {
    return JSON.stringify([startId, endId, prompt]);
}

// Each update replaces the pending list. Never run two requests against the
// engine at once, even when the final transcript arrives during generation.
export function createEarlyAdChecks() {
    const cache = new Map(), attempted = new Set();
    let pending = [], finished = false, wake;
    // Measure the cadence of completed speech chunks in the page's clock.
    // Ignore chunks during load/naming and keep competing work out of the median.
    const baseline = [];
    let phase = "loading", lastAt, sampling = null, yieldToSpeech = false;
    let maxSlowdown = 0;

    return {
        update(windows, chunkAt) {
            if (finished || yieldToSpeech) return;
            if (windows) pending = windows.slice();
            if (phase === "loading" || !Number.isFinite(chunkAt)) return;
            const elapsed = chunkAt - lastAt;
            lastAt = chunkAt;
            if (!(elapsed > 0)) return;
            if (sampling) {
                sampling.push(elapsed);
                if (sampling.length < 2) return;
                const median = [...baseline].sort((a, b) => a - b)[2];
                const ratio = (sampling[0] + sampling[1]) / (2 * median);
                maxSlowdown = Math.max(maxSlowdown, ratio);
                sampling = null;
                if (ratio > 2) yieldToSpeech = true;
            } else if (phase === "idle") {
                baseline.push(elapsed);
                if (baseline.length > 5) baseline.shift();
            }
            // Even when the model finishes quickly, wait for both observations
            // and a speech boundary before releasing the next request.
            if (phase === "cooling") phase = "idle";
            wake?.();
        },
        finish() {
            finished = true;
            wake?.();
        },
        async run(generate, report) {
            let earlyAdMs = 0;
            phase = "idle";
            report({ type: "log", msg: "Measuring speech speed before early ad checks." });
            while (!finished && !yieldToSpeech) {
                const win = phase === "idle" && baseline.length === 5 && pending.shift();
                if (!win) {
                    await new Promise(resolve => { wake = resolve; });
                    wake = null;
                    continue;
                }
                const key = windowKey(win);
                if (attempted.has(key)) continue;
                attempted.add(key);
                phase = "checking";
                sampling = [];
                const start = performance.now();
                try {
                    const parsed = await generate(win.prompt, formats[0]);
                    cache.set(key, mapWindowAdItems(parsed, win));
                    report({ type: "log", msg: `Early ad check complete (${cache.size}).` });
                } catch {
                    // Leave retries to the final pass with its normal error reporting.
                    report({ type: "log", msg: "Early ad check deferred until the transcript is complete." });
                }
                earlyAdMs += performance.now() - start;
                phase = "cooling";
            }
            if (yieldToSpeech) {
                report({ type: "log", msg: "Early ad checks paused to prioritize transcription." });
            }
            return { cache, earlyAdMs, earlyAdAttempts: attempted.size, maxSlowdown, yieldToSpeech };
        },
    };
}

export async function verifyAdWindows(windows, generate, report, cache, schedule) {
    const rawAds = [], failedAdWindows = [];
    let reusedAdWindows = 0;
    let adGenMs = 0;
    async function verify(i) {
        const win = windows[i];
        const cached = cache?.get(windowKey(win));
        if (cached) {
            rawAds.push(...cached);
            reusedAdWindows++;
            return;
        }
        const start = performance.now();
        const label = `ad candidate ${i + 1}/${windows.length}`;
        for (const [attempt, format] of formats.entries()) {
            report({
                type: "ad_progress",
                msg: (attempt ? "Retrying " : "Verifying ") + label + "…",
                frac: 0.25 + 0.75 * (i / windows.length),
            });
            try {
                const parsed = await generate(win.prompt, format);
                rawAds.push(...mapWindowAdItems(parsed, win));
                break;
            } catch (err) {
                report({ type: "log", msg: `Could not verify ${label}. ${err.message}` });
                if (attempt) failedAdWindows.push(i + 1);
            }
        }
        adGenMs += performance.now() - start;
    }
    const result = { rawAds, failedAdWindows };
    if (schedule) result.schedule = await schedule(verify);
    else for (let i = 0; i < windows.length; i++) await verify(i);
    return { ...result, reusedAdWindows, adGenMs };
}
