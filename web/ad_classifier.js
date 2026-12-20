// Thin ES module wrapper around the shared Rust/WASM multimodal ad classifier
// (source: podcast_core/src/ad_classifier.rs, compiled to web/podcast_core.wasm).

import { callJson, callJsonF32x2, readAssetBytes, setAdWeightsBytes } from "./core_wasm.js";

let weightsLoaded = false;

export async function initAdClassifier({
    weightsUrl = new URL("./ad_classifier_weights.json", import.meta.url),
    loadWeights = true,
} = {}) {
    if (loadWeights && !weightsLoaded && weightsUrl) {
        const weightBytes = await readAssetBytes(weightsUrl);
        setAdWeightsBytes(weightBytes);
        weightsLoaded = true;
    }
}

/**
 * Run the Rust/WASM dual-head multimodal ad classifier over shared chapter beats + BGE embeddings.
 */
export async function classifyAdsFromBeats({
    beats,
    turns,
    embeddings,
    dim = 384,
    pcm16k = null,
    duration = 0,
    showTitle = "",
    sponsors = [],
    weights = null,
    weightsUrl,
}) {
    if (!beats?.length || !embeddings?.length) {
        return { daiProbs: new Float32Array(0), allProbs: new Float32Array(0), daiSpans: [], ads: [] };
    }
    await initAdClassifier({ weightsUrl, loadWeights: !weights });

    const reqObj = {
        beats: beats.map((b) => ({
            start: Number(b.start || 0),
            end: Number(b.end || 0),
            text: String(b.text || ""),
            speaker_id: Number.isFinite(b.speakerId)
                ? Number(b.speakerId)
                : Number.isFinite(b.speaker_id)
                    ? Number(b.speaker_id)
                    : Number(turns?.[b.turn]?.speaker ?? -1),
        })),
        dim,
        duration: Number(duration || 0),
        show_title: String(showTitle || ""),
        sponsors: (sponsors || []).map((s) => ({ name: String(s?.name || "") })),
        ...(weights ? { weights } : {}),
    };

    const parsed = callJsonF32x2("pc_classify_ads_json", reqObj, embeddings, pcm16k);
    if (!parsed) {
        return { daiProbs: new Float32Array(0), allProbs: new Float32Array(0), daiSpans: [], ads: [] };
    }
    return {
        daiProbs: Float32Array.from(parsed.dai_probs || []),
        allProbs: Float32Array.from(parsed.all_probs || []),
        daiSpans: (parsed.dai_spans || []).map((s) => ({
            start: s.start,
            end: s.end,
            score: s.score,
            beatIds: s.beat_ids || [],
        })),
        ads: parsed.ads || [],
    };
}

/**
 * Filter turns overlapping predicted DAI blocks (and majority-DAI orphan promo voices)
 * before Speaker ID using the shared Rust/WASM implementation.
 */
export async function maskDaiTurnsForSpeakerId(turns, daiSpans, duration = 0) {
    if (!turns?.length || !daiSpans?.length) {
        return { turns, maskedTurnCount: 0, maskedSpeakers: [] };
    }
    const parsed = callJson("pc_mask_dai_turns_json", {
        turns: turns.map((t) => ({
            speaker: Number.isFinite(Number(t.speaker)) ? Number(t.speaker) : -1,
            start: Number(t.start || 0),
            end: Number(t.end || t.start || 0),
        })),
        dai_spans: daiSpans.map((s) => ({ start: Number(s.start || 0), end: Number(s.end || 0) })),
        duration: Number(duration || 0),
    });
    if (!parsed) return { turns, maskedTurnCount: 0, maskedSpeakers: [] };
    const kept = (parsed.kept_indices || []).map((idx) => turns[idx]);
    return {
        turns: kept,
        maskedTurnCount: Number(parsed.masked_turn_count || 0),
        maskedSpeakers: parsed.masked_speakers || [],
    };
}
