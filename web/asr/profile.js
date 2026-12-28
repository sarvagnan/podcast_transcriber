// Stage times are elapsed milliseconds, including waits on the GPU queue.
// Keep diagnostics separate from transcript text and individual word results.
export function profileAsr(segments, runMs, runStart) {
    const totals = { featuresMs: 0, encoderMs: 0, decoderMs: 0, alignmentMs: 0, tokens: 0 };
    let prefetchedChunks = 0, prefetchedMs = 0;
    const chunks = segments.map(({ start, end, timing = {} }) => {
        const row = {
            featuresMs: timing.features ?? 0,
            encoderMs: timing.encoder ?? 0,
            decoderMs: timing.decoder ?? 0,
            alignmentMs: timing.align ?? 0,
            tokens: timing.tokens ?? 0,
        };
        for (const key of Object.keys(totals)) totals[key] += row[key];
        if (runStart != null && timing.encoderStart != null)
            row.encoderStartMs = timing.encoderStart - runStart;
        // Each participating chunk is charged an equal share of the group.
        if (timing.decoderSlots) row.decoderSlots = timing.decoderSlots;
        // Worker time overlaps the previous chunk. Exclude it from wall time.
        if (timing.prefetchedMs != null) {
            row.prefetchedMs = timing.prefetchedMs;
            prefetchedMs += timing.prefetchedMs;
            prefetchedChunks++;
        }
        return { start, end, ...row };
    });
    const measured = totals.featuresMs + totals.encoderMs + totals.decoderMs + totals.alignmentMs;
    return {
        ...totals,
        prefetchedChunks, prefetchedMs,
        otherMs: Math.max(0, runMs - measured),
        tokensPerSecond: totals.decoderMs > 0 ? 1000 * totals.tokens / totals.decoderMs : null,
        chunks,
    };
}

// This is wall-clock overlap of two WebGPU inference intervals. It includes
// queue waits, so it cannot tell us how long kernels executed simultaneously.
export function profileSpeechOverlap(asr, diarize) {
    if (asr?.device !== "webgpu" || diarize.backend !== "webgpu" || !diarize.profile) return null;
    const { preparationMs, gpuWaitMs, stepMs } = diarize.profile;
    const offset = diarize.runStartMs - asr.runStartMs;
    const start = preparationMs + gpuWaitMs;
    const intervals = diarize.profile.stepIntervals ?? [[start, start + stepMs]];
    if (!intervals.length) return null;
    const end = offset + intervals.at(-1)[1];
    let encoderOverlapMs = 0;
    for (const { encoderStartMs, encoderMs } of asr.profile.chunks) {
        if (encoderStartMs == null) continue;
        for (const [from, to] of intervals) {
            if (offset + from >= encoderStartMs + encoderMs) break;
            encoderOverlapMs += Math.max(0, Math.min(encoderStartMs + encoderMs, offset + to) - Math.max(encoderStartMs, offset + from));
        }
    }
    return {
        encoderOverlapMs,
        speakerTailMs: Math.max(0, end - asr.runMs),
        transcriptTailMs: Math.max(0, asr.runMs - end),
    };
}
