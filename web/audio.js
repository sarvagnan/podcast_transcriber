import { SAMPLE_RATE } from "./asr/features.js";

// decodeAudioData consumes its input. The player keeps the original File for playback.
export async function decodeTo16kMono(arrayBuffer) {
    const start = performance.now();
    const ctx = new OfflineAudioContext(1, 1, SAMPLE_RATE);
    const decoded = await ctx.decodeAudioData(arrayBuffer);
    let pcm = decoded.getChannelData(0);
    if (decoded.numberOfChannels === 2) {
        const right = decoded.getChannelData(1);
        for (let i = 0; i < pcm.length; i++) pcm[i] = (pcm[i] + right[i]) * 0.5;
    } else if (decoded.numberOfChannels > 2) {
        // Keep Web Audio's speaker-aware downmix for surround sources.
        const mix = new OfflineAudioContext(1, decoded.length, SAMPLE_RATE);
        const source = mix.createBufferSource();
        source.buffer = decoded;
        source.connect(mix.destination);
        source.start();
        pcm = (await mix.startRendering()).getChannelData(0);
    }
    // Both jobs read the same samples. Avoid cloning an entire episode into the worker.
    if (globalThis.crossOriginIsolated && typeof SharedArrayBuffer !== "undefined") {
        const shared = new Float32Array(new SharedArrayBuffer(pcm.byteLength));
        shared.set(pcm);
        pcm = shared;
    }
    return { pcm, duration: pcm.length / SAMPLE_RATE, ms: performance.now() - start };
}
