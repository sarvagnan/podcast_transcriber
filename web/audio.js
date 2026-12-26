import { SAMPLE_RATE } from "./asr/sample_rate.js";

// These channel arrays belong only to this decode. A long stereo recording
// can otherwise retain two more full-length buffers until the next GC.
function releaseChannel(channel) {
    try { channel.buffer.transfer?.(0); }
    catch { /* Some browsers keep Web Audio buffers non-transferable. */ }
}

// decodeAudioData consumes its input. The player keeps the original File for playback.
export async function decodeTo16kMono(arrayBuffer, { shared = true } = {}) {
    const start = performance.now();
    const ctx = new OfflineAudioContext(1, 1, SAMPLE_RATE);
    const decoded = await ctx.decodeAudioData(arrayBuffer);
    let pcm = decoded.getChannelData(0);
    if (decoded.numberOfChannels === 2) {
        const right = decoded.getChannelData(1);
        for (let i = 0; i < pcm.length; i++) pcm[i] = (pcm[i] + right[i]) * 0.5;
        if (right.buffer !== pcm.buffer) releaseChannel(right);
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
    if (shared && globalThis.crossOriginIsolated && typeof SharedArrayBuffer !== "undefined") {
        const copy = new Float32Array(new SharedArrayBuffer(pcm.byteLength));
        copy.set(pcm);
        releaseChannel(pcm);
        pcm = copy;
    }
    return { pcm, duration: pcm.length / SAMPLE_RATE, ms: performance.now() - start };
}

// Review clips use a separate element so the player's playhead never moves.
// Seek within the existing local blob. Check media time again after stalls.
export function playFileClip(url, start, duration, onError) {
    const clip = new Audio();
    let timer, stopped = false;
    function stop() {
        if (stopped) return;
        stopped = true;
        clearTimeout(timer);
        clip.onplaying = clip.ontimeupdate = clip.onended = clip.onerror = null;
        clip.pause();
        clip.removeAttribute("src");
        clip.load();
    }
    function check() {
        if (stopped || clip.seeking) return;
        clearTimeout(timer);
        const remaining = start + duration - clip.currentTime;
        if (remaining <= 0) stop();
        else timer = setTimeout(check, Math.max(40, remaining * 1000));
    }
    function fail() {
        if (stopped) return;
        stop();
        onError();
    }
    clip.onplaying = clip.ontimeupdate = check;
    clip.onended = stop;
    clip.onerror = fail;
    clip.src = url;
    clip.currentTime = start;
    clip.play().catch(fail);
    return { stop };
}
