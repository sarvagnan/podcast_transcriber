import assert from "node:assert/strict";
import test from "node:test";
import { decodeTo16kMono, playFileClip } from "../web/audio.js";

function mockAudio(t, channels) {
    t.after(() => {
        delete globalThis.OfflineAudioContext;
        delete globalThis.crossOriginIsolated;
    });
    globalThis.crossOriginIsolated = true;
    globalThis.OfflineAudioContext = class {
        async decodeAudioData() {
            return { numberOfChannels: channels.length, getChannelData: i => channels[i] };
        }
    };
}

test("shared mono storage releases both private stereo channels after mixing", async t => {
    const l = Float32Array.of(0.5, -1), r = Float32Array.of(0, 1);
    mockAudio(t, [l, r]);
    const { pcm } = await decodeTo16kMono(null);
    assert.ok(pcm.buffer instanceof SharedArrayBuffer);
    assert.deepEqual([...pcm], [0.25, 0]);
    if (ArrayBuffer.prototype.transfer) {
        assert.equal(r.byteLength, 0);
        assert.equal(l.byteLength, 0);
    }
});

test("an unshared preview keeps its mono channel and tolerates non-transferable audio", async t => {
    const l = Float32Array.of(0.5, -1), r = Float32Array.of(0, 1);
    mockAudio(t, [l, r]);
    r.buffer.transfer = () => { throw new TypeError("non-transferable"); };
    const { pcm } = await decodeTo16kMono(null, { shared: false });
    assert.equal(pcm, l);
    assert.deepEqual([...pcm], [0.25, 0]);
});

test("a handoff never detaches the returned preview when channels share storage", async t => {
    const samples = Float32Array.of(1, -1, 0, 0);
    mockAudio(t, [samples.subarray(0, 2), samples.subarray(2)]);
    const { pcm } = await decodeTo16kMono(null, { shared: false });
    assert.deepEqual([...pcm], [0.5, -0.5]);
});

function mockClip(t) {
    const events = [];
    let clip;
    t.after(() => { delete globalThis.Audio; });
    globalThis.Audio = class {
        constructor() { clip = this; }
        async play() { events.push([this.src, this.currentTime]); }
        pause() { events.push("paused"); }
        removeAttribute(name) { delete this[name]; }
        load() { events.push("unloaded"); }
    };
    const control = playFileClip("blob:local", 11.25, 5, () => events.push("error"));
    return { clip, events, control };
}

test("a local preview stops on media time, including after a seek or stall", t => {
    t.mock.timers.enable({ apis: ["setTimeout"] });
    const { clip, events, control } = mockClip(t);
    assert.deepEqual(events, [["blob:local", 11.25]]);
    clip.seeking = true;
    clip.ontimeupdate();
    clip.seeking = false;
    clip.onplaying();
    clip.currentTime = 14.25;
    t.mock.timers.tick(5000);
    assert.equal(events.length, 1);
    clip.currentTime = 16.25;
    t.mock.timers.tick(2000);
    control.stop();
    assert.deepEqual(events.slice(1), ["paused", "unloaded"]);
    assert.equal(clip.src, undefined);
});

test("stopping a replaced preview ignores late errors and cancels its timer", t => {
    t.mock.timers.enable({ apis: ["setTimeout"] });
    const { clip, events, control } = mockClip(t);
    const late = clip.onerror;
    clip.onplaying();
    control.stop();
    late();
    t.mock.timers.tick(5000);
    assert.deepEqual(events.slice(1), ["paused", "unloaded"]);
});
