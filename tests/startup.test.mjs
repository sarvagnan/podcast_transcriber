import test from "node:test";
import assert from "node:assert/strict";
import { setImmediate } from "node:timers/promises";
import { previewChunks, splitAudio } from "../web/asr/chunks.js";
import { canPreview, prepareAudio, sameOpening } from "../web/startup.js";

const desktop = { deviceMemory: 8, userAgentData: { mobile: false } };
const mp3 = { size: 30 * 1024 ** 2, type: "audio/mpeg", name: "Podcast" };

test("only long MP3 files on desktops with available memory use the opening", () => {
    assert.ok(canPreview(mp3, desktop));
    assert.ok(canPreview({ ...mp3, name: "SHOW.MP3", type: "" }, desktop));
    assert.equal(canPreview({ ...mp3, type: "audio/aac" }, desktop), false);
    assert.equal(canPreview({ ...mp3, size: 1024 }, desktop), false);
    assert.equal(canPreview(mp3, { ...desktop, deviceMemory: 4 }), false);
    assert.equal(canPreview(mp3, { ...desktop, userAgentData: { mobile: true } }), false);
    assert.equal(canPreview(mp3, {}), false);
});

const noHints = { gpu: {}, hardwareConcurrency: 8, maxTouchPoints: 0, platform: "MacIntel" };

test("missing browser hints permit bounded previews on capable non-touch desktops", () => {
    for (const platform of ["MacIntel", "Win32", "Linux x86_64", "Linux aarch64"])
        assert.ok(canPreview(mp3, { ...noHints, platform }));
    for (const change of [
        { deviceMemory: 4 }, { userAgentData: { mobile: true } }, { gpu: undefined },
        { maxTouchPoints: 1 }, { hardwareConcurrency: 4 }, { platform: "Linux armv8l" },
    ]) assert.equal(canPreview(mp3, { ...noHints, ...change }), false);
});

test("unknown memory limits an extended preview to 12 MiB", async () => {
    const sizes = [];
    const file = {
        ...mp3, size: 96 * 1024 ** 2,
        arrayBuffer: () => setImmediate("full"),
        slice(start, end) {
            sizes.push(end / 1024 ** 2);
            return { arrayBuffer: async () => "partial" };
        },
    };
    const { early, dec } = await prepareAudio(file, {
        browser: noHints, decode: async pcm => ({ pcm }),
        load: async () => ({ transcriber: { transcribe: async () => [] } }),
    });
    await early;
    assert.equal(dec.pcm, "full");
    assert.deepEqual(sizes, [2, 12]);
});

const MiB = 1024 ** 2;
const readLimit = 100 * MiB;
const unreadable = () => new DOMException("Failed to read recording", "NotReadableError");

test("large recordings use sequential reads from the start and keep preview reads separate", async () => {
    const size = 128 * MiB + 1;
    const previews = [];
    let offset = 0, decodes = 0;
    const file = {
        ...mp3, size,
        arrayBuffer() { assert.fail("whole read would emit a WebKit page error"); },
        slice(start, end) {
            if (start === 0 && end !== 8 * MiB) {
                return { arrayBuffer: async () => new ArrayBuffer(end) };
            }
            assert.equal(start, offset);
            assert.equal(end, Math.min(start + 8 * MiB, size));
            return { async arrayBuffer() {
                await setImmediate();
                offset = end;
                return new Uint8Array(end - start).fill(start / (8 * MiB) + 1).buffer;
            } };
        },
    };
    const { dec, early } = await prepareAudio(file, {
        browser: desktop,
        load: async () => ({ transcriber: { transcribe: async () => [] } }),
        decode(buffer, { shared }) {
            if (!shared) {
                previews.push(buffer.byteLength / MiB);
                return { pcm: new Float32Array() };
            }
            decodes++;
            assert.ok(buffer instanceof ArrayBuffer);
            assert.equal(buffer.byteLength, size);
            const bytes = new Uint8Array(buffer);
            for (let i = 0; i < size; i += 8 * MiB) {
                const expected = i / (8 * MiB) + 1;
                assert.equal(bytes[i], expected);
                assert.equal(bytes[Math.min(i + 8 * MiB, size) - 1], expected);
            }
            return "audio";
        },
    });
    await early;
    assert.deepEqual(previews, [2, 20]);
    assert.equal(offset, size);
    assert.equal(decodes, 1);
    assert.equal(dec, "audio");
});

test("direct reads through 100 MiB preserve read and decoder failures", async () => {
    for (const [size, error, decodeFails] of [
        [readLimit, unreadable(), false],
        [1024, new DOMException("Denied", "SecurityError"), false],
        [readLimit, unreadable(), true],
    ]) {
        let decodes = 0;
        const file = {
            size,
            async arrayBuffer() {
                if (!decodeFails) throw error;
                return new ArrayBuffer(1);
            },
            slice() { assert.fail("unexpected retry"); },
        };
        await assert.rejects(prepareAudio(file, {
            browser: {},
            decode() { decodes++; return Promise.reject(error); },
        }), e => e === error);
        assert.equal(decodes, Number(decodeFails));
    }
});

test("failed or truncated slices stop the read before decoding", async () => {
    for (const truncated of [false, true]) {
        const failure = unreadable();
        let reads = 0;
        const file = {
            size: readLimit + 1,
            arrayBuffer() { assert.fail("unexpected whole read"); },
            slice(start, end) {
                return { async arrayBuffer() {
                    if (++reads === 1) return new ArrayBuffer(end - start);
                    if (!truncated) throw failure;
                    return new ArrayBuffer(end - start - 1);
                } };
            },
        };
        await assert.rejects(prepareAudio(file, {
            browser: {}, decode() { assert.fail("partial audio reached decoder"); },
        }), truncated ? /incomplete/i : e => e === failure);
        assert.equal(reads, 2);
    }
});

const rate = 16000;
const silent = seconds => new Float32Array(seconds * rate);
const span = ({ start, audio }) => ({ start: start / rate, end: (start + audio.length) / rate });

test("partial inputs leave the tail and incomplete groups for the next pass", () => {
    assert.deepEqual(previewChunks(splitAudio(silent(35)), 0, 2), []);
    const chunks = splitAudio(silent(130)); // four 30 s chunks and a final 10 s
    assert.equal(chunks.length, 5);
    assert.deepEqual(previewChunks(chunks, 0, 2), chunks.slice(0, 3));
    assert.deepEqual(previewChunks(chunks, 1, 2), chunks.slice(1, 3));
    assert.deepEqual(previewChunks(chunks, 3, 2), []);
    assert.deepEqual(previewChunks(chunks, 1, 1), chunks.slice(1, 4));
});

test("all samples and cuts must match, including a cut changed by later audio", () => {
    const pcm = silent(110).fill(0.25);
    pcm.fill(0, 33 * rate, 34 * rate);
    const partial = pcm.slice(0, 100 * rate);
    const segments = previewChunks(splitAudio(partial), 0, 2).map(span);
    assert.equal(segments.length, 3);
    assert.equal(segments[0].end, 33);
    const opening = { pcm: partial, segments };
    assert.ok(sameOpening(opening, pcm));
    assert.equal(sameOpening(opening, pcm.subarray(0, 94 * rate)), false);
    pcm[85 * rate] += 1e-5;
    assert.equal(sameOpening(opening, pcm), false);
    pcm[85 * rate] = partial[85 * rate];
    pcm.fill(0, 95 * rate, 96 * rate);
    assert.equal(sameOpening(opening, pcm), false);
});

function scenario({ short = false, browser = desktop, infer, model, language, size = mp3.size, id3Bytes } = {}) {
    const events = [], prefix = Promise.withResolvers(), full = Promise.withResolvers();
    const slices = [];
    const extended = Promise.withResolvers();
    const file = {
        ...mp3, size,
        slice(start, end) {
            assert.equal(start, 0);
            slices.push(end);
            if (end > 4 * 1024 ** 2) {
                assert.equal(end, Math.min((browser === noHints ? 12 : 20) * 1024 ** 2, Math.floor(size / 6)));
                return { arrayBuffer: async () => "extended" };
            }
            return { arrayBuffer: async () => "prefix" };
        },
        arrayBuffer: async () => "full",
    };
    const first = new Float32Array((short ? 30 : 36) * 16000);
    const loaded = {
        transcriber: {
            async transcribe(pcm, options) {
                const segments = [...(options.opening ?? [])];
                for (const chunk of previewChunks(splitAudio(pcm), segments.length, 2)) {
                    if (options.previewDone()) break;
                    events.push("infer");
                    const result = infer ? await infer(options) : { words: [{ text: "Hi" }] };
                    const seg = { ...span(chunk), ...result };
                    segments.push(seg);
                    options.onSegment(seg, segments);
                }
                return segments;
            },
            async dispose() { events.push("dispose"); },
        },
    };
    const pending = prepareAudio(file, {
        browser, language, id3Bytes,
        decode(which) {
            events.push(which);
            if (which === "extended") return extended.promise;
            return which === "prefix" ? prefix.promise.then(() => ({ pcm: first })) : full.promise;
        },
        async load() {
            events.push("load");
            await model;
            return loaded;
        },
        show() { events.push("show"); },
    });
    return { pending, prefix, full, events, first, extended, slices };
}

test("the first read grows to 4 MiB only for ID3 tags from 2 MiB up to 4 MiB", async () => {
    const mib = 1024 ** 2;
    for (const [id3Bytes, expected] of [
        [undefined, 2], [2 * mib - 1, 2], [2 * mib, 4], [4 * mib - 1, 4], [4 * mib, 2],
    ]) {
        const { pending, prefix, full, slices } = scenario({ id3Bytes });
        prefix.resolve();
        await setImmediate();
        full.resolve("all");
        const { opening } = await (await pending).early;
        assert.equal(opening.shown, 1);
        assert.deepEqual(slices, [expected * mib]);
    }
});

test("failed or cancelled large-tag previews never retry or start a model", async () => {
    for (const name of ["EncodingError", "AbortError"]) {
        const { pending, prefix, full, events, slices } = scenario({ id3Bytes: 3 * 1024 ** 2 });
        prefix.reject(new DOMException("opening failed", name));
        await setImmediate();
        full.resolve("all");
        assert.deepEqual(await pending, { dec: "all" });
        assert.deepEqual(slices, [4 * 1024 ** 2]);
        assert.deepEqual(events, ["prefix", "full"]);
    }
});

test("full decode success or failure wins over a late large-tag opening", async () => {
    for (const failed of [false, true]) {
        const { pending, prefix, full, events } = scenario({ id3Bytes: 3 * 1024 ** 2, size: 48 * 1024 ** 2 });
        if (failed) {
            full.reject(Error("invalid audio"));
            await assert.rejects(pending, /invalid audio/);
        } else {
            full.resolve("all");
            assert.deepEqual(await pending, { dec: "all" });
        }
        prefix.resolve();
        await setImmediate();
        assert.deepEqual(events, ["prefix", "full"]);
    }
});

test("starts recognition before full decode and returns the completed first chunk", async () => {
    const { pending, full, prefix, events, first } = scenario();
    prefix.resolve();
    await setImmediate();
    assert.deepEqual(events, ["prefix", "full", "load", "infer", "show"]);
    full.resolve("all");
    const { dec, early } = await pending;
    assert.equal(dec, "all");
    const { opening } = await early;
    assert.equal(opening.pcm, first);
    assert.equal(opening.shown, 1);
    assert.equal(opening.segments[0].words[0].text, "Hi");
});

test("the opening respects automatic and explicit transcription languages", async () => {
    for (const language of [null, "fr"]) {
        const seen = [];
        const { pending, prefix, full } = scenario({
            language,
            infer(options) {
                seen.push(options.language);
                return { words: [{ text: "Bonjour" }] };
            },
        });
        prefix.resolve();
        await setImmediate();
        full.resolve("all");
        await (await pending).early;
        assert.deepEqual(seen, [language]);
    }
});

test("a failed or late prefix never delays or replaces the full decode", async () => {
    for (const failed of [true, false]) {
        const { pending, full, prefix, events } = scenario();
        if (failed) prefix.reject(Error("truncated"));
        full.resolve("all");
        assert.deepEqual(await pending, { dec: "all" });
        if (!failed) prefix.resolve();
        await setImmediate();
        assert.deepEqual(events, ["prefix", "full"]);
    }
});

test("small devices read only the full file", async () => {
    const { pending, full, events } = scenario({ browser: {}, id3Bytes: 3 * 1024 ** 2 });
    full.resolve("all");
    assert.deepEqual(await pending, { dec: "all" });
    assert.deepEqual(events, ["full"]);
});

test("short input and failed preview inference keep the loaded model for normal transcription", async () => {
    for (const opts of [{ short: true }, { infer: () => { throw Error("preview failed"); } }]) {
        const { pending, full, prefix, events } = scenario(opts);
        prefix.resolve();
        await setImmediate();
        full.resolve("all");
        const loaded = await (await pending).early;
        assert.ok(loaded.transcriber);
        assert.equal(loaded.opening, undefined);
        assert.ok(!events.includes("show"));
    }
});

test("a slow model never holds up the speaker worker or publishes a late preview", async () => {
    const model = Promise.withResolvers();
    const { pending, full, prefix, events } = scenario({ model: model.promise });
    prefix.resolve();
    await setImmediate();
    full.resolve("all");
    const { dec, early } = await pending;
    assert.equal(dec, "all");
    model.resolve();
    assert.equal((await early).opening, undefined);
    assert.deepEqual(events, ["prefix", "full", "load"]);
});

test("full decode failure releases an in-flight model without showing stale words", async () => {
    const model = Promise.withResolvers();
    const { pending, full, prefix, events } = scenario({ model: model.promise });
    prefix.resolve();
    await setImmediate();
    full.reject(Error("invalid audio"));
    await assert.rejects(pending, /invalid audio/);
    model.resolve();
    await setImmediate();
    assert.deepEqual(events, ["prefix", "full", "load", "dispose"]);
});

test("completing the recording mid-inference reuses the work without an extra display", async () => {
    const inference = Promise.withResolvers();
    const { pending, full, prefix, events } = scenario({ infer: () => inference.promise });
    prefix.resolve();
    await setImmediate();
    assert.ok(events.includes("infer"));
    full.resolve("all");
    const { early } = await pending;
    inference.resolve({ words: [{ text: "Hello" }] });
    assert.equal((await early).opening.shown, 0);
    assert.ok(!events.includes("show"));
});

test("model failures reach normal error handling even when they precede audio decoding", async () => {
    const model = Promise.withResolvers();
    const { pending, full, prefix } = scenario({ model: model.promise });
    prefix.resolve();
    await setImmediate();
    model.reject(Error("model unavailable"));
    await setImmediate();
    full.resolve("all");
    await assert.rejects((await pending).early, /model unavailable/);
});

test("the extended decode continues the same timeline without repeating the first chunk", async () => {
    for (const size of [48, 96]) {
        const { pending, prefix, full, extended, events } = scenario({ size: size * 1024 ** 2 });
        prefix.resolve();
        await setImmediate();
        assert.equal(events.filter(x => x === "show").length, 1);
        extended.resolve({ pcm: silent(130) });
        await setImmediate();
        assert.equal(events.filter(x => x === "show").length, 3);
        full.resolve("all");
        const { opening } = await (await pending).early;
        assert.equal(opening.shown, 3);
        assert.deepEqual(opening.segments.map(s => s.start), [0, 30, 60]);
        assert.ok(sameOpening(opening, silent(150)));
    }
});

test("a failed, inconsistent or slow extension preserves the first result without blocking", async () => {
    for (const kind of ["failed", "changed", "late"]) {
        const { pending, prefix, full, extended, events } = scenario({ size: 64 * 1024 ** 2 });
        prefix.resolve();
        await setImmediate();
        if (kind === "failed") extended.reject(Error("incomplete data"));
        if (kind === "changed") extended.resolve({ pcm: silent(130).fill(1) });
        await setImmediate();
        full.resolve("all");
        const { opening } = await (await pending).early;
        assert.equal(opening.segments.length, 1);
        if (kind === "late") extended.resolve({ pcm: silent(130) });
        await setImmediate();
        assert.equal(events.filter(x => x === "show").length, 1);
    }
});

test("a later preview failure invalidates the entire provisional transcript", async () => {
    let runs = 0;
    const { pending, prefix, full, extended, events } = scenario({
        size: 64 * 1024 ** 2,
        infer() {
            if (runs++) throw Error("group failed");
            return { words: [{ text: "Hello" }] };
        },
    });
    prefix.resolve();
    extended.resolve({ pcm: silent(130) });
    await setImmediate();
    full.resolve("all");
    const loaded = await (await pending).early;
    assert.ok(loaded.transcriber);
    assert.equal(loaded.opening, undefined);
    assert.equal(events.filter(x => x === "show").length, 1);
});

test("only the complete recording needs a shared copy for the speaker worker", async t => {
    const { decodeTo16kMono } = await import("../web/audio.js");
    const pcm = Float32Array.of(0.25, -0.25);
    const original = Object.getOwnPropertyDescriptor(globalThis, "crossOriginIsolated");
    t.after(() => {
        if (original) Object.defineProperty(globalThis, "crossOriginIsolated", original);
        else delete globalThis.crossOriginIsolated;
        delete globalThis.OfflineAudioContext;
    });
    globalThis.crossOriginIsolated = true;
    globalThis.OfflineAudioContext = class {
        async decodeAudioData() {
            // Each decode owns its channel storage, even for the same MP3.
            const channel = pcm.slice();
            return { numberOfChannels: 1, getChannelData: () => channel };
        }
    };
    const partial = await decodeTo16kMono(null, { shared: false });
    assert.deepEqual(partial.pcm, pcm);
    assert.ok(partial.pcm.buffer instanceof ArrayBuffer);
    const full = await decodeTo16kMono(null);
    assert.ok(full.pcm.buffer instanceof SharedArrayBuffer);
    assert.deepEqual(full.pcm, pcm);
    assert.deepEqual(partial.pcm, pcm);
});

test("large MP3s on desktops without memory hints avoid overlapping Nano setup and full decode", async () => {
    const model = Promise.withResolvers();
    const { events, full, prefix, pending } = scenario({ browser: noHints, size: 96 * 1024 ** 2, model: model.promise });
    prefix.resolve();
    await setImmediate();
    assert.ok(events.includes("prefix") && events.includes("load"));
    assert.ok(!events.includes("full"));
    model.resolve();
    await setImmediate();
    assert.ok(events.includes("full") && events.includes("show"));
    full.resolve("audio");
    const { dec, early } = await pending;
    assert.equal(dec, "audio");
    assert.ok((await early).opening);
    assert.equal(events.filter(e => e === "load").length, 1);
});

test("a rejected prefix still hands the preloaded model to full transcription", async () => {
    const { events, full, prefix, pending } = scenario({ browser: noHints, size: 96 * 1024 ** 2 });
    prefix.reject(Error("bad prefix"));
    full.resolve("audio");
    const { dec, early } = await pending;
    assert.equal(dec, "audio");
    assert.ok((await early).transcriber);
    assert.equal(events.filter(e => e === "load").length, 1);
});

test("staged setup failure skips the large decode and early decode failure disposes Nano once", { timeout: 2000 }, async () => {
    const model = Promise.withResolvers();
    const opts = { browser: noHints, size: 96 * 1024 ** 2 };
    const failed = scenario({ ...opts, model: model.promise });
    failed.prefix.resolve();
    model.reject(Error("model unavailable"));
    await assert.rejects(failed.pending, /model unavailable/);
    assert.ok(!failed.events.includes("full"));
    const bad = scenario(opts);
    bad.full.reject(Error("bad audio"));
    await assert.rejects(bad.pending, /bad audio/);
    await setImmediate();
    assert.equal(bad.events.filter(e => e === "dispose").length, 1);
});

test("smaller files and desktops with memory hints keep parallel decoding", async () => {
    for (const [browser, size] of [[noHints, 64 * 1024 ** 2 - 1], [desktop, 96 * 1024 ** 2]]) {
        const model = Promise.withResolvers();
        const { events, prefix, full, pending } = scenario({ browser, size, model: model.promise });
        prefix.resolve();
        await setImmediate();
        assert.ok(events.includes("full") && events.includes("load"));
        full.resolve("audio");
        model.resolve();
        await (await pending).early;
    }
});
