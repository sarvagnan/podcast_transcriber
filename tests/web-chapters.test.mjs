import assert from "node:assert/strict";
import test from "node:test";
import { chapteredMP3, embeddedMetadata } from "../web/artwork.js";
import { adaptiveDpSegment, chaptersFromNotes } from "../web/chapters.js";

function size(number, bits = 8) {
    return Buffer.from([3, 2, 1, 0].map(i => (number >>> (bits * i)) & ((1 << bits) - 1)));
}

function frame(id, payload, version, flags = 0) {
    return Buffer.concat([Buffer.from(id), size(payload.length, version === 4 ? 7 : 8), Buffer.of(0, flags), payload]);
}

function tag(version, frames, flags = 0) {
    const bytes = Buffer.concat(frames);
    return new Blob(["ID3", Uint8Array.of(version, 0, flags), size(bytes.length, 7), bytes]);
}

function chapter(version, start, end, title) {
    const encoded = version === 4
        ? Buffer.from("\x03" + title + "\x00", "utf8")
        : Buffer.concat([Buffer.from([1]), Buffer.from("\ufeff" + title + "\x00", "utf16le")]);
    return frame("CHAP", Buffer.concat([
        Buffer.from("part-" + start + "\0"), size(start), size(end), Buffer.alloc(8, 255),
        frame("TIT2", encoded, version),
    ]), version);
}

for (const version of [3, 4]) {
    test(`ID3v2.${version} preserves titles and millisecond boundaries before and after the cover`, async () => {
        const title = "One & two — 音楽 " + "A".repeat(145);
        const file = tag(version, [
            chapter(version, 57678, 151098, title),
            frame("APIC", Buffer.from("\0image/jpeg\0\x03\0cover"), version),
            chapter(version, 0, 57678, "Original"),
        ]);
        const { cover, chapters, id3Bytes } = await embeddedMetadata(new Blob([file, "audio"]));
        assert.equal(id3Bytes, file.size);
        assert.equal(await cover.text(), "cover");
        assert.deepEqual(chapters, [
            { startTime: 0, endTime: 57.678, title: "Original" },
            { startTime: 57.678, endTime: 151.098, title },
        ]);
    });
}

test("the ID3 size includes a v2.4 footer and is omitted for a truncated tag", async () => {
    const header = Uint8Array.of(4, 0, 0x10, ...size(128, 7));
    const tag = new Blob(["ID3", header, new Uint8Array(128), "3DI", header]);
    assert.equal((await embeddedMetadata(new Blob([tag, "audio"]))).id3Bytes, tag.size);
    assert.equal((await embeddedMetadata(tag.slice(0, 100))).id3Bytes, undefined);
});

const audio = Buffer.of(255, 251, 144, 100);
const pictureHeader = Buffer.from("\0image/jpeg\0\x03\0");

async function checkArtwork(input, expected, nextFrame) {
    const exported = await chapteredMP3(input, [{ startTime: 0, title: "New" }], 3);
    for (const file of [input, exported]) {
        const { cover } = await embeddedMetadata(file);
        assert.deepEqual(Buffer.from(await cover.arrayBuffer()), expected);
    }
    const bytes = Buffer.from(await exported.arrayBuffer());
    assert.deepEqual(bytes.subarray(-audio.length), audio);
    assert.ok(bytes.includes(nextFrame));
}

// Run with a small JS heap using node --max-old-space-size=16 --test tests/web-chapters.test.mjs
test("ID3v2.3 decodes a large unsynchronised cover before applying frame sizes", async () => {
    const image = Buffer.alloc(2 * 1024 * 1024, 42);
    image.set([255, 0, 255, 224]);
    const encoded = Buffer.concat([Buffer.of(255, 0, 0, 255, 0, 224), image.subarray(4)]);
    // v2.3 declares the original APIC length, but the tag length includes inserted zeros.
    const header = Buffer.concat([Buffer.from("APIC"), size(pictureHeader.length + image.length), Buffer.alloc(2)]);
    const next = frame("TIT2", Buffer.from("\0After cover"), 3);
    const input = new Blob([tag(3, [header, pictureHeader, encoded, next], 0x80), audio]);
    await checkArtwork(input, image, next);
});

for (const [tagFlags, frameFlags] of [[0, 0], [0, 2], [0x80, 0], [0x80, 2]]) {
    test(`ID3v2.4 respects unsynchronisation bits (tag ${tagFlags}, frame ${frameFlags})`, async () => {
        const image = Buffer.of(255, 0, 255, 224, 255, 255);
        const encoded = tagFlags || frameFlags ? Buffer.of(255, 0, 0, 255, 0, 224, 255, 0, 255, 0) : image;
        const payload = Buffer.concat([size(pictureHeader.length + image.length, 7), pictureHeader, encoded]);
        const apic = frame("APIC", payload, 4, frameFlags | 1); // Data length indicator.
        const next = frame("PRIV", Buffer.from("owner\0data"), 4);
        const input = new Blob([tag(4, [apic, next], tagFlags), audio]);
        await checkArtwork(input, image, next);
    });
}

test("absent and malformed chapters leave generation available", async () => {
    for (const file of [new Blob(["no header"]), tag(3, [
        frame("CHAP", Buffer.from("truncated\0"), 3),
        chapter(3, 0xffffffff, 0xffffffff, "Unknown start"),
    ])]) {
        assert.deepEqual((await embeddedMetadata(file)).chapters, []);
    }
});

test("show-note chapters preserve start times and topic text, even without a zero marker", () => {
    const chapters = chaptersFromNotes([
        "Topics", "1:41 Pelicans-Nets trade (Trey Murphy III, Michael Porter Jr.)",
        "23:45 Pelicans-Suns early returns", "1:05:07 Liberty hire James Wade",
    ].join("\n"), 4133.5);
    assert.deepEqual(chapters, [
        { startTime: 101, endTime: 1425, title: "Pelicans-Nets trade (Trey Murphy III, Michael Porter Jr.)" },
        { startTime: 1425, endTime: 3907, title: "Pelicans-Suns early returns" },
        { startTime: 3907, endTime: 4133.5, title: "Liberty hire James Wade" },
    ]);
});

test("show notes accept bullet lists, brackets, links, nonbreaking spaces and topic-first labels", () => {
    const notes = [
        "- (00:00) Welcome!", "• [00:43] — First topic (https://example.org/story)",
        "1. 14:15\u00a0Next topic", "Music (18:30)", "Recap – 1:01:00.500",
    ].join("\r\n");
    assert.deepEqual(chaptersFromNotes(notes).map(c => [c.startTime, c.title]), [
        [0, "Welcome!"], [43, "First topic"], [855, "Next topic"], [1110, "Music"], [3660.5, "Recap"],
    ]);
});

test("invalid, duplicate, backwards and out-of-range markers cannot break chapter seeking", () => {
    const notes = "00:00 Intro\n1:75 Invalid\n1:00:77 Invalid\n03:00 News\n3:00 Duplicate\n0:20 Earlier\n4:00 Past end";
    assert.deepEqual(chaptersFromNotes(notes, 240), [
        { startTime: 0, endTime: 180, title: "Intro" },
        { startTime: 180, endTime: 240, title: "News" },
    ]);
});

test("incidental times and isolated or untitled markers leave generation available", () => {
    for (const notes of [undefined, "", "Starting at 1:38 and ending at 5:15", "We discuss X (4:43) then Y (6:00).",
        "3:14 One reference", "0:00\n3:00\n4:15", "0:00 Intro\n1:17 -"]) {
        assert.deepEqual(chaptersFromNotes(notes), []);
    }
});

function segments(n) {
    return Array.from({ length: n }, (_, i) =>
        ({ speaker: "Speaker 0", start: i * 20, end: (i + 1) * 20 }));
}

test("long homogeneous recordings split at eligible beats within ten minutes", () => {
    const beats = segments(108);
    const { cuts } = adaptiveDpSegment(new Float32Array(108).fill(1), 1, beats, 2160);
    let previous = 0;
    for (const index of [...cuts, beats.length]) {
        assert.ok(index - previous >= 3);
        assert.ok((index - previous) * 20 <= 600);
        previous = index;
    }
});

test("a small change in the starting penalty preserves distinct four-minute topics", () => {
    const beats = segments(108);
    const vectors = beats.flatMap((_, i) => {
        const theta = 0.3 * Math.floor(i / 12);
        return [Math.cos(theta), Math.sin(theta)];
    });
    for (const lamScale of [4.9, 5, 5.1]) {
        const { cuts } = adaptiveDpSegment(vectors, 2, beats, 2160, { lamScale });
        assert.deepEqual(cuts, [12, 24, 36, 48, 60, 72, 84, 96]);
    }
});

test("long gaps never create a timestamp in silence or an invalid edge cut", () => {
    const beats = [0, 1, 2, 3, 4, 5, 1790, 1793, 1795, 1798].map(start =>
        ({ start, end: start + 1, speaker: "Host" }));
    const { cuts } = adaptiveDpSegment(new Float32Array(10).fill(1), 1, beats, 1800);
    assert.deepEqual(cuts, []);
});
