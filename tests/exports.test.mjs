import assert from "node:assert/strict";
import { test } from "node:test";
import { spawnSync } from "node:child_process";
import { captions, chapterList, podcastChapters } from "../web/exports.js";
import { chapteredMP3, embeddedMetadata } from "../web/artwork.js";

const episode = {audioSeconds:3603, speakerMap:new Map([[0,{name:"María Chen"}]]),
    combined:{turns:[{speaker:0,words:[{start:3599.9998,end:3601,text:"¡Hola!"},{start:3601,end:3602,text:"世界"}]}]}};
const chapters = [{startTime:0,title:"Présentation"},{startTime:1.25,title:"世界",is_ad:true}];

function legacyFrame(id, ...chunks) {
    const data = Buffer.concat(chunks.map(chunk => Buffer.from(chunk)));
    const size = Buffer.alloc(3);
    size.writeUIntBE(data.length, 0, 3);
    return Buffer.concat([Buffer.from(id), size, data]);
}

function legacyMP3(tag, audio, flags = 0) {
    const size = [21,14,7,0].map(shift => (tag.length >>> shift) & 127);
    return new Blob(["ID3", Uint8Array.of(2,0,flags,...size), tag, audio]);
}

test("v2.2 artwork, encoder, comments and audio survive conversion to chaptered v2.3", async () => {
    const jpeg = Buffer.concat([Buffer.from([255,216,255,224]), Buffer.alloc(300, 42)]);
    const audio = Buffer.from([255,251,144,100,10,40]);
    const tag = Buffer.concat([
        legacyFrame("TSS", "\0Logic Pro"),
        legacyFrame("COM", "\0engiTunNORM\0level"),
        legacyFrame("COM", "\0engiTunSMPB\0delay"),
        legacyFrame("PIC", "\0JPG", [3,0], jpeg),
        legacyFrame("XYZ", "opaque"),
        Buffer.alloc(40),
    ]);
    const input = legacyMP3(tag, audio);
    const exported = await chapteredMP3(input, chapters, 3);
    const bytes = Buffer.from(await exported.arrayBuffer());
    assert.equal(bytes[3], 3);
    assert.deepEqual(bytes.subarray(-audio.length), audio);
    assert.ok(bytes.includes("TSSE") && bytes.includes("Logic Pro"));
    assert.ok(bytes.includes("iTunNORM") && bytes.includes("iTunSMPB"));
    assert.ok(bytes.includes("PRIV") && bytes.includes("opaque"));
    assert.ok(bytes.includes("APIC") && bytes.includes("image/jpeg"));
    for (const file of [input,exported]) {
        const {cover} = await embeddedMetadata(file);
        assert.equal(cover.type, "image/jpeg");
        assert.deepEqual(Buffer.from(await cover.arrayBuffer()), jpeg);
    }
    assert.deepEqual((await embeddedMetadata(exported)).chapters.map(c=>c.title),chapters.map(c=>c.title));
});

test("v2.2 unsynchronisation is removed before reading frame lengths, invalid tags fail safely", async () => {
    const audio = Buffer.from([255,251,144,100]);
    const image = Buffer.of(255,0,0,255,226,1);
    const frame = legacyFrame("PIC", "\0PNG", [3,0], image);
    const synced = Buffer.concat([frame.subarray(0,-image.length),Buffer.of(255,0,0,0,255,0,226,1)]);
    const input = legacyMP3(synced,audio,128);
    for (const file of [input, await chapteredMP3(input,chapters,3)]) {
        const {cover} = await embeddedMetadata(file);
        assert.deepEqual(Buffer.from(await cover.arrayBuffer()),image);
    }
    await assert.rejects(chapteredMP3(legacyMP3(frame,audio,64),chapters,3),/compressed/i);
    await assert.rejects(chapteredMP3(legacyMP3(frame.subarray(0,-1),audio),chapters,3),/invalid|truncated/i);
});

test("timed captions handle rounding, speaker names and Unicode", () => {
    assert.match(captions(episode,"srt"),/01:00:00,000 --> 01:00:02,000\nMaría Chen: ¡Hola! 世界/);
    assert.match(captions(episode,"vtt"),/^WEBVTT\n\n01:00:00.000 --> 01:00:02.000\n<v María Chen>¡Hola! 世界<\/v>/);
    assert.match(chapterList(chapters),/00:00:01 \[Ad\] 世界/);
});

test("MP3 chapter replacement keeps audio bytes and handles nested tables of contents", async () => {
    const raw = Uint8Array.of(255,251,144,100,10,40);
    const audio = new Blob([raw]);
    const many = Array.from({length:300},(_,startTime)=>({startTime,title:"Part "+startTime}));
    const tagged = await chapteredMP3(audio,many,300);
    assert.equal((await embeddedMetadata(tagged)).chapters.length,300);
    const updated = await chapteredMP3(tagged,chapters,3);
    assert.deepEqual(new Uint8Array(await updated.slice(-raw.length).arrayBuffer()),raw);
    assert.deepEqual((await embeddedMetadata(updated)).chapters.map(c=>c.title),chapters.map(c=>c.title));
    await assert.rejects(chapteredMP3(new Blob(["RIFF"]),chapters,5), /MP3/);
});

test("FFmpeg reads both caption formats and chapter exports from ID3v2.2, v2.3 and v2.4", async t => {
    if (["ffmpeg","ffprobe"].some(bin=>spawnSync(bin,["-version"]).status!==0)) return t.skip("Requires FFmpeg");
    function run(bin,args,input) {
        const r=spawnSync(bin,["-v","error",...args],{input});
        assert.equal(r.status,0,r.stderr.toString());
        return r.stdout;
    }
    for (const format of ["srt","vtt"]) {
        const out=run("ffmpeg",["-i","pipe:0","-f","srt","-"],captions(episode,format));
        assert.match(out.toString(),/¡Hola! 世界/);
    }
    for (const v of ["2","3","4"]) {
        let mp3=run("ffmpeg",["-f","lavfi","-i","sine=duration=3","-metadata","title=Test","-id3v2_version",v==="2"?"0":v,"-f","mp3","-"]);
        if (v === "2") {
            const tag = Buffer.concat([legacyFrame("TT2","\0Test"),legacyFrame("TP1","\0Artist"),Buffer.alloc(512)]);
            mp3 = Buffer.from(await legacyMP3(tag, mp3).arrayBuffer());
        }
        const data=Buffer.from(await (await chapteredMP3(new Blob([mp3]),chapters,3)).arrayBuffer());
        const probe=JSON.parse(run("ffprobe",["-show_chapters","-show_format","-of","json","-"],data));
        assert.equal(probe.format.tags.title,"Test");
        if (v === "2") assert.equal(probe.format.tags.artist,"Artist");
        assert.deepEqual(probe.chapters.map(c=>[Number(c.start_time),c.tags.title]),chapters.map(c=>[c.startTime,c.title]));
        const decode = input=>run("ffmpeg",["-i","-","-f","s16le","-"],input);
        assert.deepEqual(decode(mp3),decode(data));
    }
});

test("Podcasting 2.0 chapters preserve ordered numeric seconds, titles and ad extensions", () => {
    for (const chapterSource of ["embedded", "show-notes", "native", "local"]) {
        const original = structuredClone(chapters);
        const payload = podcastChapters({chapterSource, audioSeconds:3, chapters});
        const data = JSON.parse(JSON.stringify(payload));
        assert.equal(data.version, "1.2.0");
        assert.ok(Array.isArray(data.chapters));
        assert.deepEqual(data.chapters.map(c => c.startTime), [0, 1.25]);
        assert.deepEqual(data.chapters.map(c => c.title), ["Présentation", "世界"]);
        assert.ok(data.chapters[1].is_ad);
        assert.deepEqual(chapters, original);
    }
});

test("captions split long turns and escape markup across a speaker change", () => {
    const words = Array.from({length:24}, (_,i) => ({text:"hello",start:i/2,end:(i+1)/2}));
    const state = {audioSeconds:14,speakerMap:new Map(),combined:{turns:[
        {speaker:0,words}, {speaker:-1,start:12,end:14,text:"<end>"}
    ]}};
    const vtt = captions(state,"vtt");
    assert.match(vtt, /<v Unknown speaker>&lt;end&gt;<\/v>/);
    assert.equal(vtt.match(/ --> /g).length,4);
    assert.match(vtt, /hello\nhello/);
});
