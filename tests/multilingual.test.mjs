import test from "node:test";
import assert from "node:assert/strict";
import { languageCode, languageHint } from "../web/language.js";
import { proposeAdCandidates, segmentSentences } from "../web/ads.js";
import { buildBeats, buildChapterTitlePrompts, chaptersFromNotes } from "../web/chapters.js";

import { restoreText, wordsText } from "../web/transcript.js";
import { combineTranscript } from "../web/combine.js";
import { retime } from "../web/edits.js";
import { captions } from "../web/exports.js";

test("map feed languages without forcing unsupported or malformed hints",()=>{
    assert.equal(languageCode("pt_BR"),"pt");
    assert.equal(languageCode("zh-Hant-TW"),"zh");
    for(const tag of ["",null,"und","multi lang","x-private"]) assert.equal(languageCode(tag),null);
    assert.deepEqual(languageHint({show:{language:"en-US"},episode:{language:"fr-CA"}}),{code:"fr",supported:true});
    assert.deepEqual(languageHint({show:{language:"hi-IN"}}),{code:"hi",supported:false});
});

test("non-English titles, punctuation and sponsorship signals survive downstream stages",()=>{
    const chapters=chaptersFromNotes("00:00 早上好\n00:20 世界新闻",40);
    assert.deepEqual(chapters.map(c=>c.title),["早上好","世界新闻"]);
    assert.match(buildChapterTitlePrompts([{...chapters[0],excerpt:"Une émission en français."}],40)[0],/émission en français/);
    for(const text of ["Este programa está patrocinado por Atlas.","Cette émission est sponsorisée par Atlas.","本期由星星赞助。","برعاية أطلس"]){
        const turns=[{speaker:0,start:0,end:22,text}];
        assert.ok(proposeAdCandidates(segmentSentences(turns),22,[]).length,text);
    }
    const words=["你好。","今天好吗？","很好！"].map((text,start)=>({text,start,end:start+1}));
    assert.equal(segmentSentences([{speaker:0,words}]).length,3);
});

const anchors = tokens => tokens.map((text, start) => ({text, start, end: start + 0.8}));

test("align original punctuation, omitted characters and mixed-language spaces to existing anchors", () => {
    const text = "「今日の話は Open AI」です。你好！";
    const words = anchors(["今日", "の", "は", "Open", "AI", "です", "你", "好"]);
    const restored = restoreText(words, text);
    assert.equal(wordsText(restored), text);
    assert.deepEqual(restored.map(({start,end})=>[start,end]), words.map(({start,end})=>[start,end]));
    assert.equal(words[0].text, "今日");
    const probs = new Float32Array(800 * 8);
    for (let i = 0; i < probs.length; i += 8) probs[i] = 1;
    const combined = combineTranscript(restored, {probs, frames:800});
    assert.deepEqual(combined.turns.map(t=>t.text), [text]);
    assert.deepEqual(segmentSentences(combined.turns).map(s=>s.text), ["「今日の話は Open AI」です。", "你好！"]);
    const edited = retime(combined.turns[0], "「今日の話は OpenAI」です。您好！");
    assert.equal(wordsText(edited), "「今日の話は OpenAI」です。您好！");
    assert.equal(edited.find(w=>w.text==="です。").start, 5);
    assert.equal(edited.at(-1).start, 7);
});

test("chapter boundaries use the aligned sentence starts and captions keep mixed spacing", () => {
    const text = "你好。早安！Open AIです。";
    const words = restoreText(anchors(["你","好","早","安","Open","AI","です"]), text);
    const turn = {speaker:0, words, text, start:0, end:30};
    assert.deepEqual(buildBeats([turn], null, 4).map(b=>[b.start,b.text]), [[0,"你好。早安！"],[4,"Open AIです。"]]);
    for (const format of ["vtt","srt"]) {
        const out = captions({combined:{turns:[turn]},speakerMap:new Map(),audioSeconds:30},format);
        assert.ok(out.includes("你好。早安！Open AI"));
        assert.ok(out.includes("です。"));
    }
});

test("verbatim separators, historical words and mismatched external transcripts", () => {
    const words = anchors(["Hello","world"]);
    assert.equal(wordsText(words), "Hello world");
    assert.equal(wordsText(restoreText(words, "“Hello,”  world!")), "“Hello,”  world!");
    assert.equal(restoreText(words, "Hello everyone"), words);
    assert.equal(restoreText(words, null), words);
});
