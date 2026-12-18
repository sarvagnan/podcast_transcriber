import assert from "node:assert/strict";
import test from "node:test";
import { speakerLabel } from "../web/player.js";
import { applyEdits, chapterTime, draftEpisode, editHistory, editsFor, retime } from "../web/edits.js";

test("first names are per voice, including identical first names and generic labels", () => {
    const seen = new Set();
    const names = ["Ada Lovelace", "Grace Hopper", "Ada James", "Speaker 3", "Unknown speaker", "Björk"];
    const labels = [0,1,0,2,1,2,3,3,4,4,5,5].map(id => speakerLabel(seen,id,names[id]));
    assert.deepEqual(labels, ["Ada Lovelace", "Grace Hopper", "Ada", "Ada James", "Grace", "Ada",
        "Speaker 3", "Speaker 3", "Unknown speaker", "Unknown speaker", "Björk", "Björk"]);
});

const turn = {
    speaker: 1, start: 0, end: 15, text: "one two three four five",
    words: ["one","two","three","four","five"].map((text,i) => ({ text, start: i*3, end: i*3+1 })),
};

test("corrections anchor surviving words even across multiple gaps and pauses", () => {
    const words = retime(turn, "one two-and a-half three five");
    assert.deepEqual(words.map(w=>w.start), [0,3,3.5,6,12]);
    assert.equal(words[3], turn.words[2]);
    const inserted = retime(turn, "one hello two three four five");
    assert.equal(inserted[1].start, 1);
    assert.equal(inserted[2].start, 3);
    assert.equal(retime(turn, "replacement")[0].start, 0);
    assert.deepEqual(retime(turn, "one three fourth five").map(w=>w.start), [0,6,9,12]);
    const sparse = { ...turn, words: turn.words.map(({text,start})=>({text,start})) };
    assert.deepEqual(retime(sparse, "new words three four five").map(w=>w.start), [0,3,6,9,12]);
});

test("chapter times support seconds, minutes and hours and reject invalid fields", () => {
    assert.equal(chapterTime(" 1:03:09.5 "), 3789.5);
    assert.equal(chapterTime("90:00"), 5400);
    assert.equal(chapterTime("75"), 75);
    for (const t of ["", "-1", "1:60", ":32", "01:99:03", "1.2:30", "2:1:1:1", "0x12"]) {
        assert.ok(Number.isNaN(chapterTime(t)));
    }
});

test("draft, save and reopen preserve original data and reconcile ad ranges", () => {
    const base = { speakerMap: new Map(), combined: { turns: [turn] },
        chapters: [{startTime:0, title:"Intro"}, {startTime:5, title:"Old ad", is_ad:true}, {startTime:12, title:"Outro"}],
        ads: [{start:4,end:13,duration:9,sponsor:"A"}] };
    const before = structuredClone(base);
    const draft = draftEpisode(base);
    draft.names.set(1,"Ada Lovelace");
    draft.texts[0] = "one two three fourth five";
    draft.chapters[1].is_ad = false;
    draft.chapters.splice(2,0,{startTime:9,title:"New ad",is_ad:true});
    const saved = JSON.parse(JSON.stringify(editsFor(base,draft)));
    const result = applyEdits(base,saved,15);
    assert.deepEqual(base,before);
    assert.deepEqual(result.chapters.map(c=>c.endTime),[5,9,12,15]);
    assert.deepEqual(result.ads.map(a=>[a.start,a.end]),[[4,5],[9,12],[12,13]]);
    assert.equal(result.speakerMap.get(1).name,"Ada Lovelace");
    assert.equal(result.combined.turns[0].words[3].text,"fourth");
    assert.deepEqual(applyEdits(base,editsFor(base,draftEpisode(result)),15),result);
});

test("history persists grouped edits, undoable restore and redo without storing the transcript", () => {
    const base = { combined: {turns:[turn]}, speakerMap:new Map(), ads:[],
        chapters:[{startTime:0,title:"Opening"}] };
    const log = editHistory(base, draftEpisode(base));
    log.change(d => d.names.set(1,"Ada Lovelace"));
    log.change(d => d.texts[0] = "Corrected");
    log.change(d => d.chapters.push({startTime:3, title:"Interview", is_ad:false}));
    log.change(d => d.chapters[1].is_ad = true);
    const expected = structuredClone(log.draft);
    log.restore();
    assert.equal(log.isOriginal,true);
    log.undo();
    assert.deepEqual(log.draft,expected);
    const saved = JSON.parse(JSON.stringify(log.serialize()));
    assert.equal(saved.history.cursor,4);
    assert.equal(saved.history.actions.length,5);
    assert.deepEqual(saved.history.actions[0],[["name",1,"Speaker 1","Ada Lovelace"]]);
    assert.ok(!JSON.stringify(saved).includes('"words"'));
    const next = editHistory(base, draftEpisode(applyEdits(base,saved,15)),saved.history);
    next.redo();
    assert.deepEqual(next.draft,draftEpisode(base));
    next.undo();
    next.undo();
    assert.equal(next.draft.chapters[1].is_ad,false);
    next.undo();
    assert.equal(next.draft.chapters.length,1);
    next.change(d => d.texts[0] = "New branch");
    assert.equal(next.canRedo,false);
    assert.equal(saved.history.actions.length,5);
    assert.equal(turn.text,"one two three four five");
});

test("50 action limit never discards the original", () => {
    const base = { combined:{turns:[turn]}, speakerMap:new Map(), ads:[], chapters:[] };
    const log = editHistory(base,draftEpisode(base));
    for (let i=1;i<=55;i++) log.change(d => d.names.set(1,"Name "+i));
    assert.equal(log.serialize().history.actions.length,50);
    while (log.canUndo) log.undo();
    assert.equal(log.draft.names.get(1),"Name 5");
    log.restore();
    assert.equal(log.draft.names.get(1),"Speaker 1");
    assert.equal(log.canRedo,false);
});
