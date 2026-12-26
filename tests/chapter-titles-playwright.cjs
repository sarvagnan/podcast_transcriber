// Run offline with PW pointing at Playwright. Stub model work, keeping the
// app's real worker dispatch, chapter callback, completion and failure paths.
const { chromium } = require(process.env.PW || "playwright");
const assert = require("node:assert/strict");
const path = require("node:path");

const speech = `
    export function runSpeechTasks() {
        const words = Array.from({length: 180}, (_, i) => ({text: "Test.", start: i / 10, end: (i+1) / 10}));
        const probs = new Float32Array(2000 * 8);
        for (let i = 0; i < probs.length; i += 8) probs[i] = 1;
        return {words, diarRes: {probs, frames: 2000, segments: [], talkTime: {0: 18}}, loadMs: 0, runMs: 1};
    }`;
const chapters = `
    export function chaptersFromNotes() { return []; }
    export function startChapterEmbeddings() {}
    export function embedBeatsInBrowser() { return {}; }
    export function segmentChaptersFromBeats() {
        return { chapters: Array.from({length: 20}, (_, i) => ({
            title: "Chapter " + (i+1), startTime: i, is_ad: i === 0,
        })), dpMs: 1, embedRunMs: 1, embedLoadMs: 1 };
    }
    export function buildChapterTitlePrompts(items) { return items.map(c => c.title); }`;

(async () => {
    const browser = await chromium.launch({ channel: process.env.PW_CHANNEL });
    try {
        const page = await browser.newPage({ viewport: { width: 1280, height: 720 } });
        const errors = [];
        page.on("pageerror", e => errors.push(e.message));
        const base = "http://127.0.0.1/test/";
        await page.route("**/*", route => {
            const url = route.request().url();
            if (!url.startsWith(base)) return route.abort();
            const file = url.slice(base.length) || "index.html";
            if (file === "audio.js") return route.fulfill({ contentType: "text/javascript",
                body: `
                    export function playFileClip() { throw Error("Unexpected audio preview"); }
                    export function decodeTo16kMono() { return {duration: 20, pcm: [], ms: 0}; }
                ` });
            if (file === "speech.js" || file === "chapters.js")
                return route.fulfill({ contentType: "text/javascript", body: file === "speech.js" ? speech : chapters });
            return route.fulfill({ path: path.join(__dirname, "../web", file) });
        });
        await page.addInitScript(() => {
            // Keep GPU discovery from starting unrelated shader benchmarks.
            Object.defineProperty(navigator, "gpu", { value: { requestAdapter: async () => null } });
            window.Worker = class {
                postMessage(msg) {
                    if (msg.chapterPrompts?.length === 20) window.reply = data => this.onmessage({ data });
                }
                terminate() {}
            };
        });
        for (const fail of [false, true]) {
            await page.goto(base);
            await page.evaluate(async () => { await import("./app.js"); });
            await page.setInputFiles("#audio-file", { name: "silent.wav", mimeType: "audio/wav", buffer: Buffer.alloc(8) });
            await page.evaluate(() => {
                // Avoid codec differences even when the player is created on demand.
                Object.defineProperties(HTMLAudioElement.prototype, {
                    src: { writable: true }, duration: { value: 20 }, currentTime: { value: 0, writable: true },
                });
                for (const id of ["enable-llm", "enable-ads", "save-episode"])
                    document.getElementById(id).checked = false;
                document.getElementById("run-btn").click();
            });
            await page.waitForFunction(() => window.reply || window.__podcastBench?.error);
            assert.equal(await page.evaluate(() => window.__podcastBench.error), undefined);
            await page.evaluate(() => document.querySelector("audio").dispatchEvent(new Event("loadedmetadata")));
            await page.fill(".find input", "test");
            await page.locator('[data-id="down"]').click();
            await page.evaluate(async fail => {
                await document.fonts.ready;
                const $ = s => document.querySelector(s);
                const list = $(".chapter-list");
                const selected = $(".match.selected"), count = $(".matches span").textContent;
                const edit = $('.ch-title[data-ch="2"]');
                edit.value = "My title";
                edit.dispatchEvent(new Event("input"));
                const rows = [...list.children], pins = [...$(".pins").children];
                rows[14].focus();
                list.scrollTop = 300;
                const top = list.scrollTop;
                const check = (ok, msg) => { if (!ok) throw Error(msg); };
                check(top > 0, "fixture needs a scrollable list");
                check(selected, "expected selected transcript word");
                check(pins.length === 19, "expected pins for all 19 non-zero starts");
                const send = (index, title, summary = "") => reply({ type: "chapter_title", index, title: {title, summary} });
                const long = "Long <tag> 世界 ".repeat(50);
                send(19, long, "<b>plain text</b>");
                check(rows[19] === list.children[19], "worker replaced the focused list's buttons");
                check(rows[19].querySelector("b").textContent === long, "title must be plain text");
                const summary = rows[19].querySelector("small");
                send(19, long, "<b>plain text</b>");
                check(summary === rows[19].querySelector("small"), "duplicate replaced summary");
                check(rows[19].querySelector("small").textContent === "<b>plain text</b>", "summary must be plain text");
                send(19, "Last");
                check(!rows[19].querySelector("small"), "stale summary");
                send(2, "Generated");
                send(-1, "Invalid");
                send(20, "Invalid");
                send(0, "Intro");
                window.checkPlayer = () => {
                    check(rows.every((el, i) => el === list.children[i]), "replaced buttons");
                    check(pins.every((el, i) => el === $(".pins").children[i]), "replaced pins");
                    check(document.activeElement === rows[14] && list.scrollTop === top, "lost focus or scroll");
                    check(selected === $(".match.selected") && count === $(".matches span").textContent, "lost search");
                    check(rows[0].matches("[aria-current]") && rows[0].querySelector(".ad-label"), "lost ad");
                    check($(".track-text small").textContent === "Ad · Intro", "wrong current title");
                    check(rows[2].querySelector("b").textContent === "My title", "lost quick edit");
                };
                checkPlayer();
                reply(fail ? {type: "error", error: "injected failure"} : {type: "done", result: {
                    chapterTitles: [{title: "Intro"}, {title: "Final only"}, {title: "Generated"}],
                }});
            }, fail);
            await page.waitForFunction(() => !document.querySelector("#run-btn").disabled);
            assert.equal(await page.evaluate(() => !!window.__podcastBench.error), fail);
            await page.evaluate(() => {
                reply({type: "chapter_title", index: 0, title: {title: "Late"}});
                checkPlayer();
            });
            const titles = await page.locator(".chapter-list b").allTextContents();
            assert.equal(titles[1], fail ? "Chapter 2" : "Final only");
            assert.equal(titles[19], "Last");
            await page.locator('[data-id="next"]').click();
            assert.equal(await page.locator(".track-text small").textContent(), titles[1]);
        }
        const rebuilt = await page.evaluate(async () => {
            const { createPlayer } = await import("./player.js");
            const root = document.createElement("main");
            const player = createPlayer(root);
            const items = [{startTime: 0, title: "Start"}, {startTime: 10, title: "Next"}];
            const load = duration => player.load({duration, chapters: items, src: "", title: "Test"});
            const pin = () => root.querySelector(".pins i").style.left;
            load(20);
            const original = pin();
            load(40);
            const reloaded = pin();
            items[1].startTime = 20;
            player.setChapters(items);
            const moved = pin();
            items[0].is_ad = true;
            player.setChapters(items);
            const ad = root.querySelector(".track-text small").textContent;
            player.setChapters(items, "", () => document.createElement("input"));
            player.renameChapter(0, "Edited");
            const editing = root.querySelectorAll(".chapter-list input").length;
            player.setChapters(items);
            items.pop();
            player.setChapters(items);
            return {original, reloaded, moved, ad, editing, buttons: root.querySelectorAll(".chapter-list button").length,
                pins: root.querySelectorAll(".pins i").length};
        });
        assert.deepEqual(rebuilt, {original: "50%", reloaded: "25%", moved: "50%", ad: "Ad · Start",
            editing: 2, buttons: 1, pins: 0});
        assert.deepEqual(errors, []);
        console.log("Streamed chapter titles, completion and partial failure passed.");
    } finally {
        await browser.close();
    }
})().catch(error => { console.error(error); process.exitCode = 1; });
