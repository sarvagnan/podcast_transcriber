// node tests/library-playwright.cjs [webkit|chromium|firefox] [persistent]
const assert = require("node:assert/strict");
const path = require("node:path");
const engine = require(process.env.PW || "playwright")[process.argv[2] || "webkit"];

(async () => {
    const persistent = process.argv[3] === "persistent";
    const options = { channel: process.env.PW_CHANNEL };
    const browser = persistent ? await engine.launchPersistentContext("", options) : await engine.launch(options);
    try {
        const page = await browser.newPage();
        await page.route("http://localhost/**", route => route.request().url().endsWith("/library.js")
            ? route.fulfill({ path: path.join(__dirname, "../web/library.js"), contentType: "text/javascript" })
            : route.fulfill({ contentType: "text/html", body: "<!doctype html>" }));
        await page.goto("http://localhost/");
        // page.evaluate has no timeout. A failed Blob write can leave the promise pending forever.
        async function step(label, fn) {
            let timer;
            try {
                return await Promise.race([page.evaluate(fn), new Promise((_, reject) => {
                    timer = setTimeout(() => reject(new Error(label + " stalled")), 5000);
                })]);
            } finally { clearTimeout(timer); }
        }
        await step("saveEpisode", async () => {
            const { saveEpisode } = await import("./library.js");
            const art = new Blob(["cover"], { type: "image/png" });
            const file = new File([Uint8Array.of(0, 42, 255)], "talk.mp3", { type: "audio/mpeg", lastModified: 1234 });
            await saveEpisode({ id: "a", processedAt: 1, art }, { title: "Talk" }, file, { names: ["A"] });
        });
        async function read() {
            const { recentEpisodes, readEpisode } = await import("./library.js");
            const [row, data, file, changes] = await readEpisode("a");
            const [listed] = await recentEpisodes();
            return [row.id, data.title, file.name, file.type, file.lastModified,
                [...new Uint8Array(await file.arrayBuffer())], row.art.type, await row.art.text(),
                listed.art.type, await listed.art.text(), changes.names, row.position, listed.position];
        }
        const expected = ["a", "Talk", "talk.mp3", "audio/mpeg", 1234, [0, 42, 255],
            "image/png", "cover", "image/png", "cover"];
        assert.deepEqual(await step("readEpisode", read), [...expected, ["A"], undefined, undefined]);
        await step("save position and edits", async () => {
            const { savePosition, saveEdits } = await import("./library.js");
            const row = { id: "a", processedAt: 1, position: 7 };
            await savePosition(row);
            await saveEdits(row, { names: ["B"] });
        });
        await page.reload();
        assert.deepEqual(await step("read after reload", read), [...expected, ["B"], 7, 7]);

        // A quota error (even on the first write after reload) must not be
        // mistaken for lack of Blob support. A failed request must roll back
        // the entire replacement, including recent metadata, position and edits.
        assert.deepEqual(await step("failed replacements", async () => {
            const { saveEpisode } = await import("./library.js");
            const put = IDBObjectStore.prototype.put;
            const errors = [];
            for (const failure of ["quota", "duplicate"]) {
                IDBObjectStore.prototype.put = function(value, key) {
                    if (failure === "quota") {
                        IDBObjectStore.prototype.put = put;
                        throw new DOMException("Full", "QuotaExceededError");
                    }
                    if (this.name === "audio" && key === "a") return this.add(value, key);
                    return put.call(this, value, key);
                };
                try {
                    await saveEpisode({ id: "a", processedAt: 2 }, {}, new Blob(["replacement"]));
                } catch (error) {
                    errors.push(error.name);
                } finally {
                    IDBObjectStore.prototype.put = put;
                }
            }
            return errors;
        }), ["QuotaExceededError", "ConstraintError"]);
        assert.deepEqual(await step("read after rollback", read), [...expected, ["B"], 7, 7]);

        // Exercise the fallback on browsers that normally store native Blobs too.
        await page.reload();
        assert.deepEqual(await step("plain Blob replacement", async () => {
            const { saveEpisode, readEpisode } = await import("./library.js");
            const put = IDBObjectStore.prototype.put;
            IDBObjectStore.prototype.put = function(value, key) {
                if (value instanceof Blob || value.art instanceof Blob) throw new DOMException("", "DataCloneError");
                return put.call(this, value, key);
            };
            const art = new Blob(["new"], { type: "image/jpeg" });
            const audio = new Blob(["audio"], { type: "audio/ogg" });
            try {
                await saveEpisode({ id: "a", processedAt: 3, art }, {}, audio);
            } finally {
                IDBObjectStore.prototype.put = put;
            }
            const [row, , file, edits] = await readEpisode("a");
            return [file instanceof File, file.type, await file.text(), await row.art.text(), row.position, edits];
        }), [false, "audio/ogg", "audio", "new", undefined, undefined]);
        assert.deepEqual(await step("removeEpisode", async () => {
            const { removeEpisode, readEpisode, recentEpisodes } = await import("./library.js");
            await removeEpisode("a");
            return [await readEpisode("a"), await recentEpisodes()];
        }), [[undefined, undefined, undefined], []]);
        console.log(engine.name(), persistent ? "persistent" : "ephemeral", "episode storage passed");
    } finally {
        await browser.close();
    }
})().catch(error => { console.error(error); process.exitCode = 1; });
