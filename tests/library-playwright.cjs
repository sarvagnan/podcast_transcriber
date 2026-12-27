// node tests/library-playwright.cjs [webkit|chromium|firefox] [persistent]
const assert = require("node:assert/strict");
const path = require("node:path");
const engine = require(process.env.PW || "playwright")[process.argv[2] || "webkit"];

(async () => {
    const persistent = process.argv[3] === "persistent";
    const options = { channel: process.env.PW_CHANNEL };
    const browser = persistent ? await engine.launchPersistentContext("", options) : await engine.launch(options);
    try {
        const context = persistent ? browser : await browser.newContext();
        const page = await context.newPage();
        await context.route("http://localhost/**", route => route.request().url().endsWith("/library.js")
            ? route.fulfill({ path: path.join(__dirname, "../web/library.js"), contentType: "text/javascript" })
            : route.fulfill({ contentType: "text/html", body: "<!doctype html>" }));
        await page.goto("http://localhost/");
        // page.evaluate has no timeout. A failed Blob write can leave the promise pending forever.
        async function step(label, fn, tab = page, arg = persistent) {
            let timer;
            try {
                return await Promise.race([tab.evaluate(fn, arg), new Promise((_, reject) => {
                    // Disk-backed profiles can wait behind slow writes on a busy host.
                    timer = setTimeout(() => reject(new Error(label + " stalled")), persistent ? 60000 : 5000);
                })]);
            } finally { clearTimeout(timer); }
        }
        await step("saveEpisode", async persistent => {
            const { saveEpisode } = await import("./library.js");
            const art = new Blob(["cover"], { type: "image/png" });
            const file = new File([Uint8Array.of(0, 42, 255)], "talk.mp3", { type: "audio/mpeg", lastModified: 1234 });
            if (persistent) file.arrayBuffer = () => { throw new Error("Unnecessary audio copy"); };
            const data = { title: "Talk", chapters: [{ startTime: 0, title: "Original" }] };
            await saveEpisode({ id: "a", processedAt: 1, art }, data, file, { names: ["A"] });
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
        if (persistent) {
            // Verify the native storage format directly and seed legacy speaker and chapter edits.
            assert.deepEqual(await step("native records and legacy edits", async () => {
                const { readEpisode } = await import("./library.js");
                const native = await new Promise((resolve, reject) => {
                    const req = indexedDB.open("podcast-transcriber");
                    req.onerror = () => reject(req.error);
                    req.onsuccess = () => {
                        const db = req.result;
                        const tx = db.transaction(["recent", "audio", "edits"], "readwrite");
                        const row = tx.objectStore("recent").get("a");
                        const audio = tx.objectStore("audio").get("a");
                        tx.objectStore("edits").put({ processedAt: 1,
                            speakerMap: new Map([[0, { name: "Legacy" }]]), titles: ["Intro"] }, "a");
                        tx.oncomplete = () => resolve([row.result.art instanceof Blob, audio.result instanceof File]);
                        tx.onabort = () => reject(tx.error);
                        db.close();
                    };
                });
                const [, , , legacy] = await readEpisode("a");
                return [...native, legacy.names, legacy.chapters[0].title];
            }), [true, true, [[0, "Legacy"]], "Intro"]);
            await step("restore edits", async () => {
                const { saveEdits } = await import("./library.js");
                await saveEdits({ id: "a", processedAt: 1 }, { names: ["B"] });
            });
        }

        // A quota error (even on the first write after reload) must not be
        // mistaken for lack of Blob support. A failed request must roll back
        // the entire replacement, including recent metadata, position and edits.
        assert.deepEqual(await step("failed replacements", async () => {
            const { saveEpisode } = await import("./library.js");
            const put = IDBObjectStore.prototype.put;
            const errors = [];
            for (const failure of ["quota", "duplicate", "write quota", "abort"]) {
                IDBObjectStore.prototype.put = function(value, key) {
                    if (failure === "quota") {
                        IDBObjectStore.prototype.put = put;
                        throw new DOMException("Full", "QuotaExceededError");
                    }
                    if (this.name === "audio" && key === "a") {
                        if (failure === "duplicate") return this.add(value, key);
                        if (failure === "write quota") throw new DOMException("Full", "QuotaExceededError");
                        const req = put.call(this, value, key);
                        req.onsuccess = () => this.transaction.abort();
                        return req;
                    }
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
        }), ["QuotaExceededError", "ConstraintError", "QuotaExceededError", "AbortError"]);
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
            let buffer;
            audio.arrayBuffer = async () => buffer = await Blob.prototype.arrayBuffer.call(audio);
            try {
                await saveEpisode({ id: "a", processedAt: 3, art }, {}, audio);
                if (buffer.transfer && buffer.byteLength) throw new Error("Temporary audio buffer retained");
            } finally {
                IDBObjectStore.prototype.put = put;
            }
            const [row, , file, edits] = await readEpisode("a");
            return [file instanceof File, file.type, await file.text(), await row.art.text(), row.position, edits];
        }), [false, "audio/ogg", "audio", "new", undefined, undefined]);

        // Pause conversion, issue a later write, then let any already queued
        // IndexedDB transactions run before the delayed save can commit.
        assert.deepEqual(await step("overlapping saves", async () => {
            const api = await import("./library.js");
            const row = { id: "a", processedAt: 4 };
            async function overlap(write) {
                const started = Promise.withResolvers(), release = Promise.withResolvers();
                const file = new Blob(["slow"]);
                file.arrayBuffer = async () => {
                    started.resolve();
                    await release.promise;
                    return Blob.prototype.arrayBuffer.call(file);
                };
                const save = api.saveEpisode(row, {}, file);
                await started.promise;
                const later = write();
                await api.recentEpisodes();
                release.resolve();
                await Promise.all([save, later]);
                return api.readEpisode(row.id);
            }
            const [saved, , , edits] = await overlap(() => Promise.all([
                api.savePosition({ ...row, position: 9 }), api.saveEdits(row, { names: ["C"] }),
            ]));
            const [, , newest] = await overlap(() =>
                api.saveEpisode({ ...row, processedAt: 5 }, {}, new Blob(["latest"])));
            const removed = await overlap(() => api.removeEpisode("a"));
            return [saved.position, edits?.names, await newest.text(), removed, await api.recentEpisodes()];
        }), [9, ["C"], "latest", [undefined, undefined, undefined], []]);

        // No Web Locks in either tab. The first tab is still using byte storage.
        const other = await context.newPage();
        await other.goto("http://localhost/");
        for (const tab of [page, other]) {
            await tab.evaluate(() => { Object.defineProperty(navigator, "locks", { value: undefined }); });
        }
        const outcomes = [];
        for (const action of ["replace", "delete"]) {
            await step("pause first tab", async () => {
                const api = await import("./library.js");
                const ready = Promise.withResolvers();
                window.resume = Promise.withResolvers();
                const file = new Blob(["slow"]);
                file.arrayBuffer = async () => {
                    ready.resolve();
                    await resume.promise;
                    return Blob.prototype.arrayBuffer.call(file);
                };
                window.first = api.saveEpisode({ id: "a", processedAt: 6 }, {}, file)
                    .then(() => "saved", error => error.name);
                await ready.promise;
            });
            await step("second tab " + action, async action => {
                const api = await import("./library.js");
                if (action === "delete") await api.removeEpisode("a");
                else await api.saveEpisode({ id: "a", processedAt: 7 }, {}, new Blob(["other"]));
            }, other, action);
            outcomes.push(await step("finish first tab", async () => {
                resume.resolve();
                const outcome = await first;
                const [, , file] = await (await import("./library.js")).readEpisode("a");
                return [outcome, await file?.text()];
            }));
        }
        assert.deepEqual(outcomes, [["AbortError", "other"], ["AbortError", undefined]]);
        assert.deepEqual(await step("clean up a failed conversion", async () => {
            const api = await import("./library.js");
            const file = new Blob(["unreadable"]);
            file.arrayBuffer = async () => { throw new DOMException("Read failed", "NotReadableError"); };
            const error = await api.saveEpisode({ id: "a", processedAt: 8 }, {}, file)
                .then(() => "saved", error => error.name);
            const keys = await new Promise((resolve, reject) => {
                const req = indexedDB.open("podcast-transcriber");
                req.onerror = () => reject(req.error);
                req.onsuccess = () => {
                    const db = req.result;
                    const all = db.transaction("audio").objectStore("audio").getAllKeys();
                    all.onsuccess = () => resolve(all.result);
                    all.onerror = () => reject(all.error);
                    db.close();
                };
            });
            return [error, keys, await api.recentEpisodes()];
        }), ["NotReadableError", [], []]);
        await other.close();
        console.log(engine.name(), persistent ? "persistent" : "ephemeral", "episode storage passed");
    } finally {
        await browser.close();
    }
})().catch(error => { console.error(error); process.exitCode = 1; });
