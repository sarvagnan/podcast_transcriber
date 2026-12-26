// No server, user profile, network services or model downloads required.
const assert = require("node:assert/strict");
const path = require("node:path");
const { chromium, firefox, webkit } = require(process.env.PW || "playwright");
const engine = process.argv.includes("--firefox") ? firefox : process.argv.includes("--webkit") ? webkit : chromium;
const options = engine === chromium ? { channel: process.env.PW_CHANNEL } : {};

async function fixture(browser) {
    // WebKit's ephemeral contexts cannot reliably persist the fixture Blobs.
    // An empty profile path creates a disposable, disk-backed context.
    if (engine === webkit) return setupContext(await webkit.launchPersistentContext(""));
    return setupContext(await browser.newContext());
}

async function setupContext(context) {
    const page = await context.newPage();
    const root = path.resolve("web");
    await context.route("**/*", route => {
        const url = new URL(route.request().url());
        if (url.origin !== "http://localhost") return route.abort();
        if (url.protocol === "blob:") return route.continue();
        if (url.pathname === "/") return route.fulfill({ contentType: "text/html", body: `
            <input id="save-episode" type="checkbox"><audio></audio><div id="studio"></div>
            <section id="recent" hidden><div id="recent-list"></div><button id="more-recent"></button></section>
            <div id="episode-list"><button data-id="a"><span class="transcribe">Transcribe</span></button></div>` });
        const file = path.join(root, url.pathname);
        return file.startsWith(root + path.sep) ? route.fulfill({ path: file }) : route.abort();
    });
    await page.goto("http://localhost/");
    return page;
}

async function seed({ version = 2, size, art }) {
    const db = await new Promise((resolve, reject) => {
        const req = indexedDB.open("podcast-transcriber", version);
        req.onupgradeneeded = () => {
            for (const name of ["recent", "positions", "results", "audio"]) req.result.createObjectStore(name);
            if (version >= 2) req.result.createObjectStore("edits");
            if (version === 4) req.result.createObjectStore("order");
            if (version === 3) req.transaction.objectStore("recent").createIndex("processedAt", "processedAt");
        };
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => reject(req.error);
    });
    let cover;
    if (art) {
        const canvas = document.createElement("canvas");
        canvas.width = canvas.height = 256;
        const ctx = canvas.getContext("2d"), pixels = ctx.createImageData(256, 256);
        for (let i = 0; i < pixels.data.length; i++) {
            pixels.data[i] = i % 4 === 3 ? 255 : (i * 7 + i % 103) % 256;
        }
        ctx.putImageData(pixels, 0, 0);
        cover = await new Promise(resolve => canvas.toBlob(resolve, "image/jpeg", .75));
    }
    // Regression cases use a tie spanning both page boundaries, with old 'a' and new 'm'.
    const count = size ?? 13;
    for (let n = 0; n < count; n += 100) {
        const tx = db.transaction(db.objectStoreNames, "readwrite");
        for (let i = n; i < Math.min(n + 100, count); i++) {
            const id = size ? String(i).padStart(64, "0") : String.fromCharCode(97 + i);
            const processedAt = size ? 1750000000000 - i * 10000000 : i === 0 ? 1 : i === 12 ? 3 : 2;
            const title = size ? "Saved episode " + i + " with a recognizable title" : id;
            tx.objectStore("recent").put({ id, processedAt, title, show: "The perfect podcast",
                art: cover, duration: 1950, size: 20_000_000, position: 0, warning: "" }, id);
            if (size || id !== "c") tx.objectStore("positions").put({
                id, processedAt: id === "b" ? 1 : processedAt, position: 45,
            }, id);
        }
        if (!size) {
            tx.objectStore("results").put({ chapters: [] }, "a");
            tx.objectStore("audio").put(new Blob(["test"]), "a");
            if (version >= 2) tx.objectStore("edits").put({ processedAt: 1, changes: ["test"] }, "a");
        }
        await new Promise((resolve, reject) => {
            tx.oncomplete = resolve;
            tx.onabort = () => reject(tx.error);
        });
    }
    db.close();
    return cover?.size || 0;
}

async function start(page) {
    await page.reload();
    await page.evaluate(async () => {
        window.setup = (await import("./recent.js")).setupRecent;
        window.lib = await import("./library.js");
    });
    await page.context().setOffline(true);
    return page.evaluate(async () => {
        const reads = {};
        for (const type of [IDBObjectStore, IDBIndex]) {
            for (const method of ["getAll", "get", "getAllKeys"]) {
                const original = type.prototype[method];
                type.prototype[method] = function (...args) {
                    const name = method === "getAllKeys" ? "keys" :
                        this.name === "results" && Array.isArray(args[0]) ? "order" : (this.objectStore || this).name;
                    const req = original.apply(this, args);
                    req.addEventListener("success", () => {
                        reads[name] = (reads[name] || 0) + (method === "get" ? 1 : req.result.length);
                    });
                    return req;
                };
            }
        }
        let upgrade = 0;
        const open = indexedDB.open.bind(indexedDB);
        indexedDB.open = (...args) => {
            const req = open(...args);
            req.addEventListener("upgradeneeded", () => {
                const t = performance.now();
                req.addEventListener("success", () => { upgrade = performance.now() - t; });
            });
            return req;
        };
        window.messages = [];
        const t = performance.now();
        window.recent = setup({ audio: document.querySelector("audio"), play() {}, message: m => messages.push(m) });
        await recent.ready;
        if (messages.length) throw Error(messages[0]);
        return { elapsed: performance.now() - t, upgrade, reads };
    });
}

async function regression(browser) {
    for (const version of [1, 2, 3, 4]) {
        const page = await fixture(browser);
        const errors = [];
        page.on("pageerror", e => errors.push(e.message));
        await page.evaluate(seed, { version, art: true });
        const first = await start(page);
        assert.deepEqual(first.reads, { keys: 26, order: 2, recent: 18, positions: 5 });
        await page.context().setOffline(false);
        const { reads } = await start(page);
        assert.deepEqual(reads, { keys: 13, order: 1, recent: 5, positions: 5 });
        const titles = () => page.locator(".replay b").allTextContents();
        const order = [..."mbcdefghijkla"];
        assert.deepEqual(await titles(), order.slice(0, 5));
        assert.deepEqual(await page.locator(".replay strong").allTextContents(),
            ["Resume 0:00:45", "Play", "Play", "Resume 0:00:45", "Resume 0:00:45"]);
        assert.equal(await page.locator(".transcribe").textContent(), "Play");
        assert.deepEqual(await page.evaluate(async () => {
            const [row, data, file, changes] = await lib.readEpisode("a");
            const all = await lib.recentEpisodes();
            return [row.position, data.chapters, await file.text(), changes, all.map(r => r.id),
                all.every(r => recent.has(r.id)), recent.has("unknown")];
        }), [45, [], "test", version >= 2 ? ["test"] : undefined, order, true, false]);

        // Interrupt a read after it has started. Keep the old list and allow a retry.
        const more = () => page.locator("#more-recent").evaluate(button => button.onclick());
        await page.evaluate(() => {
            const get = IDBObjectStore.prototype.get;
            IDBObjectStore.prototype.get = function (...args) {
                const req = get.apply(this, args);
                // Abort during a position read, after the order lookup queued the page.
                if (this.name !== "positions") return req;
                IDBObjectStore.prototype.get = get;
                req.addEventListener("success", () => this.transaction.abort());
                return req;
            };
        });
        await more();
        assert.deepEqual(await titles(), order.slice(0, 5));
        assert.deepEqual(await page.evaluate(() => messages), ["Could not load more saved episodes."]);
        assert.ok(await page.isEnabled("#more-recent"));
        await more();
        assert.deepEqual(await titles(), order.slice(0, 10));
        await more();
        assert.deepEqual(await titles(), order);
        assert.ok(await page.isHidden("#more-recent"));
        await page.evaluate(async () => {
            await lib.removeEpisode("a");
            await lib.savePosition({ id: "a", processedAt: 1, position: 90 });
            await lib.saveEpisode({ id: "l", title: "Updated", processedAt: 4, duration: 99, size: 10 },
                {}, new Blob(["new"]));
            await recent.refresh();
        });
        assert.deepEqual(await titles(), ["Updated", ...order.slice(0, -2)]);
        assert.equal(await page.locator(".replay strong").first().textContent(), "Play");
        assert.equal(await page.locator(".transcribe").textContent(), "Transcribe");
        assert.equal(await page.evaluate(() => recent.has("a")), false);
        // A separate connection can insert a tie and replace a row out of order.
        await page.context().setOffline(false);
        const other = await page.context().newPage();
        await other.goto("http://localhost/");
        await other.evaluate(async () => {
            const api = await import("./library.js");
            const save = (id, processedAt) => api.saveEpisode({ id, processedAt, title: id },
                {}, new Blob([id]));
            await save("cc", 2);
            await save("l", 1);
            await api.removeEpisode("g");
        });
        await Promise.all([page, other].map((tab, i) => tab.evaluate(async i => {
            const api = await import("./library.js");
            const id = "new" + i;
            await api.saveEpisode({ id, title: id, processedAt: 6 }, {}, new Blob([id]));
        }, i)));
        await other.close();
        await page.evaluate(() => recent.refresh());
        assert.deepEqual(await titles(), ["new0", "new1", "m", "b", "c", "cc", ..."defhijkl"]);
        assert.deepEqual(await page.evaluate(async () => {
            const put = IDBObjectStore.prototype.put;
            IDBObjectStore.prototype.put = function (...args) {
                const req = put.apply(this, args);
                if (this.name === "order" || Array.isArray(args[1])) this.transaction.abort();
                return req;
            };
            let aborted = false;
            try { await lib.removeEpisode("m"); } catch { aborted = true; }
            IDBObjectStore.prototype.put = put;
            const { rows, ids } = await lib.recentPage(20);
            return [aborted, ids.has("m"), rows[0].id, rows.map(row => row.id).join(",") ===
                (await lib.recentEpisodes()).map(row => row.id).join(",")];
        }), [true, true, "new0", true]);
        assert.deepEqual(errors, []);
        await page.context().close();
    }
    // An interrupted upgrade from v1 to the main app’s v2 must be retryable.
    const page = await fixture(browser);
    await page.evaluate(seed, { size: 1, version: 1 });
    await page.addInitScript(() => {
        const create = IDBDatabase.prototype.createObjectStore;
        IDBDatabase.prototype.createObjectStore = function (...args) {
            const store = create.apply(this, args);
            IDBDatabase.prototype.createObjectStore = create;
            store.transaction.abort();
            return store;
        };
    });
    await assert.rejects(start(page), /Browser storage unavailable/);
    await page.evaluate(() => recent.refresh());
    assert.equal(await page.locator(".replay").count(), 1);
    assert.ok(await page.isHidden("#more-recent"));
    await page.context().close();
    await recovery(browser);
    console.log("Recent episode upgrades, bounded reads, ties, playback positions, feed and retry passed");
}

async function recovery(browser) {
    const page = await fixture(browser);
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.evaluate(seed, { size: 2049, version: 1 });
    // Hold a v1 connection open while a second tab requests v2.
    const other = await page.context().newPage();
    await other.goto("http://localhost/");
    await other.evaluate(async () => {
        window.db = await new Promise((resolve, reject) => {
            const request = indexedDB.open("podcast-transcriber", 1);
            request.onsuccess = () => resolve(request.result);
            request.onerror = () => reject(request.error);
        });
    });
    await assert.rejects(start(page), /Close other Podcast Transcriber tabs/);
    await other.evaluate(() => db.close());
    await page.evaluate(() => recent.refresh());
    await page.context().setOffline(false);
    await other.evaluate(async () => { window.lib = await import("./library.js"); });
    await page.evaluate(async () => {
        const db = await new Promise((resolve, reject) => {
            const request = indexedDB.open("podcast-transcriber", 2);
            request.onsuccess = () => resolve(request.result);
            request.onerror = () => reject(request.error);
        });
        window.corrupt = change => new Promise((resolve, reject) => {
            const tx = db.transaction("results", "readwrite");
            const store = tx.objectStore("results"), order = store.get(["recent-order"]);
            order.onsuccess = () => {
                if (!change) store.delete(["recent-order"]);
                else {
                    change(order.result);
                    store.put(order.result, ["recent-order"]);
                }
            };
            tx.oncomplete = resolve;
            tx.onabort = () => reject(tx.error);
        });
        window.check = async () => {
            const { ids, rows } = await lib.recentPage(5);
            const all = await lib.recentEpisodes();
            return rows.length === 5 && ids.size === all.length && all.every(r => ids.has(r.id)) &&
                rows.every((r, i) => r.id === all[i].id && r.processedAt === all[i].processedAt);
        };
    });
    assert.ok(await page.evaluate(async () => {
        for (const change of [null, o => o.times.pop(), o => { o.ids.pop(); o.times.pop(); },
            o => o.times[0]++, o => o.ids[0] = "deleted", o => o.ids[1] = o.ids[0], o => o.ids.reverse()]) {
            await corrupt(change);
            if (!await check()) return false;
        }
        // Failed cache repair still permits reading the original saved data.
        await corrupt();
        const put = IDBObjectStore.prototype.put;
        IDBObjectStore.prototype.put = function (...args) {
            const req = put.apply(this, args);
            if (this.name === "order" || Array.isArray(args[1])) this.transaction.abort();
            return req;
        };
        try { if (!await check()) return false; }
        finally { IDBObjectStore.prototype.put = put; }
        // A write can be the first operation after the cache disappears.
        await corrupt();
        await lib.saveEpisode({ id: "insert", processedAt: Date.now() }, {}, new Blob(["x"]));
        await corrupt();
        await lib.removeEpisode("insert");
        return check();
    }));
    // A repair and a save in another tab must serialize in either order.
    await page.evaluate(() => corrupt());
    await Promise.all([page.evaluate(() => lib.recentPage(5)), other.evaluate(() =>
        lib.saveEpisode({ id: "race", processedAt: Date.now() }, {}, new Blob(["y"])))]);
    assert.ok(await page.evaluate(async () => (await lib.recentPage(5)).rows[0].id === "race" && await check()));
    assert.equal(await page.evaluate(async () => {
        const put = IDBObjectStore.prototype.put;
        let writes = 0;
        IDBObjectStore.prototype.put = function (...args) {
            if (this.name === "order" || Array.isArray(args[1])) writes++;
            return put.apply(this, args);
        };
        const [row] = await lib.readEpisode("race");
        await lib.saveEpisode({ ...row, title: "Replacement" }, {}, new Blob(["z"]));
        await lib.removeEpisode("absent");
        await lib.savePosition({ ...row, position: 12 });
        await lib.saveEdits(row, { names: [] });
        return writes;
    }), 0);
    assert.deepEqual(errors, []);
    await page.context().close();
}

// Exercise a UI rollback against an already upgraded library. Supply the old
// recent.js separately so the deployed storage code stays in use.
async function rollback(browser, oldUI) {
    const page = await fixture(browser);
    await page.evaluate(seed, { size: 12, version: 4 });
    await start(page);
    await page.context().setOffline(false);
    await page.route("**/recent.js", route => route.fulfill({ path: path.resolve(oldUI) }));
    const { reads } = await start(page);
    assert.deepEqual(reads, { recent: 12, positions: 12 });
    await page.evaluate(async () => {
        await lib.saveEpisode({ id: "rollback", title: "Rollback", processedAt: Date.now(),
            duration: 12, size: 1 }, {}, new Blob(["x"]));
        await lib.removeEpisode("0".repeat(64));
        await recent.refresh();
    });
    assert.equal(await page.locator(".replay b").first().textContent(), "Rollback");
    await page.context().setOffline(false);
    await page.unroute("**/recent.js");
    await start(page);
    assert.equal(await page.locator(".replay b").first().textContent(), "Rollback");
    assert.ok(await page.evaluate(() => recent.has("rollback") && !recent.has("0".repeat(64))));
    await page.context().close();
    console.log("Compatible UI rollback, write, delete and forward deployment passed");
}

// Run the actual prior library in another document, then restart with the
// same temporary browser profile. Never use a developer's browser data.
async function legacy(oldLibrary) {
    const fs = require("node:fs/promises");
    const profile = await fs.mkdtemp(path.join(require("node:os").tmpdir(), "recent-test-"));
    let context;
    const launch = async () => {
        context = await engine.launchPersistentContext(profile, options);
        const page = await setupContext(context);
        await page.route("**/legacy.js", route => route.fulfill({ path: path.resolve(oldLibrary) }));
        await page.evaluate(async () => { window.lib = await import("./legacy.js"); });
        return page;
    };
    const save = (page, id, time, content = id) => page.evaluate(async ([id, processedAt, content]) => {
        await lib.saveEpisode({ id, title: id, processedAt, art: new Blob(["cover-" + content]) },
            { chapters: [], text: content }, new Blob(["audio-" + content]), { names: [content] });
    }, [id, time, content]);
    const read = (page, id) => page.evaluate(async id => {
        const [row, data, audio, changes] = await lib.readEpisode(id);
        return [row.processedAt, row.position, await row.art.text(), data.text, await audio.text(), changes.names];
    }, id);
    try {
        const old = await launch();
        await save(old, "first", 1);
        await old.evaluate(() => lib.savePosition({ id: "first", processedAt: 1, position: 42 }));
        const current = await context.newPage();
        await current.goto("http://localhost/");
        await current.evaluate(async () => { window.lib = await import("./library.js"); });
        await context.setOffline(true);
        const ids = () => current.evaluate(async () => (await lib.recentPage(5)).rows.map(row => row.id));
        const original = [1, 42, "cover-first", "first", "audio-first", ["first"]];
        assert.deepEqual(await ids(), ["first"]);
        assert.deepEqual(await read(current, "first"), original);
        await Promise.all([save(old, "old", 2), save(current, "current", 2)]);
        assert.deepEqual(await ids(), ["current", "old", "first"]);
        await old.evaluate(() => lib.removeEpisode("first"));
        await save(old, "swapped", 1);
        assert.deepEqual(await current.evaluate(async () => [...(await lib.recentPage(1)).ids]),
            ["current", "old", "swapped"]);
        await save(old, "old", 3);
        assert.deepEqual(await ids(), ["old", "current", "swapped"]);
        await old.evaluate(() => lib.savePosition({ id: "old", processedAt: 3, position: 73 }));

        // Force an abort after replacement data and cache updates have queued.
        await current.evaluate(() => {
            const put = IDBObjectStore.prototype.put;
            IDBObjectStore.prototype.put = function (...args) {
                const req = put.apply(this, args);
                if (Array.isArray(args[1])) {
                    IDBObjectStore.prototype.put = put;
                    this.transaction.abort();
                }
                return req;
            };
        });
        await assert.rejects(save(current, "old", 4, "replacement"), /storage unavailable|abort/i);
        assert.deepEqual(await read(old, "old"), [3, 73, "cover-old", "old", "audio-old", ["old"]]);
        await save(current, "old", 4, "replacement");
        assert.deepEqual(await read(old, "old"),
            [4, undefined, "cover-replacement", "replacement", "audio-replacement", ["replacement"]]);
        await Promise.all([old.evaluate(() => lib.removeEpisode("swapped")), save(current, "last", 5)]);
        assert.deepEqual(await ids(), ["last", "old", "current"]);
        await context.close();

        const reopened = await launch();
        assert.deepEqual(await reopened.evaluate(async () => (await lib.recentEpisodes()).map(r => r.id)),
            ["last", "old", "current"]);
        assert.deepEqual(await read(reopened, "last"), [5, undefined, "cover-last", "last", "audio-last", ["last"]]);
        await save(reopened, "reopened", 6);
        assert.equal((await read(reopened, "reopened"))[0], 6);
        console.log(engine.name(), "live v2 tab, abort, concurrent writes and old-client restart passed");
    } finally {
        await context?.close();
        await fs.rm(profile, { recursive: true, force: true });
    }
}

async function benchmark(browser) {
    console.log(engine.name(), browser?.version() ?? "temporary profile", "offline, times in ms");
    const slow = engine === chromium ? 4 : 1;
    let cases = [[5, 1, 1], [50, 1, 1], [500, 1, 1], [2000, 1, 1], [10000, 0, slow]];
    if (engine === chromium) cases.push([2000, 1, 4]);
    if (process.argv.includes("--large")) cases = Array(3).fill([10000, 0, slow]);
    if (process.argv.includes("--art")) cases = Array(3).fill([2000, 1, slow]);
    for (const [size, art, rate] of cases) {
        const page = await fixture(browser);
        const bytes = await page.evaluate(seed, { size, art });
        if (rate > 1) {
            const session = await page.context().newCDPSession(page);
            await session.send("Emulation.setCPUThrottlingRate", { rate });
        }
        const first = await start(page);
        await page.context().setOffline(false);
        const cold = await start(page);
        const warm = await page.evaluate(async () => {
            const times = [];
            for (let i = 0; i < 7; i++) {
                const t = performance.now();
                await recent.refresh();
                times.push(performance.now() - t);
            }
            return times.sort((a, b) => a - b)[3];
        });
        assert.equal(await page.locator(".replay").count(), 5);
        assert.equal(await page.locator(".replay strong").first().textContent(), "Resume 0:00:45");
        assert.ok(await page.evaluate(i => recent.has(String(i).padStart(64, "0")), size - 1));
        // Include the write cost of keeping the ordering data up to date.
        const writes = await page.evaluate(async () => {
            const saves = [], deletes = [];
            const row = { id: "new", processedAt: Date.now(), title: "New", duration: 100, size: 1 };
            for (let i = 0; i < 7; i++) {
                const t = performance.now();
                await lib.saveEpisode(row, {}, new Blob(["x"]));
                const saved = performance.now();
                await lib.removeEpisode(row.id);
                saves.push(saved - t);
                deletes.push(performance.now() - saved);
            }
            const median = values => values.sort((a, b) => a - b)[3];
            return { save: median(saves), remove: median(deletes) };
        });
        console.log(JSON.stringify({ size, bytes, rate, first: first.elapsed, upgrade: first.upgrade,
            cold: cold.elapsed, warm, ...writes, reads: cold.reads }, (_, v) => typeof v === "number" ? +v.toFixed(1) : v));
        await page.context().close();
    }
}

(async () => {
    if (process.argv.includes("--legacy")) return legacy(process.argv[process.argv.indexOf("--legacy") + 1]);
    const browser = engine === webkit ? null : await engine.launch(options);
    try {
        if (process.argv.includes("--rollback")) await rollback(browser, process.argv[process.argv.indexOf("--rollback") + 1]);
        else if (process.argv.includes("--bench")) await benchmark(browser);
        else await regression(browser);
    } finally {
        await browser?.close();
    }
})().catch(error => { console.error(error); process.exitCode = 1; });
