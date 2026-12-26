// Opt-in WebKit test with one hour of synthetic PCM and a disposable on-disk profile.
// node tests/library-recording-playwright.cjs [ephemeral]
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const os = require("node:os");
const path = require("node:path");
const { webkit } = require(process.env.PW || "playwright");

const persistent = process.argv[2] !== "ephemeral";
async function openPage(context) {
    const page = await context.newPage();
    await page.route("http://localhost/**", route => route.request().url().endsWith("/library.js")
        ? route.fulfill({ path: path.join(__dirname, "../web/library.js"), contentType: "text/javascript" })
        : route.fulfill({ contentType: "text/html", body: "<!doctype html>" }));
    await page.goto("http://localhost/");
    return page;
}

async function save(persistent) {
    const api = await import("./library.js");
    const header = new ArrayBuffer(44), view = new DataView(header);
    const minute = new Uint8Array(16000 * 60);
    const size = 60 * minute.length;
    const text = (at, value) => new Uint8Array(header).set(new TextEncoder().encode(value), at);
    text(0, "RIFF");
    view.setUint32(4, 36 + size, true);
    text(8, "WAVEfmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, 16000, true);
    view.setUint32(28, 16000, true);
    view.setUint16(32, 1, true);
    view.setUint16(34, 8, true);
    text(36, "data");
    view.setUint32(40, size, true);
    const parts = [header];
    for (let i = 0; i < 60; ++i) parts.push(new Blob([minute.fill(100 + i)]));
    const file = new File(parts, "hour.wav", { type: "audio/wav", lastModified: 1234 });
    if (persistent) file.arrayBuffer = () => { throw new Error("Unnecessary full audio copy"); };
    const row = { id: "hour", processedAt: 1, art: new Blob(["cover"], { type: "image/png" }) };
    const start = performance.now();
    await api.saveEpisode(row, { title: "Test" }, file);
    const ms = performance.now() - start;
    await api.savePosition({ ...row, position: 3590 });
    await api.saveEdits(row, { names: ["Speaker"] });
    return { bytes: file.size, ms };
}

async function verify(page, stage) {
    const result = await page.evaluate(async () => {
        const { readEpisode } = await import("./library.js");
        const start = performance.now();
        const [row, data, file, edits] = await readEpisode("hour");
        const ms = performance.now() - start;
        for (let i = 0; i < 60; ++i) {
            const at = 44 + i * 960000;
            const bytes = new Uint8Array(await file.slice(at, at + 960000).arrayBuffer());
            if (bytes.length !== 960000 || !bytes.every(value => value === 100 + i)) {
                throw new Error("Bad audio at minute " + i);
            }
        }
        const audio = new Audio();
        audio.muted = true;
        audio.src = URL.createObjectURL(file);
        try {
            await new Promise((resolve, reject) => {
                audio.onloadedmetadata = resolve;
                audio.onerror = () => reject(new Error(audio.error.message));
            });
            audio.currentTime = row.position;
            await audio.play();
            await new Promise(resolve => {
                audio.ontimeupdate = () => { if (audio.currentTime > row.position + 0.1) resolve(); };
            });
            return { ms, values: [data.title, file.size, file.name, file.type, file.lastModified,
                await row.art.text(), row.position, edits.names, audio.duration] };
        } finally {
            audio.pause();
            URL.revokeObjectURL(audio.src);
        }
    });
    assert.deepEqual(result.values, ["Test", 57600044, "hour.wav", "audio/wav", 1234, "cover", 3590, ["Speaker"], 3600]);
    console.log(stage, "read ms", result.ms, "all PCM bytes and resumed playback verified");
}

(async () => {
    const profile = await fs.mkdtemp(path.join(os.tmpdir(), "episode-wk-"));
    let browser;
    const timer = setTimeout(() => { console.error("Recording test stalled"); browser?.close(); }, 120000);
    try {
        browser = persistent ? await webkit.launchPersistentContext(profile) : await webkit.launch();
        let page = await openPage(browser);
        console.log(persistent ? "disk" : "ephemeral", "load", os.loadavg()[0], "save", await page.evaluate(save, persistent));
        await page.reload();
        await verify(page, "reload");
        if (persistent) {
            await browser.close();
            browser = await webkit.launchPersistentContext(profile);
            page = await openPage(browser);
            await verify(page, "restart");
        }
        await page.evaluate(async () => (await import("./library.js")).removeEpisode("hour"));
    } finally {
        clearTimeout(timer);
        await browser?.close();
        await fs.rm(profile, { recursive: true, force: true });
    }
})().catch(error => { console.error(error); process.exitCode = 1; });
