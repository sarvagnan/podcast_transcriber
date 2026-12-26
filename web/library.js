// The list and frequent playback writes never read or rewrite the audio.
const stores = ["recent", "results", "audio", "positions", "edits"];
let connection, blobSupport;
function open() {
    return connection ??= new Promise((resolve, reject) => {
        const req = indexedDB.open("podcast-transcriber", 2);
        req.onupgradeneeded = () => {
            for (const name of stores) {
                if (!req.result.objectStoreNames.contains(name)) req.result.createObjectStore(name);
            }
        };
        req.onerror = () => reject(req.error);
        req.onsuccess = () => {
            const db = req.result;
            db.onversionchange = db.onclose = () => { db.close(); connection = blobSupport = null; };
            resolve(db);
        };
    }).catch(error => { connection = null; throw error; });
}

async function transaction(names, mode, run, commitNow = false) {
    const db = await open();
    return new Promise((resolve, reject) => {
        const tx = db.transaction(names, mode);
        // A failed request can still be followed by "complete" after an explicit commit.
        tx.onerror = event => reject(event.target.error);
        tx.onabort = () => reject(tx.error || new DOMException("Episode transaction aborted", "AbortError"));
        try {
            const requests = run(...names.map(name => tx.objectStore(name)));
            tx.oncomplete = () => resolve(requests?.map(req => req.result));
            if (commitNow) tx.commit?.();
        } catch (error) {
            tx.abort();
            reject(error);
        }
    });
}

// Ephemeral WebKit can stall if other writes are queued behind a failed Blob.
// Use one auto-committed request. A put/delete probe in the library itself
// can leave WebKit reusing the probe's backing file for the next recording.
async function probeBlobs() {
    const name = "podcast-transcriber-probe-" + crypto.randomUUID();
    const db = await new Promise((resolve, reject) => {
        const req = indexedDB.open(name, 1);
        req.onupgradeneeded = () => req.result.createObjectStore("probe");
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => reject(req.error);
    });
    try {
        await new Promise((resolve, reject) => {
            const tx = db.transaction("probe", "readwrite");
            tx.oncomplete = resolve;
            tx.onabort = () => reject(tx.error || new Error("Blob probe aborted"));
            tx.objectStore("probe").put(new Blob(["?"]), 0).onerror = event => reject(event.target.error);
        });
        return true;
    } catch (error) {
        if (error.name === "UnknownError" || error.name === "DataCloneError") return false;
        throw error;
    } finally {
        db.close();
        indexedDB.deleteDatabase(name);
    }
}

async function storeBytes(blob) {
    return { bytes: await blob.arrayBuffer(), type: blob.type, name: blob.name, lastModified: blob.lastModified };
}

function restoreBlob(value) {
    if (!(value?.bytes instanceof ArrayBuffer)) return value;
    const blob = value.name === undefined ? new Blob([value.bytes], value) : new File([value.bytes], value.name, value);
    // The constructor copied the bytes. Release our temporary copy promptly.
    value.bytes.transfer?.(0);
    return blob;
}

export async function episodeId(feed, episode) {
    // An enclosure URL may rotate or contain an access token.
    const bytes = new TextEncoder().encode(JSON.stringify([feed, episode.guid || episode.audio]));
    const hash = await crypto.subtle.digest("SHA-256", bytes);
    return Array.from(new Uint8Array(hash), byte => byte.toString(16).padStart(2, "0")).join("");
}

export async function recentEpisodes() {
    const [rows, positions] = await transaction(["recent", "positions"], "readonly",
        (recent, saved) => [recent.getAll(), saved.getAll()]);
    const byId = new Map(positions.map(item => [item.id, item]));
    for (const row of rows) {
        if (row.art) row.art = restoreBlob(row.art);
        const saved = byId.get(row.id);
        if (saved?.processedAt === row.processedAt) row.position = saved.position;
    }
    return rows.sort((a, b) => b.processedAt - a.processedAt);
}

// Preparation happens before the IndexedDB transaction. Keep full writes in
// order across tabs and allow only one fallback recording buffer at a time.
// Position and edit writes only wait for this tab's save of the same episode.
const pending = new Map();
function afterSave(id, write) {
    const save = pending.get(id);
    return save ? save.then(write, write) : write();
}

function writeEpisode(id, write) {
    const result = navigator.locks
        ? navigator.locks.request("podcast-transcriber:episodes", write)
        : afterSave(id, write);
    pending.set(id, result);
    const clear = () => { if (pending.get(id) === result) pending.delete(id); };
    result.then(clear, clear);
    return result;
}

// Without Web Locks another tab can replace or delete this ID while we
// prepare bytes. Reserve it first. Array keys never collide with episode IDs
// (strings). Check and consume the reservation in the final transaction.
function consumeReservation(audio, id, token) {
    const current = audio.get([id]);
    current.onsuccess = () => {
        if (current.result !== token) audio.transaction.abort();
        else audio.delete([id]);
    };
}

export function saveEpisode(row, data, file, changes) {
    return writeEpisode(row.id, async () => {
        if (navigator.locks) return storeEpisode(row, data, file, changes);
        const token = crypto.randomUUID();
        await transaction(["audio"], "readwrite", audio => { audio.put(token, [row.id]); });
        try {
            await storeEpisode(row, data, file, changes, token);
        } catch (error) {
            // A failed save may still own its reservation. Never clear a newer one.
            await transaction(["audio"], "readwrite", audio =>
                consumeReservation(audio, row.id, token)).catch(() => {});
            throw error;
        }
    });
}

async function storeEpisode(row, data, file, changes, token) {
    blobSupport ??= probeBlobs().catch(error => { blobSupport = null; throw error; });
    const native = await blobSupport;
    if (!native) {
        if (row.art) row = { ...row, art: await storeBytes(row.art) };
        file = await storeBytes(file);
    }
    return transaction(stores, "readwrite", (recent, results, audio, positions, edits) => {
        if (token) consumeReservation(audio, row.id, token);
        recent.put(row, row.id);
        results.put(data, row.id);
        audio.put(file, row.id);
        // put() already cloned the bytes. Don't retain the extra recording
        // buffer while IndexedDB flushes the transaction.
        if (!native) file.bytes.transfer?.(0);
        positions.delete(row.id);
        if (changes) edits.put({ processedAt: row.processedAt, changes }, row.id);
        else edits.delete(row.id);
    });
}

export async function readEpisode(id) {
    const [row, data, audio, saved, edits] = await transaction(stores, "readonly",
        (...tables) => tables.map(table => table.get(id)));
    const file = restoreBlob(audio);
    if (row?.art) row.art = restoreBlob(row.art);
    if (row && saved?.processedAt === row.processedAt) row.position = saved.position;
    if (row && data && edits?.processedAt === row.processedAt) {
        if (edits.changes) return [row, data, file, edits.changes];
        // Older versions only stored renamed speakers and chapter titles.
        return [row, data, file, {
            names: [...edits.speakerMap].map(([id, entry]) => [id, entry.name]),
            texts: [],
            chapters: data.chapters.map((c, i) => ({
                startTime: c.startTime, title: edits.titles[i] ?? c.title, is_ad: !!c.is_ad,
            })),
        }];
    }
    return [row, data, file];
}

export function removeEpisode(id) {
    return writeEpisode(id, () => transaction(stores, "readwrite", (...tables) => {
        for (const table of tables) {
            if (table.name === "audio" && !navigator.locks) table.delete([id]);
            table.delete(id);
        }
    }));
}

// Queue the write and commit together. A read-modify-write callback can
// disappear on reload. Neither update can recreate a deleted episode.
export function savePosition({ id, processedAt, position }) {
    return afterSave(id, () => transaction(["positions"], "readwrite", store => {
        store.put({ id, processedAt, position }, id);
    }, true));
}

export function saveEdits({ id, processedAt }, changes) {
    return afterSave(id, () => transaction(["edits"], "readwrite", store => {
        store.put({ processedAt, changes }, id);
    }, true));
}
