// The list and frequent playback writes never read or rewrite the audio.
const stores = ["recent", "results", "audio", "positions", "edits"];
let connection;
function open() {
    return connection ??= new Promise((resolve, reject) => {
        const req = indexedDB.open("podcast-transcriber", 3);
        req.onupgradeneeded = () => {
            for (const name of stores) {
                if (!req.result.objectStoreNames.contains(name)) req.result.createObjectStore(name);
            }
            req.transaction.objectStore("recent").createIndex("processedAt", "processedAt");
        };
        req.onerror = () => reject(req.error);
        req.onsuccess = () => {
            const db = req.result;
            db.onversionchange = db.onclose = () => { db.close(); connection = null; };
            resolve(db);
        };
    }).catch(error => { connection = null; throw error; });
}

async function transaction(names, mode, run) {
    const db = await open();
    return new Promise((resolve, reject) => {
        const tx = db.transaction(names, mode);
        tx.onabort = () => reject(tx.error || new Error("Episode storage unavailable"));
        try {
            const requests = run(...names.map(name => tx.objectStore(name)));
            tx.oncomplete = () => resolve(requests?.map(req => req.result));
            if (mode === "readwrite") tx.commit?.();
        } catch (error) {
            tx.abort();
            reject(error);
        }
    });
}

export async function episodeId(feed, episode) {
    // An enclosure URL may rotate or contain an access token.
    const bytes = new TextEncoder().encode(JSON.stringify([feed, episode.guid || episode.audio]));
    const hash = await crypto.subtle.digest("SHA-256", bytes);
    return Array.from(new Uint8Array(hash), byte => byte.toString(16).padStart(2, "0")).join("");
}

function restorePosition(row, saved) {
    if (saved && saved.processedAt === row.processedAt) row.position = saved.position;
}

export async function recentEpisodes() {
    const [rows, positions] = await transaction(["recent", "positions"], "readonly",
        (recent, saved) => [recent.getAll(), saved.getAll()]);
    const byId = new Map(positions.map(item => [item.id, item]));
    for (const row of rows) restorePosition(row, byId.get(row.id));
    return rows.sort((a, b) => b.processedAt - a.processedAt);
}

// The feed needs every ID, but only visible entries need artwork and positions.
export async function recentPage(limit) {
    const rows = [];
    const [ids, ...positions] = await transaction(["recent", "positions"], "readonly", (recent, saved) => {
        const requests = [recent.getAllKeys()];
        const index = recent.index("processedAt");
        // Visit dates newest first. Within each date getAll returns ascending
        // primary keys, matching the stable sort in recentEpisodes even at a cut.
        const dates = index.openKeyCursor(null, "prevunique");
        dates.onsuccess = () => {
            const cursor = dates.result;
            if (!cursor) return;
            const group = index.getAll(cursor.key, limit - rows.length);
            group.onsuccess = () => {
                for (const row of group.result) {
                    rows.push(row);
                    requests.push(saved.get(row.id));
                }
                if (rows.length < limit) cursor.continue();
            };
        };
        return requests;
    });
    rows.forEach((row, i) => restorePosition(row, positions[i]));
    return { rows, ids: new Set(ids) };
}

export function saveEpisode(row, data, file, changes) {
    return transaction(stores, "readwrite", (recent, results, audio, positions, edits) => {
        recent.put(row, row.id);
        results.put(data, row.id);
        audio.put(file, row.id);
        positions.delete(row.id);
        if (changes) edits.put({ processedAt: row.processedAt, changes }, row.id);
        else edits.delete(row.id);
    });
}

export async function readEpisode(id) {
    const [row, data, file, saved, edits] = await transaction(stores, "readonly",
        (...tables) => tables.map(table => table.get(id)));
    if (row) restorePosition(row, saved);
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
    return transaction(stores, "readwrite", (...tables) => tables.forEach(table => table.delete(id)));
}

// Queue the write and commit together. A read-modify-write callback can
// disappear on reload. Neither update can recreate a deleted episode.
export function savePosition({ id, processedAt, position }) {
    return transaction(["positions"], "readwrite", store => {
        store.put({ id, processedAt, position }, id);
    });
}

export function saveEdits({ id, processedAt }, changes) {
    return transaction(["edits"], "readwrite", store => {
        store.put({ processedAt, changes }, id);
    });
}
