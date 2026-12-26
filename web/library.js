// The list and frequent playback writes never read or rewrite the audio.
const stores = ["recent", "results", "audio", "positions", "edits"];
let connection;
function open() {
    return connection ??= new Promise((resolve, reject) => {
        const req = indexedDB.open("podcast-transcriber", 4);
        req.onupgradeneeded = () => {
            for (const name of stores) {
                if (!req.result.objectStoreNames.contains(name)) req.result.createObjectStore(name);
            }
            // Version 3 indexed each row. Building that index dominates Firefox
            // upgrades. Store the display order once, without artwork or positions.
            const recent = req.transaction.objectStore("recent");
            if (recent.indexNames.contains("processedAt")) recent.deleteIndex("processedAt");
            const order = req.result.createObjectStore("order");
            const all = recent.getAll();
            all.onsuccess = () => {
                // getAll returns primary key order, so ties stay in ascending ID order.
                const sorted = all.result.sort(newestFirst);
                order.put({ ids: sorted.map(r => r.id), times: sorted.map(r => r.processedAt) }, "recent");
            };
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
            // Order updates enqueue writes from a read callback.
            if (mode === "readwrite" && !names.includes("order")) tx.commit?.();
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

function newestFirst(a, b) {
    return b.processedAt - a.processedAt;
}

export async function recentEpisodes() {
    const [rows, positions] = await transaction(["recent", "positions"], "readonly",
        (recent, saved) => [recent.getAll(), saved.getAll()]);
    const byId = new Map(positions.map(item => [item.id, item]));
    for (const row of rows) restorePosition(row, byId.get(row.id));
    return rows.sort(newestFirst);
}

// Read feed membership, visible rows and playback positions in one snapshot.
export async function recentPage(limit) {
    const [order, ...items] = await transaction(["recent", "positions", "order"], "readonly",
        (recent, saved, order) => {
            const current = order.get("recent");
            const requests = [current];
            current.onsuccess = () => {
                for (const id of current.result.ids.slice(0, limit)) {
                    requests.push(recent.get(id), saved.get(id));
                }
            };
            return requests;
        });
    const rows = [];
    for (let i = 0; i < items.length; i += 2) {
        restorePosition(items[i], items[i + 1]);
        rows.push(items[i]);
    }
    return { rows, ids: new Set(order.ids) };
}

// Only saves and deletions affect ordering. Keep the parallel ID and time
// arrays in the same transaction as the episode, including across tabs.
function updateOrder(order, id, processedAt) {
    const current = order.get("recent");
    current.onsuccess = () => {
        const { ids, times } = current.result;
        const old = ids.indexOf(id);
        if (old >= 0) {
            ids.splice(old, 1);
            times.splice(old, 1);
        }
        if (processedAt !== undefined) {
            const at = times.findIndex((t, i) => t < processedAt ||
                (t === processedAt && ids[i] > id));
            const index = at < 0 ? ids.length : at;
            ids.splice(index, 0, id);
            times.splice(index, 0, processedAt);
        }
        order.put({ ids, times }, "recent");
    };
}

export function saveEpisode(row, data, file, changes) {
    return transaction([...stores, "order"], "readwrite", (recent, results, audio, positions, edits, order) => {
        updateOrder(order, row.id, row.processedAt);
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
    return transaction([...stores, "order"], "readwrite", (...tables) => {
        updateOrder(tables.pop(), id);
        for (const table of tables) table.delete(id);
    });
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
