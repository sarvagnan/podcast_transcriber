// The list and frequent playback writes never read or rewrite the audio.
const stores = ["recent", "results", "audio", "positions", "edits"];
let connection;
function open() {
    return connection ??= connect(2).catch(error => {
        // Previews used versions 3 and 4. Reopen those without trying to
        // downgrade them or upgrading any existing version 2 installations.
        if (error.name === "VersionError") return connect();
        throw error;
    }).catch(error => { connection = null; throw error; });
}

function connect(version) {
    return new Promise((resolve, reject) => {
        const req = indexedDB.open("podcast-transcriber", version);
        let blocked = false;
        req.onblocked = () => {
            blocked = true;
            reject(new DOMException("Close other Podcast Transcriber tabs and reload to open saved episodes.", "BlockedError"));
        };
        req.onupgradeneeded = () => {
            // A blocked request cannot be cancelled until its upgrade begins.
            if (blocked || !version) return req.transaction.abort();
            for (const name of stores) {
                if (!req.result.objectStoreNames.contains(name)) req.result.createObjectStore(name);
            }
        };
        req.onerror = () => reject(req.error);
        req.onsuccess = () => {
            const db = req.result;
            if (blocked) return db.close();
            if (!version && db.version !== 3 && db.version !== 4) {
                db.close();
                return reject(new Error("Unsupported episode storage version"));
            }
            db.onversionchange = db.onclose = () => { db.close(); connection = null; };
            resolve(db);
        };
    });
}

// Episode IDs are strings. An array key cannot collide with one, and legacy
// readers only access results by episode ID. Keep v4's store for preview users.
const orderKey = store => store.name === "order" ? "recent" : ["recent-order"];

async function transaction(names, mode, run) {
    const db = await open();
    return new Promise((resolve, reject) => {
        const physical = names.map(name => name === "order" && db.version < 4 ? "results" : name);
        const tx = db.transaction(physical, mode);
        tx.onabort = () => reject(tx.error || new Error("Episode storage unavailable"));
        try {
            const requests = run(...physical.map(name => tx.objectStore(name)));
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

// Retain only IDs and dates between batches, not every episode's artwork.
// The repair transaction excludes writers until the snapshot is saved.
function rebuildOrder(recent, order) {
    const batch = 1024, entries = [];
    function read(range) {
        const request = recent.getAll(range, batch);
        request.onsuccess = () => {
            const rows = request.result;
            for (const { id, processedAt } of rows) entries.push({ id, processedAt });
            if (rows.length === batch) {
                const last = rows.at(-1).id;
                if (range && !range.includes(last)) return recent.transaction.abort();
                return read(IDBKeyRange.lowerBound(last, true));
            }
            // Stable sort keeps primary key order for tied dates.
            entries.sort(newestFirst);
            order.put({ ids: entries.map(r => r.id), times: entries.map(r => r.processedAt) }, orderKey(order));
        };
    }
    read();
}

function validOrder(value) {
    if (!Array.isArray(value?.ids) || !Array.isArray(value.times)) return false;
    const { ids, times } = value;
    return ids.length === times.length && ids.every((id, i) =>
        typeof id === "string" && Number.isFinite(times[i]) &&
        (!i || times[i - 1] > times[i] || (times[i - 1] === times[i] && ids[i - 1] < id)));
}

export async function recentEpisodes() {
    const [rows, positions] = await transaction(["recent", "positions"], "readonly",
        (recent, saved) => [recent.getAll(), saved.getAll()]);
    const byId = new Map(positions.map(item => [item.id, item]));
    for (const row of rows) restorePosition(row, byId.get(row.id));
    return rows.sort(newestFirst);
}

// Read feed membership, visible rows and playback positions in one snapshot.
async function readPage(limit) {
    let snapshot, ids;
    const items = await transaction(["recent", "positions", "order"], "readonly",
        (recent, saved, order) => {
            // Older tabs can add and remove episodes without maintaining the
            // cache. A count alone misses a deletion paired with an insertion.
            const keys = recent.getAllKeys(), current = order.get(orderKey(order));
            const requests = [];
            current.onsuccess = () => {
                const value = current.result;
                if (!validOrder(value) || value.ids.length !== keys.result.length) return;
                ids = new Set(value.ids);
                if (ids.size !== keys.result.length || keys.result.some(id => !ids.has(id))) return;
                snapshot = value;
                for (const id of value.ids.slice(0, limit)) {
                    requests.push(recent.get(id), saved.get(id));
                }
            };
            return requests;
        });
    if (!snapshot) return null;
    const rows = [];
    for (let i = 0; i < items.length; i += 2) {
        const row = items[i];
        if (!row || row.id !== snapshot.ids[i / 2] || row.processedAt !== snapshot.times[i / 2]) return null;
        restorePosition(row, items[i + 1]);
        rows.push(row);
    }
    return { rows, ids };
}

export async function recentPage(limit) {
    const page = await readPage(limit);
    if (page) return page;
    // Never write back data from a previous transaction. Another tab may have
    // saved or deleted an episode since the inconsistent snapshot was read.
    try {
        await transaction(["recent", "order"], "readwrite", rebuildOrder);
        const repaired = await readPage(limit);
        if (repaired) return repaired;
    } catch {
        // Even if storage is full, a missing cache should not hide recordings.
    }
    // A legacy writer may also have changed the library again since repair.
    const all = await recentEpisodes();
    return { rows: all.slice(0, limit), ids: new Set(all.map(row => row.id)) };
}

// Only saves and deletions affect ordering. Keep the parallel ID and time
// arrays in the same transaction as the episode, including across tabs.
function updateOrder(recent, order, id, processedAt) {
    const current = order.get(orderKey(order));
    current.onsuccess = () => {
        // All episode mutations are already queued ahead of a repair scan.
        if (!validOrder(current.result)) return rebuildOrder(recent, order);
        const { ids, times } = current.result;
        const old = ids.indexOf(id);
        if (old < 0 ? processedAt === undefined : times[old] === processedAt) return;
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
        order.put({ ids, times }, orderKey(order));
    };
}

export function saveEpisode(row, data, file, changes) {
    return transaction([...stores, "order"], "readwrite", (recent, results, audio, positions, edits, order) => {
        updateOrder(recent, order, row.id, row.processedAt);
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
        updateOrder(tables[0], tables.pop(), id);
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
