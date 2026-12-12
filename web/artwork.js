// ID3v2.3 / v2.4 metadata only. The same tag can contain the episode cover,
// pictures inside individual CHAP frames, and chapters after the cover.
const number = (bytes, offset, bits = 8) =>
    bytes.subarray(offset, offset + 4).reduce((n, byte) => n * (2 ** bits) + byte, 0);

function unsync(bytes) {
    return bytes.filter((byte, i) => byte !== 0 || bytes[i - 1] !== 0xff);
}

function* frames(bytes, version, globalUnsync = false) {
    for (let i = 0; i + 10 <= bytes.length;) {
        const id = String.fromCharCode(...bytes.subarray(i, i + 4));
        if (!/^[A-Z0-9]{4}$/.test(id)) return;
        const size = number(bytes, i + 4, version === 4 ? 7 : 8);
        const flags = bytes[i + 9];
        const from = i + 10;
        i = from + size;
        if (i > bytes.length) return;
        // Ignore compressed and encrypted frames.
        if (!size || (flags & (version === 4 ? 0x0c : 0xc0))) continue;
        let data = bytes.subarray(from, i);
        if (version === 4 && (globalUnsync || (flags & 2))) data = unsync(data);
        if (flags & (version === 4 ? 0x40 : 0x20)) data = data.subarray(1);
        if (version === 4 && (flags & 1)) data = data.subarray(4);
        yield { id, data };
    }
}

function picture(frame) {
    const end = frame.indexOf(0, 1);
    if (end < 2 || end > 64) return null;
    const mime = String.fromCharCode(...frame.subarray(1, end)).toLowerCase();
    if (!["image/jpeg", "image/png", "image/webp"].includes(mime)) return null;
    const width = frame[0] === 1 || frame[0] === 2 ? 2 : 1;
    for (let i = end + 2; i + width < frame.length; i += width) {
        if (frame[i] === 0 && (width === 1 || frame[i + 1] === 0)) {
            return new Blob([frame.subarray(i + width)], { type: mime });
        }
    }
    return null;
}

function titleText(frame) {
    const encoding = ["latin1", "utf-16le", "utf-16be", "utf-8"][frame[0]];
    if (!encoding) return "";
    const bigEndian = frame[0] === 1 && frame[1] === 0xfe && frame[2] === 0xff;
    return new TextDecoder(bigEndian ? "utf-16be" : encoding)
        .decode(frame.subarray(1)).replace(/\0+$/, "");
}

function chapter(frame, version) {
    const end = frame.indexOf(0);
    if (end < 1 || end + 17 > frame.length) return null;
    // CHAP times are ordinary unsigned milliseconds even for v2.4. Skip the
    // two byte offsets before reading the chapter's nested title frame.
    const start = number(frame, end + 1), stop = number(frame, end + 5);
    if (start === 0xffffffff) return null;
    const item = { startTime: start / 1000 };
    if (stop > start && stop !== 0xffffffff) item.endTime = stop / 1000;
    for (const { id, data } of frames(frame.subarray(end + 17), version)) {
        if (id === "TIT2") item.title = titleText(data);
    }
    return item;
}

export async function embeddedMetadata(file) {
    const result = { cover: null, chapters: [] };
    const head = new Uint8Array(await file.slice(0, 10).arrayBuffer());
    const version = head[3];
    if (head.length < 10 || String.fromCharCode(...head.subarray(0, 3)) !== "ID3" ||
        ![3, 4].includes(version)) return result;
    const length = number(head, 6, 7);
    // Bound the memory used by malformed tags or very large chapter artwork.
    const limit = Math.min(length, 64 * 1024 * 1024);
    let bytes = new Uint8Array(await file.slice(10, 10 + limit).arrayBuffer());
    const sync = Boolean(head[5] & 0x80);
    if (version === 3 && sync) bytes = unsync(bytes);
    if (head[5] & 0x40) {
        const skip = version === 3 ? 4 + number(bytes, 0) : number(bytes, 0, 7);
        bytes = bytes.subarray(skip);
    }
    for (const { id, data } of frames(bytes, version, sync)) {
        if (id === "APIC" && !result.cover) result.cover = picture(data);
        if (id === "CHAP") {
            const item = chapter(data, version);
            if (item) result.chapters.push(item);
        }
    }
    result.chapters.sort((a, b) => a.startTime - b.startTime);
    result.chapters.forEach((item, i) => { item.title ||= `Chapter ${i + 1}`; });
    return result;
}
