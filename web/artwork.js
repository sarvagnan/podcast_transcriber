// The same ID3 tag can contain the episode cover,
// pictures inside individual CHAP frames, and chapters after the cover.
const number = (bytes, offset, bits = 8) =>
    bytes.subarray(offset, offset + 4).reduce((n, byte) => n * (2 ** bits) + byte, 0);

function unsync(bytes) {
    // Avoid filter's temporary list of retained bytes for large artwork.
    const decoded = new Uint8Array(bytes.length);
    let length = 0;
    for (let i = 0; i < bytes.length; i++) {
        const byte = bytes[i];
        decoded[length++] = byte;
        // Skip only the inserted zero, so FF 00 00 becomes FF 00.
        if (byte === 0xff && bytes[i + 1] === 0) i++;
    }
    return decoded.subarray(0, length);
}

// ID3v2.2 frames with equivalent v2.3 payloads. PIC also needs a MIME type.
const legacyIds = {
    BUF:"RBUF", CNT:"PCNT", COM:"COMM", CRA:"AENC", ETC:"ETCO", EQU:"EQUA",
    GEO:"GEOB", IPL:"IPLS", MCI:"MCDI", MLL:"MLLT", POP:"POPM", REV:"RVRB",
    RVA:"RVAD", SLT:"SYLT", STC:"SYTC", TAL:"TALB", TBP:"TBPM", TCM:"TCOM",
    TCO:"TCON", TCR:"TCOP", TDA:"TDAT", TDY:"TDLY", TEN:"TENC", TFT:"TFLT",
    TIM:"TIME", TKE:"TKEY", TLA:"TLAN", TLE:"TLEN", TMT:"TMED", TOA:"TOPE",
    TOF:"TOFN", TOL:"TOLY", TOR:"TORY", TOT:"TOAL", TP1:"TPE1", TP2:"TPE2",
    TP3:"TPE3", TP4:"TPE4", TPA:"TPOS", TPB:"TPUB", TRC:"TSRC", TRD:"TRDA",
    TRK:"TRCK", TSI:"TSIZ", TSS:"TSSE", TT1:"TIT1", TT2:"TIT2", TT3:"TIT3",
    TXT:"TEXT", TXX:"TXXX", TYE:"TYER", UFI:"UFID", ULT:"USLT", WAF:"WOAF",
    WAR:"WOAR", WAS:"WOAS", WCM:"WCOM", WCP:"WCOP", WPB:"WPUB", WXX:"WXXX",
};

function* legacyFrames(bytes) {
    // Three-byte frame ID, ordinary 24-bit length, no per-frame flags.
    for (let i = 0; i < bytes.length && bytes[i];) {
        const id = String.fromCharCode(...bytes.subarray(i, i + 3));
        const size = (bytes[i+3] << 16) | (bytes[i+4] << 8) | bytes[i+5];
        const start = i + 6;
        if (!/^[A-Z0-9]{3}$/.test(id) || !size || start + size > bytes.length)
            throw new Error("Invalid or truncated ID3v2.2 frame.");
        const data = bytes.subarray(start, start + size);
        i = start + size;
        if (legacyIds[id]) {
            yield { id: legacyIds[id], data };
            continue;
        }
        if (id === "PIC" && data.length >= 6) {
            const format = String.fromCharCode(...data.subarray(1,4)).toUpperCase();
            const mime = { JPG:"image/jpeg", PNG:"image/png", GIF:"image/gif", "-->":"-->" }[format];
            if (mime) {
                const prefix = utf8.encode(mime + "\0");
                const image = new Uint8Array(1 + prefix.length + data.length - 4);
                image[0] = data[0];
                image.set(prefix, 1);
                image.set(data.subarray(4), 1 + prefix.length);
                yield { id: "APIC", data: image };
                continue;
            }
        }
        // Retain unknown or incompatible frames without treating them as v2.3 data.
        yield { id: "PRIV", data: new Blob(["podcast-transcriber/id3v2.2/" + id + "\0", data]) };
    }
}

function tagFrames(bytes, version, flags) {
    const sync = Boolean(flags & 0x80);
    if (version < 4 && sync) bytes = unsync(bytes);
    if (version === 2) {
        if (flags & 0x40) throw new Error("Compressed ID3v2.2 tags are unsupported.");
        return legacyFrames(bytes);
    }
    if (flags & 0x40) {
        const skip = version === 3 ? 4 + number(bytes, 0) : number(bytes, 0, 7);
        bytes = bytes.subarray(skip);
    }
    return frames(bytes, version, sync);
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
    if (!["image/jpeg", "image/png", "image/webp", "image/gif"].includes(mime)) return null;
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

// The syncsafe length excludes the header and optional ID3v2.4 footer.
function tagBytes(head, length) {
    return 10 + length + (head[3] === 4 && (head[5] & 0x10) ? 10 : 0);
}

export async function embeddedMetadata(file) {
    const result = { cover: null, chapters: [] };
    const head = new Uint8Array(await file.slice(0, 10).arrayBuffer());
    const version = head[3];
    if (head.length < 10 || String.fromCharCode(...head.subarray(0, 3)) !== "ID3" ||
        ![2, 3, 4].includes(version) || (version === 2 && (head[5] & 0x40))) return result;
    const length = number(head, 6, 7);
    // Bound the memory used by malformed tags or very large chapter artwork.
    const limit = Math.min(length, 64 * 1024 * 1024);
    const bytes = new Uint8Array(await file.slice(10, 10 + limit).arrayBuffer());
    if (bytes.length === length) result.id3Bytes = tagBytes(head, length);
    for (const { id, data } of tagFrames(bytes, version, head[5])) {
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

// ID3 chapter frames use ordinary milliseconds and byte offsets, even in
// v2.4 where the lengths of the frames themselves are syncsafe integers.
const utf8 = new TextEncoder();
function uint32(n, bits = 8) {
    const mask = (1 << bits) - 1;
    return Uint8Array.from([3,2,1,0], shift => (n >>> (bits * shift)) & mask);
}

export async function chapteredMP3(file, chapters, duration) {
    if (!chapters.length) throw new Error("Add a chapter first.");
    const head = new Uint8Array(await file.slice(0, 10).arrayBuffer());
    const tagged = String.fromCharCode(...head.slice(0,3)) === "ID3";
    const sourceVersion = tagged ? head[3] : 4;
    // CHAP and CTOC require four-character IDs. Upgrade only the exported copy.
    const version = sourceVersion === 2 ? 3 : sourceVersion;
    const bits = version === 4 ? 7 : 8;
    const length = tagged ? number(head, 6, 7) : 0;
    if (![3,4].includes(version) || length > 64 * 1024 * 1024)
        throw new Error("Unsupported ID3 version or tag size.");
    const offset = tagged ? tagBytes(head, length) : 0;
    const audio = file.slice(offset);
    const start = new Uint8Array(await audio.slice(0,4).arrayBuffer());
    if (start[0] !== 255 || (start[1] & 0xe6) !== 0xe2 || (start[1] & 24) === 8 || (start[2] & 12) === 12)
        throw new Error("Chapter embedding requires an MP3 recording. You can still export the chapter files.");
    function frame(id, ...parts) {
        const data = new Blob(parts);
        return new Blob([id, uint32(data.size, bits), new Uint8Array(2), data]);
    }
    function textFrame(value) {
        const text = value.replaceAll("\0", "");
        if (version === 4) return frame("TIT2", Uint8Array.of(3), utf8.encode(text));
        const bytes = new Uint8Array(3 + text.length * 2);
        bytes.set([1,255,254]);
        const view = new DataView(bytes.buffer);
        for (let i = 0; i < text.length; i++) view.setUint16(3+i*2, text.charCodeAt(i), true);
        return frame("TIT2", bytes);
    }
    const parts = [];
    if (tagged) {
        const bytes = new Uint8Array(await file.slice(10,10+length).arrayBuffer());
        for (const {id,data} of tagFrames(bytes, sourceVersion, head[5])) {
            if (!["CHAP","CTOC","SEEK"].includes(id)) parts.push(frame(id,data));
        }
    }
    const ids = chapters.map((_,i) => "ch" + i + "\0");
    // CTOC has an 8-bit child count. Group long tables under a single root.
    let children = ids, serial = 0;
    while (children.length > 255) {
        const groups = [];
        for (let i = 0; i < children.length; i += 255) {
            const id = "group" + serial++ + "\0", group = children.slice(i,i+255);
            parts.push(frame("CTOC", id, Uint8Array.of(1,group.length), ...group));
            groups.push(id);
        }
        children = groups;
    }
    parts.push(frame("CTOC", "toc\0", Uint8Array.of(3,children.length), ...children));
    chapters.forEach((c,i) => {
        const boundary = chapters[i+1]?.startTime ?? duration;
        const end = c.endTime > c.startTime ? Math.min(boundary,c.endTime) : boundary;
        const from = Math.round(c.startTime*1000), to = Math.round(end*1000);
        if (!(from >= 0 && to > from && to < 0xffffffff)) throw new Error("Check chapter times before exporting.");
        parts.push(frame("CHAP", ids[i], uint32(from), uint32(to), new Uint8Array(8).fill(255), textFrame(c.title)));
    });
    const tag = new Blob(parts);
    if (tag.size >= 2 ** 28) throw new Error("ID3 tag is too large.");
    return new Blob(["ID3", Uint8Array.of(version,0,0), uint32(tag.size,7), tag, audio], {type:"audio/mpeg"});
}
