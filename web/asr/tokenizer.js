// Adapted for Podcast Transcriber from rjwittams/earshot (Apache-2.0). See LICENSE.
// Minimal decode-only tokenizer: "▁" -> space, <0xXX> byte fallback, skip special tokens.
export class Tokenizer {
    vocab;
    special;
    ids;
    constructor({ vocab, special, ids }) {
        this.vocab = vocab;
        this.special = new Set(special);
        this.ids = ids;
    }
    static async load(url, signal) {
        return new Tokenizer((await (await fetch(url, { signal })).json()));
    }
    id(token) {
        const i = this.ids[token];
        if (i === undefined)
            throw new Error(`unknown token ${token}`);
        return i;
    }
    decode(tokens) {
        const bytes = [];
        const enc = new TextEncoder();
        for (const t of tokens) {
            if (this.special.has(t))
                continue;
            const piece = this.vocab[t];
            const m = /^<0x([0-9A-Fa-f]{2})>$/.exec(piece);
            if (m)
                bytes.push(parseInt(m[1], 16));
            else
                for (const b of enc.encode(piece.replaceAll("▁", " ")))
                    bytes.push(b);
        }
        const text = new TextDecoder().decode(new Uint8Array(bytes));
        return text.startsWith(" ") ? text.slice(1) : text;
    }
}
