"""Compare two transcribe.py outputs of the same audio: how much they disagree, and where.

Without a human reference this is not an error rate: it is the word error rate of `other` measured against
`reference`, so every disagreement counts, whichever model is right.

Run with jiwer available, e.g. `uv run --with jiwer python pipeline/compare_transcripts.py a.json b.json`.
"""

import argparse
import json
import re

import jiwer


def normalize(text):
    text = text.lower().replace("’", "'")
    text = re.sub(r"[^\w'\s]", " ", text)
    return text.split()


def fmt(seconds):
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reference")
    parser.add_argument("other")
    parser.add_argument("--show", type=int, default=60, help="how many differing spans to print")
    args = parser.parse_args()

    with open(args.reference) as f:
        ref = json.load(f)
    with open(args.other) as f:
        oth = json.load(f)

    # one normalized token per word, remembering each token's start time in the reference
    ref_tokens, ref_times = [], []
    for word in ref["words"]:
        for token in normalize(word["text"]):
            ref_tokens.append(token)
            ref_times.append(word["start"])
    oth_tokens = [token for word in oth["words"] for token in normalize(word["text"])]

    out = jiwer.process_words(" ".join(ref_tokens), " ".join(oth_tokens))
    for name, data in (("reference", ref), ("other", oth)):
        print(f"{name}: {data['model']}, {len(data['words'])} words, {data['wall_seconds']:.0f}s "
              f"({data['audio_seconds'] / data['wall_seconds']:.1f}x realtime)")
    print(
        f"disagreement (WER of other vs reference): {out.wer:.2%}  "
        f"subs {out.substitutions}, deletions {out.deletions}, insertions {out.insertions}"
    )

    spans = []
    for chunk in out.alignments[0]:
        if chunk.type == "equal":
            continue
        a = " ".join(ref_tokens[chunk.ref_start_idx : chunk.ref_end_idx])
        b = " ".join(oth_tokens[chunk.hyp_start_idx : chunk.hyp_end_idx])
        at = ref_times[min(chunk.ref_start_idx, len(ref_times) - 1)]
        spans.append((at, chunk.type, a, b))

    counts = {}
    for _, kind, a, b in spans:
        counts[(a, b)] = counts.get((a, b), 0) + 1
    print("\nmost frequent differences (reference -> other):")
    for (a, b), n in sorted(counts.items(), key=lambda kv: -kv[1])[:20]:
        print(f"  {n:3d}x  {a or '∅'!r} -> {b or '∅'!r}")

    print(f"\nfirst {args.show} differing spans:")
    for at, kind, a, b in spans[: args.show]:
        print(f"  [{fmt(at)}] {kind:12s} {a or '∅'!r} -> {b or '∅'!r}")


if __name__ == "__main__":
    main()
