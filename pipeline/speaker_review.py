"""Build and score repeatable, local listening tests on saved podcast runs."""

import argparse
import hashlib
import io
import json
import random
import time
import wave
from collections import Counter
from itertools import groupby
from pathlib import Path

import numpy as np
from combine import MIN_LEAD, SMOOTHING, UNKNOWN, assign_words, smooth
from speaker_recovery import recovered_path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "runs/speaker-review"

SPECIAL = ("other", "overlap", "unsure")


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def references(words, ids, leads):
    """Find a continuous, clear passage for each ID, with a short fallback for rare voices."""
    best = {}
    for sp, group in groupby(range(len(ids)), ids.__getitem__):
        if sp is None or sp == UNKNOWN:
            continue
        indices = list(group)
        first = indices[0]
        for i in indices:
            if i > first and words[i]["start"] - words[i - 1]["end"] > 0.8:
                first = i
            while first < i and words[i]["end"] - words[first]["start"] > 5:
                first += 1
            length = words[i]["end"] - words[first]["start"]
            clarity = sum(leads[first : i + 1]) / (i - first + 1)
            quality = min(length / 4, 1) * clarity
            if sp not in best or quality > best[sp][0]:
                best[sp] = (quality, words[first]["start"], words[i]["end"])
    return {
        str(k): {"start": max(0, a - 0.08), "end": b + 0.08, "weak": q < 0.55}
        for k, (q, a, b) in sorted(best.items())
    }


def naming_flags(slug, predictions):
    """Use optional past model proposals only for sampling, never as answers."""
    conflict, duplicate, names = set(), set(), {}
    for directory in predictions:
        path = directory / (slug + ".json")
        if not path.exists():
            continue
        result = read(path)
        raw = {
            r["id"]: r["name"].casefold().strip()
            for r in result["raw"]
            if r["role"] in ("host", "guest")
            and not r["name"].lower().startswith(("speaker ", "unknown"))
        }
        counts = Counter(raw.values())
        duplicate.update(i for i, n in raw.items() if counts[n] > 1)
        for i, name in raw.items():
            names.setdefault(i, set()).add(name)
    conflict.update(i for i, values in names.items() if len(values) > 1)
    return conflict, duplicate


def sample(slug, words, ids, leads, outputs, flags):
    """Take random controls before selecting cases of interest. Avoid nearby repeats."""
    rng = random.Random("review-v1:" + slug)
    order = list(range(len(words)))
    rng.shuffle(order)
    picked = {}

    def choose(kind, test, count=1):
        for i in order:
            if test(i) and all(
                abs(words[j]["start"] - words[i]["start"]) >= 12 for j in picked
            ):
                picked[i] = kind
                count -= 1
                if not count:
                    break

    for i in order[:2]:
        picked[i] = "random"
    choose("changed", lambda i: outputs["baseline"][i] != outputs["confidence"][i], 2)
    choose("name conflict", lambda i: ids[i] in flags[0] and leads[i] >= MIN_LEAD)
    choose("duplicate name", lambda i: ids[i] in flags[1] and leads[i] >= MIN_LEAD)
    choose("transition", lambda i: i > 0 and ids[i] != ids[i - 1])
    choose("low confidence", lambda i: leads[i] < 0.15)
    choose("smoothed", lambda i: outputs["confidence"][i] != ids[i])
    return picked


def build_episode(folder, predictions):
    slug = folder.parent.name
    words = read(folder / "transcript.json")["words"]
    saved = folder / "combined.json"
    combined = read(saved) if saved.exists() else {}
    recovery = combined.get("speaker_recovery", {})
    diar = folder / "diarization.json"
    unresolved = recovery.get("regions", [])
    if recovery.get("status") == "recovered":
        diar = recovered_path(saved)
        unresolved = []
    frame = read(diar)["frame_seconds"]
    probs = np.load(diar.with_name(diar.stem + "_probs.npy")).astype(np.float32)
    audio = folder / "audio_16k.wav"
    with wave.open(str(audio), "rb") as wav:
        duration = wav.getnframes() / wav.getframerate()
    start = time.perf_counter()
    ids, leads, fallback = assign_words(
        words, probs, frame, legacy="smoothing" not in combined, unresolved=unresolved
    )
    assign_ms = round(1000 * (time.perf_counter() - start), 2)
    outputs, stats = (
        {},
        {"words": len(words), "fallback": fallback, "assign_ms": assign_ms},
    )
    for mode in SMOOTHING:
        out = ids.copy()
        start = time.perf_counter()
        stats[mode + "_reassigned"] = smooth(words, out, leads, mode)
        stats[mode + "_ms"] = round(1000 * (time.perf_counter() - start), 2)
        stats[mode + "_turns"] = sum(1 for _ in groupby(out))
        outputs[mode] = out
    stats["changed"] = sum(
        a != b for a, b in zip(outputs["baseline"], outputs["confidence"], strict=True)
    )
    stats["strong_changed"] = sum(
        a != b and lead >= MIN_LEAD
        for a, b, lead in zip(
            outputs["baseline"], outputs["confidence"], leads, strict=True
        )
    )
    if saved.exists():
        previous = [t["speaker"] for t in combined["turns"] for _ in t["words"]]
        mode = combined.get("smoothing", "baseline")
        if outputs[mode] != previous:
            raise ValueError(f"{slug}: {mode} differs from saved combined transcript")
    refs = references(words, ids, leads)
    samples = sample(slug, words, ids, leads, outputs, naming_flags(slug, predictions))
    clips = []
    for i, kind in samples.items():
        w = words[i]
        a = max(0, min(w["start"] - 5.75, duration - 12))
        b = min(duration, a + 12)
        before = [x["text"] for x in words[max(i - 65, 0) : i] if x["start"] >= a]
        after = [x["text"] for x in words[i + 1 : i + 66] if x["end"] <= b]
        key = json.dumps(
            [slug, i, w["text"], w["start"], w["end"], refs], sort_keys=True
        )
        clips.append(
            {
                "id": hashlib.sha256(key.encode()).hexdigest()[:20],
                "episode": slug,
                "index": i,
                "kind": kind,
                "start": a,
                "end": b,
                "target": w["start"],
                "until": w["end"],
                "before": " ".join(before),
                "word": w["text"],
                "after": " ".join(after),
                "lead": round(leads[i], 4),
                "predictions": {k: str(v[i]) for k, v in outputs.items()},
            }
        )
    return {"audio": str(audio.resolve()), "voices": refs, "stats": stats}, clips


def build(source, out, predictions):
    episodes, clips = {}, []
    for path in sorted(source.glob("*/base/diarization_probs.npy")):
        slug = path.parent.parent.name
        episodes[slug], samples = build_episode(path.parent, predictions)
        clips.extend(samples)
    if not clips:
        raise ValueError(f"No saved episodes found under {source}")
    out.mkdir(parents=True, exist_ok=True)
    totals = Counter()
    for entry in episodes.values():
        totals.update(entry["stats"])
    summary = {
        "episodes": len(episodes),
        "words": totals["words"],
        "threshold": MIN_LEAD,
        "cases": Counter(c["kind"] for c in clips),
        "totals": {k: round(v, 2) for k, v in totals.items()},
        "per_episode": {slug: d["stats"] for slug, d in episodes.items()},
    }
    write(out / "manifest.json", {"episodes": episodes, "clips": clips})
    write(out / "summary.json", summary)
    print(
        json.dumps({k: v for k, v in summary.items() if k != "per_episode"}, indent=2)
    )


def audio_bytes(path, start, end):
    with wave.open(str(path), "rb") as src:
        rate = src.getframerate()
        src.setpos(int(start * rate))
        buf = io.BytesIO()
        with wave.open(buf, "wb") as dest:
            dest.setparams(src.getparams())
            dest.writeframes(src.readframes(round((end - start) * rate)))
    return buf.getvalue()


def score(data, labels):
    """Keep targeted clips separate from the random controls and ambiguous votes."""
    results = {}
    for case in data["clips"]:
        label = labels.get(case["id"])
        if label is None:
            continue
        stats = results.setdefault(
            case["kind"],
            Counter(
                {"scored": 0, "excluded": 0, "baseline": 0, "confidence": 0, "none": 0}
            ),
        )
        choice = label["voice"]
        if choice in SPECIAL:
            stats["excluded"] += 1
            continue
        stats["scored"] += 1
        for mode in SMOOTHING:
            stats[mode] += case["predictions"][mode] == choice
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "score", "serve"))
    parser.add_argument("--source", type=Path, default=ROOT / "runs/podcasts")
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--predictions", type=Path, action="append", default=[])
    parser.add_argument("--port", type=int, default=18766)
    args = parser.parse_args()
    if args.action == "build":
        build(args.source, args.out, args.predictions)
    elif args.action == "score":
        data = read(args.out / "manifest.json")
        for file in ("labels.json", "listening-checks.json"):
            if (args.out / file).exists():
                print(file, json.dumps(score(data, read(args.out / file)), indent=2))
    else:
        from review_server import serve

        serve(args.out, args.port)


if __name__ == "__main__":
    main()
