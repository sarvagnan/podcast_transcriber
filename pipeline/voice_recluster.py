"""Recluster cached speech samples within each episode and score listening tests."""

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from voice_experiment import LAB

# Trial cosine similarities, not learned from the listening labels.
CUTS = {"ecapa": 0.40, "wespeaker": 0.32}
PRIMARY = ("confidence", "ecapa", "wespeaker", "both")


def aligned_groups(groups, ids, weight):
    """Match by maximum word overlap. Tiny groups keep their previous IDs."""
    out = ids.copy()
    retained = [g for g, n in Counter(groups).items() if n >= 3]
    if not retained:
        return out
    old = np.unique(ids)
    matrix = np.array(
        [[weight[(groups == g) & (ids == s)].sum() for s in old] for g in retained]
    )
    rows, cols = linear_sum_assignment(matrix, maximize=True)
    known = {
        retained[r]: old[c] for r, c in zip(rows, cols, strict=True) if matrix[r, c] > 0
    }
    new = 8  # Nemotron outputs IDs 0..7. Additional voices stay anonymous.
    for g in retained:
        if g not in known:
            known[g] = new
            new += 1
        out[groups == g] = known[g]
    return out


def clusters(vectors, ids, weight, cut):
    if len(ids) < 3:
        return {k: ids.copy() for k in ("", "_loose", "_strict", "_fixed")}
    tree = linkage(vectors.astype(float), method="average", metric="cosine")
    groups = {
        name: fcluster(tree, 1 - cut - delta, criterion="distance")
        for name, delta in (("", 0), ("_loose", -0.08), ("_strict", 0.08))
    }
    groups["_fixed"] = fcluster(tree, len(np.unique(ids)), criterion="maxclust")
    return {name: aligned_groups(y, ids, weight) for name, y in groups.items()}


def agree(ids, a, b):
    """Two models must agree. Novel ID numbers have no meaning across models."""
    out = ids.copy()
    known = (a == b) & (a < 8)
    out[known] = a[known]
    new = 8
    for x, y in sorted(set(zip(a, b, strict=True))):
        if x >= 8 and y >= 8:
            mask = (a == x) & (b == y)
            if mask.sum() >= 3:
                out[mask] = new
                new += 1
    return out


def predict(data):
    parts = data["spans"]
    ids = parts[:, 2].astype(int)
    weight = parts[:, 1] - parts[:, 0]
    outputs = {"confidence": ids}
    for name, cut in CUTS.items():
        for variant, arr in clusters(data[name], ids, weight, cut).items():
            outputs[name + variant] = arr
    outputs["both"] = agree(ids, outputs["ecapa"], outputs["wespeaker"])
    return outputs


def word_ids(data, assignments):
    out = data["ids"].copy()
    for (start, end, *_), speaker in zip(data["spans"], assignments, strict=True):
        out[int(start) : int(end)] = speaker
    return out


def compare_pairs(slug, parts, outputs):
    """Blind audio pairs stratified by agreement. Never mix voices from different shows."""
    if len(parts) < 2:
        return []
    i, j = np.triu_indices(len(parts), 1)
    valid = (
        (parts[j, 3] - parts[i, 4] > 10) & (parts[i, 5] > 0.25) & (parts[j, 5] > 0.25)
    )
    i, j = i[valid], j[valid]
    seed = int(hashlib.sha256(slug.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    votes = {key: pred[i] == pred[j] for key, pred in outputs.items()}
    old = votes["confidence"]
    a = votes["ecapa"] != old
    b = votes["wespeaker"] != old
    pools = {"both": a & b, "ecapa": a & ~b, "wespeaker": b & ~a, "control": ~(a | b)}
    results = []
    for kind, mask in pools.items():
        for same in (True, False):
            eligible = np.flatnonzero(mask & (old == same))
            if not len(eligible):
                continue
            pos = rng.choice(eligible)
            windows = [list(map(float, parts[k, 3:5])) for k in (i[pos], j[pos])]
            key = hashlib.sha256(json.dumps([slug, windows]).encode()).hexdigest()[:16]
            results.append(
                {
                    "id": key,
                    "episode": slug,
                    "windows": windows,
                    "group": kind,
                    "same": {method: bool(v[pos]) for method, v in votes.items()},
                }
            )
    return results


def metrics(pred, old, parts):
    changed = pred != old
    splits = sum(len(np.unique(pred[old == s])) > 1 for s in np.unique(old))
    merges = sum(len(np.unique(old[pred == s])) > 1 for s in np.unique(pred))
    return {
        "changed_blocks": int(changed.sum()),
        "changed_words": int((parts[:, 1] - parts[:, 0])[changed].sum()),
        "split_ids": splits,
        "merged_ids": merges,
        "additional_ids": len(np.unique(pred[pred >= 8])),
    }


def check_existing(data, output, cases, labels):
    stats = Counter()
    raw = data["ids"]
    for c in cases:
        if int(c["predictions"]["confidence"]) != raw[c["index"]]:
            raise ValueError("Mismatched review input")
        choice = labels.get(c["id"], {}).get("voice", "")
        if not choice.isdigit():
            continue
        stats["scored"] += 1
        stats["match"] += int(output[c["index"]] == int(choice))
        stats["changed"] += int(output[c["index"]] != raw[c["index"]])
    return stats


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def score_pairs(pairs, labels):
    result = {}
    for pair in pairs:
        value = labels.get(pair["id"])
        if value is None:
            continue
        group = "control" if pair["group"] == "control" else "disagreement"
        row = result.setdefault(group, Counter())
        if value not in ("same", "different"):
            row["excluded"] += 1
            continue
        row["scored"] += 1
        for name, decision in pair["same"].items():
            row[name] += int(decision == (value == "same"))
    return result


def run(out, review, refresh=False):
    dest = out / "refreshed" if refresh else out
    refreshed = []
    cases = read(review / "manifest.json").get("clips", [])
    sources = {k: read(review / (k + ".json")) for k in ("listening-checks", "labels")}
    total = Counter()
    details, methods, checks = {}, {}, {}
    pairs = []
    changes = []
    start = time.perf_counter()
    for path in sorted((out / "vectors").glob("*.npz")):
        if path.name.endswith(".partial.npz"):
            continue
        replace = (
            refresh
            and (out / "diagnostics" / (path.stem + "-metal_probs.npy")).exists()
        )
        if replace:
            path = dest / "vectors" / path.name
            refreshed.append(path.stem)
        slug = path.stem
        with np.load(path) as f:
            data = dict(f)
        parts = data["spans"]
        predictions = predict(data)
        original = predictions["confidence"]
        info = {
            "words": len(data["ids"]),
            "eligible_words": int((parts[:, 1] - parts[:, 0]).sum()),
            "blocks": len(parts),
            "sample_seconds": float((parts[:, 4] - parts[:, 3]).sum()),
            **json.loads(str(data["times"])),
        }
        total.update(info)
        details[slug] = {"stats": info, "methods": {}}
        # Speaker ID numbering can change on a fresh run. Use only same-voice
        # judgments for the refreshed episodes.
        subset = [] if replace else [c for c in cases if c["episode"] == slug]
        for key, pred in predictions.items():
            stats = metrics(pred, original, parts)
            methods.setdefault(key, Counter()).update(stats)
            details[slug]["methods"][key] = stats
            output = word_ids(data, pred)
            for source, labels in sources.items():
                if labels:
                    checks.setdefault(source, {}).setdefault(key, Counter()).update(
                        check_existing(data, output, subset, labels)
                    )
        for i, (lo, hi, sp, a, b, q) in enumerate(parts):
            if any(p[i] != sp for k, p in predictions.items() if k in PRIMARY):
                changes.append(
                    {
                        "episode": slug,
                        "first": int(lo),
                        "stop": int(hi),
                        "sample_start": round(a, 3),
                        "sample_end": round(b, 3),
                        "speakers": {k: int(predictions[k][i]) for k in PRIMARY},
                    }
                )
        pairs.extend(compare_pairs(slug, parts, predictions))
    if not details:
        raise ValueError("No cached embeddings")
    results = {
        "episodes": len(details),
        "refreshed": refreshed,
        "totals": total,
        "methods": methods,
        "review": checks,
        "pair_counts": Counter(p["group"] for p in pairs),
        "pair_scores": score_pairs(pairs, read(out / "pair-checks.json")),
        "analysis_seconds": round(time.perf_counter() - start, 3),
    }
    for name, value in (
        ("results", results),
        ("episodes", details),
        ("changes", changes),
        ("pairs", pairs),
    ):
        (dest / (name + ".json")).write_text(json.dumps(value, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=LAB)
    parser.add_argument("--review", type=Path, default=LAB.parent / "speaker-review")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    run(args.out, args.review, args.refresh)
