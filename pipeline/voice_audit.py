"""Trace word assignments through the saved diarizer, fallback and both smoothers."""

import argparse
import json
from pathlib import Path

import numpy as np
from combine import assign_words, smooth
from speaker_recovery import MIN_PROB, flat_regions


def audit(folder, diagnostics):
    slug = folder.parent.name
    words = json.loads((folder / "transcript.json").read_text())["words"]
    frame = json.loads((folder / "diarization.json").read_text())["frame_seconds"]
    probs = np.load(folder / "diarization_probs.npy").astype("f")
    starts = np.array([w["start"] for w in words])
    ids, leads, low = assign_words(words, probs, frame, legacy=True)
    baseline = ids.copy()
    confidence = ids.copy()
    original = smooth(words, baseline, leads, "baseline")
    protected = smooth(words, confidence, leads, "confidence")
    result = {
        "words": len(words),
        "below_threshold": low,
        "baseline_smoothing": original,
        "confidence_smoothing": protected,
        "flat": [],
    }
    for a, b in flat_regions(probs, frame):
        mask = (starts >= a * frame) & (starts < b * frame)
        if not mask.any():
            continue
        region = {
            "start": round(a * frame, 2),
            "end": round(b * frame, 2),
            "words": int(mask.sum()),
            "max_score": float(probs[a].max()),
            "fallback_ids": np.unique(np.array(ids)[mask]).tolist(),
        }
        for backend in ("metal", "cpu"):
            path = diagnostics / f"{slug}-{backend}_probs.npy"
            if not path.exists():
                continue
            fresh = np.load(path).astype("f")
            new, _, _ = assign_words(words, fresh, frame, legacy=True)
            region[backend] = {
                "flat": flat_regions(fresh, frame),
                "ids": np.unique(np.array(new)[mask]).tolist(),
                "changed_words": int(np.count_nonzero((np.array(new) != ids) & mask)),
                "active_seconds": round(
                    float((fresh[a:b].max(axis=1) >= MIN_PROB).sum() * frame), 2
                ),
                "prior_id_agreement": round(
                    float((np.array(new) == ids)[starts < a * frame].mean()), 4
                )
                if a > 0
                else None,
            }
        result["flat"].append(region)
    return result


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    runs = Path(__file__).resolve().parents[1] / "runs"
    parser.add_argument("--source", type=Path, default=runs / "podcasts")
    parser.add_argument("--out", type=Path, default=runs / "voice-lab")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    details = {
        p.parent.parent.name: audit(p.parent, args.out / "diagnostics")
        for p in sorted(args.source.glob("*/base/diarization_probs.npy"))
    }
    totals = {
        key: sum(row[key] for row in details.values())
        for key in (
            "words",
            "below_threshold",
            "baseline_smoothing",
            "confidence_smoothing",
        )
    }
    totals["flat_words"] = sum(
        r["words"] for row in details.values() for r in row["flat"]
    )
    (args.out / "audit.json").write_text(
        json.dumps({"totals": totals, "episodes": details}, indent=2) + "\n"
    )
    print(totals)
    for slug, row in details.items():
        if row["flat"]:
            print(slug, row["flat"])


if __name__ == "__main__":
    run()
