"""Evaluate predicted podcast chapters against ground-truth chapters (JSON or MP3 via ffprobe)."""

import argparse
import json
import statistics
import subprocess
from pathlib import Path


def fmt_time(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}"


def load_ground_truth(path: str) -> list[dict]:
    p = Path(path)
    if p.suffix.lower() == ".json":
        data = json.loads(p.read_text())
        return [
            {"start": float(c.get("start", c.get("startTime", 0.0))), "title": c["title"]}
            for c in data["chapters"]
        ]
    # Extract via ffprobe from audio file
    out = subprocess.check_output(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_chapters", str(p)],
        text=True,
    )
    data = json.loads(out)
    return [
        {"start": float(c["start_time"]), "title": (c.get("tags") or {}).get("title", "")}
        for c in data.get("chapters", [])
    ]


def evaluate(gt: list[dict], pred: list[dict], tolerance: float = 30.0) -> dict:
    # Exclude trivial 0:00:00 opening chapter when measuring boundary detection accuracy
    gt_b = gt[1:] if gt and gt[0]["start"] < 5.0 else gt
    pr_b = pred[1:] if pred and pred[0]["startTime"] < 5.0 else pred

    # Greedy optimal 1-to-1 matching by smallest time difference
    pairs = []
    for gi, g in enumerate(gt_b):
        for pi, p in enumerate(pr_b):
            pairs.append((abs(p["startTime"] - g["start"]), gi, pi))
    pairs.sort()

    used_g = set()
    used_p = set()
    matched = []
    for diff, gi, pi in pairs:
        if gi in used_g or pi in used_p:
            continue
        if diff <= tolerance:
            used_g.add(gi)
            used_p.add(pi)
            matched.append((gi, pi, pr_b[pi]["startTime"] - gt_b[gi]["start"]))

    matched.sort(key=lambda x: x[0])
    abs_errs = [abs(e) for _, _, e in matched]
    tp = len(matched)
    prec = tp / len(pr_b) if pr_b else 0.0
    rec = tp / len(gt_b) if gt_b else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0

    # Also compute nearest predicted boundary for every GT chapter (unconstrained)
    nearest = []
    for g in gt:
        best_p = min(pred, key=lambda p: abs(p["startTime"] - g["start"])) if pred else None
        delta = (best_p["startTime"] - g["start"]) if best_p else None
        nearest.append((g, best_p, delta))

    return {
        "gt_total": len(gt),
        "pred_total": len(pred),
        "gt_boundaries": len(gt_b),
        "pred_boundaries": len(pr_b),
        "tolerance_s": tolerance,
        "matched": tp,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "within_5s": sum(1 for e in abs_errs if e <= 5.0),
        "within_15s": sum(1 for e in abs_errs if e <= 15.0),
        "median_abs_err_s": statistics.median(abs_errs) if abs_errs else None,
        "mean_abs_err_s": statistics.mean(abs_errs) if abs_errs else None,
        "max_abs_err_s": max(abs_errs) if abs_errs else None,
        "nearest": nearest,
        "unmatched_pred": [pr_b[i] for i in range(len(pr_b)) if i not in used_p],
        "missed_gt": [gt_b[i] for i in range(len(gt_b)) if i not in used_g],
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate predicted podcast chapters vs ground truth")
    parser.add_argument("ground_truth", help="Ground truth JSON or MP3 file")
    parser.add_argument("predicted", nargs="+", help="One or more predicted chapter JSON files")
    parser.add_argument("--tolerance", type=float, default=30.0, help="Match tolerance in seconds (default: 30)")
    args = parser.parse_args()

    gt = load_ground_truth(args.ground_truth)
    for pred_path in args.predicted:
        pdata = json.loads(Path(pred_path).read_text())
        pred = pdata["chapters"]
        res = evaluate(gt, pred, tolerance=args.tolerance)
        label = f"{Path(pred_path).name} ({pdata.get('model')}, {pdata.get('mode')}, {pdata.get('wall_seconds')}s)"
        print(f"\n=== {label} ===")
        print(
            f"Chapters: {res['pred_total']} vs {res['gt_total']} GT | "
            f"Matched (@{int(args.tolerance)}s): {res['matched']}/{res['gt_boundaries']} "
            f"(P={res['precision']:.0%}, R={res['recall']:.0%}, F1={res['f1']:.0%})"
        )
        if res["median_abs_err_s"] is not None:
            print(
                f"Matched timing error: median={res['median_abs_err_s']:.1f}s, "
                f"mean={res['mean_abs_err_s']:.1f}s, max={res['max_abs_err_s']:.1f}s | "
                f"<=5s: {res['within_5s']}/{res['gt_boundaries']}, <=15s: {res['within_15s']}/{res['gt_boundaries']}"
            )
        print(f"{'GT Time':>8s}  {'GT Title':38s} | {'Pred Time':>9s}  {'Delta':>7s}  {'Pred Title'}")
        print("-" * 112)
        for g, p, delta in res["nearest"]:
            ds = f"{delta:+6.1f}s" if delta is not None else "    n/a"
            pt = fmt_time(p["startTime"]) if p else "n/a"
            ptitle = p["title"] if p else "(none)"
            flag = "" if (delta is not None and abs(delta) <= args.tolerance) else "  [MISS]"
            print(f"{fmt_time(g['start']):>8s}  {g['title'][:38]:38s} | {pt:>9s}  {ds:>7s}  {ptitle}{flag}")
        if res["unmatched_pred"]:
            print("Extra predicted chapters (not matched to GT):")
            for p in res["unmatched_pred"]:
                print(f"  + {fmt_time(p['startTime'])}  {p['title']}")


if __name__ == "__main__":
    main()
