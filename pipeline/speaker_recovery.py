"""Detect frozen speaker scores over transcribed speech and retry only diarization."""

import itertools
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

MIN_PROB = 0.3


def flat_regions(probs, frame):
    """Exact repetition across all output channels is distinct from ordinary pauses."""
    edges = np.flatnonzero(np.any(probs[1:] != probs[:-1], axis=1)) + 1
    bounds = np.r_[0, edges, len(probs)]
    return [
        (int(a), int(b))
        for a, b in itertools.pairwise(bounds)
        if (b - a) * frame >= 10 and probs[a].max() < MIN_PROB
    ]


def stalls(words, probs, frame):
    regions = flat_regions(probs, frame)
    if not regions:
        return []
    starts = np.array([w["start"] for w in words])
    return [
        (a * frame, b * frame)
        for a, b in regions
        if np.count_nonzero((starts >= a * frame) & (starts < b * frame)) >= 3
    ]


def recovered_path(combined):
    path = Path(combined)
    return path.with_name(path.stem + "_recovered.json")


def retry(words, probs, frame, regions, audio, backend, combined):
    """Keep the original arrays intact. Never splice independent speaker ID spaces."""
    if not audio or not Path(audio).is_file():
        return None, "missing audio"
    output = recovered_path(combined)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        target = Path(folder) / "retry.json"
        cmd = [
            sys.executable,
            str(Path(__file__).with_name("diarize.py")),
            str(audio),
            str(target),
            "--limit-seconds",
            str(len(probs) * frame),
        ]
        # A second Metal pass can freeze even earlier than the first.
        cmd.extend(
            ["--backend", "transformers" if backend == "transformers" else "cpu"]
        )
        try:
            subprocess.run(cmd, check=True)
            fresh_frame = json.loads(target.read_text())["frame_seconds"]
            fresh = np.load(target.with_name("retry_probs.npy")).astype("f")
        except (OSError, subprocess.CalledProcessError, KeyError, ValueError) as exc:
            return None, f"retry failed ({type(exc).__name__})"
        if (
            frame != fresh_frame
            or fresh.ndim != 2
            or fresh.shape[1] != probs.shape[1]
            or abs(len(fresh) - len(probs)) > 1
            or not np.isfinite(fresh).all()
            or stalls(words, fresh, frame)
        ):
            return None, "invalid or stalled retry"
        for start, end in regions:
            if not np.any(fresh[round(start / frame) : round(end / frame)] >= MIN_PROB):
                return None, "no speaker activity on retry"
        target.with_name("retry_probs.npy").replace(
            output.with_name(output.stem + "_probs.npy")
        )
        target.replace(output)
        return fresh, "recovered"
