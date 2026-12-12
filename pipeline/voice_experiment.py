"""Offline, episode-local voice embedding experiments. Never writes into source episode folders."""

import argparse
import hashlib
import json
import time
import wave
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from combine import assign_words, smooth

LAB = Path(__file__).resolve().parents[1] / "runs/voice-lab"
HASHES = {
    "ecapa": "f901ae3571912bad4e11e157744cb8b7d77a0b46923b83c410bdbb6c77d69736",
    "wespeaker": "ce2c5db3fb2c438f1d58de35577c951bc27ea0d41ef74968de4a480a1a59e39b",
}


def spans(words, ids, leads):
    """Use one speech-rich sample per continuous turn or 24s block."""
    first = 0
    for i, w in enumerate(words):
        if (
            i + 1 < len(words)
            and ids[i + 1] == ids[i]
            and words[i + 1]["start"] - w["end"] <= 1.2
            and w["end"] - words[first]["start"] < 24
        ):
            continue
        start = words[first]["start"]
        end = w["end"]
        if end - start >= 1.5 and ids[first] is not None:
            # Prefer continuous clear speech, away from speaker boundaries.
            duration = min(2.8, end - start - 0.1)

            def quality(a, duration=duration, first=first, i=i):
                return sum(
                    max(
                        0,
                        min(words[j]["end"], a + duration) - max(words[j]["start"], a),
                    )
                    * leads[j]
                    for j in range(first, i + 1)
                )

            a = max(np.arange(start + 0.05, end - duration - 0.049, 0.4), key=quality)
            yield first, i + 1, ids[first], a, a + duration, quality(a) / duration
        first = i + 1


def initialize(out):
    import kaldi_native_fbank as knf
    import onnxruntime as ort

    global nets, opts
    ort.disable_telemetry_events()
    opts = knf.FbankOptions()
    opts.frame_opts.dither = 0
    opts.mel_opts.num_bins = 80
    config = ort.SessionOptions()
    config.intra_op_num_threads = config.inter_op_num_threads = 1
    config.add_session_config_entry("session.intra_op.allow_spinning", "0")
    nets = {
        name: ort.InferenceSession(
            str(out / "models" / (name + ".onnx")),
            config,
            providers=["CPUExecutionProvider"],
        )
        for name in HASHES
    }


def features(audio):
    import kaldi_native_fbank as knf

    f = knf.OnlineFbank(opts)
    f.accept_waveform(16000, audio)
    f.input_finished()
    x = np.stack([f.get_frame(i) for i in range(f.num_frames_ready)])
    return (x - x.mean(axis=0))[None]


def extract(job):
    folder, path, refresh = job
    t = time.monotonic()
    words = json.loads((folder / "transcript.json").read_text())["words"]
    frame = json.loads((folder / "diarization.json").read_text())["frame_seconds"]
    probs = np.load(refresh if refresh else folder / "diarization_probs.npy").astype(
        "f"
    )
    cached = {}
    if refresh:
        # Reuse exact PCM windows from the original experiment only.
        with np.load(path.parent.parent.parent / "vectors" / path.name) as prev:
            arrays = {k: prev[k] for k in HASHES}
            for i, (_, _, _, a, b, _) in enumerate(prev["spans"]):
                cached[round(a * 16000), round((b - a) * 16000)] = {
                    k: v[i] for k, v in arrays.items()
                }
    ids, leads, _ = assign_words(words, probs, frame, legacy=True)
    baseline = ids.copy()
    smooth(words, baseline, leads, "baseline")
    smooth(words, ids, leads, "confidence")
    parts = list(spans(words, ids, leads))
    times = {"prepare": time.monotonic() - t, "features": 0, **dict.fromkeys(nets, 0.0)}
    vectors = {name: [] for name in nets}
    with wave.open(str(folder / "audio_16k.wav")) as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (
            16000,
            1,
            2,
        ):
            raise ValueError("Expected mono 16 kHz PCM16")
        for _, _, _, a, b, _ in parts:
            key = round(a * 16000), round((b - a) * 16000)
            if key in cached:
                for name, vector in cached[key].items():
                    vectors[name].append(vector)
                times["reused"] = times.get("reused", 0) + 1
                continue
            tick = time.monotonic()
            wav.setpos(round(a * 16000))
            x = features(
                np.frombuffer(
                    wav.readframes(round((b - a) * 16000)), dtype="<i2"
                ).astype("f")
            )
            times["features"] += time.monotonic() - tick
            for name, net in nets.items():
                tick = time.monotonic()
                v = net.run(None, {"feats": x})[0][0]
                norm = np.linalg.norm(v)
                if not np.isfinite(norm) or norm < 1e-8:
                    raise ValueError("Invalid voice vector")
                vectors[name].append(v / norm)
                times[name] += time.monotonic() - tick
    temp = path.with_suffix(".partial.npz")
    np.savez(
        temp,
        spans=np.array(parts).reshape(-1, 6),
        ids=np.array(ids, dtype=int),
        baseline=np.array(baseline, dtype=int),
        times=json.dumps(times),
        **vectors,
    )
    temp.replace(path)
    print(path.stem, len(parts), {k: round(v, 2) for k, v in times.items()}, flush=True)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=LAB)
    parser.add_argument("--source", type=Path, default=LAB.parent / "podcasts")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Use diagnostics/*-metal_probs.npy for affected episodes",
    )
    args = parser.parse_args()
    out = args.out
    for name, digest in HASHES.items():
        if (
            hashlib.sha256((out / "models" / (name + ".onnx")).read_bytes()).hexdigest()
            != digest
        ):
            raise ValueError(f"Unexpected weights for {name}")
    dest = out / "refreshed" if args.refresh else out
    (dest / "vectors").mkdir(exist_ok=True, parents=True)
    jobs = []
    for f in sorted(args.source.glob("*/base/transcript.json")):
        slug = f.parent.parent.name
        path = dest / "vectors" / (slug + ".npz")
        refresh = (
            out / "diagnostics" / (slug + "-metal_probs.npy") if args.refresh else None
        )
        if refresh and not refresh.exists():
            continue
        if args.force or not path.exists():
            jobs.append((f.parent, path, refresh))
    jobs.sort(
        key=lambda item: (
            item[0].parent.name not in ("analogue", "robot-or-not", "corner-piece"),
            -(item[0] / "transcript.json").stat().st_size,
        )
    )
    started = time.monotonic()
    with ProcessPoolExecutor(
        args.workers, initializer=initialize, initargs=(out,)
    ) as pool:
        list(pool.map(extract, jobs))
    print(
        "Completed",
        len(jobs),
        "episodes in",
        round(time.monotonic() - started, 2),
        "seconds",
        flush=True,
    )


if __name__ == "__main__":
    run()
