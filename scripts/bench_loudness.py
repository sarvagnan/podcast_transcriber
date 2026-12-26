"""Measure the native ad loudness scan on 124 minutes of synthetic 16 kHz PCM.

Run `uv run python scripts/bench_loudness.py` from the repo root on macOS or
Linux. For comparisons, copy the script outside the repo and run it from each
revision's root in fresh processes. Allow 240 MB of temporary disk space.
"""

import resource
import sys
import tempfile
import time
import wave
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "pipeline"))
import ads


def main():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "test.wav"
        with wave.open(str(path), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            quiet = (1000).to_bytes(2, "little") * 16000
            loud = (4000).to_bytes(2, "little") * 16000
            for second in range(7455):
                wav.writeframesraw(loud if 50 <= second % 300 < 70 else quiet)

        start = time.perf_counter()
        spans = ads._compute_audio_loudness_outliers(path)
        elapsed = time.perf_counter() - start
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        mib = peak / (1024**2 if sys.platform == "darwin" else 1024)
        print(f"{len(spans)} spans, {elapsed:.3f} s, {mib:.2f} MiB peak RSS")
        assert spans == [(t + 49, t + 71) for t in range(0, 7455, 300)]


if __name__ == "__main__":
    main()
