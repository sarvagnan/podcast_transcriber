"""Opt-in Metal regression test. Set DIARIZE_MODEL to local Nemotron weights
and DIARIZE_WAV to a 16 kHz mono speech recording (ideally several minutes).
"""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np


NATIVE = Path(__file__).resolve().parents[1] / "diarize_c"
MODEL = os.environ.get("DIARIZE_MODEL")
AUDIO = os.environ.get("DIARIZE_WAV")


@unittest.skipUnless(MODEL and AUDIO, "requires Metal, DIARIZE_MODEL and DIARIZE_WAV")
class MetalDiarization(unittest.TestCase):
    def test_repeatable_speaker_scores(self):
        subprocess.run(["make", "-C", NATIVE, "diarize_metal"], check=True)
        with tempfile.TemporaryDirectory() as tmp:
            def infer(run):
                output = Path(tmp) / f"{run}.json"
                scores = output.with_suffix(".npy")
                subprocess.run(
                    [NATIVE / "diarize_metal", MODEL, AUDIO, output, "--probs-npy", scores],
                    check=True,
                )
                probs = np.load(scores)
                self.assertTrue(np.isfinite(probs).all())
                self.assertTrue((probs > 0.5).any(), "expected speech in fixture")
                return probs

            # The reduction race can change scores even when segments agree.
            # Only compare identical invocations on the same device.
            reference = infer(0)
            for run in (1, 2):
                np.testing.assert_array_equal(infer(run), reference)


if __name__ == "__main__":
    unittest.main()
