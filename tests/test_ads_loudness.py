import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
import ads


class Loudness(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "test.wav"

    def write_wav(self, samples, rate):
        with wave.open(str(self.path), "wb") as wav:
            wav.setnchannels(samples.shape[1])
            wav.setframerate(rate)
            wav.setsampwidth(samples.itemsize)
            wav.writeframes(samples.tobytes())

    def test_bounded_reads_match_full_scan_across_batches(self):
        for rate, channels in [(16000, 1), (8001, 3)]:
            with self.subTest(rate=rate, channels=channels):
                rng = np.random.default_rng(7)
                pcm = rng.integers(-3000, 3000, (81 * rate + 17, channels), dtype="<i2")
                pcm[26 * rate : 42 * rate] *= 4
                self.write_wav(pcm, rate)

                # Original whole-file calculation, including downmix before squaring.
                samples = pcm.astype(np.float32) / 32768.0
                if channels > 1:
                    samples = samples.mean(axis=1)
                frames = samples[: 81 * rate].reshape(81, rate)
                reference = 20.0 * np.log10(np.sqrt(np.mean(frames * frames, axis=1) + 1e-10))

                with (
                    patch.object(wave.Wave_read, "readframes", autospec=True,
                                 side_effect=wave.Wave_read.readframes) as reads,
                    patch.object(np, "convolve", wraps=np.convolve) as smooth,
                ):
                    self.assertEqual(ads._compute_audio_loudness_outliers(self.path), [(25.0, 43.0)])
                np.testing.assert_array_equal(smooth.call_args.args[0], reference, strict=True)
                for call in reads.call_args_list:
                    frames_read = call.args[1]
                    self.assertEqual(frames_read % rate, 0)
                    self.assertLessEqual(frames_read * channels, 128 * 1024)

    def test_truncated_stereo_uses_only_complete_seconds(self):
        rate = 1000
        pcm = np.full((90 * rate, 2), 1000, dtype="<i2")
        pcm[26 * rate : 42 * rate] *= 4
        self.write_wav(pcm, rate)
        with self.path.open("r+b") as wav:
            wav.truncate(self.path.stat().st_size - 20 * rate * 4 - 1)
        with patch.object(np, "convolve", wraps=np.convolve) as smooth:
            self.assertEqual(ads._compute_audio_loudness_outliers(self.path), [(25.0, 43.0)])
        self.assertEqual(len(smooth.call_args.args[0]), 69)

    def test_requires_thirty_complete_seconds(self):
        pcm = np.full((30000, 1), 1000, dtype="<i2")
        pcm[9000:21000] *= 4
        self.write_wav(pcm, 1000)
        self.assertEqual(ads._compute_audio_loudness_outliers(self.path), [(8.0, 22.0)])
        self.write_wav(pcm[:-1], 1000)
        self.assertEqual(ads._compute_audio_loudness_outliers(self.path), [])

    def test_silent_or_unusable_audio(self):
        self.assertEqual(ads._compute_audio_loudness_outliers(None), [])
        self.assertEqual(ads._compute_audio_loudness_outliers(self.path), [])
        # A chunk extending beyond the RIFF boundary can raise RuntimeError in wave.
        self.path.write_bytes(b"RIFF\x0c\0\0\0WAVEJUNK\xff\xff\xff\xff")
        self.assertEqual(ads._compute_audio_loudness_outliers(self.path), [])
        for dtype in ["<i2", "u1"]:
            with self.subTest(dtype=dtype):
                self.write_wav(np.zeros((60000, 1), dtype=dtype), 1000)
                self.assertEqual(ads._compute_audio_loudness_outliers(self.path), [])
