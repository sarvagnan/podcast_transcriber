"""Run after building the native podcast_core release library."""
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
import ad_classifier as classifier
import ads
import chapterize
import core_native
import correct


class NativeAdAudio(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "audio.wav"
        self.beats = [
            {"start": start, "end": end, "speaker_id": i % 2, "text": "Sponsored by Example."}
            for i, (start, end) in enumerate([
                (-1, 0.05), (0, 799 / 16000), (0.123, 12.5), (4, 8), (4, 8),
                (3, 6), (7, 6), (8, 8), (12, 14), (16, 20),
            ])
        ]

    def write_wav(self, frames, channels=1, rate=16000, width=2):
        pcm = np.random.default_rng(2).integers(-32768, 32768, frames * channels, dtype=np.int16)
        if frames > 16000 * 12:
            pcm[1968 + 63999:1968 + 64001] = [-32768, 32767]
            pcm[16000 * 11:] = 0
        with wave.open(str(self.path), "wb") as wf:
            wf.setparams((channels, width, rate, 0, "NONE", ""))
            wf.writeframes(pcm.tobytes())

    def classify(self, **kwargs):
        emb = np.random.default_rng(1).normal(scale=0.05, size=(len(self.beats), 384)).astype("f")
        return classifier.classify_ads_from_beats(self.beats, [], emb, duration=20, **kwargs)

    def check_parity(self, stream=True):
        expected = self.classify(pcm16k=classifier.load_wav_16k(self.path))
        with patch.object(classifier, "load_wav_16k", wraps=classifier.load_wav_16k) as load:
            actual = self.classify(wav_path=self.path)
            self.assertEqual(load.call_count, 0 if stream else 1)
        for key in ("dai_probs", "all_probs"):
            self.assertEqual(actual[key].tobytes(), expected[key].tobytes())
        self.assertEqual(actual["dai_spans"], expected["dai_spans"])
        self.assertEqual(actual["ads"], expected["ads"])
        return actual

    def test_bounded_reads_and_exact_outputs(self):
        self.write_wav(16000 * 13 + 3)
        sizes = []
        read = wave.Wave_read.readframes

        def bounded(wf, count):
            sizes.append(count)
            return read(wf, count)

        expected = self.classify(pcm16k=classifier.load_wav_16k(self.path))
        with patch.object(wave.Wave_read, "readframes", bounded):
            actual = self.classify(wav_path=self.path)
        # One end probe and four blocks cover the overlapping and repeated
        # beats, including the unaligned first window and short final block.
        self.assertEqual(sizes, [1, 64000, 64000, 64000, 16003])
        self.assertEqual(len(actual["dai_probs"]), len(self.beats))
        self.assertTrue(actual["ads"])
        self.assertTrue(actual["dai_spans"])
        np.testing.assert_equal(actual, expected)

    def test_overlapping_beats_reuse_blocks_and_evicted_audio_is_reread(self):
        self.write_wav(64000 * 10)
        overlap = [{"start": i / 100, "end": 7 + i / 100} for i in range(20)]
        self.beats = overlap + [{"start": 8, "end": 40}] + overlap
        expected = self.classify(pcm16k=classifier.load_wav_16k(self.path))
        starts = []
        read = wave.Wave_read.readframes

        def record(wf, count):
            if count > 1:
                starts.append(wf.tell())
            return read(wf, count)

        with patch.object(wave.Wave_read, "readframes", record):
            actual = self.classify(wav_path=self.path)
        self.assertEqual(starts, [i * 64000 for i in range(10)] + [0, 64000])
        np.testing.assert_equal(actual, expected)

    def test_short_truncated_and_invalid(self):
        for frames in (0, 1, 799, 800, 64000, 64001):
            with self.subTest(frames=frames):
                self.write_wav(frames)
                self.check_parity()
        self.write_wav(190000)
        raw = self.path.read_bytes()
        self.path.write_bytes(raw[:-100000])
        self.check_parity()
        # An oversized data chunk inside an otherwise complete RIFF container.
        self.path.write_bytes(raw[:40] + (0xffffffff).to_bytes(4, "little") + raw[44:])
        self.check_parity()
        self.path.write_bytes(raw[:-1])
        with self.assertRaises(ValueError):
            self.classify(wav_path=self.path)
        self.path.write_bytes(b"invalid wave file")
        with self.assertRaises(wave.Error):
            self.classify(wav_path=self.path)

    def test_aborted_read_and_bad_request_do_not_poison_next_pass(self):
        self.write_wav(100000)
        read = wave.Wave_read.readframes

        def interrupted(wf, count):
            return read(wf, count) if count == 1 else b""

        with patch.object(wave.Wave_read, "readframes", interrupted), self.assertRaises(EOFError):
            self.classify(wav_path=self.path)
        self.beats.append({"start": float("nan"), "end": 1})
        self.assertEqual(len(self.check_parity()["all_probs"]), 0)
        self.beats.pop()
        self.assertEqual(len(self.check_parity()["all_probs"]), len(self.beats))

    def test_legacy_and_noncanonical_fallback(self):
        self.check_parity(stream=False)  # missing
        self.write_wav(90000)
        with patch.object(core_native, "supports_ad_stream", return_value=False):
            self.check_parity(stream=False)
        for params in ({"channels": 2}, {"rate": 8000}, {"width": 1}):
            self.write_wav(32000, **params)
            self.check_parity(stream=False)

    def test_ads_and_pre_speaker_mask_use_wav(self):
        self.write_wav(16000 * 13)
        data = {"turns": [
            {"start": 0, "end": 10, "speaker": 2, "text": "Sponsored by Example. Use code SAVE20."},
            {"start": 10, "end": 100, "speaker": 0, "text": "Welcome back to the show."},
        ]}
        combined = self.path.with_suffix(".json")
        combined.write_text(json.dumps(data))
        argv = ["correct", str(combined), str(self.path.with_name("out.json")),
                "--speakers-only", "--audio", str(self.path)]

        def embed(beats, **kwargs):
            return np.zeros((len(beats), 384), dtype=np.float32)

        with (
            patch.object(chapterize, "embed_segments_bge", embed),
            patch.object(core_native, "call_ad_stream", wraps=core_native.call_ad_stream) as stream,
            patch.object(correct.speakers, "predict", return_value=([], {"speaker_error": "offline"})),
            patch.object(sys, "argv", argv),
        ):
            result = ads.detect_ads(data, method="classifier", wav_path=self.path)
            self.assertGreater(result["candidate_windows"], 0)
            self.assertEqual(stream.call_count, 1)
            correct.main()
            self.assertEqual(stream.call_count, 2)
        edits = json.loads(self.path.with_name("out_edits.json").read_text())
        self.assertEqual(edits["dai_mask"]["dai_spans"], len(result["dai_spans"]))
