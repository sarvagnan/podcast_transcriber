import io
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
import combine
import speaker_review as review


class Smoothing(unittest.TestCase):
    def test_protects_whole_strong_interjection(self):
        words = [{"text": w} for w in ["here", "we", "go", "oh", "yes", "again."]]
        for mode, lead, expected in [
            ("confidence", 0.8, [0, 0, 0, 1, 1, 0]),
            ("confidence", 0.79, [0] * 6),
            ("baseline", 0.95, [0] * 6),
            ("none", 0.1, [0, 0, 0, 1, 1, 0]),
        ]:
            with self.subTest(mode=mode, lead=lead):
                ids = [0, 0, 0, 1, 1, 0]
                changed = combine.smooth(words, ids, [1, 1, 1, 0.35, lead, 1], mode)
                self.assertEqual(ids, expected)
                self.assertEqual(changed, 2 if expected == [0] * 6 else 0)

    def test_overlap_and_missing_frames_do_not_get_strong_leads(self):
        words = [{"start": i, "end": i + 1} for i in range(4)]
        probs = np.array([[0.0, 1.0], [0.97, 0.92], [0.0, 0.2]])
        ids, leads, fallback = combine.assign_words(words, probs, 1)
        self.assertEqual(ids, [1, 0, 0, 0])
        self.assertEqual(fallback, 2)
        np.testing.assert_allclose(leads, [1, 0.05, 0, 0], rtol=1e-6)


class Review(unittest.TestCase):
    def test_sampling_and_blind_scoring(self):
        words = [{"start": i * 15} for i in range(50)]
        ids = [i % 2 for i in range(len(words))]
        out = {"baseline": [0] * 50, "confidence": [i % 3 for i in range(50)]}
        args = ("episode", words, ids, [0.01, 0.9] * 25, out, ({1}, {1}))
        picks = review.sample(*args)
        self.assertEqual(picks, review.sample(*args))
        self.assertEqual(list(picks.values()).count("random"), 2)
        self.assertEqual(
            set(picks.values()),
            {
                "random",
                "changed",
                "smoothed",
                "name conflict",
                "duplicate name",
                "transition",
                "low confidence",
            },
        )
        data = {
            "clips": [
                {
                    "id": str(i),
                    "kind": kind,
                    "predictions": {"confidence": "0", "none": "0", "baseline": "1"},
                }
                for i, kind in enumerate(
                    ["changed", "random", "random", "random", "random"]
                )
            ]
        }
        labels = {
            "0": {"voice": "0"},
            "1": {"voice": "1"},
            "2": {"voice": "unsure"},
            "3": {"voice": "other"},
        }
        result = review.score(data, labels)
        self.assertEqual(result["changed"]["confidence"], 1)
        self.assertEqual(result["random"]["scored"], 1)
        self.assertEqual(result["random"]["baseline"], 1)
        self.assertEqual(result["random"]["excluded"], 2)

    def test_saved_files_produce_reusable_clips(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "example/base"
            base.mkdir(parents=True)
            words = [
                {"start": i, "end": i + 1, "text": t}
                for i, t in enumerate(["we", "are", "sure", "yes", "indeed."])
            ]
            review.write(base / "transcript.json", {"words": words})
            review.write(base / "diarization.json", {"frame_seconds": 1})
            np.save(
                base / "diarization_probs.npy",
                np.array([[1, 0], [1, 0], [1, 0], [0, 1], [1, 0]]),
            )
            with wave.open(str(base / "audio_16k.wav"), "wb") as stream:
                stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                stream.writeframes(bytes(5 * 32000))
            episode, samples = review.build_episode(base, [])
            self.assertEqual(episode["stats"]["changed"], 1)
            self.assertEqual(set(episode["voices"]), {"0", "1"})
            self.assertEqual(samples, review.build_episode(base, [])[1])
            with wave.open(
                io.BytesIO(review.audio_bytes(episode["audio"], 1, 3))
            ) as clip:
                self.assertEqual(clip.getnframes(), 32000)
            review.write(base / "combined.json", {"turns": []})
            with self.assertRaisesRegex(ValueError, "baseline differs"):
                review.build_episode(base, [])

    def test_name_flags_are_proposals_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            folders = [Path(tmp) / "one", Path(tmp) / "two"]
            for folder, names in zip(
                folders, [["A", "A", "Unknown"], ["A", "B", "Unknown"]], strict=True
            ):
                folder.mkdir()
                review.write(
                    folder / "ep.json",
                    {
                        "raw": [
                            {"id": i, "name": name, "role": "host"}
                            for i, name in enumerate(names)
                        ]
                    },
                )
            self.assertEqual(review.naming_flags("ep", folders), ({1}, {0, 1}))
