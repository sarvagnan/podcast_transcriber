import json
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
import combine
import speaker_recovery as recovery
import speaker_review
import speakers


class SpeakerRecovery(unittest.TestCase):
    def setUp(self):
        self.words = [{"start": i, "end": i + 1, "text": str(i)} for i in range(13)]
        self.frozen = np.zeros((13, 2))
        self.frozen[:3, 0] = 1
        self.active = np.eye(2)[np.arange(13) % 2]

    def test_only_frozen_speech_triggers(self):
        self.assertEqual(recovery.stalls(self.words, self.frozen, 1), [(3, 13)])
        self.assertEqual(recovery.stalls(self.words[:5], self.frozen, 1), [])
        self.frozen[5, 1] = 0.02
        self.assertEqual(recovery.stalls(self.words, self.frozen, 1), [])

    def test_short_gaps_never_extend_the_timeout(self):
        probs = self.frozen.copy()
        probs[0] = 0
        probs[6:] = [0, 1]
        ids, leads, count = combine.assign_words(self.words, probs, 1)
        self.assertEqual(ids, [-1, 0, 0, 0, 0, -1] + [1] * 7)
        self.assertEqual(count, 4)
        for mode in combine.SMOOTHING:
            out = ids.copy()
            combine.smooth(self.words, out, leads, mode)
            self.assertEqual(out[0], -1)
            self.assertEqual(out[5], -1)

    def test_unknown_never_gets_a_name(self):
        turns = [{"speaker": -1, "text": "I'm Jo Lee.", "start": 0, "end": 1}]
        self.assertEqual(speakers.predict({}, turns), ([], {}))
        self.assertNotIn("Speaker -1", speakers.build_prompt({}, turns, []))
        self.assertEqual(
            speakers.resolve(
                [{"id": -1, "name": "Jo Lee", "role": "host"}], [], turns, {}
            ),
            [],
        )

    def combine_episode(self, folder, scores, retry_scores):
        transcript = folder / "transcript.json"
        diar = folder / "diarization.json"
        audio = folder / "audio_16k.wav"
        combined = folder / "combined.json"
        transcript.write_text(json.dumps({"words": self.words}))
        diar.write_text(json.dumps({"frame_seconds": 1}))
        np.save(folder / "diarization_probs.npy", scores)
        with wave.open(str(audio), "wb") as f:
            f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            f.writeframes(bytes(13 * 32000))

        def run(cmd, check):
            self.assertTrue(check)
            self.assertIn("cpu", cmd)
            self.assertEqual(cmd[2], str(audio))
            if retry_scores is None:
                raise subprocess.CalledProcessError(1, cmd)
            path = Path(cmd[3])
            path.write_text(diar.read_text())
            np.save(path.with_name("retry_probs.npy"), retry_scores)

        argv = [
            "combine",
            str(transcript),
            str(diar),
            str(combined),
            "--retry-audio",
            str(audio),
            "--retry-backend",
            "metal",
        ]
        with (
            patch.object(sys, "argv", argv),
            patch.object(recovery.subprocess, "run", side_effect=run) as backend,
        ):
            combine.main()
        np.testing.assert_array_equal(np.load(folder / "diarization_probs.npy"), scores)
        result = json.loads(combined.read_text())
        self.assertEqual([w for t in result["turns"] for w in t["words"]], self.words)
        self.assertEqual(result["smoothing"], "confidence")
        speaker_review.build_episode(folder, [])
        return backend.call_count, result

    def test_recovery_uses_complete_fresh_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            calls, result = self.combine_episode(folder, self.frozen, self.active)
            self.assertEqual(calls, 1)
            self.assertEqual(result["speaker_recovery"]["status"], "recovered")
            self.assertEqual(
                [t["speaker"] for t in result["turns"]], [i % 2 for i in range(13)]
            )
            self.assertTrue((folder / "combined_recovered.json").is_file())

    def test_healthy_pass_skips_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls, result = self.combine_episode(Path(tmp), self.active, None)
            self.assertEqual(calls, 0)
            self.assertNotIn("speaker_recovery", result)

    def test_rejected_pass_preserves_words_and_marks_unknown(self):
        for fresh in (
            None,
            self.frozen,
            self.active[:5],
            self.active * np.nan,
            self.active * 0.1,
        ):
            with self.subTest(), tempfile.TemporaryDirectory() as tmp:
                calls, result = self.combine_episode(Path(tmp), self.frozen, fresh)
                self.assertEqual(calls, 1)
                self.assertEqual(result["turns"][1]["speaker_name"], "Unknown speaker")
                self.assertEqual(len(result["turns"][1]["words"]), 10)
                self.assertNotIn("Speaker -1", (Path(tmp) / "combined.md").read_text())
                self.assertFalse((Path(tmp) / "combined_recovered.json").exists())
