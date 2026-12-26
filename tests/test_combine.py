import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
import combine


class CombineText(unittest.TestCase):
    def setUp(self):
        self.words = [
            dict(text=s, start=float(i), end=i + 0.8)
            for i, s in enumerate(["Café", "世界", "🎙️", "مرحبا"])
        ]

    def render(self, words, text):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            transcript = root / "transcript.json"
            diarization = root / "diarization.json"
            out = root / "combined.json"
            transcript.write_text(json.dumps(dict(words=words, text=text)))
            diarization.write_text(json.dumps(dict(frame_seconds=1)))
            np.save(root / "diarization_probs.npy", [[1, 0], [1, 0], [0, 1], [0, 1]])
            argv = [
                "combine", str(transcript), str(diarization), str(out),
                "--smoothing", "none",
            ]
            with patch.object(sys, "argv", argv):
                combine.main()
            return out.read_bytes(), out.with_suffix(".md").read_bytes()

    def test_exact_transcript_matches_native_across_turns(self):
        text = "Café 世界 🎙️ مرحبا"
        with patch.object(combine, "_matches_plain_transcript", return_value=False):
            expected = self.render(self.words, text)
        with (
            patch.object(combine, "restore_text", side_effect=AssertionError),
            patch.object(combine, "words_text", side_effect=AssertionError),
        ):
            actual = self.render(self.words, text)
        self.assertEqual(actual, expected)
        turns = json.loads(actual[0])["turns"]
        self.assertEqual([t["text"] for t in turns], ["Café 世界", "🎙️ مرحبا"])

    def test_spacing_and_punctuation_use_native_restoration_and_join(self):
        joined = self.words.copy()
        joined[1] = dict(joined[1], before="")
        for words, text in (
            (self.words, "“Café,”  世界 🎙️\tمرحبا!"),
            (joined, "Café世界 🎙️ مرحبا"),
        ):
            with (
                self.subTest(text=text),
                patch.object(combine, "restore_text", wraps=combine.restore_text) as restore,
                patch.object(combine, "words_text", wraps=combine.words_text) as join,
            ):
                data, _ = self.render(words, text)
                restore.assert_called_once_with(words, text)
                turns = json.loads(data)["turns"]
                self.assertEqual(join.call_count, len(turns))
                self.assertEqual(" ".join(t["text"] for t in turns), text)

    def test_rejects_unusual_tokens_and_timestamps(self):
        word = self.words[0]
        for token in (
            None, [], {}, dict(text="Café", start=0), dict(text="Café", end=1, before=" "),
            dict(word, before=None), dict(word, extra=True), dict(word, text=42),
            dict(word, start=False), dict(word, end=True), dict(word, start="0"),
            dict(word, start=-1), dict(word, start=1), dict(word, start=float("nan")),
            dict(word, end=float("inf")), dict(word, end=2**53 + 1),
        ):
            with self.subTest(token=token):
                self.assertFalse(combine._matches_plain_transcript([token], "Café"))
        for text in (None, 42, "", "Cafe\u0301", "Café ", "Café!"):
            with self.subTest(text=text):
                self.assertFalse(combine._matches_plain_transcript([word], text))

    def test_lone_surrogate_preserves_bridge_error(self):
        self.words[0]["text"] = "\ud800"
        with (
            patch.object(combine, "restore_text", wraps=combine.restore_text) as restore,
            self.assertRaises(UnicodeEncodeError),
        ):
            self.render(self.words, "\ud800 世界 🎙️ مرحبا")
        restore.assert_called_once()
