import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pipeline import build_player as player


class StandaloneWords(unittest.TestCase):
    def test_plain_and_corrected_turns_match_native_without_crossing_bridge(self):
        words = [dict(text=s, start=i + 0.1, end=i + 0.9)
                 for i, s in enumerate(["Café", "世界", "🎙️"])]
        turns = [dict(speaker=0, start=0, end=3, words=words, text=text) for text in (
            "Café 世界 🎙️", "Cafe\u0301 世界 🎙️", "世界 🎙️", "Café مرحبا 世界 🎙️!", "",
        )]
        expected = [player.timed_words(t) for t in turns]
        data = dict(context=dict(episode=dict(title="Test"), show=dict(title="Show")), turns=turns)
        with TemporaryDirectory() as root:
            base = Path(root) / "base"
            base.mkdir()
            (base / "corrected.json").write_text(json.dumps(data))
            with patch.object(player, "words_text", side_effect=AssertionError), \
                 patch.object(player, "restore_text", side_effect=AssertionError):
                result = player.episode_data(Path(root), embedded_chapters=[{}])
        self.assertEqual([t["words"] for t in result["turns"]], expected)

    def test_nonstandard_spacing_still_uses_native_restoration(self):
        words = [dict(text="one", start=0, end=1), dict(text="two", start=1, end=2)]
        for text in ("one  two", "one\ttwo", " one\u00a0two "):
            turn = dict(words=words, text=text, end=2)
            with self.subTest(text=text):
                expected = player.timed_words(turn)
                with patch.object(player, "restore_text", wraps=player.restore_text) as restore:
                    self.assertEqual(player.timed_words(turn, from_json=True), expected)
                    restore.assert_called_once()

    def test_custom_or_invalid_records_fall_back_to_the_bridge(self):
        class Word(dict):
            pass

        word = dict(text="好", start=1, end=2)
        for other in (
            Word(word), dict(word, before=""), dict(word, before=None), dict(word, before=42),
            dict(word, extra={"x": 3}), dict(word, text=None), dict(word, text="\ud800"),
            dict(word, start=float("nan")), dict(word, end=float("inf")), dict(word, end=10**308),
            dict(word, start="1"), dict(text="好", start=1, before=""), {}, None,
        ):
            with self.subTest(other=other):
                turn = dict(words=[word, other], text="好 好", end=2)
                with patch.object(player, "words_text", side_effect=RuntimeError("fallback")) as join:
                    with self.assertRaisesRegex(RuntimeError, "fallback"):
                        player.timed_words(turn, from_json=True)
                    join.assert_called_once_with(turn["words"])

    def test_invalid_unicode_still_raises_the_native_encoding_error(self):
        for token, text in (("\ud800", "\ud800"), ("one", "\ud800")):
            turn = dict(words=[dict(text=token, start=0, end=1)], text=text, end=1)
            with self.assertRaises(UnicodeEncodeError):
                player.timed_words(turn, from_json=True)
