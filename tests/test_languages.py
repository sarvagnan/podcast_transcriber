from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
import ads
import chapterize
import transcribe
from model_choices import player_models


class Languages(unittest.TestCase):
    def test_code_and_override(self):
        for backend in ("cohere-metal", "cohere-transformers"):
            self.assertEqual(transcribe.speech_language(backend, "pt-BR"), "pt")
            self.assertEqual(transcribe.speech_language(backend, None), "auto")
            with self.assertRaises(SystemExit):
                transcribe.speech_language(backend, "hi")
        self.assertEqual(player_models({"speech": "whisper", "language": "auto"})["language"], "auto")

    def test_ad_cues_and_chapters(self):
        self.assertEqual(chapterize._split_sentences("你好。好吗？很好！"), ["你好。", "好吗？", "很好！"])
        for text in ("Este programa está patrocinado por Atlas.", "本期由星星赞助。", "برعاية أطلس"):
            turns = [dict(speaker=0, start=0, end=22, text=text)]
            self.assertTrue(ads.propose_ad_candidates(ads.segment_sentences(turns), 22, []))


class TranscriptSpacing(unittest.TestCase):
    def test_raw_text_and_timing_survive_the_local_player_and_correction(self):
        from build_player import timed_words
        from transcript_text import restore_text, words_text

        text = "「今日の話は Open AI」です。你好！"
        words = [dict(text=w, start=i, end=i+.8) for i, w in
                 enumerate(["今日", "の", "は", "Open", "AI", "です", "你", "好"])]
        restored = restore_text(words, text)
        self.assertEqual(words_text(restored), text)
        self.assertEqual(words[0]["text"], "今日")
        self.assertEqual([(w["start"], w["end"]) for w in restored], [(w["start"], w["end"]) for w in words])
        turn = dict(speaker=0, start=0, end=30, words=restored, text=text)
        self.assertEqual([s["text"] for s in ads.segment_sentences([turn])], ["「今日の話は Open AI」です。", "你好！"])
        self.assertEqual(words_text(timed_words(turn)), text)
        self.assertEqual([w["start"] for w in timed_words(turn)], list(range(len(words))))
        turn["text"] = "「今日の話は OpenAI」です。您好！"
        edited = timed_words(turn)
        self.assertEqual(words_text(edited), turn["text"])
        self.assertEqual(edited[-1]["start"], 7)

    def test_chapter_boundaries_and_fallbacks(self):
        from transcript_text import restore_text, words_text

        text = "你好。早安！Open AIです。"
        words = [dict(text=w, start=i, end=i+.8) for i, w in enumerate(["你","好","早","安","Open","AI","です"])]
        turn = dict(speaker=0, start=0, end=30, words=restore_text(words, text), text=text)
        beats = chapterize.build_segments([turn], target_words=4)
        self.assertEqual([(b["start"], b["text"]) for b in beats], [(0,"你好。早安！"),(4,"Open AIです。")])
        old = [dict(text="Hello"), dict(text="world")]
        self.assertEqual(words_text(old), "Hello world")
        self.assertEqual(words_text(restore_text(old, "“Hello,”  world!")), "“Hello,”  world!")
        self.assertIs(restore_text(old, "Hello everyone"), old)
        self.assertIs(restore_text(old, None), old)
        self.assertEqual(transcribe._join_chunks(["今日は", "晴れ。"], None), "今日は晴れ。")
        self.assertEqual(transcribe._join_chunks(["Hello", "world!"], None), "Hello world!")
