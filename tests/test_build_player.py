"""Standalone audio reuse, with synthetic inputs only."""

import base64
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from pipeline import build_player as player


class InlineAudio(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = root / "run"
        self.base = self.source / "base"
        self.base.mkdir(parents=True)
        self.output = root / "export"
        self.audio = self.source / "episode.mp3"
        self.audio.write_bytes(b"source")
        self.cache = self.base / ".inline-audio"

    def encode(self):
        return player._inline_mp3(self.audio, self.output, ["ffmpeg", "-i", str(self.audio)])

    def mock_encoder(self):
        self.version = b"v1"
        encoder = Mock(return_value=b"encoded")

        def run(command):
            if "-version" in command:
                return self.version
            return encoder(command)

        self.enterContext(patch.object(subprocess, "check_output", side_effect=run))
        return encoder

    def test_content_options_and_encoder_invalidate(self):
        encoder = self.mock_encoder()
        self.assertEqual(self.encode(), self.encode())
        self.assertEqual(encoder.call_count, 1)
        stat = self.audio.stat()
        self.audio.write_bytes(b"change")
        os.utime(self.audio, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        self.encode()
        self.assertEqual(encoder.call_count, 2)
        self.version = b"v2"
        self.encode()
        self.assertEqual(encoder.call_count, 3)
        with patch.object(player, "INLINE_OPTIONS", ["-b:a", "48k"]):
            self.encode()
        self.assertEqual(encoder.call_count, 4)

    def test_truncation_and_corruption_trigger_repair(self):
        encoder = self.mock_encoder()
        self.encode()
        valid = self.cache.read_bytes()
        for damaged in (valid[:10], valid[:-1] + b"x"):
            self.cache.write_bytes(damaged)
            self.assertEqual(self.encode(), b"encoded")
            self.assertEqual(self.cache.read_bytes(), valid)
        self.encode()
        self.assertEqual(encoder.call_count, 3)

    def test_failed_encode_preserves_last_good_entry(self):
        encoder = self.mock_encoder()
        self.encode()
        self.version = b"v2"
        encoder.side_effect = subprocess.CalledProcessError(1, "ffmpeg")
        with self.assertRaises(subprocess.CalledProcessError):
            self.encode()
        self.version = b"v1"
        self.assertEqual(self.encode(), b"encoded")

    def test_input_replaced_during_encoding_is_not_cached(self):
        encoder = self.mock_encoder()

        def replace_input(command):
            self.audio.write_bytes(b"replacement")
            return b"encoded"

        encoder.side_effect = replace_input
        self.encode()
        self.assertFalse(self.cache.exists())

    def test_cache_is_optional(self):
        self.mock_encoder()
        with patch.object(player, "_audio_digest", side_effect=PermissionError):
            self.assertEqual(self.encode(), b"encoded")
        with patch.object(Path, "replace", side_effect=PermissionError):
            self.assertEqual(self.encode(), b"encoded")
        self.output = self.base
        self.assertEqual(self.encode(), b"encoded")
        self.assertEqual(list(self.base.iterdir()), [])

    @unittest.skipUnless(shutil.which("ffmpeg"), "requires FFmpeg")
    def test_rebuild_embeds_identical_stripped_audio_with_fresh_text_and_chapters(self):
        secret = "private-feed.example"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=duration=0.2",
                        "-metadata", f"comment={secret}", str(self.audio)], check=True)
        self.assertIn(secret.encode(), self.audio.read_bytes())
        self.enterContext(patch.object(player, "published_chapters", return_value=(None, [], 0.2)))
        self.enterContext(patch.object(player, "words_text", side_effect=lambda words: words[0]["text"]))
        check = self.enterContext(patch.object(subprocess, "check_output", wraps=subprocess.check_output))
        audio = []
        for i in range(2):
            text = f"edit{i}"
            data = {"context": {"episode": {"title": "Title"}, "show": {"title": "Show"}},
                    "turns": [{"speaker": 0, "start": 0, "end": 0.2, "text": text,
                               "words": [{"text": text, "start": 0}]}]}
            (self.base / "corrected.json").write_text(json.dumps(data))
            (self.base / "chapters.json").write_text(json.dumps({"chapters": [{"title": f"chapter{i}"}]}))
            player.build(self.source, self.output, inline_audio=True)
            html = (self.output / "index.html").read_text()
            self.assertIn(text, html)
            self.assertIn(f"chapter{i}", html)
            self.assertNotIn(str(self.source), html)
            self.assertNotIn(secret, html)
            audio.append(base64.b64decode(re.search(r'data:audio/mpeg;base64,([^"]+)', html)[1], validate=True))
        self.assertTrue(audio[0])
        self.assertNotIn(secret.encode(), audio[0])
        self.assertEqual(audio[0], audio[1])
        self.assertEqual(sum("-vn" in call.args[0] for call in check.call_args_list), 1)
        self.assertEqual(list(self.output.iterdir()), [self.output / "index.html"])
