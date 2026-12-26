"""Preview preparation and cache isolation, without loading speech models."""

import io
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
import diarize
import run
import transcribe


class Preview(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(folder).resolve()
        self.source = self.root / "source.wav"
        self.out = self.root / "out"
        self.full = self.out / "audio_16k.wav"
        self.preview = self.out / "previews" / "1.23456s"
        self.wav = self.preview / "audio_16k.wav"
        self.frames = int(1.23456 * 16000)
        sf.write(self.source, np.random.default_rng(0).normal(0, 0.2, (88200, 2)), 44100)

    def invoke(self, *args, execute):
        argv = ["run.py", "--out-dir", str(self.out), *map(str, args)]
        with patch.object(sys, "argv", argv), patch.object(run, "_run", execute), patch("sys.stdout", io.StringIO()):
            run.main()

    @unittest.skipUnless(shutil.which("ffmpeg"), "requires ffmpeg")
    def test_preview_then_repeat_then_full_and_force(self):
        calls = {}

        def execute(cmd, label, **kwargs):
            calls[label] = cmd
            if label == "audio":
                subprocess.run(cmd, check=True, capture_output=True)
            else:
                Path(cmd[4 if label == "combine" else 3]).write_text("{}")

        stages = ["--transcribe", "--diarize", "--combine", "--correct", "--ads"]
        limited = [*stages, "--limit-seconds", "1.23456"]
        self.invoke(self.source, *limited, execute=execute)
        self.assertFalse(self.full.exists())
        self.assertFalse((self.out / "transcript.json").exists())
        self.assertEqual(sf.info(self.wav).frames, self.frames)
        for stage in ("transcribe", "diarize"):
            self.assertEqual(calls[stage][2], str(self.wav))
        for stage, flag in (("combine", "--retry-audio"), ("correct", "--audio"), ("ads", "--audio")):
            self.assertEqual(calls[stage][calls[stage].index(flag) + 1], str(self.wav))

        self.invoke(*limited, execute=Mock(side_effect=AssertionError("must reuse preview")))
        calls.clear()
        self.invoke(self.source, *stages, execute=execute)
        self.assertEqual(calls["transcribe"][2], str(self.full))
        self.assertEqual(sf.info(self.full).frames, 32000)
        prefix = sf.read(self.full, frames=self.frames, dtype="int16")[0]
        np.testing.assert_array_equal(sf.read(self.wav, dtype="int16")[0], prefix)
        original = self.full.read_bytes(), self.full.stat().st_mtime_ns
        self.invoke(self.source, *limited, "--force", execute=execute)
        self.assertEqual((self.full.read_bytes(), self.full.stat().st_mtime_ns), original)

    def test_cached_wav_only_and_different_limits(self):
        self.out.mkdir()
        sf.write(self.full, np.arange(32000, dtype="int16"), 16000)
        original = self.full.read_bytes()
        for seconds, expected in (("1.23456", self.frames), ("4", 32000)):
            execute = Mock()
            with patch.object(shutil, "which", return_value=None):
                self.invoke("--transcribe", "--limit-seconds", seconds, execute=execute)
            execute.assert_called_once()
            wav = self.out / "previews" / f"{seconds}s" / self.wav.name
            self.assertEqual(execute.call_args.args[0][2], str(wav))
            np.testing.assert_array_equal(sf.read(wav, dtype="int16")[0], np.arange(expected))
        self.assertEqual(self.full.read_bytes(), original)
        self.assertEqual(sf.info(self.wav).frames, self.frames)

    def test_interrupted_decode_never_publishes_partial_wav(self):
        def interrupt(cmd, label, **kwargs):
            self.assertEqual(label, "audio")
            Path(cmd[-1]).write_bytes(b"partial")
            raise KeyboardInterrupt

        args = [self.source, "--transcribe", "--limit-seconds", "1.23456"]
        with patch.object(shutil, "which", return_value="ffmpeg"):
            with self.assertRaises(KeyboardInterrupt):
                self.invoke(*args, execute=interrupt)
            self.assertEqual(list(self.preview.iterdir()), [])
            self.wav.write_bytes(b"previous")
            with self.assertRaises(KeyboardInterrupt):
                self.invoke(*args, "--force", execute=interrupt)
        self.assertEqual(self.wav.read_bytes(), b"previous")
        self.assertFalse(self.full.exists())

    @unittest.skipUnless(shutil.which("ffmpeg"), "requires ffmpeg")
    def test_failed_decode_then_retry(self):
        def execute(cmd, label, **kwargs):
            if label == "audio":
                subprocess.run(cmd, check=True, capture_output=True)

        original = self.source.read_bytes()
        self.source.write_bytes(b"broken")
        args = [self.source, "--transcribe", "--limit-seconds", "1.23456"]
        with self.assertRaises(subprocess.CalledProcessError):
            self.invoke(*args, execute=execute)
        self.assertFalse(self.wav.exists())
        self.source.write_bytes(original)
        self.invoke(*args, execute=execute)
        self.assertEqual(sf.info(self.wav).frames, self.frames)

    def test_invalid_preview_cannot_start_full_run(self):
        for seconds in ("0", "-1", "nan", "inf", "0.000001"):
            with self.subTest(seconds=seconds), patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                self.invoke(self.source, "--transcribe", "--limit-seconds", seconds, execute=Mock())
        self.assertFalse(self.out.exists())

    def test_standalone_read_bounds_and_short_input(self):
        samples = np.arange(32000, dtype="int16")
        sf.write(self.source, samples, 16000)
        source = str(self.source)
        with patch.object(sf, "read", wraps=sf.read) as read:
            for seconds in (None, 2, 3):
                self.assertEqual(transcribe._prepare_wav(source, seconds), (source, 2.0, None))
            read.assert_not_called()
            path, duration, tmp = transcribe._prepare_wav(source, 1.23456)
            self.addCleanup(tmp.unlink)
            read.assert_called_once_with(source, stop=self.frames, dtype="int16")
        self.assertEqual(duration, self.frames / 16000)
        np.testing.assert_array_equal(sf.read(path, dtype="int16")[0], samples[:self.frames])

        args = SimpleNamespace(audio=source, limit_seconds=1.23456, model="test")
        fake = Mock()
        fake.AutoProcessor.from_pretrained.side_effect = RuntimeError("stop before model load")
        with patch.dict(sys.modules, {"torch": Mock(), "transformers": fake}), patch.object(sf, "read", wraps=sf.read) as read:
            with self.assertRaisesRegex(RuntimeError, "stop before model load"):
                diarize.run_transformers_backend(args)
            read.assert_called_once_with(source, stop=self.frames, dtype="float32")

    def test_standalone_interrupted_write_is_cleaned_up(self):
        with patch.object(sf, "write", side_effect=KeyboardInterrupt) as write:
            with self.assertRaises(KeyboardInterrupt):
                transcribe._prepare_wav(str(self.source), 1)
        self.assertFalse(Path(write.call_args.args[0]).exists())
