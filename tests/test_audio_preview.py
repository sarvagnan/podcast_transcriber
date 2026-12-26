"""Preview preparation and cache isolation, without loading speech models."""

import io
import json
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
import batch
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
            elif label in ("transcribe", "diarize"):
                Path(cmd[3]).write_text(json.dumps({"audio_seconds": sf.info(cmd[2]).duration}))
            else:
                Path(cmd[4 if label == "combine" else 3]).write_text("{}")

        stages = ["--transcribe", "--diarize", "--combine", "--correct", "--ads"]
        limited = [*stages, "--limit-seconds", "1.23456"]
        self.invoke(self.source, *limited, execute=execute)
        self.assertFalse(self.full.exists())
        for name in ("transcript.json", "diarization.json", "combined.json", "corrected.json", "ads.json"):
            self.assertTrue((self.out / name).samefile(self.preview / name))
        self.assertEqual(sf.info(self.wav).frames, self.frames)
        for stage in ("transcribe", "diarize"):
            self.assertEqual(calls[stage][2], str(self.wav))
        for stage, flag in (("combine", "--retry-audio"), ("correct", "--audio"), ("ads", "--audio")):
            self.assertEqual(calls[stage][calls[stage].index(flag) + 1], str(self.wav))

        self.invoke(*limited, execute=Mock(side_effect=AssertionError("must reuse preview")))
        calls.clear()
        self.invoke(self.source, *stages, execute=execute)
        self.assertEqual(calls["transcribe"][2], str(self.full))
        self.assertFalse((self.out / "transcript.json").is_symlink())
        self.assertEqual(sf.info(self.full).frames, 32000)
        prefix = sf.read(self.full, frames=self.frames, dtype="int16")[0]
        np.testing.assert_array_equal(sf.read(self.wav, dtype="int16")[0], prefix)
        original = self.full.read_bytes(), self.full.stat().st_mtime_ns
        (self.out / "transcript.json").write_text('{"audio_seconds":2,"text":"original full transcript"}')
        self.invoke(self.source, *limited, "--force", execute=execute)
        self.assertEqual((self.full.read_bytes(), self.full.stat().st_mtime_ns), original)
        self.assertIn("original full transcript", (self.out / "transcript.json").read_text())
        self.assertEqual(json.loads((self.preview / "transcript.json").read_text())["audio_seconds"], self.frames / 16000)
        self.invoke(*stages, execute=Mock(side_effect=AssertionError("must reuse full results")))

    @unittest.skipUnless(shutil.which("ffmpeg"), "requires ffmpeg")
    def test_mp3_output_samples_at_cut_and_eof(self):
        source = self.root / "source.mp3"
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(self.source), str(source)], check=True)
        wav = self.root / "decoded.wav"
        with patch.object(run, "_run", lambda cmd, *a, **kw: subprocess.run(cmd, check=True, capture_output=True)):
            run._prepare_audio(source, wav, None, to_stderr=False)
            reference, rate = sf.read(wav, dtype="int16")
            self.assertEqual(rate, 16000)
            self.assertEqual(len(reference), 32000)
            for frames in (1, 15999, 16000, 16001, 31999, 32000, 32001):
                with self.subTest(frames=frames):
                    run._prepare_audio(source, wav, frames, to_stderr=False)
                    np.testing.assert_array_equal(sf.read(wav, dtype="int16")[0], reference[:frames])

    def test_old_results_and_user_symlinks_survive(self):
        self.out.mkdir()
        sf.write(self.full, np.zeros(32000), 16000)
        transcript = self.out / "transcript.json"
        transcript.write_text('{"audio_seconds":2,"text":"old"}')
        custom = self.out / "combined.md"
        custom.symlink_to("custom.md")
        self.invoke("--transcribe", execute=Mock(side_effect=AssertionError("cache miss")))

        def execute(cmd, label, **kwargs):
            Path(cmd[3]).write_text('{"text":"preview"}')

        self.invoke("--transcribe", "--limit-seconds", "1", execute=execute)
        self.assertIn("old", transcript.read_text())
        self.assertEqual(custom.readlink(), Path("custom.md"))
        self.assertIn("preview", (self.out / "previews/1s/transcript.json").read_text())

    def test_legacy_short_transcript_is_not_a_full_cache_hit(self):
        self.out.mkdir()
        sf.write(self.full, np.zeros(32000), 16000)
        transcript = self.out / "transcript.json"
        transcript.write_text('{"audio_seconds":1,"text":"old preview"}')
        with self.assertRaisesRegex(SystemExit, "older preview"):
            self.invoke("--transcribe", execute=Mock(side_effect=AssertionError("unexpected paid retry")))
        self.assertIn("old preview", transcript.read_text())

    def test_unknown_or_stale_speech_duration_stops_before_reuse(self):
        self.out.mkdir()
        sf.write(self.full, np.zeros(32000), 16000)
        transcript = self.out / "transcript.json"
        for content in ('{"text":"undated"}', '{"audio_seconds":3}', '{"audio_seconds":NaN}', '{"partial"'):
            transcript.write_text(content)
            with self.subTest(content=content), self.assertRaisesRegex(SystemExit, "--force"):
                self.invoke("--transcribe", "--stdout", execute=Mock(side_effect=AssertionError("unexpected retry")))
            self.assertEqual(transcript.read_text(), content)

    def test_linked_results_never_read_or_overwritten_in_place(self):
        self.out.mkdir()
        sf.write(self.full, np.zeros(32000), 16000)
        other = self.root / "other"
        original = '{"audio_seconds":2,"text":"unrelated"}'
        other.write_text(original)
        for name in ("transcript.json", "corrected.md"):
            link = self.out / name
            link.symlink_to(other)
            for flags in ([], ["--force"]):
                with self.subTest(name=name, flags=flags), self.assertRaisesRegex(SystemExit, "linked output"):
                    self.invoke(self.source, "--transcribe", "--stdout", *flags, execute=Mock(side_effect=AssertionError))
                self.assertEqual(other.read_text(), original)
                self.assertTrue(link.is_symlink())
            link.unlink()

    def test_linked_preview_directory_and_export_conflicts(self):
        self.out.mkdir()
        other = self.root / "other"
        other.mkdir()
        previews = self.out / "previews"
        previews.symlink_to(other, target_is_directory=True)
        args = (self.source, "--transcribe", "--limit-seconds", "1")
        with self.assertRaisesRegex(SystemExit, "linked preview"):
            self.invoke(*args, execute=Mock(side_effect=AssertionError))
        self.assertFalse(list(other.iterdir()))
        previews.unlink()
        transcript = self.out / "transcript.json"
        transcript.write_text('{"text":"full"}')
        for dest in (transcript, self.full, self.source, self.preview / "corrected.md"):
            with self.subTest(dest=dest), self.assertRaisesRegex(SystemExit, "--transcript-out"):
                self.invoke(*args, "--transcript-out", dest, execute=Mock(side_effect=AssertionError))
        self.assertEqual(transcript.read_text(), '{"text":"full"}')

    def test_unrelated_latest_link_is_preserved(self):
        self.preview.mkdir(parents=True)
        latest = self.out / run.PREVIEW_LINK
        latest.symlink_to("2others", target_is_directory=True)
        (self.preview / "combined.md").write_text("preview")
        with patch("sys.stderr", io.StringIO()) as err:
            run._publish_preview(self.out, self.preview)
        self.assertIn(str(self.preview), err.getvalue())
        self.assertEqual(latest.readlink(), Path("2others"))
        self.assertFalse((self.out / "combined.md").is_symlink())

    def test_batch_cannot_detach_active_runner_links_or_reuse_undated_results(self):
        self.out.mkdir()
        sf.write(self.full, np.zeros(32000), 16000)
        transcript = self.out / "transcript.json"
        transcript.symlink_to(run.PREVIEW_LINK / transcript.name)
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps([{"audio": str(self.source), "out_dir": str(self.out)}]))
        argv = ["batch.py", "--manifest", str(manifest), "--transcribe", "--transcribe-backend", "whisper"]
        with patch.object(sys, "argv", argv), patch.object(batch, "_run_subprocess", side_effect=AssertionError):
            with run.ExitStack() as locks:
                run.lock_output(self.out, locks)
                with self.assertRaisesRegex(SystemExit, "Cannot lock"):
                    batch.main()
                self.assertTrue(transcript.is_symlink())
            transcript.unlink()
            transcript.write_text('{"text":"old"}')
            with self.assertRaisesRegex(SystemExit, "audio_seconds"):
                batch.main()

    def test_batch_wav_link_must_match_explicit_source(self):
        self.out.mkdir()
        ready = self.root / "ready.wav"
        sf.write(ready, np.zeros(32000), 16000)
        self.full.symlink_to(ready)
        args = ["--transcribe", "--limit-seconds", "1"]
        with self.assertRaisesRegex(SystemExit, "linked WAV"):
            self.invoke(self.source, *args, execute=Mock(side_effect=AssertionError))
        call = Mock()
        self.invoke(ready, *args, execute=call)
        call.assert_called_once()
        self.assertEqual(sf.info(call.call_args.args[0][2]).frames, 16000)

    @unittest.skipIf(sys.platform == "win32", "requires RLIMIT_NOFILE")
    def test_batch_descriptor_limit_preserves_results_and_allows_retry(self):
        # Lower the limit only in a child. Retry there too, so exiting cannot
        # hide leaked locks. One job has enough inputs to spawn a real viewer.
        self.out.mkdir()
        link = self.out / "transcript.json"
        link.symlink_to(run.PREVIEW_LINK / link.name)
        ready = self.root / "ready"
        ready.mkdir()
        for name in ("transcript", "combined", "corrected", "diarization", "corrected_edits"):
            (ready / f"{name}.json").write_text('{"audio_seconds":2,"words":[],"turns":[]}')
        runner = """
import json, resource, sys
from pathlib import Path
sys.path.insert(0, sys.argv.pop(1))
import batch
root = Path(sys.argv.pop(1))
manifest = root / "jobs.json"
summary = root / "summary.json"
folders = [root / "out", root / "ready"] + [root / str(i) for i in range(100)]
sys.argv = ["batch.py", "--manifest", str(manifest), "--viewer", "--summary-out", str(summary)]
_, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (64, hard))
# 96 locks alone exceed the limit. 60 fit but leave too little for worker pipes.
for count in (96, 60, 4):
    manifest.write_text(json.dumps([{"out_dir": str(p)} for p in folders[:count]]))
    if count == 4:
        batch.main()
        break
    try:
        batch.main()
    except SystemExit as exc:
        assert "file descriptors" in str(exc) and "Split the batch" in str(exc), exc
    else:
        raise AssertionError("batch started without enough descriptors")
    assert (folders[0] / "transcript.json").is_symlink()
    assert not summary.exists() and not (folders[1] / "viewer.html").exists()
"""
        result = subprocess.run([sys.executable, "-c", runner, str(run.PIPELINE_DIR), str(self.root)],
                                text=True, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(link.is_symlink())
        self.assertTrue((ready / "viewer.html").is_file())
        self.assertEqual(json.loads((self.root / "summary.json").read_text())["succeeded"], 4)

    def test_concurrent_cli_preview_and_full_retry_in_both_orders(self):
        # Two real runner processes. Pause a stand-in speech stage between the
        # cache check and its write, precisely where a preview link used to race.
        runner = """
import json, sys, wave
from pathlib import Path
sys.path.insert(0, sys.argv.pop(1))
import run
def speech(cmd, label, **kwargs):
    assert label == 'transcribe'
    with wave.open(cmd[2]) as audio:
        duration = audio.getnframes() / audio.getframerate()
    print('ready', flush=True)
    input()
    Path(cmd[3]).write_text(json.dumps({'audio_seconds':duration, 'text':str(duration)}))
run._run = speech
run.main()
"""
        for preview_first in (True, False):
            folder = self.root / str(preview_first)
            folder.mkdir()
            sf.write(folder / self.full.name, np.zeros(32000), 16000)
            full = [sys.executable, "-c", runner, str(run.PIPELINE_DIR), "--out-dir", str(folder),
                    "--transcribe", "--stdout"]
            preview = [*full, "--limit-seconds", "1"]
            first, second = (preview, full) if preview_first else (full, preview)
            with self.subTest(preview_first=preview_first), subprocess.Popen(
                first, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
            ) as active:
                self.assertEqual(active.stdout.readline().strip(), "ready")
                blocked = subprocess.run(second, input="\n", text=True, capture_output=True, timeout=20)
                _, err = active.communicate("\n", timeout=20)
                self.assertEqual(active.returncode, 0, err)
                self.assertNotEqual(blocked.returncode, 0)
                self.assertIn("Cannot lock", blocked.stderr)
                subprocess.run(second, input="\n", text=True, capture_output=True, check=True, timeout=20)
                for directory, expected in ((folder, 2), (folder / "previews/1s", 1)):
                    path = directory / "transcript.json"
                    self.assertFalse(path.is_symlink())
                    self.assertEqual(json.loads(path.read_text())["audio_seconds"], expected)

    def test_unavailable_symlinks_keep_duration_cache(self):
        self.preview.mkdir(parents=True)
        result = self.preview / "combined.md"
        result.write_text("preview")
        with patch.object(Path, "symlink_to", side_effect=PermissionError), patch("sys.stderr", io.StringIO()) as err:
            run._publish_preview(self.out, self.preview)
        self.assertIn(str(self.preview), err.getvalue())
        self.assertEqual(result.read_text(), "preview")
        self.assertFalse((self.out / "combined.md").exists())

    def test_switching_limits_and_batch_never_follow_preview_links(self):
        self.out.mkdir()
        sf.write(self.full, np.zeros(32000), 16000)

        def execute(cmd, label, **kwargs):
            Path(cmd[3]).write_text(json.dumps({"audio_seconds": sf.info(cmd[2]).duration}))

        self.invoke("--transcribe", "--limit-seconds", "1", execute=execute)
        self.assertTrue((self.out / "transcript.json").is_file())
        self.invoke("--diarize", "--limit-seconds", "1.5", execute=execute)
        self.assertFalse((self.out / "transcript.json").is_symlink())
        self.assertTrue((self.out / "diarization.json").is_file())
        self.invoke("--transcribe", "--limit-seconds", "1", execute=Mock(side_effect=AssertionError("cache miss")))
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps([{"audio": str(self.source), "out_dir": str(self.out)}]))
        argv = ["batch.py", "--manifest", str(manifest), "--transcribe", "--transcribe-backend", "whisper"]
        with patch.object(sys, "argv", argv), patch.object(batch, "_run_subprocess", return_value=0.1) as call:
            batch.main()
        call.assert_called_once()
        self.assertFalse((self.out / "transcript.json").is_symlink())
        self.assertTrue((self.out / "previews/1s/transcript.json").is_file())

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
