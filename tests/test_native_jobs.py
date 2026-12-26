"""Exercise the local player API without model downloads or real recordings."""

import http.client
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.parse import quote

from pipeline.client import transcribe as submit_recording
from pipeline.native_jobs import Job, NativeJobs, NativeError
from web import serve


class NativePlayer(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.library = Path(tmp.name) / "podcasts"
        self.enterContext(patch.object(serve, "SAMPLES_DIR", self.library))
        self.server = serve.ThreadingHTTPServer(("127.0.0.1", 0), serve.Handler)
        self.addCleanup(self.server.server_close)
        self.server.jobs = self.jobs = NativeJobs(self.library)
        self.port = self.server.server_port
        self.origin = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        self.addCleanup(self.jobs.close)
        self.addCleanup(self.server.shutdown)
        self.meta = json.dumps({"title": "../An épisode", "show": "Show", "notes": ""}, ensure_ascii=False).encode()

    def call(self, method="GET", path="/api/native", body=None, **headers):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request(method, path, body, {
                "Origin": self.origin, "Content-Type": "application/octet-stream",
                "X-Metadata-Bytes": str(len(self.meta)), **headers,
            })
            response = conn.getresponse()
            data = response.read()
            return response.status, json.loads(data) if response.headers.get_content_type() == "application/json" else None
        finally:
            conn.close()

    def test_opt_in_and_origin(self):
        self.server.jobs = None
        self.assertFalse(self.call()[1]["enabled"])
        self.assertEqual(self.call("POST", body=self.meta + b"x")[0], 404)
        self.server.jobs = self.jobs
        self.assertTrue(self.call()[1]["enabled"])
        self.assertEqual(self.call(Host="example.org")[0], 403)
        self.assertEqual(self.call("POST", body=self.meta + b"x", Origin="http://example.org")[0], 403)
        self.assertEqual(self.call("POST", body=self.meta + b"x", **{"Sec-Fetch-Site": "cross-site"})[0], 403)
        self.assertIsNone(self.jobs.status())

    def test_client_api_rejects_wrong_origin_and_invalid_jobs(self):
        self.assertEqual(self.call("POST", "/api/v1/jobs", self.meta + b"x", Origin="https://example.org")[0], 403)
        self.assertEqual(self.call("POST", "/api/v1/jobs", self.meta)[0], 400)
        self.assertEqual(self.call(path="/api/v1/jobs/native-" + "a"*32)[0], 404)
        self.assertIsNone(self.jobs.status())

    def test_client_status_survives_restart_for_completed_jobs(self):
        slug = "native-" + "a"*32
        self.library.mkdir(exist_ok=True)
        (self.library / slug).mkdir()
        (self.library / slug / "episode_meta.json").write_text("{}")
        code, job = self.call(path="/api/v1/jobs/" + slug)
        self.assertEqual((code, job["id"], job["state"]), (200, slug, "complete"))

    def test_bounds_and_interrupted_upload(self):
        for body in (b"", self.meta, b"?" * (len(self.meta) + 1)):
            self.assertEqual(self.call("POST", body=body)[0], 400)
        with patch.object(serve, "MAX_AUDIO", 3):
            self.assertEqual(self.call("POST", body=self.meta + b"1234")[0], 413)
        with self.assertRaises(NativeError):
            self.jobs.start(io.BytesIO(b"short"), 20, {"episode": {"title": "Test"}})
        self.assertEqual(self.jobs.status()["state"], "failed")
        self.assertFalse(list(self.library.parent.glob(".upload-*")))

    def test_model_permission_checked_before_upload(self):
        meta = json.dumps({"title": "Fixture", "show": "", "notes": "", "models": {
            "speech": "deepgram",
        }}).encode()
        status, response = self.call("POST", body=meta + b"audio", **{"X-Metadata-Bytes": str(len(meta))})
        self.assertEqual(status, 400)
        self.assertIn("Confirm", response["error"])
        self.assertIsNone(self.jobs.status())

    def test_episode_edits_are_local_validated_and_separate_from_originals(self):
        slug = "native-" + "b" * 32
        source = self.library / slug
        base = source / "base"
        base.mkdir(parents=True)
        (source / "episode.mp3").write_bytes(b"original audio")
        (source / "episode_meta.json").write_text("{}")
        (base / "context.json").write_bytes(json.dumps({
            "show": {"title": "Demo"}, "episode": {"title": "Fixture", "show_notes": ""},
        }).encode())
        (base / "combined.json").write_text(json.dumps({"turns": [
            {"speaker": 0, "text": "Hello", "words": [{"text": "Hello", "start": 0, "end": 1}]},
        ]}))
        (base / "chapters.json").write_text(json.dumps({"chapters": [], "method": "local-dp", "duration": 12}))
        originals = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
        path = "/api/episodes/" + slug
        chapter = {"startTime": 2, "title": "Break", "is_ad": True}
        edits = {"names": [[0, "Grace Hopper"]], "texts": [[0, "Welcome"]], "chapters": [chapter]}

        def post(body, url=path, **headers):
            return self.call("POST", url + "/edits", json.dumps(body).encode(),
                             **{"Content-Type": "application/json", **headers})[0]

        self.assertEqual(post(edits, Origin="https://example.org"), 403)
        self.assertEqual(post(edits, "/api/episodes/..%2F" + slug), 400)
        self.assertEqual(post(edits), 200)
        for bad in ({"names": [[2, "Nobody"]]}, {"texts": [[-1, "No"]]}, {"chapters": [chapter, chapter]},
                    {"chapters": [dict(chapter, startTime=12)]}, {"chapters": [dict(chapter, is_ad="yes")]}):
            self.assertEqual(post({**edits, **bad}), 400)
        self.assertEqual(self.call(path=path)[1]["edits"], edits)
        action = [["name", 0, "Speaker 0", "Grace Hopper"], ["chapter", 2, None, chapter]]
        for actions, cursor in (([action]*51, 50), ([action], -1), ([action], 2), ([[]], 0),
                                ([[["text", 999, "bad", "index"]]], 0), ([[["chapter", 1, None, chapter]]], 1)):
            self.assertEqual(post(dict(edits, history={"actions": actions, "cursor": cursor})), 400)
        saved = dict(edits, history={"actions": [action], "cursor": 1})
        self.assertEqual(post(saved), 200)
        self.assertEqual(self.call(path=path)[1]["edits"], saved)
        self.assertEqual({p: p.read_bytes() for p in originals}, originals)

    def test_sample_summary_matches_cli_and_native_readiness_without_metadata(self):
        def summary(slug=""):
            code, data = self.call(path="/api/samples?summary=" + quote(slug, safe=""))
            self.assertEqual(code, 200)
            return data

        self.assertEqual(summary(), {"available": False, "ready": False})
        cli = self.library / "show #1 + 50%"
        native = self.library / ("native-" + "a" * 32)
        for episode, duration in [(cli, 120), (native, 60)]:
            (episode / "base").mkdir(parents=True)
            (episode / "base/chapters.json").touch()
            (episode / "episode_meta.json").write_text(json.dumps({"probed_duration_seconds": duration}))
        self.assertFalse(summary(cli.name)["available"])
        for episode in (cli, native):
            (episode / "episode.mp3").touch()
        (native / "base/corrected.json").touch()
        (cli / "base/combined.json").touch()
        self.assertEqual(summary(), {"available": True, "ready": False})
        self.assertFalse(summary(native.name)["ready"])
        self.assertFalse(summary(cli.name)["ready"])
        (native / "base/combined.json").touch()
        (cli / "base/corrected.json").touch()
        with patch.object(Path, "read_text", side_effect=AssertionError("metadata read")):
            self.assertTrue(summary(cli.name)["ready"])
            self.assertTrue(summary(native.name)["ready"])
        listing = self.call(path="/api/samples")[1]
        self.assertEqual([(s["slug"], s["duration"], s["ready"]) for s in listing],
                         [(native.name, 60, True), (cli.name, 120, True)])
        (native / "base/chapters.json").unlink()
        self.assertFalse(summary(native.name)["ready"])
        (cli / "episode.mp3").unlink()
        self.assertEqual(summary(cli.name), {"available": True, "ready": False})

    def test_summary_only_opens_exact_local_directories(self):
        outside = self.library.parent / "outside"
        (outside / "base").mkdir(parents=True)
        for file in ("episode.mp3", "base/corrected.json", "base/chapters.json"):
            (outside / file).touch()
        self.library.mkdir()
        (self.library / "alias").symlink_to(outside, target_is_directory=True)
        self.assertTrue(self.call(path="/api/samples?summary=")[1]["available"])
        for slug in ("../outside", str(outside), ".", "..", "alias", "alias/.", "\0"):
            with self.subTest(slug=slug):
                code, data = self.call(path="/api/samples?summary=" + quote(slug, safe=""))
                self.assertEqual(code, 200)
                self.assertFalse(data["ready"])
        (self.library / "alias").unlink()
        outside.rename(self.library / "Exact")
        self.assertFalse(self.call(path="/api/samples?summary=exact")[1]["ready"])
        self.assertTrue(self.call(path="/api/samples?summary=Exact")[1]["ready"])

    def test_cli_episode_can_save_edits_without_native_processing(self):
        self.server.jobs = None
        base = self.library / "sample" / "base"
        base.mkdir(parents=True)
        (base / "corrected.json").write_text(json.dumps({
            "context": {"show": {"title": "Demo"}, "episode": {"title": "Fixture"}},
            "turns": [{"speaker": 0, "start": 0, "end": 9, "text": "Hello",
                       "words": [{"text": "Hello", "start": 0, "end": 1}]}],
        }))
        (base / "chapters.json").write_text('{"chapters": []}')
        path = "/api/episodes/sample"
        self.assertEqual(self.call(path=path)[1]["duration"], 9)
        edits = {"names": [[0, "Ada Lovelace"]], "texts": [],
                 "chapters": [{"startTime": 4, "title": "Part two", "is_ad": False}]}
        self.assertEqual(self.call("POST", path + "/edits", json.dumps(edits).encode(),
                                   **{"Content-Type": "application/json"})[0], 200)
        self.assertEqual(self.call(path=path)[1]["edits"], edits)

    def test_cli_routes_ad_candidate_to_selected_model(self):
        calls = []

        class Provider(serve.SimpleHTTPRequestHandler):
            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                calls.append((self.path, payload["model"]))
                answer = {"verdict": "not_ad", "ads": [], "explanation": "Fixture"}
                body = json.dumps({"choices": [{"message": {"content": json.dumps(answer)}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        with serve.ThreadingHTTPServer(("127.0.0.1", 0), Provider) as provider:
            threading.Thread(target=provider.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
            self.library.mkdir()
            turn = {"speaker": 0, "start": 0, "end": 28,
                    "text": "This show is sponsored by Example. Use code AUDIO for 20 percent off. Terms apply."}
            (self.library / "combined.json").write_text(json.dumps({"turns": [turn]}))
            env = dict(os.environ, PODCAST_LLM_BASE_URL=f"http://127.0.0.1:{provider.server_port}/v1",
                       PODCAST_LLM_API_KEY="fixture")
            try:
                subprocess.run([sys.executable, "pipeline/run.py", "--out-dir", str(self.library), "--ads",
                                "--ads-adapter", "compatible", "--ads-model", "small-verifier"],
                               env=env, capture_output=True, timeout=30, check=True)
            finally:
                provider.shutdown()
        self.assertEqual(calls, [("/v1/chat/completions", "small-verifier")])
        self.assertEqual(json.loads((self.library / "ads.json").read_text())["llm_errors"], 0)

    def test_single_job_cancel_and_retry(self):
        def wait(job):
            job.cancelled.wait(5)

        with patch.object(Job, "process", wait):
            code, status = self.call("POST", body=self.meta + b"data")
            self.assertEqual(code, 202)
            self.assertEqual(status["title"], "../An épisode")
            self.assertRegex(status["id"], "^native-[a-f0-9]{32}$")
            self.assertEqual(self.call("POST", body=self.meta + b"second")[0], 409)
            self.assertEqual(self.call()[1]["job"]["id"], status["id"])
            for key, expected in (("wrong", 409), (status["id"], 202)):
                self.assertEqual(self.call("POST", "/api/native/cancel", **{"X-Job-Id": key})[0], expected)
            self.jobs.current.thread.join(2)
            self.assertEqual(self.jobs.status()["state"], "cancelled")
        with patch.object(Job, "process", side_effect=NativeError("Check audio.")):
            self.assertEqual(self.call("POST", body=self.meta + b"x")[0], 202)
            self.jobs.current.thread.join(2)
            self.assertEqual(self.jobs.status()["error"], "Check audio.")
        self.assertEqual(self.call(path="/api/samples")[1], [])

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires ffmpeg")
    def test_native_result_uses_numbered_speakers_and_local_chapters(self):
        self.check_result({})

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires ffmpeg")
    def test_native_language_override(self):
        self.check_result({"speech": "nano", "language": "es"})

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires ffmpeg")
    def test_optional_provider_failure_preserves_playable_result(self):
        self.check_result({"correct": {"adapter": "ollama", "model": "unavailable"}, "allowExternal": True})

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires ffmpeg")
    def test_loopback_client_upload_and_result(self):
        self.check_result({"speech":"nano"}, client=True)

    def check_result(self, models, client=False):
        audio = subprocess.check_output(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                                         "sine=frequency=440:duration=2", "-f", "mp3", "-"])
        original = Job.command
        commands = []

        def fixture(job, args, advice):
            if args[0] == "ffmpeg":
                return original(job, args, advice)
            commands.append(args)
            if "--stages" in args and args[args.index("--stages") + 1] == "correct":
                raise NativeError("Test provider unavailable")
            if args[1] == "pipeline/run.py":
                word = {"text": "Hello", "start": 0, "end": 1}
                turn = {"speaker": 0, "start": 0, "end": 1, "text": "Hello", "words": [word]}
                (job.base / "combined.json").write_text(json.dumps({"turns": [turn]}))
            else:
                chapters = [{"title": "Chapter 1", "startTime": 0, "endTime": 2}]
                (job.base / "chapters.json").write_text(json.dumps({
                    "chapters": chapters, "method": "local-dp", "duration": 2,
                }))

        meta = json.dumps({**json.loads(self.meta), "models": models}).encode()
        with patch.object(Job, "command", fixture):
            if client:
                path = self.library.parent / "test.mp3"
                path.write_bytes(audio)
                episode = submit_recording(path, port=self.port, title="Un épisode", models=models)
                self.assertEqual(episode["title"], "Un épisode")
                self.assertEqual(episode["turns"][0]["text"], "Hello")
                self.assertEqual(episode["chapters"][0]["startTime"], 0)
                result = self.jobs.status()
            else:
                code, result = self.call("POST", body=meta + audio, **{"X-Metadata-Bytes": str(len(meta))})
                self.assertEqual(code, 202)
            self.jobs.current.thread.join(10)
        self.assertEqual(self.jobs.status()["state"], "complete")
        self.assertEqual(commands[0][-2:], ["--stages", "transcribe,diarize,combine"])
        language = models.get("language", "auto")
        self.assertEqual(commands[0][commands[0].index("--language") + 1], language)
        self.assertEqual(commands[-1][-3:], ["--method", "local-dp", "--no-titles"])
        slug = result["id"]
        self.assertTrue(self.call(path="/api/samples")[1][0]["ready"])
        data = self.call(path="/api/episodes/" + slug)[1]
        self.assertEqual(data["models"]["language"], language)
        if "correct" in models:
            self.assertEqual(commands[1][-5:], ["--adapter", "ollama", "--model", "unavailable", "--speakers-only"])
            self.assertIn("Speaker identification failed", data["warnings"][0])
        else:
            self.assertEqual(data["warnings"], [])
        self.assertEqual(data["turns"][0]["words"][0]["text"], "Hello")
        self.assertEqual(data["chapters"][0]["title"], "Chapter 1")
        self.assertEqual((self.library / slug / "episode.mp3").read_bytes(), audio)
        self.assertFalse((self.library / slug / "base/audio_16k.wav").exists())
