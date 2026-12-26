"""Local edit saves use current episode limits without retaining the transcript."""

import http.client
import json
import os
from pathlib import Path
import shutil
import socket
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

from web import serve


class EpisodeEdits(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        library = Path(tmp.name) / "library"
        self.enterContext(patch.object(serve, "SAMPLES_DIR", library))
        self.addCleanup(serve._native_edit_limits.cache_clear)
        self.source = library / ("native-" + "a" * 32)
        self.base = self.source / "base"
        self.base.mkdir(parents=True)
        self.saved = self.source / "player-edits.json"
        self.combined = self.base / "combined.json"
        self.corrected = self.base / "corrected.json"
        self.chapters = self.base / "chapters.json"
        (self.source / "episode_meta.json").write_text("{}")
        (self.base / "context.json").write_text(json.dumps({
            "episode": {"title": "Test", "show_notes": ""}, "show": {"title": "Demo"},
        }))
        self.chapters.write_text('{"chapters": [], "method": "local-dp", "duration": 10}')
        self.combined.write_text('{"turns": [{"speaker": 1}]}')
        self.edits = {"names": [[1, "Ada"]], "texts": [[0, "Hello"]], "chapters": [
            {"startTime": 3, "title": "Intro", "is_ad": False},
        ]}
        self.server = serve.ThreadingHTTPServer(("127.0.0.1", 0), serve.Handler)
        self.addCleanup(self.server.server_close)
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        self.addCleanup(self.server.shutdown)

    def read(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=10)
        try:
            conn.request("GET", f"/api/episodes/{self.source.name}")
            response = conn.getresponse()
            self.assertEqual(response.status, 200)
            version = response.getheader("X-Edit-Version")
            self.assertTrue(version)
            return version, json.loads(response.read())
        finally:
            conn.close()

    def post(self, *, dropped=False, slug=None, version=None, include_version=False, **changes):
        body = json.dumps({**self.edits, **changes}).encode()
        port = self.server.server_port
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            conn.request("POST", f"/api/episodes/{slug or self.source.name}/edits", body, {
                "Origin": f"http://127.0.0.1:{port}", "Content-Type": "application/json",
                "Content-Length": str(len(body) + int(dropped)),
                **({"X-Edit-Version": version} if version is not None else {}),
            })
            if dropped:
                conn.sock.shutdown(socket.SHUT_WR)
            response = conn.getresponse()
            response.read()
            if include_version:
                return response.status, response.getheader("X-Edit-Version")
            return response.status
        finally:
            conn.close()

    def test_two_clients_and_external_changes_between_requests(self):
        first, _ = self.read()
        stale, _ = self.read()
        status, fresh = self.post(version=first, include_version=True)
        self.assertEqual(status, 200)
        self.assertTrue(fresh)
        self.assertNotEqual(first, fresh)
        self.assertEqual(self.post(version=stale, texts=[]), 409)
        self.assertEqual(self.read()[0], fresh)
        self.assertEqual(self.post(version=fresh, texts=[]), 200)
        current, data = self.read()
        self.assertEqual(data["edits"]["texts"], [])
        external = dict(data["edits"], names=[[1, "Eve"]])
        self.saved.write_text(json.dumps(external))
        self.assertEqual(self.post(version=current), 409)
        self.assertEqual(json.loads(self.saved.read_text()), external)
        current, _ = self.read()
        self.saved.unlink()
        self.assertEqual(self.post(version=current), 409)
        self.assertFalse(self.saved.exists())

    def test_coarse_clock_does_not_hide_same_size_source_or_edit_rewrites(self):
        original = Path.stat

        def coarse(path, *args, **kwargs):
            info = original(path, *args, **kwargs)
            if path.name not in (self.combined.name, self.saved.name):
                return info
            return SimpleNamespace(st_mode=info.st_mode, st_dev=info.st_dev, st_ino=info.st_ino,
                                   st_size=info.st_size, st_ctime_ns=10**9, st_mtime_ns=10**9)

        with patch.object(Path, "stat", coarse):
            self.assertEqual(self.post(), 200)
            version, _ = self.read()
            self.saved.write_text(json.dumps(dict(self.edits, names=[[1, "Eve"]])))
            self.assertEqual(self.post(version=version), 409)
            version, _ = self.read()
            self.combined.write_text('{"turns": [{"speaker": 2}]}')
            self.assertEqual(self.post(version=version, names=[[2, "New"]]), 409)
            self.assertEqual(self.post(), 400)
            self.assertEqual(self.post(names=[[2, "New"]]), 200)

    def test_failed_rename_leaves_no_draft_and_same_version_can_retry(self):
        self.assertEqual(self.post(), 200)
        version, _ = self.read()
        with patch.object(os, "replace", side_effect=PermissionError):
            self.assertEqual(self.post(version=version, texts=[]), 500)
        self.assertEqual(list(self.source.glob(".player-edits-*")), [])
        self.assertEqual(json.loads(self.saved.read_text()), self.edits)
        self.assertEqual(self.post(version=version, texts=[]), 200)

    @unittest.skipUnless(os.name == "posix", "POSIX directory permissions")
    def test_read_only_library_still_allows_saving_in_writable_episode(self):
        library = self.source.parent
        self.addCleanup(library.chmod, library.stat().st_mode)
        library.chmod(0o555)
        version, _ = self.read()
        self.assertEqual(self.post(version=version), 200)
        self.assertEqual(json.loads(self.saved.read_text()), self.edits)

    @unittest.skipUnless(os.name == "posix", "directory-relative rename")
    def test_directory_swap_after_staging_cleans_up_original_and_preserves_replacement(self):
        version, _ = self.read()
        original = self.source.with_name("original")
        signature = serve._native_signature

        def swap_when_staged(source):
            if list(source.glob(".player-edits-*")):
                source.rename(original)
                source.mkdir()
                self.saved.write_text("external")
            return signature(source)

        with patch.object(serve, "_native_signature", swap_when_staged):
            self.assertEqual(self.post(version=version), 409)
        self.assertEqual(self.saved.read_text(), "external")
        self.assertEqual(list(original.glob(".player-edits-*")), [])

    def test_large_corrected_episode_loads_once_and_validates_every_save(self):
        word = {"text": "Hello", "start": 0, "end": 1}
        turn = {"speaker": 1, "text": " ".join(["Hello"] * 20), "words": [word] * 20}
        self.corrected.write_text(json.dumps({"turns": [turn] * 2500}))
        with patch.object(serve, "native_episode", wraps=serve.native_episode) as load:
            self.assertEqual(self.post(), 200)
            self.assertEqual(self.post(texts=[[2499, "End"]]), 200)
            self.assertEqual(self.post(texts=[[2500, "Outside"]]), 400)
            self.assertEqual(self.post(names=[[2, "Unknown"]]), 400)
            self.assertEqual(self.post(history={"actions": [[["text", 2500, "a", "b"]]], "cursor": 1}), 400)
            self.assertEqual(load.call_count, 1)
        self.assertEqual(json.loads(self.saved.read_text())["texts"], [[2499, "End"]])

    def test_episode_isolation_and_eviction_reload_the_correct_source(self):
        serve._native_edit_limits.cache_clear()
        with patch.object(serve, "native_episode", wraps=serve.native_episode) as load:
            self.assertEqual(self.post(), 200)
            self.assertEqual(self.post(), 200)
            self.assertEqual(load.call_count, 1)
            for i in range(16):
                other = self.source.with_name(f"native-{i:032x}")
                shutil.copytree(self.source, other, ignore=shutil.ignore_patterns("player-edits.json"))
                (other / "base" / "combined.json").write_text('{"turns": [{"speaker": 2}]}')
                self.assertEqual(self.post(slug=other.name), 400)
                self.assertFalse((other / "player-edits.json").exists())
            self.assertEqual(serve._native_edit_limits.cache_info().currsize, 16)
            self.assertEqual(self.post(), 200)
            self.assertEqual(load.call_count, 18)
        self.assertEqual(json.loads(self.saved.read_text()), self.edits)

    def test_overlapping_saves_do_not_let_a_slow_request_overwrite_a_newer_one(self):
        self.assertEqual(self.post(), 200)
        validate = serve._valid_edits
        waiting, resume = threading.Event(), threading.Event()

        def pause_first(edits, *limits):
            if edits["names"] == [[1, "Slow"]]:
                waiting.set()
                resume.wait(8)
            return validate(edits, *limits)

        with patch.object(serve, "_valid_edits", pause_first), ThreadPoolExecutor(1) as pool:
            slow = pool.submit(self.post, names=[[1, "Slow"]])
            try:
                self.assertTrue(waiting.wait(5))
                self.assertEqual(self.post(names=[[1, "New"]]), 200)
            finally:
                resume.set()
            self.assertEqual(slow.result(), 409)
        self.assertEqual(json.loads(self.saved.read_text())["names"], [[1, "New"]])

    def test_external_edit_replacement_wins_even_with_same_size_and_mtime(self):
        self.assertEqual(self.post(), 200)
        validate = serve._valid_edits

        def external_save(*args):
            old = self.saved.stat()
            other = self.source / "edited-elsewhere"
            other.write_text(json.dumps(dict(self.edits, names=[[1, "Eve"]])))
            os.utime(other, ns=(old.st_atime_ns, old.st_mtime_ns))
            other.replace(self.saved)
            return validate(*args)

        with patch.object(serve, "_valid_edits", external_save):
            self.assertEqual(self.post(), 409)
        self.assertEqual(json.loads(self.saved.read_text())["names"], [[1, "Eve"]])

    def test_stalled_upload_cannot_overwrite_first_save(self):
        started = threading.Event()
        signature = serve._native_signature

        def capture(source):
            result = signature(source)
            started.set()
            return result

        port = self.server.server_port
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        self.addCleanup(conn.close)
        body = json.dumps(self.edits).encode()
        with patch.object(serve, "_native_signature", capture):
            conn.request("POST", f"/api/episodes/{self.source.name}/edits", body[:-1], {
                "Origin": f"http://127.0.0.1:{port}", "Content-Type": "application/json",
                "Content-Length": str(len(body)),
            })
            self.assertTrue(started.wait(5))
            self.assertEqual(self.post(texts=[]), 200)
            conn.send(body[-1:])
            with conn.getresponse() as response:
                self.assertEqual(response.status, 409)
        self.assertEqual(json.loads(self.saved.read_text())["texts"], [])

    def test_episode_directory_replacement_during_save_never_receives_old_edits(self):
        self.assertEqual(self.post(), 200)
        validate = serve._valid_edits
        original = self.source.with_name("original")

        def swap_directory(*args):
            self.source.rename(original)
            shutil.copytree(original, self.source, ignore=shutil.ignore_patterns("player-edits.json"))
            self.combined.write_text('{"turns": [{"speaker": 2}]}')
            return validate(*args)

        with patch.object(serve, "_valid_edits", swap_directory):
            self.assertEqual(self.post(texts=[]), 400)
        self.assertFalse(self.saved.exists())
        self.assertEqual(json.loads((original / self.saved.name).read_text()), self.edits)
        self.assertEqual(self.post(), 400)
        self.assertEqual(self.post(names=[[2, "New"]]), 200)

    def test_replacement_with_same_size_and_mtime_and_corrected_fallback(self):
        self.assertEqual(self.post(), 200)
        old = self.combined.stat()
        replacement = self.base / "replacement"
        replacement.write_text('{"turns": [{"speaker": 2}]}')
        os.utime(replacement, ns=(old.st_atime_ns, old.st_mtime_ns))
        replacement.replace(self.combined)
        self.assertEqual(self.post(), 400)
        self.assertEqual(self.post(names=[[2, "Grace"]]), 200)
        self.corrected.write_text('{"turns": [{"speaker": 1, "text": "", "words": []}]}')
        self.assertEqual(self.post(), 200)
        self.corrected.unlink()
        self.assertEqual(self.post(), 400)
        self.chapters.write_text('{"chapters": [], "method": "local-dp", "duration": 3}')
        self.assertEqual(self.post(names=[[2, "Grace"]]), 400)

    def test_failed_hydration_is_never_cached(self):
        self.assertEqual(self.post(), 200)
        for path in (self.base / "ads.json", self.base / "context.json", self.source / "episode_meta.json"):
            with self.subTest(path=path.name):
                original = path.read_text() if path.exists() else "{}"
                path.write_text("{")
                with patch.object(serve, "native_episode", wraps=serve.native_episode) as load:
                    self.assertEqual(self.post(), 400)
                    self.assertEqual(self.post(), 400)
                    self.assertEqual(load.call_count, 2)
                path.write_text(original)
                self.assertEqual(self.post(), 200)

    def test_changes_during_load_or_validation_do_not_overwrite_edits(self):
        load = serve.native_episode

        def replace_during_load(source):
            data = load(source)
            self.combined.write_text('{"turns": [{"speaker": 2}]}')
            return data

        with patch.object(serve, "native_episode", replace_during_load):
            self.assertEqual(self.post(), 400)
        self.assertFalse(self.saved.exists())
        self.assertEqual(self.post(names=[[2, "Grace"]]), 200)
        validate = serve._valid_edits

        def replace_during_validation(*args):
            self.combined.write_text('{"turns": []}')
            return validate(*args)

        with patch.object(serve, "_valid_edits", replace_during_validation):
            self.assertEqual(self.post(names=[[2, "Other"]]), 400)
        self.assertEqual(json.loads(self.saved.read_text())["names"], [[2, "Grace"]])

    def test_transient_correction_cannot_poison_combined_limits(self):
        load = serve.native_episode
        os.utime(self.base, (1, 1))

        def temporary_correction(source):
            self.corrected.write_text('{"turns": [{"speaker": 2, "text": "", "words": []}]}')
            data = load(source)
            self.corrected.unlink()
            return data

        with patch.object(serve, "native_episode", temporary_correction):
            self.assertEqual(self.post(names=[[2, "Grace"]]), 400)
        self.assertEqual(self.post(names=[[2, "Grace"]]), 400)
        self.assertEqual(self.post(), 200)

    def test_dropped_body_and_redirected_slug_preserve_previous_save(self):
        self.assertEqual(self.post(), 200)
        self.assertEqual(self.post(dropped=True, texts=[]), 400)
        self.assertEqual(self.post(slug="..%2F" + self.source.name, texts=[]), 400)
        moved = self.source.rename(self.source.parent.parent / self.source.name)
        self.source.symlink_to(moved)
        self.assertEqual(self.post(texts=[]), 400)
        self.assertEqual(json.loads(self.saved.read_text()), self.edits)
