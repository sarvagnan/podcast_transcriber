"""Provider selection and transport contracts, without any external requests."""

import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pipeline.adapters import resolve_models, run_agent
from pipeline.model_choices import catalog, player_models
from pipeline.transcribe import run_deepgram


class ModelChoices(unittest.TestCase):
    def test_catalog_and_defaults(self):
        settings = player_models({})
        self.assertEqual(settings["speech"], "cohere")
        self.assertEqual(settings["precision"], "q8")
        self.assertFalse({"correct", "chapters", "ads"} & settings.keys())
        for script in ("run", "batch"):
            output = subprocess.check_output([sys.executable, f"pipeline/{script}.py", "--list-models"], text=True)
            for item in catalog()["speech"]:
                self.assertIn(item["model"], output)
            self.assertIn("compatible", output)

    def test_provider_changes_clear_incompatible_defaults(self):
        options = SimpleNamespace(adapter="codex", model=None, effort=None,
                                  chapter_adapter="ollama", chapter_model=None, chapter_effort=None,
                                  ads_adapter=None, ads_model="small", ads_effort=None)
        self.assertEqual(resolve_models(options), (("codex", "gpt-6.1-terra", "medium"),
                                                   ("ollama", None, None), ("ollama", "small", None)))
        options.adapter = "openai"
        options.model = "a-model"
        options.chapter_adapter = None
        self.assertEqual(resolve_models(options)[1], ("openai", "a-model", None))

    def test_player_checks_permissions_and_rejects_untrusted_config(self):
        with patch.dict(os.environ, {}, clear=True):
            for config in [{"speech": "deepgram"}, {"ads": {"adapter": "codex", "model": "test"}}]:
                with self.assertRaisesRegex(ValueError, "Confirm"):
                    player_models(config)
            with self.assertRaisesRegex(ValueError, "DEEPGRAM_API_KEY"):
                player_models({"speech": "deepgram", "allowExternal": True})
            with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
                player_models({"allowExternal": True, "correct": {"adapter": "openai", "model": "test"}})
            for config in [{"speech": "../weights"}, {"diarization": "unknown"}, {"base_url": "https://example.org"},
                           {"ads": {"adapter": "custom", "model": "test"}},
                           {"correct": {"adapter": "pi", "model": "--help"}},
                           {"chapters": {"adapter": "ollama", "model": "model", "api_key": "secret"}}]:
                with self.assertRaises(ValueError):
                    player_models({**config, "allowExternal": True})

    def test_compatible_provider_uses_only_dedicated_key(self):
        answer = {"choices": [{"message": {"content": '{"ok":true}'}}]}
        with patch.dict(os.environ, {"OPENAI_API_KEY": "other", "PODCAST_LLM_BASE_URL": "http://localhost:8080/v1"},
                        clear=True), patch("urllib.request.urlopen") as send:
            for key in (None, "test-key"):
                if key:
                    os.environ["PODCAST_LLM_API_KEY"] = key
                send.return_value = io.BytesIO(json.dumps(answer).encode())
                data, _ = run_agent("compatible", system_prompt="", user_prompt="fixture", schema={}, model="local")
                self.assertTrue(data["ok"])
                request = send.call_args.args[0]
                self.assertEqual(request.full_url, "http://localhost:8080/v1/chat/completions")
                self.assertEqual(request.get_header("Authorization"), "Bearer test-key" if key else None)
                self.assertEqual(json.loads(request.data)["model"], "local")

    def test_deepgram_streams_wav_and_preserves_word_times(self):
        reply = {"transcript": "Hello!", "words": [
            {"word": "hello", "punctuated_word": "Hello!", "start": 0.12, "end": 0.57}]}
        response = io.BytesIO(json.dumps({"results": {"channels": [{"alternatives": [reply]}]}}).encode())
        response.status = 200
        options = SimpleNamespace(model="nova-3", language="en")
        with tempfile.TemporaryDirectory() as folder, patch("http.client.HTTPSConnection") as connect, \
                patch.dict(os.environ, {"DEEPGRAM_API_KEY": "test-key"}):
            path = Path(folder) / "audio.wav"
            path.write_bytes(b"RIFF")
            conn = connect.return_value
            conn.getresponse.return_value = response
            conn.request.side_effect = lambda *args, **kwargs: self.assertEqual(kwargs["body"].read(), b"RIFF")
            data = run_deepgram(path, 1, options)
            self.assertEqual(connect.call_args.args[0], "api.deepgram.com")
            self.assertIn("model=nova-3", conn.request.call_args.args[1])
            self.assertEqual(conn.request.call_args.kwargs["headers"]["Authorization"], "Token test-key")
            self.assertEqual(data["words"], [{"text": "Hello!", "start": 0.12, "end": 0.57}])
            conn.close.assert_called_once()
