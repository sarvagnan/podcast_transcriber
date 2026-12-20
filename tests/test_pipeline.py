import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import episode_review
import published_chapters
import rss
import speakers


class Speakers(unittest.TestCase):
    def test_late_exchange_and_signoff_keep_original_turn_numbers(self):
        turns = [
            {"speaker": i % 2, "start": i, "end": i + 1, "text": "Discussion. " * 50}
            for i in range(53)
        ]
        turns[50]["text"] += "Joining us from London is Henry Grant. What's up, Henry?"
        turns[51]["text"] = "Glad to be here."
        turns[52]["text"] += "Carla Müller ist mein Name."
        for short in (False, True):
            prompt = speakers.build_prompt({}, turns, [], short)
            self.assertRegex(prompt, r"\[50\] Speaker 0: .*Henry Grant")
            self.assertIn("[51] Speaker 1: Glad to be here.", prompt)
            self.assertRegex(prompt, r"\[52\] Speaker 0: .*Carla Müller ist mein Name")

    def test_recovered_names_require_matching_episode_and_turns(self):
        turn = {"speaker": 2, "start": 0, "end": 3, "text": "I'm Jamie Ross."}
        saved = {"turns": [turn]}
        checked = {
            "context": {"episode": {"title": "Test"}},
            "turns": [dict(turn, speaker_name="Jamie Ross")],
            "speakers": {"2": {"id": 2, "name": "Jamie Ross"}},
        }
        self.assertEqual(episode_review.recovery_labels(saved, checked, "Test"), {2: "Jamie Ross"})
        self.assertEqual(episode_review.recovery_labels(saved, checked, "Other"), {})
        for edit in ({"speaker": 1}, {"start": 1}, {"end": 4}, {"text": "Changed."}):
            stale = {**checked, "turns": [{**turn, **edit}]}
            self.assertEqual(episode_review.recovery_labels(saved, stale, "Test"), {})
        self.assertEqual(episode_review.recovery_labels(saved, {**checked, "turns": []}, "Test"), {})

    def test_resolution(self):
        for case in json.loads(Path(__file__).with_name("speaker-cases.json").read_text()):
            with self.subTest(case=case["case"]):
                ctx = {
                    "show": case.get("show", {}),
                    "episode": {"title": case.get("title", ""), "show_notes": case["notes"]},
                }
                turns = [{"speaker": sp, "text": t} for sp, t in case["turns"]]
                if case.get("late"):
                    turns = [{"speaker": 0, "text": "Earlier."}] * 50 + turns
                rows = [
                    {
                        "name": name, "id": i, "evidence": i,
                        "role": case["roles"][i] if "roles" in case else (
                            "unknown" if i in case.get("unknown", []) else "guest" if i else "host"
                        ),
                    }
                    for i, name in enumerate(case["proposals"])
                ]
                result = speakers.resolve(rows, speakers.candidates(ctx), turns, ctx)
                self.assertEqual([r["name"] for r in result], case["expected"])

    def test_intro_in_long_turn(self):
        turns = [{"speaker": 0, "start": 0, "end": 60, "text": "This is Weekly. " * 30 + "I'm Alex Lee."}]
        for short in (True, False):
            self.assertIn("I'm Alex Lee", speakers.build_prompt({}, turns, [], short))

    def test_rss(self):
        feed = """<rss xmlns:podcast="https://podcastindex.org/namespace/1.0"
            xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd"><channel>
            <title>Example</title><podcast:person role="co-host">Jo Lee</podcast:person>
            <item><title>Episode</title><itunes:author>Jo Lee and Sam Fox</itunes:author>
            <podcast:person role="guest">José Peña</podcast:person>
            <podcast:person role="producer">Mary Roe</podcast:person>
            <description><![CDATA[<table><tr><td>0:30</td><td>One</td></tr>
            <tr><td>1:30</td><td>Two</td></tr></table>]]></description></item></channel></rss>"""
        with patch.object(rss, "load_rss_bytes", return_value=feed.encode()):
            ctx = rss.parse_rss_context("local")
        self.assertEqual(
            speakers.candidates(ctx),
            [
                {"name": "José Peña", "role": "guest"},
                {"name": "Jo Lee", "role": "host"},
                {"name": "Sam Fox", "role": "host"},
            ],
        )
        self.assertEqual(ctx["episode"]["show_notes"], "0:30 One\n1:30 Two")

    def test_private_feed_title(self):
        ctx = {"show": {"title": "Example — Private to Subscriber Name"}}
        self.assertNotIn("Subscriber", rss.format_context_block(ctx))
        self.assertNotIn("Subscriber", speakers.build_prompt(ctx, [], []))

    def test_repeated_overflow(self):
        turns = [{"speaker": 7, "text": "Hello.", "start": 0, "end": 1}]
        with patch.object(speakers, "run_agent", side_effect=RuntimeError("context overflow")) as run:
            rows, usage = speakers.predict({}, turns, adapter="openai")
        self.assertEqual(run.call_count, 2)
        self.assertEqual(rows[0]["name"], "Speaker 7")
        self.assertIn("speaker_error", usage)

    def test_malformed_speaker_response(self):
        turns = [{"speaker": 2, "text": "Hello.", "start": 0, "end": 1}]
        with patch.object(speakers, "run_agent", side_effect=[([], {}), (None, {})]):
            rows, usage = speakers.predict({}, turns, adapter="openai")
        self.assertEqual(rows[0]["name"], "Speaker 2")
        self.assertIn("speaker_error", usage)

    def test_retry(self):
        turns = [{"speaker": 7, "text": "Hello.", "start": 0, "end": 1}]
        ctx = {"episode": {"show_notes": "x" * 30000}}
        reply = {"speaker_7": {"name": "Speaker 7", "role": "unknown", "evidence": -1}}
        with patch.object(
            speakers, "run_agent", side_effect=[RuntimeError("context overflow"), (reply, {})]
        ) as run:
            rows, _ = speakers.predict(ctx, turns, adapter="openai")
        self.assertEqual(rows[0]["id"], 7)
        first, last = [call.kwargs["user_prompt"] for call in run.call_args_list]
        self.assertLess(len(last), len(first))
        self.assertIn("[0] Speaker 7: Hello", last)
        self.assertEqual(list(speakers.schema([7])["properties"]), ["speaker_7"])

    def test_speakers_only(self):
        import correct

        with tempfile.TemporaryDirectory() as dest:
            source, result = Path(dest) / "input.json", Path(dest) / "output.json"
            turn = {"speaker": 7, "text": "I'm Jo Lee.", "start": 0, "end": 1, "words": []}
            source.write_text(json.dumps({"turns": [turn]}))
            response = {"speaker_7": {"name": "Jo Lee", "role": "host", "evidence": 0}}
            with (
                patch.object(sys, "argv", ["correct", str(source), str(result), "--speakers-only"]),
                patch.object(speakers, "run_agent", return_value=(response, {})) as run,
                patch.object(correct, "run_agent", side_effect=AssertionError("unexpected proofreading")),
            ):
                correct.main()
            run.assert_called_once()
            self.assertEqual(
                json.loads(result.read_text())["turns"][0],
                {**turn, "speaker_id": 7, "speaker_name": "Jo Lee"},
            )


class Chapters(unittest.TestCase):
    def test_notes(self):
        notes = "- [00:07] Intro (https://example.org)\n0:99 Typo\n0:07 Duplicate\n0:02 Earlier\nRecap – 1:01:00.500\n1:10:00 Past end"
        self.assertEqual(
            published_chapters.from_notes(notes, 3700),
            [
                {"startTime": 7, "title": "Intro", "endTime": 3660.5},
                {"startTime": 3660.5, "title": "Recap", "endTime": 3700},
            ],
        )
        self.assertEqual(published_chapters.from_notes("We start at 1:30\n2:30 Just one", 3600), [])

    def test_embedded_wins(self):
        probe = {
            "format": {"duration": "315.4"},
            "chapters": [{"start_time": "57.678", "end_time": "199.032", "tags": {"title": "Original"}}],
        }
        with patch.object(subprocess, "check_output", return_value=json.dumps(probe)):
            source, chapters, duration = published_chapters.published_chapters(
                "test.mp3", "0:00 A\n0:30 B", 300
            )
        self.assertEqual(source, "embedded")
        self.assertEqual(duration, 315.4)
        self.assertEqual(chapters, [{"startTime": 57.678, "endTime": 199.032, "title": "Original"}])

    def test_notes_skip_inference_and_write_outputs(self):
        with tempfile.TemporaryDirectory() as dest:
            data = {"turns": [{"end": 80}], "context": {"episode": {"show_notes": "0:10 A\n1:00 B"}}}
            (Path(dest) / "combined.json").write_text(json.dumps(data))
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "pipeline/run.py"),
                    "--out-dir",
                    dest,
                    "--chapters",
                    "--adapter",
                    "openai",
                    "--base-url",
                    "http://127.0.0.1:1",
                ],
                check=True,
                capture_output=True,
            )
            result = json.loads((Path(dest) / "chapters.json").read_text())
            self.assertEqual(result["method"], "show-notes")
            self.assertEqual(result["adapter"], "none")
            self.assertIn("START=10000", (Path(dest) / "chapters.ffmeta").read_text())
            self.assertIn("**B**", (Path(dest) / "chapters.md").read_text())

    def test_published_chapters_drive_ad_detection_without_llm(self):
        with tempfile.TemporaryDirectory() as dest:
            out = Path(dest)
            turns = [
                {"speaker": 0, "start": 0.0, "end": 95.0, "text": "Intro discussion."},
                {"speaker": 0, "start": 100.0, "end": 215.0, "text": "Sponsored by Zocdoc."},
                {"speaker": 1, "start": 220.0, "end": 495.0, "text": "Editorial talk about Claude and Anthropic."},
                {"speaker": 0, "start": 500.0, "end": 615.0, "text": "Aura Frames code ATP."},
            ]
            (out / "combined.json").write_text(json.dumps({"duration": 620.0, "turns": turns}))
            chapters = {
                "method": "embedded",
                "duration": 620.0,
                "chapters": [
                    {"startTime": 0.0, "endTime": 100.0, "title": "Ad-free intro"},
                    {"startTime": 100.0, "endTime": 220.0, "title": "Sponsor: Zocdoc"},
                    {"startTime": 220.0, "endTime": 500.0, "title": "Apple, apps, and agents"},
                    {"startTime": 500.0, "endTime": 620.0, "title": "Sponsor: Aura Frames (code ATP)"},
                ],
            }
            (out / "chapters.json").write_text(json.dumps(chapters))
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "pipeline/run.py"),
                    "--out-dir",
                    dest,
                    "--ads",
                    "--ads-adapter",
                    "openai",
                    "--base-url",
                    "http://127.0.0.1:1",
                ],
                check=True,
                capture_output=True,
            )
            ads = json.loads((out / "ads.json").read_text())
            self.assertEqual(ads["method"], "published chapters (embedded)")
            self.assertEqual(ads["llm_calls"], 0)
            self.assertEqual(
                [(a["start"], a["end"], a["sponsor"]) for a in ads["ads"]],
                [(100.0, 220.0, "Zocdoc"), (500.0, 620.0, "Aura Frames")],
            )
            tagged_chapters = json.loads((out / "chapters.json").read_text())["chapters"]
            self.assertEqual([bool(c.get("is_ad")) for c in tagged_chapters], [False, True, False, True])
            tagged_turns = json.loads((out / "combined.json").read_text())["turns"]
            self.assertEqual([bool(t.get("is_ad")) for t in tagged_turns], [False, True, False, True])

    def test_published_chapters_without_ad_markers_skip_llm_and_return_zero_ads(self):
        import ads as pipeline_ads

        result = pipeline_ads.detect_ads(
            {"duration": 120.0, "turns": [{"speaker": 0, "start": 0.0, "end": 120.0, "text": "Sponsored by Example."}]},
            chapters_data={
                "method": "show-notes",
                "duration": 120.0,
                "chapters": [
                    {"startTime": 0.0, "endTime": 60.0, "title": "Advertising on the web"},
                    {"startTime": 60.0, "endTime": 120.0, "title": "Sponsoring open source"},
                ],
            },
            adapter="openai",
            base_url="http://127.0.0.1:1",
        )
        self.assertEqual(result["method"], "published chapters (show-notes)")
        self.assertEqual(result["llm_calls"], 0)
        self.assertEqual(result["ads"], [])

    def test_cli_skips_ads_stage_by_default_and_allows_opt_in(self):
        import types
        import run as pipeline_run

        def make_args(**overrides):
            base = {st: None for st in pipeline_run.ALL_STAGES}
            base.update(stages=None, ads_adapter=None, ads_model=None, ads_effort=None, ads_heuristic_only=False)
            base.update(overrides)
            return types.SimpleNamespace(**base)

        self.assertNotIn("ads", pipeline_run.resolve_stages(make_args()))
        self.assertIn("ads", pipeline_run.resolve_stages(make_args(ads_model="gpt-5-mini")))
        self.assertIn("ads", pipeline_run.resolve_stages(make_args(ads_heuristic_only=True)))
        self.assertNotIn("ads", pipeline_run.resolve_stages(make_args(ads=False, ads_model="gpt-5-mini")))
        self.assertEqual(pipeline_run.resolve_stages(make_args(ads=True)), {"ads"})

    def test_rust_ad_classifier_python_wasm_parity_and_dai_masking(self):
        import numpy as np
        import ad_classifier

        dim = 384
        beats = [
            {"start": 0.0, "end": 18.0, "speaker_id": 2, "text": "Listen to Other Show wherever you get your podcasts. New episodes every Tuesday."},
            {"start": 18.0, "end": 36.0, "speaker_id": 2, "text": "Brought to you by Acme Corp. Use promo code SAVE20 for 20 percent off at acme.com/show."},
            {"start": 40.0, "end": 180.0, "speaker_id": 0, "text": "Welcome back to Tech Weekly. Today we are talking about compilers and audio."},
            {"start": 181.0, "end": 360.0, "speaker_id": 1, "text": "Yes, sharing one Rust core across WASM and native avoids subtle drift."},
        ]
        turns = [
            {"speaker": 2, "start": 0.0, "end": 25.0, "text": beats[0]["text"]},
            {"speaker": 2, "start": 26.0, "end": 36.0, "text": beats[1]["text"]},
            {"speaker": 0, "start": 40.0, "end": 180.0, "text": beats[2]["text"]},
            {"speaker": 1, "start": 181.0, "end": 360.0, "text": beats[3]["text"]},
        ]
        emb = np.zeros((len(beats), dim), dtype=np.float32)
        emb[0, 0] = 1.0
        emb[1, 0] = 1.0
        emb[2, 1] = 1.0
        emb[3, 1] = 1.0
        pcm = (0.05 * np.sin(2.0 * np.pi * 440.0 * np.arange(16000 * 60) / 16000.0)).astype(np.float32)

        py_res = ad_classifier.classify_ads_from_beats(
            beats, turns, emb, pcm16k=pcm, duration=360.0, show_title="Tech Weekly", sponsors=[{"name": "Acme Corp"}]
        )
        kept, mcnt, mspk = ad_classifier.mask_dai_turns_for_speaker_id(turns, [{"start": 0.0, "end": 26.0}], 360.0)
        self.assertEqual(mcnt, 2)
        self.assertEqual(mspk, [2])
        self.assertEqual([t["speaker"] for t in kept], [0, 1])

        with tempfile.TemporaryDirectory() as tmp:
            meta_p = Path(tmp) / "meta.json"
            emb_p = Path(tmp) / "emb.f32"
            pcm_p = Path(tmp) / "pcm.f32"
            meta_p.write_text(json.dumps({"beats": beats, "turns": turns, "duration": 360.0, "showTitle": "Tech Weekly", "sponsors": [{"name": "Acme Corp"}]}))
            emb.tofile(emb_p)
            pcm.tofile(pcm_p)
            js_code = (
                "import fs from 'node:fs';"
                "import { classifyAdsFromBeats, maskDaiTurnsForSpeakerId } from './web/ad_classifier.js';"
                f"const meta = JSON.parse(fs.readFileSync({json.dumps(str(meta_p))}, 'utf8'));"
                f"const eb = fs.readFileSync({json.dumps(str(emb_p))});"
                f"const pb = fs.readFileSync({json.dumps(str(pcm_p))});"
                "const emb = new Float32Array(eb.buffer, eb.byteOffset, eb.byteLength / 4);"
                "const pcm = new Float32Array(pb.buffer, pb.byteOffset, pb.byteLength / 4);"
                "const res = await classifyAdsFromBeats({ beats: meta.beats, turns: meta.turns, embeddings: emb, dim: 384, pcm16k: pcm, duration: meta.duration, showTitle: meta.showTitle, sponsors: meta.sponsors });"
                "const mask = await maskDaiTurnsForSpeakerId(meta.turns, [{ start: 0, end: 26 }], meta.duration);"
                "console.log(JSON.stringify({ daiProbs: Array.from(res.daiProbs), allProbs: Array.from(res.allProbs), ads: res.ads, mcnt: mask.maskedTurnCount, mspk: mask.maskedSpeakers }));"
            )
            out = subprocess.check_output(["node", "--input-type=module", "-e", js_code], cwd=ROOT, text=True)
            js_res = json.loads(out)

        self.assertLessEqual(float(np.max(np.abs(py_res["dai_probs"] - np.asarray(js_res["daiProbs"], np.float32)))), 1e-6)
        self.assertLessEqual(float(np.max(np.abs(py_res["all_probs"] - np.asarray(js_res["allProbs"], np.float32)))), 1e-6)
        self.assertEqual(py_res["ads"], js_res["ads"])
        self.assertEqual(mcnt, js_res["mcnt"])
        self.assertEqual(mspk, js_res["mspk"])
