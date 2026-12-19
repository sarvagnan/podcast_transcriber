"""Build a self-contained episode review and optionally serve it with local playback."""

import argparse
import base64
import csv
import gzip
import hashlib
import html
import json
import re
import sys
from collections import defaultdict
from datetime import UTC
from email.utils import parsedate_to_datetime
from http.server import ThreadingHTTPServer
from pathlib import Path

import speakers
from transcript_text import words_text
from published_chapters import published_chapters

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = Path(__file__).with_name("episode_review.html")
sys.path.insert(0, str(ROOT))


def read(path):
    return json.loads(path.read_text())


def clean(value):
    # RSS and enclosure links can contain credentials. Omit all URLs from exports.
    return re.sub(r"(?i)(?:https?|ftp)://\S+", "[link]", str(value or "")).strip()


def turns(rows, names):
    result = []
    for row in rows:
        speaker = int(row["speaker"])
        text = clean(row["text"])
        # Long one-speaker turns need more than one jump target. Keep corrected
        # turns intact if the displayed text no longer matches word timings.
        words = row.get("words", [])
        if len(words) > 75 and text == words_text(words):
            for i in range(0, len(words), 55):
                result.append(
                    [
                        words[i]["start"],
                        speaker,
                        clean(words_text(words[i : i + 55])),
                    ]
                )
        else:
            result.append([row["start"], speaker, text])
    return {
        "names": {str(i): clean(name) for i, name in names.items()},
        "lines": result,
    }


def recovery_labels(saved, named, title):
    """A CPU retry can renumber every voice, even when the words stay the same."""
    if named.get("context", {}).get("episode", {}).get("title") != title:
        return {}
    source = saved["turns"]
    labeled = named.get("turns", [])
    if len(source) != len(labeled) or any(
        original[k] != checked.get(k)
        for original, checked in zip(source, labeled)
        for k in ("speaker", "start", "end", "text")
    ):
        return {}
    ids = {int(t["speaker"]) for t in source if int(t["speaker"]) >= 0}
    labels = named.get("speakers", {})
    if any(labels.get(str(i), {}).get("id") != i for i in ids):
        return {}
    return {i: labels[str(i)]["name"] for i in ids}


def local_runs(root):
    for base in sorted(root.glob("podcasts/*/base")) + [root / "atp720"]:
        if not (base / "corrected.json").is_file():
            continue
        slug = base.parent.name if base.name == "base" else base.name
        data = read(base / "corrected.json")
        ctx = data["context"]
        ep = ctx["episode"]
        audio = base.parent / "episode.mp3"
        duration = read(base / "diarization.json")["audio_seconds"]
        if slug == "atp720":
            audio = base / "audio_16k.wav"
            chapters = read(base / "ground_truth_chapters.json")["chapters"]
            source = "embedded"
        else:
            source, chapters, duration = published_chapters(
                audio, ep.get("show_notes"), duration
            )
        if not chapters:
            chapters = read(base / "chapters.json")["chapters"]
            source = "generated"
        info = {
            "id": slug,
            "show": clean(ctx["show"]["title"]),
            "title": clean(ep["title"]),
            "date": parsedate_to_datetime(ep["pub_date"])
            .astimezone(UTC)
            .isoformat(),
            "duration": round(duration),
            "workflow": "Local",
            "source": source,
        }
        original = turns(
            data["turns"], {i: s["name"] for i, s in data["speakers"].items()}
        )
        detail = {"original": original, "chapters": chapters}
        recovered = root / "voice-lab/recovery-test" / (slug + "-cpu.json")
        if recovered.exists():
            saved = read(recovered)
            report = saved.get("speaker_recovery", {})
            if report.get("status") == "recovered":
                info["recovery"] = report["regions"][0][0]
                checked = recovered.parent / "checked" / (slug + "-cpu-named.json")
                labels = recovery_labels(saved, read(checked), ep["title"]) if checked.exists() else {}
                detail["recovered"] = turns(saved["turns"], {-1: "Unknown speaker", **labels})
                detail["recoveredNamed"] = bool(labels)
        yield info, detail, audio


def browser_runs(root, failures):
    lab = root / "podlist50"
    if not (lab / "episodes.csv").exists():
        return
    metadata = read(lab / "metadata.json") if (lab / "metadata.json").exists() else {}
    inputs = {x["rank"]: x["audio"] for x in read(lab / "input.json")}
    with (lab / "episodes.csv").open() as stream:
        for row in csv.DictReader(stream):
            rank = int(row["rank"])
            name = f"{rank:02}.json"
            if row["status"] != "Ready":
                failures.append(
                    [clean(row["show"]), clean(row["title"]), clean(row["detail"])]
                )
                continue
            path = lab / "with-notes" / name
            data = read(path if path.exists() else lab / "chrome" / name)
            stages = data["bench"]["stages"]
            replay = lab / "replay" / name
            extra = read(replay) if replay.exists() else None
            chapters = (extra or stages["chapters"])["chapters"]
            saved = (extra or stages["speakerId"])["speakers"]
            names = {int(s["id"]): s["name"] for s in saved}
            detail = {"original": turns(data["turns"], names), "chapters": chapters}
            ctx = metadata.get(str(rank), {}).get("ctx")
            if ctx:
                # Older browser runs stored the model's labels without validation.
                resolved = speakers.resolve(saved, speakers.candidates(ctx), data["turns"], ctx)
                checked = {s["id"]: s["name"] for s in resolved}
                if checked != names:
                    detail["checkedNames"] = {str(i): clean(name) for i, name in checked.items()}
            info = {
                "id": f"web-{rank:02}",
                "show": clean(row["show"]),
                "title": clean(row["title"]),
                "date": row["published_utc"],
                "duration": round(float(row["audio_s"])),
                "workflow": "Browser",
                "source": row["source"],
                "test": row["test"],
            }
            yield info, detail, inputs[rank]


def original_conflicts(detail):
    original = detail["original"]
    groups = defaultdict(list)
    for voice in sorted({s for _, s, _ in original["lines"] if s >= 0}):
        name = original["names"].get(str(voice))
        if name:
            groups[speakers.key(name)].append(voice)
    conflicts = []
    for normal, ids in groups.items():
        if len(ids) < 2:
            continue
        assigned = [
            int(i) for i, label in detail.get("checkedNames", {}).items()
            if speakers.key(label) == normal
        ]
        conflicts.append({"name": original["names"][str(ids[0])], "ids": ids, "assigned": assigned})
    return conflicts


def build(root):
    rows, media, payload, failures = [], {}, {}, []
    notes_file = root / "episode-review-notes.json"
    notes = read(notes_file) if notes_file.exists() else {}
    groups = defaultdict(list)
    for info, detail, audio in [*local_runs(root), *browser_runs(root, failures)]:
        key = info["id"]
        if not re.fullmatch(r"[a-z0-9_-]+", key) or key in media:
            raise ValueError(f"Invalid or duplicate episode key: {key!r}")
        groups[audio].append(key)
        media[key] = audio
        detail["chapters"] = [
            [
                c.get("startTime", c.get("start")),
                clean(c["title"]),
                clean(c.get("summary")),
            ]
            for c in detail["chapters"]
        ]
        edition = detail.get("recovered", detail["original"])
        ids = {s for _, s, _ in edition["lines"] if s >= 0}
        labels = detail.get("checkedNames", edition["names"])
        names = {s: labels.get(str(s)) or f"Speaker {s}" for s in ids}
        missing = {s for s, name in names.items() if name == f"Speaker {s}"}
        info.update(
            chapters=len(detail["chapters"]),
            voices=len(names),
            names=sorted(set(names.values()).union(detail["original"]["names"].values())),
            missing=len(missing),
            missingWords=sum(len(t.split()) for _, s, t in edition["lines"] if s in missing),
            rechecked="checkedNames" in detail,
            words=sum(len(t.split()) for _, _, t in edition["lines"]),
        )
        detail["conflicts"] = original_conflicts(detail)
        info["duplicates"] = bool(detail["conflicts"])
        # A saved observation is valid only for the exact transcript and labels reviewed.
        if missing and key in notes:
            note = notes[key]
            version = json.dumps([edition["lines"], labels], sort_keys=True).encode()
            if hashlib.sha256(version).hexdigest() == note["digest"]:
                info["review"] = {"note": clean(note["note"]), "time": note["time"]}
        rows.append(info)
        raw = json.dumps(detail, ensure_ascii=False, separators=(",", ":")).encode()
        payload[key] = base64.b64encode(
            gzip.compress(raw, compresslevel=7, mtime=0)
        ).decode()
    rows.sort(key=lambda r: r["date"], reverse=True)
    for r in rows:
        r["also"] = [k for k in groups[media[r["id"]]] if k != r["id"]]
    # Pick a single run per recording for the missing-name queue.
    seen = set()
    for r in sorted(rows, key=lambda row: (-row["missingWords"], row["id"])):
        audio = media[r["id"]]
        r["reviewMissing"] = bool(r["missing"]) and audio not in seen
        seen.add(audio)

    def js(data):
        return json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace(
            "<", r"\u003c"
        )

    def fallback(row):
        return "<li>" + html.escape(row["show"] + " — " + row["title"]) + "</li>"

    page = (
        TEMPLATE.read_text()
        .replace("__ROWS__", js(rows))
        .replace("__PAYLOAD__", js(payload))
    )
    page = page.replace("__FAILURES__", js(failures)).replace(
        "<!--LIST-->", "".join(map(fallback, rows))
    )
    page = page.replace(
        "<!--COUNT-->", f"{len(groups)} recordings · {len(rows)} completed runs"
    )
    return page, media


def serve(page, media, port):
    from web.serve import Handler

    class Review(Handler):
        def allowed(self):
            return self.headers.get("Host") in (
                f"127.0.0.1:{port}",
                f"localhost:{port}",
            ) and self.headers.get("Sec-Fetch-Site") not in ("cross-site", "same-site")

        def do_HEAD(self):
            self.send_error(405)

        def do_POST(self):
            if not self.allowed() or self.headers.get("X-Review") != "audio":
                return self.send_error(403)
            source = media.get(self.path.removeprefix("/publisher/"))
            if not isinstance(source, str):
                return self.send_error(404)
            return self._podcast(source, audio=True)

        def do_GET(self):
            if not self.allowed():
                return self.send_error(403)
            if self.path == "/":
                body = page.replace(
                    "const local = false", "const local = true"
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            path = media.get(self.path.removeprefix("/audio/"))
            if not isinstance(path, Path) or not path.is_file():
                return self.send_error(404)
            size = path.stat().st_size
            requested = self.headers.get("Range")
            first, last = 0, size - 1
            if requested:
                match = re.fullmatch(r"bytes=(\d+)-(\d*)", requested)
                if not match or int(match[1]) >= size:
                    return self.send_error(416)
                first = int(match[1])
                last = min(last, int(match[2] or last))
                if last < first:
                    return self.send_error(416)
            self.send_response(206 if requested else 200)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header(
                "Content-Type", "audio/wav" if path.suffix == ".wav" else "audio/mpeg"
            )
            if requested:
                self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
            left = last - first + 1
            self.send_header("Content-Length", str(left))
            self.end_headers()
            with path.open("rb") as stream:
                stream.seek(first)
                try:
                    while left and (chunk := stream.read(min(left, 65536))):
                        self.wfile.write(chunk)
                        left -= len(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    pass

    with ThreadingHTTPServer(("127.0.0.1", port), Review) as server:
        print(f"Episode review at http://127.0.0.1:{port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--port", type=int, default=18767)
    args = parser.parse_args()
    page, media = build(args.runs)
    if args.serve:
        serve(page, media, args.port)
    else:
        out = args.runs / "episode-review.html"
        out.write_text(page)
        out.chmod(0o600)
        print(out, len(media), out.stat().st_size)
