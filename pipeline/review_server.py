"""Loopback-only review UI. Expose only sampled audio and blind reference clips."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from speaker_review import ROOT, SPECIAL, audio_bytes, read, score, write

UI = ROOT / "pipeline/review"
STATIC = {
    "/": (UI / "index.html", "text/html; charset=utf-8"),
    "/review.js": (UI / "review.js", "text/javascript"),
    "/review.css": (UI / "review.css", "text/css"),
    "/player.css": (ROOT / "web/player.css", "text/css"),
}
for font in ("space-grotesk", "inter"):
    path = f"/assets/fonts/{font}-latin-wght-normal.woff2"
    STATIC[path] = (ROOT / "web" / path[1:], "font/woff2")


def handler(out):
    data = read(out / "manifest.json")
    clips = {c["id"]: c for c in data["clips"]}
    path = out / "labels.json"
    labels = read(path) if path.exists() else {}
    lock = threading.Lock()
    blind = [
        {k: v for k, v in c.items() if k not in ("lead", "predictions")}
        for c in clips.values()
    ]
    voices = {
        slug: {k: v["weak"] for k, v in ep["voices"].items()}
        for slug, ep in data["episodes"].items()
    }

    class Handler(BaseHTTPRequestHandler):
        def valid_host(self):
            return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

        def send(self, payload, mime="application/json", status=200):
            if not isinstance(payload, bytes):
                payload = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; frame-ancestors 'none'; base-uri 'none'",
            )
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if not self.valid_host():
                return self.send_error(403)
            key = urlsplit(self.path).path
            if key in STATIC:
                file, mime = STATIC[key]
                return self.send(file.read_bytes(), mime)
            if key == "/data":
                with lock:
                    return self.send(
                        {
                            "clips": blind,
                            "voices": voices,
                            "labels": {i: labels[i] for i in clips if i in labels},
                            "scores": score(data, labels),
                        }
                    )
            if key.startswith("/audio/"):
                cid, _, ref = key[7:].partition("/")
                if cid in clips:
                    clip = clips[cid]
                    episode = data["episodes"][clip["episode"]]
                    segment = episode["voices"].get(ref) if ref else clip
                    if segment:
                        return self.send(
                            audio_bytes(
                                episode["audio"], segment["start"], segment["end"]
                            ),
                            "audio/wav",
                        )
            return self.send_error(404)

        def do_POST(self):
            if (
                not self.valid_host()
                or self.headers.get("Origin") != "http://" + self.headers["Host"]
            ):
                return self.send_error(403)
            if self.path != "/label":
                return self.send_error(404)
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if (
                    not 0 < size <= 4096
                    or self.headers.get_content_type() != "application/json"
                ):
                    raise ValueError
                value = json.loads(self.rfile.read(size))
                clip = clips[value["id"]]
                voice = value["voice"]
                name = value.get("name", "").strip()
                if voice not in SPECIAL and voice not in voices[clip["episode"]]:
                    raise ValueError
                if len(name) > 100 or not isinstance(voice, str):
                    raise ValueError
            except (ValueError, KeyError, TypeError, AttributeError):
                return self.send_error(400)
            label = {k: clip[k] for k in ("episode", "index", "target", "word")}
            label.update(voice=voice, name=name, reviewer="human")
            with lock:
                updated = {**labels, clip["id"]: label}
                write(path, updated)
                labels.update(updated)
                return self.send({"label": label, "scores": score(data, labels)})

    return Handler


def serve(out, port):
    with ThreadingHTTPServer(("127.0.0.1", port), handler(out)) as server:
        print(f"Review clips at http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
