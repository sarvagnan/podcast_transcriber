"""Local static dev server for the browser WebGPU podcast pipeline.

Serves:
  /                       -> web/
  /models/cohere-nano/    -> local HF cache of rjwittams/cohere-transcribe-2-nano-onnx-q4
  /models/nemotron-diar/  -> local HF cache of NealCaren/Nemotron-3-Diarization-ONNX
  /samples/               -> runs/podcasts/

Sets COOP/COEP headers (credentialless) so SharedArrayBuffer + multithreaded WASM work
alongside CDN/HuggingFace fetches.
"""

import argparse
import json
import mimetypes
import os
import posixpath
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

REPO_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = REPO_ROOT / "web"
SAMPLES_DIR = REPO_ROOT / "runs" / "podcasts"


def find_hf_snapshot(repo_folder: str) -> Path | None:
    hub = Path.home() / ".cache" / "huggingface" / "hub" / repo_folder / "snapshots"
    if not hub.is_dir():
        return None
    snaps = sorted(hub.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
    return snaps[0] if snaps else None


MOUNTS = {
    "/models/cohere-nano": find_hf_snapshot("models--rjwittams--cohere-transcribe-2-nano-onnx-q4"),
    "/models/nemotron-diar": find_hf_snapshot("models--NealCaren--Nemotron-3-Diarization-ONNX"),
    "/samples": SAMPLES_DIR,
}

mimetypes.add_type("application/javascript", ".mjs")
mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("application/octet-stream", ".onnx")
mimetypes.add_type("application/octet-stream", ".data")
mimetypes.add_type("application/octet-stream", ".bin")


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "credentialless")
        self.send_header("Cross-Origin-Resource-Policy", "cross-origin")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def do_GET(self):
        clean = unquote(self.path.split("?", 1)[0].split("#", 1)[0])
        if clean == "/api/samples":
            samples = []
            if SAMPLES_DIR.is_dir():
                for d in sorted(SAMPLES_DIR.iterdir()):
                    if not d.is_dir() or not (d / "episode.mp3").is_file():
                        continue
                    meta_path = d / "episode_meta.json"
                    label = d.name
                    dur = 0.0
                    if meta_path.is_file():
                        try:
                            meta = json.loads(meta_path.read_text())
                            dur = float(meta.get("probed_duration_seconds") or 0.0)
                            m, s = divmod(int(dur), 60)
                            h, m = divmod(m, 60)
                            dur_str = f"{h}h {m:02d}m" if h else f"{m}m {s:02d}s"
                            title = meta.get("show_title") or d.name
                            label = f"{title} ({dur_str})" if dur > 0 else title
                        except Exception:
                            pass
                    samples.append({"slug": d.name, "label": label, "duration": dur})
                samples.sort(key=lambda x: x["duration"])
            body = json.dumps(samples).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    def translate_path(self, path: str) -> str:
        clean = unquote(path.split("?", 1)[0].split("#", 1)[0])
        norm = posixpath.normpath(clean)
        for prefix, target in MOUNTS.items():
            if target is not None and (norm == prefix or norm.startswith(prefix + "/")):
                rel = norm[len(prefix):].lstrip("/")
                return str(target / rel)
        rel = norm.lstrip("/")
        return str(WEB_DIR / (rel or "index.html"))

    def log_message(self, fmt, *args):
        print(f"[web] {self.address_string()} {fmt % args}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    for k, v in MOUNTS.items():
        print(f"mount {k:24s} -> {v}", flush=True)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Serving browser prototype at http://127.0.0.1:{args.port}/", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
