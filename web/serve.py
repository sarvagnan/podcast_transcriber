"""Loopback player server with optional native processing.

Serves:
  /                       -> web/
  /models/cohere-nano/    -> local HF cache of rjwittams/cohere-transcribe-2-nano-onnx-q4
  /models/nemotron-diar/  -> local HF cache of NealCaren/Nemotron-3-Diarization-ONNX
  /samples/               -> runs/podcasts/
  /api/native             -> player job controls (with --native)
  /api/v1/jobs            -> local client submission and status (with --native)

Sets COOP/COEP headers (credentialless) so SharedArrayBuffer + multithreaded WASM work
alongside Hugging Face model downloads.
"""

import argparse
import hashlib
import http.client
import ipaddress
import json
import mimetypes
import os
import posixpath
import re
import secrets
import socket
import sys
import tempfile
import urllib.parse
import ssl
import zlib
from contextlib import ExitStack, contextmanager, suppress
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from functools import lru_cache
from stat import S_ISREG
from threading import Lock
from urllib.parse import parse_qs, unquote, urlsplit
from xml.parsers import expat

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from pipeline.build_player import episode_data
from pipeline.model_choices import catalog
from pipeline.native_jobs import NativeError, NativeJobs, native_episode, native_episode_files, read_context

WEB_DIR = REPO_ROOT / "web"
SAMPLES_DIR = REPO_ROOT / "runs" / "podcasts"
NATIVE_ID = re.compile(r"native-[0-9a-f]{32}")
_EDIT_COMMIT_LOCK = Lock()


class EditConflict(Exception):
    pass


class EpisodeChanged(ValueError):
    pass


def sample_ready(directory):
    transcript = "combined.json" if NATIVE_ID.fullmatch(directory.name) else "corrected.json"
    return all((directory / "base" / file).is_file() for file in (transcript, "chapters.json"))


def sample_summary(slug):
    available = ready = False
    if SAMPLES_DIR.is_dir():
        # Match actual entry names, never build a filesystem path from the query.
        with os.scandir(SAMPLES_DIR) as entries:
            for entry in entries:
                if available and entry.name != slug:
                    continue
                directory = Path(entry.path)
                if not directory.is_dir() or not (directory / "episode.mp3").is_file():
                    continue
                available = True
                if not slug or entry.name == slug:
                    # Linked audio folders are listed, but saved_episode rejects aliases.
                    ready = bool(slug) and not entry.is_symlink() and sample_ready(directory)
                    break
    return {"available": available, "ready": ready}


def episode_source(slug):
    source = (SAMPLES_DIR / slug).resolve()
    if not slug or source.parent != SAMPLES_DIR.resolve() or source.name != slug:
        raise ValueError("Unknown episode")
    return source


def saved_episode(slug):
    source = episode_source(slug)
    if NATIVE_ID.fullmatch(slug):
        data = native_episode(source)
    else:
        data = episode_data(source)
        ads = source / "base" / "ads.json"
        if ads.is_file():
            data["adReport"] = json.loads(ads.read_text())
    return source, data


def _edit_limits(data):
    turns = data["turns"]
    return frozenset(t["speaker"] for t in turns), range(len(turns)), data["duration"]


def _file_signature(path, *, follow_symlinks=True):
    try:
        stat = path.stat(follow_symlinks=follow_symlinks)
    except FileNotFoundError:
        return None
    # Windows ctime can mean creation time. Coarse change clocks can miss
    # same-size rewrites. Always fingerprint edits for the client's version.
    digest = None
    if S_ISREG(stat.st_mode) and (not follow_symlinks or os.name == "nt" or stat.st_ctime_ns % 1000 == 0):
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").digest()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, digest


def _edit_version(slug, signature, digest):
    # Derive the response from the exact bytes read or written, never a later
    # reread that could silently adopt a concurrent writer's changes.
    return hashlib.sha256(repr((slug, signature, digest)).encode()).hexdigest()


def _native_signature(source):
    # Saving player-edits.json changes the source directory times, but not its identity.
    directory = source.stat()
    # Include base itself in case a correction appears and disappears during a load.
    inputs = (source / "base", *native_episode_files(source).values())
    return directory.st_dev, directory.st_ino, tuple(map(_file_signature, inputs))


@lru_cache(maxsize=16)
def _native_edit_limits(source, signature):
    limits = _edit_limits(native_episode(source))
    if signature != _native_signature(source):
        raise EpisodeChanged()
    return limits


def _commit_native_edits(source, signature, previous, raw):
    # Pin the episode directory on POSIX. Both names stay on the same volume
    # and cleanup still works if another process renames the directory.
    directory = None
    root = source
    if os.name == "posix":
        directory = os.open(source, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        root = Path(".")
    try:
        if directory is not None:
            info = os.fstat(directory)
            if (info.st_dev, info.st_ino) != signature[:2]:
                raise EpisodeChanged()
        pending = root / (".player-edits-" + secrets.token_hex(16))
        fd = os.open(pending, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=directory)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(raw)
            with _EDIT_COMMIT_LOCK:
                if episode_source(source.name) != source or _native_signature(source) != signature:
                    raise EpisodeChanged()
                if _file_signature(source / "player-edits.json", follow_symlinks=False) != previous:
                    raise EditConflict()
                os.replace(pending, root / "player-edits.json", src_dir_fd=directory, dst_dir_fd=directory)
        except BaseException:
            os.unlink(pending, dir_fd=directory)
            raise
    finally:
        if directory is not None:
            os.close(directory)


def valid_edits(edits, data):
    return _valid_edits(edits, *_edit_limits(data))


def _valid_edits(edits, speakers, turn_ids, duration):
    if not isinstance(edits, dict) or edits.keys() - {"history"} != {"names", "texts", "chapters"}:
        return False
    for key, ids in (("names", speakers), ("texts", turn_ids)):
        if not isinstance(edits[key], list) or len(edits[key]) > len(ids):
            return False
        for pair in edits[key]:
            if not isinstance(pair, list) or len(pair) != 2:
                return False
            index, text = pair
            if type(index) is not int or index not in ids or not isinstance(text, str) or not text.strip():
                return False
    if not isinstance(edits["chapters"], list):
        return False

    def valid_chapter(ch):
        return (isinstance(ch, dict) and ch.keys() == {"startTime", "title", "is_ad"}
                and type(ch["startTime"]) in (int, float) and 0 <= ch["startTime"] < duration
                and isinstance(ch["title"], str) and ch["title"].strip() and type(ch["is_ad"]) is bool)

    previous = -1
    for ch in edits["chapters"]:
        if not valid_chapter(ch) or ch["startTime"] <= previous:
            return False
        previous = ch["startTime"]
    if "history" not in edits:
        return True
    history = edits["history"]
    if not isinstance(history, dict) or history.keys() != {"actions", "cursor"}:
        return False
    actions, cursor = history["actions"], history["cursor"]
    if not isinstance(actions, list) or type(cursor) is not int or not 0 <= cursor <= len(actions) <= 50:
        return False
    for action in actions:
        if not isinstance(action, list) or not action:
            return False
        for change in action:
            if not isinstance(change, list) or len(change) != 4:
                return False
            kind, key, before, after = change
            if kind == "chapter":
                if type(key) not in (int, float) or (before is None and after is None):
                    return False
                for ch in (before, after):
                    if ch is not None and (not valid_chapter(ch) or ch["startTime"] != key):
                        return False
            else:
                if kind not in ("name", "text") or type(key) is not int:
                    return False
                if key not in (speakers if kind == "name" else turn_ids):
                    return False
                if not all(isinstance(v, str) and v.strip() for v in (before, after)):
                    return False
    return True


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


MAX_GZIP_MEMBERS = 1024
MAX_FEED = 64 * 1024 * 1024
MAX_AUDIO = 512 * 1024 * 1024


class PodcastError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


@contextmanager
def _connect(url, *, audio):
    """Resolve once per hop and connect only to a checked public address."""
    parsed = urlsplit(url)
    host = parsed.hostname
    if not host or parsed.scheme not in ("https", "http") or parsed.username is not None:
        raise PodcastError(400, "Enter an HTTP or HTTPS podcast URL.")
    if parsed.port not in (None, 80, 443):
        raise PodcastError(400, "Only standard HTTP and HTTPS ports are supported.")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    for *_, addr in addresses:
        ip = ipaddress.ip_address(addr[0])
        if not ip.is_global or ip.is_multicast:
            raise PodcastError(403, "Only public podcast hosts are supported.")

    # Keep the original host for the HTTP Host header and TLS verification.
    cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = cls(host, port, timeout=30)
    for *_, addr in addresses:
        try:
            conn.sock = socket.create_connection((addr[0], port), timeout=30)
            break
        except OSError:
            continue
    if not conn.sock:
        raise PodcastError(502, "Could not reach the podcast host.")
    try:
        if parsed.scheme == "https":
            conn.sock = ssl.create_default_context().wrap_socket(conn.sock, server_hostname=host)
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query
        conn.request("GET", urllib.parse.quote(path, safe="/?%&=+;:@!$'()*,~-[]"), headers={
            "User-Agent": "PodcastTranscriber/1.0",
            "Accept-Encoding": "identity" if audio else "gzip",
        })
        with conn.getresponse() as response:
            yield response
    finally:
        conn.close()


@contextmanager
def _fetch(url, *, audio):
    for _ in range(9):
        with _connect(url, audio=audio) as response:
            if response.status == 200:
                yield response, url
                return
            if response.status in (301, 302, 303, 307, 308) and response.getheader("Location"):
                url = urllib.parse.urljoin(url, response.getheader("Location"))
            else:
                raise PodcastError(502, f"Podcast host returned HTTP {response.status}.")
    raise PodcastError(502, "Too many redirects from the podcast host.")


def _wire_chunks(response, limit, too_large):
    """Bound even unknown-length responses and detect premature sized reads."""
    while data := response.read(min(65536, limit + 1)):
        limit -= len(data)
        if limit < 0:
            raise PodcastError(413, too_large)
        yield data
    # HTTPResponse.read(size) can silently return EOF before Content-Length.
    if response.length:
        raise EOFError("Incomplete podcast response")


def _gzip_chunks(chunks):
    """Validate each gzip header and trailer in zlib, limiting output per call."""
    decoder = None
    members = 0
    remaining = MAX_FEED
    pending = bytearray()
    for data in chunks:
        while data:
            if decoder is None:
                if members:
                    # Skip gzip padding in blocks rather than reading a byte at a time.
                    data = data.lstrip(b"\0")
                    if not data:
                        break
                members += 1
                if members > MAX_GZIP_MEMBERS:
                    raise PodcastError(502, "Too many gzip members in feed.")
                decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
            # Probe at most one decoded byte past the limit, even for a very
            # compressible member or one starting exactly at the limit.
            pending.extend(decoder.decompress(data, min(65536, remaining + 1) - len(pending)))
            if len(pending) > remaining:
                raise PodcastError(413, "Feed exceeds 64 MiB.")
            if decoder.eof:
                data = decoder.unused_data
                decoder = None
            else:
                data = decoder.unconsumed_tail
            # Coalesce small members so RSS sniffing sees the full prefix.
            if len(pending) == 65536:
                remaining -= len(pending)
                yield bytes(pending)
                pending.clear()
    if decoder is not None or not members:
        raise EOFError("Incomplete gzip feed")
    if pending:
        yield bytes(pending)


def _rss_chunks(chunks):
    """Check XML completeness without building a tree or resolving entities."""
    parser = expat.ParserCreate("UTF-8", intern=None)
    depth = 0

    def start(name, attrs):
        nonlocal depth
        if not depth and name.lower() != "rss":
            raise PodcastError(422, "This link did not return RSS. Paste the podcast’s feed URL.")
        depth += 1
        if depth > 256:
            raise PodcastError(422, "Feed XML is too deeply nested.")

    def end(name):
        nonlocal depth
        depth -= 1

    def doctype(name, system, public, internal):
        if internal:
            raise PodcastError(422, "Feed XML contains an unsupported internal DTD.")

    parser.StartElementHandler = start
    parser.EndElementHandler = end
    parser.StartDoctypeDeclHandler = doctype
    size = 0
    try:
        for chunk in chunks:
            parser.Parse(chunk, False)
            size += len(chunk)
            # Bound the unfinished token Expat can retain across reads.
            if size - parser.CurrentByteIndex > 1024 * 1024:
                raise PodcastError(422, "Feed XML token is too large.")
            yield chunk
        # A close-delimited response may end cleanly in the middle of the XML,
        # including exactly at the boundary of a valid gzip member.
        parser.Parse(b"", True)
    except expat.ExpatError as exc:
        raise PodcastError(422, "The podcast feed contains incomplete or invalid XML.") from exc


class Handler(SimpleHTTPRequestHandler):
    def parse_request(self):
        if not super().parse_request():
            return False
        # A public hostname resolving to loopback must not grant access to local runs.
        port = self.server.server_port
        allowed = {f"{name}:{port}" for name in ("127.0.0.1", "localhost")}
        if port == 80:
            allowed.update(("127.0.0.1", "localhost"))
        if self.headers.get("Host") not in allowed:
            self.send_error(403, "Use the local server address.")
            return False
        return True

    def send_header(self, keyword, value):
        # Match the Worker's precompressed runtime response, including on HEAD.
        if (keyword.lower() == "content-type" and value != self.error_content_type
                and urlsplit(self.path).path.endswith(".wasm.gz")):
            super().send_header("Content-Encoding", "gzip")
            value = "application/wasm"
        super().send_header(keyword, value)

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "credentialless")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def _send_json(self, status: int, obj: dict, *, edit_version=None) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        if edit_version is not None:
            self.send_header("X-Edit-Version", edit_version)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _podcast(self, url, *, audio=False):
        started = False
        try:
            with _fetch(url, audio=audio) as (response, final_url), ExitStack() as stack:
                kind = response.headers.get_content_type()
                limit = MAX_AUDIO if audio else MAX_FEED
                too_large = "Audio exceeds 512 MiB." if audio else "Feed exceeds 64 MiB."
                length = response.length
                if length is not None and length > limit:
                    raise PodcastError(413, too_large)
                encoding = response.getheader("Content-Encoding", "identity").strip().lower()
                chunks = _wire_chunks(response, limit, too_large)
                if audio:
                    if encoding != "identity":
                        raise PodcastError(502, "Unsupported audio encoding.")
                else:
                    transfer = response.getheader("Transfer-Encoding")
                    declared = response.getheader("Content-Length")
                    if ((transfer is not None and transfer.lower() != "chunked")
                            or (declared is not None and (not re.fullmatch(r"[0-9]+", declared) or length is None))):
                        raise PodcastError(502, "Invalid feed response framing.")
                    if encoding in ("gzip", "x-gzip"):
                        chunks = _gzip_chunks(chunks)
                    elif encoding != "identity":
                        raise PodcastError(502, "Unsupported feed encoding.")
                    chunks = _rss_chunks(chunks)
                    if self.request_version == "HTTP/1.0":
                        # Legacy clients cannot decode chunks. Validate first so a
                        # failed upstream read never looks like a complete feed.
                        spool = stack.enter_context(tempfile.SpooledTemporaryFile(max_size=65536))
                        for part in chunks:
                            spool.write(part)
                        length = spool.tell()
                        spool.seek(0)
                        chunks = iter(lambda: spool.read(65536), b"")
                    else:
                        # Firefox can accept a short Content-Length body. Require
                        # the final chunk for both identity and gzip responses.
                        length = None
                chunk = next(chunks, b"")
                if audio:
                    if (response.getheader("Content-Type") and kind.startswith("text/")) or kind in ("application/json", "application/xml", "application/rss+xml"):
                        raise PodcastError(422, "The episode link did not return audio.")
                    if not chunk or chunk.lstrip().lower().startswith((b"<!doctype", b"<html", b"<?xml")):
                        raise PodcastError(422, "The episode link did not return audio.")
                    if not kind.startswith("audio/"):
                        kind = "application/octet-stream"
                else:
                    kind = "application/xml; charset=utf-8"
                # Only terminate the chunked response after a clean EOF, including
                # gzip trailer validation. A partial download must fail in the browser.
                if length is None:
                    self.protocol_version = "HTTP/1.1"
                self.send_response(200)
                self.send_header("Content-Type", kind)
                if not audio:
                    self.send_header("X-Feed-URL", urllib.parse.quote(final_url, safe=""))
                if length is None:
                    self.send_header("Transfer-Encoding", "chunked")
                    self.send_header("Connection", "close")
                else:
                    self.send_header("Content-Length", str(length))
                self.send_header("Cache-Control", "no-store")
                started = True
                self.end_headers()
                while chunk:
                    if length is None:
                        self.wfile.write(f"{len(chunk):X}\r\n".encode() + chunk + b"\r\n")
                    else:
                        self.wfile.write(chunk)
                    chunk = next(chunks, b"")
                if length is None:
                    self.wfile.write(b"0\r\n\r\n")
        except (PodcastError, OSError, EOFError, zlib.error, ValueError, http.client.HTTPException) as exc:
            self.close_connection = True
            if started:
                return
            with suppress(OSError):  # The client can also disconnect before headers.
                if isinstance(exc, PodcastError):
                    self._send_json(exc.status, {"error": str(exc)})
                else:
                    self._send_json(502, {"error": "Could not fetch the podcast. Check the link and try again."})

    def _native_post(self, path, jobs):
        client = path == "/api/v1/jobs" and "Origin" not in self.headers and "Sec-Fetch-Site" not in self.headers
        same_origin = (self.headers.get("Origin") == "http://" + self.headers["Host"]
                       and self.headers.get("Sec-Fetch-Site", "same-origin") == "same-origin")
        if not (client or same_origin) or self.headers.get_content_type() != "application/octet-stream":
            return self._send_json(403, {"error": "Use a local client and application/octet-stream."})
        if path == "/api/native/cancel":
            if not jobs.cancel(self.headers.get("X-Job-Id")):
                return self._send_json(409, {"error": "This job is no longer running."})
            return self._send_json(202, {"cancelled": True})
        try:
            length = int(self.headers.get("Content-Length", 0))
            prefix = int(self.headers.get("X-Metadata-Bytes", 0))
            if self.headers.get("Transfer-Encoding") or not 0 < prefix <= 1024 * 1024 or length <= prefix:
                raise NativeError("Choose a nonempty recording and keep show notes under 1 MiB.")
            if length - prefix > MAX_AUDIO:
                return self._send_json(413, {"error": "Audio exceeds 512 MiB. Choose a smaller recording."})
            self.connection.settimeout(60)
            context, models = read_context(self.rfile.read(prefix))
            job = jobs.start(self.rfile, length - prefix, context, models)
            if not job:
                return self._send_json(409, {"error": "A native job is running. Reload to follow its progress."})
            return self._send_json(202, job)
        except NativeError as exc:
            return self._send_json(400, {"error": str(exc)})
        except (ValueError, OSError):
            return self._send_json(400, {"error": "Incomplete upload. Try selecting the file again."})

    def _save_edits(self, slug):
        if (self.headers.get("Origin") != "http://" + self.headers["Host"]
                or self.headers.get("Sec-Fetch-Site", "same-origin") != "same-origin"
                or self.headers.get_content_type() != "application/json"):
            return self._send_json(403, {"error": "Save edits from the local player."})
        try:
            length = int(self.headers.get("Content-Length", 0))
            if self.headers.get("Transfer-Encoding") or not 0 < length <= 4 * 1024 * 1024:
                return self._send_json(413, {"error": "Edits must be under 4 MiB."})
            # An older request can stall on the body while a later one commits.
            signature = None
            if NATIVE_ID.fullmatch(slug):
                source = episode_source(slug)
                destination = source / "player-edits.json"
                previous = _file_signature(destination, follow_symlinks=False)
                signature = _native_signature(source)
            self.connection.settimeout(30)
            body = self.rfile.read(length)
            if len(body) != length:
                raise ValueError()
            edits = json.loads(body)
            version = None
            if signature is not None:
                expected = self.headers.get("X-Edit-Version")
                if expected is not None and expected != _edit_version(slug, signature, previous and previous[-1]):
                    raise EditConflict()
                if episode_source(slug) != source or _native_signature(source) != signature:
                    raise EpisodeChanged()
                limits = _native_edit_limits(source, signature)
            else:
                # CLI duration can depend on a fresh audio probe.
                source, data = saved_episode(slug)
                limits = _edit_limits(data)
            if not _valid_edits(edits, *limits):
                raise ValueError()
            if signature is not None:
                raw = json.dumps(edits).encode()
                _commit_native_edits(source, signature, previous, raw)
                version = _edit_version(slug, signature, hashlib.sha256(raw).digest())
            else:
                with tempfile.TemporaryDirectory(dir=source) as temp:
                    pending = Path(temp) / "player-edits.json"
                    pending.write_text(json.dumps(edits))
                    pending.replace(source / pending.name)
        except (EditConflict, EpisodeChanged) as exc:
            # Keep the original invalid-source status for unversioned callers.
            if isinstance(exc, EpisodeChanged) and "X-Edit-Version" not in self.headers:
                return self._send_json(400, {"error": "Invalid episode or edits."})
            return self._send_json(409, {"error": "Episode changed elsewhere. Copy your draft before reloading."})
        except (ValueError, TypeError, KeyError, RecursionError):
            return self._send_json(400, {"error": "Invalid episode or edits."})
        except OSError:
            return self._send_json(500, {"error": "Could not save edits."})
        self._send_json(200, {"saved": True}, edit_version=version)

    def do_POST(self):
        path = urlsplit(self.path).path
        match = re.fullmatch(r"/api/episodes/([^/]+)/edits", path)
        if match:
            return self._save_edits(unquote(match[1]))
        if path in ("/api/native", "/api/native/cancel", "/api/v1/jobs") and getattr(self.server, "jobs", None):
            return self._native_post(path, self.server.jobs)
        if path not in ("/api/rss", "/api/audio"):
            return self._send_json(404, {"error": "Unknown endpoint."})
        if self.headers.get_content_type() != "application/json" or self.headers.get("Sec-Fetch-Site") == "cross-site":
            return self._send_json(403, {"error": "Use the local podcast player."})
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 32768:
                raise ValueError
            url = json.loads(self.rfile.read(length))["url"]
            if not isinstance(url, str) or not url.strip():
                raise ValueError
        except (ValueError, KeyError, TypeError):
            return self._send_json(400, {"error": "Enter a podcast URL."})
        self._podcast(url.strip(), audio=path == "/api/audio")

    def do_GET(self):
        parts = urlsplit(self.path)
        clean = unquote(parts.path)
        match = re.fullmatch(r"/api/v1/jobs/(native-[0-9a-f]{32})", clean)
        if match and getattr(self.server, "jobs", None):
            job_id = match[1]
            current = self.server.jobs.status()
            if current and current["id"] == job_id:
                return self._send_json(200, current)
            if (SAMPLES_DIR / job_id / "episode_meta.json").is_file():
                return self._send_json(200, {"id": job_id, "state": "complete", "stage": "complete"})
            return self._send_json(404, {"error": "Unknown job or expired failure status."})
        if clean == "/api/native":
            jobs = getattr(self.server, "jobs", None)
            return self._send_json(200, {"enabled": bool(jobs), "job": jobs.status() if jobs else None,
                                         "catalog": catalog() if jobs else None})
        if clean == "/api/rss":
            return self._podcast((parse_qs(parts.query).get("url") or [""])[0].strip())
        if clean.startswith("/api/episodes/"):
            slug = clean.removeprefix("/api/episodes/")
            try:
                signature = _native_signature(episode_source(slug)) if NATIVE_ID.fullmatch(slug) else None
                source, data = saved_episode(slug)
                if signature is not None and signature != _native_signature(source):
                    return self._send_json(409, {"error": "Episode changed while opening. Try again."})
            except (OSError, KeyError, TypeError, ValueError):
                return self._send_json(404, {"error": "No saved transcript for this episode"})
            path = source / "player-edits.json"
            digest = None
            if path.is_file() and not path.is_symlink():
                try:
                    raw = path.read_bytes()
                    digest = hashlib.sha256(raw).digest()
                    edits = json.loads(raw)
                    if not valid_edits(edits, data):
                        raise ValueError()
                    data["edits"] = edits
                except (OSError, ValueError, RecursionError):
                    data.setdefault("warnings", []).append("Could not load edits. Showing the original episode.")
            version = _edit_version(slug, signature, digest) if signature is not None else None
            return self._send_json(200, data, edit_version=version)
        if clean == "/api/samples":
            query = parse_qs(parts.query, keep_blank_values=True)
            if "summary" in query:
                return self._send_json(200, sample_summary(query["summary"][0]))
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
                    ready = sample_ready(d)
                    samples.append({"slug": d.name, "label": label, "duration": dur, "ready": ready})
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
        if urlsplit(getattr(self, "path", "")).path in ("/api/rss", "/api/audio", "/api/native"):
            return  # Private feed and audio URLs can contain access tokens.
        print(f"[web] {self.address_string()} {fmt % args}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--native", action="store_true", help="Enable local processing with the native Python pipeline")
    args = p.parse_args()
    if args.native:
        from importlib.util import find_spec
        if any(find_spec(name) is None for name in ("numpy", "torch", "transformers", "huggingface_hub")):
            p.error("Missing native dependencies. Start with uv run --locked python web/serve.py --native")
    for k, v in MOUNTS.items():
        print(f"mount {k:24s} -> {v}", flush=True)
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as srv:
        srv.jobs = NativeJobs(SAMPLES_DIR) if args.native else None
        print(f"Serving Podcast Transcriber at http://127.0.0.1:{srv.server_port}/", flush=True)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            if srv.jobs:
                srv.jobs.close()


if __name__ == "__main__":
    main()
