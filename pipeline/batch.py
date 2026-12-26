"""Pipelined multi-episode batch runner with persistent Metal ASR model reuse.

Overlaps three independent hardware lanes across episodes:
  1. Prep / CPU lane:     ffmpeg 16 kHz WAV prep, RSS context fetch, and CPU/Accelerate diarization
  2. Metal GPU ASR lane:  persistent `cohere_asr_metal --batch` worker(s) that load the model once
                          and transcribe episodes back-to-back with chunk-batched decoding (default B=4)
  3. Post / LLM lane:     combine.py -> correct.py -> chapterize.py -> build_viewer.py running
                          concurrently on finished episodes while the GPU transcribes the next one

Default concurrency on Apple Silicon (tuned empirically on M2 24 GiB):
  - Cohere 2B (cohere-metal):    1 persistent GPU ASR worker (saturates GPU, zero reload overhead)
  - Cohere Nano (cohere-metal):  2 persistent GPU ASR workers (+9% throughput, ~2.4 GB total RAM)
  - Diarization during ASR:      CPU/Accelerate (`diarize_c/diarize`, ~40-55x RT off-GPU, zero contention)
  - LLM correction/chapters:     3 concurrent episodes

Input modes:
  # Positional audio files
  uv run python pipeline/batch.py ep1.mp3 ep2.mp3 ep3.mp3 --out-root runs/batch

  # Directory scan
  uv run python pipeline/batch.py --dir ~/Downloads/podcasts --out-root runs/batch

  # JSON manifest (list of {"audio", "out_dir"?, "slug"?, "rss"?, "episode"?, "context"?, "language"?})
  uv run python pipeline/batch.py --manifest jobs.json --transcribe --diarize --combine
"""

from __future__ import annotations

import argparse
import concurrent.futures
import errno
import json
import os
import platform
import queue
import shutil
import subprocess
import sys
import threading
import time
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path

from adapters import ADAPTERS, resolve_models
from model_choices import list_models
from run import ALL_STAGES, check_cached_speech, check_output_links, detach_preview_results, lock_output, resolve_stages
from transcribe import (
    DEFAULT_MODELS as DEFAULT_TRANSCRIBE_MODELS,
    TRANSCRIBE_BACKEND_CHOICES,
    add_language_argument,
    speech_language,
    default_transcribe_backend,
    ensure_cohere_c_binary,
    normalize_backend as normalize_transcribe_backend,
    resolve_model_dir,
)

PIPELINE_DIR = Path(__file__).resolve().parent
AUDIO_EXTS = {".mp3", ".m4a", ".wav", ".aac", ".ogg", ".flac", ".opus", ".mp4", ".webm"}

_LOG_LOCK = threading.Lock()


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    with _LOG_LOCK:
        print(f"[{ts}] {msg}", flush=True)


@dataclass
class EpisodeJob:
    slug: str
    audio: Path | None
    out_dir: Path
    rss: str | None = None
    episode: str | None = None
    context: Path | None = None
    language: str = "auto"
    # Runtime state
    wav_path: Path = field(init=False)
    ctx_path: Path = field(init=False)
    tr_path: Path = field(init=False)
    diar_path: Path = field(init=False)
    comb_path: Path = field(init=False)
    corr_path: Path = field(init=False)
    edits_path: Path = field(init=False)
    ch_path: Path = field(init=False)
    ffmeta_path: Path = field(init=False)
    ads_path: Path = field(init=False)
    viewer_path: Path = field(init=False)
    has_context: bool = False
    audio_seconds: float = 0.0
    timings: dict[str, float] = field(default_factory=dict)
    error: str | None = None

    def __post_init__(self) -> None:
        self.wav_path = self.out_dir / "audio_16k.wav"
        self.ctx_path = self.context if self.context else (self.out_dir / "context.json")
        self.tr_path = self.out_dir / "transcript.json"
        self.diar_path = self.out_dir / "diarization.json"
        self.comb_path = self.out_dir / "combined.json"
        self.corr_path = self.out_dir / "corrected.json"
        self.edits_path = self.out_dir / "corrected_edits.json"
        self.ch_path = self.out_dir / "chapters.json"
        self.ffmeta_path = self.out_dir / "chapters.ffmeta"
        self.ads_path = self.out_dir / "ads.json"
        self.viewer_path = self.out_dir / "viewer.html"


class CohereMetalBatchWorker:
    """Manages one persistent `cohere_asr_metal --batch` process with automatic crash recovery."""

    def __init__(
        self,
        worker_id: int,
        model_id: str,
        quant: str,
        chunk_batch: int,
        clean: bool,
    ) -> None:
        self.worker_id = worker_id
        self.model_id = model_id
        self.quant = quant
        self.chunk_batch = max(1, min(16, int(chunk_batch)))
        self.clean = clean
        self.binary = ensure_cohere_c_binary("cohere_asr_metal")
        self.model_dir = resolve_model_dir(model_id)
        self.proc: subprocess.Popen[str] | None = None
        self._stderr_lines: list[str] = []
        self._stderr_thread: threading.Thread | None = None

    def start(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            return
        cmd = [
            str(self.binary),
            "-d",
            str(self.model_dir),
            "--batch",
            "--chunk-batch",
            str(self.chunk_batch),
            "--timestamps",
            "--silent",
        ]
        env = os.environ.copy()
        if self.quant != "fp16":
            env["COHERE_QUANT"] = self.quant
        else:
            env.pop("COHERE_QUANT", None)

        self._stderr_lines = []
        t0 = time.perf_counter()
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )

        def _drain_stderr(pipe) -> None:
            for line in pipe:
                self._stderr_lines.append(line.rstrip())

        self._stderr_thread = threading.Thread(
            target=_drain_stderr, args=(self.proc.stderr,), daemon=True
        )
        self._stderr_thread.start()
        _log(
            f"[asr-w{self.worker_id}] spawned persistent cohere_asr_metal "
            f"({self.model_id}, {self.quant}, B={self.chunk_batch}) in {time.perf_counter() - t0:.2f}s"
        )

    def transcribe(self, wav_path: Path, language: str) -> dict:
        self.start()
        assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
        mode = "clean" if self.clean else "verbatim"
        record = f"{language}\t{mode}\t{wav_path}\n"

        t0 = time.perf_counter()
        try:
            self.proc.stdin.write(record)
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
        except BrokenPipeError:
            line = ""
        elapsed = time.perf_counter() - t0

        if not line:
            rc = self.proc.wait()
            if self._stderr_thread is not None:
                self._stderr_thread.join(timeout=1.0)
            err_tail = " | ".join(self._stderr_lines[-5:]) if self._stderr_lines else f"exit code {rc}"
            self.proc = None
            raise RuntimeError(f"cohere_asr_metal --batch failed on {wav_path.name}: {err_tail}")

        raw = json.loads(line)
        audio_s = float(raw.get("audio_s", 0.0))
        words = [
            {"text": str(w[0]), "start": round(float(w[1]), 2), "end": round(float(w[2]), 2)}
            for w in raw.get("words", [])
        ]
        text = raw.get("text") or " ".join(w["text"] for w in words)
        return {
            "model": self.model_id,
            "backend": f"cohere-metal/{self.quant}",
            "quant": self.quant,
            "chunk_batch": self.chunk_batch,
            "audio_seconds": audio_s,
            "wall_seconds": round(elapsed, 2),
            "inference_seconds": round(float(raw.get("wall_ms", 0.0)) / 1000.0, 2),
            "text": text,
            "words": words,
        }

    def close(self) -> None:
        if self.proc is None:
            return
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()
            self.proc.wait()
        finally:
            self.proc = None


def _run_subprocess(cmd: list[str], label: str) -> float:
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout or "").splitlines()[-12:])
        raise RuntimeError(f"[{label}] exited {proc.returncode}:\n{tail}")
    return dt


def _is_16k_mono_pcm16_wav(path: Path) -> bool:
    if path.suffix.lower() != ".wav":
        return False
    try:
        import soundfile as sf

        info = sf.info(str(path))
        return info.samplerate == 16000 and info.channels == 1 and info.subtype == "PCM_16"
    except Exception:
        return False


def _wav_duration(path: Path) -> float:
    try:
        import soundfile as sf

        return float(sf.info(str(path)).duration)
    except Exception:
        return 0.0


def _need(path: Path, force: bool) -> bool:
    return force or not path.is_file()


def _lock_outputs(jobs: list[EpisodeJob], locks: ExitStack, *, asr: int, cpu: int, diar: int, post: int) -> None:
    # Hold space for both ends of stdout and the subprocess error pipe. Persistent
    # ASR workers also pipe stdin and stderr. Leave a few slots for file I/O.
    reserve = 4 + 8 * asr + 4 * (min(cpu, len(jobs)) + diar + min(post, len(jobs)))
    try:
        # Probe the actual available descriptors, including inherited handles.
        # Only the directory locks survive into the worker phase.
        with ExitStack() as headroom:
            for _ in range(reserve):
                headroom.callback(os.close, os.open(os.devnull, os.O_RDONLY))
            for job in jobs:
                lock_output(job.out_dir, locks)
    except OSError as exc:
        if exc.errno not in (errno.EMFILE, errno.ENFILE):
            raise
        raise SystemExit(
            f"Not enough file descriptors for {len(jobs)} output locks plus {reserve} descriptors for workers. "
            "Split the batch, lower the worker counts, or raise the open-file limit and retry. "
            "No stages started."
        ) from None


def _prep_job(job: EpisodeJob, selected: set[str], args) -> None:
    """Prepare 16 kHz mono WAV and optional RSS context.json."""
    job.out_dir.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    if ("transcribe" in selected or "diarize" in selected) and _need(job.wav_path, args.force):
        if job.audio is None:
            raise RuntimeError(f"missing audio input and {job.wav_path} does not exist")
        if job.audio.resolve() != job.wav_path.resolve():
            t0 = time.perf_counter()
            if args.limit_seconds is None and _is_16k_mono_pcm16_wav(job.audio):
                if job.wav_path.is_symlink() or job.wav_path.exists():
                    job.wav_path.unlink()
                job.wav_path.symlink_to(job.audio.resolve())
            else:
                ffmpeg = shutil.which("ffmpeg")
                if not ffmpeg:
                    raise RuntimeError("ffmpeg not found on PATH")
                cmd = [ffmpeg, "-y", "-i", str(job.audio)]
                if args.limit_seconds is not None:
                    cmd += ["-t", str(args.limit_seconds)]
                cmd += ["-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(job.wav_path)]
                _run_subprocess(cmd, f"{job.slug}/audio")
            job.timings["audio"] = round(time.perf_counter() - t0, 2)

    if job.wav_path.is_file():
        job.audio_seconds = _wav_duration(job.wav_path)

    if "correct" in selected or "chapters" in selected or "ads" in selected:
        if job.context is not None:
            job.has_context = job.ctx_path.is_file()
        elif job.rss:
            if _need(job.ctx_path, args.force):
                rss_src = (
                    job.rss
                    if job.rss.startswith(("http://", "https://", "file://"))
                    else str(Path(job.rss).expanduser().resolve())
                )
                cmd = [py, str(PIPELINE_DIR / "rss.py"), rss_src, str(job.ctx_path)]
                if job.episode:
                    cmd += ["--episode", job.episode]
                job.timings["rss"] = round(_run_subprocess(cmd, f"{job.slug}/rss"), 2)
            job.has_context = job.ctx_path.is_file()
        elif job.ctx_path.is_file():
            job.has_context = True


def _run_diarize(job: EpisodeJob, diarize_backend: str, args) -> None:
    if not _need(job.diar_path, args.force):
        return
    cmd = [
        sys.executable,
        str(PIPELINE_DIR / "diarize.py"),
        str(job.wav_path),
        str(job.diar_path),
        "--backend",
        diarize_backend,
    ]
    dt = _run_subprocess(cmd, f"{job.slug}/diarize")
    job.timings["diarize"] = round(dt, 2)
    rt = (job.audio_seconds / dt) if dt > 0 and job.audio_seconds > 0 else 0.0
    _log(f"[{job.slug}] diarize ({diarize_backend}) done in {dt:.1f}s ({rt:.1f}x RT)")


def _run_transcribe_fallback(job: EpisodeJob, tr_backend: str, tr_model: str, batch_size: int, args) -> None:
    if not _need(job.tr_path, args.force):
        return
    cmd = [
        sys.executable,
        str(PIPELINE_DIR / "transcribe.py"),
        str(job.wav_path),
        str(job.tr_path),
        "--backend",
        tr_backend,
        "--model",
        tr_model,
        "--quant",
        args.transcribe_quant,
        "--language",
        job.language,
        "--batch-size",
        str(batch_size),
    ]
    if args.transcribe_device:
        cmd += ["--device", args.transcribe_device]
    if args.clean:
        cmd.append("--clean")
    dt = _run_subprocess(cmd, f"{job.slug}/transcribe")
    job.timings["transcribe"] = round(dt, 2)
    rt = (job.audio_seconds / dt) if dt > 0 and job.audio_seconds > 0 else 0.0
    _log(f"[{job.slug}] transcribe ({tr_backend}) done in {dt:.1f}s ({rt:.1f}x RT)")


def _run_post_stages(
    job: EpisodeJob,
    selected: set[str],
    ch_adapter: str,
    ch_model: str,
    ch_effort: str,
    ads_adapter: str,
    ads_model: str,
    ads_effort: str,
    args,
) -> None:
    py = sys.executable

    if "combine" in selected and _need(job.comb_path, args.force):
        for req in (job.tr_path, job.diar_path):
            if not req.is_file():
                raise RuntimeError(f"combine missing required input {req}")
        dt = _run_subprocess(
            [py, str(PIPELINE_DIR / "combine.py"), str(job.tr_path), str(job.diar_path), str(job.comb_path),
             "--smoothing", args.smoothing, "--retry-audio", str(job.wav_path), "--retry-backend", args.diarize_backend],
            f"{job.slug}/combine",
        )
        job.timings["combine"] = round(dt, 2)

    if "correct" in selected and _need(job.corr_path, args.force):
        if not job.comb_path.is_file():
            raise RuntimeError(f"correct missing required input {job.comb_path}")
        cmd = [
            py,
            str(PIPELINE_DIR / "correct.py"),
            str(job.comb_path),
            str(job.corr_path),
            "--adapter",
            args.adapter,
            "--concurrency",
            str(args.concurrency),
            "--timeout",
            str(args.timeout),
            "--retries",
            str(args.retries),
        ]
        if args.speakers_only:
            cmd.append("--speakers-only")
        if args.model:
            cmd += ["--model", args.model]
        if args.effort:
            cmd += ["--effort", args.effort]
        if args.base_url:
            cmd += ["--base-url", args.base_url]
        if job.has_context:
            cmd += ["--context", str(job.ctx_path)]
        dt = _run_subprocess(cmd, f"{job.slug}/correct")
        job.timings["correct"] = round(dt, 2)
        _log(f"[{job.slug}] correct ({args.adapter}/{args.model}) done in {dt:.1f}s")

    if "chapters" in selected and _need(job.ch_path, args.force):
        ch_input = job.corr_path if job.corr_path.is_file() else job.comb_path
        if not ch_input.is_file():
            raise RuntimeError(f"chapters missing required input {job.corr_path} or {job.comb_path}")
        cmd = [
            py,
            str(PIPELINE_DIR / "chapterize.py"),
            str(ch_input),
            str(job.ch_path),
            "--method",
            args.chapter_method,
            "--embed-model",
            args.chapter_embed_model,
            "--adapter",
            ch_adapter,
            "--timeout",
            str(args.timeout),
        ]
        if args.no_chapter_titles:
            cmd.append("--no-titles")
        if ch_model:
            cmd += ["--model", ch_model]
        if ch_effort:
            cmd += ["--effort", ch_effort]
        if args.base_url:
            cmd += ["--base-url", args.base_url]
        if job.audio and args.limit_seconds is None:
            cmd += ["--audio", str(job.audio)]
        if args.blind_chapters:
            cmd.append("--blind")
        elif job.has_context:
            cmd += ["--context", str(job.ctx_path)]
        dt = _run_subprocess(cmd, f"{job.slug}/chapters")
        job.timings["chapters"] = round(dt, 2)
        method = json.loads(job.ch_path.read_text()).get("method")
        source = method if method in {"embedded", "show-notes"} else f"{ch_adapter}/{ch_model}"
        _log(f"[{job.slug}] chapters ({source}) done in {dt:.1f}s")

    if "ads" in selected and _need(job.ads_path, args.force):
        ads_input = job.corr_path if job.corr_path.is_file() else job.comb_path
        if not ads_input.is_file():
            raise RuntimeError(f"ads missing required input {job.corr_path} or {job.comb_path}")
        cmd = [
            py,
            str(PIPELINE_DIR / "ads.py"),
            str(ads_input),
            str(job.ads_path),
            "--adapter",
            ads_adapter,
            "--concurrency",
            str(args.concurrency),
            "--timeout",
            str(args.timeout),
        ]
        if ads_model:
            cmd += ["--model", ads_model]
        if ads_effort:
            cmd += ["--effort", ads_effort]
        if args.base_url:
            cmd += ["--base-url", args.base_url]
        if job.has_context:
            cmd += ["--context", str(job.ctx_path)]
        if job.wav_path.is_file():
            cmd += ["--audio", str(job.wav_path)]
        if args.ads_heuristic_only:
            cmd.append("--heuristic-only")
        for tag_p in (job.comb_path, job.corr_path, job.ch_path):
            if tag_p.is_file():
                cmd += ["--tag", str(tag_p)]
        dt = _run_subprocess(cmd, f"{job.slug}/ads")
        job.timings["ads"] = round(dt, 2)
        _log(f"[{job.slug}] ads ({'heuristic' if args.ads_heuristic_only else f'{ads_adapter}/{ads_model}'}) done in {dt:.1f}s")

    if "viewer" in selected:
        required = (job.tr_path, job.diar_path, job.comb_path, job.corr_path, job.edits_path)
        if all(p.is_file() for p in required) and _need(job.viewer_path, args.force):
            cmd = [
                py,
                str(PIPELINE_DIR / "build_viewer.py"),
                "--transcript",
                str(job.tr_path),
                "--diarization",
                str(job.diar_path),
                "--combined",
                str(job.comb_path),
                "--corrected",
                str(job.corr_path),
                "--edits",
                str(job.edits_path),
                "--out",
                str(job.viewer_path),
            ]
            if job.ch_path.is_file():
                cmd += ["--chapters", str(job.ch_path)]
            if job.ads_path.is_file():
                cmd += ["--ads", str(job.ads_path)]
            dt = _run_subprocess(cmd, f"{job.slug}/viewer")
            job.timings["viewer"] = round(dt, 2)


def _load_jobs(args) -> list[EpisodeJob]:
    out_root = Path(args.out_root).expanduser().resolve()
    jobs: list[EpisodeJob] = []
    used_slugs: set[str] = set()

    def _unique_slug(base: str) -> str:
        slug = base
        idx = 2
        while slug in used_slugs:
            slug = f"{base}_{idx}"
            idx += 1
        used_slugs.add(slug)
        return slug

    if args.manifest:
        mpath = Path(args.manifest).expanduser().resolve()
        raw = json.loads(mpath.read_text())
        if not isinstance(raw, list):
            raise SystemExit(f"Manifest must be a JSON list of job objects: {mpath}")
        for entry in raw:
            audio = Path(entry["audio"]).expanduser().resolve() if entry.get("audio") else None
            if audio is not None and not audio.is_file():
                raise SystemExit(f"Manifest audio not found: {audio}")
            raw_slug = entry.get("slug") or (audio.stem if audio else Path(entry["out_dir"]).name)
            slug = _unique_slug(str(raw_slug))
            out_dir = Path(entry["out_dir"]).expanduser().resolve() if entry.get("out_dir") else (out_root / slug)
            ctx = Path(entry["context"]).expanduser().resolve() if entry.get("context") else None
            jobs.append(
                EpisodeJob(
                    slug=slug,
                    audio=audio,
                    out_dir=out_dir,
                    rss=entry.get("rss") or args.rss,
                    episode=entry.get("episode"),
                    context=ctx,
                    language=entry.get("language") or args.language,
                )
            )

    audio_paths: list[Path] = [Path(p).expanduser().resolve() for p in args.audio]
    if args.dir:
        dpath = Path(args.dir).expanduser().resolve()
        if not dpath.is_dir():
            raise SystemExit(f"Input directory not found: {dpath}")
        audio_paths.extend(
            sorted(p for p in dpath.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS)
        )

    for audio in audio_paths:
        if not audio.is_file():
            raise SystemExit(f"Input audio not found: {audio}")
        slug = _unique_slug(audio.stem)
        jobs.append(
            EpisodeJob(
                slug=slug,
                audio=audio,
                out_dir=out_root / slug,
                rss=args.rss,
                language=args.language,
            )
        )

    if not jobs:
        raise SystemExit("No input episodes found. Provide audio paths, --dir, or --manifest.")
    return jobs


def main() -> None:
    with ExitStack() as locks:
        _main(locks)


def _main(locks: ExitStack) -> None:
    is_apple_silicon = platform.system() == "Darwin" and platform.machine() == "arm64"
    default_tr_backend = default_transcribe_backend()

    parser = argparse.ArgumentParser(
        description="Pipelined multi-episode podcast transcription, diarization, correction, and chapterization"
    )
    parser.add_argument("audio", nargs="*", help="Input audio files (MP3, M4A, WAV, etc.)")
    parser.add_argument("--dir", help="Directory of audio files to process")
    parser.add_argument("--manifest", help="JSON manifest list of episode job dicts")
    parser.add_argument("--out-root", default="runs/batch", help="Root output directory (default: runs/batch)")
    parser.add_argument("--summary-out", help="Optional path to write JSON batch summary")

    # Stage selection (identical to pipeline/run.py)
    stage_group = parser.add_argument_group("stage selection")
    stage_group.add_argument("--stages", help=f"Comma-separated list of stages ({','.join(ALL_STAGES)})")
    for st in ALL_STAGES:
        stage_group.add_argument(
            f"--{st}",
            action=argparse.BooleanOptionalAction,
            default=None,
            help=f"Enable or disable the {st} stage",
        )

    # Context / RSS
    parser.add_argument("--rss", help="Default RSS feed URL or local XML file for episodes without one")

    # Transcribe & Diarize
    parser.add_argument(
        "--transcribe-backend",
        choices=TRANSCRIBE_BACKEND_CHOICES,
        default=default_tr_backend,
        help="ASR backend (Deepgram sends the recording to an external API)",
    )
    parser.add_argument("--transcribe-model", help="ASR model repo ID or local path")
    parser.add_argument("--transcribe-quant", choices=["fp16", "q8", "q4"], default="q8", help="Precision for cohere-metal (default: q8)")
    parser.add_argument("--transcribe-device", help="Optional device override for transcription backend")
    add_language_argument(parser)
    parser.add_argument("--clean", action="store_true", help="Enable Cohere disfluency-removal mode")
    parser.add_argument("--batch-size", type=int, default=None, help="ASR chunk batch size (default: 4 for cohere-metal, 8 otherwise)")
    parser.add_argument(
        "--diarize-backend",
        choices=["metal", "cpu", "transformers"],
        default=None,
        help="Diarization backend (default: cpu when overlapping with cohere-metal on Apple Silicon, else metal/transformers)",
    )
    parser.add_argument("--limit-seconds", type=float, help="Optional per-episode duration cap for quick tests")

    # Concurrency tuning
    parser.add_argument("--asr-workers", type=int, default=None, help="Concurrent ASR workers (default: 2 for Nano cohere-metal, 1 otherwise)")
    parser.add_argument("--cpu-workers", type=int, default=2, help="Concurrent prep/diarize CPU workers (default: 2)")
    parser.add_argument("--llm-workers", type=int, default=3, help="Concurrent post-processing / LLM episodes (default: 3)")

    # Correction & Chapterization LLM
    parser.add_argument("--adapter", choices=ADAPTERS, default="codex", help="Correction LLM adapter (default: codex)")
    parser.add_argument("--model", help="Correction model (Codex default: gpt-6.1-terra)")
    parser.add_argument("--effort", help="Correction reasoning effort (Codex default: medium)")
    parser.add_argument("--base-url", help="Custom API base URL")
    parser.add_argument("--concurrency", type=int, default=4, help="Per-episode LLM chunk workers for correct.py (default: 4)")
    parser.add_argument("--timeout", type=int, default=300, help="Per-call LLM timeout in seconds")
    parser.add_argument("--smoothing", choices=("baseline", "confidence", "none"), default="confidence",
                        help="How to handle short speaker changes in the combine stage")
    parser.add_argument("--speakers-only", action="store_true", help="Skip proofreading in the correction stage")
    parser.add_argument("--retries", type=int, default=2, help="Per-chunk correction retries")
    parser.add_argument("--chapter-method", choices=["llm", "local-dp"], default="llm", help="Chapterization method ('llm' or 'local-dp')")
    parser.add_argument("--chapter-embed-model", default="BAAI/bge-small-en-v1.5", help="Embedding model for --chapter-method local-dp")
    parser.add_argument("--chapter-adapter", choices=ADAPTERS, help="Override adapter for chapterization")
    parser.add_argument("--chapter-model", help="Override model for chapterization")
    parser.add_argument("--chapter-effort", help="Override reasoning effort for chapterization")
    parser.add_argument("--blind-chapters", action="store_true", help="Chapterize from transcript only")
    parser.add_argument("--ads-adapter", choices=ADAPTERS, help="Override adapter for external ad verification")
    parser.add_argument("--ads-model", help="Override model for external ad verification")
    parser.add_argument("--ads-effort", help="Override reasoning effort for external ad verification")
    parser.add_argument("--ads-heuristic-only", action="store_true", help="Detect external ads heuristically without LLM")

    parser.add_argument("--force", action="store_true", help="Re-run selected stages even if outputs already exist")
    parser.add_argument("--dry-run", action="store_true", help="Print planned batch config and episodes without running")
    parser.add_argument("--list-models", action="store_true", help="List speech models and text providers, then exit")
    parser.add_argument("--no-chapter-titles", action="store_true",
                        help="Use local chapter boundaries with numbered titles when published chapters are missing")
    args = parser.parse_args()
    if args.list_models:
        list_models()
        return
    if args.no_chapter_titles:
        args.chapter_method = "local-dp"

    selected = resolve_stages(args)
    if not selected:
        raise SystemExit("No stages selected.")

    tr_backend = normalize_transcribe_backend(args.transcribe_backend)
    args.language = speech_language(tr_backend, args.language)
    jobs = _load_jobs(args)
    for job in jobs:
        job.language = speech_language(tr_backend, job.language)
    tr_model = args.transcribe_model or DEFAULT_TRANSCRIBE_MODELS[tr_backend]
    batch_size = args.batch_size if args.batch_size is not None else (4 if tr_backend == "cohere-metal" else 8)

    if args.asr_workers is not None:
        asr_workers = max(1, args.asr_workers)
    elif tr_backend == "cohere-metal" and "nano" in tr_model.lower():
        asr_workers = 2
    else:
        asr_workers = 1
    asr_workers = min(asr_workers, len(jobs))

    if args.diarize_backend is not None:
        diarize_backend = args.diarize_backend
    elif is_apple_silicon:
        # Keep diarization off the Metal GPU when cohere-metal ASR is running concurrently.
        diarize_backend = "cpu" if ("transcribe" in selected and tr_backend == "cohere-metal") else "metal"
    else:
        diarize_backend = "transformers"

    args.diarize_backend = diarize_backend
    correction, chapters, ads = resolve_models(args)
    args.adapter, args.model, args.effort = correction
    ch_adapter, ch_model, ch_effort = chapters
    ads_adapter, ads_model, ads_effort = ads
    ordered_stages = [s for s in ALL_STAGES if s in selected]
    use_persistent_metal = "transcribe" in selected and tr_backend == "cohere-metal"

    _log(
        f"Batch plan: {len(jobs)} episode(s) | stages={','.join(ordered_stages)} | "
        f"asr={tr_backend}/{args.transcribe_quant if tr_backend == 'cohere-metal' else tr_model} "
        f"(B={batch_size}, workers={asr_workers}, persistent={'yes' if use_persistent_metal else 'no'}) | "
        f"diarize={diarize_backend} (cpu_workers={args.cpu_workers}) | llm_workers={args.llm_workers}"
    )
    if args.dry_run:
        for j in jobs:
            _log(f"  - {j.slug:32s} audio={j.audio} language={j.language} -> {j.out_dir}")
        return

    post_stages = selected & {"combine", "correct", "chapters", "ads", "viewer"}
    _lock_outputs(
        jobs, locks,
        asr=asr_workers if "transcribe" in selected else 0,
        cpu=max(1, args.cpu_workers),
        diar=int("diarize" in selected),
        post=max(1, args.llm_workers) if post_stages else 0,
    )
    for job in jobs:
        detach_preview_results(job.out_dir)
        check_output_links(job.out_dir, job.audio, selected)
        check_cached_speech(job.wav_path, selected, args.force)

    # Only spawn persistent Metal workers if at least one episode actually needs transcription.
    need_any_asr = "transcribe" in selected and any(_need(j.tr_path, args.force) for j in jobs)
    asr_queue: queue.Queue[EpisodeJob | None] = queue.Queue()
    workers: list[CohereMetalBatchWorker] = []

    job_locks = {j.slug: threading.Lock() for j in jobs}
    job_done_flags = {j.slug: {"tr": False, "diar": False, "post_submitted": False} for j in jobs}

    t_start = time.perf_counter()
    prep_pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.cpu_workers))
    diar_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1 if diarize_backend == "metal" else max(1, args.cpu_workers))
    llm_pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.llm_workers))
    asr_threads: list[threading.Thread] = []
    post_futures: list[concurrent.futures.Future] = []
    post_futures_lock = threading.Lock()

    def maybe_submit_post(job: EpisodeJob) -> None:
        with job_locks[job.slug]:
            st = job_done_flags[job.slug]
            if st["post_submitted"] or not (st["tr"] and st["diar"]):
                return
            st["post_submitted"] = True
        if job.error is not None or not post_stages:
            return

        def _post() -> None:
            try:
                _run_post_stages(job, selected, ch_adapter, ch_model, ch_effort, ads_adapter, ads_model, ads_effort, args)
            except Exception as exc:
                job.error = f"post: {exc}"
                _log(f"[{job.slug}] FAILED ({job.error})")

        fut = llm_pool.submit(_post)
        with post_futures_lock:
            post_futures.append(fut)

    def mark_done(job: EpisodeJob, kind: str, err: str | None = None) -> None:
        with job_locks[job.slug]:
            if err and job.error is None:
                job.error = err
            job_done_flags[job.slug][kind] = True
        maybe_submit_post(job)

    def asr_worker_loop(worker_id: int) -> None:
        worker: CohereMetalBatchWorker | None = None
        startup_err: str | None = None
        if use_persistent_metal:
            try:
                worker = CohereMetalBatchWorker(
                    worker_id=worker_id,
                    model_id=tr_model,
                    quant=args.transcribe_quant,
                    chunk_batch=batch_size,
                    clean=args.clean,
                )
                workers.append(worker)
                # Pre-warm model load concurrently with first episode's ffmpeg prep.
                worker.start()
            except Exception as exc:
                startup_err = str(exc)
                _log(f"[asr-w{worker_id}] startup FAILED: {startup_err}")

        try:
            while True:
                job = asr_queue.get()
                try:
                    if job is None:
                        return
                    if job.error is not None:
                        mark_done(job, "tr")
                        continue
                    if startup_err is not None:
                        mark_done(job, "tr", f"transcribe startup: {startup_err}")
                        continue
                    if not _need(job.tr_path, args.force):
                        _log(f"[{job.slug}] transcribe skip (exists)")
                        mark_done(job, "tr")
                        continue
                    try:
                        if worker is not None:
                            result = worker.transcribe(job.wav_path, job.language)
                            job.tr_path.write_text(json.dumps(result, indent=1, ensure_ascii=False))
                            dt = result["wall_seconds"]
                            inf_s = result.get("inference_seconds") or dt
                            job.timings["transcribe"] = dt
                            if result["audio_seconds"] > 0:
                                job.audio_seconds = result["audio_seconds"]
                            rt = (job.audio_seconds / inf_s) if inf_s > 0 else 0.0
                            _log(
                                f"[{job.slug}] asr-w{worker_id} done: {len(result['words'])} words in "
                                f"{dt:.1f}s ({rt:.1f}x RT)"
                            )
                        else:
                            _run_transcribe_fallback(job, tr_backend, tr_model, batch_size, args)
                        mark_done(job, "tr")
                    except Exception as exc:
                        _log(f"[{job.slug}] asr-w{worker_id} FAILED: {exc}")
                        mark_done(job, "tr", f"transcribe: {exc}")
                finally:
                    asr_queue.task_done()
        finally:
            if worker is not None:
                worker.close()

    try:
        # 1. Start persistent GPU ASR worker thread(s)
        if need_any_asr:
            for wid in range(asr_workers):
                t = threading.Thread(target=asr_worker_loop, args=(wid,), daemon=True)
                t.start()
                asr_threads.append(t)

        # 2. Submit prep for all episodes; each hands off immediately to ASR + Diarize lanes
        prep_futs: list[concurrent.futures.Future] = []
        diar_futs: list[concurrent.futures.Future] = []

        def _prep_and_dispatch(job: EpisodeJob) -> None:
            try:
                _prep_job(job, selected, args)
            except Exception as exc:
                _log(f"[{job.slug}] prep FAILED: {exc}")
                mark_done(job, "tr", f"prep: {exc}")
                mark_done(job, "diar", f"prep: {exc}")
                return

            if need_any_asr:
                asr_queue.put(job)
            else:
                mark_done(job, "tr")

            if "diarize" in selected and _need(job.diar_path, args.force):
                def _diar() -> None:
                    try:
                        _run_diarize(job, diarize_backend, args)
                        mark_done(job, "diar")
                    except Exception as exc:
                        _log(f"[{job.slug}] diarize FAILED: {exc}")
                        mark_done(job, "diar", f"diarize: {exc}")

                diar_futs.append(diar_pool.submit(_diar))
            else:
                if "diarize" in selected:
                    _log(f"[{job.slug}] diarize skip (exists)")
                mark_done(job, "diar")

        for job in jobs:
            prep_futs.append(prep_pool.submit(_prep_and_dispatch, job))

        # Wait for all prep -> enqueueing to complete, then send sentinels to ASR workers
        for f in prep_futs:
            f.result()
        if need_any_asr:
            for _ in asr_threads:
                asr_queue.put(None)
            asr_queue.join()
            for t in asr_threads:
                t.join()

        # Wait for any remaining diarization and post/LLM futures
        for f in diar_futs:
            f.result()
        with post_futures_lock:
            pending_post = list(post_futures)
        for f in pending_post:
            f.result()
    finally:
        prep_pool.shutdown(wait=False)
        diar_pool.shutdown(wait=False)
        llm_pool.shutdown(wait=False)
        for w in workers:
            w.close()

    total_wall = time.perf_counter() - t_start
    total_audio = sum(j.audio_seconds for j in jobs)
    ok_jobs = [j for j in jobs if j.error is None]
    failed_jobs = [j for j in jobs if j.error is not None]
    agg_rt = (total_audio / total_wall) if total_wall > 0 and total_audio > 0 else 0.0

    _log(
        f"\nBatch complete: {len(ok_jobs)}/{len(jobs)} succeeded | "
        f"{total_audio / 60:.1f} min audio in {total_wall:.1f}s ({agg_rt:.1f}x effective RT)"
    )
    for j in jobs:
        status = "OK" if j.error is None else f"FAIL ({j.error})"
        t_str = ", ".join(f"{k}={v:.1f}s" for k, v in j.timings.items())
        _log(f"  {j.slug:30s} {j.audio_seconds:6.1f}s | {status} | {t_str}")

    if args.summary_out:
        summary = {
            "total_episodes": len(jobs),
            "succeeded": len(ok_jobs),
            "failed": len(failed_jobs),
            "total_audio_seconds": round(total_audio, 2),
            "total_wall_seconds": round(total_wall, 2),
            "effective_realtime_x": round(agg_rt, 2),
            "config": {
                "stages": ordered_stages,
                "transcribe_backend": tr_backend,
                "transcribe_model": tr_model,
                "transcribe_quant": args.transcribe_quant,
                "batch_size": batch_size,
                "asr_workers": asr_workers,
                "diarize_backend": diarize_backend,
                "cpu_workers": args.cpu_workers,
                "llm_workers": args.llm_workers,
            },
            "episodes": [
                {
                    "slug": j.slug,
                    "out_dir": str(j.out_dir),
                    "audio_seconds": round(j.audio_seconds, 2),
                    "timings": j.timings,
                    "error": j.error,
                }
                for j in jobs
            ],
        }
        spath = Path(args.summary_out).expanduser().resolve()
        spath.parent.mkdir(parents=True, exist_ok=True)
        spath.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        _log(f"Summary saved -> {spath}")

    if failed_jobs:
        sys.exit(1)


if __name__ == "__main__":
    main()
