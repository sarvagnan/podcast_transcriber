"""End-to-end podcast transcription, diarization, correction, chapterization, and viewer pipeline.

Output layout (inside --out-dir, default: runs/<audio_stem>/, or its previews/<seconds>s/ subdirectory):
  audio_16k.wav         16 kHz mono WAV prepared from the input audio
  context.json          RSS show info + episode show notes (when --rss/--context given)
  transcript.json       Raw Cohere ASR words with 10 ms timestamps
  diarization.json      Nemotron speaker segments (+ diarization_probs.npy)
  combined.json / .md   Diarized transcript (Speaker 0, 1, ...) before LLM correction
  corrected.json / .md  Final named & corrected transcript (+ corrected_edits.json)
  chapters.json / .md   Podcasting 2.0 chapters (+ chapters.ffmeta for ffmpeg)
  ads.json / .md        Detected external ads (also tagged onto combined/corrected/chapters)
  viewer.html           Self-contained interactive HTML viewer

Stage selection:
  By default, all stages run (transcribe, diarize, combine, correct, chapters, ads, viewer)
  and already-completed outputs are skipped unless --force is passed.

  - Turn individual stages off:  --no-chapters --no-viewer
  - Run only selected stages:    --transcribe --diarize
                                 --correct --chapters
                                 --stages transcribe,diarize,combine

Examples:
  # Full run with show notes
  uv run python pipeline/run.py episode.mp3 --rss https://example.com/feed.xml --episode 42

  # Transcribe + diarize + combine only (no LLM calls)
  uv run python pipeline/run.py episode.mp3 --transcribe --diarize --combine

  # Re-run only correction + chapters on an existing run directory and print the final transcript
  uv run python pipeline/run.py episode.mp3 --out-dir runs/episode --correct --chapters --force --stdout > episode.md
"""

import argparse
import concurrent.futures
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from contextlib import ExitStack
from pathlib import Path

from adapters import ADAPTERS, resolve_models
from model_choices import list_models
from transcribe import (
    DEFAULT_MODELS as DEFAULT_TRANSCRIBE_MODELS,
    TRANSCRIBE_BACKEND_CHOICES,
    add_language_argument,
    speech_language,
    default_transcribe_backend,
    normalize_backend as normalize_transcribe_backend,
)

PIPELINE_DIR = Path(__file__).resolve().parent
ALL_STAGES = ("transcribe", "diarize", "combine", "correct", "chapters", "ads", "viewer")
DEFAULT_STAGES = tuple(s for s in ALL_STAGES if s != "ads")
# Keep the root WAV exclusively for full audio. Only expose finished preview
# stage outputs at their traditional paths when no full results occupy them.
PREVIEW_RESULTS = (
    "transcript.json", "diarization.json", "diarization_probs.npy",
    "combined.json", "combined.md", "combined_recovered.json", "combined_recovered_probs.npy",
    "corrected.json", "corrected.md", "corrected_edits.json",
    "chapters.json", "chapters.md", "chapters.ffmeta", "ads.json", "ads.md", "viewer.html",
)
PREVIEW_LINK = Path("previews/.latest")


def lock_output(root: Path, stack: ExitStack) -> None:
    """Keep cache checks, stage writes and preview publication in one critical section."""
    root.mkdir(parents=True, exist_ok=True)
    try:
        if os.name == "nt":
            import msvcrt

            handle = stack.enter_context((root / ".pipeline.lock").open("a+b"))
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fd = os.open(root, os.O_RDONLY)
            stack.callback(os.close, fd)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (BlockingIOError, PermissionError) as exc:
        raise SystemExit(f"Cannot lock {root}. Another run may be using this output directory. "
                         "Retry when it finishes or choose a different --out-dir.") from exc


def _check_wav_link(wav: Path, audio: Path | None) -> None:
    # The batch runner links a ready-to-use WAV directly to its input.
    if wav.is_symlink() and (audio is None or wav.resolve() != audio.resolve()):
        raise SystemExit(f"Cannot verify linked WAV {wav}. Supply its original input or use a fresh --out-dir.")


def check_output_links(folder: Path, audio: Path | None, selected: set[str]) -> None:
    _check_wav_link(folder / "audio_16k.wav", audio)
    for name in (*PREVIEW_RESULTS, "context.json"):
        path = folder / name
        if path.is_symlink():
            # An unused dangling Markdown link is neither a cache hit nor a write target.
            stage = {"combined.md": "combine", "corrected.md": "correct"}.get(name, path.stem)
            if path.suffix == ".md" and stage not in selected and not path.exists():
                continue
            raise SystemExit(f"Refusing to read or overwrite linked output {path}. Use a fresh --out-dir.")


def _log(msg: str, *, to_stderr: bool) -> None:
    print(msg, file=sys.stderr if to_stderr else sys.stdout, flush=True)


def _run(cmd: list[str], label: str, *, to_stderr: bool) -> float:
    t0 = time.time()
    _log(f"[{label}] {' '.join(cmd)}", to_stderr=to_stderr)
    # When --stdout is active, route child stdout to stderr so stdout stays pure transcript Markdown.
    subprocess.run(cmd, check=True, stdout=sys.stderr if to_stderr else None)
    dt = time.time() - t0
    _log(f"[{label}] done in {dt:.1f}s", to_stderr=to_stderr)
    return dt


def _need(path: Path, force: bool, label: str, *, to_stderr: bool) -> bool:
    if path.exists() and not force:
        _log(f"[{label}] skip (exists: {path})", to_stderr=to_stderr)
        return False
    return True


def detach_preview_results(root: Path) -> None:
    """Full and batch runs must never follow a preview link, even under --force."""
    for name in PREVIEW_RESULTS:
        path = root / name
        if path.is_symlink() and path.readlink() == PREVIEW_LINK / name:
            path.unlink()


def _publish_preview(root: Path, preview: Path) -> None:
    # Reserve one relative link target so cleanup never removes regular files
    # or other symlinks. A change of duration must not mix two sets of results.
    detach_preview_results(root)
    if any((root / name).exists() or (root / name).is_symlink() for name in PREVIEW_RESULTS):
        _log(f"[preview] keeping existing results in {root}. Read this preview in {preview}", to_stderr=True)
        return
    latest = root / PREVIEW_LINK
    try:
        if latest.is_symlink():
            target = latest.readlink()
            if re.fullmatch(r"\d+(?:\.\d+)?(?:e[+-]\d+)?s", str(target)):
                latest.unlink()
        latest.symlink_to(preview.name, target_is_directory=True)
        for name in PREVIEW_RESULTS:
            if (preview / name).is_file():
                (root / name).symlink_to(PREVIEW_LINK / name)
    except OSError as exc:
        detach_preview_results(root)
        _log(f"[preview] cannot link outputs ({exc}). Read this preview in {preview}", to_stderr=True)


def check_cached_speech(wav: Path, selected: set[str], force: bool) -> None:
    """Older previews left short speech results beside a full WAV without a marker."""
    results = [
        wav.with_name(name)
        for stage, name in (("transcribe", "transcript.json"), ("diarize", "diarization.json"))
        if (stage in selected or "combine" in selected) and not (force and stage in selected)
    ]
    if not any(path.is_file() for path in results):
        return
    try:
        with wave.open(str(wav)) as stream:
            duration = stream.getnframes() / stream.getframerate()
    except (EOFError, OSError, wave.Error):
        return  # No reliable duration to compare.
    for path in results:
        if not path.is_file():
            continue
        try:
            seconds = json.loads(path.read_text()).get("audio_seconds")
        except (ValueError, AttributeError):
            seconds = None
        if type(seconds) not in (float, int) or not math.isfinite(seconds):
            raise SystemExit(f"Cannot verify audio_seconds in {path}. Use a fresh --out-dir or rerun "
                             "all required stages with --force and the original audio.")
        # Allow the rounding of timestamps in native JSON writers.
        if abs(seconds - duration) > 0.001:
            raise SystemExit(
                f"{path} reports {seconds}s for a {duration:g}s WAV. This may be an older preview. "
                "Use a fresh --out-dir or rerun all required stages with --force and the original audio."
            )


def _prepare_audio(source: Path, wav_path: Path, frames: int | None, *, from_cache: bool = False, to_stderr: bool) -> None:
    # A failed decode (including --force) must never become a cache hit.
    with tempfile.TemporaryDirectory(dir=wav_path.parent) as folder:
        temp = Path(folder) / wav_path.name
        if frames is not None and from_cache:
            import soundfile as sf

            _log(f"[audio] reading preview from {source}", to_stderr=to_stderr)
            with sf.SoundFile(temp, "w", 16000, 1, subtype="PCM_16") as out:
                for block in sf.blocks(source, frames=frames, blocksize=65536, dtype="int16"):
                    out.write(block)
        else:
            ffmpeg = shutil.which("ffmpeg")
            if not ffmpeg:
                raise SystemExit("ffmpeg not found on PATH")
            cmd = [ffmpeg, "-y", "-i", str(source)]
            if frames is not None:
                # Count output samples, independent of stream timestamps and duration rounding.
                fmt = "aformat=sample_rates=16000:sample_fmts=s16:channel_layouts=mono"
                cmd += ["-af", f"{fmt},atrim=end_sample={frames}"]
            cmd += ["-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(temp)]
            _run(cmd, "audio", to_stderr=to_stderr)
        temp.replace(wav_path)


def resolve_stages(args) -> set[str]:
    """Resolve enabled stages from --stages and --[no-]<stage> flags."""
    explicit_on = {s for s in ALL_STAGES if getattr(args, s) is True}
    explicit_off = {s for s in ALL_STAGES if getattr(args, s) is False}

    if args.stages:
        parsed = {s.strip().lower() for s in args.stages.split(",") if s.strip()}
        unknown = parsed - set(ALL_STAGES)
        if unknown:
            raise SystemExit(f"Unknown stage(s) in --stages: {', '.join(sorted(unknown))}. Valid: {', '.join(ALL_STAGES)}")
        selected = (parsed | explicit_on) - explicit_off
    elif explicit_on:
        # Positive flags select only the requested stages (opt-in mode)
        selected = explicit_on - explicit_off
    else:
        # Default: run all stages except optional external ad detection (opt-in via
        # --ads-adapter/--ads-model/--ads-effort/--ads-heuristic-only, --stages, or --ads).
        selected = set(DEFAULT_STAGES) - explicit_off
        if (
            "ads" not in explicit_off
            and any(getattr(args, k, None) for k in ("ads_adapter", "ads_model", "ads_effort", "ads_heuristic_only"))
        ):
            selected.add("ads")

    return selected


def final_transcript_text(out_dir: Path, selected: set[str]) -> tuple[Path | None, str | None]:
    """Return the best available transcript path and Markdown/text content."""
    candidates = []
    if "correct" in selected or (out_dir / "corrected.md").is_file():
        candidates.append(out_dir / "corrected.md")
    if "combine" in selected or (out_dir / "combined.md").is_file():
        candidates.append(out_dir / "combined.md")
    for p in candidates:
        if p.is_file():
            return p, p.read_text()
    tr_json = out_dir / "transcript.json"
    if tr_json.is_file():
        data = json.loads(tr_json.read_text())
        text = data.get("text") or " ".join(w.get("text", "") for w in data.get("words", []))
        return tr_json, text.strip() + "\n"
    return None, None


def main():
    with ExitStack() as locks:
        _main(locks)


def _main(locks: ExitStack):
    default_diar = "metal" if (platform.system() == "Darwin" and platform.machine() == "arm64") else "transformers"
    default_tr_backend = default_transcribe_backend()

    parser = argparse.ArgumentParser(
        description="Run the podcast transcription, diarization, correction, chapterization, and viewer pipeline"
    )
    parser.add_argument("audio", nargs="?", help="Input audio file (MP3, M4A, WAV, etc.); optional when reusing --out-dir without transcribe/diarize")
    parser.add_argument("--out-dir", help="Output directory (default: runs/<audio_stem>)")
    parser.add_argument("--transcript-out", help="Also copy the final Markdown transcript to this path")
    parser.add_argument("--stdout", action="store_true", help="Print the final transcript to stdout (progress logs go to stderr)")

    # Per-stage selection flags
    stage_group = parser.add_argument_group(
        "stage selection",
        "Pass --no-<stage> to disable specific stages, or pass positive flags (e.g. --transcribe --diarize) / --stages to run only those stages.",
    )
    stage_group.add_argument("--stages", help=f"Comma-separated list of stages to run ({','.join(ALL_STAGES)})")
    for st in ALL_STAGES:
        stage_group.add_argument(
            f"--{st}",
            action=argparse.BooleanOptionalAction,
            default=None,
            help=f"Enable or disable the {st} stage",
        )

    # Context / RSS
    parser.add_argument("--rss", help="RSS feed URL or local XML file for show info & show notes")
    parser.add_argument("--episode", help="Episode number or title substring when using --rss")
    parser.add_argument("--context", help="Existing context.json (skips rss.py)")

    # Transcribe & Diarize
    parser.add_argument(
        "--transcribe-backend",
        choices=TRANSCRIBE_BACKEND_CHOICES,
        default=default_tr_backend,
        help="ASR backend (Deepgram sends the recording to an external API)",
    )
    parser.add_argument("--transcribe-model", help="ASR model repo ID or local path (defaults to the chosen backend's default)")
    parser.add_argument("--transcribe-quant", choices=["fp16", "q8", "q4"], default="q8", help="Weight precision for cohere-metal (default: q8)")
    parser.add_argument("--transcribe-device", help="Optional device override for transcription backend (e.g. mps, cpu, cuda)")
    add_language_argument(parser)
    parser.add_argument("--batch-size", type=int, default=None, help="ASR chunk batch size (default: 4 for cohere-metal, 8 for transformers/whisper)")
    parser.add_argument("--diarize-backend", choices=["metal", "cpu", "transformers"], default=default_diar)
    parser.add_argument("--limit-seconds", type=float, help="Preview the first N seconds in <out-dir>/previews/<seconds>s/")
    parser.add_argument("--sequential", action="store_true", help="Run transcribe and diarize sequentially instead of in parallel")

    # Correction LLM
    parser.add_argument("--adapter", choices=ADAPTERS, default="codex", help="Correction LLM adapter (default: codex)")
    parser.add_argument("--model", help="Correction model (Codex default: gpt-6.1-terra)")
    parser.add_argument("--effort", help="Correction reasoning effort (Codex default: medium)")
    parser.add_argument("--base-url", help="Custom API base URL (for openai/ollama/anthropic)")
    parser.add_argument("--concurrency", type=int, default=4, help="Parallel chunk workers for correction (default: 4)")
    parser.add_argument("--timeout", type=int, default=300, help="Per-call LLM timeout in seconds (default: 300)")
    parser.add_argument("--smoothing", choices=("baseline", "confidence", "none"), default="confidence",
                        help="How to handle short speaker changes in the combine stage")
    parser.add_argument("--speakers-only", action="store_true", help="Skip proofreading in the correction stage")
    parser.add_argument("--retries", type=int, default=2, help="Per-chunk correction retries (default: 2)")

    # Chapterization LLM
    parser.add_argument("--chapter-method", choices=["llm", "local-dp"], default="llm", help="Chapterization method: whole-episode LLM ('llm') or adaptive BGE-small DP + per-chapter titler ('local-dp')")
    parser.add_argument("--chapter-embed-model", default="BAAI/bge-small-en-v1.5", help="Embedding model for --chapter-method local-dp")
    parser.add_argument("--chapter-adapter", choices=ADAPTERS, help="Override adapter for chapterization")
    parser.add_argument("--chapter-model", help="Override model for chapterization (e.g. gpt-6.2-sol)")
    parser.add_argument("--chapter-effort", help="Override reasoning effort for chapterization (e.g. low)")
    parser.add_argument("--blind-chapters", action="store_true", help="Chapterize from transcript only (ignore show notes)")

    # External Ad Detection
    parser.add_argument("--ads-adapter", choices=ADAPTERS, help="Override LLM adapter for external ad verification")
    parser.add_argument("--ads-model", help="Override LLM model for external ad verification")
    parser.add_argument("--ads-effort", help="Override reasoning effort for external ad verification")
    parser.add_argument("--ads-heuristic-only", action="store_true", help="Detect external ad candidates heuristically without LLM verification")

    # Extras
    parser.add_argument("--embed-chapters", action="store_true", help="Mux chapters.ffmeta into a copy of the input audio")
    parser.add_argument("--force", action="store_true", help="Re-run selected stages even if outputs already exist")
    parser.add_argument("--dry-run", action="store_true", help="Print planned stages and output paths without executing")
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
    if not selected and not args.embed_chapters:
        raise SystemExit("No stages selected.")

    audio_in = Path(args.audio).expanduser().resolve() if args.audio else None
    if audio_in is not None and not audio_in.is_file():
        raise SystemExit(f"Input audio not found: {audio_in}")

    if args.out_dir:
        out_dir = Path(args.out_dir).expanduser().resolve()
    elif audio_in is not None:
        out_dir = (Path("runs") / audio_in.stem).resolve()
    else:
        raise SystemExit("Provide either an input audio file or --out-dir.")

    full_wav = out_dir / "audio_16k.wav"
    frames = None
    if args.limit_seconds is not None:
        samples = args.limit_seconds * 16000
        if not math.isfinite(samples) or samples < 1:
            parser.error("--limit-seconds must be finite and cover at least one 16 kHz sample")
        frames = int(samples)
        # All stages use existence-based caching, including transcripts and speaker scores.
        seconds = str(args.limit_seconds).removesuffix(".0")
        out_dir = out_dir / "previews" / f"{seconds}s"
        if out_dir.parent.is_symlink() or out_dir.is_symlink():
            raise SystemExit(f"Refusing to use a linked preview directory: {out_dir}")
    to_stderr = args.stdout
    py = sys.executable

    wav_path = out_dir / "audio_16k.wav"
    ctx_path = Path(args.context).expanduser().resolve() if args.context else (out_dir / "context.json")
    if frames is not None and not args.context and not args.rss and not ctx_path.exists():
        ctx_path = full_wav.with_name("context.json")
    tr_path = out_dir / "transcript.json"
    diar_path = out_dir / "diarization.json"
    comb_path = out_dir / "combined.json"
    corr_path = out_dir / "corrected.json"
    edits_path = out_dir / "corrected_edits.json"
    ch_path = out_dir / "chapters.json"
    ffmeta_path = out_dir / "chapters.ffmeta"
    ads_path = out_dir / "ads.json"
    viewer_path = out_dir / "viewer.html"

    tr_backend = normalize_transcribe_backend(args.transcribe_backend)
    args.language = speech_language(tr_backend, args.language)
    tr_model = args.transcribe_model or DEFAULT_TRANSCRIBE_MODELS[tr_backend]
    correction, chapters, ads = resolve_models(args)
    args.adapter, args.model, args.effort = correction
    ch_adapter, ch_model, ch_effort = chapters
    ads_adapter, ads_model, ads_effort = ads

    ordered = [s for s in ALL_STAGES if s in selected]

    if args.dry_run:
        _log(f"Input audio:    {audio_in or '(none — using existing files in out-dir)'}", to_stderr=to_stderr)
        _log(f"Output dir:     {out_dir}", to_stderr=to_stderr)
        _log(f"Selected:       {', '.join(ordered)}", to_stderr=to_stderr)
        if "transcribe" in selected or "diarize" in selected:
            _log(f"  audio prep:   {wav_path} ({'exists' if wav_path.exists() else 'will convert'})", to_stderr=to_stderr)
        if ("correct" in selected or "chapters" in selected or "ads" in selected) and (args.rss or args.context or ctx_path.exists()):
            _log(f"  rss context:  {ctx_path} ({'exists' if ctx_path.exists() else 'will fetch'})", to_stderr=to_stderr)
        if "transcribe" in selected:
            extra = f"/{args.transcribe_quant}" if tr_backend == "cohere-metal" else (f"/{args.transcribe_device}" if args.transcribe_device else "")
            _log(f"  transcribe:   {tr_path} ({tr_model}, backend={tr_backend}{extra}, language={args.language})", to_stderr=to_stderr)
        if "diarize" in selected:
            _log(f"  diarize:      {diar_path} (backend={args.diarize_backend})", to_stderr=to_stderr)
        if "combine" in selected:
            _log(f"  combine:      {comb_path} + {out_dir / 'combined.md'}", to_stderr=to_stderr)
        if "correct" in selected:
            _log(f"  correct:      {corr_path} + {out_dir / 'corrected.md'} ({args.adapter}/{args.model}, effort={args.effort})", to_stderr=to_stderr)
        if "chapters" in selected:
            mode = "blind" if args.blind_chapters else "with-context"
            if args.no_chapter_titles:
                mode += ", no LLM"
                ch_adapter, ch_model = "local", args.chapter_embed_model
            _log(f"  chapters:     {ch_path} + {out_dir / 'chapters.md'} ({args.chapter_method}, {ch_adapter}/{ch_model}, {mode})", to_stderr=to_stderr)
        if "ads" in selected:
            use_llm_ads = bool(args.ads_adapter or args.ads_model or args.ads_effort)
            ads_mode = "heuristic-only" if args.ads_heuristic_only else (f"{ads_adapter}/{ads_model}" if use_llm_ads else "classifier")
            _log(f"  ads:          {ads_path} + {out_dir / 'ads.md'} ({ads_mode}, non-destructive tag)", to_stderr=to_stderr)
        if "viewer" in selected:
            _log(f"  viewer:       {viewer_path}", to_stderr=to_stderr)
        if args.embed_chapters:
            _log(f"  embed:        {out_dir / ((audio_in.stem if audio_in else 'audio') + '_chaptered' + (audio_in.suffix if audio_in else '.mp3'))}", to_stderr=to_stderr)
        return

    total_t0 = time.time()
    root = full_wav.parent
    lock_output(root, locks)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.transcript_out:
        dest = Path(args.transcript_out).expanduser()
        output = dest.resolve()
        if dest.is_symlink() or output == audio_in or (
            (output.parent == root or output.is_relative_to(root / "previews"))
            and output.name.casefold() in (*PREVIEW_RESULTS, "audio_16k.wav", "context.json")
        ):
            raise SystemExit(f"--transcript-out conflicts with an input, link or managed output: {dest}")
    if frames is None:
        detach_preview_results(out_dir)
    check_output_links(out_dir, audio_in, selected)

    # Prerequisite 1: 16 kHz mono WAV (needed when running transcribe or diarize)
    if ("transcribe" in selected or "diarize" in selected) and _need(wav_path, args.force, "audio", to_stderr=to_stderr):
        source = audio_in
        if frames is not None and full_wav.is_file() and (not args.force or audio_in is None):
            _check_wav_link(full_wav, audio_in)
            source = full_wav
        if source is None:
            raise SystemExit(f"Stage requires audio input (or existing {wav_path}), but no audio file was given.")
        if source != wav_path:
            _prepare_audio(source, wav_path, frames, from_cache=source == full_wav, to_stderr=to_stderr)

    check_cached_speech(wav_path, selected, args.force)

    # Prerequisite 2: RSS / Context (needed when running correct, chapters, or ads with RSS)
    has_context = False
    if "correct" in selected or "chapters" in selected or "ads" in selected:
        if args.context:
            has_context = ctx_path.is_file()
        elif args.rss:
            if _need(ctx_path, args.force, "rss", to_stderr=to_stderr):
                rss_src = args.rss if args.rss.startswith(("http://", "https://", "file://")) else str(Path(args.rss).expanduser().resolve())
                cmd = [py, str(PIPELINE_DIR / "rss.py"), rss_src, str(ctx_path)]
                if args.episode:
                    cmd += ["--episode", args.episode]
                _run(cmd, "rss", to_stderr=to_stderr)
            has_context = ctx_path.is_file()
        elif ctx_path.is_file():
            _log(f"[rss] using existing context: {ctx_path}", to_stderr=to_stderr)
            has_context = True

    # Stage 1 & 2: Transcribe + Diarize (parallel when both are due)
    tr_cmd = [
        py,
        str(PIPELINE_DIR / "transcribe.py"),
        str(wav_path),
        str(tr_path),
        "--backend",
        tr_backend,
        "--model",
        tr_model,
        "--quant",
        args.transcribe_quant,
        "--language",
        args.language,
    ]
    if args.batch_size is not None:
        tr_cmd += ["--batch-size", str(args.batch_size)]
    if args.transcribe_device:
        tr_cmd += ["--device", args.transcribe_device]
    diar_cmd = [
        py,
        str(PIPELINE_DIR / "diarize.py"),
        str(wav_path),
        str(diar_path),
        "--backend",
        args.diarize_backend,
    ]
    if args.limit_seconds is not None:
        tr_cmd += ["--limit-seconds", str(args.limit_seconds)]
        diar_cmd += ["--limit-seconds", str(args.limit_seconds)]

    need_tr = "transcribe" in selected and _need(tr_path, args.force, "transcribe", to_stderr=to_stderr)
    need_diar = "diarize" in selected and _need(diar_path, args.force, "diarize", to_stderr=to_stderr)
    if need_tr and need_diar and not args.sequential:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f_tr = pool.submit(_run, tr_cmd, "transcribe", to_stderr=to_stderr)
            f_diar = pool.submit(_run, diar_cmd, "diarize", to_stderr=to_stderr)
            f_diar.result()
            f_tr.result()
    else:
        if need_diar:
            _run(diar_cmd, "diarize", to_stderr=to_stderr)
        if need_tr:
            _run(tr_cmd, "transcribe", to_stderr=to_stderr)

    # Stage 3: Combine
    if "combine" in selected and _need(comb_path, args.force, "combine", to_stderr=to_stderr):
        for req in (tr_path, diar_path):
            if not req.is_file():
                raise SystemExit(f"[combine] missing required input {req} (enable --transcribe/--diarize or run them first)")
        _run([py, str(PIPELINE_DIR / "combine.py"), str(tr_path), str(diar_path), str(comb_path),
              "--smoothing", args.smoothing, "--retry-audio", str(wav_path), "--retry-backend", args.diarize_backend], "combine", to_stderr=to_stderr)

    # Stage 4: Correct
    if "correct" in selected and _need(corr_path, args.force, "correct", to_stderr=to_stderr):
        if not comb_path.is_file():
            raise SystemExit(f"[correct] missing required input {comb_path} (enable --combine or run it first)")
        cmd = [
            py,
            str(PIPELINE_DIR / "correct.py"),
            str(comb_path),
            str(corr_path),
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
        if has_context:
            cmd += ["--context", str(ctx_path)]
        if wav_path.is_file():
            cmd += ["--audio", str(wav_path)]
        _run(cmd, "correct", to_stderr=to_stderr)

    # Stage 5: Chapters
    if "chapters" in selected and _need(ch_path, args.force, "chapters", to_stderr=to_stderr):
        ch_input = corr_path if corr_path.is_file() else comb_path
        if not ch_input.is_file():
            raise SystemExit(f"[chapters] missing required input {corr_path} or {comb_path}")
        cmd = [
            py,
            str(PIPELINE_DIR / "chapterize.py"),
            str(ch_input),
            str(ch_path),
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
        if audio_in and args.limit_seconds is None:
            cmd += ["--audio", str(audio_in)]
        if args.blind_chapters:
            cmd.append("--blind")
        elif has_context:
            cmd += ["--context", str(ctx_path)]
        _run(cmd, "chapters", to_stderr=to_stderr)

    # Stage 6: External Ad Detection & Non-Destructive Tagging
    if "ads" in selected and _need(ads_path, args.force, "ads", to_stderr=to_stderr):
        ads_input = corr_path if corr_path.is_file() else comb_path
        if not ads_input.is_file():
            raise SystemExit(f"[ads] missing required input {corr_path} or {comb_path}")
        use_llm_ads = bool(args.ads_adapter or args.ads_model or args.ads_effort)
        ads_method = "heuristic" if args.ads_heuristic_only else ("hybrid" if use_llm_ads else "classifier")
        cmd = [
            py,
            str(PIPELINE_DIR / "ads.py"),
            str(ads_input),
            str(ads_path),
            "--method",
            ads_method,
            "--embed-model",
            args.chapter_embed_model,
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
        if has_context:
            cmd += ["--context", str(ctx_path)]
        if ch_path.is_file():
            cmd += ["--chapters", str(ch_path)]
        if wav_path.is_file():
            cmd += ["--audio", str(wav_path)]
        if args.ads_heuristic_only:
            cmd.append("--heuristic-only")
        for tag_p in (comb_path, corr_path, ch_path):
            if tag_p.is_file():
                cmd += ["--tag", str(tag_p)]
        _run(cmd, "ads", to_stderr=to_stderr)

    # Stage 7: Viewer
    if "viewer" in selected:
        missing = [p for p in (tr_path, diar_path, comb_path, corr_path, edits_path) if not p.is_file()]
        if missing:
            _log(f"[viewer] skip (missing inputs: {', '.join(p.name for p in missing)})", to_stderr=to_stderr)
        elif _need(viewer_path, args.force, "viewer", to_stderr=to_stderr):
            cmd = [
                py,
                str(PIPELINE_DIR / "build_viewer.py"),
                "--transcript",
                str(tr_path),
                "--diarization",
                str(diar_path),
                "--combined",
                str(comb_path),
                "--corrected",
                str(corr_path),
                "--edits",
                str(edits_path),
                "--out",
                str(viewer_path),
            ]
            if ch_path.is_file():
                cmd += ["--chapters", str(ch_path)]
            if ads_path.is_file():
                cmd += ["--ads", str(ads_path)]
            _run(cmd, "viewer", to_stderr=to_stderr)

    # Optional: Embed chapters into audio copy
    if args.embed_chapters:
        if audio_in is None:
            raise SystemExit("[embed] requires an input audio file")
        if not ffmeta_path.is_file():
            raise SystemExit(f"[embed] missing {ffmeta_path} (enable --chapters first)")
        chaptered = out_dir / f"{audio_in.stem}_chaptered{audio_in.suffix}"
        if _need(chaptered, args.force, "embed", to_stderr=to_stderr):
            ffmpeg = shutil.which("ffmpeg")
            if not ffmpeg:
                raise SystemExit("ffmpeg not found on PATH")
            _run(
                [ffmpeg, "-y", "-i", str(audio_in), "-i", str(ffmeta_path), "-map_metadata", "1", "-codec", "copy", str(chaptered)],
                "embed",
                to_stderr=to_stderr,
            )

    if frames is not None:
        _publish_preview(full_wav.parent, out_dir)
    tr_final_path, tr_final_text = final_transcript_text(out_dir, selected)
    if args.transcript_out and tr_final_text is not None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(tr_final_text)
        _log(f"[transcript] copied {tr_final_path.name} -> {dest}", to_stderr=to_stderr)

    _log(f"\nPipeline complete in {time.time() - total_t0:.1f}s -> {out_dir}", to_stderr=to_stderr)
    for label, p in [
        ("Raw Transcript JSON", tr_path),
        ("Combined Markdown", out_dir / "combined.md"),
        ("Corrected Markdown", out_dir / "corrected.md"),
        ("Chapters Markdown", out_dir / "chapters.md"),
        ("Chapters FFMETADATA", ffmeta_path),
        ("External Ads JSON", ads_path),
        ("Interactive Viewer", viewer_path),
    ]:
        if p.is_file():
            _log(f"  {label:20s} {p}", to_stderr=to_stderr)

    if args.stdout:
        if tr_final_text is None:
            raise SystemExit("No transcript output exists to print to stdout.")
        sys.stdout.write(tr_final_text)


if __name__ == "__main__":
    main()
