# Command-line guide

Use this workflow for resumable runs, batch processing and files you can keep. Run commands from the repository root. The CLI reads an **audio file**. The optional RSS argument supplies metadata for that recording. To browse a feed and download an episode, use the [browser player](browser.md).

## Requirements

- macOS on Apple Silicon for the native Metal backends. For other platforms, check the Transformers backends.
- Python 3.12+ and [`uv`](https://docs.astral.sh/uv/)
- `ffmpeg` and `ffprobe` on `PATH`
- Xcode Command Line Tools (`cc`, `make`) — native Metal binaries in `diarize_c/` and `vendor/cohere-asr.c/` compile automatically on first run
- An optional LLM backend for naming, proofreading, generated chapter titles and ad verification. Local transcription, speaker separation and numbered chapters work without an LLM.

## Setup

```bash
uv sync --locked
```

Model weights (`CohereLabs/cohere-transcribe-2.0` and `nvidia/Nemotron-3-Diarization`) are downloaded automatically from Hugging Face into `~/.cache/huggingface/` on first run.

## Usage

### Start with local speech processing

```bash
uv run python pipeline/run.py episode.mp3 --transcribe --diarize --combine
```

Open `runs/episode/combined.md` for the transcript with numbered speakers. This selection downloads model files as needed and makes no language model calls. Use a separate output directory for each recording. Two audio files with the same stem otherwise share the same cache.

### Preview a single episode

```bash
uv run python pipeline/run.py episode.mp3 --limit-seconds 30 --transcribe --diarize --combine
```

You can still read `runs/episode/combined.md` after a preview in a fresh output directory. The runner links completed stage results there from `runs/episode/previews/30s/`. With an explicit `--out-dir`, the same paths are relative to that directory. The root `audio_16k.wav` is reserved for full audio. Read the short WAV from `previews/30s/audio_16k.wav`.

If existing results occupy the root or the filesystem cannot create symbolic links, the runner prints the preview directory and leaves the existing results alone. For scripts that need a specific duration, read directly from `previews/30s/`. Each duration has its own cache. Repeat the limit to resume it, including for later stages alone. Omit the limit for a full run.

The runner rounds the limit down to whole 16 kHz samples (at least one sample). It reads an existing full WAV when available or stops decoding the source once it has enough samples. Use `--force` with the source file to refresh a preview.

### Resuming safely

The single-episode and batch runners lock each output directory, including its previews. If another job holds the lock, retry after it finishes or use a separate directory. Full and batch runs detach preview links before checking for completed stages. Keep stage outputs and preview directories free of custom symlinks. For a batch-created WAV link, pass the original WAV as input. Choose a separate file for `--transcript-out`.

Older runs may have saved limited transcripts beside full audio. When a readable WAV is available, the runners check `audio_seconds` before reusing speech results for transcription, diarization or combining. A missing or invalid duration or a mismatch over 1 ms stops the run. Use a fresh directory or rerun all required stages with the original audio and `--force`. A matching duration cannot identify a recording. Keep one output directory per recording.

### Full pipeline

The default stages invoke the configured language model. By default the runner calls the Codex CLI with `gpt-6.1-terra`. Make sure your account can use that model or select a different adapter and model below. Depending on the adapter, transcript excerpts and show notes can leave your device. Use public feeds for URL examples. Command history and logs can contain command-line arguments.

Replace the sample filenames and feed URL with your own.

```bash
# Using an RSS feed URL
uv run python pipeline/run.py episode.mp3 \
  --rss https://example.com/feed.xml \
  --episode 42

# Using a local RSS XML file (selects latest episode when --episode is omitted)
uv run python pipeline/run.py episode.mp3 --rss path/to/feed.xml
```

### Selecting and resuming stages

Already-completed stage outputs in `--out-dir` (default `runs/<audio_stem>/`) are automatically skipped unless `--force` is passed.

```bash
# Local GPU stages only (no LLM calls)
uv run python pipeline/run.py episode.mp3 --transcribe --diarize --combine

# Skip specific stages
uv run python pipeline/run.py episode.mp3 --rss feed.xml --no-chapters --no-viewer

# Explicit comma-separated stages
uv run python pipeline/run.py episode.mp3 --stages transcribe,diarize,combine

# Re-run correction + chapters on an existing directory and emit final Markdown
uv run python pipeline/run.py --out-dir runs/episode --rss feed.xml \
  --correct --chapters --force --stdout > episode.md

# Or copy the final transcript to a specific file and mux chapters into an MP3 copy
uv run python pipeline/run.py episode.mp3 --rss feed.xml \
  --transcript-out episode.md --embed-chapters
```

### Choosing backends and models

Run `uv run python pipeline/run.py --list-models` to see speech presets and text providers. The batch runner accepts the same flag. Choose the transcription backend and model separately from the language models. The optional Parakeet and Moondream backends need extra packages.

Cohere 2B and Nano detect the spoken language by default on Metal and Transformers. The single-episode, batch and standalone transcription commands accept `--language auto` or a fixed code such as `--language es`. Cohere CLI commands normalize regional tags such as `pt-BR` to `pt` and reject unsupported overrides. Feed metadata is advisory. If language detection seems uncertain, listen to a sample and supply an explicit code. A batch manifest’s `language` field overrides the command-line setting for that episode. Use `--force` or a fresh output directory to transcribe again with a different setting. Other backends retain their existing defaults.

Cohere supports Arabic (`ar`), Chinese (`zh`), Dutch (`nl`), English (`en`), French (`fr`), German (`de`), Greek (`el`), Italian (`it`), Japanese (`ja`), Korean (`ko`), Polish (`pl`), Portuguese (`pt`), Spanish (`es`) and Vietnamese (`vi`). For other languages, choose a speech model that supports the recording.

Set credentials in the environment that launches the CLI or native player. The player accepts model IDs and keeps endpoints and keys on the server.

| Provider | Setup | Data sent |
| --- | --- | --- |
| `deepgram` | Set `DEEPGRAM_API_KEY` for [prerecorded transcription](https://developers.deepgram.com/docs/pre-recorded-audio). The default model is `nova-3`. | Full recording as mono WAV |
| `ollama` | Start Ollama on port 11434 and choose an installed model tag. | Text to the local Ollama server |
| `openai` or `anthropic` | Set `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`. | Text to the selected API |
| `compatible` | Set `PODCAST_LLM_BASE_URL` to an OpenAI-compatible base such as `http://127.0.0.1:8080/v1`. Set `PODCAST_LLM_API_KEY` if needed. The server must accept chat completions with JSON schema output. | Text to the configured server |
| `codex`, `claude`, `opencode` or `pi` | Install and sign in to the relevant CLI. | Text to the provider used by that CLI |

The full CLI run still defaults to Codex. To match the native player's local defaults, select the stages explicitly. To mix providers, set a model ID for each provider. Chapters inherit the correction model and ads inherit the chapter model until you override them. Changing providers resets the inherited model and effort. Use a fresh output directory or `--force` when comparing models because completed stages are cached.

```bash
# Local transcription, numbered speakers and chapters, no LLM calls
uv run python pipeline/run.py episode.mp3 \
  --stages transcribe,diarize,combine,chapters --no-chapter-titles

# External speech recognition with local speaker separation
uv run python pipeline/run.py episode.mp3 --out-dir runs/remote-speech \
  --transcribe-backend deepgram --transcribe-model nova-3 --transcribe --diarize --combine

# Local speech recognition with independently selected text providers
uv run python pipeline/run.py episode.mp3 --out-dir runs/mixed \
  --adapter ollama --model qwen3.5:latest --speakers-only \
  --chapter-method local-dp --chapter-adapter anthropic --chapter-model claude-sonnet-4-6 \
  --ads-adapter openai --ads-model gpt-5-mini
```

```bash
# Faster / lower-RAM transcription (Cohere Nano Q4 or Cohere 2B Q4)
uv run python pipeline/run.py episode.mp3 \
  --transcribe-model CohereLabs/cohere-transcribe-2.0-nano \
  --transcribe-quant q4

# Alternative ASR backends: cohere-metal | cohere-transformers | parakeet-mlx | moondream | whisper
uv run python pipeline/run.py episode.mp3 --transcribe-backend parakeet-mlx

# Diarization backends: metal | cpu | transformers
uv run python pipeline/run.py episode.mp3 --diarize-backend cpu

# LLM adapter & model overrides (defaults: --adapter codex --model gpt-6.1-terra --effort medium)
uv run python pipeline/run.py episode.mp3 --rss feed.xml \
  --adapter claude --model sonnet --effort medium

# Separate model for chapterization
uv run python pipeline/run.py episode.mp3 --rss feed.xml \
  --chapter-adapter codex --chapter-model gpt-6.2-sol

# Local / offline chapterization (adaptive BGE-small DP + small local LLM titler)
uv run python pipeline/run.py episode.mp3 --rss feed.xml \
  --adapter compatible --model LFM3-1.7B --base-url http://127.0.0.1:8080/v1 \
  --chapter-method local-dp
# Or boundary detection only (zero LLM calls):
uv run python pipeline/chapterize.py runs/episode/combined.json runs/episode/chapters.json --method local-dp --no-titles

# External ad detection & non-destructive tagging (separate model or standalone)
uv run python pipeline/run.py --out-dir runs/episode --rss feed.xml \
  --ads --ads-adapter compatible --ads-model LFM3-1.7B --base-url http://127.0.0.1:8080/v1
```

## Batch processing

The batch runner keeps the Metal recognizer loaded across episodes. By default it uses one worker for the 2B model and two for Nano. While the GPU transcribes, the CPU can prepare audio, fetch metadata and separate speakers. Later stages can process a finished episode while the next one transcribes.

Each output directory uses one file descriptor for its lock until the batch finishes. Before changing cached results or starting a stage, the runner checks that it can also open the descriptors needed for worker pipes and file I/O. If it runs out, it releases the locks. Retry with a smaller manifest, fewer workers or a higher open-file limit.

```bash
# Process multiple audio files
uv run python pipeline/batch.py ep1.mp3 ep2.mp3 ep3.mp3 --out-root runs/batch

# Scan a directory of audio files (local GPU/CPU stages only)
uv run python pipeline/batch.py --dir ~/Downloads/podcasts --out-root runs/batch \
  --transcribe --diarize --combine --summary-out runs/batch/summary.json

# Process a JSON manifest ([{"audio", "slug"?, "out_dir"?, "rss"?, "episode"?, "context"?, "language"?}])
uv run python pipeline/batch.py --manifest jobs.json --out-root runs/batch
```

## Output files (`runs/<episode>/`)

| File | Description |
|---|---|
| `audio_16k.wav` | 16 kHz mono PCM WAV shared by transcription and diarization |
| `context.json` | Extracted show metadata and episode show notes from RSS |
| `transcript.json` | Canonical ASR words with start/end timestamps |
| `diarization.json` + `diarization_probs.npy` | Speaker segments and 10 ms frame probabilities (8 speakers) |
| `combined.json` / `combined.md` | Diarized speaker turns before LLM naming/correction |
| `corrected.json` / `corrected.md` / `corrected_edits.json` | Named, proofread transcript + full edit audit log |
| `chapters.json` / `chapters.md` / `chapters.ffmeta` | Podcasting 2.0 chapters, Markdown summary, and FFmpeg chapter file |
| `ads.json` / `ads.md` | Detected external ads (also tagged non-destructively onto `combined.json`, `corrected.json`, and `chapters.json`) |
| `viewer.html` | Self-contained interactive HTML viewer |

## Utilities

- `pipeline/compare_transcripts.py` — word-level disagreement (WER) comparison between two `transcript.json` outputs (`uv run --with jiwer python pipeline/compare_transcripts.py a.json b.json`).
- `pipeline/eval_chapters.py` — evaluates generated `chapters.json` against ground-truth JSON or embedded MP3 chapters via `ffprobe`.

## Standalone single-episode player

For a separate MP3 hosted over HTTP or HTTPS, the player asks the browser to preload only metadata when the listener enables data saving. This can leave less audio buffered if the connection drops before playback. For offline listening, download the folder and open `index.html` locally.

To package a completed episode with its generated chapters and aligned transcript, run the following from the project root with FFmpeg installed.

```bash
uv run python pipeline/build_player.py runs/podcasts/example runs/podcast-transcriber --inline-audio
```

The source directory must contain `episode.mp3`, `base/corrected.json` and `base/chapters.json`. Open the resulting `index.html` with its companion files alongside it. The player needs no model downloads or server. Use a dedicated output folder and review the episode notes before sharing. For short episodes, `--inline-audio` embeds a 40 kbps mono MP3 so seeking works on hosts without byte ranges. Omit it to keep the original audio as a separate file.

To speed up transcript and chapter edits, inline builds keep one stripped MP3 with a checksum in the source run’s `base/.inline-audio`. The builder checks the source bytes, encoding options, FFmpeg version and cached audio before reuse. Delete this file to force a fresh encode or reclaim space. Read-only runs can still export a player.

## Measuring preview preparation

To measure preparation alone with a synthetic ten-minute recording, run the following from the repository root. The first decode reproduces the old full conversion. The second uses the 30-second cap and verifies the PCM against the full decode.

```bash
uv run python - <<'PY'
import subprocess, sys, tempfile, time, wave
from pathlib import Path
sys.path.insert(0, "pipeline")
from run import _prepare_audio

with tempfile.TemporaryDirectory() as folder:
    source = Path(folder) / "tone.mp3"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    "sine=frequency=440:duration=600", str(source)], check=True)
    samples = []
    for name, frames in [("full", None), ("preview", 30 * 16000)]:
        wav = source.with_name(name + ".wav")
        start = time.perf_counter()
        _prepare_audio(source, wav, frames, to_stderr=True)
        print(name, time.perf_counter() - start, "seconds,", wav.stat().st_size, "bytes")
        with wave.open(str(wav)) as stream:
            if frames:
                assert stream.getnframes() == frames
            samples.append(stream.readframes(30 * 16000))
    assert samples[0] == samples[1]
PY
```
