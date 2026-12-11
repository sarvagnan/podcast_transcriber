# podcast-transcripts

A local-first podcast transcription, speaker diarization, show-notes correction, and automatic chapterization pipeline optimized for Apple Silicon (Metal), plus a 100% client-side WebGPU browser prototype.

## Pipeline Overview

Given a podcast audio file and its RSS feed (URL or local XML), `pipeline/run.py` runs seven resumable stages into `runs/<episode>/`:

1. **Transcribe (`pipeline/transcribe.py`)** — Word-level transcription with 10 ms timestamps. Defaults on Apple Silicon to a native C/Metal build of **Cohere Transcribe 2.0 (2B)** with load-time `Q8_0` quantization and batched chunk decoding (`--chunk-batch 4` default in `vendor/cohere-asr.c/`), with pluggable backends for `cohere-transformers`, `parakeet-mlx`, `moondream`, and `whisper`.
2. **Diarize (`pipeline/diarize.py`)** — 8-speaker overlapping-speech diarization at 10 ms resolution using **NVIDIA Nemotron-3-Diarization** via a native C/Metal engine (`diarize_c/diarize_metal`, reading Hugging Face `.safetensors` directly), with CPU/Accelerate and `transformers` fallbacks. Runs in parallel with transcription.
3. **Combine (`pipeline/combine.py`)** — Aligns ASR words to 10 ms speaker probability frames and applies sentence-level majority smoothing to eliminate 1–2 word speaker flickers.
4. **Correct (`pipeline/correct.py`)** — Two-stage structured LLM pass grounded in podcast info and episode show notes (`pipeline/rss.py`):
   - **Stage 1 (Speaker ID):** maps `Speaker 0, 1, …` to real host/guest names (or music/clip labels).
   - **Stage 2 (Proofreading):** runs concurrent ~2,000-word chunks returning verbatim find/replace JSON edits rather than rewriting text, preserving word timestamps and logging every applied/rejected edit.
5. **Chapterize (`pipeline/chapterize.py`)** — Generates Podcasting 2.0 chapters (`chapters.json`), FFmpeg metadata (`chapters.ffmeta`), and Markdown (`chapters.md`), snapping each chapter boundary to exact word-level timestamps. Supports both whole-episode LLM chapterization (`--method llm`, default) and a local/offline adaptive-$\lambda$ embedding DP mode (`--method local-dp`: `BAAI/bge-small-en-v1.5` optimal topic segmentation with per-episode variance calibration + monotonic density search, followed by per-chapter small-LLM titling).
6. **External Ad Detection (`pipeline/ads.py`)** — Detects external advertisements only (`sponsor_read` host reads and `dai_ad` dynamically inserted commercials / other-podcast cross-promos, excluding house promos, intro billboards, jokes, and editorial talk) via a two-stage sentence-level candidate proposer (RSS show-notes sponsors + orphan diarization speakers + lexical/CTA cues + 16 kHz loudness jumps) followed by strict-JSON LLM verification, and non-destructively tags `combined.json`, `corrected.json`, and `chapters.json` while emitting `ads.json` / `ads.md`.
7. **Interactive Viewer (`pipeline/build_viewer.py`)** — Builds a single self-contained HTML viewer (`viewer.html`) comparing raw transcript, diarization timeline, combined turns, inline diff-highlighted corrections, clickable chapters, and external ad badges with a **Hide ads** toggle.

## Requirements

- macOS on Apple Silicon (recommended for Metal backends; CPU/`transformers` backends work cross-platform)
- Python 3.12+ and [`uv`](https://docs.astral.sh/uv/)
- `ffmpeg` and `ffprobe` on `PATH`
- Xcode Command Line Tools (`cc`, `make`) — native Metal binaries in `diarize_c/` and `vendor/cohere-asr.c/` compile automatically on first run
- An LLM backend for `correct` and `chapters` (supported adapters in `pipeline/adapters.py`: `codex`, `claude`, `opencode`, `pi`, `ollama`, `openai`, `anthropic`)

## Setup

```bash
uv sync
```

Model weights (`CohereLabs/cohere-transcribe-2.0` and `nvidia/Nemotron-3-Diarization`) are downloaded automatically from Hugging Face into `~/.cache/huggingface/` on first run.

## Usage

### Full Pipeline

```bash
# Using an RSS feed URL
uv run python pipeline/run.py episode.mp3 \
  --rss https://example.com/feed.xml \
  --episode 42

# Using a local RSS XML file (selects latest episode when --episode is omitted)
uv run python pipeline/run.py episode.mp3 --rss path/to/feed.xml
```

### Stage Selection & Resuming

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

### Choosing Backends & Models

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
  --chapter-method local-dp --chapter-adapter openai --chapter-model LFM3-1.7B
# Or boundary detection only (zero LLM calls):
uv run python pipeline/chapterize.py runs/episode/combined.json --method local-dp --no-titles

# External ad detection & non-destructive tagging (separate model or standalone)
uv run python pipeline/run.py --out-dir runs/episode --rss feed.xml \
  --ads --ads-adapter openai --ads-model LFM3-1.7B --base-url http://127.0.0.1:8080/v1
```

### Multi-Episode Batch Processing (`pipeline/batch.py`)

For processing multiple episodes, `pipeline/batch.py` overlaps three independent hardware lanes:
- **Metal GPU ASR lane:** persistent `cohere_asr_metal --batch` worker(s) (default `1` for 2B, `2` for Nano) that load the model once and transcribe episodes back-to-back with chunk batching (`B=4`) and automatic crash recovery.
- **CPU prep & diarization lane:** `ffmpeg` WAV conversion, RSS context fetching, and CPU/Accelerate diarization (`diarize_c/diarize`) running off-GPU so it finishes inside the ASR window with zero Metal contention.
- **Post / LLM lane:** concurrent `combine.py` → `correct.py` → `chapterize.py` → `build_viewer.py` on finished episodes while the GPU transcribes the next episode.

```bash
# Process multiple audio files
uv run python pipeline/batch.py ep1.mp3 ep2.mp3 ep3.mp3 --out-root runs/batch

# Scan a directory of audio files (local GPU/CPU stages only)
uv run python pipeline/batch.py --dir ~/Downloads/podcasts --out-root runs/batch \
  --transcribe --diarize --combine --summary-out runs/batch/summary.json

# Process a JSON manifest ([{"audio", "slug"?, "out_dir"?, "rss"?, "episode"?, "context"?, "language"?}])
uv run python pipeline/batch.py --manifest jobs.json --out-root runs/batch
```

### Output Layout (`runs/<episode>/`)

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

### Standalone Utilities

- `pipeline/compare_transcripts.py` — word-level disagreement (WER) comparison between two `transcript.json` outputs (`uv run --with jiwer python pipeline/compare_transcripts.py a.json b.json`).
- `pipeline/eval_chapters.py` — evaluates generated `chapters.json` against ground-truth JSON or embedded MP3 chapters via `ffprobe`.

## Measured Performance (Apple M2, 24 GiB RAM)

- **Native pipeline (Cohere Metal with batched chunk decoding `B=4` + `64×32` GEMM):**
  - **Cohere 2B `Q8_0` (`cohere_asr_metal`):** **21–23× RT** cold (~193s for a 1h 08m episode, ~15–19× RT thermally sustained), `630–674 tok/s` decode, 0/12,606 word & 0.000s timestamp diff vs. `B=1` baseline.
  - **Cohere Nano `Q4_0` (`cohere_asr_metal`):** **76–80× RT** cold (51.3s for a 1h 08m episode; ~56× RT thermally sustained with `2` workers), `1,150–1,297 tok/s` decode, 1.23 GB peak RAM, 2.17% aggregate word disagreement vs. 2B `Q8_0` across 26 episodes.
  - **Nemotron-3 (`diarize_metal` / `diarize` CPU):** ~140–240× RT on Metal (269 MB peak RAM); ~40–74× RT on CPU/Accelerate (finishes completely hidden inside 2B ASR during `pipeline/batch.py` runs).
  - **3-episode pipelined batch (`pipeline/batch.py`, 21.7 min total, 2B `Q8_0` + CPU diarize + combine):** 66.7s total wall time (**19.5× effective end-to-end RT** including cold model load, zero reloads).
  - **Local adaptive-$\lambda$ DP chapterization (`--chapter-method local-dp`, `BAAI/bge-small-en-v1.5`):** ~1.3s/episode for boundary detection (**50.7% F1** on 5 embedded-chapter shows; **45.3% F1 @30s / 53.3% F1 @60s** across 26 episodes / 26.05h); ~27.5s total for a 1h 08m episode when paired with local `LFM3-1.7B` per-chapter titling (full 26-episode corpus in 4m 45s, 329× RT).
- **Browser WebGPU prototype (`web/`, tested live on a 1h 08m episode):**
  - **Cohere Nano Q4 + `align.onnx` (WebGPU):** ~43× RT (94s for 1h 08m, 3.58% diff WER vs. native 2B Q8).
  - **Nemotron-3 FP32 (WebGPU `step.onnx`):** ~82× RT (50s for 1h 08m; WASM INT8 fallback runs ~10–14× RT).
  - **Speaker ID + Chapters + External Ads (WebLLM `Qwen3-1.7B-q4f16_1-MLC` + `Xenova/bge-small-en-v1.5` `q8` WASM in dedicated Web Workers):** ~19–20 tok/s, ~1.5–2s warm cache load, strict JSON Schema via xgrammar; Speaker ID, per-chapter titling, and external ad verification all share a single WebLLM load before terminating cleanly.
  - **End-to-end 1h 08m episode in one tab (through Speaker ID):** ~3m 05s (~22× RT), peak JS heap 554 MB (dropping to 370 MB after worker termination).

## Client-Side Browser Prototype (`web/`)

`web/` runs **Audio Decode → Cohere Nano Q4 WebGPU (+ 10 ms alignment) → Nemotron-3 Diarization (WebGPU FP32 or WASM INT8) → Combine → Speaker ID, Adaptive BGE-small DP Chapters & External Ad Tagging (dedicated WASM + WebLLM Web Workers)** entirely inside a browser tab with inline speaker/chapter editing, clickable chapter/ad jumps, non-destructive `AD` badges with a **Hide ads** toggle, 5-second audio preview clips, Markdown export, `ads.json`, and Podcasting 2.0 `chapters.json` download.

### Running Locally

1. Start the COOP/COEP local dev server:

```bash
python3 web/serve.py --port 8765
```

2. Open `http://localhost:8765/` in Chrome/Edge (with WebGPU enabled), choose any local audio file and RSS XML (or paste an RSS URL, or pick from local episodes under `runs/podcasts/` via `/api/samples`), and click **Run Browser Pipeline**. On `localhost`, models load from `~/.cache/huggingface/hub/` if present and automatically fall back to Hugging Face CDN (cached in OPFS on first run).

### Deploying to Cloudflare Pages

`web/` is under 1 MB total and deploys directly to Cloudflare Pages via `wrangler.toml`, `web/_headers` (COOP/COEP `credentialless` for `SharedArrayBuffer` + threaded WASM), and `functions/api/rss.js` (CORS-safe RSS URL proxy at `/api/rss?url=...`).

```bash
npx wrangler pages deploy
```

Or connect the Git repo in the Cloudflare Pages dashboard with **Build command** empty and **Build output directory** set to `web`. All ONNX weights (Cohere Nano Q4, Nemotron-3, BGE-small, and WebLLM) load directly from Hugging Face / CDN and cache in browser storage (OPFS / Cache API). To serve the ONNX weights from your own Cloudflare R2 bucket instead, pass `?modelsBase=https://your-r2-domain/` (or `?asrBase=...&diarBase=...`, or set `window.MODEL_CONFIG`).

## Repository Layout

```text
diarize_c/              Native C/Metal & Accelerate engine for Nemotron-3-Diarization
functions/              Cloudflare Pages Functions (CORS-safe /api/rss proxy)
pipeline/               Python CLI orchestration, ASR/diarize wrappers, LLM adapters, viewer
vendor/cohere-asr.c/    Vendored cohere-asr.c with Q8_0 / Q4_0 Metal quantization & batched chunk decoding
web/                    Client-side WebGPU browser prototype (ONNX Runtime Web + WebLLM + _headers)
```

## Credits & Upstream Projects

- [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) & `cohere-transcribe-2.0-nano`
- [nvidia/Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) (OpenMDW-1.1)
- [antirez/cohere-asr.c](https://github.com/antirez/cohere-asr.c) (vendored in `vendor/cohere-asr.c/`)
- [rjwittams/earshot](https://github.com/rjwittams/earshot) & `rjwittams/cohere-transcribe-2-nano-onnx-q4` (Apache-2.0, browser ASR & alignment modules in `web/asr/`)
- [NealCaren/Nemotron-3-Diarization-ONNX](https://huggingface.co/NealCaren/Nemotron-3-Diarization-ONNX) (browser ONNX diarization graphs)
- [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) & [Xenova/bge-small-en-v1.5](https://huggingface.co/Xenova/bge-small-en-v1.5) (MIT, local & browser chapter boundary embeddings)
- [@mlc-ai/web-llm](https://github.com/mlc-ai/web-llm) & [@huggingface/transformers](https://github.com/huggingface/transformers.js)
