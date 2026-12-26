"""Pluggable podcast transcription with word-level timestamps.

Supports local and external ASR backends behind a single canonical JSON contract:
  {"model", "backend", "audio_seconds", "wall_seconds", "text", "words": [{"text", "start", "end"}]}

Built-in backends:
  - cohere-metal         (default on arm64 macOS; alias: metal)
                         Native C/Metal Cohere Transcribe 2 (Q8_0 / Q4_0 / FP16) in vendor/cohere-asr.c/
  - cohere-transformers  (alias: transformers)
                         PyTorch/transformers Cohere Transcribe 2 on MPS/CUDA/CPU
  - parakeet-mlx         NVIDIA Parakeet TDT v3/v2 on Apple Silicon via parakeet-mlx
  - moondream            Moondream Photon (parakeet-ultra / parakeet-redux) on MPS/CPU
  - whisper              HuggingFace Whisper seq2seq (e.g. TheStageAI/thewhisper-large-v3-turbo)
  - deepgram             Remote transcription, sends WAV audio to Deepgram

Adding a new ASR backend only requires implementing a function taking
`(wav_path: str, duration: float, args) -> dict` and registering it in `BACKEND_REGISTRY`.
"""

import argparse
import json
import os
import platform
import subprocess
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
COHERE_C_DIR = REPO_ROOT / "vendor" / "cohere-asr.c"

BACKEND_ALIASES = {
    "metal": "cohere-metal",
    "transformers": "cohere-transformers",
}

DEFAULT_MODELS = {
    "cohere-metal": "CohereLabs/cohere-transcribe-2.0",
    "cohere-transformers": "CohereLabs/cohere-transcribe-2.0",
    "parakeet-mlx": "mlx-community/parakeet-tdt-0.6b-v3",
    "moondream": "moondream/parakeet-ultra",
    "whisper": "TheStageAI/thewhisper-large-v3-turbo",
    "deepgram": "nova-3",
}

TRANSCRIBE_BACKENDS = tuple(DEFAULT_MODELS.keys())
TRANSCRIBE_BACKEND_CHOICES = TRANSCRIBE_BACKENDS + tuple(BACKEND_ALIASES.keys())
COHERE_LANGUAGES = ("ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh")


def speech_language(backend, language):
    if not language:
        return default_language(backend)
    if not backend.startswith("cohere-"):
        return language
    code = str(language).strip().lower().replace("_", "-").split("-")[0]
    if code not in ("auto", *COHERE_LANGUAGES):
        raise SystemExit(f"Unsupported Cohere language {language!r}. Choose auto, a supported language or another backend.")
    return code


def add_language_argument(parser):
    parser.add_argument("--language", help="Speech language code (e.g. fr) or auto. Defaults to auto for Cohere, en otherwise.")


def default_language(backend: str) -> str:
    return "auto" if backend in ("cohere-metal", "cohere-transformers") else "en"


def default_transcribe_backend() -> str:
    return "cohere-metal" if (platform.system() == "Darwin" and platform.machine() == "arm64") else "cohere-transformers"


def normalize_backend(name: str) -> str:
    return BACKEND_ALIASES.get(name, name)


def resolve_model_dir(model_id: str) -> Path:
    path = Path(model_id)
    if path.is_dir():
        return path

    from huggingface_hub import snapshot_download

    try:
        return Path(snapshot_download(model_id, local_files_only=True))
    except Exception:
        return Path(snapshot_download(model_id))


def ensure_cohere_c_binary(target: str = "cohere_asr_metal") -> Path:
    binary = COHERE_C_DIR / target
    if not binary.is_file():
        make_target = "metal" if target == "cohere_asr_metal" else "blas"
        subprocess.run(["make", "-C", str(COHERE_C_DIR), "-j", make_target], check=True)
    return binary


def _prepare_wav(audio_path: str, limit_seconds: float | None) -> tuple[str, float, Path | None]:
    """Return `(wav_path, duration_s, temp_file_to_cleanup)` slicing WAV when --limit-seconds is set."""
    import soundfile as sf

    info = sf.info(audio_path)
    if limit_seconds is None or limit_seconds >= info.duration:
        return audio_path, float(info.duration), None

    stop = int(limit_seconds * info.samplerate)
    waveform, sample_rate = sf.read(audio_path, stop=stop, dtype="int16")
    with tempfile.NamedTemporaryFile(prefix="pod-tr-", suffix=".wav", delete=False) as tf:
        tmp_wav = Path(tf.name)
    try:
        sf.write(str(tmp_wav), waveform, sample_rate, subtype="PCM_16")
    except BaseException:
        tmp_wav.unlink(missing_ok=True)
        raise
    return str(tmp_wav), len(waveform) / sample_rate, tmp_wav


def _merge_subword_tokens(tokens: list[tuple[str, float, float]]) -> list[dict]:
    """Merge SentencePiece-style subword tokens (leading space starts new word) into whole words."""
    words: list[dict] = []
    for text, start, end in tokens:
        if not text:
            continue
        starts_new = text[0].isspace() or not words
        piece = text.strip()
        if not piece:
            continue
        if starts_new:
            words.append({"text": piece, "start": round(start, 2), "end": round(end, 2)})
        else:
            words[-1]["text"] += piece
            words[-1]["end"] = round(max(words[-1]["end"], end), 2)
    return words


def _segments_to_words(segments: list[dict]) -> list[dict]:
    """Interpolate word-level timestamps proportionally across short sentence segments."""
    words: list[dict] = []
    for seg in segments:
        seg_text = (seg.get("text") or "").strip()
        if not seg_text:
            continue
        seg_start = float(seg.get("start", 0.0))
        seg_end = max(seg_start, float(seg.get("end", seg_start)))
        if isinstance(seg.get("words"), list) and seg["words"]:
            for w in seg["words"]:
                wt = (w.get("text") or w.get("word") or "").strip()
                if wt:
                    words.append({
                        "text": wt,
                        "start": round(float(w.get("start", seg_start)), 2),
                        "end": round(float(w.get("end", seg_end)), 2),
                    })
            continue
        toks = seg_text.split()
        total_chars = max(1, sum(len(t) for t in toks))
        cursor = 0
        span = seg_end - seg_start
        for tok in toks:
            s = seg_start + span * (cursor / total_chars)
            cursor += len(tok)
            e = seg_start + span * (cursor / total_chars)
            words.append({"text": tok, "start": round(s, 2), "end": round(e, 2)})
    return words


# ---- Backends ----

def run_cohere_metal(wav_in: str, duration: float, args) -> dict:
    binary = ensure_cohere_c_binary("cohere_asr_metal")
    model_dir = resolve_model_dir(args.model)

    chunk_batch = max(1, min(16, int(args.batch_size)))
    cmd = [
        str(binary),
        "-d",
        str(model_dir),
        "-i",
        wav_in,
        "--language",
        args.language,
        "--chunk-batch",
        str(chunk_batch),
        "--timestamps",
        "--silent",
    ]
    if args.clean:
        cmd.append("--clean")

    env = os.environ.copy()
    if args.quant != "fp16":
        env["COHERE_QUANT"] = args.quant
    else:
        env.pop("COHERE_QUANT", None)

    started = time.time()
    proc = subprocess.run(cmd, check=True, text=True, capture_output=True, env=env)
    elapsed = time.time() - started

    raw = json.loads(proc.stdout)
    audio_s = float(raw.get("audio_s", duration))
    words = [
        {"text": str(w[0]), "start": round(float(w[1]), 2), "end": round(float(w[2]), 2)}
        for w in raw.get("words", [])
    ]
    text = raw.get("text") or " ".join(w["text"] for w in words)
    return {
        "model": args.model,
        "backend": f"cohere-metal/{args.quant}",
        "quant": args.quant,
        "chunk_batch": chunk_batch,
        "audio_seconds": audio_s,
        "wall_seconds": round(elapsed, 2),
        "inference_seconds": round(float(raw.get("wall_ms", 0.0)) / 1000.0, 2),
        "text": text,
        "words": words,
    }


def _join_chunks(texts, language):
    """Only the trimmed boundaries between independently decoded chunks need a separator."""
    parts = []
    for text in texts:
        if not text:
            continue
        if parts:
            continuous = language in ("zh", "ja")
            if language is None:
                # Mirror the processor's script choice for automatic language mode.
                letters = [c for c in text if c.isalpha()]
                continuous = sum("\u3040" <= c <= "\u30ff" or "\u3400" <= c <= "\u9fff" or
                                 "\U00020000" <= c <= "\U0002fa1f" for c in letters) * 2 > len(letters)
            if not continuous:
                parts.append(" ")
        parts.append(text)
    return "".join(parts)


def run_cohere_transformers(wav_in: str, duration: float, args) -> dict:
    import soundfile as sf
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    waveform, sample_rate = sf.read(wav_in, dtype="float32")
    assert sample_rate == 16000 and waveform.ndim == 1, "expected 16 kHz mono"
    audio_s = len(waveform) / sample_rate

    device = args.device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(args.model, device_map=device)
    print(f"model on {model.device} as {model.dtype}", flush=True)

    chunks = processor.feature_extractor._split_audio_chunks_energy(torch.from_numpy(waveform))
    offsets, start = [], 0
    for chunk in chunks:
        offsets.append(start / sample_rate)
        start += chunk.shape[0]
    print(f"{audio_s:.0f}s of audio in {len(chunks)} chunks", flush=True)

    # Cohere v2 uses None for automatic decoding and script-aware word alignment.
    language = None if args.language == "auto" else args.language
    words, texts = [], []
    started = time.time()
    for b in range(0, len(chunks), args.batch_size):
        batch = [c.numpy() for c in chunks[b : b + args.batch_size]]
        inputs = processor.apply_transcription_request(batch, language=language)
        inputs = inputs.to(model.device, dtype=model.dtype)
        with torch.inference_mode():
            outputs = model.generate(**inputs, return_alignment_logits=True)
        transcripts = processor.decode(outputs.sequences, skip_special_tokens=True)
        aligned = processor.align_word_timestamps(
            transcripts, outputs.alignment_logits, inputs["attention_mask"], language=language
        )
        for i, chunk_result in enumerate(aligned):
            offset = offsets[b + i]
            texts.append(chunk_result["text"])
            for word in chunk_result["chunks"]:
                s, e = word["timestamp"]
                words.append({"text": word["text"], "start": round(offset + s, 2), "end": round(offset + e, 2)})
            if chunk_result.get("unaligned_words"):
                print(f"chunk {b + i}: {len(chunk_result['unaligned_words'])} unaligned words")
        done = min(b + args.batch_size, len(chunks))
        elapsed = time.time() - started
        print(f"{done}/{len(chunks)} chunks, {elapsed:.0f}s elapsed, {offsets[done - 1] / elapsed:.1f}x realtime", flush=True)

    elapsed = time.time() - started
    return {
        "model": args.model,
        "backend": "cohere-transformers",
        "audio_seconds": audio_s,
        "wall_seconds": round(elapsed, 2),
        "text": _join_chunks(texts, language),
        "words": words,
    }


def run_parakeet_mlx(wav_in: str, duration: float, args) -> dict:
    try:
        import mlx.core as mx
        from parakeet_mlx import from_pretrained
    except ImportError as exc:
        raise SystemExit(
            f"parakeet-mlx backend requires `parakeet-mlx` ({exc}). Install with: uv pip install parakeet-mlx"
        ) from exc

    started = time.time()
    model = from_pretrained(args.model)
    t_inf = time.time()
    res = model.transcribe(wav_in, chunk_duration=120.0, overlap_duration=15.0)
    mx.eval()
    inf_s = time.time() - t_inf
    elapsed = time.time() - started

    raw_tokens = []
    for sent in getattr(res, "sentences", []) or []:
        for tok in getattr(sent, "tokens", []) or []:
            raw_tokens.append((getattr(tok, "text", ""), float(tok.start), float(tok.end)))
    words = _merge_subword_tokens(raw_tokens)
    text = (getattr(res, "text", "") or " ".join(w["text"] for w in words)).strip()
    return {
        "model": args.model,
        "backend": "parakeet-mlx",
        "audio_seconds": duration,
        "wall_seconds": round(elapsed, 2),
        "inference_seconds": round(inf_s, 2),
        "text": text,
        "words": words,
    }


def run_moondream(wav_in: str, duration: float, args) -> dict:
    try:
        import moondream as md
    except ImportError as exc:
        raise SystemExit(
            f"moondream backend requires `moondream>=2.4.1` ({exc}). Install with: uv pip install 'moondream>=2.4.1'"
        ) from exc

    started = time.time()
    kwargs = {"device": args.device} if args.device else {}
    with md.photon(args.model, **kwargs) as speech:
        t_inf = time.time()
        res = speech.transcribe(audio=wav_in)
        inf_s = time.time() - t_inf
    elapsed = time.time() - started

    text = (res.get("text") or "").strip() if isinstance(res, dict) else str(res).strip()
    segments = res.get("segments", []) if isinstance(res, dict) else []
    words = _segments_to_words(segments)
    return {
        "model": args.model,
        "backend": f"moondream/{args.device or 'auto'}",
        "audio_seconds": duration,
        "wall_seconds": round(elapsed, 2),
        "inference_seconds": round(inf_s, 2),
        "text": text,
        "words": words,
    }


def run_whisper(wav_in: str, duration: float, args) -> dict:
    import soundfile as sf
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

    device = args.device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device in ("mps", "cuda") else torch.float32

    started = time.time()
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        args.model, dtype=dtype, low_cpu_mem_usage=True, use_safetensors=True
    ).to(device)
    pipe = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        dtype=dtype,
        device=device,
    )
    audio, sr = sf.read(wav_in, dtype="float32")
    t_inf = time.time()
    # Note: return_timestamps="word" hangs on PyTorch MPS for Whisper; use segment timestamps on MPS.
    ts_mode = True if device == "mps" else "word"
    gen_kwargs = {"language": args.language} if args.language and args.language != "auto" else {}
    res = pipe(
        {"array": audio, "sampling_rate": sr},
        chunk_length_s=30,
        batch_size=args.batch_size,
        return_timestamps=ts_mode,
        generate_kwargs=gen_kwargs,
    )
    if device == "mps":
        torch.mps.synchronize()
    inf_s = time.time() - t_inf
    elapsed = time.time() - started

    segs = []
    for ch in res.get("chunks", []):
        ts = ch.get("timestamp") or (0.0, 0.0)
        s = float(ts[0]) if ts[0] is not None else 0.0
        e = float(ts[1]) if ts[1] is not None else s
        segs.append({"text": ch.get("text", ""), "start": s, "end": e})
    words = _segments_to_words(segs)
    return {
        "model": args.model,
        "backend": f"whisper/{device}",
        "audio_seconds": duration,
        "wall_seconds": round(elapsed, 2),
        "inference_seconds": round(inf_s, 2),
        "text": (res.get("text") or "").strip(),
        "words": words,
    }


def run_deepgram(wav_in: str, duration: float, args) -> dict:
    """Stream the prepared WAV to the prerecorded API and keep word timestamps."""
    import http.client
    from urllib.parse import urlencode

    key = os.environ.get("DEEPGRAM_API_KEY")
    if not key:
        raise SystemExit("Set DEEPGRAM_API_KEY to use remote Deepgram transcription.")
    query = {"model": args.model, "punctuate": "true"}
    if args.language == "auto":
        query["detect_language"] = "true"
    else:
        query["language"] = args.language
    started = time.monotonic()
    conn = http.client.HTTPSConnection("api.deepgram.com", timeout=900)
    try:
        with open(wav_in, "rb") as audio:
            conn.request("POST", "/v1/listen?" + urlencode(query), body=audio, headers={
                "Content-Type": "audio/wav", "Content-Length": str(os.fstat(audio.fileno()).st_size),
                "Authorization": "Token " + key,
            })
        response = conn.getresponse()
        if response.status != 200:
            raise SystemExit(f"Deepgram returned HTTP {response.status}. Check the model, API key and account limits.")
        result = json.load(response)["results"]["channels"][0]["alternatives"][0]
        words = [{"text": w.get("punctuated_word") or w["word"], "start": w["start"], "end": w["end"]}
                 for w in result["words"]]
    finally:
        conn.close()
    return {"model": args.model, "backend": "deepgram", "audio_seconds": duration,
            "wall_seconds": round(time.monotonic() - started, 2),
            "text": result["transcript"], "words": words}


BACKEND_REGISTRY = {
    "cohere-metal": run_cohere_metal,
    "cohere-transformers": run_cohere_transformers,
    "parakeet-mlx": run_parakeet_mlx,
    "moondream": run_moondream,
    "whisper": run_whisper,
    "deepgram": run_deepgram,
}


def main():
    parser = argparse.ArgumentParser(description="Transcribe a 16 kHz mono WAV with pluggable ASR backends")
    parser.add_argument("audio", help="16 kHz mono WAV")
    parser.add_argument("out", help="Output JSON")
    parser.add_argument(
        "--backend",
        choices=TRANSCRIBE_BACKEND_CHOICES,
        default=default_transcribe_backend(),
        help="ASR backend (default: cohere-metal on Apple Silicon)",
    )
    parser.add_argument("--model", help="Model repo ID or local path (defaults to the backend's recommended model)")
    parser.add_argument("--quant", choices=["fp16", "q8", "q4"], default="q8", help="Weight precision for cohere-metal (default: q8)")
    parser.add_argument("--device", help="Optional device override (e.g. mps, cpu, cuda)")
    add_language_argument(parser)
    parser.add_argument("--clean", action="store_true", help="Enable Cohere disfluency-removal mode (cohere-metal)")
    parser.add_argument("--batch-size", type=int, default=None, help="Chunk batch size (default: 4 for cohere-metal, 8 for transformers/whisper)")
    parser.add_argument("--limit-seconds", type=float, help="Only transcribe the first N seconds")
    args = parser.parse_args()

    backend = normalize_backend(args.backend)
    args.backend = backend
    args.language = speech_language(backend, args.language)
    if args.batch_size is None:
        args.batch_size = 4 if backend == "cohere-metal" else 8
    if not args.model:
        args.model = DEFAULT_MODELS[backend]

    wav_in, duration, tmp_wav = _prepare_wav(args.audio, args.limit_seconds)
    try:
        result = BACKEND_REGISTRY[backend](wav_in, duration, args)
    finally:
        if tmp_wav and tmp_wav.exists():
            tmp_wav.unlink()

    with open(args.out, "w") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)

    inf = result.get("inference_seconds") or result["wall_seconds"]
    rt = (result["audio_seconds"] / inf) if inf > 0 else 0.0
    print(
        f"done ({result['backend']}): {len(result['words'])} words, "
        f"{result['audio_seconds']:.0f}s audio in {result['wall_seconds']:.1f}s ({rt:.1f}x realtime)"
    )


if __name__ == "__main__":
    main()
