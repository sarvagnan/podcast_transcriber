"""Diarize a 16 kHz mono WAV with Nemotron 3 Diarization (offline mode).

Defaults to the native C/Metal backend in diarize_c/ (31 s & 269 MB peak for a 2h episode on M2),
with CPU/Accelerate and PyTorch/transformers fallbacks via --backend.

Saves per-frame speaker probabilities (10 ms frames, 8 speakers) next to the output JSON as *_probs.npy
for pipeline/combine.py.
"""

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DIARIZE_C_DIR = REPO_ROOT / "diarize_c"


def resolve_safetensors(model_id: str) -> Path:
    path = Path(model_id)
    if path.is_file():
        return path
    if path.is_dir() and (path / "model.safetensors").is_file():
        return path / "model.safetensors"

    from huggingface_hub import hf_hub_download

    try:
        return Path(hf_hub_download(model_id, "model.safetensors", local_files_only=True))
    except Exception:
        return Path(hf_hub_download(model_id, "model.safetensors"))


def ensure_c_binary(target: str) -> Path:
    binary = DIARIZE_C_DIR / target
    if not binary.is_file():
        subprocess.run(["make", "-C", str(DIARIZE_C_DIR), target], check=True)
    return binary


def run_c_backend(args, target: str):
    binary = ensure_c_binary(target)
    weights = resolve_safetensors(args.model)
    probs_path = args.out.removesuffix(".json") + "_probs.npy"
    cmd = [str(binary), str(weights), args.audio, args.out, "--probs-npy", probs_path]
    if args.limit_seconds is not None:
        cmd += ["--limit-seconds", str(args.limit_seconds)]
    subprocess.run(cmd, check=True)


def run_transformers_backend(args):
    import soundfile as sf
    import torch
    from transformers import AutoModelForAudioFrameClassification, AutoProcessor

    waveform, sample_rate = sf.read(args.audio, dtype="float32")
    assert sample_rate == 16000 and waveform.ndim == 1, "expected 16 kHz mono"
    if args.limit_seconds:
        waveform = waveform[: int(args.limit_seconds * sample_rate)]
    duration = len(waveform) / sample_rate

    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForAudioFrameClassification.from_pretrained(args.model, device_map="mps")
    print(f"model on {model.device} as {model.dtype}")

    started = time.time()
    inputs = processor(waveform, sampling_rate=sample_rate).to(model.device, dtype=model.dtype)
    with torch.inference_mode():
        logits = model(**inputs).logits
    segments = processor.extract_speaker_dict(logits, inputs.attention_mask)[0]
    probs = logits.sigmoid()[0].float().cpu().numpy()
    elapsed = time.time() - started

    frame_seconds = processor.feature_extractor.hop_length / processor.feature_extractor.sampling_rate
    np.save(args.out.removesuffix(".json") + "_probs.npy", probs.astype(np.float16))
    speakers = sorted({s["Speaker"] for s in segments})
    talk_time = {spk: round(sum(s["End"] - s["Start"] for s in segments if s["Speaker"] == spk), 1) for spk in speakers}
    with open(args.out, "w") as f:
        json.dump(
            {
                "model": args.model,
                "audio_seconds": duration,
                "wall_seconds": elapsed,
                "frame_seconds": frame_seconds,
                "talk_time_seconds": talk_time,
                "segments": [{"speaker": s["Speaker"], "start": s["Start"], "end": s["End"]} for s in segments],
            },
            f,
            indent=1,
        )
    print(f"done: {len(segments)} segments, speakers {talk_time}")
    print(f"{duration:.0f}s audio in {elapsed:.0f}s ({duration / elapsed:.1f}x realtime)")


def main():
    default_backend = "metal" if platform.system() == "Darwin" and platform.machine() == "arm64" else "cpu"
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", help="16 kHz mono WAV")
    parser.add_argument("out", help="output JSON (probabilities go next to it as *_probs.npy)")
    parser.add_argument("--model", default="nvidia/Nemotron-3-Diarization", help="HF repo ID or path to model.safetensors")
    parser.add_argument("--backend", choices=["metal", "cpu", "transformers"], default=default_backend)
    parser.add_argument("--limit-seconds", type=float, help="only diarize the first N seconds")
    args = parser.parse_args()

    if args.backend == "metal":
        run_c_backend(args, "diarize_metal")
    elif args.backend == "cpu":
        run_c_backend(args, "diarize")
    else:
        run_transformers_backend(args)


if __name__ == "__main__":
    main()
