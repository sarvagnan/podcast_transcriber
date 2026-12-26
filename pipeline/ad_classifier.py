"""Thin ctypes wrapper around the shared Rust multimodal ad classifier
(source: podcast_core/src/ad_classifier.rs).
"""

from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np

try:
    from . import core_native
except ImportError:
    import core_native

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS_PATH = REPO_ROOT / "web" / "ad_classifier_weights.json"

_WEIGHTS_LOADED_PATH: Path | None = None


def ensure_weights_loaded(path: Path | str | None = None) -> None:
    global _WEIGHTS_LOADED_PATH
    p = Path(path) if path else DEFAULT_WEIGHTS_PATH
    if _WEIGHTS_LOADED_PATH == p:
        return
    core_native.set_ad_weights_bytes(p.read_bytes())
    _WEIGHTS_LOADED_PATH = p


def load_weights(path: Path | str | None = None) -> dict:
    p = Path(path) if path else DEFAULT_WEIGHTS_PATH
    return json.loads(p.read_text())


def load_wav_16k(wav_path: Path | str | None) -> np.ndarray | None:
    if not wav_path:
        return None
    p = Path(wav_path)
    if not p.is_file():
        return None
    with wave.open(str(p), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    if sr != 16000 and len(pcm) > 1:
        idx = np.linspace(0, len(pcm) - 1, int(len(pcm) * 16000 / sr))
        pcm = np.interp(idx, np.arange(len(pcm)), pcm).astype(np.float32)
    return np.ascontiguousarray(pcm, dtype=np.float32)


def _available_frames(wf: wave.Wave_read) -> int:
    """Match readframes(n) when the WAV header overstates the available PCM."""
    frames = wf.getnframes()
    if not frames:
        return 0
    wf.setpos(frames - 1)
    try:
        if len(wf.readframes(1)) == 2:
            return frames
    except RuntimeError:
        # The data chunk may extend past the declared end of the RIFF chunk.
        pass
    wf.rewind()
    size = 0
    while chunk := wf.readframes(64000):
        size += len(chunk)
    if size % 2:
        raise ValueError("Incomplete 16-bit WAV sample")
    return size // 2


def _classify_wav(req: dict, embeddings: np.ndarray, wav_path: Path | str):
    if Path(wav_path).is_file() and core_native.supports_ad_stream():
        with wave.open(str(wav_path), "rb") as wf:
            if wf.getframerate() == 16000 and wf.getnchannels() == 1 and wf.getsampwidth() == 2:
                def read_pcm16(start, count):
                    if wf.tell() != start:
                        wf.setpos(start)
                    return wf.readframes(count)

                return core_native.call_ad_stream(req, embeddings, _available_frames(wf), read_pcm16)

    # Keep the original downmix/resampling and support pre-streaming libraries.
    return core_native.call_json_f32x2("pc_classify_ads_json", req, embeddings, load_wav_16k(wav_path))


def classify_ads_from_beats(
    beats: list[dict],
    turns: list[dict],
    embeddings: np.ndarray,
    *,
    pcm16k: np.ndarray | None = None,
    wav_path: Path | str | None = None,
    duration: float = 0.0,
    show_title: str = "",
    sponsors: list[dict] | None = None,
    weights: dict | None = None,
    weights_path: Path | str | None = None,
) -> dict:
    if not beats or len(embeddings) == 0:
        return {
            "dai_probs": np.zeros(0, dtype=np.float32),
            "all_probs": np.zeros(0, dtype=np.float32),
            "dai_spans": [],
            "ads": [],
        }
    if weights is None:
        ensure_weights_loaded(weights_path)

    emb_arr = np.ascontiguousarray(embeddings, dtype=np.float32)
    dim = int(emb_arr.shape[1]) if emb_arr.ndim == 2 else 384
    req_obj: dict = {
        "beats": [
            {
                "start": float(b.get("start", 0.0)),
                "end": float(b.get("end", 0.0)),
                "text": str(b.get("text", "")),
                "speaker_id": int(b["speaker_id"])
                if "speaker_id" in b
                else int(turns[int(b["turn"])]["speaker"])
                if "turn" in b and 0 <= int(b["turn"]) < len(turns)
                else -1,
            }
            for b in beats
        ],
        "dim": dim,
        "duration": float(duration or 0.0),
        "show_title": str(show_title or ""),
        "sponsors": [{"name": str(s.get("name") or "")} for s in (sponsors or [])],
    }
    if weights is not None:
        req_obj["weights"] = weights

    if wav_path and pcm16k is not None:
        raise ValueError("Supply either wav_path or pcm16k")
    if wav_path:
        parsed = _classify_wav(req_obj, emb_arr, wav_path)
    else:
        parsed = core_native.call_json_f32x2("pc_classify_ads_json", req_obj, emb_arr, pcm16k)
    if not parsed:
        return {
            "dai_probs": np.zeros(0, dtype=np.float32),
            "all_probs": np.zeros(0, dtype=np.float32),
            "dai_spans": [],
            "ads": [],
        }
    return {
        "dai_probs": np.asarray(parsed.get("dai_probs") or [], dtype=np.float32),
        "all_probs": np.asarray(parsed.get("all_probs") or [], dtype=np.float32),
        "dai_spans": parsed.get("dai_spans") or [],
        "ads": parsed.get("ads") or [],
    }


def mask_dai_turns_for_speaker_id(
    turns: list[dict],
    dai_spans: list[dict],
    duration: float = 0.0,
) -> tuple[list[dict], int, list[int]]:
    if not turns or not dai_spans:
        return turns, 0, []
    req_obj = {
        "turns": [
            {
                "speaker": int(t.get("speaker", -1)),
                "start": float(t.get("start") or 0.0),
                "end": float(t.get("end") or t.get("start") or 0.0),
            }
            for t in turns
        ],
        "dai_spans": [{"start": float(s["start"]), "end": float(s["end"])} for s in dai_spans],
        "duration": float(duration or 0.0),
    }
    parsed = core_native.call_json("pc_mask_dai_turns_json", req_obj)
    if not parsed:
        return turns, 0, []
    kept = [turns[int(i)] for i in (parsed.get("kept_indices") or [])]
    return kept, int(parsed.get("masked_turn_count") or 0), [int(s) for s in (parsed.get("masked_speakers") or [])]
