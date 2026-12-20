"""Thin ctypes wrapper around the shared Rust multimodal ad classifier
(source: ad_classifier_rs/src/lib.rs, compiled to libad_classifier.{dylib,so,dll}).
"""

from __future__ import annotations

import ctypes
import json
import sys
import wave
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS_PATH = REPO_ROOT / "web" / "ad_classifier_weights.json"

_LIB: ctypes.CDLL | None = None
_WEIGHTS_LOADED_PATH: Path | None = None


def _default_lib_path() -> Path:
    release_dir = REPO_ROOT / "ad_classifier_rs" / "target" / "release"
    if sys.platform == "darwin":
        return release_dir / "libad_classifier.dylib"
    if sys.platform == "win32":
        return release_dir / "ad_classifier.dll"
    return release_dir / "libad_classifier.so"


def _load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    lib_path = _default_lib_path()
    if not lib_path.is_file():
        raise FileNotFoundError(
            f"Shared Rust ad classifier library not found at {lib_path}. "
            "Build it with: make -C ad_classifier_rs native"
        )
    lib = ctypes.CDLL(str(lib_path))
    lib.ac_dealloc_u8.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.ac_dealloc_u8.restype = None

    lib.ac_set_weights_json.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.ac_set_weights_json.restype = ctypes.c_int32

    lib.ac_classify_json.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.ac_classify_json.restype = ctypes.c_void_p

    lib.ac_mask_dai_turns_json.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.ac_mask_dai_turns_json.restype = ctypes.c_void_p

    _LIB = lib
    return lib


def ensure_weights_loaded(path: Path | str | None = None) -> None:
    global _WEIGHTS_LOADED_PATH
    p = Path(path) if path else DEFAULT_WEIGHTS_PATH
    if _WEIGHTS_LOADED_PATH == p:
        return
    lib = _load_lib()
    raw = p.read_bytes()
    rc = lib.ac_set_weights_json(raw, len(raw))
    if rc != 0:
        raise RuntimeError(f"Failed to load ad classifier weights from {p} (rc={rc})")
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


def _read_and_free_json(lib: ctypes.CDLL, out_ptr: int | None, out_len: int) -> dict | None:
    if not out_ptr:
        return None
    try:
        raw = ctypes.string_at(out_ptr, out_len)
        return json.loads(raw.decode("utf-8"))
    finally:
        lib.ac_dealloc_u8(out_ptr, out_len)


def classify_ads_from_beats(
    beats: list[dict],
    turns: list[dict],
    embeddings: np.ndarray,
    *,
    pcm16k: np.ndarray | None = None,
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
    lib = _load_lib()
    if weights is None:
        ensure_weights_loaded(weights_path)

    emb_arr = np.ascontiguousarray(embeddings, dtype=np.float32)
    dim = int(emb_arr.shape[1]) if emb_arr.ndim == 2 else 384
    emb_flat = emb_arr.reshape(-1)
    emb_ptr = emb_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    if pcm16k is not None and len(pcm16k) > 0:
        pcm_arr = np.ascontiguousarray(pcm16k, dtype=np.float32).reshape(-1)
        pcm_ptr = pcm_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        pcm_len = len(pcm_arr)
    else:
        pcm_arr = None
        pcm_ptr = ctypes.POINTER(ctypes.c_float)()
        pcm_len = 0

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

    req_bytes = json.dumps(req_obj).encode("utf-8")
    out_len = ctypes.c_uint32(0)
    out_ptr = lib.ac_classify_json(
        req_bytes,
        len(req_bytes),
        emb_ptr,
        len(emb_flat),
        pcm_ptr,
        pcm_len,
        ctypes.byref(out_len),
    )
    parsed = _read_and_free_json(lib, out_ptr, int(out_len.value))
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
    lib = _load_lib()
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
    req_bytes = json.dumps(req_obj).encode("utf-8")
    out_len = ctypes.c_uint32(0)
    out_ptr = lib.ac_mask_dai_turns_json(req_bytes, len(req_bytes), ctypes.byref(out_len))
    parsed = _read_and_free_json(lib, out_ptr, int(out_len.value))
    if not parsed:
        return turns, 0, []
    kept = [turns[int(i)] for i in (parsed.get("kept_indices") or [])]
    return kept, int(parsed.get("masked_turn_count") or 0), [int(s) for s in (parsed.get("masked_speakers") or [])]
