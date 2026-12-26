"""Shared ctypes bridge to the single Rust core library (`podcast_core`).

Loads `podcast_core/target/release/libpodcast_core.{dylib,so,dll}` once and provides
zero-copy `f32` buffer helpers matching `web/core_wasm.js`.
"""

from __future__ import annotations

import ctypes
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent

_LIB: ctypes.CDLL | None = None
_BOUND: set[str] = set()


def _default_lib_path() -> Path:
    release_dir = REPO_ROOT / "podcast_core" / "target" / "release"
    if sys.platform == "darwin":
        return release_dir / "libpodcast_core.dylib"
    if sys.platform == "win32":
        return release_dir / "podcast_core.dll"
    return release_dir / "libpodcast_core.so"


def load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    lib_path = _default_lib_path()
    if not lib_path.is_file():
        raise FileNotFoundError(
            f"Shared Rust core library not found at {lib_path}. "
            "Build it with: make -C podcast_core native"
        )
    lib = ctypes.CDLL(str(lib_path))
    lib.pc_dealloc_u8.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.pc_dealloc_u8.restype = None
    lib.pc_set_ad_weights_json.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.pc_set_ad_weights_json.restype = ctypes.c_int32
    if _has_ad_stream(lib):
        lib.pc_ad_stream_begin.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_size_t]
        lib.pc_ad_stream_begin.restype = ctypes.c_bool
        lib.pc_ad_stream_next.argtypes = []
        lib.pc_ad_stream_next.restype = ctypes.POINTER(ctypes.c_size_t)
        lib.pc_ad_stream_finish.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint32)
        ]
        lib.pc_ad_stream_finish.restype = ctypes.c_void_p
        lib.pc_ad_stream_abort.argtypes = []
        lib.pc_ad_stream_abort.restype = None
    _LIB = lib
    return lib


def _has_ad_stream(lib: ctypes.CDLL) -> bool:
    return all(hasattr(lib, f"pc_ad_stream_{op}") for op in ("begin", "next", "finish", "abort"))


def supports_ad_stream() -> bool:
    return _has_ad_stream(load_lib())


def _bind_json(lib: ctypes.CDLL, name: str, n_f32: int):
    fn = getattr(lib, name)
    if name not in _BOUND:
        args: list = [ctypes.c_char_p, ctypes.c_size_t]
        for _ in range(n_f32):
            args.extend([ctypes.POINTER(ctypes.c_float), ctypes.c_size_t])
        args.append(ctypes.POINTER(ctypes.c_uint32))
        fn.argtypes = args
        fn.restype = ctypes.c_void_p
        _BOUND.add(name)
    return fn


def _read_and_free(lib: ctypes.CDLL, out_ptr: int | None, out_len: int):
    if not out_ptr:
        return None
    try:
        return json.loads(ctypes.string_at(out_ptr, out_len).decode("utf-8"))
    finally:
        lib.pc_dealloc_u8(out_ptr, out_len)


def _as_f32_ptr(arr):
    if arr is None or len(arr) == 0:
        return None, ctypes.POINTER(ctypes.c_float)(), 0
    buf = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    return buf, buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(buf)


def set_ad_weights_bytes(raw: bytes) -> None:
    lib = load_lib()
    rc = lib.pc_set_ad_weights_json(raw, len(raw))
    if rc != 0:
        raise RuntimeError(f"Failed to load ad classifier weights (rc={rc})")


def call_json(fn_name: str, payload: dict):
    lib = load_lib()
    fn = _bind_json(lib, fn_name, 0)
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    out_len = ctypes.c_uint32(0)
    out_ptr = fn(raw, len(raw), ctypes.byref(out_len))
    return _read_and_free(lib, out_ptr, int(out_len.value))


def call_json_f32(fn_name: str, payload: dict, arr):
    lib = load_lib()
    fn = _bind_json(lib, fn_name, 1)
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    _keep, ptr, length = _as_f32_ptr(arr)
    out_len = ctypes.c_uint32(0)
    out_ptr = fn(raw, len(raw), ptr, length, ctypes.byref(out_len))
    return _read_and_free(lib, out_ptr, int(out_len.value))


def call_json_f32x2(fn_name: str, payload: dict, arr1, arr2):
    lib = load_lib()
    fn = _bind_json(lib, fn_name, 2)
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    _k1, p1, l1 = _as_f32_ptr(arr1)
    _k2, p2, l2 = _as_f32_ptr(arr2)
    out_len = ctypes.c_uint32(0)
    out_ptr = fn(raw, len(raw), p1, l1, p2, l2, ctypes.byref(out_len))
    return _read_and_free(lib, out_ptr, int(out_len.value))


def call_ad_stream(payload: dict, embeddings, frames: int, read_pcm16):
    """Fill the Rust classifier's borrowed f32 window from signed 16-bit PCM."""
    block_size = 64_000  # Four seconds, matching the largest Rust request.

    # Each beat's FFT probes revisit the audio just used for levels. Cache
    # aligned blocks for this call only, up to 8 * 64,000 * 4 bytes.
    @lru_cache(maxsize=8)
    def block(index: int) -> np.ndarray:
        start = index * block_size
        count = min(block_size, frames - start)
        samples = np.frombuffer(read_pcm16(start, count), dtype=np.int16)
        if len(samples) != count:
            raise EOFError("WAV length changed during ad classification")
        return samples * np.float32(1 / 32768)

    lib = load_lib()
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    _keep, ptr, length = _as_f32_ptr(embeddings)
    out_len = ctypes.c_uint32(0)
    if not lib.pc_ad_stream_begin(raw, len(raw), frames):
        return None
    try:
        while window := lib.pc_ad_stream_next():
            start, count, address = window[:3]
            if not address or not 0 < count <= block_size or start + count > frames:
                raise ValueError("Invalid classifier PCM window")
            # The destination is valid only until the next stream call.
            dst = np.frombuffer((ctypes.c_float * count).from_address(address), dtype=np.float32)
            # An unaligned request can span at most two blocks.
            index, offset = divmod(start, block_size)
            first = min(count, block_size - offset)
            dst[:first] = block(index)[offset:offset + first]
            if first < count:
                dst[first:] = block(index + 1)[:count - first]
        out_ptr = lib.pc_ad_stream_finish(ptr, length, ctypes.byref(out_len))
    finally:
        lib.pc_ad_stream_abort()
    return _read_and_free(lib, out_ptr, int(out_len.value))
