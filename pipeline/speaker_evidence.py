"""Episode-local speaker evidence selection.

Delegates to the shared Rust core (`podcast_core/src/speakers.rs`).
"""

try:
    from . import core_native
except ImportError:
    import core_native


def unique_credited_firsts(candidates=None):
    res = core_native.call_json(
        "pc_unique_credited_firsts_json",
        {
            "candidates": [
                {"name": str((p or {}).get("name") or ""), "role": str((p or {}).get("role") or "host")}
                for p in (candidates or [])
            ]
        },
    )
    return [(e["first"], e["key"], e["name"]) for e in (res or {}).get("firsts", [])]


def speaker_evidence(turns, candidates=None):
    res = core_native.call_json(
        "pc_speaker_evidence_json",
        {
            "turns": [
                {"speaker": int(t.get("speaker", -1)), "text": str(t.get("text") or "")}
                for t in (turns or [])
            ],
            "candidates": [
                {"name": str((p or {}).get("name") or ""), "role": str((p or {}).get("role") or "host")}
                for p in (candidates or [])
            ],
        },
    )
    return {int(p["turn"]): int(p["char_offset"]) for p in (res or {}).get("picks", [])}
