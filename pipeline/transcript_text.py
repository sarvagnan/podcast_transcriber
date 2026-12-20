"""Keep raw transcript characters on the existing timestamp anchors.

Delegates to the shared Rust core (`podcast_core/src/transcript.rs`).
"""

try:
    from . import core_native
except ImportError:
    import core_native


def words_text(words):
    """Missing separators mean one space, including in older transcripts."""
    if not words:
        return ""
    res = core_native.call_json("pc_words_text_json", {"words": words})
    return res["text"] if res else ""


def restore_text(words, text):
    """Attach unaligned text to neighbouring timed words, preserving their times."""
    if not words or not text:
        return words
    res = core_native.call_json("pc_restore_text_json", {"words": words, "text": text})
    return res["words"] if res and res.get("changed") else words
