"""Keep raw transcript characters on the existing timestamp anchors."""

import re
import unicodedata


def words_text(words):
    """Missing separators mean one space, including in older transcripts."""
    return "".join((word.get("before", " ") if i else "") + word["text"] for i, word in enumerate(words))


def restore_text(words, text):
    """Attach unaligned text to neighbouring timed words, preserving their times."""
    if not words or not text or words_text(words) == text:
        return words
    result = []
    cursor = 0
    for word in words:
        token = word["text"].strip()
        at = text.find(token, cursor)
        if not token or at < 0:
            # Some external backends normalize the two representations differently.
            return words
        gap = text[cursor:at]
        item = word.copy()
        if result:
            split = next((i for i, c in enumerate(gap)
                          if c.isspace() or unicodedata.category(c) in ("Ps", "Pi")), len(gap))
            result[-1]["text"] += gap[:split]
            gap = gap[split:]
            space = re.match(r"\s*", gap)[0]
            if space == " ":
                item.pop("before", None)
            else:
                item["before"] = space
            gap = gap[len(space):]
        item["text"] = gap + token
        result.append(item)
        cursor = at + len(token)
    result[-1]["text"] += text[cursor:]
    return result
