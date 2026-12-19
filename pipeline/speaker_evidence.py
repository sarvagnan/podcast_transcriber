"""Episode-local speaker credits and excerpts. Mirrors web/speaker_evidence.js."""

import json
import re
from pathlib import Path

CUES = json.loads((Path(__file__).resolve().parents[1] / "web" / "speaker_cues.json").read_text(encoding="utf-8"))
CREDIT_ROLES = {label: role for role in ("host", "guest") for label in CUES[role]}
PARTICLES = set("de del da das do dos du di van von der den la le al el ten ter".split())
COMPACT_NAME = re.compile(r"[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7a3]{2,12}")


def credit_line(line, add):
    """Read names following a role label, stopping at descriptions and job titles."""
    match = re.match(r"^(?:[-•–]\s*)?([^:：]{1,40})\s*[:：]\s*(.*)$", line)
    if not match or not (role := CREDIT_ROLES.get(match[1].strip().lower())):
        return None
    groups = re.split(r"\s+with\s+", match[2], maxsplit=1, flags=re.I)
    for group, kind in zip(groups, (role, "guest")):
        for part in re.split(r"\s*[,;&、，]\s*|\s+(?:and|und|et|en|e|y|i|και|và)\s+", group, flags=re.I):
            name = re.split(r"\s+[-–—(]", re.sub(r"^and\s+", "", part, flags=re.I))[0].strip(" .")
            if not name:
                continue
            if COMPACT_NAME.fullmatch(name):
                add(name, kind, True)
                continue
            words = name.split()
            if not 2 <= len(words) <= 5 or not all(
                w[0].isupper() or (w[0].isalpha() and w[0].upper() == w[0].lower()) or
                (i and w.lower() in PARTICLES) for i, w in enumerate(words)
            ):
                break
            add(" ".join(words), kind)
    return role


def alternatives(labels):
    return "(?i:" + "|".join(map(re.escape, labels)) + ")"


NAME_PART = r"[A-ZÀ-ÖØ-ÞĀ-ŽΑ-ΩΆΈΉΊΌΎΏА-Я][\w’'-]+"
FULL_NAME = rf"({NAME_PART}(?: (?:[A-ZΑ-Ω]\.|de|van|von|da|di|del))?(?: {NAME_PART}){{1,2}})(?!\w)"
FULL_INTRO = re.compile(
    r"(?<!\w)" + alternatives(s for s in CUES["self"] if s not in ("this is", "this has been"))
    + r" (?:your host[, ]+)?(?:Dr\. |Prof\. |Brigadier )?" + FULL_NAME
)
SIGN_OFF = re.compile(r"(?<!\w)" + FULL_NAME + r",? " + alternatives(CUES["signoff"]) + r"(?!\w)")
SELF_CUE = re.compile(r"(?<!\w)" + alternatives(CUES["self"]) + r"(?![a-zA-ZΑ-ω])")
ADDRESS = re.compile(r"(?<!\w)" + alternatives(CUES["address"]) + r"(?!\w)")
DIRECT = re.compile(r"(?:^|[.!?]\s+)[A-Z][\w’'-]+, (?:you|what|how|why|can|do|tell)\b|, [A-Z][\w’'-]+\?$")
GREETING = re.compile(r"(?:^|[.!?]\s+)(?:Hello|Hey|Hi|Thanks),? [A-Z][\w’'-]+")
SUFFIX = re.compile(r"[\u3400-\u9fff\uac00-\ud7a3]{2,12}(?:です|でした|입니다)")


def introduces_credited_name(text, name):
    """For scripts without capitalization, require an exact credited name."""
    if name not in text:
        return False
    if re.fullmatch(r"[\u0621-\u064a]+(?: [\u0621-\u064a]+)+", name):
        return re.search(rf"(?:^|[،,.!?\s])(?:اسمي|معكم) {name}(?=$|[،,.!?؟])", text) is not None
    if not COMPACT_NAME.fullmatch(name):
        return False
    return re.search(
        rf"(?:^|[，。！？、,.!?\s])(?:我是{name}|(?:私は|저는\s*)?{name}(?:です|でした|입니다))(?=$|[，。！？、,.!?\s])",
        text,
    ) is not None


def speaker_evidence(turns):
    """Find a self-introduction and an exchange per voice, keeping the original turn numbers."""
    introductions, exchanges = {}, {}
    for i, turn in enumerate(turns):
        sp, text = int(turn["speaker"]), turn["text"]
        if sp < 0:
            continue
        intro = FULL_INTRO.search(text) or SIGN_OFF.search(text) or SUFFIX.search(text)
        cue = intro or SELF_CUE.search(text)
        if cue:
            score = 3 if intro else 1 if cue[0].lower() == "this is" else 2
            if sp not in introductions or score > introductions[sp][0]:
                introductions[sp] = (score, i, cue.start())
        if i + 1 == len(turns):
            continue
        reply = int(turns[i + 1]["speaker"])
        if reply < 0 or reply == sp:
            continue
        hit = DIRECT.search(text) or ADDRESS.search(text) or GREETING.search(text)
        if hit:
            rank = 2 if DIRECT.search(hit[0]) or re.search("joined by|joining us|take it away|over to you", hit[0], re.I) else 1
            if reply not in exchanges or rank > exchanges[reply][0]:
                exchanges[reply] = (rank, i, hit.start())
    picks = {}
    for _, i, at in exchanges.values():
        picks[i] = at
        picks.setdefault(i + 1, 0)
    for _, i, at in introductions.values():
        picks[i] = at
    return picks
