"""Episode-local speaker credits and excerpts. Mirrors web/speaker_evidence.js."""

import json
import re
import unicodedata
from collections import Counter, defaultdict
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
VOCATIVE_STOP_BEFORE = re.compile(
    r"\b(?:and|or|of|by|about|with|from|like|for|to|as|than|in|on|at|called|named|say|says|said|saying|ask|asked|asking|told|tells|went|go|goes)$",
    re.I,
)
VOCATIVE_ALLOWED_PHRASE = re.compile(r"\b(?:for you|to you|with you|about you|thank you|thanks to you)$", re.I)
VOCATIVE_SECOND_PERSON = re.compile(
    r"\b(?:to your point|your point|as you (?:said|were saying|mentioned)|like you (?:said|were saying)|"
    r"you were saying|for you|to you|with you|agree with you|thank you|hear you|commend you|apologize)$",
    re.I,
)
VOCATIVE_LEAD_IN = re.compile(
    r"^(?:(?:and|but|so|well|now|hey|oh|ok|okay|all right|alright|uh|um|yeah|yes|no|wait|look|listen|actually|honestly)[,\s]+)*$",
    re.I,
)
VOCATIVE_FOLLOW = re.compile(
    r"^,\s+(?:you|you['’]re|you['’]ve|you['’]ll|you['’]d|what|how|why|can|could|do|did|don['’]t|tell|are|have|would|where|when|right)\b",
    re.I,
)


def _norm_key(text):
    return " ".join(
        "".join(
            c
            for c in unicodedata.normalize("NFKD", str(text or "").casefold())
            if not unicodedata.combining(c) and c not in ".'’"
        ).split()
    )


def unique_credited_firsts(candidates=None):
    counts = Counter()
    entries = []
    for p in candidates or []:
        name = str((p or {}).get("name") or "").strip()
        raw_first = name.split()[0] if name else ""
        k = _norm_key(raw_first)
        if len(k) < 3 or not re.fullmatch(r"[A-ZÀ-ÖØ-ÞĀ-ŽΑ-ΩΆΈΉΊΌΎΏА-Я][\w’'-]{2,}", raw_first):
            continue
        counts[k] += 1
        entries.append((raw_first, k, name))
    return [(first, k, name) for first, k, name in entries if counts[k] == 1]


def find_vocative_hit(text, raw_first):
    pattern = re.compile(r"(?<!\w)" + re.escape(raw_first) + r"(?![\w’'])")
    for m in pattern.finditer(text):
        idx, end = m.start(), m.end()
        before, after = text[:idx], text[end:]
        if re.search(r",\s+$", before) and re.match(r"^[.!?](?:\s|$|[\"'”’)\]])", after):
            pre_comma = re.sub(r",\s+$", "", before).strip()
            lw_match = re.search(r"[\w’'-]+$", pre_comma)
            last_word = lw_match.group(0) if lw_match else ""
            is_cap_name = bool(last_word) and last_word[0].isupper() and last_word.upper() not in ("I", "OK", "FYI", "OMG")
            if not last_word or is_cap_name:
                continue
            if VOCATIVE_STOP_BEFORE.search(pre_comma) and not VOCATIVE_ALLOWED_PHRASE.search(pre_comma):
                continue
            return idx, end
        if re.search(r",\s+$", before) and re.match(r"^,(?:\s|$)", after):
            pre_comma = re.sub(r",\s+$", "", before).strip()
            if VOCATIVE_SECOND_PERSON.search(pre_comma):
                return idx, end
        if VOCATIVE_FOLLOW.match(after):
            sentence_start = max(before.rfind("."), before.rfind("!"), before.rfind("?"))
            lead = before[sentence_start + 1 :].strip()
            if VOCATIVE_LEAD_IN.match(lead):
                return idx, end
    return None


def vocative_votes(turns, candidates=None):
    firsts = unique_credited_firsts(candidates)
    votes = defaultdict(dict)
    addressed_by = defaultdict(Counter)
    hits = []
    if not firsts:
        return votes, addressed_by, hits
    for i, turn in enumerate(turns):
        sp = int(turn["speaker"])
        if sp < 0:
            continue
        text = turn.get("text") or ""
        prev = int(turns[i - 1]["speaker"]) if i > 0 else -1
        nxt = int(turns[i + 1]["speaker"]) if i + 1 < len(turns) else -1
        for first, _, name in firsts:
            if first not in text:
                continue
            hit = find_vocative_hit(text, first)
            if not hit:
                continue
            idx, end = hit
            addressed_by[name][sp] += 1
            target, weight = -1, 0
            if prev >= 0 and prev == nxt and prev != sp:
                target, weight = prev, 2
            else:
                near_end = len(text) - end <= 140
                near_start = idx <= 140
                if near_end and not near_start and nxt >= 0 and nxt != sp:
                    target, weight = nxt, 1
                elif near_start and not near_end and prev >= 0 and prev != sp:
                    target, weight = prev, 1
                elif near_end and nxt >= 0 and nxt != sp and (prev < 0 or prev == sp):
                    target, weight = nxt, 1
                elif near_start and prev >= 0 and prev != sp and (nxt < 0 or nxt == sp):
                    target, weight = prev, 1
            hits.append((i, idx, sp, name, target, weight))
            if target >= 0 and weight > 0:
                cur_w, cur_i = votes[name].get(target, (0, i))
                votes[name][target] = (cur_w + weight, cur_i)
    return votes, addressed_by, hits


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


def speaker_evidence(turns, candidates=None):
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
    _, _, vhits = vocative_votes(turns, candidates)
    by_name = {}
    for i, at, sp, name, target, weight in vhits:
        score = weight or 0.5
        if name not in by_name or score > by_name[name][0]:
            by_name[name] = (score, i, at, target)
    for _, i, at, target in by_name.values():
        picks.setdefault(i, at)
        if i + 1 < len(turns) and int(turns[i + 1]["speaker"]) == target:
            picks.setdefault(i + 1, 0)
        elif i > 0 and int(turns[i - 1]["speaker"]) == target:
            picks.setdefault(i - 1, 0)
    for _, i, at in introductions.values():
        picks[i] = at
    return picks
