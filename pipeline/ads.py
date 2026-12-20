"""Detect and non-destructively tag external podcast advertisements.

Two-stage hybrid architecture (works with both local small LLMs and frontier LLMs):
  Stage A (Proposal, <0.5s, zero LLM calls):
    Splits turns into word-timestamped sentences and proposes candidate windows
    from four complementary signals:
      1. External sponsors & promo domains extracted from RSS show notes
      2. Diarization orphan-speaker bursts (catches DAI announcer spots)
      3. High-recall lexical / CTA / legal-disclaimer / break-handoff cues
      4. Optional 16 kHz WAV loudness & silence-splice cues
  Stage B (Verification, strict JSON Schema LLM):
    Inspects each candidate window with +/-35-45s of surrounding context and
    returns exact sentence-level [start_id, end_id] boundaries ONLY for external
    advertisements (sponsor_read, dai_ad), filtering out house/self-promos,
    short intro billboards, jokes, clips, and editorial discussion.

Outputs:
  ads.json   Canonical external ad segments + metadata
  ads.md     Human-readable timestamped summary
  Optional --tag <file.json> non-destructively annotates combined.json,
  corrected.json, and/or chapters.json in place.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import re
import sys
import time
import urllib.parse
import wave
from pathlib import Path

import numpy as np

from adapters import ADAPTERS, run_agent
from transcript_text import words_text


# Common abbreviations that end with '.' without terminating a sentence.
_ABBREVS = {
    "mr.", "mrs.", "ms.", "dr.", "prof.", "st.", "jr.", "sr.", "inc.", "ltd.",
    "co.", "corp.", "vs.", "u.s.", "u.k.", "u.s.a.", "a.m.", "p.m.", "e.g.",
    "i.e.", "etc.", "no.", "fig.", "vol.", "est.", "approx.", "jan.", "feb.",
    "mar.", "apr.", "jun.", "jul.", "aug.", "sep.", "sept.", "oct.", "nov.", "dec.",
}

# Domains that belong to podcast hosting/social/reference rather than sponsors.
_NON_SPONSOR_DOMAINS = {
    "youtube.com", "youtu.be", "twitter.com", "x.com", "instagram.com",
    "facebook.com", "tiktok.com", "threads.net", "mastodon.social", "bsky.app",
    "reddit.com", "linkedin.com", "apple.com", "podcasts.apple.com", "spotify.com",
    "overcast.fm", "pocketcasts.com", "patreon.com", "substack.com", "github.com",
    "wikipedia.org", "en.wikipedia.org", "imdb.com", "letterboxd.com",
    "acast.com", "megaphone.fm", "simplecast.com", "transistor.fm", "omny.fm",
    "art19.com", "libsyn.com", "buzzsprout.com", "spreaker.com", "podbean.com",
    "anchor.fm", "fireside.fm", "bit.ly", "linktr.ee", "tinyurl.com",
    "podcastchoices.com", "discord.gg", "discord.com",
}

_STRONG_AD_PATTERNS: list[tuple[str, re.Pattern[str], float]] = [
    ("sponsor_offer", re.compile(r"patrocinad[oa] por|código de descuento|código promocional|sponsorisé par|sponsorisée par|code promo|gesponsert von|rabattcode|sponsorizzato da|codice sconto|gesponsord door|kod rabatowy|χορηγός της εκπομπής|برعاية|كود الخصم|本期由.{1,24}赞助|折扣码|この番組は.{1,24}の提供|割引コード|할인 코드|được tài trợ bởi", re.I), 2.4),
    ("brought_to_you", re.compile(r"\b(?:brought to you by|sponsored by|support for (?:the|this) show comes from|is a sponsor of|our sponsor(?:s)? (?:today|for this))\b", re.I), 2.2),
    ("thanks_sponsor", re.compile(r"\bthanks?(?: again| so much)? to .{1,60} for sponsoring\b", re.I), 2.5),
    ("promo_code", re.compile(r"\b(?:promo code|use code|discount code|offer code|redeem code|coupon code|enter code)\b", re.I), 2.4),
    ("percent_off", re.compile(r"\b(?:\d{1,2}\s?(?:%|percent)\s+off|\$\d+\s+off)\b", re.I), 2.0),
    ("gambling_disc", re.compile(r"\b(?:1-?800-?gambler|gambling problem|gamblinghelpline|ccpg\.org|md gambling help|21\+|must be 21)\b", re.I), 2.6),
    ("terms_apply", re.compile(r"\b(?:terms apply|restrictions apply|new customers only|first purchase|eligibility restrictions)\b", re.I), 2.0),
    ("free_trial_cta", re.compile(r"\b(?:free trial|start your free|try it free|money[- ]back guarantee|risk[- ]free)\b", re.I), 1.6),
    ("download_app", re.compile(r"\bdownload the .{1,40} app\b", re.I), 2.0),
    ("presented_by", re.compile(r"\bpresented by\b", re.I), 1.6),
    ("podcast_xpromo", re.compile(r"\b(?:wherever you get your podcasts|listen wherever you|new episodes every|available now on apple podcasts)\b", re.I), 1.8),
]

_MEDIUM_AD_PATTERNS: list[tuple[str, re.Pattern[str], float]] = [
    ("cta_url", re.compile(r"\b(?:go to|head (?:over )?to|visit|sign up at|check out)\s+[a-z0-9][a-z0-9-]*\.(?:com|co|io|ai|me|net|org|tv|fm)\b", re.I), 1.5),
    ("slash_url", re.compile(r"\b[a-z0-9][a-z0-9-]*\.(?:com|co|io|ai|me|org)/[a-z0-9-]{2,}\b", re.I), 1.5),
    ("dot_com_slash", re.compile(r"\bdot\s+(?:com|co|io|ai|me)\s+slash\b", re.I), 1.8),
    ("ad_break", re.compile(r"\b(?:take a quick break|quick break|be right back|word from our sponsor|hear from our sponsor|message from)\b", re.I), 1.2),
    ("sign_up_cta", re.compile(r"\b(?:sign up today|get started today|learn more at|link in the show notes|link in the description)\b", re.I), 1.0),
]

AD_VERIFY_SYSTEM_PROMPT = """You are a strict podcast editor classifying whether a transcript excerpt contains an EXTERNAL ADVERTISEMENT.

First choose ONE "verdict":
- "external_ad": The excerpt contains ANY dedicated commercial/ad for an EXTERNAL brand, product, service, or a DIFFERENT podcast (not the podcast named in "Podcast:" above):
  * Host-read sponsor commercial (20-180s pitching an external product, offer, URL, or promo code). NOTE: Using the show's name in a promo code or URL (e.g. "squarespace.com/showname" or "code DUNKER") is STILL an "external_ad", NOT a "house_promo".
  * Dynamically inserted / pre-recorded commercial or announcer spot (e.g. Odoo, New York Times Family Subscription, etc.).
  * Podcast cross-promotion for a DIFFERENT podcast (e.g. "listen to <Other Podcast> wherever you get your podcasts") — ALWAYS "external_ad" ("dai_ad"), NOT "house_promo".
  * Standalone sponsor legal disclaimer block (e.g. gambling helpline terms).
  * IMPORTANT: If the excerpt has BOTH an opening greeting/billboard AND a full external commercial/pitch, verdict MUST be "external_ad" (return ONLY the full commercial, not the 1-sentence greeting).
- "house_promo": Self-promotion ONLY for THIS exact podcast named in "Podcast:" above, its paid membership/Patreon/gift memberships, its own podcast network's membership drive, show merch, or listener feedback forms.
- "intro_billboard": ONLY when the entire sponsor mention is a 1-sentence opening credit ("Today's show is brought to you by X") with NO product pitch and NO commercial anywhere else in the excerpt.
- "editorial_content": Normal podcast conversation, hosts discussing apps/products/sponsors/advertising as a topic, software updates, or brief jokes.
- "non_ad_clip": A news clip, TV/movie audio clip, parody skit, or theme song.

Then write a 1-sentence "explanation", and fill "ads":
- If verdict is NOT "external_ad", "ads" MUST be [].
- If verdict IS "external_ad", list ONE entry per external ad using the exact bracketed line numbers [0], [1], ... from the excerpt:
  - "start_id": The FIRST line number [N] where that external ad starts, NOT the preceding show conversation.
  - "end_id": The LAST line number [N] of that external ad (after the URL, promo code, "Thanks to X for sponsoring", or legal disclaimer), NOT where the show resumes.
  - "ad_type": "sponsor_read" (host-read commercial) or "dai_ad" (pre-recorded announcer spot, different-podcast promo, or standalone legal disclaimer).
  - "sponsor": Short external brand/product/other-podcast name ONLY (1-4 words).
- Return ONLY JSON matching the schema."""

AD_VERIFY_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["verdict", "explanation", "ads"],
    "properties": {
        "verdict": {
            "type": "string",
            "enum": [
                "external_ad",
                "house_promo",
                "intro_billboard",
                "editorial_content",
                "non_ad_clip",
            ],
        },
        "explanation": {"type": "string"},
        "ads": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["start_id", "end_id", "ad_type", "sponsor"],
                "properties": {
                    "start_id": {"type": "integer"},
                    "end_id": {"type": "integer"},
                    "ad_type": {"type": "string", "enum": ["sponsor_read", "dai_ad"]},
                    "sponsor": {"type": "string"},
                },
            },
        },
    },
}


def fmt_ts(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _norm_host(url_or_domain: str) -> str:
    s = (url_or_domain or "").strip().lower()
    if not s:
        return ""
    if "://" in s:
        host = urllib.parse.urlparse(s).netloc.lower()
    else:
        host = s.split("/")[0].lower()
    if host.startswith("www."):
        host = host[4:]
    return host


def _is_sentence_end(tok: str) -> bool:
    raw = tok.strip()
    if not raw:
        return False
    stripped = raw.rstrip("\"'”’)]")
    if not stripped:
        return False
    if stripped[-1] in "?!。！？؟":
        return True
    if stripped[-1] != ".":
        return False
    low = stripped.lower()
    if low in _ABBREVS:
        return False
    # Single initial like "J." or "A."
    if len(low) == 2 and low[0].isalpha():
        return False
    # Ellipsis or number with trailing period inside text
    if low.endswith(".."):
        return False
    return True


def segment_sentences(turns: list[dict], *, pause_split_s: float = 1.8, max_words: int = 40) -> list[dict]:
    """Split turns into word-timestamped sentences so mid-turn ads get exact boundaries."""
    sentences: list[dict] = []
    for t_idx, turn in enumerate(turns):
        spk = turn.get("speaker")
        spk_name = turn.get("speaker_name") or (f"Speaker {spk}" if spk is not None else "Speaker")
        words = turn.get("words") or []
        if words:
            buf: list[dict] = []
            for wi, w in enumerate(words):
                txt = str(w.get("text", "")).strip()
                if not txt:
                    continue
                if buf:
                    gap = float(w.get("start", 0.0)) - float(buf[-1].get("end", 0.0))
                    if gap >= pause_split_s:
                        sentences.append({
                            "id": len(sentences),
                            "turn_idx": t_idx,
                            "speaker": spk,
                            "speaker_name": spk_name,
                            "start": float(buf[0]["start"]),
                            "end": float(buf[-1]["end"]),
                            "text": words_text(buf),
                        })
                        buf = []
                buf.append(w)
                if _is_sentence_end(txt) or len(buf) >= max_words:
                    sentences.append({
                        "id": len(sentences),
                        "turn_idx": t_idx,
                        "speaker": spk,
                        "speaker_name": spk_name,
                        "start": float(buf[0]["start"]),
                        "end": float(buf[-1]["end"]),
                        "text": words_text(buf),
                    })
                    buf = []
            if buf:
                sentences.append({
                    "id": len(sentences),
                    "turn_idx": t_idx,
                    "speaker": spk,
                    "speaker_name": spk_name,
                    "start": float(buf[0]["start"]),
                    "end": float(buf[-1]["end"]),
                    "text": words_text(buf),
                })
        else:
            text = str(turn.get("text", "")).strip()
            if not text:
                continue
            t0 = float(turn.get("start", 0.0))
            t1 = float(turn.get("end", t0))
            parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text) if p.strip()]
            total_chars = max(1, sum(len(p) for p in parts))
            cur = t0
            for p in parts:
                dur = (t1 - t0) * (len(p) / total_chars)
                sentences.append({
                    "id": len(sentences),
                    "turn_idx": t_idx,
                    "speaker": spk,
                    "speaker_name": spk_name,
                    "start": cur,
                    "end": cur + dur,
                    "text": p,
                })
                cur += dur

    for i, s in enumerate(sentences):
        s["pause_before"] = (s["start"] - sentences[i - 1]["end"]) if i > 0 else s["start"]
        s["pause_after"] = (sentences[i + 1]["start"] - s["end"]) if i + 1 < len(sentences) else 0.0
    return sentences


def extract_show_notes_sponsors(context: dict | None) -> list[dict]:
    """Extract likely external sponsors (name, domain) from RSS show notes."""
    if not context:
        return []
    show = context.get("show") or {}
    ep = context.get("episode") or {}
    show_title = str(show.get("title") or "").strip().lower()
    own_hosts = {
        h for h in (_norm_host(show.get("link", "")), _norm_host(ep.get("link", ""))) if h
    }
    # Also exclude root domain variants of own_hosts
    own_roots = {".".join(h.split(".")[-2:]) for h in own_hosts if "." in h}
    show_words = {w for w in re.findall(r"[a-z0-9]{3,}", show_title)}

    sn = str(ep.get("show_notes") or ep.get("description") or ep.get("summary") or "")
    if not sn.strip():
        return []

    sponsors: list[dict] = []
    seen_keys: set[str] = set()

    def add_sponsor(name: str, domain: str = "") -> None:
        clean_name = re.sub(r"^[\-\*•\s]+", "", name).strip(" :.,;()[]\"'")
        clean_name = re.sub(r"\s+", " ", clean_name)
        host = _norm_host(domain)
        root = ".".join(host.split(".")[-2:]) if "." in host else host
        if host and (host in own_hosts or root in own_roots or host in _NON_SPONSOR_DOMAINS or root in _NON_SPONSOR_DOMAINS):
            return
        if not clean_name and host:
            clean_name = host.split(".")[0].title()
        if not clean_name or len(clean_name) < 2 or len(clean_name) > 50:
            return
        low = clean_name.lower()
        # Reject self-references to the podcast or network membership
        if low in ("links", "show notes", "chapters", "sponsors", "sponsor", "listener support", "members", "membership"):
            return
        if show_title and (low == show_title or (len(low) >= 4 and low in show_title)):
            return
        if any(w in low for w in ("podcast network", "feedback", "patreon", "membership", "patreon")):
            return
        key = host or low
        if key in seen_keys:
            return
        seen_keys.add(key)
        sponsors.append({"name": clean_name, "domain": host})

    # Isolate sponsor section(s) from show notes
    section_starts = [
        m.start()
        for m in re.finditer(
            r"(?:this episode(?: of .{1,60})? is |today'?s (?:episode|show) is |show is )?(?:sponsored by|brought to you by|sponsors\s*:)",
            sn,
            re.I,
        )
    ]
    for pos in section_starts:
        chunk = sn[pos : pos + 1600]
        # Cut at obvious next heading or horizontal rule like "---", "Links and Show Notes", "Follow us on socials:"
        stop = re.search(
            r"\n\s*(?:---+|\*\*\*+|(?:links(?:\s+and\s+show\s+notes)?|show\s+notes|chapters|follow\s+us[^\n]*|subscribe|credits|hosts|hosted\s+on|join\s+the\s+discord|intro/outro|learn\s+more\s+about\s+your\s+ad)\b)",
            chunk,
            re.I,
        )
        if stop and stop.start() > 15:
            chunk = chunk[: stop.start()]

        # Pattern 1: "- Fitbod (http://fitbod.me/analogue): ..."
        for m in re.finditer(r"(?:^|\n|\s)[\-\*•]\s*([A-Z0-9][A-Za-z0-9 &'.+\-]{1,40}?)\s*\((https?://[^\s)]+)\)", chunk):
            add_sponsor(m.group(1), m.group(2))

        # Pattern 2: "Base44: https://www.base44.com/wave" or "Base44 - https://..."
        for m in re.finditer(r"(?:^|\n|\s)([A-Z0-9][A-Za-z0-9 &'.+\-]{1,35}?)\s*[:\-–]\s*(https?://[^\s)]+)", chunk):
            name_cand = m.group(1).strip()
            if not re.search(r"\b(?:sponsored by|brought to you by|sponsors)\b", name_cand, re.I):
                add_sponsor(name_cand, m.group(2))

        # Pattern 3: inline "brought to you by State Farm." / "sponsored by Apple Card"
        for m in re.finditer(r"(?:brought to you by|sponsored by)\s+([A-Z][A-Za-z0-9 &'.+\-]{1,38}?)(?=[.,;\n\)]|\s+(?:and\s+listener|use\s+code|get\s+|save\s+|visit\s+|go\s+to\s+|create\s+))", chunk):
            raw = m.group(1).strip()
            # Split "X and Y" if short
            for part in re.split(r"\s+and\s+", raw):
                add_sponsor(part, "")

        # Pattern 4: bare URLs inside the sponsor section
        for m in re.finditer(r"https?://([^\s\)\"'>]+)", chunk):
            host = _norm_host("https://" + m.group(1))
            if host and host not in seen_keys:
                # Ignore own show slug check; add_sponsor filters non-sponsor domains
                add_sponsor(host.split(".")[0].title(), host)

    return sponsors


def _compute_orphan_speakers(sentences: list[dict], duration: float) -> dict[int, list[tuple[float, float]]]:
    """Identify low-share speakers who appear in isolated 8-160s bursts (typical of DAI ads)."""
    spk_dur: dict = {}
    spk_blocks: dict[object, list[list[float]]] = {}
    for s in sentences:
        spk = s["speaker"]
        if spk is None or spk == -1:
            continue
        dt = max(0.0, s["end"] - s["start"])
        spk_dur[spk] = spk_dur.get(spk, 0.0) + dt
        blocks = spk_blocks.setdefault(spk, [])
        if blocks and s["start"] - blocks[-1][1] <= 6.0:
            blocks[-1][1] = max(blocks[-1][1], s["end"])
        else:
            blocks.append([s["start"], s["end"]])

    orphans: dict = {}
    for spk, blocks in spk_blocks.items():
        tot = spk_dur[spk]
        if duration <= 0:
            continue
        if tot / duration < 0.12 and tot <= 240.0 and len(blocks) <= 5:
            valid = [(b[0], b[1]) for b in blocks if 8.0 <= (b[1] - b[0]) <= 165.0]
            if valid:
                orphans[spk] = valid
    return orphans


def _compute_audio_loudness_outliers(wav_path: Path | None) -> list[tuple[float, float]]:
    """Cheap 1-second RMS dBFS scan on 16 kHz mono WAV to flag sustained +3.5 dB DAI jumps."""
    if wav_path is None or not wav_path.is_file():
        return []
    try:
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate()
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            if sw != 2 or sr <= 0:
                return []
            raw = wf.readframes(wf.getnframes())
    except Exception:
        return []

    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_ch > 1:
        samples = samples.reshape(-1, n_ch).mean(axis=1)
    n_sec = len(samples) // sr
    if n_sec < 30:
        return []
    frames = samples[: n_sec * sr].reshape(n_sec, sr)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-10)
    db = 20.0 * np.log10(rms)
    # Episode speech baseline (median of active seconds above -45 dBFS)
    active = db[db > -45.0]
    if len(active) < 20:
        return []
    baseline = float(np.median(active))
    # Rolling 5s mean to avoid transient spikes
    kernel = np.ones(5, dtype=np.float32) / 5.0
    smooth = np.convolve(db, kernel, mode="same")
    loud = smooth >= (baseline + 3.5)

    spans: list[tuple[float, float]] = []
    i = 0
    while i < n_sec:
        if loud[i]:
            j = i
            while j < n_sec and loud[j]:
                j += 1
            if 12 <= (j - i) <= 130:
                spans.append((float(i), float(j)))
            i = j
        else:
            i += 1
    return spans


def propose_ad_candidates(
    sentences: list[dict],
    duration: float,
    sponsors: list[dict],
    wav_path: Path | None = None,
    context: dict | None = None,
) -> list[dict]:
    """Stage A: High-recall candidate window proposer (fast, deterministic, zero LLM calls)."""
    if not sentences:
        return []

    show = (context or {}).get("show") or {}
    ep = (context or {}).get("episode") or {}
    own_hosts = {h for h in (_norm_host(show.get("link", "")), _norm_host(ep.get("link", ""))) if h}
    own_roots = {".".join(h.split(".")[-2:]) for h in own_hosts if "." in h}

    orphans = _compute_orphan_speakers(sentences, duration)
    loud_spans = _compute_audio_loudness_outliers(wav_path)

    # Compile sponsor regexes (including 5+ char prefix tolerance for ASR typos like Fitbot/Fitbod)
    sponsor_pats: list[tuple[str, re.Pattern[str]]] = []
    for sp in sponsors:
        name = sp["name"]
        domain = sp.get("domain", "")
        parts = []
        if len(name) >= 3:
            parts.append(re.escape(name))
            # Fuzzy prefix for single-word brand names >= 5 chars (catches Fitbot vs Fitbod)
            if " " not in name and len(name) >= 5:
                parts.append(re.escape(name[:-1]) + r"[a-z]{0,3}")
        if domain:
            parts.append(re.escape(domain))
            stem = domain.split(".")[0]
            if len(stem) >= 4 and stem.lower() != name.lower():
                parts.append(re.escape(stem))
        if parts:
            sponsor_pats.append((name, re.compile(r"\b(?:" + "|".join(parts) + r")\b", re.I)))

    sent_scores = [0.0] * len(sentences)
    sent_reasons: list[list[str]] = [[] for _ in sentences]

    for idx, s in enumerate(sentences):
        text = s["text"]
        sc = 0.0
        reasons: list[str] = []

        # 1. Show-notes sponsor match
        for sp_name, sp_re in sponsor_pats:
            if sp_re.search(text):
                sc += 2.5
                reasons.append(f"sponsor:{sp_name}")
                break

        # 2. Strong lexical cues
        for tag, pat, weight in _STRONG_AD_PATTERNS:
            if pat.search(text):
                sc += weight
                reasons.append(tag)

        # 3. Medium lexical cues (skip own podcast domain URLs like atp.fm/gift or relay.fm/...)
        for tag, pat, weight in _MEDIUM_AD_PATTERNS:
            m = pat.search(text)
            if m:
                if tag in ("cta_url", "slash_url") and own_roots:
                    dm = re.search(r"([a-z0-9][a-z0-9-]*\.(?:com|co|io|ai|me|net|org|tv|fm))", m.group(0), re.I)
                    if dm:
                        h = _norm_host(dm.group(1))
                        root = ".".join(h.split(".")[-2:]) if "." in h else h
                        if h in own_hosts or root in own_roots:
                            continue
                sc += weight
                reasons.append(tag)

        # 4. Orphan speaker burst
        spk = s["speaker"]
        if spk in orphans:
            for b0, b1 in orphans[spk]:
                if s["end"] >= b0 and s["start"] <= b1:
                    sc += 2.2
                    reasons.append(f"orphan_spk:{spk}")
                    break

        # 5. Sustained loudness jump (supporting cue; strong if combined or in pre/post-roll)
        for l0, l1 in loud_spans:
            if s["end"] >= l0 and s["start"] <= l1:
                if s["start"] < 90.0 or s["start"] > max(0.0, duration - 90.0):
                    sc += 1.6
                else:
                    sc += 0.8
                reasons.append("loudness_jump")
                break

        sent_scores[idx] = sc
        sent_reasons[idx] = reasons

    # Seed sentences: strong single hit (>= 1.5) OR pair of medium hits (>= 0.9) within 45s
    seeds: list[int] = []
    med_idxs = [i for i, sc in enumerate(sent_scores) if sc >= 0.9]
    med_set: set[int] = set()
    for a in range(len(med_idxs)):
        i = med_idxs[a]
        if sent_scores[i] >= 1.5:
            med_set.add(i)
            continue
        if a + 1 < len(med_idxs):
            j = med_idxs[a + 1]
            if sentences[j]["start"] - sentences[i]["end"] <= 45.0:
                med_set.add(i)
                med_set.add(j)
    seeds = sorted(med_set)

    if not seeds:
        return []

    # Merge nearby seeds (within 75s) into contiguous hit clusters so a 2-minute ad's
    # opener ("brought to you by X") and closer ("go to X.com/show") stay in ONE window.
    clusters: list[tuple[int, int, list[str]]] = []
    c_start = seeds[0]
    c_end = seeds[0]
    c_reasons: list[str] = list(sent_reasons[seeds[0]])
    for idx in seeds[1:]:
        if sentences[idx]["start"] - sentences[c_end]["end"] <= 75.0:
            c_end = idx
            c_reasons.extend(sent_reasons[idx])
        else:
            clusters.append((c_start, c_end, sorted(set(c_reasons))))
            c_start = idx
            c_end = idx
            c_reasons = list(sent_reasons[idx])
    clusters.append((c_start, c_end, sorted(set(c_reasons))))

    # Expand each cluster with +/- context padding and split only very long windows (> 280s)
    windows: list[dict] = []
    for c_s, c_e, reasons in clusters:
        hit_t0 = sentences[c_s]["start"]
        hit_t1 = sentences[c_e]["end"]
        pad_t0 = max(0.0, hit_t0 - 22.0)
        pad_t1 = min(duration, hit_t1 + 25.0)

        w_s = c_s
        while w_s > 0 and (sentences[w_s - 1]["end"] >= pad_t0 or (c_s - w_s) < 3):
            w_s -= 1
            if hit_t0 - sentences[w_s]["start"] > 45.0 and (c_s - w_s) >= 3:
                break
        w_e = c_e
        while w_e + 1 < len(sentences) and (sentences[w_e + 1]["start"] <= pad_t1 or (w_e - c_e) < 3):
            w_e += 1
            if sentences[w_e]["end"] - hit_t1 > 50.0 and (w_e - c_e) >= 3:
                break

        # Split windows longer than 280s into overlapping 210s sub-windows (40s overlap)
        win_dur = sentences[w_e]["end"] - sentences[w_s]["start"]
        if win_dur <= 280.0 and (w_e - w_s) <= 115:
            windows.append({
                "start_id": w_s,
                "end_id": w_e,
                "start": sentences[w_s]["start"],
                "end": sentences[w_e]["end"],
                "hit_start": hit_t0,
                "hit_end": hit_t1,
                "signals": reasons,
            })
        else:
            cur_s = w_s
            while cur_s <= w_e:
                t_lim = sentences[cur_s]["start"] + 210.0
                cur_e = cur_s
                while cur_e < w_e and sentences[cur_e + 1]["start"] <= t_lim and (cur_e - cur_s) < 95:
                    cur_e += 1
                windows.append({
                    "start_id": cur_s,
                    "end_id": cur_e,
                    "start": sentences[cur_s]["start"],
                    "end": sentences[cur_e]["end"],
                    "hit_start": max(hit_t0, sentences[cur_s]["start"]),
                    "hit_end": min(hit_t1, sentences[cur_e]["end"]),
                    "signals": reasons,
                })
                if cur_e >= w_e:
                    break
                next_t = sentences[cur_e]["end"] - 40.0
                nxt = cur_e
                while nxt > cur_s + 1 and sentences[nxt - 1]["start"] >= next_t:
                    nxt -= 1
                cur_s = max(cur_s + 1, nxt)

    return windows


def _build_verify_prompt(
    sentences: list[dict],
    window: dict,
    context: dict | None,
    sponsors: list[dict],
) -> str:
    show = (context or {}).get("show") or {}
    ep = (context or {}).get("episode") or {}
    show_title = str(show.get("title") or "").strip()
    ep_title = str(ep.get("title") or "").strip()

    lines = []
    if show_title:
        lines.append(f"Podcast: {show_title}")
    if ep_title:
        lines.append(f"Episode: {ep_title}")
    if sponsors:
        sp_str = ", ".join(
            f"{s['name']} ({s['domain']})" if s.get("domain") else s["name"]
            for s in sponsors[:12]
        )
        lines.append(f"Known external sponsors from show notes: {sp_str}")

    lines.append("")
    lines.append(f"Transcript excerpt ({fmt_ts(window['start'])} - {fmt_ts(window['end'])}):")
    base = window["start_id"]
    for idx in range(base, window["end_id"] + 1):
        s = sentences[idx]
        gap_note = f" [pause {s['pause_before']:.1f}s]" if s["pause_before"] >= 1.8 else ""
        lines.append(f"[{idx - base}] ({fmt_ts(s['start'])}, {s['speaker_name']}){gap_note}: {s['text']}")
    return "\n".join(lines)


def _match_sponsor_text(text_low: str, name: str, domain: str = "") -> bool:
    sp_low = re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()
    tokens = [t for t in sp_low.split() if len(t) >= 4]
    if domain:
        stem = domain.split(".")[0].lower()
        if len(stem) >= 4 and stem not in tokens:
            tokens.append(stem)
    return any((tok in text_low) or (len(tok) >= 5 and tok[:-1] in text_low) for tok in tokens)


def _snap_sponsor_bounds(
    s_id: int,
    e_id: int,
    sponsor: str,
    sentences: list[dict],
    sponsors: list[dict],
) -> tuple[int, int, str]:
    """Expand partial sponsor_read spans back to their explicit opener and forward to their closing CTA."""
    n = len(sentences)
    opener_re = re.compile(
        r"\b(?:brought to you by|sponsored by|support for (?:the|this) show comes from|is a sponsor of|our (?:next |first |second |final )?sponsor)\b",
        re.I,
    )
    closer_re = re.compile(
        r"\b(?:thanks?(?: again| so much)? to .{1,60} for sponsoring|promo code|use (?:the )?code|discount code|"
        r"(?:go to|head (?:over )?to|visit)\s+[a-z0-9][a-z0-9-]*\.(?:com|co|io|ai|me|net|org|how)|"
        r"[a-z0-9][a-z0-9-]*\.(?:com|co|io|ai|me|how)/[a-z0-9-]+)\b",
        re.I,
    )

    # Try to canonicalize sponsor name against extracted show-notes sponsors if text in span matches one
    span_txt_low = " ".join(sentences[i]["text"].lower() for i in range(s_id, e_id + 1))
    canon_sponsor = sponsor
    canon_domain = ""
    for sp in sponsors:
        if _match_sponsor_text(sponsor.lower(), sp["name"], sp.get("domain", "")) or _match_sponsor_text(span_txt_low, sp["name"], sp.get("domain", "")):
            canon_sponsor = sp["name"]
            canon_domain = sp.get("domain", "")
            break

    # 1. Backward snap to explicit opener (within preceding 180s)
    t_start = sentences[s_id]["start"]
    for i in range(s_id - 1, -1, -1):
        if t_start - sentences[i]["start"] > 180.0:
            break
        txt = sentences[i]["text"]
        if opener_re.search(txt):
            txt_low = txt.lower()
            matched_known = next(
                (sp for sp in sponsors if _match_sponsor_text(txt_low, sp["name"], sp.get("domain", ""))),
                None,
            )
            if _match_sponsor_text(txt_low, canon_sponsor, canon_domain):
                s_id = i
                break
            if matched_known and (canon_sponsor == "Unknown Sponsor" or len(sponsor.split()) > 4 or sponsor.lower() not in span_txt_low):
                s_id = i
                canon_sponsor = matched_known["name"]
                canon_domain = matched_known.get("domain", "")
                break

    # 2. Forward snap to closing CTA if the LLM stopped early (< 35s) or missed a trailing thanks/URL sentence
    t_end = sentences[e_id]["end"]
    if (sentences[e_id]["end"] - sentences[s_id]["start"]) < 35.0:
        max_fwd = 170.0
    else:
        max_fwd = 35.0
    last_cta = e_id
    for i in range(e_id + 1, n):
        if sentences[i]["start"] - t_end > max_fwd:
            break
        txt = sentences[i]["text"]
        txt_low = txt.lower()
        # Stop if a NEW different sponsor opener starts
        if opener_re.search(txt) and not _match_sponsor_text(txt_low, canon_sponsor, canon_domain):
            break
        if closer_re.search(txt) and (
            _match_sponsor_text(txt_low, canon_sponsor, canon_domain)
            or (sentences[i]["start"] - sentences[last_cta]["end"] <= 20.0)
        ):
            last_cta = i
    e_id = last_cta
    return s_id, e_id, canon_sponsor


def _merge_verified_ads(
    raw_ads: list[dict],
    sentences: list[dict],
    sponsors: list[dict] | None = None,
) -> list[dict]:
    """Validate sentence bounds, filter degenerate spans, and deduplicate overlapping ads."""
    valid: list[dict] = []
    n = len(sentences)
    sponsors = sponsors or []
    for item in raw_ads:
        try:
            s_id = int(item["start_id"])
            e_id = int(item["end_id"])
        except (KeyError, TypeError, ValueError):
            continue
        s_id = max(0, min(n - 1, s_id))
        e_id = max(s_id, min(n - 1, e_id))
        ad_type = str(item.get("ad_type", "sponsor_read")).strip()
        if ad_type not in ("sponsor_read", "dai_ad"):
            ad_type = "sponsor_read"
        sponsor = str(item.get("sponsor") or "Unknown Sponsor").strip() or "Unknown Sponsor"
        # Trim runaway sponsor field strings from small models
        if len(sponsor) > 48:
            sponsor = sponsor.split("(")[0].split(" - ")[0].strip()[:48] or "Unknown Sponsor"
        if ad_type == "sponsor_read":
            s_id, e_id, sponsor = _snap_sponsor_bounds(s_id, e_id, sponsor, sentences, sponsors)
        t0 = float(sentences[s_id]["start"])
        t1 = float(sentences[e_id]["end"])
        dur = t1 - t0
        # Reject micro-billboards / 1-line jokes (<15s for host sponsor_read, <10s for dai_ad)
        min_dur = 15.0 if ad_type == "sponsor_read" else 10.0
        if dur < min_dur:
            continue
        reason = str(item.get("reason") or "").strip()
        valid.append({
            "start": round(t0, 2),
            "end": round(t1, 2),
            "duration": round(dur, 2),
            "ad_type": ad_type,
            "sponsor": sponsor,
            "reason": reason,
            "start_sentence": s_id,
            "end_sentence": e_id,
        })

    if not valid:
        return []

    valid.sort(key=lambda x: (x["start"], -x["duration"]))
    merged: list[dict] = [valid[0]]
    for cur in valid[1:]:
        prev = merged[-1]
        overlap = min(prev["end"], cur["end"]) - max(prev["start"], cur["start"])
        p_sp = prev["sponsor"].lower()
        c_sp = cur["sponsor"].lower()
        same_sponsor = (p_sp == c_sp) or (len(p_sp) >= 4 and (p_sp in c_sp or c_sp in p_sp))
        # Merge overlapping segments from overlapping sub-windows, or adjacent chunks of the same sponsor
        if overlap > 0 or (same_sponsor and cur["start"] - prev["end"] <= 15.0):
            # If two distinct sponsors barely touch by <= 2.5s, trim boundary instead of merging
            if not same_sponsor and overlap <= 2.5 and cur["end"] > prev["end"] + 10.0:
                cur["start"] = prev["end"]
                cur["duration"] = round(cur["end"] - cur["start"], 2)
                if cur["duration"] >= 10.0:
                    merged.append(cur)
                continue
            prev["start"] = min(prev["start"], cur["start"])
            prev["end"] = max(prev["end"], cur["end"])
            prev["duration"] = round(prev["end"] - prev["start"], 2)
            prev["start_sentence"] = min(prev["start_sentence"], cur["start_sentence"])
            prev["end_sentence"] = max(prev["end_sentence"], cur["end_sentence"])
            if prev["sponsor"] == "Unknown Sponsor" and cur["sponsor"] != "Unknown Sponsor":
                prev["sponsor"] = cur["sponsor"]
        else:
            merged.append(cur)

    for i, ad in enumerate(merged):
        ad["id"] = i
    return merged


def _heuristic_ads(windows: list[dict], sentences: list[dict]) -> list[dict]:
    """Zero-LLM fallback: use raw candidate hit spans directly."""
    out = []
    for w in windows:
        s_id = w["start_id"]
        while s_id < w["end_id"] and sentences[s_id]["end"] < w["hit_start"]:
            s_id += 1
        e_id = w["end_id"]
        while e_id > s_id and sentences[e_id]["start"] > w["hit_end"]:
            e_id -= 1
        sigs = w.get("signals") or []
        sp = next((x.split(":", 1)[1] for x in sigs if x.startswith("sponsor:")), "External Ad")
        ad_type = "dai_ad" if any(x.startswith("orphan_spk:") for x in sigs) else "sponsor_read"
        out.append({
            "start_id": s_id,
            "end_id": e_id,
            "ad_type": ad_type,
            "sponsor": sp,
            "reason": ", ".join(sigs[:5]),
        })
    return _merge_verified_ads(out, sentences)


def tag_transcript_file(path: Path, ads: list[dict]) -> int:
    """Non-destructively tag external ads onto combined.json / corrected.json."""
    data = json.loads(path.read_text())
    turns = data.get("turns")
    if not isinstance(turns, list):
        return 0

    tagged_turns = 0
    for turn in turns:
        turn.pop("is_ad", None)
        turn.pop("ad", None)
        turn.pop("ad_spans", None)
        t0 = float(turn.get("start", 0.0))
        t1 = float(turn.get("end", t0))
        tdur = max(0.01, t1 - t0)
        spans = []
        covered = 0.0
        for ad in ads:
            ov0 = max(t0, ad["start"])
            ov1 = min(t1, ad["end"])
            if ov1 - ov0 >= 1.0:
                covered += (ov1 - ov0)
                spans.append({
                    "id": ad["id"],
                    "start": round(ov0, 2),
                    "end": round(ov1, 2),
                    "ad_type": ad["ad_type"],
                    "sponsor": ad["sponsor"],
                })
        if spans:
            tagged_turns += 1
            turn["ad_spans"] = spans
            if covered / tdur >= 0.75:
                turn["is_ad"] = True
                turn["ad"] = {
                    "id": spans[0]["id"],
                    "ad_type": spans[0]["ad_type"],
                    "sponsor": spans[0]["sponsor"],
                    "start": ads[spans[0]["id"]]["start"],
                    "end": ads[spans[0]["id"]]["end"],
                }

    data["ads"] = ads
    path.write_text(json.dumps(data, indent=1))
    return tagged_turns


def tag_chapters_file(path: Path, ads: list[dict]) -> int:
    """Non-destructively tag chapters.json with external ad markers."""
    data = json.loads(path.read_text())
    chapters = data.get("chapters")
    if not isinstance(chapters, list):
        return 0

    duration = float(data.get("duration") or 0.0)
    tagged = 0
    for i, ch in enumerate(chapters):
        ch.pop("is_ad", None)
        ch.pop("ad_sponsor", None)
        ch.pop("ad_type", None)
        c0 = float(ch.get("startTime", ch.get("start", 0.0)))
        if i + 1 < len(chapters):
            c1 = float(chapters[i + 1].get("startTime", chapters[i + 1].get("start", c0)))
        else:
            c1 = duration if duration > c0 else c0 + 60.0
        cdur = max(0.01, c1 - c0)
        best_ad = None
        best_ov = 0.0
        for ad in ads:
            ov = min(c1, ad["end"]) - max(c0, ad["start"])
            if ov > best_ov:
                best_ov = ov
                best_ad = ad
        if best_ad and (best_ov / cdur >= 0.65):
            ch["is_ad"] = True
            ch["ad_sponsor"] = best_ad["sponsor"]
            ch["ad_type"] = best_ad["ad_type"]
            tagged += 1

    data["ads"] = ads
    path.write_text(json.dumps(data, indent=1))
    return tagged


CHAPTER_AD_BRACKET = re.compile(
    r"^(?:[\[(]\s*(?:ads?|sponsors?|sponsored|advertisements?)\s*[\])]\s*(?:[-–—:|]\s*)?(.*)"
    r"|(.*?)\s*[\[(]\s*(?:ads?|sponsors?|sponsored|advertisements?)\s*[\])])$",
    re.I,
)
CHAPTER_AD_PREFIX = re.compile(
    r"^(?:sponsored\s+by\s+|(?:ads?|sponsors?|sponsored|advertisements?)"
    r"(?:\s+(?:break|read|spot|segment|message))?(?:\s*#?\d+)?"
    r"(?:\s*[:|]\s*|\s+[-–—]\s*|\s*[–—]\s*))(.*)$",
    re.I,
)
CHAPTER_AD_EXACT = re.compile(
    r"^(?:ads?|sponsors?|advertisements?|(?:ad|sponsor)\s+(?:break|read|spot|segment|message))(?:\s*#?\d+)?$",
    re.I,
)


def published_chapter_ad_sponsor(title: str) -> str | None:
    raw = str(title or "").strip()
    if not raw:
        return None
    bracket = CHAPTER_AD_BRACKET.match(raw)
    prefix = None if bracket else CHAPTER_AD_PREFIX.match(raw)
    if not bracket and not prefix and not CHAPTER_AD_EXACT.match(raw):
        return None
    sponsor = ""
    if bracket:
        sponsor = (bracket.group(1) if bracket.group(1) is not None else bracket.group(2) or "").strip()
    elif prefix:
        sponsor = (prefix.group(1) or "").strip()
    if len(sponsor) > 48 or "(" in sponsor:
        cleaned = sponsor.split("(")[0].split(" - ")[0].strip()
        if cleaned:
            sponsor = cleaned
    return sponsor[:48]


def published_chapters_source(chapters_data: dict | None) -> str | None:
    if not isinstance(chapters_data, dict):
        return None
    chapters = chapters_data.get("chapters")
    if not isinstance(chapters, list) or not chapters:
        return None
    method = chapters_data.get("method")
    if method in ("embedded", "show-notes"):
        return method
    sources = {ch.get("snap_source") for ch in chapters if isinstance(ch, dict)}
    if len(sources) == 1:
        only = next(iter(sources))
        if only in ("embedded", "show-notes"):
            return only
    return None


def ads_from_published_chapters(chapters: list[dict], duration: float = 0.0) -> list[dict]:
    ads: list[dict] = []
    for i, ch in enumerate(chapters or []):
        if not isinstance(ch, dict):
            continue
        sponsor = published_chapter_ad_sponsor(ch.get("title", ""))
        if sponsor is None:
            continue
        try:
            start = float(ch.get("startTime", ch.get("start")))
        except (TypeError, ValueError):
            continue
        end_val = ch.get("endTime", ch.get("end"))
        if end_val is None:
            if i + 1 < len(chapters) and isinstance(chapters[i + 1], dict):
                end_val = chapters[i + 1].get("startTime", chapters[i + 1].get("start"))
            else:
                end_val = duration
        try:
            end = float(end_val)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(start) and math.isfinite(end) and end > start):
            continue
        ads.append(
            {
                "id": len(ads),
                "start": round(start, 2),
                "end": round(end, 2),
                "duration": round(end - start, 2),
                "ad_type": "sponsor_read",
                "sponsor": sponsor,
                "reason": f"Published chapter: {str(ch.get('title') or '').strip()}",
            }
        )
    return ads


def detect_ads(
    transcript_data: dict,
    *,
    context: dict | None = None,
    chapters_data: dict | None = None,
    wav_path: Path | None = None,
    method: str = "hybrid",
    embed_model: str = "BAAI/bge-small-en-v1.5",
    adapter: str = "codex",
    model: str | None = None,
    effort: str | None = None,
    base_url: str | None = None,
    timeout: int = 180,
    concurrency: int = 4,
    heuristic_only: bool = False,
) -> dict:
    t0 = time.time()
    turns = transcript_data.get("turns") or []
    duration = float(transcript_data.get("duration") or (turns[-1]["end"] if turns else 0.0))
    sponsors = extract_show_notes_sponsors(context)
    pub_source = published_chapters_source(chapters_data)
    if pub_source:
        chapters = chapters_data.get("chapters") or []
        ch_dur = float(chapters_data.get("duration") or 0.0)
        ep_dur = max(duration, ch_dur)
        ads = ads_from_published_chapters(chapters, ep_dur)
        ad_seconds = round(sum(a["duration"] for a in ads), 2)
        return {
            "method": f"published chapters ({pub_source})",
            "adapter": None,
            "model": None,
            "duration": round(ep_dur, 2),
            "elapsed_seconds": round(time.time() - t0, 2),
            "candidate_windows": len(chapters),
            "llm_calls": 0,
            "llm_errors": 0,
            "show_notes_sponsors": [s["name"] for s in sponsors],
            "ad_count": len(ads),
            "ad_seconds": ad_seconds,
            "ad_fraction": round(ad_seconds / ep_dur, 4) if ep_dur > 0 else 0.0,
            "ads": ads,
        }

    if method == "classifier" and not heuristic_only:
        import ad_classifier
        import chapterize

        raw_turns = [{k: v for k, v in t.items() if k != "speaker_name"} for t in turns]
        beats = chapterize.build_segments(raw_turns, target_words=45)
        emb = chapterize.embed_segments_bge(beats, model_name=embed_model) if beats else np.zeros((0, 384), dtype=np.float32)
        pcm = ad_classifier.load_wav_16k(wav_path)
        show_title = str(((context or {}).get("show") or {}).get("title") or "")
        cls = ad_classifier.classify_ads_from_beats(
            beats,
            turns,
            emb,
            pcm16k=pcm,
            duration=duration,
            show_title=show_title,
            sponsors=sponsors,
        )
        ads = cls["ads"]
        ad_seconds = round(sum(a["duration"] for a in ads), 2)
        return {
            "method": "classifier",
            "adapter": None,
            "model": embed_model,
            "duration": round(duration, 2),
            "elapsed_seconds": round(time.time() - t0, 2),
            "candidate_windows": len(beats),
            "llm_calls": 0,
            "llm_errors": 0,
            "dai_spans": cls["dai_spans"],
            "show_notes_sponsors": [s["name"] for s in sponsors],
            "ad_count": len(ads),
            "ad_seconds": ad_seconds,
            "ad_fraction": round(ad_seconds / duration, 4) if duration > 0 else 0.0,
            "ads": ads,
        }

    sentences = segment_sentences(turns)
    windows = propose_ad_candidates(sentences, duration, sponsors, wav_path=wav_path, context=context)

    raw_ads: list[dict] = []
    usage_total = {"calls": 0, "errors": 0}

    if heuristic_only:
        ads = _heuristic_ads(windows, sentences)
    elif windows:
        def _verify_one(w: dict) -> list[dict]:
            prompt = _build_verify_prompt(sentences, w, context, sponsors)
            try:
                res, _meta = run_agent(
                    adapter,
                    system_prompt=AD_VERIFY_SYSTEM_PROMPT,
                    user_prompt=prompt,
                    schema=AD_VERIFY_SCHEMA,
                    model=model,
                    effort=effort,
                    base_url=base_url,
                    timeout=timeout,
                )
                usage_total["calls"] += 1
                if not isinstance(res, dict) or res.get("verdict") != "external_ad":
                    return []
                expl = str(res.get("explanation") or "").strip()
                items = res.get("ads")
                if not isinstance(items, list):
                    return []
                out = []
                base = w["start_id"]
                max_local = w["end_id"] - base
                for it in items:
                    if isinstance(it, dict):
                        it = dict(it)
                        try:
                            ls = int(it["start_id"])
                            le = int(it["end_id"])
                        except (KeyError, TypeError, ValueError):
                            continue
                        # Map local [0..K-1] back to global sentence IDs (also tolerate global IDs if already in range)
                        if base > 0 and base <= ls <= w["end_id"] and base <= le <= w["end_id"]:
                            gs, ge = ls, le
                        else:
                            gs = base + max(0, min(max_local, ls))
                            ge = base + max(0, min(max_local, le))
                        it["start_id"] = min(gs, ge)
                        it["end_id"] = max(gs, ge)
                        it.setdefault("reason", expl)
                        out.append(it)
                return out
            except Exception as exc:
                usage_total["errors"] += 1
                print(f"[ads] warning: window {fmt_ts(w['start'])}-{fmt_ts(w['end'])} failed: {exc}", file=sys.stderr)
                return []

        max_w = max(1, min(concurrency, len(windows)))
        if max_w == 1:
            for w in windows:
                raw_ads.extend(_verify_one(w))
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_w) as pool:
                for batch in pool.map(_verify_one, windows):
                    raw_ads.extend(batch)

        ads = _merge_verified_ads(raw_ads, sentences, sponsors)
    else:
        ads = []

    ad_seconds = round(sum(a["duration"] for a in ads), 2)
    return {
        "method": "heuristic" if heuristic_only else "hybrid",
        "adapter": None if heuristic_only else adapter,
        "model": None if heuristic_only else model,
        "duration": round(duration, 2),
        "elapsed_seconds": round(time.time() - t0, 2),
        "candidate_windows": len(windows),
        "llm_calls": usage_total["calls"],
        "llm_errors": usage_total["errors"],
        "show_notes_sponsors": [s["name"] for s in sponsors],
        "ad_count": len(ads),
        "ad_seconds": ad_seconds,
        "ad_fraction": round(ad_seconds / duration, 4) if duration > 0 else 0.0,
        "ads": ads,
    }


def render_ads_markdown(result: dict) -> str:
    ads = result.get("ads") or []
    lines = [
        f"# Detected External Ads ({len(ads)}, {fmt_ts(result.get('ad_seconds', 0))} total, "
        f"{result.get('ad_fraction', 0) * 100:.1f}% of episode)",
        "",
    ]
    if not ads:
        lines.append("_No external advertisements detected._")
        return "\n".join(lines) + "\n"
    for ad in ads:
        lines.append(
            f"- **[{fmt_ts(ad['start'])} - {fmt_ts(ad['end'])}]** ({ad['duration']:.0f}s) "
            f"`{ad['ad_type']}` — **{ad['sponsor']}**"
            + (f": {ad['reason']}" if ad.get("reason") else "")
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect and tag external podcast advertisements")
    parser.add_argument("input", help="combined.json or corrected.json")
    parser.add_argument("out", help="Output ads.json path (ads.md is written alongside it)")
    parser.add_argument("--context", help="Optional context.json (RSS show info & show notes)")
    parser.add_argument("--chapters", help="Optional chapters.json (uses published Ad/Sponsor chapters deterministically)")
    parser.add_argument("--audio", help="Optional 16 kHz mono WAV for acoustic cues")
    parser.add_argument("--method", choices=["classifier", "hybrid", "heuristic"], default="hybrid",
                        help="Detection method when published chapters are absent (default: hybrid)")
    parser.add_argument("--embed-model", default="BAAI/bge-small-en-v1.5",
                        help="BGE embedding model for --method classifier")
    parser.add_argument("--adapter", choices=ADAPTERS, default="codex")
    parser.add_argument("--model", help="LLM model name for Stage B verification")
    parser.add_argument("--effort", help="Reasoning effort (low/medium/high)")
    parser.add_argument("--base-url", help="Custom base URL for openai/ollama/anthropic adapters")
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--heuristic-only", action="store_true", help="Skip Stage B LLM verification (fast baseline)")
    parser.add_argument(
        "--tag",
        action="append",
        default=[],
        help="Non-destructively tag detected ads onto this JSON file (combined.json, corrected.json, or chapters.json); repeatable",
    )
    args = parser.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.out)
    transcript_data = json.loads(in_path.read_text())
    context = json.loads(Path(args.context).read_text()) if args.context and Path(args.context).is_file() else None
    chapters_data = json.loads(Path(args.chapters).read_text()) if args.chapters and Path(args.chapters).is_file() else None
    wav_path = Path(args.audio) if args.audio else None

    result = detect_ads(
        transcript_data,
        context=context,
        chapters_data=chapters_data,
        wav_path=wav_path,
        method="heuristic" if args.heuristic_only else args.method,
        embed_model=args.embed_model,
        adapter=args.adapter,
        model=args.model,
        effort=args.effort,
        base_url=args.base_url,
        timeout=args.timeout,
        concurrency=args.concurrency,
        heuristic_only=args.heuristic_only or args.method == "heuristic",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=1))
    md_path = out_path.with_suffix(".md")
    md_path.write_text(render_ads_markdown(result))

    for tag_arg in args.tag:
        tp = Path(tag_arg)
        if not tp.is_file():
            continue
        raw = json.loads(tp.read_text())
        if isinstance(raw.get("turns"), list):
            n_t = tag_transcript_file(tp, result["ads"])
            print(f"[ads] tagged {n_t} turn(s) in {tp}")
        elif isinstance(raw.get("chapters"), list):
            n_c = tag_chapters_file(tp, result["ads"])
            print(f"[ads] tagged {n_c} chapter(s) in {tp}")

    print(
        f"[ads] {result['ad_count']} external ad(s) ({result['ad_seconds']:.1f}s, "
        f"{result['ad_fraction']*100:.1f}%) from {result['candidate_windows']} window(s) "
        f"in {result['elapsed_seconds']:.1f}s -> {out_path}"
    )


if __name__ == "__main__":
    main()
