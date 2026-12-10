"""Automatic podcast chapterization with word-level timestamp snapping.

Takes a diarized (and optionally corrected) transcript JSON containing turns and
word timestamps, builds a fine-grained timestamped segment index (splitting long
monologues at sentence boundaries so mid-turn topic shifts are captured cleanly),
asks a pluggable agent/LLM adapter for chapter boundaries in a single whole-episode
pass, and snaps each chapter start to the exact word-level timestamp of its
opening quote.

Outputs:
- <out>.json    Podcasting 2.0 (v1.2.0) compatible chapters + metadata & summaries
- <out>.ffmeta  FFMETADATA1 chapter file ready for ffmpeg embedding
- <out>.md      Human-readable chapter list with timestamps and summaries
"""

import argparse
import json
import re
import time
from pathlib import Path

from adapters import ADAPTERS, run_agent
from rss import format_context_block, parse_rss_context


def fmt_time(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}"


def _norm_tok(word: str) -> str:
    return re.sub(r"[^a-z0-9]", "", word.lower())


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'“‘(\[])", text.strip())
    return [p.strip() for p in parts if p.strip()]


def _align_sentence_starts(turn: dict, sentences: list[str]) -> list[float]:
    """Map each sentence in a turn to its best word-level start timestamp."""
    words = turn.get("words") or []
    t_start = float(turn["start"])
    t_end = float(turn["end"])
    if not sentences:
        return []
    if len(sentences) == 1 or not words:
        if not words:
            total_chars = max(1, sum(len(s) for s in sentences))
            pos = 0
            out = []
            for s in sentences:
                out.append(t_start + (t_end - t_start) * (pos / total_chars))
                pos += len(s)
            return out
        return [float(words[0]["start"])]

    norm_words = [_norm_tok(w.get("text", "")) for w in words]
    n_words = len(norm_words)
    starts = [float(words[0]["start"])]
    cursor = 0

    for sent in sentences[1:]:
        # Advance cursor by approximate prior tokens, then search locally for the sentence anchor
        anchor = [_norm_tok(tok) for tok in sent.split()[:4]]
        anchor = [a for a in anchor if a]
        if not anchor:
            starts.append(float(words[min(cursor, n_words - 1)]["start"]))
            continue

        best_idx = None
        best_score = 0
        search_end = min(n_words, cursor + 220)
        for i in range(cursor, search_end):
            if norm_words[i] != anchor[0]:
                continue
            score = 1
            for k in range(1, len(anchor)):
                if i + k < n_words and norm_words[i + k] == anchor[k]:
                    score += 1
            if score > best_score:
                best_score = score
                best_idx = i
                if score >= min(3, len(anchor)):
                    break

        if best_idx is not None:
            starts.append(float(words[best_idx]["start"]))
            cursor = best_idx + 1
        else:
            # Fallback: proportional position by character offset
            starts.append(float(words[min(cursor, n_words - 1)]["start"]))

    return starts


def build_segments(turns: list[dict], *, target_words: int = 45) -> list[dict]:
    """Flatten turns into compact timestamped segments, splitting long turns at sentence beats."""
    segments: list[dict] = []
    for tidx, turn in enumerate(turns):
        speaker = turn.get("speaker_name") or f"Speaker {turn.get('speaker', '?')}"
        text = turn["text"].strip()
        if not text:
            continue
        dur = float(turn["end"]) - float(turn["start"])
        wc = len(text.split())

        if dur <= 25.0 and wc <= target_words + 15:
            segments.append(
                {
                    "id": len(segments),
                    "turn": tidx,
                    "speaker": speaker,
                    "start": float(turn["start"]),
                    "end": float(turn["end"]),
                    "text": text,
                }
            )
            continue

        sentences = _split_sentences(text)
        if len(sentences) <= 1:
            segments.append(
                {
                    "id": len(segments),
                    "turn": tidx,
                    "speaker": speaker,
                    "start": float(turn["start"]),
                    "end": float(turn["end"]),
                    "text": text,
                }
            )
            continue

        sent_starts = _align_sentence_starts(turn, sentences)
        # Group short consecutive sentences into beats of ~target_words while preserving sentence starts
        buf_sents: list[str] = []
        buf_start = sent_starts[0]
        buf_words = 0

        for si, sent in enumerate(sentences):
            sw = len(sent.split())
            if buf_sents and (buf_words + sw > target_words or (sent_starts[si] - buf_start) >= 18.0):
                seg_end = sent_starts[si]
                segments.append(
                    {
                        "id": len(segments),
                        "turn": tidx,
                        "speaker": speaker,
                        "start": buf_start,
                        "end": seg_end,
                        "text": " ".join(buf_sents),
                    }
                )
                buf_sents = [sent]
                buf_start = sent_starts[si]
                buf_words = sw
            else:
                buf_sents.append(sent)
                buf_words += sw

        if buf_sents:
            segments.append(
                {
                    "id": len(segments),
                    "turn": tidx,
                    "speaker": speaker,
                    "start": buf_start,
                    "end": float(turn["end"]),
                    "text": " ".join(buf_sents),
                }
            )

    return segments


def snap_quote_timestamp(
    quote: str,
    seg_id: int,
    segments: list[dict],
    turns: list[dict],
) -> tuple[float, str]:
    """Snap a chapter boundary to the exact word-level timestamp of `start_quote`."""
    if not segments:
        return 0.0, "empty"
    seg_id = max(0, min(seg_id, len(segments) - 1))
    seg = segments[seg_id]
    q_toks = [_norm_tok(t) for t in quote.split() if _norm_tok(t)]
    if not q_toks:
        return seg["start"], "segment_start"

    # Search the target turn and immediate neighboring turns (±1 segment) for the best match
    cand_seg_ids = [s for s in (seg_id, seg_id - 1, seg_id + 1) if 0 <= s < len(segments)]
    best_time = None
    best_score = 0.0
    best_src = "segment_start"

    for csid in cand_seg_ids:
        cseg = segments[csid]
        turn = turns[cseg["turn"]]
        words = turn.get("words") or []
        if not words:
            continue
        # Restrict word window to slightly around the candidate segment's time span
        win_start = cseg["start"] - 3.0
        win_end = cseg["end"] + 3.0
        win_words = [w for w in words if win_start <= float(w["start"]) <= win_end]
        if not win_words:
            win_words = words
        nw = [_norm_tok(w.get("text", "")) for w in win_words]
        q_len = min(8, len(q_toks))
        q_slice = q_toks[:q_len]

        for i in range(len(nw)):
            if nw[i] != q_slice[0]:
                continue
            hits = 0
            for k in range(q_len):
                if i + k < len(nw) and nw[i + k] == q_slice[k]:
                    hits += 1
            ratio = hits / q_len
            # Slight preference for the exact requested segment
            bonus = 0.05 if csid == seg_id else 0.0
            if ratio >= 0.5 and (ratio + bonus) > best_score:
                best_score = ratio + bonus
                best_time = float(win_words[i]["start"])
                best_src = f"word_snap(S{csid}, match={hits}/{q_len})"
                if hits == q_len and csid == seg_id:
                    return best_time, best_src

    if best_time is not None:
        return best_time, best_src
    return seg["start"], "segment_start"


CHAPTER_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["chapters"],
    "properties": {
        "chapters": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["segment_id", "start_quote", "title", "summary"],
                "properties": {
                    "segment_id": {"type": "integer"},
                    "start_quote": {"type": "string"},
                    "title": {"type": "string"},
                    "summary": {"type": "string"},
                },
            },
        }
    },
}

CHAPTER_SYSTEM_PROMPT = """You are generating podcast chapters for a full episode transcript.

Rules:
- Cover the entire episode in chronological order, starting with segment_id 0 (the opening of the show).
- Create a new chapter at the EXACT moment a new topic, listener question, news item, theme song / music break, after-show, or bonus segment begins — right where the host introduces or pivots to it (not minutes earlier or later).
- Use concise, natural podcast chapter titles (3–8 words, like a human producer would write in a podcast player).
- If show notes are provided, use them for canonical names, spellings, and topic awareness, but remember:
  * Some show-notes bullets are supporting links within ONE chapter — do NOT invent separate chapters for every link.
  * Some real chapters on air (banter, tangents, theme songs, after-show discussions) may NOT be listed in the show notes — include them if they are distinct segments.
- Do NOT split a single continuous topic into micro-chapters. Typical chapters last 2–20 minutes, though distinct short items (e.g. a 1–2 minute news item or a ~1 minute ending theme) SHOULD get their own chapter.
- For each chapter, provide:
  * `segment_id`: the integer ID `N` from `[SN ...]` where the chapter starts.
  * `start_quote`: the first 5–10 verbatim words where that new chapter starts (copied from that segment so we can snap to the exact word timestamp).
  * `title`: concise chapter title.
  * `summary`: one concise sentence summarizing what is discussed in that chapter.
- Return ONLY JSON matching the provided schema."""


def build_chapter_prompt(
    segments: list[dict],
    total_duration: float,
    context_block: str | None = None,
) -> str:
    parts = []
    if context_block:
        parts.append(context_block)
    parts.append(f"## Episode Duration\nTotal length: {fmt_time(total_duration)} ({total_duration:.1f}s)\n")
    parts.append("## Timestamped Transcript Segments")
    for seg in segments:
        parts.append(f"[S{seg['id']} {fmt_time(seg['start'])}] {seg['speaker']}: {seg['text']}")
    return "\n".join(parts)


def write_ffmetadata(path: Path, chapters: list[dict], duration: float) -> None:
    lines = [";FFMETADATA1"]
    for ch in chapters:
        start_ms = int(round(ch["startTime"] * 1000))
        end_ms = int(round(ch["endTime"] * 1000))
        title = ch["title"].replace("\\", "\\\\").replace("=", "\\=").replace(";", "\\;").replace("#", "\\#").replace("\n", " ")
        lines.extend(
            [
                "[CHAPTER]",
                "TIMEBASE=1/1000",
                f"START={start_ms}",
                f"END={end_ms}",
                f"title={title}",
            ]
        )
    path.write_text("\n".join(lines) + "\n")


def load_context(args) -> dict | None:
    if args.blind:
        return None
    if args.context:
        with open(args.context) as f:
            return json.load(f)
    if args.rss:
        return parse_rss_context(args.rss, args.episode)
    return None


def main():
    parser = argparse.ArgumentParser(description="Automatic podcast chapterization with word-level timestamp snapping")
    parser.add_argument("transcript", help="Path to corrected.json or combined.json")
    parser.add_argument("out", help="Output JSON path (also writes .ffmeta and .md)")
    parser.add_argument("--context", help="Optional context.json (from rss.py)")
    parser.add_argument("--rss", help="Optional RSS feed path/URL")
    parser.add_argument("--episode", help="Episode number/title match for --rss")
    parser.add_argument("--blind", action="store_true", help="Ignore show notes/context (transcript-only chapterization)")
    parser.add_argument("--adapter", choices=ADAPTERS, default="codex", help="Agent/LLM adapter (default: codex)")
    parser.add_argument("--model", help="Optional model override")
    parser.add_argument("--effort", help="Optional reasoning effort (e.g. low, medium, high)")
    parser.add_argument("--base-url", help="Optional custom API base URL")
    parser.add_argument("--timeout", type=int, default=300, help="Agent call timeout in seconds (default: 300)")
    parser.add_argument("--target-words", type=int, default=45, help="Target words per timestamped beat (default: 45)")
    parser.add_argument("--dry-run", action="store_true", help="Build prompt & print stats without calling the agent")
    args = parser.parse_args()

    data = json.loads(Path(args.transcript).read_text())
    turns = data["turns"]
    total_duration = float(turns[-1]["end"]) if turns else 0.0

    ctx = load_context(args)
    context_block = format_context_block(ctx) if ctx else None
    segments = build_segments(turns, target_words=args.target_words)
    prompt = build_chapter_prompt(segments, total_duration, context_block=context_block)

    if args.dry_run:
        mode = "blind (transcript-only)" if not context_block else "show-notes-assisted"
        print(f"Mode: {mode}")
        print(f"Adapter: {args.adapter} (model={args.model or 'default'}, effort={args.effort or 'default'})")
        print(f"Segments: {len(segments)} from {len(turns)} turns ({fmt_time(total_duration)})")
        print(f"Prompt size: {len(prompt):,} chars (~{len(prompt)//4:,} tokens)")
        return

    started = time.time()
    mode = "blind" if not context_block else "with-context"
    print(
        f"Chapterizing {len(segments)} segments ({fmt_time(total_duration)}, {mode}) "
        f"via {args.adapter} ({args.model or 'default'})...",
        flush=True,
    )
    resp, usage = run_agent(
        args.adapter,
        system_prompt=CHAPTER_SYSTEM_PROMPT,
        user_prompt=prompt,
        schema=CHAPTER_SCHEMA,
        model=args.model,
        effort=args.effort,
        base_url=args.base_url,
        timeout=args.timeout,
    )
    elapsed = time.time() - started

    raw_chapters = resp.get("chapters", [])
    resolved = []
    for idx, ch in enumerate(raw_chapters):
        sid = int(ch.get("segment_id", 0))
        quote = (ch.get("start_quote") or "").strip()
        title = (ch.get("title") or f"Chapter {idx + 1}").strip()
        summary = (ch.get("summary") or "").strip()
        ts, snap_src = snap_quote_timestamp(quote, sid, segments, turns)
        if idx == 0 and ts < 15.0:
            ts = 0.0
            snap_src = "snapped_to_0"
        resolved.append(
            {
                "startTime": round(ts, 2),
                "title": title,
                "summary": summary,
                "segment_id": sid,
                "start_quote": quote,
                "snap_source": snap_src,
            }
        )

    # Sort chronologically and drop near-duplicate boundaries (< 10s apart)
    resolved.sort(key=lambda c: c["startTime"])
    cleaned = []
    for ch in resolved:
        if cleaned and (ch["startTime"] - cleaned[-1]["startTime"]) < 10.0:
            continue
        cleaned.append(ch)
    if cleaned and cleaned[0]["startTime"] > 15.0:
        cleaned.insert(
            0,
            {
                "startTime": 0.0,
                "title": "Introduction",
                "summary": "",
                "segment_id": 0,
                "start_quote": "",
                "snap_source": "auto_intro",
            },
        )
    elif cleaned:
        cleaned[0]["startTime"] = 0.0

    for i, ch in enumerate(cleaned):
        ch["endTime"] = round(cleaned[i + 1]["startTime"], 2) if i + 1 < len(cleaned) else round(total_duration, 2)
        ch["timestamp"] = fmt_time(ch["startTime"])

    out_json = Path(args.out)
    out_ffmeta = Path(args.out.removesuffix(".json") + ".ffmeta")
    out_md = Path(args.out.removesuffix(".json") + ".md")

    payload = {
        "version": "1.2.0",
        "adapter": args.adapter,
        "model": args.model or "default",
        "effort": args.effort or "default",
        "mode": mode,
        "wall_seconds": round(elapsed, 2),
        "duration": round(total_duration, 2),
        "usage": usage,
        "chapters": cleaned,
    }
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    write_ffmetadata(out_ffmeta, cleaned, total_duration)

    md_lines = [f"# Chapters ({len(cleaned)}, {mode}, {args.model or args.adapter})\n"]
    for ch in cleaned:
        md_lines.append(f"- **{ch['timestamp']}** — **{ch['title']}**")
        if ch["summary"]:
            md_lines.append(f"  {ch['summary']}")
    out_md.write_text("\n".join(md_lines) + "\n")

    print(f"done in {elapsed:.1f}s: {len(cleaned)} chapters -> {out_md}")
    for ch in cleaned:
        print(f"  {ch['timestamp']}  {ch['title']}  [{ch['snap_source']}]")


if __name__ == "__main__":
    main()
