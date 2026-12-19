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
import concurrent.futures
import json
import re
import time
from pathlib import Path

from adapters import ADAPTERS, run_agent
from transcript_text import words_text
from published_chapters import published_chapters
from rss import format_context_block, parse_rss_context


def fmt_time(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}"


def _norm_tok(word: str) -> str:
    return re.sub(r"[^a-z0-9]", "", word.lower())


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[。！？؟])\s*|(?<=[.!?])\s+(?=[A-Z0-9\"'“‘(\[])", text.strip())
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
        wc = len(turn.get("words") or text.split())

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

        # A whitespace count cannot locate sentence starts in continuous text.
        words = turn.get("words") or []
        aligned = words and words_text(words) == text
        offsets, indices = [], []
        cursor = index = end = 0
        for sentence in sentences:
            at = text.index(sentence, cursor)
            offsets.append(at)
            cursor = at + len(sentence)
            if aligned:
                while end <= at and index < len(words):
                    word = words[index]
                    end += (len(word.get("before", " ")) if index else 0) + len(word["text"])
                    index += 1
                indices.append(index - 1)
        if aligned:
            starts = [float(words[i]["start"]) for i in indices]
            indices.append(len(words))
        else:
            starts = _align_sentence_starts(turn, sentences)

        first = size = 0
        for i, sentence in enumerate(sentences):
            count = indices[i + 1] - indices[i] if aligned else len(sentence.split())
            if i > first and (size + count > target_words or starts[i] - starts[first] >= 18):
                segments.append({
                    "id": len(segments), "turn": tidx, "speaker": speaker,
                    "start": starts[first], "end": starts[i],
                    "text": text[offsets[first]:offsets[i]].rstrip(),
                })
                first = i
                size = 0
            size += count
        segments.append({
            "id": len(segments), "turn": tidx, "speaker": speaker,
            "start": starts[first], "end": float(turn["end"]), "text": text[offsets[first]:],
        })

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

CHAPTER_SYSTEM_PROMPT = """You are generating podcast chapters for a full episode transcript. Use the language of the transcript for titles and summaries.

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


SINGLE_TITLE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["title", "summary"],
    "properties": {
        "title": {"type": "string"},
        "summary": {"type": "string"},
    },
}

SINGLE_TITLE_SYSTEM_PROMPT = """Write a concise podcast chapter title and 1-sentence summary for ONLY the specific topic discussed in the Transcript Excerpt.
Use the spoken language of the excerpt for both fields. Keep names in their original spelling.

Rules:
- `title`: 3-7 words naming the SPECIFIC subject discussed in the Transcript Excerpt (like a human podcast producer).
- NEVER reuse the podcast's overall episode title or tagline as the chapter title, and never copy filler greetings ("Hello and welcome").
- `summary`: one concise, concrete sentence summarizing what is discussed in this excerpt.
- If an Optional Spelling Reference appears after the excerpt, use it ONLY to spell names/products that actually appear in the excerpt.
- Return ONLY JSON matching the schema."""


def embed_segments_bge(segments: list[dict], model_id: str = "BAAI/bge-small-en-v1.5", batch_size: int = 64):
    """Embed timestamped beats with a local HuggingFace encoder (BGE CLS pooling + L2 norm)."""
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    try:
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        model = AutoModel.from_pretrained(model_id, local_files_only=True).to(device).eval()
    except Exception:
        tok = AutoTokenizer.from_pretrained(model_id)
        model = AutoModel.from_pretrained(model_id).to(device).eval()

    texts = [f"{s['speaker']}: {s['text']}" for s in segments]
    out = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            enc = tok(
                texts[i : i + batch_size],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(device)
            h = model(**enc).last_hidden_state[:, 0]
            h = torch.nn.functional.normalize(h, p=2, dim=-1)
            out.append(h.float().cpu().numpy())
    if device == "mps":
        torch.mps.empty_cache()
    return np.vstack(out) if out else np.zeros((0, 384), dtype=np.float32)


def adaptive_dp_segment(
    embs,
    segments: list[dict],
    total_duration: float,
    *,
    lam_scale: float = 5.0,
    min_len: int = 3,
    min_per_chapter_min: float = 10.0,
    max_per_chapter_min: float = 3.0,
) -> tuple[list[int], float, float]:
    """Variance-prior penalized DP segmentation with monotonic density-bounded binary search.

    Returns `(cut_segment_indices, chosen_lambda, episode_variance)`.
    """
    import numpy as np

    n = len(segments)
    if n < 2 * min_len:
        return [], 0.0, 0.0

    mean_e = embs.mean(axis=0)
    var_ep = float(max(0.05, 1.0 - float(np.dot(mean_e, mean_e))))
    lam0 = lam_scale * var_ep

    cs = np.vstack([np.zeros((1, embs.shape[1]), dtype=np.float32), np.cumsum(embs, axis=0)])
    G = np.full((n + 1, n + 1), -np.inf, dtype=np.float32)
    times = np.array([0, *(s["start"] for s in segments[1:]), total_duration])
    valid = (times >= 30) & (times <= total_duration - 25)
    limits = np.searchsorted(times, times + min_per_chapter_min * 60, side="right")
    for a in range(n - min_len + 1):
        if a and not valid[a]:
            continue
        b_min = a + min_len
        # As in the browser, an overlong span is allowed only when there
        # is no valid transcript boundary with enough beats on either side.
        split = b_min
        while split < n and not valid[split]:
            split += 1
        b_max = min(n + 1, max(split + min_len, int(limits[a])))
        diff = cs[b_min:b_max] - cs[a]
        lens = np.arange(min_len, b_max - a, dtype=np.float32)
        G[a, b_min:b_max] = np.sum(diff * diff, axis=1) / lens

    bonus = np.zeros(n + 1, dtype=np.float32)
    for i in range(1, n):
        gap = segments[i]["start"] - segments[i - 1]["end"]
        if gap >= 1.5:
            bonus[i] += 0.15 * min(gap, 5.0)
        sp0, sp1 = segments[i - 1]["speaker"].lower(), segments[i]["speaker"].lower()
        if ("music" in sp1 or "theme" in sp1) != ("music" in sp0 or "theme" in sp0):
            bonus[i] += 0.40

    def _solve(lam: float) -> list[int]:
        dp = np.full(n + 1, -np.inf, dtype=np.float32)
        parent = np.zeros(n + 1, dtype=np.int32)
        dp[0] = 0.0
        for b in range(min_len, n + 1):
            best = float(G[0, b])
            best_a = 0
            a_hi = b - min_len + 1
            if a_hi > min_len:
                scores = dp[min_len:a_hi] + G[min_len:a_hi, b] + bonus[min_len:a_hi] - lam
                off = int(np.argmax(scores))
                if float(scores[off]) > best:
                    best = float(scores[off])
                    best_a = min_len + off
            dp[b] = best
            parent[b] = best_a
        cuts = []
        cur = int(parent[n])
        while cur > 0:
            cuts.append(cur)
            cur = int(parent[cur])
        cuts.reverse()
        return cuts

    cuts = _solve(lam0)
    dur_min = total_duration / 60.0
    if dur_min < 8.0:
        return cuts, lam0, var_ep

    lo_ch = max(2, int(dur_min / min_per_chapter_min + 0.5))
    hi_ch = max(lo_ch + 2, int(dur_min / max_per_chapter_min + 0.5))
    n0 = len(cuts) + 1
    if lo_ch < n0 < hi_ch:
        return cuts, lam0, var_ep

    # Keep the solution closest to the target, favoring more cuts on ties.
    target = (lo_ch + hi_ch + 1) // 2
    lo, hi = (0.0, lam0) if n0 < target else (lam0, max(2.5, 2 * lam0))
    chosen_lam = lam0
    distance = abs(n0 - target)
    for _ in range(12):
        if not distance:
            break
        mid = 0.5 * (lo + hi)
        mid_cuts = _solve(mid)
        nc = len(mid_cuts) + 1
        delta = abs(nc - target)
        if delta < distance or (delta == distance and len(mid_cuts) > len(cuts)):
            distance, chosen_lam, cuts = delta, mid, mid_cuts
        if nc < target:
            hi = mid
        else:
            lo = mid
    return cuts, chosen_lam, var_ep


def _span_excerpt(span_segs: list[dict], head_words: int = 95, mid_words: int = 55) -> str:
    words = " ".join(s["text"] for s in span_segs).split()
    if len(words) <= head_words + mid_words:
        return " ".join(words)
    mid = len(words) // 2
    return " ".join(words[:head_words]) + " ... " + " ".join(words[mid : mid + mid_words])


def _spelling_hints(ctx: dict | None) -> str:
    if not ctx:
        return ""
    hints = []
    show_title = (ctx.get("show") or {}).get("title")
    if show_title:
        hints.append(f"Show: {show_title}")
    notes = (ctx.get("episode") or {}).get("show_notes") or ""
    if notes:
        clean_lines = []
        for line in notes.splitlines():
            line = re.sub(r"\(https?://[^)]+\)", "", line)
            line = re.sub(r"https?://\S+", "", line)
            line = re.sub(r"^[\s•\-\*–—\u200e]+", "", line).strip(" :-–—")
            if 4 <= len(line) <= 90 and not line.lower().startswith(("this episode", "links and show", "get ", "submit ")):
                clean_lines.append(line)
        if clean_lines:
            hints.append("Topics/Names in show notes: " + "; ".join(clean_lines[:20])[:600])
    if not hints:
        return ""
    return "\n\n## Optional Spelling Reference (ONLY use names that appear in the excerpt above)\n" + "\n".join(hints)


def run_local_dp_chapterize(
    segments: list[dict],
    total_duration: float,
    ctx: dict | None,
    args,
) -> tuple[list[dict], dict]:
    """Local embedding DP segmentation + optional per-chapter small-LLM titling."""
    t_dp0 = time.time()
    embs = embed_segments_bge(segments, model_id=args.embed_model)
    cuts, chosen_lam, var_ep = adaptive_dp_segment(
        embs, segments, total_duration, lam_scale=args.lambda_scale
    )
    dp_s = time.time() - t_dp0

    starts = [0] + cuts
    spans = [(starts[i], starts[i + 1] if i + 1 < len(starts) else len(segments)) for i in range(len(starts))]
    hint_block = _spelling_hints(ctx)
    title_errors = []

    def _title_one(idx: int) -> dict:
        a, b = spans[idx]
        t_a = round(segments[a]["start"], 2) if a > 0 else 0.0
        t_b = round(segments[b]["start"], 2) if b < len(segments) else round(total_duration, 2)
        if args.no_titles:
            return {
                "startTime": t_a,
                "endTime": t_b,
                "timestamp": fmt_time(t_a),
                "title": f"Chapter {idx + 1}",
                "summary": "",
                "segment_id": segments[a]["id"],
                "start_quote": "",
                "snap_source": "bge_dp",
            }
        excerpt = _span_excerpt(segments[a:b])
        user_prompt = (
            f"## Transcript Excerpt - Chapter {idx + 1} of {len(spans)} "
            f"({fmt_time(t_a)} - {fmt_time(t_b)} of {fmt_time(total_duration)})\n"
            f"{excerpt}{hint_block}"
        )
        try:
            resp, _ = run_agent(
                args.adapter,
                system_prompt=SINGLE_TITLE_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                schema=SINGLE_TITLE_SCHEMA,
                model=args.model,
                effort=args.effort,
                base_url=args.base_url,
                timeout=args.timeout,
            )
            title = (resp.get("title") or "").strip() or f"Chapter {idx + 1}"
            summary = (resp.get("summary") or "").strip()
        except Exception as exc:
            title_errors.append(idx)
            print(f"  [warn] chapter {idx + 1} titling failed ({exc}); using fallback", flush=True)
            title, summary = f"Chapter {idx + 1}", ""
        return {
            "startTime": t_a,
            "endTime": t_b,
            "timestamp": fmt_time(t_a),
            "title": title,
            "summary": summary,
            "segment_id": segments[a]["id"],
            "start_quote": "",
            "snap_source": "bge_dp",
        }

    workers = 1 if args.no_titles else max(1, min(args.title_concurrency, len(spans)))
    if workers == 1:
        chapters = [_title_one(i) for i in range(len(spans))]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            chapters = list(ex.map(_title_one, range(len(spans))))

    meta = {
        "title_errors": len(title_errors),
        "embed_model": args.embed_model,
        "dp_seconds": round(dp_s, 2),
        "adaptive_lambda": round(chosen_lam, 3),
        "episode_variance": round(var_ep, 4),
    }
    return chapters, meta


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
    parser.add_argument("--audio", help="Read embedded chapters and duration from the original audio")
    parser.add_argument("--context", help="Optional context.json (from rss.py)")
    parser.add_argument("--rss", help="Optional RSS feed path/URL")
    parser.add_argument("--episode", help="Episode number/title match for --rss")
    parser.add_argument("--blind", action="store_true", help="Ignore show notes/context (transcript-only chapterization)")
    parser.add_argument(
        "--method",
        choices=["llm", "local-dp"],
        default="llm",
        help="Chapterization method: whole-episode LLM ('llm', default) or adaptive BGE-small DP + per-chapter titler ('local-dp')",
    )
    parser.add_argument("--embed-model", default="BAAI/bge-small-en-v1.5", help="Embedding model for --method local-dp")
    parser.add_argument("--lambda-scale", type=float, default=5.0, help="Variance-prior lambda multiplier for --method local-dp (default: 5.0)")
    parser.add_argument("--no-titles", action="store_true", help="Skip LLM titling in --method local-dp (zero-LLM boundaries)")
    parser.add_argument("--title-concurrency", type=int, default=4, help="Parallel per-chapter titling workers for --method local-dp (default: 4)")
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

    started = time.time()
    ctx = load_context(args)
    if not args.blind and ctx is None:
        ctx = data.get("context")
    context_block = format_context_block(ctx) if ctx else None
    source, cleaned = None, []
    if not args.blind:
        notes = (ctx or {}).get("episode", {}).get("show_notes")
        source, cleaned, total_duration = published_chapters(args.audio, notes, total_duration)
    if not source:
        segments = build_segments(turns, target_words=args.target_words)
        if args.method == "llm":
            prompt = build_chapter_prompt(segments, total_duration, context_block=context_block)

    if args.dry_run:
        if source:
            print(f"Using {len(cleaned)} published chapters ({source})")
            return
        mode = "blind (transcript-only)" if not context_block else "show-notes-assisted"
        print(f"Mode: {mode}")
        print(f"Adapter: {args.adapter} (model={args.model or 'default'}, effort={args.effort or 'default'})")
        print(f"Segments: {len(segments)} from {len(turns)} turns ({fmt_time(total_duration)})")
        if args.method == "llm":
            print(f"Prompt size: {len(prompt):,} chars (~{len(prompt)//4:,} tokens)")
        return

    mode = "blind" if not context_block else "with-context"
    usage = None
    extra_meta: dict = {}

    if source:
        mode = source
        for ch in cleaned:
            ch.update(timestamp=fmt_time(ch["startTime"]), summary="", snap_source=source)
        extra_meta = {"method": source, "adapter": "none", "model": None, "effort": None}
        elapsed = time.time() - started
    elif args.method == "local-dp":
        titler = "no-titles" if args.no_titles else f"{args.adapter}/{args.model or 'default'}"
        print(
            f"Chapterizing {len(segments)} segments ({fmt_time(total_duration)}, {mode}, local-dp) "
            f"via {args.embed_model} + {titler}...",
            flush=True,
        )
        cleaned, extra_meta = run_local_dp_chapterize(segments, total_duration, ctx, args)
        elapsed = time.time() - started
    else:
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
        "method": args.method,
        "adapter": "none" if (args.method == "local-dp" and args.no_titles) else args.adapter,
        "model": args.model or "default",
        "effort": args.effort or "default",
        "mode": mode,
        "wall_seconds": round(elapsed, 2),
        "duration": round(total_duration, 2),
        "usage": usage,
        **extra_meta,
        "chapters": cleaned,
    }
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    write_ffmetadata(out_ffmeta, cleaned, total_duration)

    description = source or f"{mode}, {args.model or args.adapter}"
    md_lines = [f"# Chapters ({len(cleaned)}, {description})\n"]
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
