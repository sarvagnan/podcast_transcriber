"""Agent-driven speaker naming and show-notes correction for a combined podcast transcript.

Two-stage structured pipeline that keeps timestamps intact and makes every edit reviewable:
1. Speaker identification: maps diarizer IDs (Speaker 0, 1, ...) to real names using general
   podcast info, show notes, opening turns, and per-speaker sample passages.
2. Transcript correction: processes turns in ~2,000-word chunks (concurrently) and asks the
   agent for a strict JSON list of exact find/replace edits (proper nouns, products, technical
   terms, URLs, and unpunctuated/uncapitalized runs) rather than rewriting the transcript.

Uses the pluggable coding-agent / API adapters in pipeline/adapters.py (claude, codex, pi,
opencode, ollama, openai, anthropic).

Outputs:
- <out>.json         corrected structured turns with real speaker names and word timestamps
- <out>.md           clean Markdown transcript
- <out>_edits.json   speaker mapping + full audit log of applied and rejected edits
"""

import argparse
import concurrent.futures
import json
import time
from pathlib import Path

from adapters import ADAPTERS, run_agent
from rss import format_context_block, parse_rss_context


def fmt_time(seconds: float) -> str:
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}"


# ---- Strict JSON Schemas (compatible with Claude --json-schema & Codex --output-schema) ----

SPEAKER_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["speakers"],
    "properties": {
        "speakers": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "name", "role", "evidence"],
                "properties": {
                    "id": {"type": "integer"},
                    "name": {"type": "string"},
                    "role": {"type": "string", "enum": ["host", "guest", "music", "clip", "unknown"]},
                    "evidence": {"type": "string"},
                },
            },
        }
    },
}

CORRECTION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["edits"],
    "properties": {
        "edits": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["turn", "find", "replace", "reason"],
                "properties": {
                    "turn": {"type": "integer"},
                    "find": {"type": "string"},
                    "replace": {"type": "string"},
                    "reason": {"type": "string"},
                },
            },
        }
    },
}


# ---- Stage 1: Speaker Identification ----

SPEAKER_SYSTEM_PROMPT = """You are identifying speakers in a diarized podcast transcript using the podcast's general information and episode show notes.

Rules:
- Map every numeric speaker ID present in the transcript to their real full name when clearly supported by the podcast info, show notes, self-introductions, or how other speakers address them.
- If a speaker is clearly a theme-song vocalist, jingle, or pre-recorded clip rather than a host/guest, label them descriptively (e.g. "Theme Song" or "Clip") with role "music" or "clip".
- If a speaker cannot be identified with high confidence, keep "Speaker N" with role "unknown".
- Return ONLY JSON matching the provided schema."""


def build_speaker_prompt(context_block: str, turns: list[dict]) -> str:
    stats = {}
    for idx, t in enumerate(turns):
        spk = int(t["speaker"])
        st = stats.setdefault(spk, {"turns": 0, "seconds": 0.0, "samples": []})
        st["turns"] += 1
        st["seconds"] += max(0.0, t["end"] - t["start"])
        st["samples"].append((idx, t))

    lines = [context_block, "\n## Speaker Summary"]
    for spk in sorted(stats):
        st = stats[spk]
        lines.append(f"- Speaker {spk}: {st['turns']} turns, {st['seconds']:.1f}s talk time")

    lines.append("\n## Opening Turns")
    for idx, t in enumerate(turns[:20]):
        lines.append(f"[turn {idx} | {fmt_time(t['start'])}] Speaker {t['speaker']}: {t['text'][:350]}")

    lines.append("\n## Representative Turns Per Speaker (including direct-address clues & late speakers)")
    for spk in sorted(stats):
        samps = stats[spk]["samples"]
        picked = []
        seen = set()

        def add(pair):
            if pair[0] not in seen:
                seen.add(pair[0])
                picked.append(pair)

        add(samps[0])
        for pair in sorted(samps, key=lambda p: len(p[1]["text"]), reverse=True)[:3]:
            add(pair)

        lines.append(f"\n### Samples for Speaker {spk}")
        for idx, t in sorted(picked, key=lambda p: p[0]):
            prev = f" (after Speaker {turns[idx-1]['speaker']}: ...{turns[idx-1]['text'][-140:]})" if idx > 0 else ""
            lines.append(f"[turn {idx} | {fmt_time(t['start'])}]{prev}\nSpeaker {spk}: {t['text'][:500]}")

    return "\n".join(lines)


# ---- Stage 2: Chunked Edit-List Correction ----

CORRECTION_SYSTEM_PROMPT = """You are proofreading a podcast transcript chunk against the podcast's general information and episode show notes.

Return ONLY a JSON list of targeted find-and-replace edits for real transcription errors.

What to fix:
1. Misspelled host names, guest names, listener names, company/product/app/sponsor names, domain terms, and URLs — especially those in the podcast info or show notes, or well-known proper nouns and terms (e.g. phonetically garbled personal names, split/misspelled brand names, or spoken URLs like "example dot com slash join" -> "example.com/join").
2. Clear ASR mishearings that break meaning when the intended phrase is obvious from context and show notes.
3. Missing capitalization and punctuation ONLY when a long run of text came out completely unpunctuated/uncapitalized (such as an unformatted sponsor read or outro).

What NOT to do:
- Do NOT polish spoken grammar, add dropped pronouns/words from casual speech, remove false starts or filler words ("uh", "like", "you know", "if"), tighten phrasing, or paraphrase.
- Do NOT make speculative edits if the transcript could reasonably be what was actually said.
- Every `find` string MUST appear verbatim in the specified `turn` text and include enough surrounding words (2–6 words) to match uniquely inside that turn.
- If no edits are needed in this chunk, return {"edits": []}."""


def chunk_turns(turns: list[dict], max_words: int = 2000) -> list[list[tuple[int, dict]]]:
    chunks: list[list[tuple[int, dict]]] = []
    cur: list[tuple[int, dict]] = []
    cur_words = 0
    for idx, t in enumerate(turns):
        w = len(t.get("words") or t["text"].split())
        if cur and cur_words + w > max_words:
            chunks.append(cur)
            cur = []
            cur_words = 0
        cur.append((idx, t))
        cur_words += w
    if cur:
        chunks.append(cur)
    return chunks


def build_chunk_prompt(context_block: str, chunk: list[tuple[int, dict]], speaker_names: dict[int, str]) -> str:
    lines = [context_block, "\n## Transcript Chunk"]
    for idx, t in chunk:
        name = speaker_names.get(int(t["speaker"]), f"Speaker {t['speaker']}")
        lines.append(f"[turn {idx} | {fmt_time(t['start'])}] {name}: {t['text']}")
    return "\n".join(lines)


def apply_edit_to_turn(turn: dict, find: str, replace: str) -> tuple[bool, str]:
    text = turn["text"]
    if not find or find == replace:
        return False, "empty or no-op edit"
    count = text.count(find)
    if count == 0:
        return False, "verbatim `find` not found in turn"
    if count > 1:
        return False, f"ambiguous `find` matched {count} times in turn"

    old_words = find.split()
    new_words = replace.split()
    if len(old_words) >= 6:
        ratio = len(new_words) / max(1, len(old_words))
        if ratio < 0.7 or ratio > 1.35:
            return False, f"word count changed too much ({len(old_words)} -> {len(new_words)})"

    turn["text"] = text.replace(find, replace, 1)

    # Keep word-level tokens in sync when token count matches 1-to-1
    if "words" in turn and len(old_words) == len(new_words):
        word_texts = [w["text"] for w in turn["words"]]
        for i in range(len(word_texts) - len(old_words) + 1):
            if word_texts[i : i + len(old_words)] == old_words:
                for k, nw in enumerate(new_words):
                    turn["words"][i + k]["text"] = nw
                break
    return True, "applied"


def load_context(args) -> dict:
    if args.context:
        with open(args.context) as f:
            return json.load(f)
    if args.rss:
        return parse_rss_context(args.rss, args.episode)
    show, ep = {}, {}
    if args.show_info:
        show["description"] = Path(args.show_info).read_text().strip()
    if args.show_notes:
        ep["show_notes"] = Path(args.show_notes).read_text().strip()
    return {"show": show, "episode": ep}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("combined", help="combine.py JSON output")
    parser.add_argument("out", help="Output corrected JSON path (.md and _edits.json go next to it)")
    parser.add_argument("--rss", help="Podcast RSS URL or local XML file")
    parser.add_argument("--episode", help="Episode number or title substring in RSS feed")
    parser.add_argument("--context", help="Pre-extracted context JSON from rss.py")
    parser.add_argument("--show-info", help="Plain text file with general podcast info (if not using --rss)")
    parser.add_argument("--show-notes", help="Plain text file with episode show notes (if not using --rss)")
    parser.add_argument("--adapter", choices=ADAPTERS, default="codex", help="Agent/LLM adapter (default: codex)")
    parser.add_argument("--model", help="Optional model override for the chosen adapter")
    parser.add_argument("--effort", help="Optional reasoning effort (e.g. low, medium, high)")
    parser.add_argument("--base-url", help="Custom API base URL (for openai/ollama/anthropic)")
    parser.add_argument("--concurrency", type=int, default=4, help="Parallel chunk workers for Stage 2 (default: 4)")
    parser.add_argument("--timeout", type=int, default=300, help="Per-call timeout in seconds (default: 300)")
    parser.add_argument("--retries", type=int, default=2, help="Retries per chunk on transient failure/timeout (default: 2)")
    parser.add_argument("--max-chunk-words", type=int, default=2000)
    parser.add_argument("--max-chunks", type=int, help="Limit correction to first N chunks (for testing)")
    parser.add_argument("--dry-run", action="store_true", help="Build prompts & print stats without calling the agent")
    args = parser.parse_args()

    with open(args.combined) as f:
        data = json.load(f)
    turns = data["turns"]

    ctx = load_context(args)
    context_block = format_context_block(ctx)
    chunks = chunk_turns(turns, max_words=args.max_chunk_words)
    if args.max_chunks:
        chunks = chunks[: args.max_chunks]

    speaker_prompt = build_speaker_prompt(context_block, turns)

    if args.dry_run:
        print(f"Adapter: {args.adapter} (model={args.model or 'default'}, effort={args.effort or 'default'})")
        print(f"Context: {len(context_block)} chars")
        print(f"Stage 1 (speaker ID) prompt: {len(speaker_prompt)} chars (~{len(speaker_prompt)//4} tokens)")
        print(f"Stage 2 (corrections): {len(chunks)} chunks (max {args.max_chunk_words} words/chunk)")
        return

    started = time.time()
    print(f"Stage 1: identifying speakers via {args.adapter} ({args.model or 'default'})...", flush=True)
    spk_resp, spk_usage = run_agent(
        args.adapter,
        system_prompt=SPEAKER_SYSTEM_PROMPT,
        user_prompt=speaker_prompt,
        schema=SPEAKER_SCHEMA,
        model=args.model,
        effort=args.effort,
        base_url=args.base_url,
        timeout=args.timeout,
    )
    speaker_list = spk_resp.get("speakers", [])
    speaker_info = {str(s["id"]): s for s in speaker_list}
    speaker_names = {int(s["id"]): s["name"] for s in speaker_list}
    for s in sorted(speaker_list, key=lambda x: x["id"]):
        print(f"  Speaker {s['id']} -> {s['name']} ({s['role']}): {s['evidence']}", flush=True)

    print(f"Stage 2: proofreading {len(chunks)} chunks (concurrency={args.concurrency})...", flush=True)

    def run_chunk(ci: int):
        t0 = time.time()
        chunk = chunks[ci]
        prompt = build_chunk_prompt(context_block, chunk, speaker_names)
        last_err = None
        for attempt in range(1, max(1, args.retries) + 2):
            try:
                resp, usage = run_agent(
                    args.adapter,
                    system_prompt=CORRECTION_SYSTEM_PROMPT,
                    user_prompt=prompt,
                    schema=CORRECTION_SCHEMA,
                    model=args.model,
                    effort=args.effort,
                    base_url=args.base_url,
                    timeout=args.timeout,
                )
                return ci, resp.get("edits", []), usage, time.time() - t0
            except Exception as exc:
                last_err = exc
                if attempt <= args.retries:
                    print(f"  chunk {ci + 1}/{len(chunks)} attempt {attempt} failed ({exc}); retrying...", flush=True)
                    time.sleep(2 * attempt)
        raise last_err

    chunk_results = [None] * len(chunks)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        futs = [pool.submit(run_chunk, ci) for ci in range(len(chunks))]
        for fut in concurrent.futures.as_completed(futs):
            ci, edits, usage, dt = fut.result()
            chunk_results[ci] = (edits, usage, dt)
            print(
                f"  chunk {ci + 1}/{len(chunks)} (turns {chunks[ci][0][0]}-{chunks[ci][-1][0]}): "
                f"{len(edits)} proposed ({dt:.1f}s)",
                flush=True,
            )

    applied_edits = []
    rejected_edits = []
    for ci, (edits, _usage, _dt) in enumerate(chunk_results):
        chunk_turn_ids = {idx for idx, _ in chunks[ci]}
        for ed in edits:
            tidx = ed.get("turn")
            find = ed.get("find", "")
            repl = ed.get("replace", "")
            reason = ed.get("reason", "")
            if not isinstance(tidx, int) or tidx not in chunk_turn_ids:
                rejected_edits.append({**ed, "chunk": ci, "status": "turn index outside chunk"})
                continue
            ok, msg = apply_edit_to_turn(turns[tidx], find, repl)
            rec = {
                "chunk": ci,
                "turn": tidx,
                "timestamp": fmt_time(turns[tidx]["start"]),
                "speaker": speaker_names.get(int(turns[tidx]["speaker"]), f"Speaker {turns[tidx]['speaker']}"),
                "find": find,
                "replace": repl,
                "reason": reason,
                "status": msg,
            }
            if ok:
                applied_edits.append(rec)
            else:
                rejected_edits.append(rec)

    for t in turns:
        t["speaker_id"] = t["speaker"]
        t["speaker_name"] = speaker_names.get(int(t["speaker"]), f"Speaker {t['speaker']}")

    out_json = Path(args.out)
    out_md = Path(args.out.removesuffix(".json") + ".md")
    out_edits = Path(args.out.removesuffix(".json") + "_edits.json")

    with open(out_json, "w") as f:
        json.dump({"context": ctx, "speakers": speaker_info, "turns": turns}, f, indent=1, ensure_ascii=False)
    with open(out_edits, "w") as f:
        json.dump(
            {
                "adapter": args.adapter,
                "model": args.model or "default",
                "effort": args.effort or "default",
                "wall_seconds": round(time.time() - started, 2),
                "speakers": speaker_info,
                "stage1_usage": spk_usage,
                "applied_count": len(applied_edits),
                "rejected_count": len(rejected_edits),
                "applied": applied_edits,
                "rejected": rejected_edits,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    with open(out_md, "w") as f:
        title = ctx.get("episode", {}).get("title") or ctx.get("show", {}).get("title")
        if title:
            f.write(f"# {title}\n\n")
        for t in turns:
            f.write(f"**[{fmt_time(t['start'])}] {t['speaker_name']}:** {t['text']}\n\n")

    print(
        f"done in {time.time() - started:.1f}s: {len(applied_edits)} edits applied, "
        f"{len(rejected_edits)} rejected -> {out_md}"
    )


if __name__ == "__main__":
    main()
