"""Combine word timestamps with speaker probabilities, bridging only brief gaps."""

import argparse
import json
import sys

import numpy as np
try:
    from . import core_native
except ImportError:
    import core_native
from speaker_recovery import MIN_PROB, retry, stalls
from transcript_text import restore_text, words_text

UNKNOWN = -1
MAX_GAP = 2.0
# a run of at most this many words by another speaker inside a sentence is treated as boundary jitter or crosstalk
MAX_STRAY_RUN = 2
MIN_LEAD = 0.8
SMOOTHING = ("baseline", "confidence", "none")


def smooth_within_sentences(words, speakers, leads=None):
    """Reassigns short speaker runs inside a sentence to the sentence's majority speaker, in place.

    The diarizer's boundaries lag or lead the words by a little, and a backchannel ("yeah") over someone's sentence
    can claim the word under it, which splits sentences like "a new way to / make / turkey". Real speaker changes
    almost always fall at sentence ends in the transcript, so a short run inside a sentence is moved to the speaker
    who says most of it. In confidence mode a strong lead over the runner-up on
    either word protects the whole short utterance, keeping the phrase together.
    """
    changed, start = 0, 0
    for i, word in enumerate(words):
        if not (word["text"].endswith((".", "?", "!", "。", "！", "？", "؟")) or i == len(words) - 1):
            continue
        sentence = range(start, i + 1)
        start = i + 1
        counts = {}
        for j in sentence:
            if speakers[j] == UNKNOWN:
                continue
            counts[speakers[j]] = counts.get(speakers[j], 0) + 1
        if not counts:
            continue
        majority = max(counts, key=counts.get)
        j = sentence.start
        while j < sentence.stop:
            k = j
            while k < sentence.stop and speakers[k] == speakers[j]:
                k += 1
            if (
                speakers[j] != UNKNOWN
                and speakers[j] != majority
                and k - j <= MAX_STRAY_RUN
                and (leads is None or max(leads[j:k]) < MIN_LEAD)
            ):
                for m in range(j, k):
                    speakers[m] = majority
                changed += k - j
            j = k
    return changed


def assign_words(
    words, probs, frame, measure_leads=True, *, legacy=False, unresolved=()
):
    """Return the original speaker IDs, confidence margins and fallback count."""
    arr = np.asarray(probs, dtype=np.float32)
    frames = int(arr.shape[0]) if arr.ndim >= 1 else 0
    num_speakers = int(arr.shape[1]) if arr.ndim == 2 else 8
    res = core_native.call_json_f32(
        "pc_combine_transcript_json",
        {
            "words": [
                {
                    **w,
                    "text": str(w.get("text", "")),
                    "start": float(w.get("start", 0.0)),
                    "end": float(w.get("end", 0.0)),
                }
                for w in words
            ],
            "frames": frames,
            "num_speakers": num_speakers,
            "frame_sec": float(frame),
            "min_prob": MIN_PROB,
            "max_flip_run": MAX_STRAY_RUN,
            "smoothing": "none",
            "min_majority": 0.0,
            "max_turn_gap": None,
            "strip_closing_quotes": False,
            "legacy": bool(legacy),
            "measure_leads": bool(measure_leads),
            "unresolved": [list(r) for r in unresolved],
        },
        arr,
    )
    if not res:
        return [], [], 0
    speakers = [int(s) for s in res["speakers"]]
    leads = [float(v) for v in res["leads"]] if measure_leads else [0.0] * len(speakers)
    return speakers, leads, int(res["lowConfCount"])


def smooth(words, speakers, leads, mode):
    if mode == "none":
        return 0
    return smooth_within_sentences(
        words, speakers, leads if mode == "confidence" else None
    )


def fmt(seconds):
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}"


def _matches_plain_transcript(words, text):
    """Recognize unchanged JSON words with the Rust core's default space separator."""
    if type(words) is not list or type(text) is not str or not text:
        return False
    numbers = (float, int)
    parts = []
    try:
        for word in words:
            # Requiring exactly these three fields excludes 'before' and other metadata.
            if type(word) is not dict or len(word) != 3:
                return False
            token, start, end = word["text"], word["start"], word["end"]
            if type(token) is not str or not token:
                return False
            if type(start) not in numbers or type(end) not in numbers:
                return False
            # Reject nonfinite times and integers outside the exact range of f64.
            if not 0.0 <= start <= end <= 2.0**53:
                return False
            parts.append(token)
        if " ".join(parts) != text:
            return False
        # Exact equality lets one check cover both the tokens and the raw text.
        text.encode("utf-8")
    except (KeyError, UnicodeEncodeError):
        return False
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("transcript", help="transcribe.py output")
    parser.add_argument("diarization", help="diarize.py output")
    parser.add_argument(
        "out", help="output JSON (a Markdown rendering goes next to it)"
    )
    parser.add_argument("--smoothing", choices=SMOOTHING, default="confidence")
    parser.add_argument(
        "--retry-audio", help="16 kHz WAV for one retry if scores stall"
    )
    parser.add_argument("--retry-backend", choices=("metal", "cpu", "transformers"))
    args = parser.parse_args()

    with open(args.transcript) as f:
        transcript = json.load(f)
    with open(args.diarization) as f:
        diarization = json.load(f)
    probs = np.load(args.diarization.removesuffix(".json") + "_probs.npy").astype(
        np.float32
    )
    frame = diarization["frame_seconds"]

    words, text = transcript["words"], transcript.get("text")
    plain = _matches_plain_transcript(words, text)
    if not plain:
        words = restore_text(words, text)
    regions = stalls(words, probs, frame)
    metadata = {"smoothing": args.smoothing}
    if regions:
        print(
            f"Speaker scores stalled at {fmt(regions[0][0])}. Checking recovery.",
            file=sys.stderr,
            flush=True,
        )
        fresh, status = retry(
            words, probs, frame, regions, args.retry_audio, args.retry_backend, args.out
        )
        metadata["speaker_recovery"] = {"regions": regions, "status": status}
        if fresh is not None:
            probs, regions = fresh, []
        print(f"Speaker recovery: {status}", file=sys.stderr)
    speakers, leads, low_confidence = assign_words(
        words, probs, frame, args.smoothing == "confidence", unresolved=regions
    )
    smoothed = smooth(words, speakers, leads, args.smoothing)

    turns = []
    for word, speaker in zip(words, speakers):
        if turns and turns[-1]["speaker"] == speaker:
            turns[-1]["words"].append(word)
            turns[-1]["end"] = word["end"]
        else:
            turns.append(
                {
                    "speaker": speaker,
                    "start": word["start"],
                    "end": word["end"],
                    "words": [word],
                }
            )

    for turn in turns:
        if turn["speaker"] == UNKNOWN:
            turn["speaker_name"] = "Unknown speaker"
        turn["text"] = (
            " ".join(w["text"] for w in turn["words"])
            if plain
            else words_text(turn["words"])
        )

    with open(args.out, "w") as f:
        json.dump({"turns": turns, **metadata}, f, indent=1)
    with open(args.out.removesuffix(".json") + ".md", "w") as f:
        for turn in turns:
            label = turn.get("speaker_name") or f"Speaker {turn['speaker']}"
            f.write(f"**[{fmt(turn['start'])}] {label}:** {turn['text']}\n\n")
    print(
        f"{len(turns)} turns from {len(words)} words; {low_confidence} words below p={MIN_PROB}; "
        f"{smoothed} words reassigned to their sentence's speaker"
    )


if __name__ == "__main__":
    main()
