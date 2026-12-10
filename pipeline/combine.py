"""Combine word timestamps with frame-level speaker probabilities into speaker turns.

Each word goes to the speaker with the highest mean probability over the word's frames. Words with no confident
speaker (e.g. in a gap the diarizer calls silence) keep the previous word's speaker. Consecutive words by the
same speaker form a turn.
"""

import argparse
import json

import numpy as np

MIN_PROB = 0.3
# a run of at most this many words by another speaker inside a sentence is treated as boundary jitter or crosstalk
MAX_STRAY_RUN = 2


def smooth_within_sentences(words, speakers):
    """Reassigns short speaker runs inside a sentence to the sentence's majority speaker, in place.

    The diarizer's boundaries lag or lead the words by a little, and a backchannel ("yeah") over someone's sentence
    can claim the word under it, which splits sentences like "a new way to / make / turkey". Real speaker changes
    almost always fall at sentence ends in the transcript, so a short run inside a sentence is moved to the speaker
    who says most of it.
    """
    changed, start = 0, 0
    for i, word in enumerate(words):
        if not (word["text"].endswith((".", "?", "!")) or i == len(words) - 1):
            continue
        sentence = range(start, i + 1)
        start = i + 1
        counts = {}
        for j in sentence:
            counts[speakers[j]] = counts.get(speakers[j], 0) + 1
        majority = max(counts, key=counts.get)
        j = sentence.start
        while j < sentence.stop:
            k = j
            while k < sentence.stop and speakers[k] == speakers[j]:
                k += 1
            if speakers[j] != majority and k - j <= MAX_STRAY_RUN:
                for m in range(j, k):
                    speakers[m] = majority
                changed += k - j
            j = k
    return changed


def fmt(seconds):
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("transcript", help="transcribe.py output")
    parser.add_argument("diarization", help="diarize.py output")
    parser.add_argument("out", help="output JSON (a Markdown rendering goes next to it)")
    args = parser.parse_args()

    with open(args.transcript) as f:
        transcript = json.load(f)
    with open(args.diarization) as f:
        diarization = json.load(f)
    probs = np.load(args.diarization.removesuffix(".json") + "_probs.npy").astype(np.float32)
    frame = diarization["frame_seconds"]

    words = transcript["words"]
    speakers, previous, low_confidence = [], None, 0
    for word in words:
        lo = int(word["start"] / frame)
        hi = max(lo + 1, int(np.ceil(word["end"] / frame)))
        span = probs[lo:hi]
        speaker, confidence = None, 0.0
        if len(span):
            mean = span.mean(axis=0)
            speaker, confidence = int(mean.argmax()), float(mean.max())
        if speaker is None or confidence < MIN_PROB:
            low_confidence += 1
            speaker = previous if previous is not None else speaker
        speakers.append(speaker)
        previous = speaker

    smoothed = smooth_within_sentences(words, speakers)

    turns = []
    for word, speaker in zip(words, speakers):
        if turns and turns[-1]["speaker"] == speaker:
            turns[-1]["words"].append(word)
            turns[-1]["end"] = word["end"]
        else:
            turns.append({"speaker": speaker, "start": word["start"], "end": word["end"], "words": [word]})

    for turn in turns:
        turn["text"] = " ".join(w["text"] for w in turn["words"])

    with open(args.out, "w") as f:
        json.dump({"turns": turns}, f, indent=1)
    with open(args.out.removesuffix(".json") + ".md", "w") as f:
        for turn in turns:
            f.write(f"**[{fmt(turn['start'])}] Speaker {turn['speaker']}:** {turn['text']}\n\n")
    print(
        f"{len(turns)} turns from {len(words)} words; {low_confidence} words below p={MIN_PROB}; "
        f"{smoothed} words reassigned to their sentence's speaker"
    )


if __name__ == "__main__":
    main()
