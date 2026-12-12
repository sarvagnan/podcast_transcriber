"""Publisher-provided chapters, in priority order. See also web/chapters.js."""

import json
import math
import re
import subprocess

STAMP = r"(?:\d{1,2}:[0-5]\d|\d{1,3}):[0-5]\d(?:\.\d{1,3})?"
TIME_FIRST = re.compile(rf"^[(\[]?({STAMP})(?!:\d)(?:[)\]]|\s+|[-–—:|])\s*(?:[-–—:|]\s*)?(.+)$")
TITLE_FIRST = re.compile(rf"^(.+?)\s+(?:[-–—|]\s+|(?=[(\[]))[(\[]?({STAMP})[)\]]?$")


def from_notes(notes, duration):
    chapters = []
    for raw in (notes or "").splitlines():
        line = re.sub(r"\(https?://\S+\)", "", raw, flags=re.IGNORECASE).strip()
        line = re.sub(r"^(?:[-*•▪]|\d+[.)])\s+", "", line)
        if match := TIME_FIRST.match(line):
            stamp, title = match.groups()
        elif match := TITLE_FIRST.match(line):
            title, stamp = match.groups()
        else:
            continue
        start = 0.0
        for part in stamp.split(":"):
            start = start * 60 + float(part)
        if start >= duration or not any(c.isalnum() for c in title):
            continue
        if chapters and start <= chapters[-1]["startTime"]:
            continue
        if chapters:
            chapters[-1]["endTime"] = start
        chapters.append({"startTime": start, "endTime": duration, "title": title.strip()})
    return chapters if len(chapters) >= 2 else []


def published_chapters(audio, notes, duration):
    """Prefer the original audio duration to the time of the final spoken word."""
    if audio:
        try:
            probe = json.loads(
                subprocess.check_output(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-of",
                        "json",
                        "-show_entries",
                        "format=duration:chapter=start_time,end_time:chapter_tags=title",
                        str(audio),
                    ],
                    timeout=30,
                )
            )
            length = float(probe.get("format", {}).get("duration", 0))
            if math.isfinite(length) and length > 0:
                duration = length
            chapters = []
            for row in probe.get("chapters", []):
                start = float(row["start_time"])
                if not 0 <= start < duration or (chapters and start <= chapters[-1]["startTime"]):
                    continue
                if chapters and chapters[-1]["endTime"] > start:
                    chapters[-1]["endTime"] = start
                end = float(row.get("end_time", 0))
                chapters.append(
                    {
                        "startTime": start,
                        "endTime": end if start < end <= duration else duration,
                        "title": row.get("tags", {}).get("title") or f"Chapter {len(chapters) + 1}",
                    }
                )
            if chapters:
                return "embedded", chapters, duration
        except (OSError, subprocess.SubprocessError, ValueError, KeyError) as exc:
            print(f"Audio chapter probe failed ({exc}), checking show notes")
    chapters = from_notes(notes, duration)
    return ("show-notes" if chapters else None), chapters, duration
