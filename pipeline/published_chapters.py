"""Publisher-provided chapters, in priority order. See also web/chapters.js."""

import json
import math
import subprocess

try:
    from . import core_native
except ImportError:
    import core_native


def from_notes(notes, duration):
    payload = {"notes": str(notes or "")}
    if duration is not None and math.isfinite(duration):
        payload["duration"] = float(duration)
    res = core_native.call_json("pc_chapters_from_notes_json", payload)
    return (res or {}).get("chapters", [])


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
