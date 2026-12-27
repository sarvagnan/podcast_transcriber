"""Make a self-contained player folder from the results of a podcast run."""

import argparse
import base64
import difflib
import hashlib
import json
import re
import subprocess
import tempfile
from email.utils import parsedate_to_datetime
from pathlib import Path

if __package__:
    from .transcript_text import restore_text, words_text
    from .published_chapters import published_chapters
else:
    from transcript_text import restore_text, words_text
    from published_chapters import published_chapters

WEB = Path(__file__).resolve().parents[1] / "web"
INLINE_OPTIONS = ["-vn", "-map_metadata", "-1", "-ac", "1", "-ar", "24000", "-b:a", "40k", "-f", "mp3", "-"]


def _edited_tokens(words, original, text):
    if not any(w.get("before") == "" for w in words):
        return text.split()
    # Keep timestamp anchors inside unchanged runs, including those without spaces.
    matches = difflib.SequenceMatcher(None, original, text, autojunk=False)
    positions = {i + k: j + k for i, j, size in matches.get_matching_blocks() for k in range(size)}
    tokens = []
    offset = cursor = 0
    for i, word in enumerate(words):
        if i:
            offset += len(word.get("before", " "))
        start = positions.get(offset)
        offset += len(word["text"])
        if (start is None or positions.get(offset - 1) != start + len(word["text"]) - 1
                or not text.startswith(word["text"], start)):
            continue
        tokens.extend(text[cursor:start].split())
        tokens.append(word["text"])
        cursor = start + len(word["text"])
    return tokens + text[cursor:].split()


def _plain_json_text(words, text):
    """Join only plain text/start/end records straight from json.loads."""
    if type(words) is not list or type(text) is not str:
        return None
    try:
        # Three known keys exclude both custom separators and extra metadata.
        # Stay within the exact integer range of a double, excluding NaN and infinity.
        parts = [w["text"] for w in words if type(w) is dict and len(w) == 3
                 and 0.0 <= w["start"] <= w["end"] <= 2.0**53]
        if len(parts) == len(words):
            raw = " ".join(parts)
            # Reject lone surrogates just like the JSON bridge.
            raw.encode("utf-8")
            text.encode("utf-8")
            return raw
    except (KeyError, TypeError, OverflowError, UnicodeEncodeError):
        pass
    return None


def timed_words(turn, *, from_json=False):
    """Retain corrected spelling, aligning only changed runs to their original times."""
    words = turn["words"]
    plain = _plain_json_text(words, turn.get("text")) if from_json else None
    raw = plain if plain is not None else words_text(words)
    if raw == turn["text"]:
        return [{k: w[k] for k in ("text", "start", "before") if k in w} for w in words]
    text = _edited_tokens(words, raw, turn["text"])
    original = [w["text"] for w in words]
    matcher = difflib.SequenceMatcher(None, original, text, autojunk=False)
    result = []
    for tag, i, j, a, b in matcher.get_opcodes():
        if tag == "equal":
            result.extend({"text": w["text"], "start": w["start"]} for w in words[i:j])
        elif b > a:
            start = words[i]["start"] if i < len(words) else turn["end"]
            end = words[j - 1]["end"] if j > i else start
            for k in range(a, b):
                result.append({"text": text[k], "start": round(start + (k-a)*(end-start)/(b-a), 3)})
    # The alignment emits exactly these tokens, with no explicit separators.
    if plain is not None and " ".join(text) == turn["text"]:
        return result
    return restore_text(result, turn["text"])


def episode_data(source, *, embedded_chapters=None):
    base = source / "base"
    data = json.loads((base / "corrected.json").read_text())
    info = data["context"]
    ep = info["episode"]
    number = ep.get("episode", "")
    title = re.sub(r"^" + re.escape(number) + r"\s*[:–-]\s*", "", ep["title"])
    duration = data["turns"][-1]["end"] if data["turns"] else 0
    chapters = embedded_chapters
    if not chapters:
        audio = source / "episode.mp3"
        _, chapters, duration = published_chapters(audio if audio.exists() else None, ep.get("show_notes"), duration)
    if not chapters:
        chapters = json.loads((base / "chapters.json").read_text())["chapters"]
    return {
        "title": title, "number": number, "show": info["show"]["title"],
        "date": parsedate_to_datetime(ep["pub_date"]).strftime("%b %-d, %Y") if ep.get("pub_date") else "",
        "notes": ep.get("show_notes", ""), "duration": duration,
        "turns": [{"speaker": t["speaker"], "speaker_name": t.get("speaker_name"),
                   "words": timed_words(t, from_json=True),
                   "start": t["start"], "end": t["end"], "is_ad": bool(t.get("is_ad"))}
                  for t in data["turns"]],
        "chapters": [{k: c.get(k) for k in ("startTime", "endTime", "title", "summary", "is_ad", "ad_sponsor", "ad_type")}
                     for c in chapters],
    }


def _audio_digest(audio):
    with audio.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").digest()


def _inline_mp3(audio, output, ffmpeg):
    """Keep one checksummed transcode per run, outside the standalone export."""
    cache = audio.parent / "base" / ".inline-audio"
    command = ffmpeg + INLINE_OPTIONS
    if cache.parent.resolve().is_relative_to(output.resolve()):
        return subprocess.check_output(command)
    try:
        version = subprocess.check_output(["ffmpeg", "-version"])
        source_digest = _audio_digest(audio)
    except (OSError, subprocess.CalledProcessError):
        return subprocess.check_output(command)

    # Bind the payload to the original bytes, encoding options and FFmpeg build.
    key = source_digest + json.dumps(INLINE_OPTIONS).encode() + version

    def checksum(mp3):
        return hashlib.sha256(key + hashlib.sha256(mp3).digest()).digest()

    try:
        with cache.open("rb") as stream:
            expected = stream.read(hashlib.sha256().digest_size)
            mp3 = stream.read()
        if mp3 and checksum(mp3) == expected:
            return mp3
    except OSError:
        pass

    mp3 = subprocess.check_output(command)
    try:
        # Do not cache an encode if the input changed while FFmpeg was running.
        if mp3 and _audio_digest(audio) == source_digest:
            with tempfile.TemporaryDirectory(dir=cache.parent) as staging:
                pending = Path(staging) / cache.name
                with pending.open("wb") as stream:
                    stream.write(checksum(mp3))
                    stream.write(mp3)
                pending.replace(cache)
    except OSError:
        pass  # A read-only run directory can still produce a player.
    return mp3


def build(source, output, inline_audio=False):
    audio = source / "episode.mp3"
    # Standalone players strip the original ID3 tag, so read its chapters first.
    payload = episode_data(source)
    output.mkdir(exist_ok=True, parents=True)
    ffmpeg = ["ffmpeg", "-v", "error", "-y", "-i", str(audio)]
    # Drop ID3 tags, which can include private feed URLs, and extract only cover art.
    if inline_audio:
        # Generatedpages doesn't serve byte ranges. A data URL lets the player seek locally.
        mp3 = _inline_mp3(audio, output, ffmpeg)
        src = "data:audio/mpeg;base64," + base64.b64encode(mp3).decode("ascii")
    else:
        src = "episode.mp3"
        subprocess.run(ffmpeg + ["-map", "0:a:0", "-c:a", "copy", "-map_metadata", "-1",
                                 str(output / src)], check=True)
    art = subprocess.run(ffmpeg + ["-map", "0:v:0?", "-frames:v", "1", "-vf", "scale=540:540",
                                   "-map_metadata", "-1", str(output / "cover.jpg")], capture_output=True)
    payload.update(src=src, art="cover.jpg" if not art.returncode else "")
    css = (WEB / "player.css").read_text()
    css += (WEB / "compact_reader.css").read_text()
    # Keep the standalone reader offline, including the same fonts as the local app.
    for font in (WEB / "assets/fonts").glob("*.woff2"):
        url = "data:font/woff2;base64," + base64.b64encode(font.read_bytes()).decode("ascii")
        css = css.replace(f"./assets/fonts/{font.name}", url)
    for license_path in (WEB / "assets/fonts").glob("*-LICENSE.txt"):
        css += "\n/* " + license_path.read_text() + " */"
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Podcast Transcriber · Episode player</title>
<style>{css}</style></head>
<body><main id="player" tabindex="-1"></main>
<script type="module">
{(WEB / 'player.js').read_text()}
{(WEB / 'compact_reader.js').read_text()}
const episode = {encoded};
const root = document.getElementById('player');
const player = createPlayer(root, null, null, compactReader);
// Keep the initial playback buffer unless the listener opts into saving data.
if (episode.src === 'episode.mp3' && /^https?:$/.test(location.protocol) && navigator.connection?.saveData) {{
    root.querySelector('audio').preload = 'metadata';
}}
player.load(episode);
</script></body></html>"""
    (output / "index.html").write_text(html)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Podcast directory containing episode.mp3 and base/")
    parser.add_argument("output", type=Path, help="Dedicated folder for index.html, audio and artwork")
    parser.add_argument("--inline-audio", action="store_true", help="Embed a 40 kbps mono MP3 for short episodes")
    args = parser.parse_args()
    build(args.source, args.output, args.inline_audio)
