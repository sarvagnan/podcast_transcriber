"""Extract general podcast info and episode show notes from a podcast RSS feed.

Outputs a compact JSON file with two sections:
- `show`: general podcast metadata (title, hosts/author, description, link)
- `episode`: selected episode metadata and cleaned show notes (with link labels and URLs)
"""

import argparse
import html
import json
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ITUNES_NS = "{http://www.itunes.com/dtds/podcast-1.0.dtd}"
CONTENT_NS = "{http://purl.org/rss/1.0/modules/content/}"


def html_to_text(raw: str) -> str:
    if not raw:
        return ""
    text = re.sub(
        r'<a\s+[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
        lambda m: f"{m.group(2).strip()} ({m.group(1).strip()})"
        if m.group(2).strip() and m.group(2).strip() != m.group(1).strip()
        else m.group(1).strip(),
        raw,
        flags=re.S | re.I,
    )
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.I)
    text = re.sub(r"<li[^>]*>", "- ", text, flags=re.I)
    text = re.sub(r"</(li|p|ul|ol|div|tr|h[1-6])>", "\n", text, flags=re.I)
    text = re.sub(r"</t[dh]>", " ", text, flags=re.I)
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    cleaned = "\n".join(line for line in lines if line)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def load_rss_bytes(source: str) -> bytes:
    lower = source.lower()
    if lower.startswith(("http://", "https://")):
        req = urllib.request.Request(source, headers={"User-Agent": "podcast-transcriber/0.1"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.read()
    if lower.startswith("file://"):
        parsed = urllib.parse.urlparse(source)
        path = Path(urllib.parse.unquote(parsed.path)).expanduser()
    else:
        path = Path(source).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"RSS file not found: {path}")
    return path.read_bytes()


def select_episode(items: list[ET.Element], episode: str | None) -> ET.Element:
    if not items:
        raise ValueError("RSS feed contains no <item> entries")
    if not episode:
        return items[0]

    needle = episode.strip().lower()
    # 1. Exact <itunes:episode> match
    for item in items:
        ep_num = (item.findtext(f"{ITUNES_NS}episode") or "").strip().lower()
        if ep_num and ep_num == needle:
            return item
    # 2. Title prefix match (e.g. "42:")
    for item in items:
        title = (item.findtext("title") or "").strip().lower()
        if title.startswith(needle + ":") or title.startswith(needle + " "):
            return item
    # 3. Substring match in title or link
    for item in items:
        title = (item.findtext("title") or "").strip().lower()
        link = (item.findtext("link") or "").strip().lower()
        if needle in title or needle in link:
            return item
    raise ValueError(f"Could not find episode matching {episode!r} in RSS feed ({len(items)} items)")


def public_title(title):
    """Private feeds can put the subscriber's name directly in the title."""
    title = re.sub(r"\s*[—–-]\s*Private to\s+.*$", "", title or "", flags=re.IGNORECASE)
    return re.sub(r"\s*\(private feed.*?\)$", "", title, flags=re.IGNORECASE).strip()


def people(element):
    result = []
    for child in element.findall("{*}person"):
        role = child.get("role", "host").lower()
        if role in {"host", "co-host", "cohost", "guest"} and child.text:
            result.append({"name": child.text.strip(), "role": "guest" if role == "guest" else "host"})
    return result


def parse_rss_context(source: str, episode: str | None = None) -> dict:
    root = ET.fromstring(load_rss_bytes(source))
    channel = root.find("channel")
    if channel is None:
        raise ValueError("Invalid RSS feed: missing <channel>")

    show = {
        "language": (channel.findtext("language") or channel.get("{http://www.w3.org/XML/1998/namespace}lang") or "").strip(),
        "people": people(channel),
        "title": public_title(channel.findtext("title")),
        "author": (channel.findtext(f"{ITUNES_NS}author") or channel.findtext("author") or channel.findtext("managingEditor") or "").strip(),
        "description": html_to_text(
            channel.findtext("description") or channel.findtext(f"{ITUNES_NS}summary") or ""
        ),
        "link": (channel.findtext("link") or "").strip(),
    }

    item = select_episode(channel.findall("item"), episode)
    raw_notes = (
        item.findtext(f"{CONTENT_NS}encoded")
        or item.findtext("description")
        or item.findtext(f"{ITUNES_NS}summary")
        or ""
    )
    ep = {
        "language": (item.findtext("language") or item.get("{http://www.w3.org/XML/1998/namespace}lang") or "").strip(),
        "people": people(item),
        "author": (item.findtext(f"{ITUNES_NS}author") or item.findtext("author") or "").strip(),
        "episode": (item.findtext(f"{ITUNES_NS}episode") or "").strip(),
        "title": (item.findtext("title") or "").strip(),
        "subtitle": html_to_text(item.findtext(f"{ITUNES_NS}subtitle") or ""),
        "pub_date": (item.findtext("pubDate") or "").strip(),
        "duration": (item.findtext(f"{ITUNES_NS}duration") or "").strip(),
        "link": (item.findtext("link") or "").strip(),
        "show_notes": html_to_text(raw_notes),
    }
    return {"show": show, "episode": ep}


def format_context_block(ctx: dict) -> str:
    show = ctx.get("show", {})
    ep = ctx.get("episode", {})
    parts = ["## Podcast General Information"]
    if show.get("title"):
        parts.append(f"Title: {public_title(show['title'])}")
    if show.get("author"):
        parts.append(f"Hosts / Author: {show['author']}")
    if show.get("description"):
        parts.append(f"Description: {show['description']}")
    if show.get("link"):
        parts.append(f"Website: {show['link']}")

    parts.append("\n## Episode Show Notes")
    if ep.get("title"):
        parts.append(f"Episode: {ep['title']}")
    if ep.get("subtitle"):
        parts.append(f"Subtitle: {ep['subtitle']}")
    if ep.get("show_notes"):
        parts.append(ep["show_notes"])
    return "\n".join(parts).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("rss", help="RSS feed URL or local XML file")
    parser.add_argument("out", help="Output JSON path")
    parser.add_argument("--episode", help="Episode number or title substring (default: latest)")
    args = parser.parse_args()

    ctx = parse_rss_context(args.rss, args.episode)
    with open(args.out, "w") as f:
        json.dump(ctx, f, indent=2, ensure_ascii=False)
    print(f"extracted {ctx['show']['title']} — {ctx['episode']['title']} ({len(ctx['episode']['show_notes'])} chars of show notes)")


if __name__ == "__main__":
    main()
