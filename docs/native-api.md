# Transcribe audio from another app

Install the [native dependencies](cli.md#requirements) on an Apple Silicon Mac. Start the server from the project root.

```sh
uv run --locked python web/serve.py --native
```

The service listens on `127.0.0.1:8765`. The browser and API share one native job slot. The server trusts local programs, with no sign-in. Keep it on loopback. The hosted Worker and the default browser-only server do not run jobs.

## Example client

Run the [Python client](../pipeline/client.py) in a second terminal. It uses the standard library, prints progress and the job ID to stderr, and writes one JSON document to stdout. On failure it exits nonzero. The first run may download models.

```sh
python3 pipeline/client.py episode.mp3 --show "News" --title "Friday" --speech nano > episode.json
```

You can also import the client from Python.

```python
from pathlib import Path
from pipeline.client import transcribe

episode = transcribe(Path("episode.mp3"), models={"speech": "cohere", "language": "auto"})
for turn in episode["turns"]:
    print(turn["start"], turn["speaker"], turn["text"])
for chapter in episode["chapters"]:
    print(chapter["startTime"], chapter["title"])
```

## HTTP contract

1. Send `POST /api/v1/jobs` with `Content-Type: application/octet-stream`, `X-Metadata-Bytes` and `Content-Length`. The body starts with a UTF-8 JSON object immediately followed by the recording's raw bytes. Count the metadata **bytes** in the first length header and the entire body in the second. No delimiter, multipart encoding or chunked transfer is needed. Non-browser clients omit browser origin and fetch metadata headers. Cross-site browser requests are rejected.
2. Use metadata such as `{"title":"Friday","show":"News","notes":"","models":{"speech":"nano","language":"es"}}`. The three string fields are required and can be empty. Metadata is limited to 1 MiB and audio to 512 MiB. Omitting `models` selects local Cohere 2B with automatic language detection. The example client supports `cohere` and `nano`. Use two-letter [supported codes](cli.md#choosing-backends-and-models) to override detection. Other native provider options follow the [player configuration](browser.md#native-processing), including consent for external data transfer.
3. A `202` response includes an opaque `id` such as `native-0123456789abcdef0123456789abcdef`, a `state` and a `stage`. Poll `GET /api/v1/jobs/{id}` once a second while the state is `running`. Use the stage for display. Stop on `complete`, `failed` or `cancelled`. Check `error` on failure. Invalid media can fail after the upload is accepted.
4. On completion fetch `GET /api/episodes/{id}`. Keep the job ID alongside the result. Completed episodes are saved under `runs/podcasts/` and remain available after a restart. A failure or cancellation is available only until the next job or server restart.

Invalid metadata returns 400, a disallowed origin or media type returns 403, an unknown job returns 404, a busy server returns 409, and oversized audio returns 413. Read the JSON `error` field. A client timeout leaves the job running. Resume polling with its ID.

## Result fields

All times are numbers in **seconds from the beginning of the recording**, including fractional seconds.

| Field | Meaning |
| --- | --- |
| `title`, `show`, `notes`, `duration` | Episode metadata and total length |
| `turns[]` | Speech in order, with `start`, `end`, `speaker`, `text` and timed `words[]` |
| `turns[].words[]` | Timed tokens include `text` and `start`. Corrected words may have estimated times and omit `end` |
| `turns[].speaker` | Episode-local integer ID. A negative value means unknown. IDs do not identify people across recordings |
| `speakers` | Optional name and role information keyed by speaker. Can be empty. Keep the numeric ID when no name is available |
| `chapters[]` | Chronological `title`, `startTime` and `endTime`. Chapters can have optional summaries and ad annotations |
| `method`, `models`, `warnings`, `adReport` | Chapter source, chosen models, processing warnings and optional ad analysis |
| `edits` | Optional [player corrections and history](../web/edits.js) after someone saves an edit. Base transcript and chapter fields remain unchanged |

Use `turn.text` for the full wording. To highlight timed tokens, insert `word.before` between each token and its predecessor. A missing value means one space. An empty string means the tokens touch. Ignore the separator on the first token of a turn. Punctuation and characters without their own timestamps remain attached to a nearby token.
