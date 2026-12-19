"""Submit a recording to the loopback server and write the finished episode JSON to stdout."""

import argparse
import http.client
import json
from pathlib import Path
import sys
import time


def transcribe(path, *, port=8765, title=None, show="", notes="", models=None, timeout=7200):
    path = Path(path)
    size = path.stat().st_size
    if not 0 < size <= 512 * 1024 * 1024:
        raise ValueError("Supply a nonempty recording up to 512 MiB.")

    def request(method, route, stream=None, prefix=b""):
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=90)
        try:
            if stream is None:
                connection.request(method, route)
            else:
                connection.putrequest(method, route)
                connection.putheader("Content-Type", "application/octet-stream")
                connection.putheader("X-Metadata-Bytes", str(len(prefix)))
                connection.putheader("Content-Length", str(size + len(prefix)))
                connection.endheaders(prefix)
                try:
                    connection.send(stream)
                except BrokenPipeError:
                    # The server may have rejected the metadata before reading the audio.
                    pass
            response = connection.getresponse()
            data = json.load(response)
            if response.status >= 400:
                raise RuntimeError(data.get("error", f"HTTP {response.status}"))
            return data
        finally:
            connection.close()

    prefix = json.dumps({"title": title or path.stem, "show": show, "notes": notes,
                         "models": models or {}}).encode()
    with path.open("rb") as f:
        job = request("POST", "/api/v1/jobs", f, prefix)
    route = "/api/v1/jobs/" + job["id"]
    deadline = time.monotonic() + timeout
    last = None
    while job["state"] == "running":
        if job["stage"] != last:
            last = job["stage"]
            print(job["id"], last, file=sys.stderr)
        if time.monotonic() > deadline:
            raise TimeoutError(f"Still running. Check {route} for progress.")
        time.sleep(1)
        job = request("GET", route)
    if job["state"] != "complete":
        raise RuntimeError(job.get("error") or job["state"])
    return request("GET", "/api/episodes/" + job["id"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--title")
    parser.add_argument("--show", default="")
    parser.add_argument("--notes", default="")
    parser.add_argument("--speech", choices=["cohere", "nano"], default="cohere")
    parser.add_argument("--language", default="auto")
    args = parser.parse_args()
    try:
        result = transcribe(args.audio, port=args.port, title=args.title, show=args.show, notes=args.notes,
                            models={"speech": args.speech, "language": args.language})
    except (OSError, RuntimeError, ValueError, http.client.HTTPException) as exc:
        sys.exit(str(exc))
    print(json.dumps(result, ensure_ascii=False))
