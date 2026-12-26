"""Local podcast proxy tests with real HTTP framing and in-memory sockets."""

import gzip
import http.client
import io
import json
import random
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from web import serve


URL = "http://example.org/feed"
RSS = b"<rss><channel>" + b"<item>episode</item>" * 12000 + b"</channel></rss>"


def origin(body, *, encoding=None, length=True, kind="application/rss+xml"):
    headers = f"HTTP/1.1 200 OK\r\nContent-Type: {kind}\r\n"
    if length:
        headers += f"Content-Length: {len(body)}\r\n"
    if encoding:
        headers += f"Content-Encoding: {encoding}\r\n"
    return headers.encode() + b"\r\n" + body


def proxy(*responses, audio=False, get=False, disconnect=None, version="HTTP/1.1"):
    """Run the handler, capturing outbound requests and parsing its HTTP response."""
    payload = json.dumps({"url": URL}).encode()
    path = "audio" if audio else "rss"
    request = (f"POST /api/{path} {version}\r\nHost: localhost:8765\r\n"
               f"Content-Type: application/json\r\nContent-Length: {len(payload)}\r\n\r\n")
    if get:
        request = f"GET /api/rss?url={URL} {version}\r\nHost: localhost:8765\r\n\r\n"
        payload = b""
    client = Mock()
    client.makefile.return_value = io.BytesIO(request.encode() + payload)
    output = io.BytesIO()
    client.sendall.side_effect = output.write
    if disconnect:
        client.sendall.side_effect = [None] * (disconnect - 1) + [BrokenPipeError()]
    sockets = []
    for response in responses:
        sock = Mock()
        sock.makefile.return_value = io.BytesIO(response) if isinstance(response, bytes) else response
        sockets.append(sock)

    def resolve(host, port, **kwargs):
        addr = "127.0.0.1" if host == "localhost" else "8.8.8.8"
        return [(2, 1, 6, "", (addr, port))]

    with patch.object(serve.socket, "getaddrinfo", resolve), \
            patch.object(serve.socket, "create_connection", side_effect=sockets):
        serve.Handler(client, ("127.0.0.1", 1234), SimpleNamespace(server_port=8765))
    if disconnect:
        return client, sockets
    output.seek(0)
    client.makefile.return_value = output
    result = http.client.HTTPResponse(client)
    result.begin()
    return result, [sock.sendall.call_args.args[0] for sock in sockets]


class PodcastProxy(unittest.TestCase):
    def test_close_delimited_feeds_require_complete_xml_and_gzip(self):
        for encoding, data in [(None, RSS), ("gzip", gzip.compress(RSS))]:
            with self.subTest(encoding=encoding):
                result, _ = proxy(origin(data, encoding=encoding, length=False))
                self.assertEqual(result.read(), RSS)
        for encoding, data in [
            (None, RSS[:-6]),
            ("gzip", gzip.compress(RSS[:-6])),  # complete member, incomplete XML
            ("gzip", gzip.compress(RSS)[:-1]),
            (None, RSS[:-6] + b"<!-- </rss> -->"),
            (None, RSS + b"<rss/>"),
        ]:
            with self.subTest(encoding=encoding, size=len(data)):
                result, _ = proxy(origin(data, encoding=encoding, length=False))
                with self.assertRaises(http.client.IncompleteRead):
                    result.read()

    def test_xml_validation(self):
        for data in [
            b"<rss><channel></rss>",
            b"<html><!-- <rss/> --></html>",
            b"<rss>\xff</rss>",
            b'<!DOCTYPE rss [<!ENTITY example "text">]><rss>&example;</rss>',
            b"<rss>" + b"<x>" * 256 + b"</x>" * 256 + b"</rss>",
        ]:
            with self.subTest(prefix=data[:20]):
                result, _ = proxy(origin(gzip.compress(data), encoding="gzip"))
                self.assertEqual(result.status, 422)
        valid = (b'<?xml version="1.0"?><rss xmlns:i="urn:test"><channel><i:title>'
                 b'<![CDATA[</rss>]]> &amp; ' + "é".encode() + b'</i:title></channel></rss><!-- end -->')
        self.assertEqual(b"".join(serve._rss_chunks(bytes([b]) for b in valid)), valid)
        result, _ = proxy(origin(b"<rss><!--" + b"x" * 1_100_000 + b"--></rss>"))
        with self.assertRaises(http.client.IncompleteRead):
            result.read()

    def test_http_10_get_requires_validated_decoded_length(self):
        for encoding, data in [(None, RSS), ("gzip", gzip.compress(RSS))]:
            with self.subTest(encoding=encoding):
                result, _ = proxy(origin(data, encoding=encoding, length=False), get=True, version="HTTP/1.0")
                self.assertFalse(result.chunked)
                self.assertEqual(result.length, len(RSS))
                self.assertEqual(result.read(), RSS)
                result, _ = proxy(origin(data, encoding=encoding)[:-1], get=True, version="HTTP/1.0")
                self.assertEqual(result.status, 502)
        result, _ = proxy(origin(RSS[:-6], length=False), get=True, version="HTTP/1.0")
        self.assertEqual(result.status, 422)

    def test_upstream_timeout_before_or_during_response(self):
        class Timeout(io.BytesIO):
            def read(self, size):
                if not self.remaining:
                    raise TimeoutError()
                self.remaining -= 1
                return super().read(size)

        for encoding, data in [(None, RSS), ("gzip", gzip.compress(RSS, compresslevel=0))]:
            for reads in (0, 2):
                with self.subTest(encoding=encoding, reads=reads):
                    upstream = Timeout(origin(data, encoding=encoding))
                    upstream.remaining = reads
                    result, _ = proxy(upstream)
                    self.assertTrue(upstream.closed)
                    if reads:
                        with self.assertRaises(http.client.IncompleteRead):
                            result.read()
                    else:
                        self.assertEqual(result.status, 502)

    def test_gzip_after_redirect(self):
        redirect = b"HTTP/1.1 302 Found\r\nLocation: /latest\r\n\r\n"
        result, requests = proxy(redirect, origin(gzip.compress(RSS), encoding="GZip"))
        self.assertEqual(len(requests), 2)
        for request in requests:
            self.assertIn(b"Accept-Encoding: gzip\r\n", request)
        self.assertEqual(result.status, 200)
        self.assertEqual(result.getheader("X-Feed-URL"), "http%3A%2F%2Fexample.org%2Flatest")
        self.assertEqual(result.getheader("Content-Type"), "application/xml; charset=utf-8")
        self.assertIsNone(result.getheader("Content-Encoding"))
        self.assertIsNone(result.getheader("Content-Length"))
        self.assertTrue(result.chunked)
        self.assertEqual(result.read(), RSS)

    def test_redirect_to_private_address_still_blocked(self):
        result, _ = proxy(b"HTTP/1.1 301 Moved\r\nLocation: http://localhost/rss\r\n\r\n")
        self.assertEqual(result.status, 403)

    def test_chunked_origin_must_finish_even_after_a_valid_gzip_trailer(self):
        data = gzip.compress(RSS)
        headers = b"HTTP/1.1 200 OK\r\nContent-Encoding: gzip\r\nTransfer-Encoding: chunked\r\n\r\n"
        response = headers + f"{len(data):X}\r\n".encode() + data + b"\r\n"
        result, _ = proxy(response + b"0\r\n\r\n")
        self.assertEqual(result.read(), RSS)
        result, _ = proxy(response)
        self.assertEqual(result.status, 502)

    def test_identity_feed_and_audio_framing(self):
        for audio, data in [(False, RSS), (True, b"ID3" + gzip.compress(RSS))]:
            with self.subTest(audio=audio):
                result, (request,) = proxy(origin(data, kind="audio/mpeg" if audio else "text/xml"), audio=audio)
                self.assertIn(b"Accept-Encoding: " + (b"identity" if audio else b"gzip") + b"\r\n", request)
                self.assertEqual(result.chunked, not audio)
                self.assertEqual(result.length, len(data) if audio else None)
                self.assertEqual(result.read(), data)

    def test_get_rss_and_redirected_audio_use_separate_negotiation(self):
        result, (request,) = proxy(origin(gzip.compress(RSS), encoding="x-gzip"), get=True)
        self.assertIn(b"Accept-Encoding: gzip\r\n", request)
        self.assertEqual(result.read(), RSS)
        redirect = b"HTTP/1.1 307 Redirect\r\nLocation: /feed.xml.gz\r\n\r\n"
        result, requests = proxy(redirect, origin(gzip.compress(RSS), encoding="gzip", kind="audio/mpeg"), audio=True)
        for request in requests:
            self.assertIn(b"Accept-Encoding: identity\r\n", request)
        self.assertEqual(result.status, 502)

    def test_rejects_ambiguous_framing_and_unrequested_encodings(self):
        for header in [b"Content-Length: 7", b"Content-Length: broken", b"Transfer-Encoding: gzip",
                       b"Content-Encoding: gzip, br", b"Content-Encoding: gzip\r\nContent-Encoding: identity"]:
            with self.subTest(header=header):
                response = origin(b"<rss/>", length=header != b"Content-Length: broken")
                result, _ = proxy(response.replace(b"\r\n\r\n", b"\r\n" + header + b"\r\n\r\n"))
                self.assertEqual(result.status, 502)

    def test_disconnect_stops_writes_and_closes_upstream(self):
        for write, data in [(1, gzip.compress(RSS)), (2, gzip.compress(RSS)), (1, b"broken")]:
            with self.subTest(write=write, size=len(data)):
                upstream = io.BytesIO(origin(data, encoding="gzip"))
                client, (sock,) = proxy(upstream, disconnect=write)
                self.assertEqual(client.sendall.call_count, write)
                self.assertTrue(upstream.closed)
                self.assertTrue(sock.close.called)

    def test_gzip_member_boundaries_and_padding(self):
        data = gzip.compress(b"<r") + bytes(131072) + gzip.compress(RSS[2:]) + bytes(65536)
        result, _ = proxy(origin(data, encoding="gzip"))
        self.assertEqual(result.read(), RSS)
        split = [data[i:i+3] for i in range(0, 30, 3)] + [data[30:]]
        self.assertEqual(b"".join(serve._gzip_chunks(split)), RSS)
        excess = gzip.compress(b"") * serve.MAX_GZIP_MEMBERS + gzip.compress(b"<rss/>")
        result, _ = proxy(origin(excess, encoding="gzip"))
        self.assertEqual(result.status, 502)

    def test_invalid_before_headers(self):
        valid = gzip.compress(b"<rss/>")
        for data, encoding, status in [
            (valid[:3] + b"\x80" + valid[4:], "gzip", 502),
            (valid[:-4] + bytes(4), "gzip", 502),
            (b"", "gzip", 502),
            (b"invalid", "gzip", 502),
            (gzip.compress(b"<rss/>")[:-1], "gzip", 502),
            (b"\x1f\x8b\x08" + bytes(7) + b"\xff", "gzip", 502),
            (gzip.compress(b"<html/>"), "gzip", 422),
            (RSS, "br", 502),
        ]:
            with self.subTest(data=data[:12], encoding=encoding):
                result, _ = proxy(origin(data, encoding=encoding))
                self.assertEqual(result.status, status)
                self.assertIn("error", json.loads(result.read()))

    def test_incomplete_stream_never_signals_success(self):
        data = gzip.compress(RSS)
        bad_crc = data[:-8] + bytes(4) + data[-4:]
        for name, response in {
            "dropped identity": origin(RSS)[:-1000],
            "dropped gzip": origin(data, encoding="gzip")[:-(len(data) // 2)],
            "dropped at member boundary": origin(data + b"extra", encoding="gzip")[:-5],
            "missing trailer": origin(data[:-8], encoding="gzip", length=False),
            "corrupt trailer": origin(bad_crc, encoding="gzip"),
            "trailing junk": origin(data + b"junk", encoding="gzip"),
        }.items():
            with self.subTest(name=name):
                result, _ = proxy(response)
                with self.assertRaises(http.client.IncompleteRead):
                    result.read()

    def test_decoded_limit_across_members_and_unknown_wire_length(self):
        first = gzip.compress(RSS[:100000])
        second = gzip.compress(RSS[100000:])
        with patch.object(serve, "MAX_FEED", len(RSS)):
            result, _ = proxy(origin(first + second, encoding="gzip", length=False))
            self.assertEqual(result.read(), RSS)
            result, _ = proxy(origin(first + second + gzip.compress(b"x"), encoding="gzip"))
            with self.assertRaises(http.client.IncompleteRead):
                result.read()
        with patch.object(serve, "MAX_FEED", 1024):
            for data in [gzip.compress(RSS), gzip.compress(b"<rss/>") + bytes(1024)]:
                result, _ = proxy(origin(data, encoding="gzip", length=False))
                self.assertEqual(result.status, 413)


def benchmark():
    """Run with python -c 'from tests.test_rss import benchmark; benchmark()'."""
    class SlowOrigin(io.BytesIO):
        def read(self, size):
            data = super().read(size)
            time.sleep(len(data) / 1_000_000)
            return data

    rng = random.Random(42)
    items = (b"<item><guid>" + rng.randbytes(12).hex().encode() + b"</guid><description>"
             + b"episode " * 30 + b"</description></item>" for _ in range(19000))
    feed = b"<rss><channel>" + b"".join(items) + b"</channel></rss>"
    for encoding, data in [("identity", feed), ("gzip", gzip.compress(feed, compresslevel=6))]:
        response = origin(data, encoding=encoding)
        for dropped in (False, True):
            source = SlowOrigin(response[:-(len(data) // 2)] if dropped else response)
            start = time.perf_counter()
            result, _ = proxy(source)
            if dropped:
                with unittest.TestCase().assertRaises(http.client.IncompleteRead):
                    result.read()
            else:
                assert result.read() == feed
            print(encoding, "dropped" if dropped else "complete", len(data), f"{time.perf_counter()-start:.3f}s")


if __name__ == "__main__":
    unittest.main()
