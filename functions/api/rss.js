// Cloudflare Pages Function: CORS-safe RSS XML proxy at GET /api/rss?url=<feed_url>
// Allows the static browser pipeline to fetch podcast RSS feeds without CORS blocks.

const MAX_BYTES = 10 * 1024 * 1024; // 10 MiB

function isPrivateHost(hostname) {
    const h = hostname.toLowerCase().replace(/^\[|\]$/g, "");
    if (!h || h === "localhost" || h.endsWith(".localhost") || h.endsWith(".local") || h.endsWith(".internal")) {
        return true;
    }
    if (h === "::1" || h.startsWith("fe80:") || h.startsWith("fc") || h.startsWith("fd")) {
        return true;
    }
    // IPv4 literal checks
    const m = /^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/.exec(h);
    if (m) {
        const [a, b] = [Number(m[1]), Number(m[2])];
        if (a === 10 || a === 127 || a === 0) return true;
        if (a === 169 && b === 254) return true;
        if (a === 172 && b >= 16 && b <= 31) return true;
        if (a === 192 && b === 168) return true;
        if (a === 100 && b >= 64 && b <= 127) return true;
    }
    return false;
}

function jsonError(status, message) {
    return new Response(JSON.stringify({ error: message }), {
        status,
        headers: {
            "Content-Type": "application/json; charset=utf-8",
            "Cache-Control": "no-store",
            "Cross-Origin-Resource-Policy": "same-origin",
        },
    });
}

export async function onRequestGet(context) {
    const reqUrl = new URL(context.request.url);
    const rawTarget = (reqUrl.searchParams.get("url") || "").trim();
    if (!rawTarget) {
        return jsonError(400, "Missing required query parameter: url");
    }

    let target;
    try {
        target = new URL(rawTarget);
    } catch {
        return jsonError(400, "Invalid RSS feed URL");
    }

    if (target.protocol !== "https:" && target.protocol !== "http:") {
        return jsonError(400, "Only http:// and https:// feed URLs are allowed");
    }
    if (target.port && target.port !== "80" && target.port !== "443") {
        return jsonError(400, "Non-standard ports are not allowed");
    }
    if (isPrivateHost(target.hostname)) {
        return jsonError(403, "Private or loopback hosts are not allowed");
    }

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 15000);
    let upstream;
    try {
        upstream = await fetch(target.toString(), {
            redirect: "follow",
            signal: controller.signal,
            headers: {
                "User-Agent": "podcast-transcripts-web/1.0 (+https://github.com/)",
                Accept: "application/rss+xml, application/xml, text/xml;q=0.9, */*;q=0.1",
            },
        });
    } catch (err) {
        clearTimeout(timer);
        return jsonError(502, `Failed to fetch RSS feed: ${err?.message || "network error"}`);
    }
    clearTimeout(timer);

    if (!upstream.ok) {
        return jsonError(502, `Upstream feed returned HTTP ${upstream.status}`);
    }

    // Re-check final URL after redirects against private hosts
    try {
        const finalUrl = new URL(upstream.url || target.toString());
        if (isPrivateHost(finalUrl.hostname)) {
            return jsonError(403, "Redirect to private host blocked");
        }
    } catch {}

    const contentLength = Number(upstream.headers.get("content-length") || 0);
    if (contentLength > MAX_BYTES) {
        return jsonError(413, "RSS feed exceeds 10 MB limit");
    }

    const buf = await upstream.arrayBuffer();
    if (buf.byteLength > MAX_BYTES) {
        return jsonError(413, "RSS feed exceeds 10 MB limit");
    }

    const head = new TextDecoder("utf-8", { fatal: false }).decode(buf.slice(0, 1024));
    if (!/<(?:rss|feed|\?xml)\b/i.test(head)) {
        return jsonError(422, "URL did not return an RSS or XML document");
    }

    return new Response(buf, {
        status: 200,
        headers: {
            "Content-Type": "application/xml; charset=utf-8",
            "Cache-Control": "public, max-age=300",
            "Cross-Origin-Resource-Policy": "same-origin",
        },
    });
}
