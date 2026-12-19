// Only this mount belongs to the player. Keep both routes in wrangler.toml in sync.
const mount = "/apps/podcast_transcriber";
const MiB = 1024 * 1024;
const maxFeed = 64 * MiB;
const headers = {
    "Cache-Control": "no-store",
    "Cross-Origin-Resource-Policy": "same-origin",
    "X-Content-Type-Options": "nosniff",
};

function error(status, message) {
    return Response.json({ error: message }, { status, headers });
}

function allowed(url, site) {
    // URL normalizes alternative IPv4 spellings. Exclude all address literals,
    // local names, credentials and the app's own host on every redirect.
    const host = url.hostname.toLowerCase().replace(/\.$/, "");
    return url.protocol === "https:" && !url.port && !url.username && !url.password &&
        host !== site && host.includes(".") && !host.includes(":") &&
        !/\.(?:\d+|local|localhost|internal|home|lan|arpa)$/.test(host);
}

// Pull on demand so even long episodes fit within the Worker memory budget.
function limited(stream, max) {
    const reader = stream.getReader();
    let size = 0;
    return new ReadableStream({
        async pull(controller) {
            const { done, value } = await reader.read();
            if (done) return controller.close();
            size += value.byteLength;
            if (size > max) {
                controller.error(new RangeError("Size limit exceeded"));
                await reader.cancel();
            } else {
                controller.enqueue(value);
            }
        },
        cancel: reason => reader.cancel(reason),
    });
}

// Inspect only the opening bytes. In Workers readAtLeast coalesces network
// packets in the runtime, keeping JS callbacks bounded even for long feeds.
async function feedResponse(body, url) {
    const byob = typeof globalThis.ReadableStreamBYOBReader?.prototype.readAtLeast === "function";
    const reader = byob ? body.getReader({ mode: "byob" }) : body.getReader();
    const read = bytes => byob ? reader.readAtLeast(bytes, new Uint8Array(bytes)) : reader.read();
    const prefix = new Uint8Array(4096);
    const initial = [];
    let size = 0;
    while (size < prefix.length) {
        const { value, done } = await read(prefix.length - size);
        if (done) break;
        initial.push(value);
        prefix.set(value.subarray(0, prefix.length - size), size);
        size += value.byteLength;
        if (size > maxFeed) {
            await reader.cancel();
            return error(413, "Feed exceeds 64 MiB.");
        }
    }
    if (!/<rss\b/i.test(new TextDecoder().decode(prefix))) {
        await reader.cancel();
        return error(422, "Paste a podcast RSS feed URL.");
    }
    const stream = new ReadableStream({
        start(controller) {
            for (const chunk of initial) controller.enqueue(chunk);
        },
        async pull(controller) {
            const { value, done } = await read(Math.min(512 * 1024, maxFeed + 1 - size));
            if (done) return controller.close();
            size += value.byteLength;
            if (size > maxFeed) {
                controller.error(new RangeError("Feed exceeds 64 MiB."));
                await reader.cancel();
            } else controller.enqueue(value);
        },
        cancel: reason => reader.cancel(reason),
    });
    return new Response(stream, { headers: {
        ...headers, "Content-Type": "application/xml", "X-Feed-URL": encodeURIComponent(url.href),
    } });
}

async function directory(term, country) {
    if (typeof term !== "string" || term.trim().length < 2 || term.length > 120 || term.includes("://") ||
        typeof country !== "string" || !/^[a-z]{2}$/.test(country)) return error(400, "Enter a podcast name.");
    const query = new URLSearchParams({term:term.trim(),country,media:"podcast",entity:"podcast",limit:12});
    // Workers supports manual and follow. Reject redirects to keep the directory host fixed.
    const response = await fetch("https://itunes.apple.com/search?" + query, {
        redirect: "manual", signal: AbortSignal.timeout(15000), headers: {"User-Agent": "PodcastTranscriber/1.0"},
    });
    if (!response.ok) {
        await response.body?.cancel();
        if ([403, 429].includes(response.status)) return error(429, "Directory busy. Try again later or paste the RSS feed.");
        return error(502, "Directory unavailable. Paste the RSS feed instead.");
    }
    const data = await new Response(limited(response.body, MiB)).json();
    if (!Array.isArray(data?.results)) return error(502, "Invalid directory response. Try a direct RSS feed.");
    return Response.json({results: data.results}, { headers });
}

async function podcast(request, site, audio, env) {
    if (request.method !== "POST") return error(405, "POST required.");
    if (request.headers.get("Origin") !== site.origin ||
            request.headers.get("Content-Type")?.split(";")[0] !== "application/json") {
        return error(403, "Use the podcast player.");
    }
    const key = request.headers.get("CF-Connecting-IP") || "local";
    if (!(await env.DOWNLOADS.limit({ key })).success) return error(429, "Too many requests. Try again in a minute.");
    let target;
    try {
        const { url, term, country } = await new Response(limited(request.body, 32768)).json();
        if (site.pathname === mount + "/api/directory") return directory(term, country);
        if (typeof url !== "string") throw new TypeError();
        target = new URL(url);
    } catch {
        return error(400, "Enter a podcast URL.");
    }
    const max = audio ? 512 * MiB : maxFeed;
    const signal = AbortSignal.timeout(audio ? 600000 : 90000);
    for (let hop = 0; hop <= 8; hop++) {
        if (!allowed(target, site.hostname)) return error(400, "Use a public HTTPS podcast URL.");
        // Never forward cookies, credentials or arbitrary request headers.
        const res = await fetch(target, {
            redirect: "manual", signal, cache: "no-store",
            headers: { "User-Agent": "PodcastTranscriber/1.0", Accept: audio ? "audio/*, */*;q=0.5" : "application/rss+xml, application/xml, text/xml, */*;q=0.5" },
        });
        if ([301, 302, 303, 307, 308].includes(res.status) && res.headers.has("Location")) {
            await res.body?.cancel();
            target = new URL(res.headers.get("Location"), target);
            continue;
        }
        if (res.status !== 200 || !res.body) {
            await res.body?.cancel();
            return error(502, "The publisher returned HTTP " + res.status + ".");
        }
        if (Number(res.headers.get("Content-Length")) > max) {
            await res.body.cancel();
            return error(413, audio ? "Audio exceeds 512 MiB." : "Feed exceeds 64 MiB.");
        }
        if (audio) {
            const type = res.headers.get("Content-Type")?.split(";")[0].toLowerCase();
            if (!type || !/^(audio\/[a-z0-9.+-]+|application\/(octet-stream|ogg))$/.test(type)) {
                await res.body.cancel();
                return error(422, "The episode link did not return audio.");
            }
            const reply = { ...headers, "Content-Type": type };
            // A declared length was checked above and HTTP enforces it, so hand the body straight
            // through. Counting chunks in JavaScript could exceed the CPU limit on a long episode.
            const length = res.headers.get("Content-Length");
            if (/^\d+$/.test(length ?? "") && !res.headers.has("Content-Encoding")) {
                return new Response(res.body, { headers: { ...reply, "Content-Length": length } });
            }
            return new Response(limited(res.body, max), { headers: reply });
        }
        return feedResponse(res.body, target);
    }
    return error(502, "Too many redirects from the publisher.");
}

export default {
    async fetch(request, env) {
        const site = new URL(request.url);
        if (site.pathname === mount || site.pathname === mount + "/index.html") {
            site.pathname = mount + "/";
            return Response.redirect(site, 308);
        }
        if (!site.pathname.startsWith(mount + "/")) return error(404, "Unknown path.");
        const path = site.pathname.slice(mount.length);
        if (path === "/api/rss" || path === "/api/audio" || path === "/api/directory") {
            try {
                return await podcast(request, site, path === "/api/audio", env);
            } catch (err) {
                if (path === "/api/directory") {
                    if (err.name === "TimeoutError") return error(504, "Search timed out. Try again or paste an RSS feed.");
                    return error(502, "Directory unavailable. Paste the RSS feed instead.");
                }
                if (err.name === "TimeoutError") return error(504, "The podcast host took too long to respond.");
                return error(502, "Could not fetch the podcast. Check the link and try again.");
            }
        }
        if (!["GET", "HEAD"].includes(request.method)) return error(405, "Read-only asset.");
        site.pathname = path;
        const asset = await env.ASSETS.fetch(new Request(site, request));
        // The ONNX runtime exceeds the single-asset limit uncompressed.
        // Stream its precompressed bytes without a second layer of gzip.
        if (asset.ok && path.startsWith("/runtime/") && path.endsWith(".wasm.gz")) {
            const headers = new Headers(asset.headers);
            headers.set("Content-Type", "application/wasm");
            headers.set("Content-Encoding", "gzip");
            return new Response(asset.body, { status: asset.status, headers, encodeBody: "manual" });
        }
        return asset;
    },
};
