# Hosting the player on Cloudflare Workers

The live player is at `https://sarvagnan.com/apps/podcast_transcriber/`. The repository includes a [Worker](../worker/index.js) and [Wrangler configuration](../wrangler.toml). **Pushing to `main` deploys the live Worker automatically.** Test changes locally before publishing.

## What runs where

The browser handles transcription, speaker separation, naming and chapters. It downloads models directly from their providers. No GPU server, database or model API key is required. The app includes versioned JavaScript and WebAssembly under `web/runtime/`. The ONNX binary is stored as gzip to fit the asset size limit. The Worker streams the compressed bytes with manual encoding so the browser decompresses them exactly once.

The Worker serves [static assets](https://developers.cloudflare.com/workers/static-assets/binding/) from `web/` and fetches public feeds and recordings so the browser can read publishers that restrict cross-origin requests.

The two [Worker routes](https://developers.cloudflare.com/workers/configuration/routing/routes/) match the exact path without a slash and everything under the slash. The first redirects to the second. Use the trailing slash for bookmarks and links with query parameters. Other paths on the site keep their existing routing. If you change the path, update both routes and `mount` in the Worker.

[Worker-first routing](https://developers.cloudflare.com/workers/static-assets/routing/worker-script/) lets the script strip the prefix before resolving assets. It also means requests for scripts, fonts and other assets invoke the Worker. The [asset exclusions](../web/.assetsignore) omit the local Python server. Local episodes, caches and review data are outside the asset directory.

## Test locally

Use a current Node.js LTS release. From the repository root, bundle the Worker without uploading it, then start the local runtime.

```sh
npx wrangler@4.173.1 deploy --dry-run --outdir dist/worker
npx wrangler@4.173.1 dev --local --port 8787
```

Open [the local Worker](http://127.0.0.1:8787/apps/podcast_transcriber/) and run the [browser smoke test](development.md#browser-smoke-test). That test supplies its own feed. To check the real publisher connection as well, run this in another terminal.

```sh
base=http://127.0.0.1:8787/apps/podcast_transcriber
curl -I "$base"
curl -I "$base/"
curl --fail --silent --show-error -o /dev/null -w '%{http_code} %{size_download} bytes\n' \
  -H 'Origin: http://127.0.0.1:8787' -H 'Content-Type: application/json' \
  -d '{"url":"https://relay.fm/material/feed"}' "$base/api/rss"
```

Expect a 308 to the slash URL, then a 200 with the isolation headers from [web/_headers](../web/_headers), and a 200 with a nonempty feed. If publisher requests time out, compare the same feed with the Python server. A successful bundle or synthetic feed test alone cannot verify outbound connectivity.

## Before deploying

1. Confirm that the account manages the active `sarvagnan.com` zone and has a proxied DNS record for the existing site. Check current Worker routes and redirects for conflicts. Use routes so the main site keeps its current origin.
2. Check the Worker name and the [rate limiter](https://developers.cloudflare.com/workers/runtime-apis/bindings/rate-limit/) namespace ID. Choose another ID if `18765` is in use by an unrelated limiter in that account. Review [platform limits](https://developers.cloudflare.com/workers/platform/limits/) and expected usage, especially for long audio downloads.
3. Decide who may use the service. Deploying these routes makes the player public unless the site already restricts access. To limit use, protect both routes with Cloudflare Access or another authentication layer. The origin check and rate limit alone do not authenticate callers. The app shares a browser origin with the rest of the site and downloads external model weights for inference. Review those dependencies and existing site policies before launch.

The download endpoints take same-origin JSON POST requests. The Worker checks HTTPS targets and redirects, requests no publisher credentials, limits feeds to 64 MiB and streams audio up to 512 MiB. The two endpoints share a limit of 20 requests per minute per IP at each Cloudflare location. Network clients can supply their own Origin header. For public use, monitor denied requests, bandwidth and CPU consumption. Keep private feeds on the local version. Anyone operating the Worker can see the requested URLs.

The Worker checks the first 4 KiB for RSS and streams the remaining XML. The cap applies to decoded bytes even when the publisher compresses the response or omits a length. A declared oversize response returns HTTP 413. If an unknown-length feed crosses the limit after streaming starts, the browser reports an interrupted download. In Workers, [readAtLeast](https://developers.cloudflare.com/workers/runtime-apis/streams/readablestreambyobreader/) groups small packets to reduce JavaScript work.

## Manual deployment

Use this only if you intend to deploy outside the automatic build. Authenticate with the account that owns the zone and verify the account before running the last command. It publishes the Worker and attaches the configured routes. Both workers.dev and preview URLs are disabled.

```sh
npx wrangler@4.173.1 login
npx wrangler@4.173.1 whoami
npx wrangler@4.173.1 deploy
```

Verify the homepage and another existing site path. Then repeat the local checks using the production base URL and `Origin: https://sarvagnan.com`. Load a short public episode, check the audio download, play from a transcript word and export chapters. Confirm that `serve.py` returns 404 under the app path.

For a first-launch rollback, remove the two app routes in the Cloudflare dashboard and restore any previous rules for those paths. For a later code regression, roll back to the previous working Worker version and check the routes separately.
