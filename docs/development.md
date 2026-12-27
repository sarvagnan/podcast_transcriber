# Development

Start with the [source map](architecture.md#source-map). The browser loads JavaScript modules directly. Run `python3 web/serve.py` from the project root for the [browser player](browser.md). No bundler is required. Use [Wrangler](cloudflare.md) to test the hosted path and download endpoints.

## Browser runtimes

The versioned files in `web/runtime/` ship with the player. To reproduce them, run `python3 scripts/vendor_browser.py`. This downloads the pinned npm archives, notices and Qwen WebAssembly, verifies their SHA-256 digests and connects the Transformers.js web build to the same ONNX Runtime used by speech recognition. No model weights are included.

For an upgrade, update the source versions and digests, the paths in `web/asr/ort.js` and `web/runtimes.js`, and the [notices](third-party.md). Match the WebLLM model library to the selected model in its prebuilt configuration. Remove obsolete version directories and test both server mounts before pushing.

## Rebuild the shared browser core

The browser loads `web/podcast_core.wasm` directly. When two branches change the binary, merge the Rust sources and Cargo files first, then rebuild once from the combined tree. Choosing either prebuilt file can silently discard changes even when the exports match.

Install the `wasm32-unknown-unknown` target and cache the locked dependencies before running this offline build from the repository root.

```sh
(cd podcast_core && cargo build --locked --offline -j1 --release --target wasm32-unknown-unknown) &&
    cp podcast_core/target/wasm32-unknown-unknown/release/podcast_core.wasm web/ &&
    node --test --test-concurrency=1 tests/*.test.mjs
```

To verify a checked-in binary, use the same Rust toolchain as the builder and replace `cp` with `cmp podcast_core/target/wasm32-unknown-unknown/release/podcast_core.wasm web/podcast_core.wasm`. Review size changes before increasing the 480 KiB gzip budget in `tests/core-wasm.test.mjs`. This estimate covers compressed payload bytes only. Local servers may send the full uncompressed file.

## Automated checks

Use Python 3.12 or later with [uv](https://docs.astral.sh/uv/) and a current Node.js release (22.18 or later). Run these commands from the repository root.

```sh
uv sync --locked
uv run python -m unittest discover -s tests
node --test tests/*.test.mjs
```

The unit tests run without downloading model weights or podcast files. When changing speaker labels, add examples to `tests/speaker-cases.json` and run both suites. Python and JavaScript have separate implementations. The tests also cover chapter precedence, retries after stalled speaker scores, prompt size and download restrictions. They cannot measure how often a voice is correctly named. Use the [listening and evaluation tools](evaluation.md) for that.

## Browser smoke test

Start the Python server or Wrangler first. The Playwright test blocks external requests, runs a small ONNX identity graph and validates the WebLLM binary. It then uses a synthetic feed, selects one episode and checks how the player handles an unavailable recording. It also checks cross-origin isolation and the location of both API requests. It avoids publisher traffic and model downloads.

```sh
npm install --no-save --no-package-lock playwright
npx playwright install chromium
node tests/player-playwright.cjs http://127.0.0.1:8765/
node tests/player-playwright.cjs http://127.0.0.1:8787/apps/podcast_transcriber/
```

Run these additional browser checks with the same server URL. Set `PW_CHANNEL=chrome` to use installed Chrome for the player tests.

- `node tests/startup-playwright.cjs http://127.0.0.1:8765/` checks early feed submissions, dropped WASM, player and editor retries, direct links and offline audio after saved rows appear. It verifies that an unrelated feed stays usable while the player loads. It mocks the native endpoint. The stalled tokenizer check also stubs audio decoding and the speaker worker. Append `--firefox` or `--webkit` for those engines. WebKit uses a temporary disk-backed profile for IndexedDB audio.
- `node tests/history-playwright.cjs` checks replay, edits, removal, a failed save and speaker labels while chapter generation is paused.
- `node tests/editor-playwright.cjs http://127.0.0.1:8765/` uses a synthetic saved episode to check streaming speaker labels, inline editing, persistent undo and redo, restore, failed saves, seeking, search, exports and reopening.
- `node tests/embeddings-playwright.cjs` checks incremental batches, invalidation, cancellation and recovery from extractor failure in the real embedding worker.
- `node tests/naming-playwright.cjs` uses a deterministic model in the language model worker to check preloading, prompt selection, early ad checks and reuse when the transcript changes.

Run the commands for the server you started. If Playwright is installed elsewhere, set `PW` to the path of its package. The two review tests in `tests/*review-playwright.cjs` use existing [review data](evaluation.md) and additional browsers. They are separate from the player test.

For a real browser CPU job, start the Python server with the Cohere Nano Q4 and Nemotron diarization models already cached. Verify that it reports both local model mounts. The following macOS example uses a synthetic English recording. The test blocks external requests, runs the speech and speaker models through WASM, then reloads and reopens the saved transcript. It skips speaker naming, chapters and ads.

```sh
clip_dir=$(mktemp -d)
say -v Samantha -o "$clip_dir/spoken.aiff" 'The quick brown fox jumps over the lazy dog. This is a test of speech recognition on a local computer.'
ffmpeg -i "$clip_dir/spoken.aiff" -ar 16000 -ac 1 "$clip_dir/test.wav"
node tests/cpu-startup-playwright.cjs http://127.0.0.1:8765/ "$clip_dir/test.wav"
```

To check [native processing](browser.md#native-processing), start the Python server with `--native`. Run `node tests/native-playwright.cjs http://127.0.0.1:8765/ recording.mp3` with a short spoken recording. This test runs the native models, checks cancellation and reconnecting during processing, and reopens the saved result. It leaves one completed episode in the local library and prints its ID.

For a real browser run, use a short public episode with known chapter times. Check that speech appears while processing, click a word and a chapter to verify seeking, then open the Markdown and JSON downloads. Check a second episode without published chapters to exercise generation. A GPU-enabled browser and several gigabytes of free space are recommended.

For timing comparisons, `window.__podcastBench.stages.ads` records `earlyAttempts` and `earlyMs` for speculative verification, `reused` for matching results used in the final pass and `genMs` for verification remaining after chapter titles. Compare `window.__podcastBench.totalMs` for elapsed processing time. Early verification shares the GPU with recognition, so its duration can overlap other stages.

## Keep local data local

- Store audio, feeds, generated transcripts, review labels and benchmark results under `runs/`. Use fictional examples in tests.
- Keep credentials in your environment. Avoid copying private feed URLs into commands, logs or issues.
- Model weights, native builds, local environments and Wrangler state are ignored. Review `git status` and `git diff --cached --stat` before committing. Check [third-party notices](third-party.md) when updating vendored code.
- The loopback server can read local episodes and cached models. Keep it bound to loopback. The Worker serves only the browser files and its own two endpoints.

## Podcast directory

The player uses the [Apple Search API](https://performance-partners.apple.com/search-api) for public podcast search. It has country-specific catalogs, needs no API key and returns publisher names and feed URLs. Apple documents an approximate limit of 20 calls per minute, subject to change. Search is explicit, with no request per keystroke. The interface credits Apple Podcasts and uses the publisher's RSS artwork after selection. It avoids reusing Apple's promotional artwork or previews.

The browser queries `https://itunes.apple.com/search` directly with `credentials: "omit"` and `referrerPolicy: "no-referrer"`, avoiding shared Worker IP rate limits. Results without HTTPS feeds and duplicate URLs are removed. Users can compare publishers and counts before selecting a show. Selection follows the same RSS, redirect and audio validations as a pasted feed. On empty results, try another storefront. On throttling, try later or paste the feed. Private links belong in the feed field.

[Podcast Index](https://github.com/Podcastindex-org/docs-api) is an alternative open podcast catalog with feed addresses and search beyond a single storefront. Its [signed requests](https://github.com/Podcastindex-org/example-code) need a registered key and secret on each server. Keep the secret out of the browser. The [API terms](https://github.com/Podcastindex-org/legal/blob/main/TermsOfService.md) allow service-specific limits. Check the current quota and branding requirements before adding it, and credit the source. Apple avoids distributing credentials for local installs. Neither directory guarantees every show.

In a live check, The Daily (US), Hoy en EL PAÍS (ES) and Accidental Tech Podcast (US) each resolved to an HTTPS feed. FFmpeg decoded the first second of one enclosure per feed through the local audio proxy. The integration test substitutes synthetic feeds so normal checks never depend on this catalog.

## Language detection

The browser and native pipelines leave Cohere language detection on by default. The RSS hint helps users choose an override. Forcing every feed declaration would break mislabeled and multilingual episodes. A Spanish recording in an English-tagged test feed produced Spanish in automatic mode. Native Cohere handles the choice internally and does not expose a confidence score. The browser can list chunk languages. Neither path treats a returned code as proof that the source language is supported.

In the earlier 19-show comparison, 14 shows used supported languages. Browser Cohere Nano identified 40 of 42 sampled 30-second windows and EAR identified 39. Both matched all 14 by majority across three windows per show. EAR took a median 1.09 seconds per supported window in that browser run. This is a small sample of language identification, not a measure of transcript or ad accuracy.

[EAR](https://huggingface.co/desert-ant-labs/ear) covers 102 languages with a reliability signal and about 14 MB of weights. It ran in browser WebAssembly and on Apple Core ML. It has its own source-available license. We omitted that extra download and pass because Cohere already detects language during transcription. Reconsider EAR if automatic routing to other models for unsupported speech becomes a priority.

## Test search and downloads

Run `node tests/features-playwright.cjs http://127.0.0.1:8787/apps/podcast_transcriber/` against the local Worker mount. It uses a synthetic podcast directory and feed to test show selection, language hints and downloads after editing an episode. Install FFmpeg and FFprobe for the independent caption, chapter and decoded audio checks in `tests/exports.test.mjs`.
