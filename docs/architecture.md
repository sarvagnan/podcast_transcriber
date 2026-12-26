# How Podcast Transcriber works

Both versions use the same basic sequence. Speech recognition finds words and their times. Diarization estimates who spoke when. Those two stages run in parallel. Joining the results gives a time-aligned transcript with numbered voices. Assigning names happens later, so a better spelling cannot fix two voices that the diarizer combined.

## Browser pipeline

The [browser player](browser.md) decodes one episode to 16 kHz mono audio. Cohere Transcribe 2 Nano runs in the tab while a dedicated worker runs NVIDIA Nemotron speaker separation. Words can appear before the speaker results are ready. A failed worker can retry on the main thread after speech recognition releases its resources.

Chapter detection can run alongside speaker identification. The player prefers published chapters from the MP3 or show notes. Otherwise, it groups transcript passages by topic using BGE embeddings. A shared language model handles speaker proposals and chapter titles. It receives selected excerpts to stay within its context window.

For episodes at least 15 minutes long, the browser can start preparing chapter embeddings when both transcription and speaker separation cover eight minutes of audio and at least 90 seconds remain. On capable desktops with cross-origin isolation, the speaker worker shares only completed frames from its score buffer. The player joins entire transcription chunks up to the latest completed frame. It checks again after at least 90 seconds of additional coverage. Other devices wait for the speaker result.

As more words arrive, the browser keeps closed turns and their passages. It realigns the turn touching the unfinished sentence, replaying enough context for sentence smoothing and low-confidence speaker assignment. It reads the corresponding score window using absolute frame indices. A long unbroken turn or sentence can still require a long replay.

Before reusing turns, the browser checks the published words for changes in text, spacing and timestamps. Shared score messages identify their diarizer pass so a retry cannot reuse turns from a previous pass. The browser also keeps a private copy of covered scores and compares them before reusing closed turns, including when a correction keeps the same pass identifier. Only committed frames may be published. Writers can continue appending while a join runs but must avoid rewriting its inputs during that synchronous call. At 100 frames per second and eight Float32 scores, the saved scores cost up to 11.52 MB per hour. These checks scan the covered prefix on each update. If a cached WASM module does not return a resume point, the browser discards the window result and uses full joins for the rest of the recording.

The browser sends each new batch of 32 passages to the same BGE worker. It leaves the unfinished turn out. At the end it reuses only the matching prefix of whole batches and embeds any remaining or changed passages. The worker receives the complete text and speaker labels before segmentation. Speaker recovery invalidates the early work. Published chapters skip chapter generation. Speaker naming can still use embeddings to exclude ad breaks.

After more than 20 turns, the player can prepare speaker naming. It waits for either speech recognition or speaker separation to release the GPU before loading WebLLM. This limits the number of simultaneous GPU models to two while the CPU continues embedding passages. If the full prompt fits the model context, the worker waits for the final transcript before generating names. Otherwise it can propose names using compact excerpts. The worker checks those excerpts against the preferred prompt for the completed transcript, allowing cumulative talk times to change. A new voice, changed evidence, recovery or a different preferred prompt triggers fresh inference. The final name resolver checks the complete transcript and feed credits. The player updates the speaker labels in place as soon as that check finishes. The same model then generates chapter titles.

The player runs the local Rust/WebAssembly ad classifier on the complete transcript using BGE embeddings, audio features and speaker turns. When naming is enabled, the player excludes detected inserted ads from the final speaker evidence. If masking changes that evidence, it reruns speaker naming. With published chapters the player takes ad labels from those chapters. Otherwise the External Ads setting controls whether it shows the classifier’s results.

The player uses IndexedDB for optional episode history. A single transaction saves the recent entry, results and original audio to separate stores. Listing episodes and updating playback position avoid reading the audio and transcript. Feed keys hash the feed URL and GUID or enclosure URL. Files opened from disk receive independent IDs. Model caches are separate from saved episodes. The local Python server can also read previously saved runs. The [Cloudflare Worker](cloudflare.md) serves the browser files and fetches podcast media. It has no access to local runs or the native pipeline.

## Native pipeline

The [CLI runner](cli.md) writes results under `runs/<episode>/`. Each stage can reuse existing files. When you replace an input, regenerate the affected stages or use a new directory.

1. **Transcribe.** On Apple Silicon, `transcribe.py` defaults to the native Metal version of Cohere Transcribe 2.0 (2B) with Q8_0 quantization and batched decoding. It returns word timestamps at 10 ms resolution.
2. **Separate voices.** `diarize.py` estimates scores for up to eight speakers every 10 ms. The native engine reads Nemotron weights directly. CPU and Transformers backends are also available.
3. **Combine.** `combine.py` matches words to the scores and smooths brief speaker changes while preserving confident interjections. See [speaker evaluation](evaluation.md) for stalled scores and retries.
4. **Name and proofread.** `correct.py` asks a language model to match voices to names using introductions and RSS credits. It checks the proposals for conflicts. Optional proofreading applies targeted edits in chunks of about 2,000 words and logs accepted and rejected changes.
5. **Find chapters.** `chapterize.py` uses embedded chapters first, then timestamped topics from show notes. Otherwise it can ask a language model for boundaries and titles or use local embeddings with dynamic programming and optional title generation.
6. **Find ads.** `ads.py` proposes passages using sponsor notes, speaker changes, language and loudness. A language model checks the candidates. Accepted passages are tagged in the results without cutting the audio.
7. **Build a viewer.** `build_viewer.py` produces a detailed view of the raw transcript, speaker timeline, corrections, chapters and ads. For a listening experience, use the [standalone player](cli.md#standalone-single-episode-player).

## Source map

| Directory | Purpose |
| --- | --- |
| `web/` | Browser player, workers, model loaders and local development server |
| `worker/` | Cloudflare routing and podcast download endpoints |
| `pipeline/` | CLI, processing stages, player packaging and review tools |
| `diarize_c/` | Native speaker separation with Metal and CPU backends |
| `vendor/cohere-asr.c/` | Native speech recognizer with local changes for batching and quantization |
| `tests/` | Shared naming cases, unit tests and browser checks |

See [performance measurements](benchmarks.md) for historical timings.
