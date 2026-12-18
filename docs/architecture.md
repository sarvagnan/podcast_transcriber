# How Podcast Transcriber works

Both versions use the same basic sequence. Speech recognition finds words and their times. Diarization estimates who spoke when. Those two stages run in parallel. Joining the results gives a time-aligned transcript with numbered voices. Assigning names happens later, so a better spelling cannot fix two voices that the diarizer combined.

## Browser pipeline

The [browser player](browser.md) decodes one episode to 16 kHz mono audio. Cohere Transcribe 2 Nano runs in the tab while a dedicated worker runs NVIDIA Nemotron speaker separation. Words can appear before the speaker results are ready. A failed worker can retry on the main thread after speech recognition releases its resources.

Chapter detection can run alongside speaker identification. The player prefers published chapters from the MP3 or show notes. Otherwise, it groups transcript passages by topic using BGE embeddings. A shared language model handles speaker proposals, chapter titles and ad checks. It receives selected excerpts to stay within its context window.

For episodes at least 15 minutes long, the browser can begin work after separation finishes, once it has eight minutes of transcript and at least 90 seconds of audio left. As more words arrive, the browser sends each new batch of 32 passages to the same BGE worker. It leaves the unfinished turn out. At the end it reuses only the matching prefix of whole batches and embeds any remaining or changed passages. The worker receives the complete text and speaker labels before segmentation. Speaker recovery invalidates the early work. Published chapters bypass embedding.

After more than 20 turns, WebLLM can load while transcription continues. If the full prompt fits the model context, the worker waits for the final transcript before generating names. Otherwise it can propose names using compact excerpts. The worker checks those excerpts against the preferred prompt for the completed transcript, allowing cumulative talk times to change. A new voice, changed evidence, recovery or a different preferred prompt triggers fresh inference. The final name resolver checks the complete transcript and feed credits. The player updates the speaker labels in place as soon as that check finishes. Chapter titles and remaining ad checks run afterward on the same model.

WebLLM uses the time between the initial speaker request and the final transcript to check potential ads one at a time. With speaker naming disabled, the first eligible ad excerpt can start the worker. The browser reuses the audio loudness analysis, checks for new candidates about every 90 seconds of audio and excludes both the open turn and the most recent two minutes. It clears pending requests with five minutes of audio left to reduce the risk of delaying final names. An in-flight request can still finish.

After model loading and any provisional naming, the worker measures five complete speech chunks before checking an ad. It compares the average time for the next two chunks with the median of the last five uncontested chunks. If that average exceeds twice the median, the active check finishes and all remaining checks wait for the final transcript. Otherwise the next check can start at a speech chunk boundary. The benchmark records the largest ratio and whether the worker deferred checks for speech.

The browser always scans the final transcript again. Only validated responses with identical prompt text and sentence indices count, including responses that found no ads. Speaker recovery invalidates all early results. New, changed or failed candidates go through normal verification and retries. Only the final pass assigns ad labels and boundaries. The Transformers.js path still checks all ads after chapter titles.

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
