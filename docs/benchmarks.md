# Performance measurements

These development runs used a Mac with an Apple M2 and 24 GiB of memory. For one **68-minute episode**, the browser took about **3 minutes 5 seconds** through speaker naming. This measurement ends before chapter titles and ad verification. Hardware, model downloads, storage pressure and sustained load all affect elapsed time.

A speed of 20× real time means processing one hour of audio in three minutes. Speech recognition and speaker separation overlap, so adding the individual times would overstate the total.

## Browser

> These are historical measurements from the original optimization work. The commit IDs refer to that checkout. This branch integrates the changes with a newer player that uses automatic language detection, WebLLM 0.2.89 and a local Rust ad classifier. The original ad verification measurements apply to the optional language model path. The timings below have not been reproduced on this branch across the full suite.

| Stage | Measured performance |
| --- | --- |
| Cohere Nano Q4 with WebGPU alignment | 94 seconds for 68 minutes of audio, about 43× real time |
| Nemotron-3 FP32 on WebGPU | 50 seconds for the same episode, about 82× real time |
| Nemotron-3 INT8 on WebAssembly | About 10–14× real time |
| Qwen3 1.7B via WebLLM | About 19–20 tokens per second and 1.5–2 seconds to load from a warm cache |

The browser run reached a peak JavaScript heap size of 554 MB and fell to 370 MB after worker termination. Those figures exclude memory outside the JavaScript heap. Naming, chapter titles and ad checks shared one model load. Chapter segmentation used Xenova BGE-small Q8 in a WebAssembly worker.

### Full browser benchmark, 22 December 2026

The updated player finished all 26 episodes sooner on one Apple M2. For 26 h 6 min 30 s of audio, the time through speaker labels fell from 1 h 17 min 43 s to 56 min 12 s. This saved **21 min 31 s (27.7%)** and increased throughput from 20.2× to 27.9× real time. The median episode saved 30.0%. Individual savings ranged from 9.5% to 44.5%.

The comparison used the player at `f6ca9ef` and the working version with feature prefetch, automatic Q4 selection and optimized decoding. Both ran the same local MP3s with cached models and the original WebGPU Nemotron graph alongside Nano. The updated version used the tiled Q4 shader and paired decoding on every episode. The timer includes local audio decoding and model setup. It excludes fetching the recording, downloading models, speaker naming, chapter generation and ad checks.

| Elapsed time | Previous | Updated | Episodes taking longer |
| --- | ---: | ---: | ---: |
| Mean to first words including setup | 12.79 s | 13.66 s | 12 |
| Mean to first words after loading | 1.08 s | 0.83 s | 2 |
| Main-thread audio features | 736.50 s | 3.57 s | 0 |
| Encoder | 1,718.63 s | 1,735.82 s | 13 |
| Decoder | 1,691.21 s | 1,055.93 s | 0 |
| Word alignment | 192.30 s | 211.77 s | 21 |
| Transcription | 4,349.19 s | 3,025.11 s | 0 |
| Speaker separation | 2,549.04 s | 2,719.75 s | 20 |
| Complete text including setup | 4,653.57 s | 3,358.74 s | 0 |
| Through speaker labels | 4,663.17 s | 3,372.22 s | 0 |

The last eight rows sum wall times across episodes. The stages overlap and include queue waits. The feature row excludes work moved to the worker. The decoder took 37.6% less time, while the encoder took 1.0% longer, alignment 10.1% longer and speaker separation 6.7% longer. Individual stage timings reflect contention and system load as well as kernel speed.

In a separate encoder trace, the largest Q4 matrix operations accounted for about 70% of the GPU time on one chunk. I tested different tile shapes, workgroup sizes, ways to unpack four-bit weights and prefetching the next block. None consistently beat the existing tiled shader while preserving output bits, so the encoder remains unchanged in this round.

The test compared hashes of word records including timestamps, per-word speaker assignments and speaker segments. All 306,325 baseline words and all speaker results matched. Neither version needed speaker recovery. This measures agreement with the previous player, not accuracy against human annotations.

Each recording ran once per version on fresh pages with the starting version alternating between episodes. NPC ran in previous, updated, updated, previous order. Its two measurements per version were averaged before summing. The suite resumed between the two runs of Reconcilably Differentiated after warming the cache again. The measurements do not establish results on Intel PCs or Android devices.


The larger delays did not recur at their original size. In the Upgrade+ repeats, audio decoding averaged 21.70 s before and 22.96 s after. Loading Nano averaged 3.75 s before and 4.19 s after. Those measurements include other activity on the machine. Two repeats cannot establish a persistent regression.

### Starting with the first MP3 chunk

The full-suite comparison above predates this change. The first implementation tried to decode the first 2 MiB alongside the full file when an MP3 is at least 8 MiB and the browser reports a desktop with at least 8 GiB of device memory. The size and memory thresholds are conservative heuristics. A successful prefix decode lets Nano start loading while the full decoder continues. A failed or late prefix leaves the full recording in control.

If there are more than 35 seconds of decoded audio, the normal splitter finds the opening chunk. Its last five seconds determine where to cut. Nano can display that chunk while the full file is still decoding. Before reuse, the player recomputes the boundary on the complete audio and compares every sample of the selected chunk. A mismatch clears the preview and the original pass starts from the beginning. The speaker worker always uses the complete recording.

On the Apple M2, I measured from the start of processing to the first transcript row appearing in the player using a DOM observer. Each episode ran in previous, updated, updated, previous order with a fresh page per run and cached models. The previous version already had Q4 tuning, prefetch and optimized decoding. All trials used the default parallel speaker schedule. Each startup trial ended after the first words. Episode downloads are excluded.

| Recording | Previous runs | Updated runs | Mean before → after | Time saved |
| --- | ---: | ---: | ---: | ---: |
| The Dunker Spot | 13.06, 14.58 s | 3.40, 3.58 s | 13.82 → 3.49 s | 74.7% |
| Upgrade+ | 17.71, 14.98 s | 3.25, 3.42 s | 16.34 → 3.33 s | 79.6% |

The player displayed identical opening text in both versions for both recordings. The first chunk can be followed by a pause before the next words. These results measure first words, not complete-episode processing time. Other hardware and uncached downloads may change the outcome.

### Keeping the transcript moving during MP3 decoding

The player still requests the first 2 MiB so Nano can load early. On eligible files of at least 32 MiB it also decodes one longer slice from the beginning, one sixth of the file capped at 20 MiB. This uses extra CPU and temporary memory. Both previews use the local file after download. Only the full recording is copied to shared memory for speaker separation.

Nano processes complete chunks in order, starting with one and continuing with the usual decoder groups. It leaves the last partial chunk and any incomplete group for the next pass. Each handoff checks every completed cut and sample. When the full decode finishes, Nano completes any group in flight and displays each verified segment once. A failed or late extension can still leave a gap. A mismatch with the full recording clears the tentative text and restarts transcription.

On 22 December 2026, I measured the gap between the first two reader updates with a DOM observer. The longest gap includes the first update after the full decode. Each episode ran in previous, updated, updated, previous order on fresh Chromium pages on the M2 with cached models and parallel speaker separation. The previous version previewed one chunk. Episode download, naming, chapter generation and ad checks are excluded. The first updated Dunker Spot trial preceded removal of a redundant preview memory copy.

| Episode | Mean first words, previous → updated | Gap after first words, previous trials | Gap after first words, updated trials | Longest gap through handoff, updated trials |
| --- | ---: | ---: | ---: | ---: |
| The Dunker Spot | 3.96 → 3.89 s | 12.04, 8.04 s | 0.99, 0.99 s | 3.02, 1.80 s |
| Upgrade+ | 3.26 → 3.65 s | 39.59, 14.97 s | 1.17, 1.00 s | 16.85, 1.47 s |

The long pause on Upgrade+ came after 3,329 words. Its full decode took 38.88 seconds in that trial and 16.90 seconds in the repeat. The two full updated runs reused 21 chunks on The Dunker Spot and 29 on Upgrade+. All 43,844 timed word records, speaker assignments and segment boundaries matched the earlier runs by hash. Both final reader counts matched as well. Total processing through speaker labels changed from 211.96 to 214.38 seconds on The Dunker Spot and 273.99 to 253.86 seconds on Upgrade+. These single full runs do not establish a throughput improvement.

### Timing from episode selection

In a feed run, the player starts both jobs at selection. The episode download and Nano model load overlap. The existing processing timer still begins after the download, keeping the local-file benchmark comparable to earlier results. Read `window.__podcastBench.stages.startup` for the elapsed times from selection to completion of the download (`downloadMs`), Nano readiness (`modelReadyMs`), pipeline start (`pipelineStartMs`), recognition start (`transcriptionMs`) and first timed words (`firstWordsMs`). The last two are finalized after recognition. `window.__podcastBench.fromSelectionMs` includes the download and all enabled stages. `stages.asr.source` distinguishes browser storage from network requests.

For Ungeniused on the M2, selecting the episode in a saved feed and downloading the MP3 from the public host took 2.74 seconds on the first visit. The first words appeared 11.27 seconds after selection, including the remote Nano download and initialization. On a repeat visit the audio arrived in 0.29 seconds and the first words in 3.31 seconds. Both runs requested zero model files while browsing.

For a controlled comparison, I paced the same local 11.2 MB MP3 at up to 16 Mbps using browser-cached Nano weights. The order was previous, updated, updated, previous. Both versions produced 1,571 words. The first previous download was slower, so the second pair is the closer comparison.

| Version | Audio download | First words from selection | Wait after download |
| --- | ---: | ---: | ---: |
| Previous 1 | 7.12 s | 10.60 s | 3.48 s |
| Updated 1 | 5.60 s | 6.32 s | 0.72 s |
| Updated 2 | 5.59 s | 6.34 s | 0.75 s |
| Previous 2 | 5.60 s | 8.85 s | 3.25 s |

### Profiling names, chapter titles and ad checks

`stages.postprocess` starts after the player renders the transcript with numbered speakers. `namesReadyMs`, `firstTitleMs`, `lastTitleMs` and `totalMs` measure elapsed time from that point. For WebLLM, `earlyAds` counts verification requests started before title generation and `chapterWaitMs` measures the remaining idle wait for chapter prompts. The profile tracks model loading, ad scanning, ad and title tokens, and failed requests. Per-stage times in `speakerId`, `chapters` and `ads` overlap. Use the elapsed total for comparisons.

On 22 December 2026 I ran Pablo Torre Finds Out (36m 20s) with all three stages enabled on an Apple M2. The original player displayed speaker names at the end, approximately 93.3 seconds after the transcript with numbered speakers. The updated player showed the names after 33.1 seconds. It checked two of five ad candidates while waiting for chapter prompts and completed all three stages in 85.0 seconds. The two complete player times were 148.8 and 140.4 seconds. The original postprocessing duration is estimated from the end of the later speech job and transcript combination. The new timer starts immediately after rendering the numbered transcript.

In these separate runs the language model took 4.7 and 14.1 seconds to load, speaker generation 19.1 and 18.9 seconds, chapter embedding 40.9 and 40.1 seconds, title generation 16.6 and 16.9 seconds, and ad verification 34.1 and 35.0 seconds. The gain came from starting independent work earlier. Names, six chapter boundaries and titles, and the single 13.02-second ad matched. One generated summary differed. A second original run also varied in one summary. These comparisons test output consistency on one episode, not detection accuracy or speed across the full suite.

### Chapter embedding and ad verification replays

I replayed the same 221 chapter inputs from the 36m20s Pablo Torre Finds Out episode in Chromium on the M2. The browser cache was warm. Wall times include starting workers and loading BGE-small Q8. The order was one worker, three, three, one.

| Chapter workers | Wall times | Mean |
| --- | ---: | ---: |
| One, default thread count | 13.44 s, 13.73 s | 13.59 s |
| Three, two WASM threads each | 10.48 s, 10.17 s | 10.32 s |

The mean fell 24%. All four embedding arrays matched byte for byte. Earlier exploratory three-worker runs ranged from 8.49 to 31.52 seconds under varying load. The player splits whole 32-item batches and reassembles them in the original order. Parallel work requires at least 96 inputs, cross-origin isolation and a desktop with at least eight logical cores that meets the MP3 preview device checks. The first worker loads the model before the others start. The profile records the final width in `stages.chapters.embedWorkers`. These stage-level savings can overlap generation, so they do not imply an equal drop in episode time.

In Firefox 157 on the same M2, the 221-input replay took 18.03 and 14.96 s with one worker and 14.40 and 14.48 s with three (12.4% less time on average). All four output hashes matched. These times include model loading. Firefox can now use the existing three-worker path on compatible non-touch desktops even when memory and mobile hints are unavailable.

WebLLM now stops decoding the discarded explanation and empty list after a complete non-external verdict. It consumes the remaining stream to release the model for the next prompt. `stages.postprocess.adEarlyStops` counts these interruptions. External ads retain the original prompt, schema and output. In a five-window replay from Robot or Not?, The Vergecast, Version History and Pablo Torre Finds Out, both workers emitted 498 tokens with identical raw ad records. The model labeled every window external, even in ad-free editions. These are raw predictions before duration and sponsor filtering. This comparison gives no evidence of improved detection accuracy.

In a separate four-window test, I put a synthetic editorial exchange first, followed by two Upgrade+ candidates and one from Pablo Torre Finds Out. The new version interrupted the synthetic negative and emitted 316 tokens instead of 353. The three subsequent raw ad records matched by hash, with zero errors. Verification took 36.24 and 34.00 seconds excluding model loading. This single pair demonstrates fewer tokens for a rejected candidate. It does not establish an overall speedup on real episodes.

### Firefox speaker naming, titles and ad verification

On the M2, Firefox 157 reported a limit of nine storage buffers per shader stage. WebLLM requested ten before loading Qwen3 1.7B. The [compatibility loader](../web/webllm.js) requests nine for this specific model and adapter limit, and waits for direct weight uploads once per shard. WebGPU continues to validate the individual pipelines.

I ran Robot or Not? with naming, chapters and ads enabled on fresh pages with cached weights. Times below start at the beginning of postprocessing, after transcription and speaker separation. They include Qwen setup. The control used the same pinned build with the nine-buffer request and a wait after each tensor.

| Upload waits | Qwen ready | Speaker names | Chapter title | Finished ad check |
| --- | ---: | ---: | ---: | ---: |
| Per tensor | 43.19 s | 58.40 s | 66.38 s | 87.42 s |
| Per shard, first run | 9.89 s | 24.95 s | 32.10 s | 52.22 s |
| Per shard, repeat | 7.72 s | 22.00 s | 28.47 s | 47.75 s |

All three runs produced identical speaker, chapter and ad records. One voice remained unnamed. The model flagged 18.26–54.60 s as an ad. This checks repeatability on one episode. The predictions have not been verified against hand annotations. A separate first load took 227 s for Qwen setup with uncached weights, variable network speed and other GPU work in progress. The player still waits for the episode workflow to request the model.

### Firefox and Chromium with WebGPU

On 22 December 2026 I ran the full 5m55s Robot or Not? episode on an Apple M2. Playwright Firefox 157 ran in a visible window with an isolated profile. Chromium 152 ran in the T3 browser. Both used WebGPU for Nano and speaker separation without changes to browser GPU preferences. I warmed each browser with the same 20-second clip. The full runs read Nano weights from browser storage. Timing starts after reading the MP3 and includes audio decoding, model initialization and speaker separation. Naming, chapters and ads were off.

| Configuration | First words | Encoder | Decoder | Alignment | Recognition | Through speaker labels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Firefox, default | 7.83 s | 21.86 s | 24.26 s | 2.87 s | 49.05 s | 53.47 s |
| Chromium, default | 3.28 s | 5.13 s | 2.75 s | 0.59 s | 8.59 s | 11.44 s |
| Chromium, portable kernels | 3.12 s | 5.82 s | 4.27 s | 0.49 s | 10.67 s | 13.20 s |

Defaults are means of two runs each. Firefox took 53.74 and 53.20 seconds. Chromium took 11.50 and 11.38 seconds. Between the Chromium defaults and the second Firefox run, I ran Chromium once with `autoQ4: false`, `decoderSlots: 1` and the optimized decoder plan disabled in the test tab. This selects the standard ONNX encoder and portable single-chunk WebGPU decoder that Firefox used. Firefox exposed shader-f16 but no subgroups. Chromium's defaults used tiled Q4 and the 32-lane decoder with paired chunks. Switching Chromium to the portable kernels accounted for 1.76 seconds of the 42.03-second difference. The remaining time needs profiling. These elapsed times include waits for GPU work and do not isolate driver or shader execution.

All five runs showed the same 1,201 words in order. Each browser reproduced its own word starts and speaker assignments. Across browsers 33 start times differed by at most 50 ms and three words changed speaker. This checks consistency on one episode, without a reference transcript or ground-truth speaker labels.

### Firefox and Chromium CPU trial

On 22 December 2026 I used the first 20 seconds of Robot or Not? on the M2, with speaker separation enabled and naming, titles and ad checks off. Firefox 157 ran headless with a project-local profile and reported “WebGPU is disabled by blocklist.” I tested Chromium both with WebGPU and with Nano and speaker separation forced to WebAssembly. The local sample timer starts after reading the MP3. It includes audio decoding and initialization. The speaker job runs concurrently.

| Trial | Nano setup | Encoder | Decoder | Recognition | Through speaker labels |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chromium WebGPU | 4.24 s | 0.28 s | 0.04 s | 0.51 s | 6.21 s |
| Chromium CPU | 5.85 s | 6.05 s | 2.96 s | 9.31 s | 15.84 s |
| Firefox CPU | 8.63 s | 6.00 s | 3.37 s | 9.58 s | 18.72 s |

All three produced 13 words. This was one short trial per configuration under varying background load. The browsers used different model files on CPU and GPU, and their cache histories differed. These numbers do not establish performance for a regular Firefox window with GPU access. I stopped a separate Firefox CPU run of the 5m55s episode after about six minutes with no completed transcript.

On a fresh Firefox profile Nano had waited more than a minute before fetching its model manifest while persistent storage permission was pending. Requesting persistence asynchronously allowed it to load in 5.5 seconds on the full recording. The CPU decoder also gives the browser opportunities to process input and paint during token generation. The short trials include that change.

### Profiling Nano in the browser

After transcription, the processing log shows how long Nano spent preparing features, encoding audio, decoding tokens and aligning words. For individual chunks, open the browser console and run

```js
const asr = window.__podcastBench.stages.asr
console.table(asr.profile.chunks)
console.log(asr)
```

Chunk start and end are audio seconds. All fields ending in `Ms` measure elapsed milliseconds, including any queue waits. The encoder timer waits for GPU completion. The decoder timer includes token readback and alignment includes CPU word timing. These measurements cannot isolate GPU kernel time.

- `loadMs` covers loading the recognizer, including file reads (`fetchMs`) and session setup (`initMs`). `source` tells you whether the model came from storage or the network.
- `runMs` spans recognition, including time spent waiting for the rest of the recording after a verified preview. `audioWaitMs` reports that wait. `firstWordsMs` measures from the start of recognition to the first timed words, or is null if none arrived.
- `firstWordsFromStartMs` includes audio and model setup. `opening` reports `reused`, `mismatch` or `none`. `openingChunks` counts verified chunks, including a group that finished during handoff. In `stages.preview`, `firstWordsMs` and `secondWordsMs` measure the first two updates from pipeline start when available. `words` counts words displayed before the full decode and `verified` reports whether the player reused the preview.
- `profile.otherMs` is the time outside the four stage timers and the audio wait, including chunk splitting and player updates. `profile.tokensPerSecond` uses decoder time only.

Compare several runs on the same recording, keeping the first run separate. Record the encoder file, decoder device and speaker backend. Check for a speaker retry before comparing total times. The profile contains no transcript text. The parent benchmark object includes a transcript preview.

### M2 WebGPU profile, 21 December 2026

On a 1,250.35-second recording in Chromium 152, the player took 43.76 seconds through speaker labels using cached weights. Naming, chapter generation and ad checks were disabled. Nano Q4 used the FP16 encoder and custom decoder. Its 39.73 seconds of transcription included 19.52 seconds encoding, 16.90 decoding, 1.66 aligning words, 1.59 preparing features and 0.06 elsewhere. The first timed words were available 0.90 seconds after model loading.

To separate GPU contention from player work, I ran the same decoded audio through `Transcriber.transcribe` alone and then alongside the WebGPU speaker worker via `runSpeechTasks`. Both runs used English verbatim mode and timestamps. Recognition took 27.74 seconds alone and 39.50 seconds alongside Nemotron. All 3,466 words and their times matched. Including setup, the concurrent pair took 41.43 seconds. The separate jobs took 29.46 and 16.86 seconds. These are single measurements of one recording. The sum of the separate jobs is an estimate of sequential time.

On a separate 135-second excerpt with Nano already loaded and no speaker worker, four, eight and sixteen steps per WebGPU submission took 1.159, 1.164 and 1.194 seconds of decoder time respectively (medians of three runs each after one warm-up). All word timings and text matched. This changes how frequently the browser reads tokens back. It does not batch independent audio chunks.

### Comparing GPU schedules

The default runs both models concurrently. **Transcript first** starts the speaker worker at the same time but holds its WebGPU speaker steps until Nano has released its resources. WebAssembly speaker embeddings and model setup can still overlap recognition. The WebAssembly-only speaker model never waits.

To compare on a saved local episode, replace the slug below with one from the sample menu. Run from the player console with the local development server. Warm the model cache first and keep the tab in the foreground.

```js
const rows = []
for (const diarBackend of ["webgpu", "transcript-first", "transcript-first", "webgpu"]) {
    const result = await window.__runSample("npc-next-portable-console", {
        diarBackend, enableLlm: false, enableChapters: false, enableAds: false,
    })
    if (result.error) throw new Error(result.error)
    const { asr, diarize, speechOverlap } = result.stages
    rows.push({
        mode: diarize.requestedMode, backend: diarize.backend, retry: diarize.recovery?.status,
        textMs: asr.runStartMs + asr.runMs, labeledMs: result.totalMs, ...diarize.profile, ...speechOverlap,
    })
}
console.table(rows)
```

The speaker profile separates CPU feature and embedding work (`preparationMs`), time deliberately waiting for Nano (`gpuWaitMs`), and the loop that runs the speaker model and updates its cache (`stepMs`). The wait is included in `diarize.runMs`. A fallback or retry can change the actual backend.

When both stages use WebGPU, `stages.speechOverlap` compares their timelines. Each chunk's `encoderStartMs` is relative to the start of transcription. The page converts worker timings to the same clock before intersecting each encoder interval with the speaker inference loop.

- `encoderOverlapMs` counts encoder time during that loop. It excludes decoder and alignment gaps. Both intervals include queue waits, so overlap alone cannot quantify the slowdown.
- `speakerTailMs` measures how long speaker inference continued after transcription. `transcriptTailMs` measures how long transcription continued after speaker inference. At most one can be positive. Neither includes rendering or final speaker assignment.
- The field is null when either stage runs on WebAssembly. Compare like-for-like recordings and exclude fallback or retry runs.

On the same 1,250.35-second episode, the four-run comparison above gave these means on the M2. Both columns include audio decoding and cached model setup.

| WebGPU schedule | Full text | Text with speaker labels |
| --- | ---: | ---: |
| Parallel (default) | 49.98 s | 50.05 s |
| Transcript first | 40.81 s | 55.53 s |

Nano's combined encoder and decoder time dropped from 35.39 to 25.45 seconds. The speaker steps dropped from 23.54 to 14.52 seconds, but the worker waited 33.76 seconds on average. All 3,466 words, timestamps and per-word speaker assignments matched across runs. Neither mode needed recovery. Audio feature preparation took 6.87–9.74 seconds in these trials, more than in the earlier profile. Compare modes within this set. The results cover one recording on one device.

### Measuring the Nano encoder

On the M2, one 30.8-second chunk produced 1,590 WebGPU dispatches, including 298 calls to ONNX Runtime's wide-tile Q4 matrix multiplication shader. A diagnostic trace using separate compute passes attributed about 171 ms to those multiplications in the first 1,024 dispatches. Splitting passes affects scheduling. Treat this as a guide to where time goes, separate from the normal session timer. A subgroup broadcast prototype matched a synthetic matrix output but showed little improvement. Expanding the weights to dense FP16 required 734 MB of external data and showed no reliable advantage under load. The player retains the original Q4 graph and runtime.

During chronological WebGPU transcription, a CPU worker prepares the next chunk's log-mel input while the current chunk runs. It uses the same feature extractor, chunk boundaries and weights. The first chunk, priority playback, single chunks and WebAssembly use synchronous extraction. A late worker never stalls recognition. The player computes the missing features locally and discards the late result.

`featuresMs` measures feature extraction on the transcription thread. `prefetchedChunks` counts worker results actually used and `prefetchedMs` measures their work. That time overlaps transcription, so exclude it from stage totals. Copying PCM and starting the worker count toward wall time. The encoder timer still covers the ONNX session through completion of GPU work.

On the M2 in Chromium 159, Nano alone took 9.968, 8.195, 7.891 and 9.337 seconds on the first six minutes of the same episode, with prefetch off, on, on and off. A 34-second warm-up clip ran first. The mean fell from 9.65 to 8.04 seconds (16.7%). Main-thread feature extraction fell from 1,531 to 35 ms. Encoder time changed little, from 4.41 to 4.37 seconds. All 1,053 words and timestamps matched. Both prefetch runs used all ten eligible worker results.

In a separate player test on a six-minute MP3 excerpt with concurrent speaker separation, times through speaker labels were 14.41, 14.89, 16.74 and 29.20 seconds in the same order after one warm-up. The variation between control runs prevents a reliable estimate of overall speedup. All five runs matched on words, timestamps and per-word speaker labels. These tests cover one episode and device. Earlier development runs under heavy CPU and memory pressure were excluded.

For a local comparison, warm the model cache, then run the following in the player console. Check that the worker delivered results and the speaker backend stayed the same.

```js
const trials = []
for (const prefetch of [false, true, true, false]) {
    const b = await window.__runSample("npc-next-portable-console", {
        prefetch, enableLlm: false, enableChapters: false, enableAds: false,
    })
    if (b.error) throw new Error(b.error)
    const { asr, diarize } = b.stages
    const { featuresMs, prefetchedChunks, prefetchedMs, encoderMs } = asr.profile
    trials.push({
        prefetch, featuresMs, prefetchedChunks, prefetchedMs, encoderMs,
        asrMs: asr.runMs, totalMs: b.totalMs, backend: diarize.backend, retry: diarize.recovery?.status,
    })
}
console.table(trials)
```

### Choosing tokens per GPU readback

The [readback check](../web/asr/readback.js) runs once per page alongside encoder tuning, including on WebGPU adapters without subgroups. It copies and verifies four bytes, discards one warm-up and measures the median of three reads. A median of at least 50 ms selects 64 tokens per read for the custom decoder. This threshold separates the roughly 100 ms waits observed in Firefox 157 from the sub-millisecond reads on Chromium 152 on the M2. It is a conservative heuristic, not a measured crossover for every GPU. Faster reads, errors, invalid copies, a one-second timeout or a still-pending check when Nano finishes loading keep the default of eight. A larger batch can queue extra steps past the end of a chunk.

The result stays in memory for this page. The benchmark needs no episode or model files. Inspect `window.__podcastBench.env.readback` for the status, median in milliseconds and recommendation. `stages.asr.decoderBatch` records the actual choice for the custom decoder. It stays fixed for the preview, the remaining recording and any paired decoder plan. The ONNX decoder and CPU fallback are unchanged.

On the M2, automatic selection gave the following results for Robot or Not? with the same settings as the full WebGPU comparison above. The order was Firefox, Chromium, Chromium, Firefox. Neither page fetched episode or model files before selection.

| Browser | Median readback | Tokens per read | Decoder times | Through speaker labels |
| --- | ---: | ---: | ---: | ---: |
| Firefox 157 | 100.12 ms | 64 | 6.30, 7.82 s | 39.675, 51.023 s |
| Chromium 152 | 0.67 ms | 8 | 2.75, 2.53 s | 12.454, 13.086 s |

All four runs matched the earlier word, start-time and speaker-label hashes for their respective browsers. Firefox decoding averaged 7.06 seconds compared with 24.26 seconds in the earlier eight-token runs. Background load varied, especially during the last Firefox run, when encoding took 32.59 seconds compared with 24.19 seconds on the first run. Chromium kept paired decoding. A separate fresh Chromium page measured both startup checks together and chose eight tokens and the tiled encoder.

### Choosing a Q4 kernel at page load

On adapters with compatible subgroups, the page-load [benchmark worker](../web/asr/q4_worker.js) compares the stock ONNX Runtime Web shader with a [tiled kernel](../web/asr/q4.js) originally tuned on Apple Silicon. The check runs on any vendor with FP16 and compatible subgroups. The tiled kernel shares a 32 × 128 tile across 128 threads. Each thread stages eight activations and 32 unpacked weights in workgroup memory, then accumulates an 8 × 4 portion of the result in the original arithmetic order. The Q4 model files, decoder and input prefetch stay the same.

The worker uses three synthetic matrix shapes, checks every FP16 output for bitwise equality and alternates the order of four timed pairs. On the subgroup path each measurement includes two passes over the three shapes and a GPU completion wait. Either candidate must win by more than 5% in at least three pairs. A mismatch, worker error or one-second timeout leaves the stock kernel in place. The page never awaits the worker before starting a transcript.

Inspect `window.__podcastBench.env.q4` for the selection status and timings. Measured pairs are in milliseconds, stock first. The local cache stores only a key and the selected kernel. The key includes both shader sources, reported GPU information, browser user agent and benchmark version. On the M2, the first worker run took 586 ms, including setup. Three further uncached checks took 542, 875 and 266 ms. All four picked the tiled kernel. Reloading used the cache without launching a worker. Only the M2 has been tested on physical hardware.

### Firefox encoder without subgroups

On an FP16 WebGPU adapter without subgroups, the runtime uses a different version of `MatMulNBitsWideTile`. The tiled replacement failed the synthetic comparison in Firefox 157 on the M2. Instead, `unrolled-q4` expands the stock shader’s inner loop over 32 independent rows, giving the compiler constant array indices and preserving the order of FP16 operations for each output. Both stock variants are checked against the corresponding runtime source.

The portable test requires `timestamp-query` to measure eight compute passes in a single submission. Each pass processes the three shapes once. The worker reads all timestamps together, avoiding eight separate waits of about 100 ms each. Missing or invalid timing keeps the stock kernel. The inference device does not need timestamps. This Firefox profile reported no GPU identifier, so the result applies only to the current page. The two optimized trials spent 238 and 226 ms on the startup check without fetching model or episode data.

On 22 December 2026 I reloaded between four runs of the same 5m55s Robot or Not? episode in visible Playwright Firefox 157 on the M2. All used cached weights, 64-token decoder batches and concurrent WebGPU speaker separation. Timing starts after reading the local MP3 and ends with speaker labels. Naming, chapters and ad checks were off.

| Run order | Encoder | Decoder | Nano run | Through speaker labels |
| --- | ---: | ---: | ---: | ---: |
| Stock | 34.29 s | 8.39 s | 46.52 s | 58.79 s |
| Unrolled | 15.49 s | 9.16 s | 27.86 s | 34.75 s |
| Unrolled | 14.68 s | 8.55 s | 26.50 s | 33.15 s |
| Stock | 34.69 s | 8.62 s | 47.11 s | 54.23 s |

Mean encoder time dropped from 34.49 to 15.09 seconds (56%). Total elapsed time fell from 56.51 to 33.95 seconds (40%). Cached model loading also varied, averaging 6.70 and 4.56 seconds respectively. Background load and concurrent GPU work affect these times. All four runs matched the earlier Firefox hashes for 1,201 words, start times and speaker labels. This measures one episode on one device.

#### Firefox attention matrix multiplication

A separate trace of a 30-second chunk on the M2 found 48 scalar FP16 attention matrix multiplications alongside 298 quantized projections. With unrolled Q4 enabled, the two groups took about 277 and 266 ms respectively. The trace splits GPU passes, so these measurements guide optimization and do not predict wall time.

The [attention shader](../web/asr/attention.js) expands the independent 4 × 4 outputs per thread. It retains the FP16 reduction order. The non-subgroup startup worker checks both attention operations on eight heads with 375 frames and width 96, including partial tiles. Selection requires bitwise equality and a win over 5% in at least three of four GPU timestamp pairs. A Q4 choice received before the one-second deadline survives a subsequent attention timeout. An incomplete result is never cached. On six fresh pages under varying system load, five selected both optimizations in 436–775 ms and one timed out. Check `env.q4.attention` for selection and `stages.asr.encoderAttention` for actual use. Chunks using a different MatMul layout retain the original shader.

I replayed all 11 chunks of Robot or Not? on visible Firefox 157 without speaker separation. Q4 stayed unrolled throughout. Two warm encoder runs per variant in baseline, optimized, optimized, baseline order averaged 10.92 seconds before and 7.86 seconds after (28% less). In a second test I switched between the two precompiled pipelines on each chunk and reversed the order on alternate chunks. That test includes instrumentation to rebind the same inputs. All four raw tensor hashes per chunk matched.

| Paired replay | Original attention | Unrolled attention |
| --- | ---: | ---: |
| Seven chunks using scalar MatMul | 6.00 s | 3.58 s |
| Four chunks using another layout | 2.07 s | 2.15 s |
| All eleven chunks | 8.07 s | 5.73 s |

In four full-player trials with concurrent speaker separation, cached weights and the same alternating order, the original attention runs took 29.36 and 57.59 seconds and the optimized runs took 29.01 and 33.23 seconds. All 1,201 words, timings, speaker assignments and segments matched across the four runs. Mean encoder time changed from 12.84 to 12.42 seconds and mean transcription time from 23.96 to 24.93 seconds. Variable system load and a large model setup delay on the last baseline run make the end-to-end result inconclusive.

#### GPU scheduling, token reads and word alignment on Firefox

On slow-readback devices the custom single-chunk decoder now submits work on the encoder’s GPU queue without waiting for the encoder completion notification. The profiler still records completion and charges the interval only once. The decoder requests a map immediately after each of its two batch submissions and consumes tokens in order. On early termination it drains any remaining map before reusing the staging buffers. When the slow-readback result is known at model load, the WebGPU alignment session keeps both outputs on the GPU and requests their downloads together.

I tested each change on the 11 chunks of Robot or Not? in visible Firefox 157 on the M2. These targeted measurements overlap and should not be added.

| Replay | Before | After |
| --- | ---: | ---: |
| Queue decoder earlier, speaker worker active for part of the run | 16.37 s | 15.82 s |
| Queue decoder earlier, no speaker worker | 13.40 s | 12.26 s |
| Decoder with 64-token batches, immediate map requests | 5.57 s | 4.14 s |
| Alignment inference and transfer of both outputs | 2.26 s | 1.12 s |

The scheduling replay skipped the completion wait entirely to estimate the opportunity. In the player the timestamp is collected concurrently. The 128-token decoder took 5.18 seconds with sequential reads and 4.45 seconds with immediate reads, so the slow path still uses 64 tokens. Combining the two alignment tensors into a single staging buffer took 1.11 seconds, effectively tied with parallel downloads. Decoded tokens and both FP32 alignment arrays matched exactly in their respective replays.

In eight end-to-end Firefox trials with cached models, the median for transcription fell from 21.07 to 14.19 seconds. Time through speaker labels fell from 37.68 to 29.49 seconds. Timed words and speaker assignments matched across all eight runs. These measurements cover one 5m55s recording under variable load.

### Firefox startup, scheduling and portable decoding

On 22 December 2026, Firefox 157 on an Apple M2 reported eight logical processors, a non-touch desktop and no device memory or mobile hints. With a cached Nano model and the local 116 MiB ATP recording (2h06m37s), a startup replay produced the first 96 words in 24.36 s on the full-file path and 4.84 s with the bounded opening. Both measurements began with an MP3 already on disk, with speaker separation excluded. The full decode took 20.48 and 29.49 s respectively. The new path used 2 MiB for the first read and 12 MiB for the extension. All 25 opening chunks matched the full audio sample for sample, including the cuts. The first words can appear much earlier even when decoding the full file takes longer.

I reran the two player scheduling options on Robot or Not? in parallel, transcript-first, transcript-first, parallel order. This tests the complete modes. Only parallel uses the automatic speaker kernel check. Transcription took 15.63 and 19.08 s in parallel, versus 10.13 and 10.64 s with transcript-first. Elapsed times through labels were 24.26 and 27.49 s in parallel versus 28.24 and 28.23 s with transcript-first. Timed words and speaker assignments matched across all four runs. Parallel remains the default.

On portable WebGPU devices with measured slow readbacks, the decoder can now use two independent histories and a pair of accumulators in each matrix-vector product. Each workgroup reads the weights once. The existing 32-lane reduction order is unchanged. The first chunk runs alone. The player requires the desktop checks used for preview, and keeps one slot when the pair fails validation or allocation. Set `decoderSlots: 1` in the local sample helper to disable pairing.

| Paired replay | Single decoder | Paired decoder | Single including encoder and alignment | Paired including encoder and alignment |
| --- | ---: | ---: | ---: | ---: |
| Robot or Not? · 10 chunks | 4.48 s | 3.21 s | 11.12 s | 10.60 s |
| Your Daily Lex · 12 chunks | 4.35 s | 3.41 s | 12.15 s | 11.86 s |

These replays exclude the initial chunk, model setup and concurrent speaker inference. They alternate the order on the same audio. The decoder-only trials compared two single passes with a shared-weight pair and a separate-weight pair. The latter took 3.82 and 3.95 s. The combined replays also tested queuing both encoder calls without waiting for GPU completion. That took 11.68 and 13.31 s, so the paired path retains the waits. All tokens and word records matched. In an earlier Robot or Not? trial during load spikes, the combined times were 12.29, 17.28 and 34.88 s respectively, including a 22.84 s stall in the last variant. The small differences in combined time need checking across longer recordings.

### Firefox regression suite, 22 December 2026

Firefox 157 processed all 26 recordings (26h06m30s) in **1h54m48s** through numbered speaker labels on the M2. That is 13.65× real time. The timer starts after reading each local MP3 and includes audio decoding and cached model setup. The runs used the player at `220e0a6`, fresh pages in a visible project-local browser, automatic WebGPU selection, the original Nemotron graph and two decoder slots with 64-token reads. Naming, chapters and ad verification were off. See the [separate postprocessing test](#firefox-speaker-naming-titles-and-ad-verification).

The earlier Firefox run covered only the first 22 episodes. On these same recordings, elapsed time fell from **1h54m08s to 1h19m29s** (30.4% less), with 19 faster and three slower. Median time to first words fell from **30.53 s to 7.84 s**. The earlier run already used unrolled Q4 and 64-token reads. It predates the newer attention and speaker kernels, paired portable decoder and opening preview. This is a comparison of two runs with varying machine load. It cannot isolate any one change.

| Stage across 22 episodes | Earlier | Current | Change |
| --- | ---: | ---: | ---: |
| Encoder | 3,633.9 s | 2,564.1 s | −29.4% |
| Decoder | 1,779.1 s | 1,363.9 s | −23.3% |
| Alignment | 681.4 s | 415.6 s | −39.0% |
| Transcription | 6,113.7 s | 4,468.7 s | −26.9% |
| Speaker separation | 4,326.3 s | 3,805.9 s | −12.0% |

Upgrade+ finished after speaker separation fell back to the main page. Firefox ran out of memory initializing Nano on The Bill Simmons Podcast. After a restart, that recording finished in 6m25s. The total counts successful runs only. All 22 comparable recordings matched the earlier timed words, speaker assignments and segment boundaries.

### Firefox memory on long recordings, 22 December 2026

I measured Firefox 157 on a 24 GiB Apple M2 using a project-local profile and cached weights. I sampled macOS physical footprint (`ri_phys_footprint`) roughly every half second and summed the Firefox processes in the test tree. The numbers include browser overhead and can miss brief spikes. They differ from JavaScript heap size and resident memory.

**Nano setup.** On eligible desktops with no memory or mobile hints, the player waits for Nano initialization before decoding a full MP3 of at least 64 MiB. The 2 MiB preview and model loading still start together. The threshold uses compressed file size as a proxy for decode cost. Slower model downloads can delay full decoding and speaker separation.

I alternated the startup schedules on The Bill Simmons Podcast in fresh Firefox processes, keeping the other memory changes enabled. The control used `startup.js` from `a0499eb`. The new schedule used `21c308b`. I measured the largest sample between entering and completing Nano initialization. Each run stopped shortly after first words.

| Order | Full decode begins | Setup peak | First words from test start |
| --- | --- | ---: | ---: |
| 1 | Immediately | 2,660 MiB | 6.97 s |
| 2 | After Nano setup | 2,143 MiB | 5.74 s |
| 3 | After Nano setup | 1,668 MiB | 5.46 s |
| 4 | Immediately | 2,771 MiB | 6.83 s |

The mean sampled setup peak fell from 2,716 to 1,906 MiB (29.8%). This reduction applies only to Nano initialization. A separate longer startup comparison showed 9,981 MiB with staging and 9,781 MiB without it in the last two trials through speaker startup. The sampler missed part of the second trial during a browser restart.

**Audio and speaker buffers.** Keeping the original full-file decode preserved exact audio. Decoding overlapping MP3 sections changed individual samples on both recordings. Releasing discarded Web Audio channels with `ArrayBuffer.transfer(0)` brought the isolated Bill Simmons footprint about three seconds after mixing from 1,851 to 987 MiB with identical PCM hashes. Browsers that cannot transfer the channels use normal garbage collection.

In the default parallel mode without memory or mobile hints, the speaker model keeps at most 1,380 rows of 512 floats (2.70 MiB) instead of 166.46 MiB for Upgrade+ or 168.14 MiB for Bill Simmons. This buffer holds one block of embeddings plus the overlapping step and right context. Transcript-first still prepares all embeddings while waiting for the GPU.

**Complete episodes.** Each build ran Upgrade+ then The Bill Simmons Podcast on fresh pages in the same process tree, through numbered speaker labels. Across all eight runs, the 22,541 and 22,596 timed words, speaker assignments and segment boundaries matched the previous Firefox records. No worker fallback or restart occurred, including on the original build. The earlier out-of-memory failure remains unconfirmed as fixed.

| Build | Upgrade+ peak | Bill Simmons peak | Upgrade+ elapsed | Bill Simmons elapsed |
| --- | ---: | ---: | ---: | ---: |
| Baseline `6d47976` | ≥11,604 MiB | 11,717 MiB | 374 s | 373 s |
| Bounded embeddings `3a94518` | 11,315 MiB | 11,856 MiB | 340 s | 445 s |
| Release audio channels `a0499eb` | 10,729 MiB | 11,678 MiB | 314 s | 448 s |
| Stage startup `21c308b` | 8,701 MiB | 11,141 MiB | 585 s | 630 s |

Sampling began about a minute into the first baseline episode. System load varied greatly, especially during the last pair. Both final runs were slower. These runs cannot isolate a speed change or establish a repeatable reduction in whole-episode peak memory. The largest remaining spikes occurred around speaker model startup.

### Firefox speaker model startup, 22 December 2026

On WebGPU adapters without subgroups where the browser omits the device memory hint, the default FP32 speaker loader now passes ONNX Runtime a 1,548,860-byte graph. Its large tensors refer to offsets in the original 395,687,970-byte file. The loader verifies the compact graph and its tensor ranges against a known SHA-256 digest. It releases the private file buffer after successful session creation if the browser supports transfer. An unfamiliar graph or a rejected external-data session uses the original file. The cache, model download, precision and speaker computation stay the same.

I used visible Firefox 157 on an Apple M2 with 24 GiB, an isolated profile, cached weights and local MP3s. I summed macOS physical footprint across the test browser processes. Samples were roughly 0.1 seconds apart for the isolated worker and 0.27 seconds apart for the player. Brief peaks can fall between samples.

**Isolated speaker startup.** Each run started a fresh browser, loaded Nemotron in a worker, and ran three fixed input shapes of 380, 684 and 161 rows. Two runs per build produced matching hashes of the raw FP32 logits for each input. The table includes the browser's idle footprint, averaging about 577 MiB across the six runs.

| Build | Mean peak through three steps | Mean session initialization |
| --- | ---: | ---: |
| Original loader `84685bf` | 3,999.5 MiB | 2.60 s |
| External weights `5f2330c` | 3,246.5 MiB | 2.73 s |
| Release after loading `1017897` | 2,868.5 MiB | 2.68 s |

The mean isolated peak fell by 1,131 MiB (28.3%). Initialization includes the embedding and step sessions and excludes reading cached weights.

**Full player.** Each build ran Upgrade+ and then The Bill Simmons Podcast on fresh pages in the same browser. The runs included MP3 decoding, Nano and speaker separation through numbered labels. They excluded initial downloads, speaker naming, chapter generation and ad verification.

| Episode | Earlier peak | New peak | Saved | Earlier time | New time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Upgrade+ | 10,478 MiB | 9,851 MiB | 627 MiB | 324.17 s | 453.13 s |
| The Bill Simmons Podcast | 11,351 MiB | 10,343 MiB | 1,008 MiB | 442.98 s | 527.46 s |

All four peaks occurred within a minute of the speaker worker starting. Both episodes ran more slowly in the second pass. Background load increased, and automatic selection chose different speaker kernels on both episodes. Each build matched the previous Firefox hashes for timed words, per-word speaker assignments and speaker segment boundaries on both recordings. Neither needed fallback or a restart, so these trials cannot establish that the earlier out-of-memory failure is fixed.

**Fixed speaker kernels.** I repeated Robot or Not? in fresh browser processes with automatic speaker kernel selection disabled. This kept the speaker kernels constant while alternating the loader versions. Each run matched all three output hashes and completed on WebGPU.

| Run | Loader | Peak | Time through labels |
| --- | --- | ---: | ---: |
| 1 | Earlier | 5,453 MiB | 37.34 s |
| 2 | New | 3,837 MiB | 42.82 s |
| 3 | New | 3,557 MiB | 55.23 s |
| 4 | Earlier | 5,174 MiB | 61.89 s |

The fixed-kernel runs averaged 49.61 s before and 49.02 s after the change. The spread is too large to resolve a speed difference. Both new runs peaked below either earlier run.

### Firefox speaker inference, 23 December 2026

The default speaker worker now shares one signed sine table across 31 attention layers on WebGPU adapters without subgroups when the browser omits the device memory hint. This includes Firefox 157 on the test M2. The worker checks the original graph and tensor ranges before rewriting the graph. It swaps the two halves of each head before transposing, keeps the two FP32 products separate from the addition and scales the query before forming the attention matrix. The log identifies this as `shared-rotation`. The FP32 download and external weights stay the same. Unrecognized models, rejected sessions and retries on the page use the original graph.

**GPU buffers.** On the 24 GiB M2, I traced buffer creation and destruction inside a dedicated Firefox worker. I subtracted the 376.5 MiB of buffers already live after model initialization. The figures include cached buffers and staging allocations. The browser and driver can hold additional memory after a buffer is destroyed. I used the same synthetic inputs in both builds, with 380 rows, four steps of 684 rows and final steps of 669 and 329 rows. Raw FP32 output hashes matched on all seven steps.

| Measurement | Original | Shared rotations |
| --- | ---: | ---: |
| Peak additional buffers through first step | 69.3 MiB | 60.9 MiB |
| Peak through full steps | 170.6 MiB | 156.5 MiB |
| Peak including both final steps | 171.8 MiB | 157.7 MiB |
| Compute dispatches per full step | 1,259 | 919 |
| Queue submissions per full step | 81 | 60 |
| New buffers per repeated full step | 3 | 3 |

The peak fell by 14.1 MiB (8.2% of temporary buffers). Dispatches fell by 27.0%. I also tried releasing buffers more aggressively. It required 1,262 allocations per repeated full step, so the worker keeps the existing pool. The experimental fused operator changed raw scores and remains opt-in.

**Warm inference.** I loaded both versions into one Firefox worker without buffer tracing or automatic kernel tuning. I used identical seeded FP32 inputs for each pair and alternated which model ran first. After warming both models with 380 and 684 rows, I timed twelve 684-row pairs. The new graph was faster in nine. Median step time fell from 952 to 889 ms. Cumulative time fel

**Player check.** I replayed the 5m55s Robot or Not? recording from local storage through numbered labels in fresh Firefox processes with cached models. I sampled the macOS physical footprint of the browser process tree roughly every quarter second. Speaker naming, chapters and ads were off.

| Worker graph | Speaker kernels | Speaker setup | Speaker inference | Peak Firefox memory | Time through labels |
| --- | --- | ---: | ---: | ---: | ---: |
| Original | Fixed | 41.53 s | 13.37 s | 2,906 MiB | 62.17 s |
| Intermediate ordering | Fixed | 7.64 s | 25.67 s | 4,768 MiB | 56.80 s |
| Shared rotations | Fixed | 28.60 s | 11.59 s | 3,434 MiB | 45.20 s |
| Original | Fixed | 17.74 s | 32.34 s | 4,278 MiB | 58.65 s |
| Shared rotations | Fixed | 53.75 s | 11.29 s | 3,236 MiB | 74.83 s |
| Shared rotations | Automatic (dense, heads) | 45.92 s | 7.78 s | 2,814 MiB | 65.50 s |

Whole-player timings varied substantially across these runs. The isolated improvement does not establish a reduction in overall peak memory or elapsed time.

### Firefox startup and encoder follow-up, 23 December 2026

**Cached speaker setup.** On Firefox 157 on the M2 I loaded the same external FP32 weights from OPFS in fresh workers. The original schedule waited for all four files. The new schedule starts the CPU embedding session once its own 2 MiB file is ready. Initialization of the WebGPU step session still waits for both inputs. Trials in original, new, new, original order took 2.968, 2.651, 2.802 and 3.673 seconds. Mean startup fell from 3.32 to 2.73 seconds in this small sample. Raw output hashes matched for a 684-row step. The full Robot or Not? replay matched the saved timed words, speaker assignments and segment boundaries.

The player exposes file read time, embedding start and duration, graph preparation and WebGPU session creation under `stages.diarize.startup`. File reads and CPU setup overlap. In the full replay, reading took 1.38 seconds and the 1.35-second embedding session started after 28 ms. Graph preparation and WebGPU session creation took 0.13 and 1.92 seconds respectively.

**Nano memory.** On WebGPU adapters without subgroups or a browser memory hint, Nano discards private model bytes as each session finishes consuming them. A second full replay with automatic speaker kernels released 272.9 MiB of backing stores and matched all three hashes. The player records this as `stages.asr.releasedWeightBytes`. This measures file buffers released, not the change in physical memory.

**Encoder experiments.** I kept the existing kernels. Manually unrolling vector attention on 11 chunks of Robot or Not? averaged 6.16 seconds versus 5.90 seconds for the current code, in two warm runs each. Unrolling the input convolution alone took 5.76 versus 5.80 seconds in a paired replay. Combining it with a shortcut for bias addition took 5.76 versus 5.84 seconds on Robot or Not? and 7.26 versus 7.32 on Your Daily Lex. This combination won only 11 of 24 pairs. Every checked encoder output matched exactly. The differences were too small and inconsistent to justify additional runtime shader overrides.

**Preview audio.** After the ad scan, Firefox can drop the reference to its 16 kHz mono float buffer and seek in the local recording for previews. The player keeps the buffer if the media element has no metadata or reports an error. Two muted playback checks started at 18.26 and 192.43 seconds and stopped within 25 ms of their targets. I also checked cancellation. The reported `stages.decode.releasedPcmBytes` counts the bytes the player stopped retaining. Other references and garbage collection can delay reclamation.

**Cached Qwen3 1.7B.** On the nine-storage-buffer loader I overlapped one upcoming cached file read with GPU upload. Eight Firefox engine loads alternated the original and new schedule in two blocks of four with reversed order. All 30 shards were cached. The first block used the prototype and the second the final size limit of 32 MiB, which admitted the same files. Mean engine setup fell from 11.53 to 9.10 seconds and the median from 11.46 to 9.48 seconds. The first uncached download uses the existing schedule.

One integrated run per version on Robot or Not? gave a different result. Model setup took 10.26 seconds before and 15.66 seconds after. The whole naming, chapter and ad stage took 56.74 and 69.52 seconds. The full player took 119.54 and 113.41 seconds because earlier stages varied. Speaker names, chapter title and summary, ad verdict, sponsor and boundaries matched. These trials establish no end-to-end speedup.

### Firefox follow-up across 26 episodes, 23 December 2026

The final code processed **26h06m30s of audio in 1:28:56** through numbered speaker labels, compared with 1:54:48 at `220e0a6`. The successful runs took 22.5% less time. Twenty-one recordings finished faster and five took longer. Median time to first words went from 7.84 to 5.02 seconds. All 306,303 timed words, their speaker labels and every speaker segment matched the saved records exactly. These checks measure reproducibility against the earlier player. They do not measure accuracy against human annotations.

**Method.** Firefox 157 on a 24 GiB M2, visible project profile, fresh pages, local MP3s, cached weights, automatic WebGPU kernels. Timers start after the local file read and include audio decoding, model setup, transcription and speaker separation. The suite excludes episode and initial model downloads, naming, chapters and ads.

**Run order matters.** I extended background encoder tuning after the first 13 episodes and replayed all 13 on the final code, including the ones that were already faster. The comparison uses the first successful result at `456a31e` for each recording. The initial mixed run took 1:55:39. The system was much busier during the first pass. Timing differences cannot be attributed to the code alone. Both the reference and final recordings used unrolled Q4 on all 26 episodes.

**Memory and recovery.** I sampled the Firefox process tree's macOS physical footprint about every 450 ms. Peaks can miss short spikes and include memory from previous recordings. Each final run released 272.9 MiB of Nano file buffers and dropped the decoded audio reference after the ad scan was skipped. ATP alone dropped 463.7 MiB of audio. These figures cannot be subtracted from the measured peaks.

The first sample at episode start rose from 575 MiB on Robot or Not? to 7,157 MiB on Waveform during the initial pass. On Waveform the speaker worker failed and the player completed on the page. On the next recording, Upgrade+, Nano ran out of memory initializing the WebGPU backend. The benchmark restarted Firefox and retried successfully. The total excludes the failed attempt and restart. The reference suite also had one worker fallback and one out-of-memory restart, on Upgrade+ and Bill Simmons respectively. Long-session memory pressure remains unresolved.

**Repeating the slower episodes.** The five recordings that took longer each beat their earlier times on a fresh replay under lighter load. All output records matched. The first successful results are retained in the total above.

| Episode | Earlier (s) | Final suite (s) | Replay (s) |
| --- | ---: | ---: | ---: |
| Version History | 258.2 | 283.4 | 140.6 |
| Reconcilably Differentiated | 227.5 | 284.6 | 174.3 |
| Connected | 282.9 | 324.0 | 210.0 |
| The Big Wos Show | 240.9 | 293.7 | 197.2 |
| Incomparable Bootleg | 317.4 | 318.2 | 214.5 |

**Repeated Nano setup.** I loaded and disposed of cached Nano without transcribing, measuring the minimum sampled Firefox process tree footprint from 1.0 to 2.1 seconds after each disposal. Ten loads on the same page went from 963 to 3,132 MiB. Ten loads with page navigation went from 740 to 2,350 MiB. Navigating without loading Nano went from 548 to 576 MiB.

With six loads per control, leaving out the custom decoder still gave 734 to 1,922 MiB. Keeping the file reads but bypassing both ONNX sessions and the custom decoder gave 562 to 596 MiB. Waiting for GPU completion after disposal or explicitly destroying the device before navigation did not stop the growth. These tests isolate a setup cost. They cannot distinguish persistent allocations from delayed reclamation or prove what caused the full-suite restart.


**Session controls and real transcription.** Six setup-only cycles with just the encoder session went from 947 to 1,854 MiB. Alignment alone went from 729 to 832 MiB. Loading and disposing of Nano in a fresh worker each time held readings between 589 and 681 MiB.

I then loaded Nano, transcribed the same decoded Robot or Not? audio and disposed of Nano five times on one page, then five times using temporary workers in a fresh browser. This isolated test excluded speakers. Both paths used unrolled Q4, unrolled attention, 64-token reads and two slots. All ten timed word hashes matched. The page readings fluctuated between 1,494 and 1,810 MiB after disposal. The steady increase seen in setup alone did not reproduce.

| Nano placement | Mean elapsed | Mean peak | Mean after disposal |
| --- | ---: | ---: | ---: |
| Page | 11.35 s | 3,161 MiB | 1,626 MiB |
| Temporary worker | 11.95 s | 3,090 MiB | 1,345 MiB |

I kept Nano on the page. A temporary worker saved about 71 MiB at peak in this trial, added 0.60 seconds on average and would need to receive audio for longer recordings. It has not been shown to prevent the restart.

### M2 kernel comparison

On the M2 in Chromium 152, 12 warm encoder calls averaged **380.4 ms with the stock shader and 285.9 ms with the Apple kernel** (24.8% less time). The same twelve audio chunks ran in the same order, with the stock session first. Timings include waiting for WebGPU completion. Separate readbacks matched byte hashes for all four outputs per chunk (`cross_k`, `cross_v`, `h_ts`, `h_wb`).

With the full player, a six-minute MP3 excerpt ran with simultaneous WebGPU speaker separation. Naming, ad checks and chapters were off. After one Apple warm-up, each measured run started in a fresh page. All five runs produced identical words, timestamps and speaker labels for 1,053 words. No speaker retries occurred.

| Run | Encoder | Nano total | Through speaker labels |
| --- | ---: | ---: | ---: |
| Stock | 6.26 s | 12.28 s | 15.86 s |
| Apple | 4.65 s | 10.85 s | 13.99 s |
| Apple | 4.87 s | 10.74 s | 13.89 s |
| Stock | 5.63 s | 11.68 s | 14.79 s |

Mean elapsed time through labels fell from 15.33 to 13.94 seconds (9.0%). These are two trials per configuration on one recording and device. They measure the change with feature prefetch enabled throughout. Do not add this percentage to the earlier prefetch measurements.

For a local comparison, **reload the page between trials** to clear the runtime's pipeline cache. Use `autoQ4: false` for stock and `autoQ4: true` for the automatic choice. Check which kernel actually ran. The sample below uses the complete recording.

```js
const result = await window.__runSample("npc-next-portable-console", {
    autoQ4: true, enableLlm: false, enableChapters: false, enableAds: false,
})
if (result.error) throw new Error(result.error)
const { asr } = result.stages
console.table({ kernel: asr.encoderKernel, encoderMs: asr.profile.encoderMs,
    recognitionMs: asr.runMs, labeledMs: result.totalMs })
```

The integration temporarily overrides `createShaderModule` on the encoder device during the first serialized call, then restores the device. If the first chunk uses vectorized attention, the scalar shader check stays eligible on later serialized encoder calls until it matches. The runtime must emit the exact [reference source](../web/asr/q4_reference.js) from ONNX Runtime Web 1.31.1. A different shader, a different adapter or failed compilation keeps the stock shader. After a runtime update, check the binding layout, block packing, dispatch geometry and output parity before refreshing the reference. On a fresh page `encoderKernel` reports `ort`, `tiled-q4` or `unrolled-q4` for the shader actually used.

### Nano Q4 decoder and parallel chunks

On an M2 in Chromium 152, I timed each of the 60 dispatches in one token with WebGPU timestamp queries. The probe used a separate compute pass for each operation, 128 repetitions per pass and decoder position 64. I divided each interval by 128 and summed matching operations across layers. The repeated dispatches reuse inputs, so these numbers help locate bottlenecks but cannot predict the player latency.

| GPU operation | Original, µs | Optimized single chunk, µs |
| --- | ---: | ---: |
| All four-bit matrix projections | 1,034 | 590 |
| Cross-attention | 423 | 145 |
| Self-attention | 65 | 41 |

The [decoder](../web/asr/gpu_decoder.js) unpacks each word of eight Q4 weights once for all active chunks. A 32-lane subgroup reduces each row in the original summation order. This requires fixed 32-lane subgroups and 64-weight blocks. The portable shader remains available for other devices and if the optimized pipeline fails validation. Both paths read attention values eight at a time. There are no new model files.

In a separate decoder-only trial with eight cached encoder outputs, one, two and four chunks at a time took 1.452, 1.244 and 0.991 seconds respectively. Every token sequence matched the original. In the player, the first chunk always runs alone. After that, grouped chunks share the weight reads but keep independent token histories, end positions, frame counts and alignment. The player publishes a group together, so a larger group can delay intermediate words.

| Width tested in order 1, 2, 4, 4, 2, 1 | Mean decoder | Half the transcript available | Mean through speaker labels |
| --- | ---: | ---: | ---: |
| 1 | 3.68 s | 5.25 s | 13.16 s |
| 2 | 3.36 s | 6.07 s | 12.24 s |
| 4 | 3.08 s | 7.40 s | 12.30 s |

Halfway times start after model loading. Two chunks are the default when the browser reports a desktop with at least 8 GiB of device memory and the optimized shader is available. This is a memory heuristic, not a per-device speed test. Unknown memory or mobile status, seeking, token callbacks, unsupported plans and incomplete groups keep single-chunk decoding. Four is an experimental override. To compare widths with a local sample, run the following in the player console.

```js
for (const decoderSlots of [1, 2, 4, 4, 2, 1]) {
    const b = await __runSample("npc-next-portable-console", {
        decoderSlots, diarBackend: "webgpu", enableLlm: false, enableChapters: false, enableAds: false,
    })
    const a = b.stages.asr
    console.log(a.decoderKernel, a.decoderSlots, a.firstWordsMs, a.profile.decoderMs, a.runMs, b.totalMs)
}
```

`decoderSlots` records the largest group actually used. Each grouped chunk records its width and equal share of the group's elapsed decoding time. Setting width 1 still uses the new kernels.

#### Player validation

The final trial used the first 360.02 seconds of the same episode, 11 chunks, a warm model cache, the tiled encoder, feature prefetch and concurrent WebGPU Nemotron. It excluded naming, chapters and ads. After one warm-up, the order was original, optimized, optimized, original. The original decoder was loaded from the pre-change source on the same page. These means come from a separate run from the width sweep.

| Elapsed time | Original | Optimized |
| --- | ---: | ---: |
| First timed words after load | 0.70 s | 0.61 s |
| Nano encoder | 4.82 s | 5.19 s |
| Nano decoder | 4.98 s | 3.00 s |
| Word alignment | 0.49 s | 0.57 s |
| Total transcription after load | 10.38 s | 8.86 s |
| Nemotron inference steps | 7.93 s | 7.58 s |
| Player through speaker labels | 13.15 s | 11.81 s |

All 1,053 words, exact word timestamps and per-word speaker assignments matched, including a forced portable run and a four-chunk run. This checks agreement with the previous decoder on one device and recording. It does not establish accuracy against human labels or performance on Intel or Android. Nemotron's steps overlap transcription. In both optimized trials transcription finished last, within 30 ms of the combined result.

As a longer check, I ran the full 1,250.35-second episode once per version, optimized first. Across 39 chunks all 3,466 words, timestamps and speaker assignments matched. Decoder time went from 24.02 to 12.50 seconds, transcription from 47.88 to 36.18 seconds and time through speaker labels from 52.23 to 40.03 seconds. The two runs had different start-up and GPU queue timings. Treat the six-minute alternating runs as the better controlled comparison.

#### Decoder projection widths

With speaker separation running, the subgroup projections reduced decoder time by 3.5% on Robot or Not? and 6.3% on Ungeniused. Total elapsed time fell by 0.4% and 3.2% respectively. All 2,772 words, timestamps and speaker assignments matched on the M2.

### Scheduling after the decoder changes

The optimized full episode above spent 21.24 seconds encoding. The speaker worker finished about 5.7 seconds before the transcript. To check whether Nano could use this time, I compared five ways of starting or pausing the speaker model. I kept both models loaded and used the same 360-second recording, tiled encoder, paired decoder and WebGPU speaker model. Each test used a warm-up followed by two runs per schedule in mirrored order. These times exclude model loading, player updates and final speaker assignment.

| Speaker GPU schedule | First words | Encoder | Full text | Both jobs done |
| --- | ---: | ---: | ---: | ---: |
| Parallel | 0.81 s | 7.01 s | 12.66 s | 13.78 s |
| After one Nano chunk | 0.86 s | 6.19 s | 12.57 s | 15.06 s |
| After three chunks | 0.81 s | 6.95 s | 12.75 s | 14.45 s |
| Pause between speaker steps while encoding | 0.83 s | 6.50 s | 12.47 s | 14.66 s |
| Transcript first | 0.80 s | 5.02 s | 8.33 s | 14.63 s |

The CPU was under heavy variable load. Speaker preparation averaged 3.83 to 6.06 seconds across schedules. In the delayed-start trials the worker was still preparing voices when the first or third chunk arrived. The difference in total time for these two variants cannot be attributed to a delay of less than a millisecond.

To isolate GPU contention, the second test reused the exact same speaker embeddings after warm-up. The speaker model could now start immediately. The order was parallel, pause during encoding, transcript first, after one chunk, after three chunks, then the reverse. Pausing used worker messages at encoder boundaries. An in-flight speaker step always finished.

| Speaker GPU schedule | First words | Encoder | Full text | Both jobs done |
| --- | ---: | ---: | ---: | ---: |
| Parallel | 1.41 s | 7.18 s | 12.45 s | 12.45 s |
| After one Nano chunk | 0.67 s | 7.18 s | 12.16 s | 12.16 s |
| After three chunks | 0.74 s | 7.04 s | 11.90 s | 11.90 s |
| Pause between speaker steps while encoding | 1.32 s | 6.79 s | 12.92 s | 12.92 s |
| Transcript first | 0.66 s | 4.27 s | 6.91 s | 12.40 s |

The isolated test shows the cost of overlap when both models are ready at the same time. It overstates how often that happens in the player. Pausing during encoding shifted some contention to the decoder, which took 5.35 seconds versus 4.52 in parallel. No experimental schedule consistently improved completion across both tests. The player keeps parallel as its default and transcript first as the option for earlier text. All 1,053 words, timestamps and word-level speaker assignments matched across both tests. These results cover one M2 and one recording.

### Profiling speaker kernels

On the default WebGPU path, the speaker worker checks for timestamp queries on an adapter without subgroups. It runs a synthetic FP32 comparison during model loading. Dense projections and batched attention qualify independently. Each must produce identical finite output bits with at least one nonzero value and beat the runtime by more than 5% in three of four pairs. The shader must also compile on the inference device and match the runtime’s original source exactly before replacement. The model graph and weights stay the same.

To compare with the stock speaker kernels on the local server, run this in the player console after the Nano checks finish. Keep the other options and the sample fixed. Each invocation creates a new speaker worker.

```js
const rows = []
for (const autoDiarKernels of [false, true, true, false]) {
    const b = await window.__runSample("robot-or-not", {
        autoDiarKernels, diarBackend: "webgpu",
        enableLlm: false, enableChapters: false, enableAds: false,
    })
    const { profile, loadMs, runMs } = b.stages.diarize
    console.log(profile.kernelProbe)
    rows.push({ autoDiarKernels, loadMs, runMs, stepMs: profile.stepMs,
        used: profile.stepKernels.join(", ") || "stock", totalMs: b.totalMs })
}
console.table(rows)
```

`kernelProbe` is absent when the worker skips the check. A late result or a failed check keeps the stock shaders. A completed check records paired GPU milliseconds in stock, candidate order for each kernel. `stepKernels` lists actual substitutions. A short final step may still use scalar attention. The probe time overlaps model loading and should not be added to the total. WebAssembly, transcript-first mode, experimental graphs and retries skip the check.

#### Firefox 157 on Apple M2, 22 December 2026

A 684-frame speaker step took 723 ms with one timestamped compute pass per dispatch. Dense matrix products accounted for 429 ms across 189 dispatches and attention matrix products took 113 ms across 62 dispatches. Expanding four output rows lets the compiler use fixed indices for the accumulators. The [speaker shaders](../web/diar_shaders.js) leave each sum in its original order.

For Robot or Not? (355.37 s), the player ran on fresh pages with cached weights and the same Nano settings, including 64-token readbacks. Each automatic run selected both shaders. The checks took 411 and 412 ms during model loading. All four runs matched by hash on 1,201 timed words, speaker assignments and 126 speaker segments.

| Run order | Speaker model setup | Speaker separation | Transcription | Through numbered labels |
| --- | ---: | ---: | ---: | ---: |
| Original | 7.13 s | 19.04 s | 20.24 s | 29.45 s |
| Automatic | 7.59 s | 15.88 s | 20.03 s | 26.98 s |
| Automatic | 9.10 s | 15.77 s | 18.22 s | 27.09 s |
| Original | 9.24 s | 24.42 s | 28.23 s | 37.48 s |

Speaker separation including feature preparation averaged 21.73 s with the original kernels and 15.83 s with automatic selection. Elapsed time through numbered labels averaged 33.47 and 27.04 s. The stages overlap, and the second original run also had much slower transcription. These two runs per mode provide a local comparison under variable system load.

To isolate inference, I ran both versions on the same embeddings in alternating order, comparing every FP32 logit by bit pattern and advancing the speaker cache from the original logits. The first Robot or Not? prototype won 12 of 14 steps but took 23.02 s versus 19.10 s overall after a 13.53 s stall. With the final shaders, the repeat won all 14 steps (15.32 to 9.88 s). All 569,344 logits matched in each test. On NPC (1,250.35 s) the final shaders won 46 of 46 steps (42.53 to 25.54 s). All 1,991,040 logits matched. These paired times exclude model setup, feature preparation and simultaneous transcription.

### Nemotron WebGPU graph

On the same M2, a full speaker step with 684 input frames issued 1,259 WebGPU dispatches. A trace with one compute pass per dispatch timed the first 1,024 operations. The dense projection shader accounted for roughly 125 of 215 ms in that sample. Larger tiles, subgroup shuffles and a new softmax reduction did not give consistent gains. A fused rotary embedding prototype was faster, but produced small probability changes. It is excluded from the player.

The [FP32 graph rewrite](../web/nemotron_graph.js) keeps the original weights and position calculations. In 31 attention layers it replaces dynamic shape calculations with the known eight heads and 64 channels, retaining the variable frame count. It skips empty slices beyond channel 64 and scales the query by 1/8 before the matrix product. For a 684-frame step this reduces the scaling work per head from 684 × 684 to 684 × 64 elements. Removing unused nodes reduces the serialized graph from 4,545 to 2,034 nodes. These counts include constants and shape operations. They do not count GPU dispatches.

The helper checks the size and SHA-256 digest of the graph prefix of the current FP32 step.onnx export. It uses a private in-memory buffer, leaving the on-disk model cache unchanged. A different graph, missing Web Crypto, or an initialization failure keeps the original model. The WASM path uses the original INT8 model. The player logs the graph used in `stages.diarize.profile.stepGraph`.

#### Comparing the speaker steps

Both sessions ran in one browser on identical inputs. For each step we alternated which ran first, compared every logit, and used the original output to advance the speaker cache. This excludes downloading, setup, feature extraction, cache updates and concurrent Nano work. It includes input upload, runtime overhead and reading back logits. On the 1,250.35-second recording, the optimized graph was faster on 46 of 46 steps. Cumulative time fell from 18.116 to 16.726 seconds (7.7%). All 1,991,040 logits matched. The first input had 380 frames, the next 44 had 684 each, and the final input had 634.

To reproduce the paired comparison on a local sample, run the following in a fresh player console on a device with enough memory for two FP32 sessions. The measurement needs a local server with the model files available.

```js
const { Diarizer } = await import("./diarize.js")
const { decodeTo16kMono } = await import("./audio.js")
const audio = await fetch("/samples/npc-next-portable-console/episode.mp3")
const { pcm } = await decodeTo16kMono(await audio.arrayBuffer())
const rows = []
const a = await Diarizer.load({ optimizeStep: false })
let b
try {
    b = await Diarizer.load({ optimizeStep: true })
    if (b.stepGraph !== "optimized") throw Error("Graph unavailable")
    const run = [a, b].map(m => m.stepSess.run.bind(m.stepSess))
    a.stepSess.run = async input => {
        const first = rows.length % 2
        const ms = [], outputs = []
        for (const i of [first, 1 - first]) {
            const start = performance.now()
            outputs[i] = await run[i](input)
            ms[i] = performance.now() - start
        }
        const [original, optimized] = outputs.map(o => o.logits.data)
        const equal = original.length === optimized.length && original.every((x, i) => x === optimized[i])
        rows.push({ frames: input.embeds.dims[1], original: ms[0], optimized: ms[1], equal })
        outputs[1].logits.dispose()
        return outputs[0]
    }
    await a.diarize(pcm)
    console.table(rows)
} finally {
    await a.dispose()
    await b?.dispose()
}
```

To include the rest of the player use `__runSample` with `optimizeStep` set to false or true. Keep the backend set to `webgpu` with the same encoder and decoder settings. Disable speaker naming, chapters and ads. Compare `totalMs` as well as `stages.diarize.profile.stepMs`. Both models use the GPU, so a faster speaker step by itself does not predict completion time.

The six-minute test used one warm-up, then two four-run blocks in opposite orders (original, optimized, optimized, original and the reverse). The eight runs produced identical probabilities, 1,053 words, timestamps and per-word speaker assignments. The average through labels was 13.85 seconds original and 14.88 optimized. Speaker inference averaged 8.84 and 8.86 seconds. The time to start transcription and the transcription run itself both increased in the optimized runs. Background load varied substantially.

### Fused rotary embedding in Nemotron

A second variant extends the shape and scaling changes above. Each of the 31 attention layers uses two ONNX Runtime `com.microsoft.RotaryEmbedding` operations, one for queries and one for keys. All operations reuse the model's original positions and frequency table. There are 1,280 nodes, including 62 fused rotations. The FP32 weight buffer and cached download stay the same. The earlier rewrite remains available as `optimizeStep: true`. The fused variant uses `optimizeStep: "fused"`.

To compare with the original on a local sample, use the following console snippet. Check the graph and backend in every result since browsers can fall back to the original graph or WASM.

```js
const results = []
for (const optimizeStep of [false, "fused", "fused", false]) {
    const b = await __runSample("robot-or-not", {
        diarBackend: "webgpu", optimizeStep,
        enableLlm: false, enableChapters: false, enableAds: false,
    })
    if (b.error) throw Error(b.error)
    const { asr, diarize } = b.stages
    results.push({
        graph: diarize.profile.stepGraph, backend: diarize.backend,
        retry: diarize.recovery?.status, stepMs: diarize.profile.stepMs,
        asrMs: asr.runMs, playerMs: b.totalMs,
    })
}
console.table(results)
```

#### Speaker agreement

The test used 26 different podcasts. For each episode, slide a 180-second window in ten-second increments and choose the first window with the most speaker changes in the stored baseline transcript. Run both graphs separately on the same mono 16 kHz samples. Alternate the first graph between episodes. Each graph builds its own speaker history from scratch. Compare the eight probabilities every 10 ms, segments at the 0.5 threshold, and word labels and turns after combining each result with the same stored word timestamps. No speaker ID remapping was needed.

On the M2 the fused graph finished speaker inference sooner on all 26 excerpts. Cumulative step time fell from 62.37 to 44.65 seconds (28.4%). The sessions were already loaded. These times include recurrent inference and speaker cache updates, excluding CPU preparation and transcription.

Of 3,744,000 output probabilities, 2,761,565 differed numerically. The mean absolute difference was 8.44 × 10⁻⁹ and the maximum was 6.85 × 10⁻⁶. No value switched sides of the activation threshold. All 1,837 speaker segments, 14,844 word assignments and 838 transcript turns matched exactly. These are agreement checks against the original graph. They do not measure human-annotated diarization error.

The long-form check processed a complete 68-minute episode of Connected independently on both graphs. Every one of 12,606 word labels, 755 transcript turns and 2,021 speaker segments matched. Maximum absolute probability change was 5.72 × 10⁻⁶. The speaker steps took 64.91 seconds original and 58.79 seconds fused, a 9.4% reduction in a single pair of runs. The excerpt from this episode is also in the 26-show set.

For a separate identity check, we took one 4.5-second sample per source from the local listening-review clips and repeated each source four times. Sequences included two, four, six and eight sources with 300 ms of silence between clips. We averaged speaker probabilities over the central four seconds of each clip, then matched anonymous speaker IDs to source IDs one-to-one to maximize correct assignments. Both graphs produced the same predictions in all 80 positions. Both merged the two alternating sources (4/8 correct after matching), and both got 16/16, 24/24 and 32/32 in the other sequences. Repeated clips test source consistency under controlled conditions. They do not establish accuracy on spontaneous conversation.

### Mobile player tabs

Run `PW_CHANNEL=chrome node tests/player-tabs-playwright.cjs 40000` with [Playwright installed](development.md#browser-smoke-test). The test loads the shared player offline with 50 chapters and synthetic timed words. It checks keyboard activation, hidden focus targets, search, scrolling, playback and resizing across the 703 px breakpoint. Omit the word count for a smaller functional test.

Chrome 159 at 390 × 800 px gave the following medians over seven clicks each. Each click starts in a separate animation frame and includes synchronous layout. Paint, audio decoding and device input latency are outside the measurement. The baseline used the same test with the player from `9a9a071`, which fails the final layout retention assertion.

| Action with 40,000 words | Baseline | Retained layout |
| --- | ---: | ---: |
| Open Chapters | 30.7 ms | 3.1 ms |
| Return to Transcript | 191.1 ms | 1.6 ms |
| Jump from a chapter to its word | 196.8 ms | 3.6 ms |

An offline export from `pipeline/build_player.py` with 12,592 words and seven chapters also played and sought local audio in all three engines. In two Chrome runs per version, the median return took 73.9–79.8 ms before and 0.7–0.8 ms after.

The tradeoff is memory while browsing chapters. In three fresh Chrome sessions per version, median renderer RSS after garbage collection went from 254 to 258 MiB on initial display, 184 to 259 MiB with Chapters open and 243 to 260 MiB on return. The browser retained roughly 133,000 layout objects in Chapters, up from 468. Initial player load through layout varied with machine load and showed no consistent penalty. These are desktop browser measurements at a mobile viewport.

WebKit 27.2 and Firefox 159 spent more time opening Chapters with skipped content. Both use the original `display: none` path. Recheck switching costs when those engines implement CSS `interactivity`, which currently distinguishes the optimized path.

#### Memory limit for retaining layout

The player now releases the hidden layout when `navigator.deviceMemory` reports less than 8 GiB. The 75 MiB observed above is about 1% of 8 GiB. This threshold is a heuristic based on approximate total memory. It cannot detect current memory pressure. When the hint is missing, only a fine primary pointer with hover support qualifies, so touch-only devices take the lower-memory path. The player checks once at creation.

In a follow-up Chrome 159 run with touch emulation at 390 × 800 px, the same 40,000 words produced the following results. Each row is one fresh renderer with an overridden memory hint. Emulation changes the policy input without limiting physical RAM.

| Reported memory | RSS reading | RSS browsing chapters | Layout objects browsing chapters |
| --- | ---: | ---: | ---: |
| 4 GiB | 258 MiB | 186 MiB | 468 |
| 8 GiB | 259 MiB | 260 MiB | 133,329 |

The lower-memory path pays the original cost of rebuilding the transcript. Both paths passed playback and chapter seeking in the 12,592-word offline export. Median return times were 137.7 ms at the 4 GiB hint and 0.9 ms at 8 GiB. Narrow desktop Chrome with no memory hint still returned in 2.2 ms and jumped in 4.5 ms at 40,000 words.

#### Long chapter visits

Eligible players now drop the hidden layout after 15 seconds in Chapters. Returning sooner cancels the timer. In the same 40,000-word Chrome test, short visits took 2.2 ms to open, 1.3 ms to return and 2.5 ms to jump. The first return after a real expiry took 163.9 ms, then the next quick return took 1.7 ms.

Each row below is one fresh Chrome 159 run at 390 × 800 with touch emulation and an 8 GiB hint. Chrome DevTools Protocol reported the embedder heap and layout object count after forced garbage collection at each sample.

| Version | Heap after 1.5 s | Heap after 16 s | Layout objects after 16 s |
| --- | ---: | ---: | ---: |
| No expiry (`64feff3`) | 77.72 MiB | 77.44 MiB | 133,329 |
| 15-second expiry | 77.72 MiB | 20.19 MiB | 468 |

Near the deadline (14.3–15.6 s), the largest gap between animation callbacks was 19 ms before and 20 ms after. Chrome recorded no long task or long animation frame in that interval. Slower devices may still drop frames during teardown.

In a separate headless Chrome run, switching to a second tab produced real hidden and visible events 17 seconds apart. Chrome still reported 133,335 layout objects while hidden. After resuming and collecting garbage, it reported 468. The timer requests release without forcing layout in the background. Suspended tabs can defer the timer or rendering until they resume.

## Native pipeline

| Stage | Measured performance |
| --- | --- |
| Cohere 2B Q8_0 on Metal | About 193 seconds for 68 minutes of audio, 21–23× cold and 15–19× sustained |
| Cohere Nano Q4_0 on Metal | 51.3 seconds for the same episode, 76–80× cold and about 56× sustained with two workers |
| Nemotron-3 on Metal | About 140–240× real time and 269 MB peak RAM |
| Nemotron-3 on CPU with Accelerate | About 40–74× real time |
| Three-episode batch | 21.7 minutes of audio in 66.7 seconds, including cold model load, transcription, CPU speaker separation and alignment |

The Metal recognizer used batches of four chunks and a 64×32 matrix multiplication kernel. The 2B model decoded 630–674 tokens per second. Nano decoded 1,150–1,297 tokens per second with 1.23 GB peak RAM. The three-episode batch used the 2B model and kept it loaded throughout.

## Comparing results

- **Transcription.** On one 12,606-word recording, the 2B batch settings of one and four produced identical words and timestamps. Native Nano disagreed with native 2B on 2.17% of words across 26 episodes. Browser Nano differed from native 2B by 3.58% on the 68-minute episode. These comparisons use another model as the reference. They do not measure accuracy against a human transcript.
- **Generated chapters.** Local BGE-small segmentation took about 1.3 seconds per episode. Across 26 episodes totaling 26.05 hours, boundary F1 was 45.3% within 30 seconds and 53.3% within 60 seconds. An earlier five-show evaluation against embedded chapters measured 50.7% F1. Including local LFM3 1.7B titles took about 27.5 seconds for the 68-minute episode and 4 minutes 45 seconds for the full set. To repeat a comparison, use `--blind-chapters` to bypass the normal preference for published chapters.
