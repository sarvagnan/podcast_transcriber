# Performance measurements

These development runs used a Mac with an Apple M2 and 24 GiB of memory. For one **68-minute episode**, the browser took about **3 minutes 5 seconds** through speaker naming. This measurement ends before chapter titles and ad verification. Hardware, model downloads, storage pressure and sustained load all affect elapsed time.

A speed of 20× real time means processing one hour of audio in three minutes. Speech recognition and speaker separation overlap, so adding the individual times would overstate the total.

## Browser

| Stage | Measured performance |
| --- | --- |
| Cohere Nano Q4 with WebGPU alignment | 94 seconds for 68 minutes of audio, about 43× real time |
| Nemotron-3 FP32 on WebGPU | 50 seconds for the same episode, about 82× real time |
| Nemotron-3 INT8 on WebAssembly | About 10–14× real time |
| Qwen3 1.7B via WebLLM | About 19–20 tokens per second and 1.5–2 seconds to load from a warm cache |

The browser run reached a peak JavaScript heap size of 554 MB and fell to 370 MB after worker termination. Those figures exclude memory outside the JavaScript heap. Naming, chapter titles and ad checks shared one model load. Chapter segmentation used Xenova BGE-small Q8 in a WebAssembly worker.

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
