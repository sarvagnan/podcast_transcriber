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
