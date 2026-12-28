# How Desert Ant Labs speeds up transcription

**The first technique worth borrowing is scheduling work across different processors.** On our M2, moving speaker separation to the CPU while Cohere Nano used Metal cut time for the two jobs by 12% on a five-minute clip. The default 2B model showed no such benefit. Keep the choice model-specific. These are tests of our own code, not a local benchmark of Desert Ant.

## What Voz actually does

- **Start with a fast speech architecture.** [Voz v0.7.0](https://huggingface.co/desert-ant-labs/voz#how-it-works) converts and compresses [NVIDIA Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) without retraining. A token-and-duration transducer [predicts how many audio frames to advance](https://arxiv.org/abs/2304.06795) along with the token. On the [Ant CPU path](https://github.com/Desert-Ant-Labs/desert-ant-core/blob/3c2a6e4db114d44c1ca7becb9902ec36341b9d1e/Sources/AntKernels/Conformer/ConformerModel.swift#L98-L147), a blank can reuse the previous prediction state. Only the part combining it with the new audio has to run. Cohere's autoregressive decoder cannot directly use that shortcut.
- **Keep different parts of the chip busy.** [Voz cuts at pauses near 15 seconds and joins overlapping words](https://desertant.com/models/voz/). On Apple, [Core ML can keep four independent encoder requests in flight](https://github.com/Desert-Ant-Labs/desert-ant-core/blob/3c2a6e4db114d44c1ca7becb9902ec36341b9d1e/Sources/Voz/Engine%2BCoreML.swift#L65-L90) on the Neural Engine while a [dedicated CPU worker](https://github.com/Desert-Ant-Labs/desert-ant-core/blob/3c2a6e4db114d44c1ca7becb9902ec36341b9d1e/Sources/Voz/DecodeWorker.swift) decodes earlier windows. That leaves the GPU available. Desert Ant's [before-and-after test](https://desertant.com/blog/voz-clear-faster-on-mac/) of the combined scheduling changes went from 221× to 640× real time on M3 Ultra, 357× to 457× on M5 and 223× to 228× on M1. Its source notes that one encoder request already fills a single Neural Engine on the chips it tested.
- **Keep each batch full.** A decoder call can advance several independent windows at once. As one finishes, [Voz gives its slot to the next ready window](https://github.com/Desert-Ant-Labs/desert-ant-core/blob/3c2a6e4db114d44c1ca7becb9902ec36341b9d1e/Sources/Voz/Pipeline.swift#L542-L614). When work runs low, [smaller decoder variants](https://github.com/Desert-Ant-Labs/desert-ant-core/blob/3c2a6e4db114d44c1ca7becb9902ec36341b9d1e/Sources/Voz/Engine%2BCoreML.swift#L205-L231) handle the remaining slots.
- **Reduce data movement and measure the device.** [Ant Kernels](https://desertant.com/blog/ant-kernels/) packs weights for each operation and fuses steps to avoid writing intermediate results to main memory. In browsers, [Voz times one encoder window on WebGPU and WebAssembly](https://huggingface.co/desert-ant-labs/voz#javascript) and chooses the faster path. Its reported 8.8× Safari advantage compared WebGPU with ONNX Runtime Web on CPU after the latter's GPU path failed. Our [custom WebGPU decoder](../web/asr/gpu_decoder.js) already keeps token selection on the GPU and overlaps two batches of eight steps.

### Reading the numbers

[Desert Ant reports](https://huggingface.co/desert-ant-labs/voz#performance) 0.83 seconds for ten minutes on an iPhone 18 Pro, median of nine runs across three launches with the model open. That covers speech recognition. The [399 MB download and first Core ML preparation](https://desertant.com/models/voz/) are separate, as are speaker labels, names and chapters. Voz timestamps use 80 ms frames and estimated ends. Our native 10 ms resolution also describes granularity, not accuracy. Check word boundaries and short interjections by ear. [Align](https://huggingface.co/desert-ant-labs/align#accuracy) is a separate refinement pass whose hand-marked English test used Whisper input.

## What transferred on this Mac

On 21 December 2026, I ran the native binaries from the original optimization checkout (base revision `f6ca9ef`) on the same 300-second ATP 720 excerpt, 16 kHz mono, Apple M2. Each trial started a fresh Metal recognizer and Nemotron process concurrently with locally cached weights. Wall time includes process startup, model loading and writing both outputs, ending when both exited. It excludes audio preparation, joining, retries, naming and chapters.

| Metal recognizer | Nemotron on Metal | Nemotron on CPU | Interpretation |
| --- | --- | --- | --- |
| Nano Q4, four trials per setting | 5.09 s median | 4.46 s median | CPU saved 0.63 s, or 12.4% |
| 2B Q8, two trials per setting | 15.79 s median | 18.65 s median | Startup varied. Recognition itself took 13.5–13.6 s in both configurations. |

Nano ran in Metal/CPU/CPU/Metal order twice. Times in seconds were 5.96, 4.46, 4.47, 5.10, 5.09, 4.45, 4.46, 5.09. The 2B order was CPU/Metal/Metal/CPU with 20.16, 15.40, 16.19, 17.14 seconds. On Nano the CPU took longer to separate speakers but let recognition finish sooner. The first 2B run spent about 6.7 seconds outside recognition, so the two-run medians are weak evidence for choosing a default.

**Output check.** Within each model, all transcripts and word times matched. The [stall detector](../pipeline/speaker_recovery.py) flagged two of six Metal speaker runs, after 136 seconds with Nano and 272 seconds with 2B, and none of six CPU runs. [Confidence-smoothed word labels](../pipeline/combine.py) agreed across all healthy runs within each model. This single clip cannot establish a failure rate or accuracy against human labels.

To repeat, run the following pair concurrently for each setting. Use a fresh output prefix per trial, switch between `diarize_c/diarize` (CPU) and `diarize_c/diarize_metal`, and set the model directory and quantization together. Supply the path to Nemotron's model.safetensors as WEIGHTS. Time from the first launch through both waits.

```sh
COHERE_QUANT="$QUANT" vendor/cohere-asr.c/cohere_asr_metal -d "$MODEL_DIR" \
  -i "$WAV" --language en --chunk-batch 4 --timestamps --silent > "$OUT.asr.json" &
asr_pid=$!
"$DIARIZER" "$WEIGHTS" "$WAV" "$OUT.json" --probs-npy "${OUT}_probs.npy" &
diar_pid=$!
wait "$asr_pid"
wait "$diar_pid"
```

### How much could better batching save?

Our [Metal decoder](../vendor/cohere-asr.c/cohere_asr.c#L442-L506) advances a fixed group until its longest chunk finishes. In a temporary profiling build I logged the number of tokens per chunk before word alignment. On a 45.9-minute AppStories recording, Nano Q4 emitted 10,752 tokens across 85 chunks. Summing the longest token count in each group of four gave 3,060 rounds. Simulating immediate refill by assigning each next chunk to the earliest free slot gave 2,759 rounds, **9.8% fewer**. This assumes every chunk is ready and ignores refill overhead. Decoding took 8.13 of 32.65 seconds. Even proportional scaling would save only about 0.8 seconds overall. Cohere would also need independent cache positions per slot. Prioritize encoder work.

## Proposals at the time of the experiment

1. **Today, with Nano.** Use `--diarize-backend cpu` in the [single-episode CLI](../pipeline/run.py) on this Mac. The [batch runner](../pipeline/batch.py#L672-L680) already does this with concurrent Metal recognition. Repeat on full episodes and include speaker retries before changing defaults.
2. **Native speed.** Compare Voz through Swift or an independent Core ML Parakeet implementation with Nano and 2B, keeping Metal Nemotron fixed. Our [Parakeet backend](../pipeline/transcribe.py#L252-L280) uses MLX and does not test the Neural Engine path. Measure first use, warm runs and sustained full episodes. Check speaker changes, names, word errors and click-to-play timing on human-reviewed excerpts.
3. **Browser speed.** First try preparing the next chunk's log-mel features in a worker during GPU decoding. [Our loop](../web/asr/asr.js#L319-L350) currently starts each chunk after the previous transcription. Then benchmark [speaker backend selection](../web/diarize.js#L194-L201) while recognition is active. Include probe and download costs. [Historical M2 results](benchmarks.md) already favor WebGPU heavily for Nemotron, so avoid loading both sets of weights by default.

## Other models and reuse

[Who](https://huggingface.co/desert-ant-labs/who) uses 32 MB of 8-bit weights and matches voices across five-minute sections. It supports four speakers per section and struggles with overlapping voices. [Title](https://huggingface.co/desert-ant-labs/title) is a Granite 350M model fine-tuned for transcript clips. For chapters, measure whether a separate download beats reusing the [already loaded naming model](architecture.md). Desert Ant's [LLM comparisons](https://desertant.com/press/) also use low-bit weights and speculative decoding, where a draft proposes tokens for verification. Some baselines run without drafting. Memory-mapped weights still count toward total memory.

The [Desert Ant license](https://license.desertant.com/latest) allows local benchmarking without a key. Production requires a key or offline license. Their packaged weights and compiled kernels are restricted to their tooling. For an independent implementation, use [NVIDIA's upstream Parakeet weights](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) under CC BY 4.0 and write our own scheduling code.
