# Third-party components

The [project MIT license](../LICENSE) covers the original code in this repository. Retain the following notices when redistributing bundled components.

| Component | Source and terms |
| --- | --- |
| Native speech recognizer | [antirez/cohere-asr.c](https://github.com/antirez/cohere-asr.c), [MIT](../vendor/cohere-asr.c/LICENSE). Local changes include batched chunk decoding and Metal optimizations. |
| Browser speech recognition and alignment | Adapted from [rjwittams/earshot](https://github.com/rjwittams/earshot), [Apache 2.0](../web/asr/LICENSE). Includes browser integration and worker coordination changes. |
| Inter | [Inter Project](https://github.com/rsms/inter), [SIL Open Font License](../web/assets/fonts/inter-LICENSE.txt) |
| Space Grotesk | [Space Grotesk Project](https://github.com/floriankarsten/space-grotesk), [SIL Open Font License](../web/assets/fonts/space-grotesk-LICENSE.txt) |
| ONNX Runtime Web 1.31.1 | [MIT](../web/runtime/ort-1.31.1/LICENSE.txt) and [third-party notices](../web/runtime/ort-1.31.1/ThirdPartyNotices.txt) |
| Transformers.js 4.3.2 | [Apache 2.0](../web/runtime/transformers-4.3.2/LICENSE.txt). The web build imports the bundled ONNX Runtime. |
| WebLLM 0.2.89 | [Apache 2.0](../web/runtime/web-llm-0.2.89/LICENSE.txt) with the matching [Qwen WebAssembly library](https://github.com/mlc-ai/binary-mlc-llm-libs/tree/main/web-llm-models/v0_2_87/base). |

## Models and runtimes

The browser includes tokenizer data and mel filters under `web/assets/`. The large model weights are downloaded separately. Check the corresponding model cards and runtime licenses for your use case.

- Speech recognition uses [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0), [Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) and the [browser ONNX conversion](https://huggingface.co/rjwittams/cohere-transcribe-2-nano-onnx-q4).
- Speaker separation uses [NVIDIA Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) and [ONNX graphs](https://huggingface.co/NealCaren/Nemotron-3-Diarization-ONNX).
- Chapter detection uses [BAAI BGE small](https://huggingface.co/BAAI/bge-small-en-v1.5) and [Xenova's browser conversion](https://huggingface.co/Xenova/bge-small-en-v1.5).
- Browser language models include [Qwen3](https://huggingface.co/Qwen/Qwen3-1.7B) and [LFM3](https://huggingface.co/onnx-community/LFM3-1.7B-ONNX). Runtime dependencies include [WebLLM](https://github.com/mlc-ai/web-llm), [Transformers.js](https://github.com/huggingface/transformers.js) and [ONNX Runtime Web](https://github.com/microsoft/onnxruntime).

On adapters with nine storage buffers per shader stage, the Qwen3 1.7B worker uses the bundled WebLLM 0.2.89 module. The [compatibility loader](../web/webllm.js) checks the SHA-384 integrity value, requests nine buffers, and groups direct WebGPU weight transfers by shard. The attention shaders for a single sequence read the two query boundaries from an eight-byte uniform. The browser still enforces its device limits. Recheck the upstream request, query layout, upload lifetime and model outputs before updating the pinned version.

Podcast audio, artwork and feed text belong to their respective owners. Review permissions before sharing recordings or generated transcripts.
