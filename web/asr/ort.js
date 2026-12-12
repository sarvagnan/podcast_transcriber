// Adapted for Podcast Transcriber from rjwittams/earshot (Apache-2.0). See LICENSE.
// ONNX Runtime Web, from the CDN. Imported by URL rather than through the page's import map, so the model worker
// (which has no import map) loads the same build. Its types are onnxruntime-common's (tsconfig "paths").
import { env } from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs";
env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
export * from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs";
