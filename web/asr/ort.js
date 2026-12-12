// Adapted for Podcast Transcriber from rjwittams/earshot (Apache-2.0). See LICENSE.
// Shared by the page and workers, including Transformers.js. Resolve from this
// module so both the local root and the hosted subdirectory work.
import { env } from "../runtime/ort-1.31.1/ort.webgpu.min.mjs";
export * from "../runtime/ort-1.31.1/ort.webgpu.min.mjs";
const base = new URL("../runtime/ort-1.31.1/ort-wasm-simd-threaded.asyncify", import.meta.url);
env.wasm.wasmPaths = { mjs: base.href + ".mjs", wasm: base.href + ".wasm.gz" };
