import { compile, withShaders } from "./ort_shader.js";
import { attention } from "./attention.js";
import { ortShader, portableShader, unrolledShader } from "./q4_reference.js";

// Choose the reference ORT emits for this GPU. The portable benchmark
// needs timestamps only on its own device, never on the inference device.
export function q4Plan(gpu) {
    const info = gpu?.info ?? gpu?.adapterInfo;
    if (!info || !gpu.features.has("shader-f16")) return null;
    if (gpu.features.has("subgroups")) {
        if ((info.subgroupMaxSize ?? 32) < 32) return null;
        return planFor(info, "tiled-q4", ortShader, tiledShader);
    }
    if (gpu.info && !gpu.features.has("timestamp-query")) return null;
    return planFor(info, "unrolled-q4", portableShader, unrolledShader, attention);
}

// Invalidate both winning and losing results after shader, browser, or
// adapter changes. Keep just one local entry, without storing GPU names.
function planFor(info, kernel, reference, shader, extra) {
    const id = [info.vendor, info.architecture, info.device, info.description,
        info.subgroupMinSize, info.subgroupMaxSize, navigator.userAgent];
    const source = JSON.stringify(id) + reference + shader + (extra ? extra.reference + extra.shader : "");
    let hash = 2166136261;
    for (let i = 0; i < source.length; i++)
        hash = Math.imul(hash ^ source.charCodeAt(i), 16777619);
    return { kernel, reference, shader, attention: extra, key: "v1-" + (hash >>> 0).toString(16) };
}

// ORT generates and caches its pipelines on first use. It has no public
// per-op shader hook. Limit overrides to serialized encoder calls on
// this device. Never change the WebGPU prototype.
export async function prepareQ4(device, choice) {
    const plan = q4Plan(device);
    if (!plan || !choice ||
        choice.key !== plan.key ||
        !Object.isExtensible(device) || Object.hasOwn(device, "createShaderModule")) return null;

    let q4 = choice.kernel === plan.kernel
        ? await compile(device, `Nano ${plan.kernel}`, plan.shader) : null;
    let matmul = plan.attention && choice.attention === true
        ? await compile(device, "Nano attention", plan.attention.shader) : null;
    if (!q4 && !matmul) return null;

    return async function runEncoder(run, onUse, onAttention) {
        if (!q4 && !matmul) return run();
        let usedAttention = false;
        function lookup(descriptor) {
            if (q4 && descriptor.label === "MatMulNBitsWideTile" && descriptor.code === plan.reference) {
                onUse(plan.kernel);
                return q4;
            }
            if (matmul && descriptor.label === "MatMul" && descriptor.code === plan.attention.reference) {
                usedAttention = true;
                onAttention();
                return matmul;
            }
        }
        try {
            return await withShaders(device, run, lookup);
        } finally {
            // Q4 compiles on the first chunk. Depending on the frame count,
            // ORT can use a vectorized MatMul for several chunks before
            // compiling its first scalar attention pipeline.
            q4 = null;
            if (usedAttention) matmul = null;
        }
    };
}

export const tiledShader = /* wgsl */ `
enable f16;

struct Params {
    batches: u32,
    rows: u32,
    cols: u32,
    activationStride: u32,
    weightStride: u32,
    blocks: u32,
    zeroStride: u32,
    colTiles: u32,
    rowTiles: u32,
    weightIndex: u32,
}
@group(0) @binding(0) var<storage, read> activations: array<vec4h>;
@group(0) @binding(1) var<storage, read> weights: array<vec4u>;
@group(0) @binding(2) var<storage, read> scales: array<f16>;
@group(0) @binding(3) var<storage, read> zeros: array<u32>;
@group(0) @binding(4) var<storage, read_write> result: array<f16>;
@group(0) @binding(5) var<uniform> p: Params;

// Each column of a mat2x4h holds four consecutive values along K.
// The entire 32 x 128 output tile shares these 10 KiB of inputs.
var<workgroup> a: array<array<mat2x4h, 32>, 4>;
var<workgroup> b: array<array<mat2x4h, 128>, 4>;

fn expand(word: u32, zero: f16, scale: f16) -> mat2x4h {
    let lo = vec4h(unpack4xU8(word & 0x0f0f0f0fu));
    let hi = vec4h(unpack4xU8((word >> 4u) & 0x0f0f0f0fu));
    let x = vec4h(lo.x, hi.x, lo.y, hi.y);
    let y = vec4h(lo.z, hi.z, lo.w, hi.w);
    return mat2x4h((x - zero) * scale, (y - zero) * scale);
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(num_workgroups) grid: vec3u,
        @builtin(local_invocation_index) id: u32) {
    let tile = (wg.z * grid.y + wg.y) * grid.x + wg.x;
    let batch = tile / (p.colTiles * p.rowTiles);
    let row = (tile / p.colTiles % p.rowTiles) * 32u;
    let col = (tile % p.colTiles) * 128u;

    // Each thread loads eight activations and one 32-weight Q4 block.
    // The last tile replicates a valid row in unused slots to keep all
    // threads participating in the barriers.
    let r = batch * p.rows + min(row + id / 4u, p.rows - 1u);
    let c = min(col + id, p.cols - 1u);
    let base = r * p.activationStride + id % 4u * 2u;
    let localRow = id / 32u;
    let localCol = id % 32u;
    var acc: array<f16, 32>;
    for (var k = 0u; k < p.blocks; k++) {
        let pos = base + 8u * k;
        a[id % 4u][id / 4u] = mat2x4h(activations[pos], activations[pos + 1u]);
        let packed = weights[c * p.weightStride + k];
        let scale = scales[c * p.blocks + k];
        let z = c * p.zeroStride + k;
        let zero = f16((zeros[z / 8u] >> (z % 8u * 4u)) & 15u);
        for (var j = 0u; j < 4u; j++) {
            b[j][id] = expand(packed[j], zero, scale);
        }
        workgroupBarrier();

        // Each thread owns 8 rows x 4 columns. Preserve the pair of
        // half-precision dot products and the original accumulation order.
        for (var j = 0u; j < 4u; j++) {
            let b0 = b[j][localCol];
            let b1 = b[j][localCol + 32u];
            let b2 = b[j][localCol + 64u];
            let b3 = b[j][localCol + 96u];
            for (var y = 0u; y < 8u; y++) {
                let av = a[j][localRow + y * 4u];
                acc[y * 4u] += dot(av[0], b0[0]) + dot(av[1], b0[1]);
                acc[y * 4u + 1u] += dot(av[0], b1[0]) + dot(av[1], b1[1]);
                acc[y * 4u + 2u] += dot(av[0], b2[0]) + dot(av[1], b2[1]);
                acc[y * 4u + 3u] += dot(av[0], b3[0]) + dot(av[1], b3[1]);
            }
        }
        workgroupBarrier();
    }
    for (var y = 0u; y < 8u; y++) {
        for (var x = 0u; x < 4u; x++) {
            let m = row + localRow + y * 4u;
            let n = col + localCol + x * 32u;
            if (batch < p.batches && m < p.rows && n < p.cols) {
                result[(batch * p.rows + m) * p.cols + n] = acc[y * 4u + x];
            }
        }
    }
}
`;
