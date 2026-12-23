import { bind, measure, winsBenchmark } from "./asr/kernel_benchmark.js";
import { compile, withShaders } from "./asr/ort_shader.js";
import { attention, projection } from "./diar_shaders.js";

// The recurrent step usually sees 684 rows. ORT packs four FP32 values
// per column, but its logical dimensions and dispatch counts use scalars.
function workload(device, pipelines, cols, inner, heads = 1) {
    const rows = 684;
    const x = Math.ceil(cols / 32), y = Math.ceil(rows / 32);
    const n = cols / 4, k = inner / 4;
    const layout = heads === 1 ? [
        1, rows, k, 0, rows * k, k, inner, n, n, 0, 0, 0,
        1, rows, n, 0, rows * n, n, 1,
    ] : [
        1, heads, rows, k, heads * rows * k, rows * k, k, 0,
        1, heads, inner, n, heads * inner * n, inner * n, n, 0,
        heads, rows, n, 0, rows * n, n, 1, heads, heads,
    ];
    const U = GPUBufferUsage;
    const params = device.createBuffer({ size: 128, usage: U.UNIFORM | U.COPY_DST });
    device.queue.writeBuffer(params, 0, new Uint32Array([...layout, rows, cols, inner, x, y, heads, 1]));
    let seed = 42;
    function input(count) {
        const buffer = device.createBuffer({ size: 4 * heads * count, usage: U.STORAGE, mappedAtCreation: true });
        const values = new Float32Array(buffer.getMappedRange());
        for (let i = 0; i < values.length; i++) {
            seed = (Math.imul(seed, 1664525) + 1013904223) | 0;
            values[i] = seed / 2147483648;
        }
        buffer.unmap();
        return buffer;
    }
    const inputs = [input(rows * inner), input(inner * cols)];
    return bind(device, pipelines, inputs, params, 4 * heads * rows * cols, x, y, heads);
}

// The disposable device keeps probe buffers and validation errors out of
// ORT. The worker starts this while it loads the model, never while browsing.
export async function probeSpeakerKernels(adapter) {
    const device = await adapter.requestDevice({ requiredFeatures: ["timestamp-query"] });
    async function check(plan, shapes) {
        device.pushErrorScope("validation");
        const result = await measure(device, plan,
            pipelines => shapes.map(shape => workload(device, pipelines, ...shape)), true, "f32");
        const error = await device.popErrorScope();
        return error ? { status: "invalid" } : result;
    }
    try {
        const dense = await check(projection, [[512, 512], [2048, 512], [512, 2048]]);
        // Two heads exercise batched indexing and both partial tiles while
        // using a quarter of the attention scratch space of all eight heads.
        const heads = await check(attention, [[684, 64, 2], [64, 684, 2]]);
        const won = result => result.status === "measured" && winsBenchmark(result.pairs);
        return { info: adapter.info, dense: won(dense), heads: won(heads), results: { dense, heads } };
    } finally {
        device.destroy();
    }
}

export async function prepareSpeakerKernels(device, choice, used) {
    if (!choice?.info || !device?.adapterInfo || device.features.has("subgroups") ||
        !Object.isExtensible(device) || Object.hasOwn(device, "createShaderModule")) return null;
    for (const key of ["vendor", "architecture", "device", "description"]) {
        if (device.adapterInfo[key] !== choice.info[key]) return null;
    }
    const pending = new Map();
    for (const [name, plan] of [["dense", projection], ["heads", attention]]) {
        if (!choice[name]) continue;
        const module = await compile(device, "Nemotron " + name, plan.shader);
        if (module) pending.set(plan.reference, { name, module });
    }
    // ORT can use a scalar attention kernel for partial steps. Keep looking
    // for the exact vector shader until ORT has compiled it once.
    return run => !pending.size ? run() : withShaders(device, run, ({ label, code }) => {
        if (label !== "MatMul") return;
        const match = pending.get(code);
        if (!match) return;
        pending.delete(code);
        used.push(match.name);
        return match.module;
    });
}
