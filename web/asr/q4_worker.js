import { bind, measure } from "./kernel_benchmark.js";
import { q4Plan } from "./q4.js";

// Deterministic inputs with finite FP16 values or packed Q4 nibbles.
function inputsFor(device) {
    const U = GPUBufferUsage;
    let seed = 42;
    return function input(bytes, halfBase) {
        const buffer = device.createBuffer({ size: bytes, usage: U.STORAGE, mappedAtCreation: true });
        const data = new Uint16Array(buffer.getMappedRange());
        for (let i = 0; i < data.length; i++) {
            seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
            // Finite FP16 activations and scales, arbitrary packed Q4 nibbles.
            const bits = seed >>> 16;
            data[i] = halfBase ? halfBase | (bits & 0x83ff) : bits;
        }
        buffer.unmap();
        return buffer;
    };
}

// Use the same packed weights, zero points, strides and dispatch geometry as
// the three most frequent Nano projections. Include partially filled tiles.
function workload(device, pipelines, rows, cols, k) {
    const U = GPUBufferUsage;
    const size = rows * cols * 2;
    const blocks = k / 32;
    const input = inputsFor(device);
    const inputs = [
        input(rows * k * 2, 0x3400), input(cols * blocks * 16),
        input(cols * blocks * 2, 0x1800), input(cols * blocks / 2),
    ];
    const params = device.createBuffer({ size: 48, usage: U.UNIFORM | U.COPY_DST });
    const x = cols / 128, y = Math.ceil(rows / 32);
    device.queue.writeBuffer(params, 0, new Uint32Array([1, rows, cols, k / 4, blocks, blocks, blocks, x, y, 0]));
    return bind(device, pipelines, inputs, params, size, x, y);
}

// Eight attention heads. Test both Q × Kᵀ and probabilities × V,
// including a partial tile on the row, column and reduction axes.
function attentionWorkload(device, pipelines, rows, cols, k) {
    const U = GPUBufferUsage;
    const input = inputsFor(device);
    const heads = 8;
    const inputs = [input(2 * heads * rows * k, 0x3000), input(2 * heads * k * cols, 0x3000)];
    const params = device.createBuffer({ size: 128, usage: U.UNIFORM | U.COPY_DST });
    const x = Math.ceil(cols / 32), y = Math.ceil(rows / 32);
    device.queue.writeBuffer(params, 0, new Uint32Array([
        1, heads, rows, k, heads * rows * k, rows * k, k, 0,
        1, heads, k, cols, heads * k * cols, k * cols, cols, 0,
        heads, rows, cols, 0, rows * cols, cols, 1, heads,
        heads, rows, cols, k, x, y, heads, 1,
    ]));
    return bind(device, pipelines, inputs, params, 2 * heads * rows * cols, x, y, heads);
}

function measureNano(device, plan, attention = false) {
    const workloads = pipelines => attention ? [
        attentionWorkload(device, pipelines, 375, 375, 96),
        attentionWorkload(device, pipelines, 375, 96, 375),
    ] : [
        workload(device, pipelines, 385, 2304, 768),
        workload(device, pipelines, 410, 768, 2304),
        workload(device, pipelines, 397, 768, 768),
    ];
    return measure(device, plan, workloads, attention || plan.kernel === "unrolled-q4");
}

async function benchmark(key) {
    const adapter = await navigator.gpu.requestAdapter();
    const plan = q4Plan(adapter);
    if (!plan || key !== plan.key) return { status: "unsupported" };
    const feature = plan.kernel === "unrolled-q4" ? "timestamp-query" : "subgroups";
    const device = await adapter.requestDevice({ requiredFeatures: ["shader-f16", feature] });
    try {
        device.pushErrorScope("validation");
        const result = await measureNano(device, plan);
        if (await device.popErrorScope()) return { status: "unavailable" };
        if (result.status !== "measured" || !plan.attention) return result;

        // Keep the verified Q4 result if the optional second check times out.
        self.postMessage({ ...result, pending: true });
        device.pushErrorScope("validation");
        const extra = await measureNano(device, plan.attention, true);
        const error = await device.popErrorScope();
        if (!error && extra.status === "measured")
            result.attentionPairs = extra.pairs;
        return result;
    } finally {
        device.destroy();
    }
}

self.onmessage = async ({ data }) => {
    try { self.postMessage(await benchmark(data)); }
    catch { self.postMessage({ status: "unavailable" }); }
};
