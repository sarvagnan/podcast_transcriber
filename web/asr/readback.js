export const DEFAULT_BATCH = 8;
export const SLOW_BATCH = 64;
// The slow path we measured takes about 100 ms per read. Leave ample
// room for scheduling noise on browsers with normally fast readbacks.
const SLOW_READ_MS = 50;
const TIMEOUT_MS = 1000;

// Use the same copy + map sequence as the decoder, with no model files
// or optional GPU features. Discard the warm-up and tolerate one outlier.
async function measure(device) {
    const src = device.createBuffer({ size: 4, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    const dst = device.createBuffer({ size: 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const samples = [];
    for (let i = 1; i <= 4; i++) {
        device.queue.writeBuffer(src, 0, Uint32Array.of(i));
        const encoder = device.createCommandEncoder();
        encoder.copyBufferToBuffer(src, 0, dst, 0, 4);
        const command = encoder.finish();
        const start = performance.now();
        device.queue.submit([command]);
        await dst.mapAsync(GPUMapMode.READ);
        const elapsed = performance.now() - start;
        const value = new Uint32Array(dst.getMappedRange())[0];
        dst.unmap();
        if (value !== i) return { status: "mismatch", batch: DEFAULT_BATCH };
        if (i > 1) samples.push(elapsed);
    }
    const medianMs = samples.sort((a, b) => a - b)[1];
    return { status: "measured", medianMs, batch: medianMs >= SLOW_READ_MS ? SLOW_BATCH : DEFAULT_BATCH };
}

export async function benchmarkReadback(adapter) {
    const timeout = { status: "timeout", batch: DEFAULT_BATCH };
    const start = performance.now();
    let timer, device;
    const deadline = new Promise(resolve => { timer = setTimeout(() => resolve(timeout), TIMEOUT_MS); });
    try {
        const pending = adapter.requestDevice();
        const ready = await Promise.race([pending, deadline]);
        if (ready === timeout) {
            pending.then(late => late.destroy(), () => {});
            return timeout;
        }
        device = ready;
        const result = await Promise.race([measure(device), deadline]);
        return performance.now() - start >= TIMEOUT_MS ? timeout : result;
    } catch {
        return { status: "unavailable", batch: DEFAULT_BATCH };
    } finally {
        clearTimeout(timer);
        device?.destroy();
    }
}
