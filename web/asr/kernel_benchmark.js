// Require a clear win in at least three of four paired runs. A single
// scheduling hiccup or a tie shouldn't displace the runtime's shader.
export function winsBenchmark(pairs) {
    const wins = pairs.filter(([stock, trial]) => trial > 0 && trial < stock * 0.95);
    return wins.length >= 3;
}

// A queue completion can take ~100 ms in Firefox even for an empty pass.
// Time all eight passes on the GPU and pay for one readback.
async function timestampPairs(device, dispatch) {
    const queries = device.createQuerySet({ type: "timestamp", count: 16 });
    const size = queries.count * 8;
    const results = device.createBuffer({ size, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    const read = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = device.createCommandEncoder();
    for (let round = 0; round < 4; round++) {
        for (const index of round % 2 ? [1, 0] : [0, 1]) {
            // Store stock first even when the candidate ran first.
            const offset = round * 4 + index * 2;
            dispatch(encoder, index, {
                querySet: queries, beginningOfPassWriteIndex: offset, endOfPassWriteIndex: offset + 1,
            });
        }
    }
    encoder.resolveQuerySet(queries, 0, queries.count, results, 0);
    encoder.copyBufferToBuffer(results, 0, read, 0, size);
    device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const stamps = new BigUint64Array(read.getMappedRange());
    const ms = i => Number(stamps[i + 1] - stamps[i]) / 1e6;
    const pairs = Array.from({ length: 4 }, (_, i) => [ms(i * 4), ms(i * 4 + 2)]);
    read.destroy();
    if (pairs.some(pair => pair.some(time => time <= 0))) return { status: "unavailable" };
    return { status: "measured", pairs };
}

export function bind(device, pipelines, inputs, params, size, x, y, z = 1) {
    const U = GPUBufferUsage;
    const outputs = pipelines.map(() => device.createBuffer({ size, usage: U.STORAGE | U.COPY_SRC }));
    const groups = pipelines.map((pipeline, i) => device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [...inputs, outputs[i], params].map((buffer, binding) => ({ binding, resource: { buffer } })),
    }));
    return { groups, outputs, size, x, y, z };
}

// Compare raw bits (including signed zero) and reject invalid or empty results.
export function outputsMatch(buffer, precision) {
    const half = precision === "f16";
    const values = half ? new Uint16Array(buffer) : new Uint32Array(buffer);
    const exponent = half ? 0x7c00 : 0x7f800000;
    const magnitude = half ? 0x7fff : 0x7fffffff;
    const count = values.length / 2;
    let nonzero = false;
    for (let i = 0; i < count; i++) {
        if (values[i] !== values[i + count] || (values[i] & exponent) === exponent) return false;
        if (values[i] & magnitude) nonzero = true;
    }
    return nonzero;
}

export async function measure(device, plan, workloads, timestamps, precision = "f16") {
    const pipelines = await Promise.all([plan.reference, plan.shader].map(code =>
        device.createComputePipelineAsync({
            layout: "auto", compute: { module: device.createShaderModule({ code }), entryPoint: "main" },
        })));
    const jobs = workloads(pipelines);
    function dispatch(encoder, index, timestampWrites) {
        const pass = encoder.beginComputePass({ timestampWrites });
        pass.setPipeline(pipelines[index]);
        for (const job of jobs) {
            pass.setBindGroup(0, job.groups[index]);
            pass.dispatchWorkgroups(job.x, job.y, job.z);
        }
        pass.end();
    }

    // Warm both pipelines. Read every output once, outside the timed passes.
    const warm = device.createCommandEncoder();
    dispatch(warm, 0);
    dispatch(warm, 1);
    const reads = jobs.map(({ size, outputs }) => {
        const read = device.createBuffer({ size: size * 2, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        outputs.forEach((buffer, i) => warm.copyBufferToBuffer(buffer, 0, read, i * size, size));
        return read;
    });
    device.queue.submit([warm.finish()]);
    await Promise.all(reads.map(read => read.mapAsync(GPUMapMode.READ)));
    for (const read of reads) {
        if (!outputsMatch(read.getMappedRange(), precision)) return { status: "mismatch" };
        read.destroy();
    }

    if (timestamps) return timestampPairs(device, dispatch);

    const pairs = [];
    for (let round = 0; round < 4; round++) {
        const pair = [];
        for (const index of round % 2 ? [1, 0] : [0, 1]) {
            const encoder = device.createCommandEncoder();
            dispatch(encoder, index);
            dispatch(encoder, index);
            const command = encoder.finish();
            const start = performance.now();
            device.queue.submit([command]);
            await device.queue.onSubmittedWorkDone();
            pair[index] = performance.now() - start;
        }
        pairs.push(pair);
    }
    return { status: "measured", pairs };
}
