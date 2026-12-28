export async function compile(device, label, code) {
    // Compile before handing anything to ORT. A rejected pipeline must not
    // poison the runtime's cache or prevent the stock encoder from loading.
    let module;
    try {
        let error;
        device.pushErrorScope("validation");
        try {
            module = device.createShaderModule({ label, code });
        } finally {
            error = await device.popErrorScope();
        }
        if (error) return null;
        await device.createComputePipelineAsync({
            layout: "auto", compute: { module, entryPoint: "main" },
        });
    } catch {
        return null;
    }
    return module;
}

// ORT caches pipelines on first use. Only intercept compilation on this
// device during a serialized session run, never on the WebGPU prototype.
export async function withShaders(device, run, lookup) {
    const original = device.createShaderModule;
    function create(descriptor) {
        const replacement = lookup(descriptor);
        if (replacement) return replacement;
        return original.call(device, descriptor);
    }
    if (Object.hasOwn(device, "createShaderModule") ||
        !Reflect.defineProperty(device, "createShaderModule", { value: create, configurable: true })) {
        return run();
    }
    try {
        return await run();
    } finally {
        if (device.createShaderModule === create) delete device.createShaderModule;
    }
}
