// Workers resolve these imports from this file, including on subdirectory mounts.
export async function loadTransformers() {
    const transformers = await import("./runtime/transformers-4.3.2/transformers.web.min.js");
    const { env } = transformers;
    env.useWasmCache = false; // The browser HTTP cache handles our versioned runtime.
    env.allowLocalModels = false;
    env.useBrowserCache = true;
    return transformers;
}

export async function loadWebLLM(modelId) {
    const { loadWebLLMModule } = await import("./webllm.js");
    const { CreateMLCEngine, prebuiltAppConfig } = await loadWebLLMModule(modelId);
    const model = prebuiltAppConfig.model_list.find(entry => entry.model_id === modelId);
    if (!model) throw new Error("Unknown WebLLM model: " + modelId);
    // Keep the weights on Hugging Face and serve the matching GPU code locally.
    const library = new URL(model.model_lib).pathname.split("/").pop();
    const model_lib = new URL("./runtime/web-llm-0.2.89/" + library, import.meta.url).href;
    return {
        CreateMLCEngine,
        appConfig: { ...prebuiltAppConfig, model_list: [{ ...model, model_lib }] },
    };
}
