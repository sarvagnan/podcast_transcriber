// Pure JS prompt token-budget helpers used by both the main thread and llm_worker.js.
// Kept free of WASM/top-level-await imports so module Web Workers bind self.onmessage synchronously.

// The default Qwen WebLLM configuration has a 4096-token window. Count
// the actual model tokens and leave room for chat formatting and the JSON.
export const SPEAKER_OUTPUT_TOKENS = 768;

export async function fittingPrompts(engine, system, prompts) {
    const limit = 4096 - SPEAKER_OUTPUT_TOKENS - 128;
    const choices = [];
    for (const prompt of prompts) {
        const text = system + "\n" + prompt;
        const size = typeof engine.tokenize === "function"
            ? (await engine.tokenize(text)).length
            : new TextEncoder().encode(text).length;
        if (size <= limit) choices.push(prompt);
    }
    return choices;
}

// Check the exact excerpts and voice IDs used by the preferred final prompt.
// Only the cumulative seconds for each voice may have changed.
export function sameSpeakerEvidence(selected, preferred) {
    const evidence = text => text.replace(/^Speaker (\d+): \d+s$/gm, "Speaker $1");
    return !!selected && !!preferred && evidence(selected) === evidence(preferred);
}
