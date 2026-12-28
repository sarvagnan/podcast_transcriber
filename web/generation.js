// One model serves all three tasks. While the CPU finds chapter boundaries,
// use otherwise idle GPU time for one ad window at a time. Give titles
// priority as soon as the next inference can start.
export async function scheduleGeneration(chapters, adCount, verify, title) {
    let ready = false;
    const prompts = Promise.resolve(chapters).then(items => {
        ready = true;
        return items;
    });
    await Promise.resolve(); // allow an already available list to win
    let next = 0;
    while (!ready && next < adCount) await verify(next++);
    const start = performance.now();
    const items = await prompts;
    const chapterWaitMs = performance.now() - start;
    const earlyAds = next;
    await title(items);
    while (next < adCount) await verify(next++);
    return { earlyAds, chapterWaitMs };
}

// Negative verdicts contribute no intervals or explanations. Only interrupt
// after the complete first field, never on a label quoted in an explanation.
// Qwen3 prefixes even a no-thinking response with empty think tags.
const negativeVerdict = /^\s*(?:<think>\s*<\/think>\s*)?\{\s*"verdict"\s*:\s*"(house_promo|intro_billboard|editorial_content|non_ad_clip)"\s*[,}]/;

export async function verifyAdWindow(engine, request) {
    const stream = await engine.chat.completions.create({
        ...request, stream: true, stream_options: { include_usage: true },
    });
    let content = "", usage, verdict, truncated = false;
    // Drain the stream even after interruption to collect usage and let
    // WebLLM release the generation lock before the next chapter or ad.
    for await (const chunk of stream) {
        if (chunk.choices?.[0]?.finish_reason === "length") truncated = true;
        if (chunk.usage) usage = chunk.usage;
        content += chunk.choices?.[0]?.delta?.content ?? "";
        const match = !verdict && negativeVerdict.exec(content);
        if (match) {
            verdict = match[1];
            await engine.interruptGenerate();
        }
    }
    if (truncated && !verdict) throw new Error("Ad reply reached the token limit");
    return { content, usage, verdict, negative: !!verdict };
}
