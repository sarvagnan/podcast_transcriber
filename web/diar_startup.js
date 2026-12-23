// The embedding session only needs the small CPU model. Its initialization
// can overlap the much larger step file read in a dedicated worker.
export async function prepareSpeakerFiles(fetchOne, files, createEmbed, overlap, timing) {
    const start = performance.now();
    const pending = files.map(fetchOne);
    const all = Promise.all(pending).then(values => {
        timing.filesMs = performance.now() - start;
        return values;
    });
    const embed = (overlap ? pending[2] : all.then(values => values[2])).then(async bytes => {
        const before = performance.now();
        timing.embedStartMs = before - start;
        const session = await createEmbed(bytes);
        timing.embedMs = performance.now() - before;
        return session;
    });
    try {
        const [[mel, silence, , step], session] = await Promise.all([all, embed]);
        return { mel, silence, step, session };
    } catch (error) {
        // A failed step download can race a successful session. Wait for
        // cleanup before the worker starts a network retry.
        await embed.then(session => session.release(), () => {}).catch(() => {});
        throw error;
    }
}
