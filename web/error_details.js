// Firefox reports stack frames without the message. Preserve the cause
// when a worker error is rethrown and recorded in the pipeline profile.
export function errorDetails(error) {
    const stack = error?.stack;
    const message = String(error?.message || error);
    if (!stack) return message;
    return stack.includes(message) ? stack : `${message}\n${stack}`;
}
