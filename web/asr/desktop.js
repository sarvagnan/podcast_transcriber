// No memory or mobile hints. Limit extra buffering to non-touch desktops
// with WebGPU and at least eight logical processors.
export function desktopWithoutHints(browser) {
    return browser?.deviceMemory == null && browser?.userAgentData?.mobile == null &&
        browser?.gpu && browser.hardwareConcurrency >= 8 && browser.maxTouchPoints === 0 &&
        /^(MacIntel|Win32|Linux (x86_64|aarch64))$/.test(browser.platform);
}

// Shared speaker scores and concurrent embedding workers both require
// isolation and enough CPU and memory headroom for the extra work.
export function canOverlapSpeech(browser) {
    return !!globalThis.crossOriginIsolated && browser?.hardwareConcurrency >= 8 &&
        ((browser.deviceMemory >= 8 && browser.userAgentData?.mobile === false) || desktopWithoutHints(browser));
}
