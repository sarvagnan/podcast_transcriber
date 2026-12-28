import { logMel } from "./features.js";

let mel;
self.onmessage = ({ data }) => {
    if (data.mel) {
        mel = data.mel;
        return;
    }
    const start = performance.now();
    const features = logMel(data.audio, mel);
    self.postMessage({ ...features, ms: performance.now() - start }, [features.data.buffer]);
};
