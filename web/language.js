import { LANGUAGES } from "./asr/modelstore.js";

export function languageCode(tag) {
    try {
        const code = new Intl.Locale(tag.trim().replaceAll("_","-")).language;
        return ["und","mul","zxx"].includes(code) ? null : code;
    } catch { return null; }
}

export function languageHint(context) {
    const code = languageCode(context?.episode?.language) || languageCode(context?.show?.language);
    return {code, supported:LANGUAGES.includes(code)};
}

export function showHint(context) {
    const hint = document.getElementById("language-hint");
    const {code,supported} = languageHint(context);
    hint.replaceChildren();
    if (!code) return;
    const name = new Intl.DisplayNames(["en"],{type:"language"}).of(code);
    if (!supported) {
        hint.textContent = `Feed reports ${name}. Cohere does not support this language. Check the feed or use a compatible local model such as Whisper with automatic detection.`;
        return;
    }
    hint.append("Feed reports " + name + ". ");
    const use = document.createElement("button");
    use.type = "button";
    use.textContent = "Use " + name;
    use.onclick = () => {
        const language = document.getElementById("speech-language");
        language.value = code;
        language.dispatchEvent(new Event("change", {bubbles:true}));
        language.focus();
    };
    hint.append(use);
}
