// Loaded only when the loopback server has explicitly enabled native jobs.
const $ = id => document.getElementById(id);
const endpoint = "/api/native";
const stages = {
    upload: "Copying audio to the local server…",
    audio: "Preparing audio…",
    speech: "Transcribing and separating speakers…",
    transcribe: "Speakers separated. Finishing the transcript…",
    diarize: "Speech recognized. Finishing speaker separation…",
    combine: "Matching words to speakers…",
    correct: "Identifying speakers and checking the transcript…",
    chapters: "Finding chapters…",
    ads: "Checking for ads…",
};

async function request(path = "", options = {}) {
    const response = await fetch(endpoint + path, { cache: "no-store", ...options });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "The local server could not process this request.");
    return result;
}

function upload(file, context, models) {
    const metadata = new Blob([JSON.stringify({
        models,
        title: context?.episode?.title || file.name,
        show: context?.show?.title || "",
        notes: context?.episode?.show_notes || "",
    })]);
    if (!file.size || file.size > 512 * 1024 * 1024) throw new Error("Choose a nonempty audio file up to 512 MiB.");
    if (metadata.size > 1024 * 1024) throw new Error("Show notes exceed 1 MiB. Try the audio file alone.");
    return request("", {
        method: "POST", headers: { "Content-Type": "application/octet-stream", "X-Metadata-Bytes": metadata.size },
        body: new Blob([metadata, file]),
    });
}

const providers = {
    ollama: "Ollama", openai: "OpenAI", anthropic: "Anthropic", compatible: "OpenAI-compatible",
    codex: "Codex CLI", claude: "Claude CLI", pi: "Pi CLI", opencode: "OpenCode CLI",
};
const examples = {
    ollama: "qwen3.5:latest", openai: "gpt-5-mini", anthropic: "claude-sonnet-4-6",
    codex: "gpt-6.1-terra", claude: "sonnet",
};
const tasks = [
    ["correct", "Speaker names", "Numbered speakers"],
    ["chapters", "Missing chapter titles", "Numbered chapters"],
    ["ads", "Ad verification", "Off"],
];

function modelSettings(catalog) {
    $("processing-mode").insertAdjacentHTML("beforeend", `
        <details id="native-models">
          <summary>Native models <span class="muted" id="model-summary"></span></summary>
          <div class="model-fields">
            <label for="speech-model">Transcription</label>
            <div>
              <div class="row">
                <select id="speech-model"></select>
                <select id="speech-precision" aria-label="Cohere weight precision"></select>
              </div>
              <p id="speech-note" class="muted"></p>
            </div>
            <label for="speaker-backend">Speaker separation</label>
            <select id="speaker-backend"></select>
          </div>
          <div class="model-fields" id="text-models"></div>
          <label id="proofread-choice" hidden><input type="checkbox" id="proofread"> Also proofread the transcript</label>
          <p class="muted">Published chapters take priority. Enter a model ID for each enabled provider. Set API keys in the server environment.</p>
        </details>
        <label id="provider-consent" hidden>
          <input type="checkbox" id="allow-external">
          <span id="provider-notice"></span>
        </label>`);
    const speech = $("speech-model"), precision = $("speech-precision"), diar = $("speaker-backend");
    const consent = $("allow-external");
    for (const item of catalog.speech) speech.add(new Option(item.label, item.id));
    for (const q of catalog.precision) precision.add(new Option(q.toUpperCase(), q));
    for (const d of catalog.diarization) {
        const labels = { metal: "Metal", cpu: "CPU", transformers: "Transformers" };
        diar.add(new Option("Nemotron · " + labels[d], d));
    }
    for (const [stage, label, off] of tasks) {
        $("text-models").insertAdjacentHTML("beforeend", `
            <label for="provider-${stage}">${label}</label>
            <div class="row">
              <select id="provider-${stage}"></select>
              <input type="text" id="model-${stage}" aria-label="${label} model ID" maxlength="160"
                     autocomplete="off" spellcheck="false" hidden>
            </div>`);
        const select = $("provider-" + stage), model = $("model-" + stage);
        select.add(new Option(off, ""));
        for (const name of catalog.adapters) select.add(new Option(providers[name], name));
        select.onchange = () => {
            model.value = examples[select.value] || "";
            model.placeholder = "Model ID";
            model.hidden = !select.value;
            if (stage === "correct") $("proofread-choice").hidden = !select.value;
        };
    }

    function update() {
        consent.checked = false;
        const item = catalog.speech.find(s => s.id === speech.value);
        $("language-choice").hidden = !item.backend.startsWith("cohere-");
        precision.hidden = item.backend !== "cohere-metal";
        $("speech-note").textContent = ["moondream", "parakeet"].includes(item.id)
            ? "This model needs additional Python packages on the server." : item.model;
        if (speech.value === "whisper") $("speech-note").textContent += " · Automatic language detection";
        const active = tasks.map(([stage]) => $("provider-" + stage).value).filter(Boolean);
        const destinations = [...new Set(active.map(v => providers[v]))];
        const send = [];
        if (item.id === "deepgram") send.push("the recording to Deepgram");
        if (destinations.length) send.push("transcript text and show notes to " + destinations.join(", "));
        $("provider-consent").hidden = !send.length;
        $("provider-notice").textContent = "I agree to send " + send.join(" and ") + ". Provider charges may apply.";
        $("model-summary").textContent = [item.label, ...destinations].join(" · ");
        $("mode-description").textContent = send.length
            ? "The local server saves the results on this computer. Selected providers receive the data listed below."
            : "The local server processes and saves this episode on this computer.";
        $("run-btn").textContent = send.length ? "Transcribe episode" : "Transcribe locally";
    }
    $("native-models").addEventListener("change", update);
    $("native-models").addEventListener("input", e => {
        if (e.target.type === "text") consent.checked = false;
    });

    function read() {
        const options = { speech: speech.value, precision: precision.value, diarization: diar.value };
        if (!$("language-choice").hidden) options.language = $("speech-language").value;
        else if (speech.value === "whisper") options.language = "auto";
        for (const [stage, label] of tasks) {
            const adapter = $("provider-" + stage).value;
            if (!adapter) continue;
            const model = $("model-" + stage).value.trim();
            if (!model) throw new Error("Enter a model ID for " + label.toLowerCase() + " in Native models.");
            options[stage] = { adapter, model };
        }
        if (options.correct) options.proofread = $("proofread").checked;
        if (!$("provider-consent").hidden) {
            if (!consent.checked) throw new Error("Confirm which data to send under Native models before starting.");
            options.allowExternal = true;
            consent.checked = false;
        }
        return options;
    }
    return { update, read };
}

export function setupNative({ setBusy, message, open, current, catalog }) {
    const style = document.createElement("link");
    style.rel = "stylesheet";
    style.href = new URL("native.css", import.meta.url);
    document.head.append(style);
    $("feed-card").insertAdjacentHTML("beforebegin", `
        <section class="card" id="processing-mode">
          <div class="row">
            <label for="processor">Process audio</label>
            <select id="processor" aria-describedby="mode-description">
              <option value="native">On this computer · Native</option>
              <option value="browser">In this browser · WebGPU</option>
            </select>
          </div>
          <p id="mode-description" class="muted"></p>
        </section>
        <section id="native-progress" aria-label="Native processing" hidden>
          <div class="row">
            <div><strong id="native-title"></strong><div id="native-status" role="status"></div></div>
            <button type="button" id="native-cancel">Cancel</button>
          </div>
          <progress aria-label="Native processing in progress"></progress>
          <p class="muted">Keep the local server running. Models may download on first use.</p>
        </section>`);
    const selector = $("processor"), panel = $("native-progress"), cancel = $("native-cancel");
    $("mode-description").after($("language-choice"));
    const enabled = () => selector.value === "native";
    const browserLabel = $("run-btn").textContent;
    const settings = modelSettings(catalog);
    function mode() {
        const native = enabled();
        $("native-models").hidden = !native;
        if (native) settings.update();
        else {
            $("language-choice").hidden = false;
            $("provider-consent").hidden = true;
            $("mode-description").textContent = "Cohere Nano runs in this tab. Choose speaker naming, chapter titles and ad checks in Generation settings.";
            $("run-btn").textContent = browserLabel;
        }
        $("generation-settings").hidden = native;
        $("save-episode").closest("label").hidden = native;
        $("feed-hint").textContent = native ? "Select an episode to process on this computer." : "Choose an episode to transcribe it in your browser.";
        $("diagnostics").hidden = native && $("results-card").hidden;
        $("diagnostics").querySelector(".stages").hidden = native;
        $("log-box").closest(".card").hidden = native;
        if (native) {
            panel.after($("new-episode"));
            $("new-episode").open = true;
        } else {
            $("sample-controls").after($("new-episode"));
        }
    }
    selector.onchange = mode;
    mode();

    async function follow(file, context, active) {
        setBusy(true);
        message("");
        panel.hidden = false;
        cancel.disabled = true;
        $("native-title").textContent = active?.title || context?.episode?.title || file.name;
        $("native-status").textContent = stages.upload;
        panel.scrollIntoView({ block: "nearest" });
        try {
            let job = active || await upload(file, context, settings.read());
            const id = job.id;
            const speech = catalog.speech.find(item => item.id === job.models?.speech);
            if (active && speech) $("model-summary").textContent = "Running · " + speech.label;
            cancel.disabled = false;
            cancel.onclick = async () => {
                cancel.disabled = true;
                try {
                    await request("/cancel", { method: "POST", headers: {
                        "Content-Type": "application/octet-stream", "X-Job-Id": id,
                    } });
                } catch (error) {
                    cancel.disabled = false;
                    message(error.message);
                }
            };
            while (job.state === "running") {
                const status = cancel.disabled ? "Cancelling…" : stages[job.stage];
                if ($("native-status").textContent !== status) $("native-status").textContent = status;
                await new Promise(resolve => setTimeout(resolve, 750));
                job = (await request()).job;
                if (job?.id !== id) throw new Error("Job changed. Check Saved local episodes for completed results.");
            }
            if (job.state === "complete") await open(id);
            else message(job.error || "Native processing cancelled.");
        } catch (error) {
            message(error instanceof TypeError ? "Lost connection to the local server. Check the terminal and reload to reconnect." : error.message);
        } finally {
            if (active) settings.update();
            cancel.onclick = null;
            panel.hidden = true;
            setBusy(false);
            if (!$("input-message").hidden) $("input-message").scrollIntoView({ block: "nearest" });
        }
    }
    if (current?.state === "running") follow(null, null, current);
    return { enabled, start: follow };
}
