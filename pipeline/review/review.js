const $ = id => document.getElementById(id);
const clip = $("clip"), reference = new Audio();
const title = text => text.replace(/(^|[- ])([a-z])/g, (_, space, c) => (space ? " " : "") + c.toUpperCase());
const clock = seconds => [Math.floor(seconds / 60), String(Math.floor(seconds % 60)).padStart(2, "0")].join(":");
let data, queue, index, choice, playing, busy = false, stopAt = null;

function stopReference() {
    reference.pause();
    if (playing) playing.textContent = "▶ Listen";
    playing = null;
}

function playReference(id, button) {
    const wasPlaying = playing === button;
    stopReference();
    if (wasPlaying) return;
    clip.pause();
    reference.src = "/audio/" + queue[index].id + "/" + id;
    playing = button;
    button.textContent = "■ Stop";
    reference.play().catch(playbackError);
}

function playbackError(error) {
    if (error.name === "AbortError") return;
    stopReference();
    $("status").textContent = "Audio unavailable. Check the original episode WAV file.";
}

function select(id) {
    choice = id;
    for (const el of document.querySelectorAll("[data-voice]")) {
        el.setAttribute("aria-pressed", el.dataset.voice === id);
    }
    $("save").disabled = !id || busy;
    if (id && !busy) $("saved").textContent = "Ready to save";
}

function option(id, label) {
    const el = document.createElement("button");
    el.textContent = label;
    el.dataset.voice = id;
    el.onclick = () => select(id);
    return el;
}

function results() {
    const n = data.clips.filter(c => data.labels[c.id]).length;
    $("count").textContent = n + " of " + data.clips.length + " reviewed";
    $("completion").value = n / data.clips.length;
    $("scores").replaceChildren();
    for (const [kind, s] of Object.entries(data.scores)) {
        const row = $("scores").insertRow();
        row.insertCell().textContent = title(kind);
        for (const mode of ["baseline","confidence","none"]) {
            row.insertCell().textContent = s.scored ? s[mode] + " / " + s.scored : "—";
        }
        row.insertCell().textContent = s.excluded;
    }
}

function render(i) {
    stopReference();
    clip.pause();
    stopAt = null;
    index = i;
    const c = queue[i];
    document.querySelector("article").hidden = !c;
    $("status").textContent = c ? "" : "No matching clips. Try another episode or group.";
    if (!c) return;
    const saved = data.labels[c.id];
    $("show").textContent = title(c.episode);
    $("at").textContent = clock(c.target) + " · " + title(c.kind);
    $("position").textContent = (i + 1) + " / " + queue.length;
    $("back").disabled = !i;
    $("next").disabled = i === queue.length - 1;
    $("before").textContent = c.before;
    $("word").textContent = $("target").textContent = c.word;
    $("after").textContent = c.after;
    clip.src = "/audio/" + c.id;
    $("voices").replaceChildren();
    for (const [j, [id, weak]] of Object.entries(data.voices[c.episode]).entries()) {
        const row = document.createElement("div");
        row.className = "voice";
        const pick = option(id, "Voice " + (j+1));
        if (weak) {
            const small = document.createElement("small");
            small.textContent = "Limited sample";
            pick.append(small);
        }
        const play = document.createElement("button");
        play.textContent = "▶ Listen";
        play.setAttribute("aria-label", "Listen to voice " + (j+1));
        play.onclick = () => playReference(id, play);
        row.append(pick, play);
        $("voices").append(row);
    }
    $("special").replaceChildren(option("other", "Other voice"), option("overlap", "Overlapping"), option("unsure", "Unsure"));
    $("name").value = saved?.name ?? "";
    $("saved").textContent = saved ? "Saved locally · You can revise this answer" : "Answers stay on this device";
    select(saved?.voice);
}

function filter() {
    queue = data.clips.filter(c => (!$("filter").value || c.kind === $("filter").value)
        && (!$("episode").value || c.episode === $("episode").value));
    render(Math.max(0, queue.findIndex(c => !data.labels[c.id])));
}

async function save() {
    if (busy || !choice || !queue[index]) return;
    busy = true;
    stopReference();
    clip.pause();
    const c = queue[index];
    $("save").disabled = true;
    $("saved").textContent = "Saving…";
    try {
        const res = await fetch("/label", {method:"POST", headers:{"Content-Type":"application/json"},
            body:JSON.stringify({id:c.id, voice:choice, name:$("name").value.trim()})});
        if (!res.ok) throw Error();
        const {label,scores} = await res.json();
        data.labels[c.id] = label;
        data.scores = scores;
        results();
        if (queue[index] !== c) return;
        let next = queue.findIndex((v, i) => i > index && !data.labels[v.id]);
        if (next < 0) next = queue.findIndex(v => !data.labels[v.id]);
        if (next >= 0) {
            $("name").blur();
            render(next);
            $("saved").textContent = "Previous answer saved";
        } else {
            $("saved").textContent = "All selected clips reviewed";
        }
    } catch {
        $("saved").textContent = "Save failed. Check the local server and try again.";
    } finally {
        busy = false;
        $("save").disabled = !choice;
    }
}

clip.onplay = stopReference;
reference.onended = stopReference;
clip.ontimeupdate = () => {
    if (stopAt !== null && clip.currentTime >= stopAt) {
        clip.pause();
        stopAt = null;
    }
};
$("focus").onclick = () => {
    const c = queue[index];
    clip.currentTime = Math.max(0, c.target - c.start - 1.25);
    stopAt = c.until - c.start + 1.25;
    clip.play().catch(playbackError);
};
$("back").onclick = () => render(index-1);
$("next").onclick = () => render(index+1);
$("filter").onchange = $("episode").onchange = filter;
$("save").onclick = save;
document.addEventListener("keydown", e => {
    if (busy || !queue?.length || e.repeat || e.ctrlKey || e.altKey || e.metaKey ||
            e.target.matches("input,select,audio,summary")) return;
    if (e.key === " " && !e.target.matches("button")) {
        e.preventDefault();
        stopAt = null;
        if (clip.paused) clip.play().catch(playbackError);
        else clip.pause();
    } else if (/^[1-8]$/.test(e.key)) {
        document.querySelectorAll("#voices [data-voice]")[Number(e.key)-1]?.click();
    } else if (e.key === "Enter" && !e.target.matches("button")) save();
});
try {
    data = await (await fetch("/data")).json();
    for (const kind of new Set(data.clips.map(c => c.kind))) $("filter").add(new Option(title(kind), kind));
    for (const slug of Object.keys(data.voices)) $("episode").add(new Option(title(slug), slug));
    results();
    filter();
} catch {
    $("status").textContent = "Could not load review clips. Check the local server and reload.";
}
