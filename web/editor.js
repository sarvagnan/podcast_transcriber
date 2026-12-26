import { applyEdits, chapterTime, draftEpisode, editHistory, editsFor, retime } from "./edits.js";
import { fitsPassage } from "./player.js";
import { fmtTime } from "./rss.js";

function element(tag, className, text = "") {
    const node = document.createElement(tag);
    node.className = className;
    node.textContent = text;
    return node;
}

export function editEpisode(root, player, state, { base, history, storage, save, close }) {
    const $ = selector => root.querySelector(selector);
    const reader = $(".reader"), list = $(".chapter-list");
    const log = editHistory(base, draftEpisode(state), history);
    const events = new AbortController();
    const { signal } = events;
    const controls = element("div", "edit-controls");
    controls.innerHTML = '<strong>Editing</strong><button class="discard">Cancel</button><button class="save">Save changes</button>';
    const bar = element("div", "history");
    const arrow = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M9 4 3 10l6 6M4 10h10a6 6 0 0 1 6 6v3"/></svg>';
    bar.innerHTML = `<button class="undo" title="Undo (Ctrl or ⌘ Z)">${arrow}Undo</button>
        <button class="redo" title="Redo (Ctrl or ⌘ Shift Z)">${arrow}Redo</button>
        <button class="restore">Restore original</button>`;
    const error = element("div", "edit-error");
    error.setAttribute("role", "alert");
    const help = element("div", "guidance", "Select a name to update every turn, or a passage to edit its text.");
    const add = element("button", "new-chapter", "+ Add chapter");
    const insert = element("form", "insert");
    insert.hidden = true;
    insert.innerHTML = `<input aria-label="Chapter start time" placeholder="00:00">
        <input aria-label="New chapter title" placeholder="Chapter title">
        <div><button type="button" class="abort">Dismiss</button><button class="insert-now">Add</button></div>`;
    const [when, what] = insert.querySelectorAll("input");
    const edit = $('[data-id="edit"]'), tools = $('[data-id="tools"]');
    const banner = element("div", "edit-banner");
    banner.append(bar, error);
    $(".identity").after(banner);
    $(".episode-text").append(controls);
    $(".chapters .section-head").append(add);
    $(".chapters .section-head").after(insert);
    $(".transcript .section-head").after(help);
    const undo = $(".undo"), redo = $(".redo"), restore = $(".restore"), commit = $(".save");
    commit.title = storage;
    if (storage.startsWith("Session")) help.append(" " + storage);
    tools.disabled = true;
    root.classList.add("editing");

    let saving = false;
    function buttons(pending = false) {
        undo.disabled = !pending && !log.canUndo;
        redo.disabled = pending || !log.canRedo;
        restore.disabled = !pending && log.isOriginal;
        commit.disabled = !pending && !log.changed && (insert.hidden || !what.value.trim());
    }

    function preservePosition(render) {
        const y = reader.scrollTop, cy = list.scrollTop;
        render();
        reader.scrollTop = y;
        list.scrollTop = cy;
    }

    function change(update) {
        log.change(update);
        error.textContent = "";
        buttons();
    }

    // A field edit is one action, regardless of how many keystrokes it took.
    function bind(field, value, apply, done = () => {}) {
        field.value = value;
        // Canceling IME composition can restore the original text without blur.
        field.oninput = () => buttons(field.value !== value);
        field.onkeydown = e => {
            if (e.isComposing) return;
            if (e.key === "Escape") field.value = value;
            if (e.key === "Escape" || e.key === "Enter") {
                e.preventDefault();
                field.blur();
            }
        };
        field.onblur = () => {
            const text = (field.tagName === "TEXTAREA" ? field.value.trim() : field.value.trim().replace(/\s+/g, " ")) || value;
            field.value = text;
            done();
            if (text !== value) {
                apply(text);
                value = text;
            }
            buttons();
        };
    }

    function rename(label) {
        const id = Number(label.dataset.speaker);
        const field = element("input", "rename");
        field.setAttribute("aria-label", "Rename speaker throughout episode");
        const n = base.combined.turns.filter(t => t.speaker === id).length;
        const scope = element("small", "scope", n === 1 ? "1 turn" : "All " + n + " turns");
        label.hidden = true;
        label.after(field, scope);
        bind(field, log.draft.names.get(id), name => {
            change(d => d.names.set(id, name));
            renderNames();
        }, () => { field.remove(); scope.remove(); label.hidden = false; });
        field.focus({ preventScroll: true });
        field.select();
    }

    let needsTranscriptRender = false;
    function editText(p, caret) {
        const row = p.closest("article"), index = Number(row.dataset.turn);
        const field = element("textarea", "copy");
        field.setAttribute("aria-label", "Edit transcript at " + row.firstChild.textContent);
        field.rows = 1;
        p.hidden = true;
        p.after(field);
        bind(field, p.textContent, text => {
            // One long turn may span several player paragraphs. Keep the other
            // paragraphs intact and align the full turn against its original.
            const parts = [...reader.querySelectorAll(`article[data-turn="${index}"] p`)];
            const full = parts.map((part, i) => (i ? part.dataset.before ?? " " : "") +
                (part === p ? text : part.textContent)).join("");
            change(d => { d.texts[index] = full; });
            // An edit can cross a paragraph break inside an unspaced run.
            if (parts.length > 1 && base.combined.turns[index].words.some(w => w.before === "")) {
                preservePosition(renderTranscript);
                return;
            }
            const turn = base.combined.turns[index];
            const words = retime(turn, full);
            // Live edits keep existing paragraph breaks until the next text
            // history action, which may be on a different turn.
            if (parts.length !== 1 || full === turn.text || !fitsPassage(row, words)) needsTranscriptRender = true;
            let offset = 0;
            for (const part of parts) {
                const length = parts.length === 1 ? words.length : (part === p ? text : part.textContent).split(/\s+/).length;
                if (!player.replacePassage(part, words.slice(offset, offset + length))) {
                    preservePosition(renderTranscript);
                    return;
                }
                offset += length;
            }
        }, () => { field.remove(); p.hidden = false; });
        const resize = () => {
            field.style.height = "1px";
            field.style.height = field.scrollHeight + "px";
        };
        field.addEventListener("input", resize);
        resize();
        field.focus({ preventScroll: true });
        field.setSelectionRange(caret, caret);
    }

    function prepareReader() {
        for (const row of reader.querySelectorAll("article")) {
            const label = row.querySelector(".voice"), p = row.querySelector("p");
            label.tabIndex = p.tabIndex = 0;
            label.setAttribute("role", "button");
            p.setAttribute("role", "textbox");
        }
    }
    reader.addEventListener("click", e => {
        const p = e.target.closest("article p"), label = e.target.closest(".voice");
        if (label) rename(label);
        if (!p || window.getSelection()?.toString()) return;
        const pos = document.caretPositionFromPoint?.(e.clientX, e.clientY);
        let offset = 0;
        if (pos && p.contains(pos.offsetNode)) {
            const range = document.createRange();
            range.selectNodeContents(p);
            range.setEnd(pos.offsetNode, pos.offset);
            offset = range.toString().length;
        }
        editText(p, offset);
    }, { signal });
    reader.addEventListener("keydown", e => {
        if (e.isComposing) return;
        if (e.key === "Enter" || e.key === " " && e.target.matches(".voice")) {
            if (e.target.matches(".voice,article p")) {
                e.preventDefault();
                e.stopPropagation();
                if (e.target.matches(".voice")) rename(e.target);
                else editText(e.target, 0);
            }
        }
    }, { signal });

    function chapterRow(item, play) {
        const time = fmtTime(item.startTime);
        const row = element("div", "chapter-row");
        const at = element("button", "at", time.replace(/^0:/, ""));
        at.title = "Play from " + time;
        at.onclick = play;
        const title = element("input", "chapter-title");
        title.setAttribute("aria-label", "Chapter at " + time);
        const find = d => d.chapters.find(c => c.startTime === item.startTime);
        bind(title, item.title, value => {
            change(d => { find(d).title = value; });
            player.renameChapter(item.startTime, value);
        });
        const ad = element("button", "ad-toggle", "Ad");
        ad.setAttribute("aria-label", "Ad at " + time);
        ad.setAttribute("aria-pressed", item.is_ad);
        ad.onclick = () => {
            change(d => { find(d).is_ad = !item.is_ad; });
            const i = log.draft.chapters.indexOf(find(log.draft));
            preservePosition(() => {
                renderChapters();
                renderAdLabels();
            });
            list.children[i].lastChild.focus({ preventScroll: true });
        };
        row.append(at, title, ad);
        return row;
    }
    function renderChapters() {
        player.setChapters(log.draft.chapters, "Add your first chapter above.", chapterRow);
    }
    add.onclick = () => {
        if (insert.hidden) {
            when.value = fmtTime($("audio").currentTime);
            what.value = "";
            insert.hidden = false;
        }
        what.focus();
    };
    $(".abort").onclick = () => {
        insert.hidden = true;
        error.textContent = "";
        buttons();
    };
    what.oninput = () => buttons();
    insert.onsubmit = e => { e.preventDefault(); addChapter(); };
    function addChapter() {
        function fail(field, message) {
            if (matchMedia("(max-width:703px)").matches) $('[data-id="browse"]').click();
            error.textContent = message;
            field.focus();
            field.select();
            return false;
        }
        const startTime = chapterTime(when.value);
        if (!(startTime >= 0 && startTime < state.audioSeconds))
            return fail(when, "Enter a time within the recording.");
        if (log.draft.chapters.some(c => c.startTime === startTime))
            return fail(when, "A chapter already starts at that time.");
        if (!what.value.trim()) return fail(what, "Enter a chapter title.");
        insert.hidden = true;
        change(d => {
            d.chapters.push({ startTime, title: what.value.trim(), is_ad: false });
            d.chapters.sort((a,b) => a.startTime - b.startTime);
        });
        renderChapters();
        // Inserting a boundary can shorten a manually marked ad. Its labels
        // are reconciled on the next transcript render.
        needsTranscriptRender = true;
        const i = log.draft.chapters.findIndex(c => c.startTime === startTime);
        list.children[i].scrollIntoView({ block: "nearest" });
        return true;
    }

    function preview() {
        return applyEdits(base, editsFor(base, log.draft), state.audioSeconds);
    }
    function renderNames() {
        player.setSpeakerNames(new Map([...log.draft.names].map(([id, name]) => [id, { name }])));
    }
    function renderAdLabels() {
        const turns = preview().combined.turns;
        for (const row of reader.querySelectorAll("article")) {
            row.querySelector(".ad-label")?.remove();
            if (turns[row.dataset.turn].is_ad)
                row.querySelector(".voice").after(element("small", "ad-label", "Ad"));
        }
    }
    function renderTranscript() {
        const updated = preview();
        player.transcript(updated.combined.turns.map(t => ({
            ...t, speaker_name: updated.speakerMap.get(t.speaker)?.name,
        })));
        prepareReader();
        needsTranscriptRender = false;
    }
    function replaceTurn([, index, before, after], action) {
        // A full render clears selections in other rows. Leaving one active
        // would block the next click-to-edit or seek.
        const selection = window.getSelection();
        if (selection && !selection.isCollapsed && selection.containsNode(reader, true)) return false;
        const rows = reader.querySelectorAll(`article[data-turn="${index}"]`);
        if (rows.length !== 1) return false;
        const turn = base.combined.turns[index], text = log.draft.texts[index];
        const row = rows[0], p = row.querySelector("p");
        // Only patch the expected side of the history action.
        if (!p || p.hidden || p.textContent !== (action === "undo" ? after : before) ||
            row.querySelector(".voice")?.dataset.speaker !== String(turn.speaker)) return false;
        // Match applyEdits, including original spacing and token timestamps.
        const words = text === turn.text ? turn.words : retime(turn, text);
        if (!fitsPassage(row, words)) return false;
        return player.replacePassage(p, words);
    }
    function move(action) {
        document.activeElement.blur();
        const changes = log[action]();
        if (!changes) return;
        if (action === "restore") insert.hidden = true;
        error.textContent = "";
        // Undoing a rename or chapter edit should not recreate thousands of word nodes.
        const fields = new Set(changes.map(([field]) => field));
        preservePosition(() => {
            if (fields.has("chapter")) renderChapters();
            if (fields.has("text")) {
                if (changes.length === 1 && !needsTranscriptRender && replaceTurn(changes[0], action)) return;
                renderTranscript();
            } else {
                if (fields.has("name")) renderNames();
                if (fields.has("chapter")) renderAdLabels();
            }
        });
        buttons();
    }
    undo.onclick = () => move("undo");
    redo.onclick = () => move("redo");
    restore.onclick = () => move("restore");
    document.addEventListener("keydown", e => {
        if (saving || !e.ctrlKey && !e.metaKey || e.altKey || e.isComposing ||
            e.target.closest(".find,.insert,dialog") || !["z","y"].includes(e.key.toLowerCase())) return;
        e.preventDefault();
        move(e.shiftKey || e.key.toLowerCase() === "y" ? "redo" : "undo");
    }, { signal });

    function finish() {
        events.abort();
        for (const node of [controls, banner, add, insert, help]) node.remove();
        root.classList.remove("editing");
        tools.disabled = false;
        preservePosition(close);
        edit.focus({ preventScroll: true });
    }
    $(".discard").onclick = finish;
    commit.onclick = async () => {
        document.activeElement.blur();
        if (!insert.hidden && what.value.trim() && !addChapter()) return;
        saving = true;
        for (const node of [controls, banner, reader, $(".chapters")]) node.inert = true;
        try {
            await save(log.serialize());
            finish();
        } catch (err) {
            error.textContent = err.message || "Unable to save changes. Try again.";
        } finally {
            saving = false;
            for (const node of [controls, banner, reader, $(".chapters")]) node.inert = false;
        }
    };
    preservePosition(() => { prepareReader(); renderChapters(); });
    buttons();
}
