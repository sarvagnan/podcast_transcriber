// Shared by the WebGPU app and the standalone, network-free episode export.
const icons = {
    play: '<path d="M6 4.7Q6 3 7.6 3.8L20 11q1.5 1 0 2L7.6 20.2Q6 21 6 19.3Z" fill="currentColor" stroke="none"/>',
    pause: '<path d="M6 4h4v16H6zm8 0h4v16h-4z" fill="currentColor" stroke="none"/>',
    next: '<path d="M5 5v14l10-7zM18 5v14" fill="currentColor"/>',
    prev: '<path d="M19 5v14L9 12zM6 5v14" fill="currentColor"/>',
    back: '<path d="M4 10a9 9 0 1 0 2-4L4 8m0-5v5h5"/><text x="12" y="15.8" text-anchor="middle">15</text>',
    ahead: '<path d="M20 10a9 9 0 1 1-2-4l2 2m0-5v5h-5"/><text x="12" y="15.8" text-anchor="middle">30</text>',
    notes: '<rect x="4" y="3" width="16" height="18" rx="2"/><path d="M8 8h8M8 12h8M8 16h4"/>',
    moon: '<path d="M20.9 13A9 9 0 0 1 11 3a9 9 0 1 0 9.9 10Z"/>',
    sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1 1m12 12 1 1M5 19l1-1M18 6l1-1"/>',
    search: '<circle cx="10.5" cy="10.5" r="6.8"/><path d="m16 16 5 5"/>',
    down: '<path d="m6 9 6 6 6-6"/>',
    up: '<path d="m6 15 6-6 6 6"/>',
    close: '<path d="m6 6 12 12M6 18 18 6"/>',
    sound: '<path d="M3 9h4l5-4v14l-5-4H3zM16 8q4 4 0 8m3-11q7 7 0 14"/>',
    mute: '<path d="M3 9h4l5-4v14l-5-4H3zM16 10l5 5m0-5-5 5"/>',
    wave: '<path stroke-width="2.9" d="M2 10v4M7 6v12M12 2v20M17 7v10M22 10v4"/>',
    folder: '<path d="M3 18V6a2 2 0 0 1 2-2h5l2 3h7a2 2 0 0 1 2 2v1M3 19l3-7h16l-3 8H4z"/>',
    pencil: '<path d="m4 16 13-13 4 4L8 20l-5 1zM14 6l4 4"/>',
};
const icon = name => `<svg viewBox="0 0 24 24" aria-hidden="true">${icons[name]}</svg>`;
const button = (id, label, glyph = id) =>
    `<button type="button" data-id="${id}" aria-label="${label}" title="${label}">${icon(glyph)}</button>`;
const clock = seconds => {
    const t = Math.max(0, Math.floor(seconds || 0));
    const pad = n => String(n).padStart(2, '0');
    return (t >= 3600 ? Math.floor(t / 3600) + ':' : '') + pad(Math.floor(t / 60) % 60) + ':' + pad(t % 60);
};

// Index of the last entry that has started, including seeks into gaps.
function findTime(items, time) {
    let lo = 0, hi = items.length;
    while (lo < hi) {
        const mid = (lo + hi) >>> 1;
        if (items[mid].start <= time) lo = mid + 1;
        else hi = mid;
    }
    return lo - 1;
}

// Use speaker IDs, since different people can share a given name.
export function speakerLabel(seen, id, name) {
    name = name?.trim() || (id == null ? '' : Number(id) === -1 ? 'Unknown speaker' : 'Speaker ' + id);
    if (!name || /^(?:unknown(?: speaker)?|speaker[ _-]*\d+)$/i.test(name)) return name;
    const key = String(id ?? name);
    if (seen.has(key)) return name.split(/\s+/, 1)[0];
    seen.add(key);
    return name;
}

const endsSentence = text => /[.!?。！？؟]["'”’)]?$/.test(text);
const startsPassage = (count, sentenceEnded) => count >= 85 || (count >= 46 && sentenceEnded);

// A paragraph-only update must preserve the row's seek button and every
// passage boundary that a fresh render would create.
export function fitsPassage(row, words) {
    return words.length > 0 && row.querySelector('button[data-at]')?.dataset.at === String(words[0].start) &&
        !words.some((w, i) => i + 1 < words.length && startsPassage(i + 1, endsSentence(w.text)));
}

// Carry the matched prefix across turns (Knuth–Morris–Pratt). Grow the
// fallback table only as far as the transcript actually matches a paste.
function wordMatcher(q) {
    const first = q[0], fallback = [0], owners = [];
    let matched = 0, next = 0;
    function advance(length, c) {
        while (length && q[length] !== c) length = fallback[length - 1];
        return q[length] === c ? length + 1 : 0;
    }
    return (text, word, found) => {
        if (!matched && !text.includes(first)) return;
        // Use UTF-16 offsets just like String.indexOf, including case expansions.
        for (let i = 0; i < text.length; i++) {
            matched = advance(matched, text[i]);
            if (!matched) { next = 0; continue; }
            // A ring of word indices maps the last q.length units to the DOM,
            // even after falling back to a shorter overlapping prefix.
            owners[next++] = word;
            if (next === q.length) next = 0;
            if (matched === q.length) {
                found(owners[next], word);
                matched = next = 0; // Non-overlapping results.
            } else if (matched > fallback.length) {
                fallback.push(advance(fallback[matched - 2], text[i]));
            }
        }
    };
}

export function createPlayer(root, onTools, onEdit, standaloneReader) {
    root.classList.add('episode-player');
    // A long hidden transcript can retain 75 MiB. Without a memory hint, be
    // conservative on touch devices while keeping narrow desktop windows fast.
    const memory = navigator.deviceMemory;
    const enoughMemory = memory == null
        ? matchMedia('(pointer: fine) and (hover: hover)').matches
        : memory >= 8;
    // WebKit and Firefox currently rebuild skipped content at a cost to opening
    // Chapters. Interactivity support distinguishes engines that reuse layout.
    const retainLayout = enoughMemory && CSS.supports('interactivity: inert') && CSS.supports('content-visibility: hidden');
    root.classList.toggle('retain-transcript', retainLayout);
    root.innerHTML = `
    <audio preload="auto"></audio>
    <header class="mast">
        <div class="brand">${icon('wave')}Podcast Transcriber</div>
        <div class="actions">
            ${onTools ? '<button data-id="tools" title="Open episode and settings">' + icon('folder') + '<span>Open episode</span></button>' : ''}
            ${button('theme', 'Switch theme', 'moon')}
        </div>
    </header>
    <header class="identity">
        <div class="art">${icon('wave')}<img alt="" hidden></div>
        <div class="episode-text"><div class="meta"></div><h1></h1>
        <button data-id="notes">${icon('notes')}Episode notes</button>
        ${onEdit ? '<button data-id="edit" hidden>' + icon('pencil') + 'Edit episode</button>' : ''}</div>
    </header>
    <div class="notice" role="status" hidden></div>
    <nav aria-label="Episode sections">
        <button data-id="read" aria-pressed="true">Transcript</button>
        <button data-id="browse" aria-pressed="false">Chapters</button>
    </nav>
    <section class="chapters">
        <div class="section-head"><h2>Chapters</h2><span class="count"></span></div>
        <div class="chapter-list"></div>
    </section>
    <section class="transcript">
        <div class="section-head">
            <h2>Transcript</h2>
            <div class="find">${icon('search')}<input type="search" placeholder="Search transcript" aria-label="Search transcript">
                <div class="matches" hidden><span aria-live="polite"></span>${button('up','Previous match')}${button('down','Next match')}${button('clear','Clear search','close')}</div>
            </div>
            <button data-id="follow" aria-pressed="true" title="Keep the current passage in view">Follow <i></i></button>
        </div>
        <div class="reader" tabindex="0" aria-label="Episode transcript"></div>
    </section>
    <dialog class="notes" aria-label="Episode notes"><div><h2>Episode notes</h2>${button('close','Close notes')}</div><p></p></dialog>
    <dialog class="expanded" aria-label="Now playing">
        <div class="grabber"></div>
        <div class="drawer-head">${button('collapse','Close Now Playing','down')}<h2>Now playing</h2></div>
    </dialog>
    <footer class="bar-slot">
        <div class="deck" role="region" aria-label="Playback controls">
            <button class="track" data-id="expand" aria-label="Open Now Playing" title="Open Now Playing">
                <span class="art">${icon('wave')}<img alt="" hidden></span>
                <span class="track-text"><b></b><small></small></span>
            </button>
            <div class="transport">
                <div class="controls">
                    ${button('prev', 'Previous chapter')}${button('back', 'Back 15 seconds')}
                    ${button('play', 'Play')}${button('ahead', 'Forward 30 seconds')}${button('next', 'Next chapter')}
                </div>
                <div class="times">
                    <span>00:00</span>
                    <div class="timeline">
                        <div class="rail"></div><div class="pins"></div><i class="thumb"></i>
                        <input type="range" aria-label="Seek through episode" step="1" min="0" value="0">
                        <output hidden></output>
                    </div>
                    <span>−00:00</span>
                </div>
            </div>
            <div class="extras">
                <label class="rate" title="Playback speed"><span>1×</span><select aria-label="Playback speed">
                    ${[.5,.75,1,1.1,1.25,1.5,1.75,2,2.5,3].map(r => `<option ${r === 1 ? 'selected' : ''} value="${r}">${r}×</option>`).join('')}
                </select></label>
                <div class="volume">${button('sound', 'Mute')}<input aria-label="Volume" type="range" min="0" max="1" value="1" step=".01"></div>
                ${button('enlarge','Expand player','up')}
            </div>
        </div>
    </footer>`;
    const $ = selector => root.querySelector(selector);
    const btn = id => $(`[data-id="${id}"]`);
    const audio = $('audio'), reader = $('.reader'), list = $('.chapter-list');
    const seek = $('.timeline input'), hover = $('output');
    const search = $('.find input'), matches = $('.matches');
    let entries = [], chapters = [], show = '', duration = 0, resumeFollow = false;
    let active = -1, chapter = -1, follow = true, hits = [], hit = -1, frame;
    let compact;
    const activeTarget = () => compact ? compact.active : entries[active]?.el;
    let dark = false;
    function theme() {
        root.classList.toggle('dark', dark);
        btn('theme').innerHTML = icon(dark ? 'sun' : 'moon');
    }
    theme();
    btn('theme').onclick = () => { dark = !dark; theme(); };
    if (onTools) btn('tools').onclick = onTools;
    if (onEdit) btn('edit').onclick = onEdit;
    btn('notes').onclick = () => $('.notes').showModal();
    btn('close').onclick = () => $('.notes').close();
    $('.notes').onclick = e => { if (e.target === $('.notes')) $('.notes').close(); };

    let releaseTimer;
    function tab(browse) {
        // Retain layout only for short visits. Let the browser apply the change
        // on its next render, including when a background tab resumes.
        if (retainLayout) {
            clearTimeout(releaseTimer);
            if (browse) releaseTimer = setTimeout(() => root.classList.remove('retain-transcript'), 15000);
            else root.classList.add('retain-transcript');
        }
        root.classList.toggle('browsing', browse);
        btn('read').setAttribute('aria-pressed', !browse);
        btn('browse').setAttribute('aria-pressed', browse);
        if (!browse && follow) reveal(activeTarget());
        if (browse) reveal(chapters[chapter]?.el, list);
    }
    btn('read').onclick = () => tab(false);
    btn('browse').onclick = () => tab(true);

    // Both layouts use the same audio element, controls, and keyboard focus targets.
    const drawer = $('.expanded'), deck = $('.deck');
    function expand() {
        drawer.append(deck);
        btn('expand').disabled = true;
        drawer.showModal();
        btn('collapse').focus();
    }
    btn('expand').onclick = btn('enlarge').onclick = expand;
    btn('collapse').onclick = () => drawer.close();
    drawer.onclick = e => {
        const bounds = drawer.getBoundingClientRect();
        if (e.target === drawer && (e.clientY < bounds.top || e.clientX < bounds.left || e.clientX > bounds.right))
            drawer.close();
    };
    let dragY = null;
    drawer.onpointerdown = e => {
        if (!e.isPrimary || e.button !== 0 || e.target.closest('button, input, select')) return;
        if (!e.target.closest('.grabber, .drawer-head')) return;
        dragY = e.clientY;
        drawer.setPointerCapture(e.pointerId);
    };
    drawer.onpointermove = e => {
        if (dragY !== null && e.isPrimary) drawer.style.translate = '0 ' + Math.max(0, e.clientY - dragY) + 'px';
    };
    drawer.onpointercancel = drawer.onpointerup = e => {
        if (dragY === null || !e.isPrimary) return;
        if (e.type === 'pointerup' && e.clientY - dragY > 65) drawer.close();
        drawer.style.translate = '';
        dragY = null;
    };
    drawer.onclose = () => {
        dragY = null;
        drawer.style.translate = '';
        $('.bar-slot').append(deck);
        btn('expand').disabled = false;
        btn('expand').focus();
    };

    const track = $('.timeline'), elapsed = $('.times span'), remaining = $('.times span:last-child');
    let preview = null;
    function position(time) {
        const percent = duration ? Math.min(100, time / duration * 100) : 0;
        track.style.setProperty('--position', percent + '%');
        if (elapsed.textContent !== clock(time)) elapsed.textContent = clock(time);
        const left = '−' + clock(duration - time);
        if (remaining.textContent !== left) remaining.textContent = left;
        seek.setAttribute('aria-valuetext', clock(time) + ' of ' + clock(duration));
    }
    function timeline() {
        seek.max = duration;
        seek.disabled = !duration;
        $('.pins').replaceChildren();
        for (const c of chapters) {
            if (!c.start || !duration) continue;
            const pin = document.createElement('i');
            if (c.start >= duration) continue;
            pin.style.left = (100 * c.start / duration) + '%';
            $('.pins').append(pin);
        }
        position(preview ?? audio.currentTime);
    }
    let keepReadingPosition = false;
    audio.onloadedmetadata = () => {
        if (Number.isFinite(audio.duration)) duration = audio.duration;
        timeline();
        sync(!keepReadingPosition);
        keepReadingPosition = false;
    };
    seek.oninput = () => { preview = Number(seek.value); position(preview); };
    seek.onchange = () => {
        hover.hidden = true;
        const time = Number(seek.value);
        preview = null;
        jump(time, false);
    };
    seek.onpointercancel = seek.onblur = () => { preview = null; sync(); };
    seek.onpointermove = e => {
        const frac = Math.max(0, Math.min(1, e.offsetX / seek.clientWidth));
        const time = duration * frac;
        hover.textContent = clock(time) + (chapters.length ? ' · ' + (chapters[findTime(chapters, time)]?.title || '') : '');
        hover.hidden = false;
        hover.style.left = Math.max(0, Math.min(seek.clientWidth - hover.offsetWidth, frac * seek.clientWidth - hover.offsetWidth/2)) + 'px';
    };
    seek.onpointerleave = () => { hover.hidden = true; };
    function reveal(el, pane = reader, center = false, retries = 2) {
        if (!el || pane.checkVisibility?.() === false || !pane.clientHeight) return;
        if (pane === reader) compact?.prepare(el);
        const rect = el.getBoundingClientRect();
        const top = rect.top - pane.getBoundingClientRect().top;
        if (center || top < 18 || top + rect.height > pane.clientHeight - 30) {
            pane.scrollTop += top - pane.clientHeight * .32;
            if (pane === reader && retries)
                compact?.recheck(() => reveal(el, reader, false, retries - 1));
        }
    }
    function following(value) {
        follow = value;
        btn('follow').setAttribute('aria-pressed', follow);
        if (follow) reveal(activeTarget(), reader, true);
    }
    btn('follow').onclick = () => following(!follow);
    for (const event of ['wheel','touchmove']) reader.addEventListener(event, () => following(false), { passive: true });
    reader.onkeydown = e => {
        if (['PageUp','PageDown','ArrowUp','ArrowDown','Home','End'].includes(e.key)) following(false);
    };
    function showChapter(item) {
        $('.track-text small').textContent = [item?.ad && 'Ad', item?.title, show].filter(Boolean).join(' · ');
    }
    function sync(force = false) {
        const time = audio.currentTime;
        if (preview === null) {
            seek.value = time;
            position(time);
        }
        const ci = findTime(chapters, time);
        if (ci !== chapter || force) {
            chapters[chapter]?.el.removeAttribute('aria-current');
            chapter = ci;
            showChapter(chapters[ci]);
            chapters[ci]?.el.setAttribute('aria-current','true');
            reveal(chapters[ci]?.el, list);
            btn('prev').hidden = btn('next').hidden = !chapters.length;
            btn('next').disabled = ci >= chapters.length - 1;
        }
        const idx = findTime(entries, time);
        if (idx !== active || force) {
            const entry = entries[idx];
            if (compact) compact.activate(entry);
            else {
                entries[active]?.el.classList.remove('now');
                entries[active]?.sentence.classList.remove('current');
                entry?.el.classList.add('now');
                entry?.sentence.classList.add('current');
            }
            active = idx;
            if ((follow || force) && !document.activeElement?.matches('.reader input, .reader textarea'))
                reveal(activeTarget(), reader, force);
            if (force && idx < 0) reader.scrollTop = 0;
        }
    }
    function status(message = '') {
        $('.notice').hidden = !message;
        $('.notice').textContent = message;
    }
    function play() {
        audio.play().catch(err => {
            if (err.name !== 'AbortError') status('Audio could not play. Try reloading the episode.');
        });
    }
    function jump(seconds, start = true) {
        audio.currentTime = Math.max(0, Math.min(seconds, duration));
        sync(true);
        if (start) play();
    }
    function playState() {
        cancelAnimationFrame(frame);
        const paused = audio.paused;
        btn('play').innerHTML = icon(paused ? 'play' : 'pause');
        btn('play').title = paused ? 'Play' : 'Pause';
        btn('play').setAttribute('aria-label', btn('play').title);
        root.classList.toggle('playing', !paused);
        let last = 0;
        function tick(now) {
            if (now-last > 65) { sync(); last = now; }
            if (!audio.paused) frame = requestAnimationFrame(tick);
        }
        if (!paused) frame = requestAnimationFrame(tick);
        sync();
    }
    audio.onplay = audio.onpause = audio.onended = playState;
    audio.onseeked = () => sync();
    audio.onerror = () => status('This audio could not be loaded.');
    btn('play').onclick = () => audio.paused ? play() : audio.pause();
    btn('prev').onclick = () => {
        const current = chapters[chapter]?.start ?? 0;
        jump(audio.currentTime - current > 3 ? current : chapters[chapter-1]?.start ?? 0, false);
    };
    btn('next').onclick = () => jump(chapters[chapter+1]?.start ?? duration, false);
    btn('back').onclick = () => jump(audio.currentTime - 15, false);
    btn('ahead').onclick = () => jump(audio.currentTime + 30, false);
    $('.rate select').onchange = e => {
        audio.defaultPlaybackRate = audio.playbackRate = Number(e.target.value);
        $('.rate span').textContent = e.target.value + '×';
    };
    btn('sound').onclick = () => {
        if (!audio.volume) { audio.volume = 1; audio.muted = false; }
        else audio.muted = !audio.muted;
    };
    $('.volume input').oninput = e => { audio.muted = false; audio.volume = Number(e.target.value); };
    audio.onvolumechange = () => {
        const off = audio.muted || !audio.volume;
        btn('sound').innerHTML = icon(off ? 'mute' : 'sound');
        btn('sound').title = off ? 'Unmute' : 'Mute';
        btn('sound').setAttribute('aria-label', btn('sound').title);
        $('.volume input').value = off ? 0 : audio.volume;
    };
    document.addEventListener('keydown', e => {
        if (root.hidden || $('.notes').open || drawer.open) return;
        if (e.target.closest('input,textarea,select,button,dialog') || e.ctrlKey || e.metaKey || e.altKey) return;
        if (e.key === ' ') { e.preventDefault(); btn('play').click(); }
    });

    function showCount() {
        $('.matches span').textContent = hits.length ? (hit+1) + '/' + hits.length : 'No matches';
        btn('up').disabled = btn('down').disabled = !hits.length;
    }
    function showHit(step) {
        if (hits.length) {
            hits[hit]?.classList?.remove('selected');
            hit = (hit + step + hits.length) % hits.length;
            const target = hits[hit];
            const selected = compact?.select(target.el ? target : null);
            target.classList?.add('selected');
            reveal(selected || target, reader, true);
        }
        showCount();
    }

    const precedes = (a, b) => a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING;
    const query = () => search.value.trim().toLowerCase().replace(/\s+/g, ' ');
    // Retain the index only while a search is open.
    // Offsets are in the normalized string (lowercasing can change length).
    let searchIndex = null, voices = null;
    function indexWords() {
        let text = '';
        const starts = new Uint32Array(entries.length);
        for (let i = 0; i < entries.length; i++) {
            const { before, el, from, to } = entries[i];
            if (text && before) text += ' ';
            starts[i] = text.length;
            text += (compact ? el.firstChild.substringData(from, to-from) : el.textContent).toLowerCase().replace(/\s+/g, ' ');
        }
        return { text, starts };
    }
    function indexLabels(node) {
        return Array.from(node.querySelectorAll('.voice'), label => [label, label.title.toLowerCase()]);
    }
    const marked = [];
    function mark(el) {
        // Multiple occurrences in one word count separately but share a highlight.
        if (el === marked[marked.length - 1]) return;
        el.classList.add('match');
        marked.push(el);
    }
    let searchState = null;
    function scan(first, labels) {
        const { q, consume } = searchState;
        const added = [];
        function found(start, end) {
            added.push(entries[start].el);
            for (let i = Math.max(start, searchState.markedUntil); i <= end; i++)
                mark(entries[i].el);
            searchState.markedUntil = end + 1;
        }
        if (first) {
            for (let i = first; i < entries.length; i++) {
                const { before, el } = entries[i];
                if (i && before) consume(' ', i, found);
                consume(el.textContent.toLowerCase().replace(/\s+/g, ' '), i, found);
            }
        } else {
            const { text, starts } = searchIndex ??= indexWords();
            let i = 0, end = 0;
            for (let pos = text.indexOf(q); pos >= 0; pos = text.indexOf(q, pos+q.length)) {
                // Jump directly to sparse hits even near the end of a long episode.
                let hi = starts.length;
                while (i + 1 < hi) {
                    const mid = (i + hi) >>> 1;
                    if (starts[mid] <= pos) i = mid;
                    else hi = mid;
                }
                added.push(compact ? entries[i] : entries[i].el);
                end = pos + q.length;
                for (let j = i; j < starts.length && starts[j] < end; j++) {
                    if (compact) compact.match(entries[j]);
                    else mark(entries[j].el);
                }
            }
            // Only an unmatched suffix shorter than q can start a future hit.
            // Keep its word offsets, even if the suffix begins mid-word.
            const cut = Math.max(end, text.length - q.length + 1);
            // Seed the live matcher from only the unmatched end of the indexed scan.
            if (!compact && cut < text.length) {
                let suffix = starts.length - 1;
                while (suffix > 0 && starts[suffix] > cut) suffix--;
                for (let j = suffix; j < starts.length; j++)
                    consume(text.slice(Math.max(cut, starts[j]), starts[j + 1]), j, found);
            }
        }

        const wordHits = added.length;
        for (const [label, title] of labels) {
            if (title.includes(q)) {
                mark(label);
                added.push(label);
            }
        }
        if (wordHits && added.length > wordHits)
            added.sort((a, b) => {
                const first = a.el ?? a, second = b.el ?? b;
                return first === second ? 0 : precedes(first, second) ? -1 : 1;
            });
        return added;
    }
    function extendSearch(first, labels) {
        const added = scan(first, labels);
        if (!added.length) return;
        // Only the first hit can span the boundary and precede old speaker hits.
        let at = hits.length;
        while (at && precedes(added[0], hits[at-1])) at--;
        if (at < hits.length) {
            hits.splice(at, 0, added.shift());
            if (at <= hit) hit++;
        }
        for (const el of added) hits.push(el);
        if (hit < 0) showHit(1);
        else showCount();
    }
    function find(preserveSelection = false) {
        compact?.clear();
        for (const el of marked) el.classList.remove('match','selected');
        marked.length = 0;
        const q = query();
        // A rename can insert speaker hits before a word with several matches.
        const keep = preserveSelection && q === searchState?.q ? hits[hit] : null;
        const occurrence = keep ? hit - hits.indexOf(keep) : 0;
        hits = [];
        hit = -1;
        searchState = q ? { q, value: search.value, consume: wordMatcher(q), markedUntil: 0 } : null;
        if (q && matches.hidden) resumeFollow = follow;
        if (!q && !matches.hidden && resumeFollow) following(true);
        matches.hidden = !q;
        if (!q) {
            searchIndex = voices = null;
            return;
        }
        following(false);
        hits = scan(0, voices ??= indexLabels(reader));
        const previous = keep ? hits.indexOf(keep) : -1;
        if (previous >= 0) hit = previous + occurrence - 1;
        showHit(1);
    }
    search.oninput = () => find();
    search.onkeydown = e => {
        if (e.key === 'Enter') showHit(e.shiftKey ? -1 : 1);
        if (e.key === 'Escape') btn('clear').click();
    };
    btn('clear').onclick = () => { search.value = ''; find(); search.focus(); };
    btn('up').onclick = () => showHit(-1);
    btn('down').onclick = () => showHit(1);

    const seen = new Set();
    function labelVoice(label, id, name) {
        label.textContent = speakerLabel(seen, id, name);
        label.title = name?.trim() || label.textContent;
    }
    function appendWord(paragraph, sentence, w, destination) {
        const append = compact?.appendWord ?? appendSpan;
        sentence = append(paragraph, sentence, w, destination);
        return endsSentence(w.text) ? null : sentence;
    }

    function appendSpan(paragraph, sentence, w, destination) {
        if (!sentence) {
            sentence = document.createElement('span');
            paragraph.append(sentence);
        }
        const el = document.createElement('span');
        el.textContent = w.text;
        el.dataset.at = w.start;
        el.title = 'Play from ' + clock(w.start);
        const before = w.before ?? ' ';
        if (sentence.firstChild || sentence.previousSibling) sentence.append(before);
        else paragraph.dataset.before = before;
        sentence.append(el);
        destination.push({ start: w.start, before, el, sentence });
        return sentence;
    }

    // Keep playback and search attached to the words when a passage changes.
    function replacePassage(paragraph, words) {
        const first = entries.findIndex(entry => paragraph.contains(entry.el));
        const count = paragraph.querySelectorAll('[data-at]').length;
        // A detached or rebuilt paragraph no longer identifies an entry
        // range. Never splice at -1 or replace unrelated playback entries.
        if (first < 0 || !count || !paragraph.contains(entries[first + count - 1]?.el)) return false;
        const updated = [];
        let sentence = null;
        paragraph.replaceChildren();
        for (const w of words) sentence = appendWord(paragraph, sentence, w, updated);
        entries[active]?.el.classList.remove('now');
        entries[active]?.sentence.classList.remove('current');
        entries = entries.slice(0, first).concat(updated, entries.slice(first + count));
        searchIndex = null;
        active = -1;
        sync();
        if (searchState || search.value) find();
        return true;
    }

    function appendTurns(turns) {
        const first = entries.length;
        const frag = document.createDocumentFragment();
        for (const [index, t] of turns.entries()) {
            if (!t.words?.length) continue;
            let row, paragraph, sentence, count = 0;
            for (const w of t.words) {
                if (!row || startsPassage(count, !sentence)) {
                    row = document.createElement('article');
                    if (!compact) row.dataset.turn = index;
                    const ts = document.createElement('button');
                    ts.disabled = deck.hidden;
                    ts.textContent = clock(w.start);
                    ts.dataset.at = w.start;
                    ts.title = 'Play from ' + ts.textContent;
                    const body = document.createElement('div');
                    const speaker = document.createElement('strong');
                    labelVoice(speaker, t.speaker, t.speaker_name);
                    if (!compact) speaker.dataset.speaker = t.speaker;
                    speaker.className = 'voice v' + (Number(t.speaker) % 4);
                    if (speaker.textContent) body.append(speaker);
                    if (t.is_ad) {
                        const badge = document.createElement('small');
                        badge.className = 'ad-label';
                        badge.textContent = 'Ad';
                        body.append(badge);
                    }
                    paragraph = document.createElement('p');
                    body.append(paragraph);
                    row.append(ts, body);
                    if (compact) compact.appendRow(frag, row);
                    else frag.append(row);
                    count = 0;
                    sentence = null;
                }
                sentence = appendWord(paragraph, sentence, w, entries);
                count++;
            }
        }
        // A restored input value may have changed without an input event.
        const value = search.value;
        const labels = first && value === searchState?.value ? indexLabels(frag) : null;
        reader.append(frag);
        searchIndex = voices = null;
        if (labels) extendSearch(first, labels);
        else if (searchState || value.trim()) find();
        sync();
    }
    reader.onclick = e => {
        if (!audio.hasAttribute('src')) return;
        const word = e.target.closest(root.classList.contains('editing') ? 'button[data-at]' : '[data-at]');
        const time = word ? Number(word.dataset.at) : compact?.wordAt(e)?.start;
        if (time != null && !window.getSelection()?.toString()) {
            following(true);
            jump(time);
        }
    };
    function transcript(turns = [], empty = 'Waiting for transcript…') {
        seen.clear();
        entries = [];
        marked.length = 0;
        active = -1;
        reader.replaceChildren();
        if (!turns.length) {
            const msg = document.createElement('p');
            msg.className = 'empty';
            msg.textContent = empty;
            reader.append(msg);
        }
        appendTurns(turns);
    }
    function chapterText(row, item) {
        if (row.title !== item.title) {
            row.title = item.title;
            row.label.textContent = item.title;
            if (row === chapters[chapter]) showChapter(row);
        }
        if (row.summary !== item.summary) {
            row.summary = item.summary;
            const summary = row.label.nextElementSibling;
            if (item.summary) {
                const el = summary || document.createElement('small');
                el.textContent = item.summary;
                if (!summary) row.label.after(el);
            } else summary?.remove();
        }
    }
    function setChapters(items, empty = 'Waiting for chapters…', editRow) {
        // Titles stream into existing objects. Only reuse ordinary rows with
        // unchanged seek targets and badges. Editor rows own their own inputs.
        if (!editRow && items.length && items.length === chapters.length &&
            list.children.length === items.length && chapters.every((row, i) =>
                row.item === items[i] && row.start === items[i].startTime && row.ad === items[i].is_ad &&
                row.el === list.children[i] && row.el.contains(row.label))) {
            chapters.forEach((row, i) => chapterText(row, items[i]));
            return;
        }
        chapter = -1;
        list.replaceChildren();
        $('.count').textContent = items.length || '';
        chapters = items.map(item => {
            if (editRow) {
                const el = editRow(item, () => jump(item.startTime));
                list.append(el);
                return { start: item.startTime, title: item.title, ad: item.is_ad, el };
            }
            const el = document.createElement('button');
            const body = document.createElement('div');
            const label = document.createElement('b');
            if (item.is_ad) {
                const badge = document.createElement('span');
                badge.className = 'ad-label';
                badge.textContent = 'Ad';
                body.append(badge);
            }
            body.append(label);
            const row = { item, start: item.startTime, ad: item.is_ad, el, label };
            chapterText(row, item);
            const time = document.createElement('time');
            time.textContent = clock(Math.round(item.startTime));
            el.append(time, body);
            el.onclick = () => { tab(false); following(true); jump(item.startTime); };
            list.append(el);
            return row;
        });
        if (!items.length) {
            const msg = document.createElement('p');
            msg.className = 'empty';
            msg.textContent = empty;
            list.append(msg);
        }
        timeline();
        sync();
    }
    function attachMedia({ src, art }, preservePosition = true) {
        keepReadingPosition = preservePosition;
        deck.hidden = btn('play').disabled = list.inert = !src;
        if (preservePosition) {
            for (const ts of reader.querySelectorAll('button[data-at]')) ts.disabled = false;
        }
        if (src) audio.src = src;
        else {
            audio.removeAttribute('src');
            audio.load();
        }
        for (const image of root.querySelectorAll('.art img')) {
            image.hidden = !art;
            image.onerror = () => { image.hidden = true; };
            if (art) image.src = art;
            else image.removeAttribute('src');
        }
    }
    function load(data) {
        if (onEdit) btn('edit').hidden = true;
        audio.pause();
        duration = data.duration || 0;
        preview = null;
        show = data.show || '';
        $('.track-text b').textContent = data.title;
        status();
        search.value = '';
        searchState = null;
        matches.hidden = true;
        hits = [];
        attachMedia(data, false);
        $('h1').textContent = data.title;
        document.title = data.title + ' · Podcast Transcriber';
        $('.meta').replaceChildren();
        for (const value of [data.show, data.number && 'Episode ' + data.number, data.date].filter(Boolean)) {
            const part = document.createElement('span');
            part.textContent = value;
            $('.meta').append(part);
        }
        btn('notes').hidden = !data.notes;
        $('.notes p').textContent = data.notes || '';
        compact = standaloneReader?.(reader, data.turns || [], clock, () => {
            if (follow) reveal(activeTarget());
            else if (hits[hit]) reveal(compact.selected || hits[hit]);
        });
        transcript(data.turns);
        chapters = []; // Even identical chapter objects need new pins for a new duration.
        setChapters(data.chapters || []);
        following(true);
        reader.scrollTop = list.scrollTop = 0;
        tab(false);
        sync(true);
    }
    return {
        load, attachMedia, transcript, setChapters, status, replacePassage,
        renameChapter(start, title) {
            const item = chapters.find(c => c.start === start);
            if (!item) return;
            item.title = title;
            if (chapters[chapter] === item) showChapter(item);
        },
        enableEditing() { if (onEdit) btn('edit').hidden = false; },
        setSpeakerNames(speakers) {
            // Keep existing word nodes, the current search hit and playback focus.
            seen.clear();
            for (const label of reader.querySelectorAll(".voice")) {
                const id = Number(label.dataset.speaker);
                labelVoice(label, id, speakers.get(id)?.name ?? label.title);
            }
            voices = null;
            if (searchState || search.value) find(true);
        },
        append(turn) {
            if (reader.firstElementChild?.classList.contains('empty')) reader.firstElementChild.remove();
            appendTurns([turn]);
        },
        pause() { audio.pause(); },
        refresh() { sync(true); }
    };
}
