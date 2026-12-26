// Only bundled into completed, standalone exports. Leave text in the document
// for browser find, native selection/copy, and assistive technology. The only
// live word ranges needed during playback are the current sentence and word.
function compactReader(reader, turns, clock, onResize) {
    if (!CSS.highlights || !window.Highlight ||
        !(document.caretPositionFromPoint || document.caretRangeFromPoint) ||
        turns.reduce((n, turn) => n + (turn.words?.length || 0), 0) < 5000) return null;

    reader.classList.add('compact');
    // Limit deferred layout to Chromium. Gecko can omit skipped passages
    // from immediate native copy, and WebKit can leave a native find offscreen.
    const defer = !!window.chrome && CSS.supports('content-visibility: auto');
    const groups = [], skipped = new Set();
    let width, destination;
    new ResizeObserver(() => {
        if (!reader.clientWidth) return;
        if (groups.length && width !== reader.clientWidth) {
            width = reader.clientWidth;
            // Estimate the yet-unseen groups at this width. The browser remembers
            // their actual heights once visited. Measure only the first paragraph.
            const sample = reader.querySelector('p');
            const style = getComputedStyle(sample);
            const chars = sample.clientWidth / (parseFloat(style.fontSize) * .5);
            const line = parseFloat(style.lineHeight);
            for (const group of groups) {
                let height = 0;
                for (const row of group.children) {
                    const length = row.querySelector('p').firstChild.length;
                    height += 44 + line * Math.ceil(length / chars);
                }
                const estimate = Math.round(height) + 'px';
                group.style.containIntrinsicBlockSize = 'auto ' + estimate;
                // Chromium can keep a visited group's old height across width
                // changes. Override it only while that group is skipped.
                if (group !== destination && skipped.has(group)) group.style.height = estimate;
            }
        }
        onResize();
    }).observe(reader);
    // A hit near the end of a long skipped group can lie beyond its estimated
    // height. A Range can then report a visible position while Chromium still
    // paints the next group there. Lay out just the destination before measuring.
    function prepare(target) {
        if (!defer) return;
        const el = target.startContainer?.parentElement ?? target;
        const group = el.closest('article').parentElement;
        if (group === destination) return;
        destination?.classList.remove('destination');
        destination = group;
        group.style.height = '';
        group.classList.add('destination');
    }

    // After a remote jump, Chromium first lays out neighboring groups and
    // then applies scroll anchoring. Both can take a frame. Check after both
    // have painted, unless a newer jump or manual input has taken over.
    let pending;
    function cancel() { cancelAnimationFrame(pending); }
    function recheck(callback) {
        if (!defer) return;
        cancel();
        let frames = 3;
        function check() {
            if (--frames) pending = requestAnimationFrame(check);
            else callback();
        }
        pending = requestAnimationFrame(check);
    }
    for (const event of ['wheel', 'touchmove', 'pointerdown', 'keydown'])
        reader.addEventListener(event, cancel, { passive: true });

    const paragraphs = new WeakMap();
    const marks = {};
    for (const name of ['current', 'match', 'now', 'selected', 'hover-word']) {
        marks[name] = new Highlight();
        CSS.highlights.set(name, marks[name]);
    }

    function appendRow(frag, row) {
        // Defer layout in small groups. One display lock per *row* costs
        // considerably more memory; a very large group makes seeks expensive.
        if (!defer) return frag.append(row);
        if (!frag.lastChild || frag.lastChild.childElementCount === 12) {
            const group = document.createElement('div');
            group.addEventListener('contentvisibilityautostatechange', e => {
                if (e.skipped) skipped.add(group);
                else {
                    skipped.delete(group);
                    group.style.height = '';
                }
            });
            groups.push(group);
            frag.append(group);
        }
        frag.lastChild.append(row);
    }

    function appendWord(el, sentence, w, entries) {
        if (!el.firstChild) {
            el.append(document.createTextNode(''));
            paragraphs.set(el, []);
        }
        const node = el.firstChild;
        const before = w.before ?? ' ';
        sentence ??= { from: node.length };
        if (paragraphs.get(el).length) node.appendData(before);
        const from = node.length;
        node.appendData(w.text);
        sentence.to = node.length;
        const entry = { start: w.start, el, before, from, to: node.length, sentence };
        paragraphs.get(el).push(entry);
        entries.push(entry);
        return sentence;
    }

    function range({ el, from, to }, r = document.createRange()) {
        r.setStart(el.firstChild, from);
        r.setEnd(el.firstChild, to);
        return r;
    }

    function mark(name, r) {
        marks[name].clear();
        if (r) marks[name].add(r);
        return r;
    }

    let current;
    function activate(entry) {
        current?.classList.remove('speaking');
        current = entry?.el.closest('article');
        current?.classList.add('speaking');
        mark('current', entry && range({ el: entry.el, ...entry.sentence }));
        return mark('now', entry && range(entry));
    }

    function wordAt({ target, clientX: x, clientY: y }) {
        const words = paragraphs.get(target);
        if (!words) return;
        const caret = document.caretPositionFromPoint?.(x, y) ?? document.caretRangeFromPoint?.(x, y);
        if ((caret?.offsetNode ?? caret?.startContainer) !== target.firstChild) return;
        const offset = caret.offset ?? caret.startOffset;
        // At a bidi boundary the caret can be on the opposite end of a run.
        // Try its logical neighbors first, then the painted boxes in this one
        // paragraph (at most 85 words). Whitespace must not start playback.
        const probe = document.createRange();
        const contains = w => [...range(w, probe).getClientRects()].some(r =>
            x >= r.left && x <= r.right && y >= r.top && y <= r.bottom);
        return words.find(w => w.from <= offset && offset <= w.to && contains(w)) ?? words.find(contains);
    }

    let hovered;
    function hover(entry) {
        if (hovered === entry) return;
        hovered?.el.removeAttribute('title');
        hovered = entry;
        if (entry) entry.el.title = 'Play from ' + clock(entry.start);
        mark('hover-word', entry && range(entry));
    }
    reader.onmousemove = e => hover(wordAt(e));
    reader.onmouseleave = () => hover();
    reader.onscroll = () => hover();

    return {
        appendRow, appendWord, activate, wordAt, prepare, recheck,
        get active() { return marks.now.values().next().value; },
        get selected() { return marks.selected.values().next().value; },
        clear() { cancel(); marks.match.clear(); marks.selected.clear(); },
        match(entry) { marks.match.add(range(entry)); },
        select(entry) { return mark('selected', entry && range(entry)); }
    };
}
