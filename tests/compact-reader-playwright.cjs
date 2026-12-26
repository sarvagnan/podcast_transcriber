// Run after make -C podcast_core native. Requires ffmpeg, the pipeline Python
// environment and Playwright. Set PW_BROWSER=firefox or webkit for other engines.
const assert = require('node:assert/strict');
const { execFileSync } = require('node:child_process');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const browserType = require(process.env.PW || 'playwright')[process.env.PW_BROWSER || 'chromium'];

const mixed = ['Start', 'אבג', 'דהו', 'café', '👩🏽‍💻', 'مرحبا', 'بالجميع', 'turn', 'טוב', '123', '✨', '🇨🇦'];

function testTurns() {
    return Array.from({length: 180}, (_, i) => {
        const words = Array.from({length: 50}, (_, j) => ({
            text: j === 0 ? 'Passage' + i : j === 49 ? 'finish.' : j === 9 ? 'stop.' : 'word' + j,
            start: i * 10 + j / 5, end: i * 10 + (j + 1) / 5,
        }));
        if (i === 0) words.splice(1, 2, {...words[1], text: '東京'}, {...words[2], text: '駅', before: ''});
        if (i === 0) mixed.forEach((text, j) => { words[10 + j].text = text; });
        const text = words.map((w, j) => (j ? w.before ?? ' ' : '') + w.text).join('');
        return {speaker: i % 2, speaker_name: i % 2 ? 'Alex Green' : 'Ada Brown',
            start: i * 10, end: i * 10 + 10, is_ad: i === 1, words, text};
    });
}

function build(dir, turns) {
    const base = path.join(dir, 'base');
    fs.mkdirSync(base, {recursive: true});
    fs.writeFileSync(path.join(base, 'corrected.json'), JSON.stringify({
        context: {episode: {title: 'Test'}, show: {title: 'Example'}}, turns,
    }));
    fs.writeFileSync(path.join(base, 'chapters.json'), JSON.stringify({chapters: [
        {title: 'Opening', startTime: 0}, {title: 'Second', startTime: 1200},
    ]}));
    if (!fs.existsSync(path.join(dir, 'episode.mp3'))) {
        execFileSync('ffmpeg', ['-v', 'error', '-f', 'lavfi', '-i', 'anullsrc=r=8000:cl=mono',
            '-t', '6400', '-b:a', '8k', path.join(dir, 'episode.mp3')]);
    }
    execFileSync(process.env.PYTHON || 'python3', ['-m', 'pipeline.build_player', dir, path.join(dir, 'player')],
        {cwd: path.resolve(__dirname, '..')});
    return pathToFileURL(path.join(dir, 'player/index.html')).href;
}

// The sequence matters. Visited groups remember their old size across resizes.
// With a two-frame retry, the search for row 597 and the seek to row 119
// landed offscreen once Chromium applied scroll anchoring.
function stressTurns(uneven) {
    const prose = ('our first conversation about computers was only a beginning and today we return to the story ' +
        'where two friends are going across town with many new questions about what they saw on the way home after lunch').split(' ');
    return Array.from({length: 640}, (_, i) => {
        const tokens = Array.from({length: 40}, (_, j) => prose[j % prose.length]);
        tokens[0] = 'row' + String(i).padStart(4, '0');
        tokens[1] = 'start';
        tokens[3] = 'anchor' + i + 'x';
        tokens[8] = 'sequence';
        tokens[9] = 'number' + i + 'y';
        tokens[15] = 'period.';
        tokens[28] = 'beyond' + i + 'z';
        tokens[39] = 'last' + i + 'x.';
        if (uneven && i % 36 < 12) tokens.length = 6;
        else if (uneven && (i % 36 < 24 || i >= 624)) {
            for (let j = 11; j < tokens.length; j++) if (j !== 28) tokens[j] = 'longer_than_average_word';
        }
        const words = tokens.map((text, j) => ({text, start: i * 10 + j / 4, end: i * 10 + (j + 1) / 4}));
        return {speaker: i % 2, speaker_name: i % 2 ? 'Tina Crow' : 'Jun Gold', is_ad: i % 62 === 31,
            start: i * 10, end: i * 10 + 10, words, text: tokens.join(' ')};
    });
}

async function jumps(browser, url, uneven) {
    const page = await browser.newPage({viewport: {width: 1280, height: 760}});
    await page.context().setOffline(true);
    await page.goto(url);
    await page.evaluate(() => document.fonts.ready);
    const search = page.getByRole('searchbox');
    const reader = page.locator('.reader');
    assert.ok(await reader.locator(':scope > div > article').count(), 'expected deferred Chromium groups');
    const frames = n => page.evaluate(async n => {
        for (let i = 0; i < n; i++) await new Promise(requestAnimationFrame);
    }, n);
    const checkTarget = async (name, expected) => {
        await frames(8);
        const actual = await page.evaluate(name => {
            const range = [...CSS.highlights.get(name)][0];
            const box = range.getBoundingClientRect();
            const node = document.elementFromPoint(box.left + 2, box.top + box.height / 2);
            return {text: range.toString(), visible: node === range.startContainer.parentElement};
        }, name);
        assert.deepEqual(actual, {text: expected, visible: true}, name + ' ' + expected + ' at ' + page.viewportSize().width);
    };
    await frames(4);
    for (const width of uneven ? [390] : [390, 1280, 560]) {
        await page.setViewportSize({width, height: 740});
        await frames(5);
        for (const i of [611, 455, 131, 4, 597, 319, 639, 0]) {
            const term = uneven ? 'anchor' + i + 'x' : 'beyond' + i + 'z';
            await search.fill(term);
            await checkTarget('selected', term);
        }
        if (uneven) break;
        await search.press('Escape');
        await frames(3);
        for (const i of [585, 1, 342, 631, 204, 119, 409, 200]) {
            await page.locator('audio').evaluate((audio, i) => { audio.currentTime = i * 10 + 7.07; }, i);
            await page.waitForFunction(() => !document.querySelector('audio').seeking);
            await checkTarget('now', 'beyond' + i + 'z');
        }
        await reader.evaluate(el => { el.scrollTop = el.scrollHeight; });
        await frames(12);
    }
    await page.close();
}

async function textInput(page, reader, mark, settle) {
    const p = reader.locator('p').first();
    await reader.focus();
    await page.keyboard.press('ControlOrMeta+a');
    assert.equal(await page.evaluate(() => getSelection().toString().match(/Passage\d+/g)?.length), 180);
    await page.evaluate(() => getSelection().removeAllRanges());

    // Probe glyph edges as well as centers. At a bidi boundary the reported
    // caret can be several words away from the visible letter.
    const point = (text, fraction) => p.evaluate((el, [text, fraction]) => {
        const start = el.textContent.indexOf(text);
        const r = document.createRange();
        r.setStart(el.firstChild, start);
        r.setEnd(el.firstChild, start + text.length);
        const box = [...r.getClientRects()].find(b => b.width > 0);
        return [box.left + box.width * fraction, box.top + box.height / 2];
    }, [text, fraction]);
    for (const text of mixed) {
        for (const fraction of [.1, .5, .9]) {
            await page.mouse.move(...await point(text, fraction));
            assert.deepEqual(await mark('hover-word'), [text], text + ' at ' + fraction);
        }
    }
    for (const [text, fraction] of [['אבג', .9], ['مرحبا', .9], ['👩🏽‍💻', .5], ['café', .9]]) {
        await page.mouse.click(...await point(text, fraction));
        const time = await page.locator('audio').evaluate(audio => { audio.pause(); return audio.currentTime; });
        assert.ok(Math.abs(time - (10 + mixed.indexOf(text)) / 5) < .15, text + ' seek ' + time);
        await settle();
    }

    await page.mouse.dblclick(...await point('Start', .5));
    await page.locator('audio').evaluate(a => a.pause());
    const before = await page.evaluate(() => getSelection().toString());
    assert.equal(before.trim(), 'Start');
    await page.keyboard.press('Shift+ArrowRight');
    const extended = await page.evaluate(() => getSelection().toString());
    assert.ok(extended.startsWith(before) && extended.length > before.length);
    await page.evaluate(() => getSelection().removeAllRanges());
}

async function scrollSession(reader) {
    const stops = await reader.evaluate(async el => {
        const box = el.getBoundingClientRect(), x = box.left + box.width / 2;
        const next = () => new Promise(requestAnimationFrame);
        const times = [];
        for (let i = 0; i <= 200; i++) {
            el.scrollTop = (el.scrollHeight - el.clientHeight) * (1 - Math.abs(100 - i) / 100);
            await next();
            await next();
            await next();
            const row = [0, 32, -32].map(dy =>
                document.elementFromPoint(x, box.top + box.height / 2 + dy)?.closest('article')).find(Boolean);
            times.push(row ? Number(row.querySelector('button').dataset.at) : null);
        }
        return times;
    });
    assert.ok(!stops.includes(null), 'blank passage during scroll');
    assert.ok(stops[0] < 30 && stops[100] >= 1770 && stops[200] < 30);
    for (let i = 1; i < stops.length; i++)
        assert.ok(i <= 100 ? stops[i] >= stops[i-1] : stops[i] <= stops[i-1], 'unexpected reversal at ' + i);
}

async function check(browser, url) {
    const page = await browser.newPage({viewport: {width: 1280, height: 760}});
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    page.on('request', req => { if (/^https?:/.test(req.url())) errors.push(req.url()); });
    page.setDefaultTimeout(6000);
    await page.context().setOffline(true);
    await page.goto(url);
    await page.evaluate(() => document.fonts.ready);
    const settle = () => page.evaluate(async () => {
        for (let i = 0; i < 5; i++) await new Promise(requestAnimationFrame);
    });
    const mark = name => page.evaluate(name => [...CSS.highlights.get(name)].map(r => r.toString()), name);
    const visible = async name => {
        await settle();
        assert.equal(await page.evaluate(name => {
            const r = [...CSS.highlights.get(name)][0].getBoundingClientRect();
            const pane = document.querySelector('.reader').getBoundingClientRect();
            return r.height > 0 && r.top >= pane.top && r.bottom <= pane.bottom;
        }, name), true, name + ' outside viewport');
    };
    const search = page.getByRole('searchbox');
    const follow = page.locator('[data-id=follow]');
    const audio = page.locator('audio');
    const reader = page.locator('.reader');
    const pause = () => audio.evaluate(a => { a.pause(); return a.currentTime; });
    const rows = reader.locator('article');
    assert.equal(await rows.count(), 180);
    assert.equal(await reader.locator('span[data-at]').count(), 0);
    assert.equal(await rows.nth(1).locator('.ad-label').textContent(), 'Ad');
    assert.equal(await rows.nth(2).locator('.voice').textContent(), 'Ada');
    assert.deepEqual(await mark('now'), ['Passage0']);
    assert.deepEqual(await mark('current'), ['Passage0 東京駅 word3 word4 word5 word6 word7 word8 stop.']);

    await textInput(page, reader, mark, settle);
    await reader.focus();
    assert.equal(await page.evaluate(() => window.find('Passage158')), true);
    assert.equal(await page.evaluate(() => getSelection().toString()), 'Passage158');
    // Chromium's window.find selects without scrolling even on the original reader.
    if (browser.browserType().name() !== 'chromium') await page.waitForFunction(() => {
        const selection = getSelection();
        if (selection.toString() !== 'Passage158') return false;
        const box = selection.getRangeAt(0).getBoundingClientRect();
        const pane = document.querySelector('.reader').getBoundingClientRect();
        return box.top >= pane.top && box.bottom <= pane.bottom;
    });
    await page.evaluate(() => getSelection().removeAllRanges());

    // Synthetic input in the very same task as the jump reliably exercises
    // cancellation before any queued correction frame can run.
    for (const event of ['wheel', 'touchmove', 'pointerdown', 'keydown']) {
        await reader.evaluate((reader, event) => {
            const field = document.querySelector('input[type=search]');
            field.value = 'Passage168';
            field.dispatchEvent(new Event('input'));
            reader.dispatchEvent(new Event(event));
            reader.scrollTop = 0;
        }, event);
        await settle();
        assert.equal(await reader.evaluate(el => el.scrollTop), 0, event + ' lost to pending jump');
    }
    await search.fill('東京駅');
    assert.deepEqual(await mark('match'), ['東京', '駅']);
    await search.fill('finish. Passage161 ');
    assert.deepEqual(await mark('match'), ['finish.', 'Passage161']);
    await visible('selected');
    await page.setViewportSize({width: 390, height: 760});
    await visible('selected');
    await search.fill('Passage132');
    await visible('selected');
    await search.fill('Passage1');
    await search.press('Shift+Enter');
    assert.deepEqual(await mark('selected'), ['Passage179']);
    await visible('selected');
    await search.press('Enter');
    assert.deepEqual(await mark('selected'), ['Passage1']);
    await visible('selected');
    await search.fill('Green');
    assert.equal(await page.locator('.voice.match').count(), 90);
    await search.press('Shift+Enter');
    assert.equal(await rows.last().locator('.voice.selected').count(), 1);
    await search.press('Escape');
    assert.equal(await follow.getAttribute('aria-pressed'), 'true');

    await reader.press('End');
    assert.equal(await follow.getAttribute('aria-pressed'), 'false');
    await page.waitForFunction(() => {
        const pane = document.querySelector('.reader');
        return pane.scrollHeight - pane.scrollTop - pane.clientHeight < 3;
    });
    await audio.evaluate(a => { a.currentTime = 210; });
    await page.waitForFunction(() => [...CSS.highlights.get('now')][0]?.toString() === 'Passage21');
    assert.ok(await reader.evaluate(el => el.scrollTop > el.scrollHeight / 2));
    await follow.click();
    await visible('now');
    await page.locator('[data-id=browse]').click();
    await page.locator('.chapter-list button').last().click();
    assert.ok(Math.abs(await pause() - 1200) < 1);
    await visible('now');
    const ts = rows.nth(120).locator('button');
    await ts.press('Enter');
    assert.ok(Math.abs(await pause() - 1200) < 1);
    await visible('now');
    const point = await rows.nth(120).locator('p').evaluate(p => {
        const r = document.createRange();
        const start = p.textContent.indexOf('word18');
        r.setStart(p.firstChild, start);
        r.setEnd(p.firstChild, start + 6);
        const rect = r.getBoundingClientRect();
        return [rect.left + rect.width / 2, rect.top + rect.height / 2];
    });
    await page.mouse.move(...point);
    assert.deepEqual(await mark('hover-word'), ['word18']);
    await page.mouse.click(...point);
    await page.waitForFunction(() => !document.querySelector('audio').paused);
    assert.ok(Math.abs(await pause() - 1203.6) < 1);
    await visible('now');

    await page.setViewportSize({width: 1280, height: 760});
    await settle();
    await scrollSession(reader);
    // Select across skipped groups, scroll both ends offscreen, then extend the
    // same native selection. No clipboard writes or transcript reconstruction.
    await reader.evaluate(el => {
        const rows = el.querySelectorAll('p');
        getSelection().setBaseAndExtent(rows[2].firstChild, 0, rows[168].firstChild, 10);
        el.scrollTop = 0;
    });
    await settle();
    const copied = await reader.evaluate(el => {
        const sel = getSelection(), rows = el.querySelectorAll('p');
        sel.extend(rows[174].firstChild, 10);
        return sel.toString();
    });
    for (let i = 2; i <= 174; i++) assert.ok(copied.includes('Passage' + i), 'missing passage ' + i);
    assert.equal(await reader.evaluate(el => {
        getSelection().selectAllChildren(el);
        const text = getSelection().toString();
        getSelection().removeAllRanges();
        return (text.match(/Passage\d+/g) || []).length;
    }), 180);
    // Opening the exact same file on older engines keeps word spans.
    await page.addInitScript(() => { window.Highlight = undefined; });
    await page.reload();
    assert.equal(await reader.locator('span[data-at]').count(), 9000);
    await search.fill('finish. Passage161');
    assert.equal(await reader.locator('span.match').count(), 2);
    assert.deepEqual(errors, []);
    await page.close();
}

(async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'compact-reader-'));
    try {
        const url = build(dir, testTurns());
        const browser = await browserType.launch({channel: process.env.PW_CHANNEL});
        try {
            await check(browser, url);
            if (browser.browserType().name() === 'chromium') {
                for (const uneven of [false, true]) await jumps(browser, build(dir, stressTurns(uneven)), uneven);
            }
            console.log('Offline compact reader passed in', browser.browserType().name(), browser.version());
        } finally { await browser.close(); }
    } finally { fs.rmSync(dir, {recursive: true, force: true}); }
})().catch(e => { console.error(e); process.exitCode = 1; });
