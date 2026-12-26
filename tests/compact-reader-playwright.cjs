// Run after make -C podcast_core native. Requires ffmpeg, the pipeline Python
// environment and Playwright. Set PW_BROWSER=firefox or webkit for other engines.
const assert = require('node:assert/strict');
const { execFileSync } = require('node:child_process');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const browserType = require(process.env.PW || 'playwright')[process.env.PW_BROWSER || 'chromium'];

function build(dir) {
    const base = path.join(dir, 'base');
    fs.mkdirSync(base);
    const turns = Array.from({length: 180}, (_, i) => {
        const words = Array.from({length: 50}, (_, j) => ({
            text: j === 0 ? 'Passage' + i : j === 49 ? 'finish.' : j === 9 ? 'stop.' : 'word' + j,
            start: i * 10 + j / 5, end: i * 10 + (j + 1) / 5,
        }));
        if (i === 0) words.splice(1, 2, {...words[1], text: '東京'}, {...words[2], text: '駅', before: ''});
        const text = words.map((w, j) => (j ? w.before ?? ' ' : '') + w.text).join('');
        return {speaker: i % 2, speaker_name: i % 2 ? 'Alex Green' : 'Ada Brown',
            start: i * 10, end: i * 10 + 10, is_ad: i === 1, words, text};
    });
    fs.writeFileSync(path.join(base, 'corrected.json'), JSON.stringify({
        context: {episode: {title: 'Test'}, show: {title: 'Example'}}, turns,
    }));
    fs.writeFileSync(path.join(base, 'chapters.json'), JSON.stringify({chapters: [
        {title: 'Opening', startTime: 0}, {title: 'Second', startTime: 1200},
    ]}));
    execFileSync('ffmpeg', ['-v', 'error', '-f', 'lavfi', '-i', 'anullsrc=r=16000:cl=mono',
        '-t', '1800', '-b:a', '16k', path.join(dir, 'episode.mp3')]);
    execFileSync(process.env.PYTHON || 'python3', ['-m', 'pipeline.build_player', dir, path.join(dir, 'player')],
        {cwd: path.resolve(__dirname, '..')});
    return pathToFileURL(path.join(dir, 'player/index.html')).href;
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

    // Select across skipped groups, scroll both ends offscreen, then extend the
    // same native selection. No clipboard writes or transcript reconstruction.
    await page.setViewportSize({width: 1280, height: 760});
    await settle();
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
        const url = build(dir);
        const browser = await browserType.launch({channel: process.env.PW_CHANNEL});
        try {
            await check(browser, url);
            console.log('Offline compact reader passed in', browser.browserType().name(), browser.version());
        } finally { await browser.close(); }
    } finally { fs.rmSync(dir, {recursive: true, force: true}); }
})().catch(e => { console.error(e); process.exitCode = 1; });
