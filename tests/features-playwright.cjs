// Browser search, feed language selection and downloads after a saved edit.
const assert = require("node:assert/strict");
const {chromium} = require(process.env.PW || "playwright");
const fs = require("node:fs/promises");

(async () => {
    const base = new URL(process.argv[2]);
    assert.ok(["localhost","127.0.0.1"].includes(base.hostname));
    const browser = await chromium.launch({channel:process.env.PW_CHANNEL});
    const errors = [];
    try {
        const page = await browser.newPage({viewport:{width:390,height:820}});
        page.on("pageerror",e=>errors.push(e.message));
        page.setDefaultTimeout(6500);
        await page.route("**/*",async route=>{
            const r=route.request(), url=new URL(r.url());
            if(url.origin==="https://itunes.apple.com" && url.pathname==="/search") {
                assert.equal(r.method(), "GET");
                assert.equal(url.searchParams.get("media"), "podcast");
                assert.equal(url.searchParams.get("entity"), "podcast");
                assert.equal(url.searchParams.get("limit"), "12");
                assert.match(url.searchParams.get("country") || "", /^[a-z]{2}$/);
                if (url.searchParams.get("term") === "Busy") {
                    return route.fulfill({status:429,headers:{"Access-Control-Allow-Origin":"*"},body:""});
                }
                return route.fulfill({
                    headers:{"Access-Control-Allow-Origin":"*","Content-Type":"text/javascript; charset=utf-8"},
                    body:JSON.stringify({results:[
                        {collectionName:"Hidden"}, {collectionName:"News",artistName:"Test studio",feedUrl:"https://example.org/news"}
                    ]}),
                });
            }
            if(url.pathname.endsWith("/api/rss")) return route.fulfill({body:'<rss><channel><language>fr-CA</language><title>News</title><item><title>Matin</title><enclosure url="https://example.org/episode.mp3" type="audio/mpeg"/></item></channel></rss>'});
            if(url.origin!==base.origin) return route.abort();
            return route.continue();
        });
        await page.goto(base.href);
        await page.evaluate(() => document.fonts.ready);
        for (const width of [970, 521, 520, 320, 390]) {
            await page.setViewportSize({width,height:820});
            const [term, country, search, rss, load] = await page.locator("#feed-card form .row > *").evaluateAll(
                elements => elements.map(el => el.getBoundingClientRect().toJSON()));
            assert.equal(search.height, term.height);
            assert.equal(search.height, load.height);
            assert.equal(search.left, load.left);
            assert.equal(search.right, load.right);
            assert.equal(term.top, country.top);
            assert.equal(term.left, rss.left);
            assert.ok(search.right <= width);
            if (width > 520) {
                assert.equal(search.top, term.top);
                assert.equal(country.right, rss.right);
            } else {
                assert.ok(search.top >= term.bottom);
                assert.equal(search.left, term.left);
                assert.equal(search.right, country.right);
            }
        }
        await page.fill("#show-search","Busy");
        await page.press("#show-search","Enter");
        await page.getByText("Directory busy. Try again later or paste the RSS feed.", {exact:true}).waitFor();
        await page.fill("#show-search","News");
        await page.click("#directory button");
        await page.click("#show-results button");
        await page.locator("#episode-list button").waitFor();
        assert.equal(await page.inputValue("#rss-url"),"https://example.org/news");
        assert.equal(await page.inputValue("#speech-language"),"auto");
        await page.click("#language-hint button");
        assert.equal(await page.inputValue("#speech-language"),"fr");
        await page.evaluate(async () => {
            const {saveEpisode}=await import("./library.js");
            const audio=new Uint8Array(8044).fill(128);
            const view=new DataView(audio.buffer);
            for (const [idx,s] of [[0,"RIFF"],[8,"WAVEfmt "],[36,"data"]]) audio.set(new TextEncoder().encode(s),idx);
            for (const [idx,n] of [[4,8036],[16,16],[24,8000],[28,8000],[40,8000]]) view.setUint32(idx,n,true);
            for (const [idx,n] of [[20,1],[22,1],[32,1],[34,8]]) view.setUint16(idx,n,true);
            const turns=[{speaker:0,start:0,end:1,text:"Bonjour",words:[{start:0,end:1,text:"Bonjour"}]}];
            await saveEpisode({id:"sample",title:"News",processedAt:1,duration:1,size:audio.length},
                {combined:{turns},speakerMap:new Map(),diarResult:{talkTime:{0:1}},chapters:[{title:"Matin",startTime:0}],ads:[]},
                new File([audio],"News.wav",{type:"audio/wav"}));
        });
        await page.reload();
        await page.click(".replay");
        await page.click('[data-id="edit"]');
        await page.click(".voice");
        await page.fill(".rename","Marie Dubois");
        await page.click(".save");
        await page.click('[data-id="export"]');
        for (const kind of ["md","srt","vtt","txt","json"]) {
            const [download]=await Promise.all([page.waitForEvent("download"),page.click('[data-file="'+kind+'"]')]);
            const text=await fs.readFile(await download.path(),"utf8");
            assert.ok(text.includes(["txt","json"].includes(kind)?"Matin":"Marie Dubois"));
        }
        assert.deepEqual(errors, []);
        console.log("Search, RSS language hint and edited downloads passed");
    } finally { await browser.close(); }
})().catch(e=>{console.error(e);process.exitCode=1});
