// Uses a saved browser fixture or a local test episode with the same turns.
const engine = require(process.env.PW || "playwright")[process.env.PW_BROWSER || "chromium"];
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");

async function checkTextInput(page) {
    const passage = page.locator(".reader article p").first();
    const field = page.locator(".copy");
    const select = (start,end) => field.evaluate((el,[a,b]) => el.setSelectionRange(a,b),[start,end]);
    const state = () => field.evaluate(el => [el.value,el.selectionStart,el.selectionEnd,
        el === document.activeElement]);
    const cdp = page.context().browser()?.browserType().name() === "chromium"
        ? await page.context().newCDPSession(page) : null;
    const compose = text => cdp.send("Input.imeSetComposition",{
        text, selectionStart:0, selectionEnd:text.length,
    });
    await passage.click();
    await select(5,5);
    if (cdp) {
        await compose("かな");
        assert.deepEqual(await state(),["Helloかな there",5,7,true]);
        await page.keyboard.press("Escape");
        await compose("");
        assert.deepEqual(await state(),["Hello there",5,5,true]);
        assert.ok(await page.isDisabled(".undo"));
        assert.ok(await page.isDisabled(".save"));
    } else {
        // Playwright exposes text insertion but no IME session on these engines.
        await page.keyboard.insertText("かな");
        await page.keyboard.press("Escape");
        assert.equal(await passage.textContent(),"Hello there");
        await passage.click();
    }
    await select(6,11);
    if (cdp) {
        await compose("にほん");
        await compose("日本");
        assert.deepEqual(await state(),["Hello 日本",6,8,true]);
        await cdp.send("Input.insertText",{text:"日本語"});
    } else {
        await page.keyboard.insertText("日本語");
    }
    assert.deepEqual(await state(),["Hello 日本語",9,9,true]);
    await page.keyboard.press("Control+z");
    assert.equal(await passage.textContent(),"Hello there");
    assert.ok(await page.isDisabled(".undo"));
    await page.keyboard.press("Control+Shift+z");
    assert.equal(await passage.textContent(),"Hello 日本語");
    assert.ok(await page.isDisabled(".redo"));

    // Canceling preedit over a selection may remove the selected text.
    // Escape outside composition must still discard the entire field edit.
    await passage.click();
    await select(6,9);
    if (cdp) {
        await compose("中国");
        await compose("");
        await cdp.detach();
    } else {
        await page.keyboard.insertText("中国");
    }
    await page.keyboard.press("Escape");
    assert.equal(await passage.textContent(),"Hello 日本語");
    await page.keyboard.press("Control+z");
    assert.equal(await passage.textContent(),"Hello there");
    assert.ok(await page.isDisabled(".undo"));
}

(async () => {
    const base = new URL(process.argv[2]);
    assert.ok(["localhost", "127.0.0.1"].includes(base.hostname));
    const local = base.searchParams.has("episode");
    const viewport = local ? { width: 1280, height: 850 } : { width: 390, height: 760 };
    // WebKit needs a disk-backed IndexedDB for the saved audio File. An
    // empty directory argument creates a disposable Playwright profile.
    const webkit = process.env.PW_BROWSER === "webkit";
    const browser = webkit ? await engine.launchPersistentContext("",{viewport})
        : await engine.launch({ channel: process.env.PW_CHANNEL });
    try {
        const page = webkit ? browser.pages()[0] : await browser.newPage({viewport});
        page.setDefaultTimeout(6000);
        const errors = [];
        page.on("pageerror", e => errors.push(e.message));
        await page.route("**/*", r => new URL(r.request().url()).origin === base.origin ? r.continue() : r.abort());
        await page.goto(base.href);
        if (!local) {
            const streamed = await page.evaluate(async () => {
                const {createPlayer} = await import("./player.js");
                const root = document.createElement("main");
                const player = createPlayer(root);
                const labels = () => [...root.querySelectorAll(".voice")].map(el=>el.textContent);
                const ada = {speaker:0,speaker_name:"Ada Lovelace",words:[{text:"Hi.",start:0}]};
                player.append(ada);
                player.append({speaker:1,speaker_name:"Grace Hopper",words:[{text:"Hi.",start:1}]});
                player.append({...ada,words:[{text:"Again.",start:2}]});
                const original = labels();
                player.setSpeakerNames(new Map([[0,{name:"Augusta King"}]]));
                const corrected = labels();
                player.transcript([ada,ada]);
                return [original,corrected,labels()];
            });
            assert.deepEqual(streamed,[["Ada Lovelace","Grace Hopper","Ada"],
                ["Augusta King","Grace Hopper","Augusta"],["Ada Lovelace","Ada"]]);
            await page.evaluate(async () => {
                const {saveEpisode} = await import("./library.js");
                const wav = new Uint8Array(44 + 20 * 8000).fill(128);
                const bytes = new DataView(wav.buffer);
                const label = (offset,text) => wav.set(new TextEncoder().encode(text),offset);
                label(0,"RIFF"); bytes.setUint32(4,wav.length - 8,true);
                label(8,"WAVEfmt "); bytes.setUint32(16,16,true);
                for (const [k,v] of [[20,1],[22,1],[32,1],[34,8]]) bytes.setUint16(k,v,true);
                for (const k of [24,28]) bytes.setUint32(k,8000,true);
                label(36,"data"); bytes.setUint32(40,wav.length - 44,true);
                const turns = [0,1,0].map((speaker,i) => ({
                    speaker,start:i*6,end:i*6+5,text:"Hello there",
                    words:[{text:"Hello",start:i*6,end:i*6+1},{text:"there",start:i*6+3,end:i*6+5}]
                }));
                await saveEpisode({id:"fixture",title:"Demo",processedAt:1,duration:20,size:wav.length},
                    {combined:{turns},speakerMap:new Map([[1,{name:"Grace Hopper"}]]),
                        diarResult:{talkTime:{0:10,1:5}},chapters:[{title:"Opening",startTime:0}],ads:[]},
                    new File([wav],"demo.wav",{type:"audio/wav"}));
            });
            await page.reload();
            await page.click(".replay");
        }
        const labels = () => page.locator(".reader .voice").allTextContents();
        const button = name => page.locator("#player").getByRole("button", {name,exact:true});
        const edit = () => page.click('[data-id="edit"]');
        const save = async () => {
            await button("Save changes").click();
            await page.locator('[data-id="edit"]').waitFor();
        };
        const open = async () => {
            await page.locator(".reader .voice").first().waitFor();
            await page.evaluate(()=>{document.querySelector("audio").pause();});
        };
        await open();
        assert.deepEqual(await labels(),["Speaker 0","Grace Hopper","Speaker 0"]);
        if (!local) {
            await edit();
            await checkTextInput(page);
            await button("Cancel").click();
        }
        const rename = async name => {
            await page.locator(".reader .voice").first().click();
            await page.fill(".rename",name);
            await page.press(".rename","Enter");
        };
        const correct = async text => {
            await page.locator(".reader article p").first().click();
            await page.fill(".copy",text);
            await page.press(".copy","Enter");
        };
        await page.click('[data-id="play"]');
        await edit();
        assert.equal(await page.locator("audio").evaluate(a => a.paused),false);
        await page.click('[data-id="play"]');
        assert.equal(await page.locator("dialog[open]").count(),0);
        await rename("Discard me");
        await correct("Discard this");
        await button("Cancel").click();
        assert.deepEqual(await labels(),["Speaker 0","Grace Hopper","Speaker 0"]);
        await page.evaluate(()=>{document.querySelector("audio").currentTime=6;});
        await edit();
        await rename("Ada Lovelace");
        assert.deepEqual(await labels(),["Ada Lovelace","Grace Hopper","Ada"]);
        await page.keyboard.press("Control+z");
        assert.deepEqual(await labels(),["Speaker 0","Grace Hopper","Speaker 0"]);
        await page.keyboard.press("Meta+Shift+z");
        assert.deepEqual(await labels(),["Ada Lovelace","Grace Hopper","Ada"]);
        await page.locator(".reader article p").first().click();
        await page.fill(".copy","Temporary revision");
        await page.press(".copy","Control+z");
        assert.equal(await page.locator(".reader article p").first().textContent(),"Hello there");
        await correct("Hello beautiful world");
        assert.equal(await page.locator(".reader article p").first().textContent(),"Hello beautiful world");
        if (!local) {
            await page.clock.install();
            await button("Chapters").click();
        }
        const start = page.getByLabel("Chapter start time"), title = page.getByLabel("New chapter title");
        async function add(at,name) {
            await page.click(".new-chapter");
            await start.fill(at);
            await title.fill(name);
            await button("Add").click();
        }
        await add("0:12","Headline");
        const chapter = page.getByLabel("Chapter at 0:00:12");
        await chapter.fill("News");
        if (!local) {
            // Expiring the hidden reader must leave the unsaved chapter edit alone.
            await page.clock.fastForward(16000);
            assert.equal(await page.locator("#player .transcript").evaluate(el => getComputedStyle(el).display), "none");
            assert.ok(await chapter.evaluate(el => el === document.activeElement));
            assert.equal(await chapter.inputValue(), "News");
        }
        await chapter.press("Enter");
        await add("0:12","Break");
        await page.locator(".edit-error").filter({hasText:"already"}).waitFor();
        await add("0:06","Break");
        await button("Ad at 0:00:06").click();
        assert.ok(await page.locator("#player").evaluate(el=>el.scrollWidth<=el.clientWidth+1));
        await button("Undo").click();
        assert.equal(await page.locator(".reader .ad-label").count(),0);
        await button("Redo").click();
        assert.equal(await page.locator(".reader .ad-label").count(),1);
        if (local) {
            await page.route("**/edits", r => r.fulfill({ status: 500 }), { times:1 });
        } else {
            await page.evaluate(() => {
                const put = IDBObjectStore.prototype.put;
                IDBObjectStore.prototype.put = function(...args) {
                    if (this.name !== "edits") return put.apply(this,args);
                    IDBObjectStore.prototype.put = put;
                    throw new DOMException("No storage", "QuotaExceededError");
                };
            });
        }
        await button("Save changes").click();
        await page.locator(".edit-error").waitFor();
        assert.deepEqual(await labels(),["Ada Lovelace","Grace Hopper","Ada"]);
        await save();
        if (!local) await button("Transcript").click();
        assert.equal(await page.evaluate(()=>document.querySelector("audio").currentTime),6);
        assert.deepEqual(await labels(),["Ada Lovelace","Grace Hopper","Ada"]);
        assert.deepEqual(await page.locator(".chapter-list b").allTextContents(),["Opening","Break","News"]);
        assert.equal(await page.locator(".chapter-list .ad-label").count(),1);
        assert.equal(await page.locator(".reader .ad-label").count(),1);
        await page.fill(".find input","beautiful world");
        assert.equal(await page.textContent(".matches span"),"1/1");
        await page.locator(".reader .selected").click();
        const at = await page.evaluate(()=>{const a=document.querySelector("audio");a.pause();return a.currentTime;});
        assert.ok(at>=3 && at<4);
        await page.fill(".find input","Lovelace");
        assert.equal(await page.textContent(".matches span"),"1/2");
        await page.reload();
        if (!local) await page.click(".replay");
        await open();
        assert.deepEqual(await labels(),["Ada Lovelace","Grace Hopper","Ada"]);
        assert.equal(await page.locator(".reader").getByText("beautiful",{exact:true}).count(),1);
        assert.equal(await page.locator(".chapter-list .ad-label").count(),1);
        await page.click('[data-id="export"]');
        for (const format of ["vtt", "srt", ...(local ? ["mp3"] : [])]) {
            const [file] = await Promise.all([page.waitForEvent("download"),
                page.click('[data-file="' + format + '"]')]);
            const bytes = await fs.readFile(await file.path());
            if (format === "mp3") {
                const {embeddedMetadata} = await import("../web/artwork.js");
                const metadata = await embeddedMetadata(new Blob([bytes]));
                assert.deepEqual(metadata.chapters.map(c=>[c.startTime,c.title]),[[0,"Opening"],[6,"Break"],[12,"News"]]);
            } else {
                assert.match(bytes.toString(), /Ada Lovelace/);
                // Two seconds of silence separate these cues.
                assert.match(bytes.toString(), /Hello[\s\S]*00:00:03[.,]000 --> 00:00:05[.,]000[\s\S]*beautiful world/);
            }
        }
        await page.keyboard.press("Escape");
        await page.click('[data-id="tools"]');
        async function download(id) {
            const [download] = await Promise.all([page.waitForEvent("download"),
                page.evaluate(id => document.getElementById(id).click(),id)]);
            return fs.readFile(await download.path(),"utf8");
        }
        const markdown = await download("export-md-btn");
        assert.match(markdown,/Ada Lovelace:\*\* Hello beautiful world/);
        assert.match(markdown,/\[Ad\] \*\*Break/);
        const ch = JSON.parse(await download("export-chapters-btn"));
        assert.equal(ch.chapters[1].is_ad,true);
        assert.deepEqual(ch.chapters.map(c=>c.endTime),[6,12,20]);
        assert.deepEqual(JSON.parse(await download("export-ads-btn")).ads.map(a=>[a.start,a.end]),[[6,12]]);
        await page.click("#return-player");
        await edit();
        await button("Undo").click();
        assert.equal(await page.locator(".reader .ad-label").count(),0);
        await save();
        await page.reload();
        if (!local) await page.click(".replay");
        await open();
        await edit();
        await button("Redo").click();
        assert.equal(await page.locator(".reader .ad-label").count(),1);
        await button("Restore original").click();
        assert.deepEqual(await labels(),["Speaker 0","Grace Hopper","Speaker 0"]);
        assert.equal(await page.locator(".chapter-title").count(),1);
        assert.equal(await page.locator(".reader article p").first().textContent(),"Hello there");
        await button("Undo").click();
        assert.deepEqual(await labels(),["Ada Lovelace","Grace Hopper","Ada"]);
        assert.equal(await page.locator(".chapter-title").count(),3);
        await button("Redo").click();
        await save();
        await page.reload();
        if (!local) await page.click(".replay");
        await open();
        assert.equal(await page.locator(".ad-label").count(),0);
        assert.deepEqual(await labels(),["Speaker 0","Grace Hopper","Speaker 0"]);
        await edit();
        await button("Undo").click();
        assert.equal(await page.locator(".reader .ad-label").count(),1);
        await button("Cancel").click();
        if (!local) {
            // Text history keeps unrelated words mounted, but must still
            // rebuild rows when a passage wraps or its seek time changes.
            const replay = await page.evaluate(async () => {
                const {createPlayer} = await import("./player.js");
                const {editEpisode} = await import("./editor.js");
                const root = document.body.appendChild(document.createElement("main"));
                const player = createPlayer(root,()=>{},()=>{});
                const turns = Array.from({length:20}, (_,i) => {
                    const start = i*10;
                    const words = ["Hello","New York","today."].map((text,j) =>
                        ({text, start:start+j*3, end:start+j*3+2}));
                    return {speaker:0, start, end:start+8, words, text:"Hello New York today."};
                });
                const chapters = [{startTime:0,title:"Opening"}];
                const state = {combined:{turns},speakerMap:new Map(),chapters,ads:[],audioSeconds:200};
                player.transcript(turns);
                editEpisode(root,player,state,{base:state,storage:"Test",close:()=>{}});
                const $ = s => root.querySelector(s);
                const row = i => $(`article[data-turn="${i}"]`);
                function edit(i,text) {
                    row(i).querySelector("p").click();
                    $(".copy").value = text;
                    $(".copy").blur();
                }
                $("audio").currentTime = 4.5;
                $(".find input").value = "bright today";
                $(".find input").dispatchEvent(new Event("input"));
                const other = row(19).querySelector("p [data-at]");
                edit(0,"Hello very bright today.");
                $(".reader").scrollTop = 75;
                function step(action) {
                    $("."+action).click();
                    const p = row(0).querySelector("p");
                    return {
                        retained:other.isConnected, tab:p.tabIndex, role:p.getAttribute("role"),
                        scroll:$(".reader").scrollTop, time:$("audio").currentTime,
                        active:$(".current .now").textContent, matches:$(".matches span").textContent,
                        selected:$(".selected")?.textContent ?? null,
                        starts:[...p.querySelectorAll("[data-at]")].map(w=>w.dataset.at),
                    };
                }
                const undo = step("undo"), redo = step("redo");

                // Composition keys belong to the IME. After composition a
                // single shortcut should commit and undo the entire field.
                row(0).querySelector("p").click();
                const field = $(".copy");
                field.value = "今日は";
                field.setSelectionRange(1,3);
                const key = (target, key, isComposing = false) => target.dispatchEvent(new KeyboardEvent(
                    "keydown", {key, isComposing, ctrlKey:key==="z", bubbles:true, cancelable:true}));
                for (const k of ["Enter","Escape","z"]) key(field,k,true);
                const composing = [field === document.activeElement,field.value,field.selectionStart,field.selectionEnd];
                key(field,"z");
                const committed = row(0).querySelector("p").textContent;
                $(".redo").click();
                const redone = row(0).querySelector("p").textContent;

                // A selection in an untouched row must clear as it would
                // after a full render, so another click can open the editor.
                const selection = window.getSelection();
                selection.selectAllChildren(row(4).querySelector("p"));
                key(document.body,"z");
                const cleared = selection.isCollapsed;
                $(".voice").click();
                $(".rename").value = "Ada Lovelace";
                $(".rename").blur();
                $(".find input").value = "Lovelace";
                $(".find input").dispatchEvent(new Event("input"));
                edit(0,"Hello again");
                $('[data-id="down"]').click();
                $(".undo").click();
                const speaker = [$(".matches span").textContent,$(".selected").textContent,
                    row(1).querySelector(".voice").textContent];
                // An unexpected source row must be rebuilt, not patched.
                row(0).querySelector(".voice").dataset.speaker = "99";
                $(".redo").click();
                const restoredSpeaker = $(".voice").dataset.speaker;
                // Even identical markup can be detached from playback entries.
                const clone = row(0).cloneNode(true);
                row(0).replaceWith(clone);
                $(".undo").click();
                const resynced = [!clone.isConnected, $(".current .now").textContent];
                edit(1,"today.");
                $(".undo").click();
                $(".redo").click();
                const seek = row(1).querySelector("button").dataset.at;
                // A prior edit may still have its original paragraph breaks.
                edit(2,"word ".repeat(45) + "end。 next");
                edit(3,"Another change");
                $(".undo").click();
                const sizes = i => [...root.querySelectorAll(`article[data-turn="${i}"] p`)]
                    .map(p => p.querySelectorAll("[data-at]").length);
                const wrapped = sizes(2);
                $(".undo").click();
                const original = sizes(2);
                $(".redo").click();
                const rewrapped = sizes(2);
                edit(3,"word ".repeat(86));
                $(".undo").click();
                $(".redo").click();
                const long = sizes(3);
                // A new chapter ends the manually marked ad at 10 seconds.
                $(".ad-toggle").click();
                $(".new-chapter").click();
                $(".insert input").value = "10";
                $(".insert input:last-of-type").value = "Second";
                $(".insert-now").click();
                edit(0,"First");
                $(".undo").click();
                const ads = root.querySelectorAll(".reader .ad-label").length;
                $(".discard").click();
                root.remove();
                return {undo,redo,composing,committed,redone,cleared,speaker,restoredSpeaker,resynced,
                    seek,wrapped,original,rewrapped,long,ads};
            });
            const stable = {retained:true,tab:0,role:"textbox",scroll:75,time:4.5};
            assert.deepEqual(replay,{
                undo:{...stable,active:"New York",matches:"No matches",selected:null,starts:["0","3","6"]},
                redo:{...stable,active:"bright",matches:"1/1",selected:"bright",starts:["0","3","4","6"]},
                composing:[true,"今日は",1,3], committed:"Hello very bright today.", redone:"今日は", cleared:true,
                speaker:["1/20","Ada Lovelace","Ada"], restoredSpeaker:"0", resynced:[true,"bright"],
                seek:"16", wrapped:[46,1], original:[3], rewrapped:[46,1], long:[85,1], ads:1,
            });

            // A single turn can occupy multiple paragraphs. Editing one must
            // preserve its siblings, the original timing and saved results.
            const result = await page.evaluate(async () => {
                const {createPlayer} = await import("./player.js");
                const {editEpisode} = await import("./editor.js");
                const {readEpisode} = await import("./library.js");
                const root = document.createElement("main");
                document.body.append(root);
                const player = createPlayer(root,()=>{},()=>{});
                const words = Array.from({length:100}, (_,i)=>({text:"Hi",start:i,end:i+1}));
                const turns = [{speaker:0,start:0,end:100,words,text:words.map(w=>w.text).join(" ")}];
                const state = {combined:{turns},speakerMap:new Map(),chapters:[],ads:[],audioSeconds:100};
                player.transcript(turns);
                let saved;
                editEpisode(root,player,state,{base:state,storage:"Test",save:async e=>{saved=e},close:()=>{}});
                const [first,second] = root.querySelectorAll("article p");
                second.click();
                const field = root.querySelector("textarea");
                field.value="New ending";
                field.dispatchEvent(new Event("input",{bubbles:true}));
                field.blur();
                root.querySelector(".save").click();
                await Promise.resolve();
                const length = first.querySelectorAll("[data-at]").length;
                root.remove();
                const [,original] = await readEpisode("fixture");
                return [length, saved.texts[0][1].split(" ").length, saved.texts[0][1].endsWith("New ending"),
                    original.combined.turns[0].text, original.speakerMap.has(0), original.chapters.length];
            });
            assert.deepEqual(result,[85,87,true,"Hello there",false,1]);

            const continuous = await page.evaluate(async () => {
                const {createPlayer} = await import("./player.js");
                const {editEpisode} = await import("./editor.js");
                const {restoreText} = await import("./transcript.js");
                const root = document.createElement("main");
                document.body.append(root);
                const player = createPlayer(root,()=>{},()=>{});
                const text = "あ".repeat(84) + "今日は晴れ。";
                const words = restoreText([...text.slice(0,-1)].map((text,start)=>({text,start,end:start+1})),text);
                const turns = [{speaker:0,start:0,end:90,words,text}];
                const state = {combined:{turns},speakerMap:new Map(),chapters:[],ads:[],audioSeconds:90};
                player.transcript(turns);
                const search = root.querySelector(".find input");
                search.value = "今日は";
                search.dispatchEvent(new Event("input"));
                const matches = [...root.querySelectorAll("article p .match")].map(el=>el.textContent);
                let saved;
                editEpisode(root,player,state,{base:state,storage:"Test",save:async e=>{saved=e},close:()=>{}});
                root.querySelectorAll("article p")[1].click();
                const field = root.querySelector("textarea");
                field.value = field.value.replace("晴れ","雨");
                field.dispatchEvent(new Event("input",{bubbles:true}));
                field.blur();
                const rendered = [...root.querySelectorAll("article p")].map(el=>el.textContent).join("");
                root.querySelector(".save").click();
                await Promise.resolve();
                root.remove();
                return [matches, rendered, saved.texts[0][1]];
            });
            const expected = "あ".repeat(84) + "今日は雨。";
            assert.deepEqual(continuous,[["今","日","は"],expected,expected]);
        }
        assert.deepEqual(errors,[]);
        console.log("Editor, persistence, search, playback and exports passed",base.pathname,local?"local":"browser");
    } finally { await browser.close(); }
})().catch(error=>{console.error(error);process.exitCode=1;});
