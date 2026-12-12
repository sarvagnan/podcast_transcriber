// Run with a built local dataset. All writes go to a temporary copy.
const assert = require("node:assert/strict");
const { spawn } = require("node:child_process");
const { once } = require("node:events");
const fs = require("node:fs");
const path = require("node:path");
const os = require("node:os");
const pw = require(process.env.PW || "playwright");

async function check(engine, url, out) {
    const prefs = engine === "firefox" && process.platform === "darwin"
        ? {env:{...process.env,HOME:out,CFFIXED_USER_HOME:out}} : {};
    const browser = await pw[engine].launch(prefs);
    try {
        const page = await browser.newPage({viewport:{width:1080,height:940}});
        const errors = [];
        page.on("pageerror", e => errors.push(e.message));
        page.setDefaultTimeout(7000);
        await page.goto(url);
        await page.locator("article").waitFor();
        assert.equal(await page.locator("#save").isDisabled(),true);
        await page.locator("#focus").click();
        await page.waitForFunction(() => !document.querySelector("audio").paused && document.querySelector("audio").currentTime > 1);
        await page.getByRole("button",{name:"Listen to voice 1"}).click();
        await page.waitForFunction(() => document.querySelector("audio").paused);
        assert.equal(await page.locator("#status").textContent(),"");
        if (process.env.REVIEW_SCREENSHOTS) await page.screenshot({path:path.join(out, engine+".png"),fullPage:true});
        const start = await page.locator("#position").textContent();
        await page.locator("#voices [data-voice]").first().click();
        await page.locator("#name").fill("Test reviewer");
        await page.locator("#save").click();
        await page.waitForFunction(s => document.querySelector("#position").textContent!==s,start);
        const pos = await page.locator("#position").textContent();
        await page.reload();
        await page.locator("article").waitFor();
        assert.equal(await page.locator("#position").textContent(),pos);
        await page.locator("#back").click();
        assert.equal(await page.locator("#name").inputValue(),"Test reviewer");
        await page.getByRole("button",{name:"Unsure"}).click();
        await page.locator("#save").click();
        await page.waitForFunction(s => document.querySelector("#position").textContent!==s,start);
        await page.locator("#filter").selectOption("changed");
        await page.setViewportSize({width:375,height:760});
        assert.equal(await page.evaluate(() => document.body.scrollWidth<=innerWidth),true);
        if (process.env.REVIEW_SCREENSHOTS) await page.screenshot({path:path.join(out, engine+"-phone.png"),fullPage:true});
        assert.deepEqual(errors,[]);
        console.log(engine,"passed");
    } finally {
        await browser.close();
    }
}

async function main() {
    const out = fs.mkdtempSync(path.join(os.tmpdir(),"review-"));
    fs.copyFileSync("runs/speaker-review/manifest.json",path.join(out,"manifest.json"));
    const proc=spawn(".venv/bin/python",["pipeline/speaker_review.py","serve","--port","0","--out",out],{stdio:["ignore","pipe","inherit"]});
    try {
        const [message]=await once(proc.stdout,"data");
        const url=message.toString().trim().split(" ").at(-1);
        const res=await fetch(url+"data");
        const {clips}=await res.json();
        assert.ok(!("predictions" in clips[0]));
        assert.equal((await fetch(url+"label",{method:"POST"})).status,403);
        assert.equal((await fetch(url+"label",{method:"POST",headers:{Origin:new URL(url).origin,"Content-Type":"application/json"},
            body:JSON.stringify({id:clips[0].id,voice:"invalid"})})).status,400);
        for (const engine of ["chromium","firefox","webkit"]) await check(engine,url,out);
        assert.equal(Object.keys(JSON.parse(fs.readFileSync(path.join(out,"labels.json")))).length,3);
    } finally {
        proc.kill();
        if (process.env.REVIEW_SCREENSHOTS) console.log(out);
        else fs.rmSync(out,{recursive:true,force:true});
    }
}
main().catch(e=>{console.error(e);process.exitCode=1;});
