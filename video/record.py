"""Drive the live CareFund site scene by scene and capture timestamped frames.
python video/record.py <frames_dir>"""
import asyncio, json, sys, time, subprocess
from pathlib import Path
from playwright.async_api import async_playwright

URL = "https://saiprakash3-ai.github.io/carefund/"
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
GAP = 0.9
dur = {s["id"]: float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", f"video/{s['id']}.mp3"]).decode())
       for s in json.load(open("video/narration.json", encoding="utf-8"))}
frames, marks, running = [], {}, True

async def capture(page, t0):
    i = 0
    while running:
        b = await page.screenshot(type="jpeg", quality=88)
        t = time.perf_counter() - t0
        (OUT / f"f{i:05d}.jpg").write_bytes(b); frames.append((t, f"f{i:05d}.jpg")); i += 1

async def scroll_to(page, sel, block="start"):
    await page.evaluate("([s,b]) => document.querySelector(s).scrollIntoView({behavior:'smooth', block:b})", [sel, block])

async def scroll_by(page, y):
    await page.evaluate("y => window.scrollBy({top:y, behavior:'smooth'})", y)

async def click_text(page, text):
    await page.get_by_role("button", name=text).first.click()

async def main():
    global running
    async with async_playwright() as p:
        br = await p.chromium.launch(channel="msedge")
        ctx = await br.new_context(viewport={"width": 1280, "height": 720}, device_scale_factor=1.5)
        page = await ctx.new_page()
        await page.goto(URL); await page.evaluate("localStorage.clear()")
        # warm the photo model cache, then start clean
        await click_text(page, "Kitten litter + photos")
        await page.wait_for_selector(".photo-grid figure img", timeout=60000); await page.wait_for_timeout(4000)
        await page.goto(URL); await page.evaluate("localStorage.clear()"); await page.reload()
        await page.wait_for_timeout(1500)
        t0 = time.perf_counter(); cap = asyncio.create_task(capture(page, t0))
        async def scene(sid, fn):
            marks[sid] = time.perf_counter() - t0
            end = marks[sid] + dur[sid] + GAP
            await fn()
            rest = end - (time.perf_counter() - t0)
            if rest > 0: await asyncio.sleep(rest)
        W = asyncio.sleep
        async def s1():
            await click_text(page, "Senior dog, 1 photo"); await W(1)
        async def s2():
            await scroll_to(page, "#result"); await W(12); await scroll_by(page, 220)
        async def s3():
            await scroll_to(page, "#fixes", "center")
        async def s4():
            await page.evaluate("window.scrollTo({top:0, behavior:'smooth'})"); await W(0.8)
            await click_text(page, "Kitten litter + photos")
            await page.wait_for_selector(".photo-grid figure img", timeout=30000)
            await W(1); await scroll_to(page, "#photoGrid", "center"); await W(3)
            await page.click(".photo-grid figure[data-i='0']"); await W(6)
            await scroll_to(page, "#fixes", "center")
        async def s5():
            await scroll_to(page, "#photoGrid", "center"); await W(1)
            await page.click(".photo-grid figure[data-i='1']"); await W(1)
            await scroll_to(page, "#payLink", "center"); await W(1.2)
            await page.click("#payLink")
            await page.keyboard.type("https://pay-now-rescue.example.com/donate", delay=45); await W(5)
            await page.fill("#payLink", ""); await page.dispatch_event("#payLink", "input")
        async def s6():
            await page.click("#makeSponsor"); await W(0.5)
            await page.evaluate("window.scrollTo({top:0, behavior:'smooth'})"); await W(3.5); await scroll_by(page, 330); await W(3)
            await page.click("#sponsorBtn"); await W(2.5)
            await page.check("#coTip"); await W(2.5)
            await page.click("#coPay"); await W(1.5)
            await page.evaluate("window.scrollTo({top:0, behavior:'smooth'})")
        async def s7():
            await scroll_to(page, "#tab-sponsor .share-row", "center")
        async def s8():
            await page.click("[data-tab='shelter']"); await W(1)
            await page.click("#demoShelter"); await W(3); await scroll_to(page, "#shelterSummary")
        async def s9():
            await page.click("[data-tab='about']"); await W(1)
            await scroll_to(page, "img[src='validation.png']", "center")
        async def s10():
            await scroll_to(page, "#judging", "start")
        async def s11():
            await page.click("[data-tab='planner']"); await page.evaluate("window.scrollTo({top:0})")
        for sid, fn in [("s1", s1), ("s2", s2), ("s3", s3), ("s4", s4), ("s5", s5), ("s6", s6), ("s7", s7), ("s8", s8), ("s9", s9), ("s10", s10), ("s11", s11)]:
            await scene(sid, fn)
        running = False; await cap
        errs = []
        await br.close()
    json.dump({"frames": frames, "marks": marks, "end": frames[-1][0]}, open(OUT / "timeline.json", "w"))
    print("frames", len(frames), "fps", round(len(frames) / frames[-1][0], 1), "marks", {k: round(v, 1) for k, v in marks.items()})

asyncio.run(main())
