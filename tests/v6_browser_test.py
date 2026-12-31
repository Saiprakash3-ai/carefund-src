"""Browser checks for the local static app. Never perform a real payment."""
import sys, subprocess, time, json, os
from pathlib import Path
from playwright.sync_api import sync_playwright, expect
kind=sys.argv[1] if len(sys.argv)>1 else "chromium"
server=subprocess.Popen([sys.executable,"-m","http.server","8765","--bind","127.0.0.1","--directory","app"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
checks=[]
def check(name,ok):
    assert ok, name
    checks.append(name);print("PASS",name,flush=True)
def click(page,selector):page.locator(selector).click()
try:
    time.sleep(.6)
    with sync_playwright() as p:
        browser=getattr(p,kind).launch()
        context=browser.new_context(viewport={"width":1280,"height":900},accept_downloads=True)
        page=context.new_page(); errors=[];page.on("pageerror",lambda e: errors.append(str(e)))
        page.goto("http://127.0.0.1:8765/")
        expect(page.locator("#result")).to_contain_text("1,379")
        check("existing forecast totals", "119" in page.locator("#result").inner_text())
        page.locator("#f-Age").fill("12"); expect(page.locator("#result .big").first).not_to_have_text("119")
        check("fresh input re-predicts",True)
        page.locator("#f-Quantity").fill("999");page.locator("#f-Quantity").blur();expect(page.locator("#f-Quantity")).to_have_value("20")
        check("out of range quantity bounded",True)
        page.locator("#f-Quantity").fill("1");page.locator("#f-Name").fill("Fresh test pet")
        click(page,"#makeSponsor");expect(page.locator("#sponsorView")).to_contain_text("Fresh test pet")
        check("fresh sponsor generated",True)
        url=page.url; page.reload();expect(page.locator("#sponsorView")).to_contain_text("Fresh test pet")
        click(page,"#tabbtn-planner");click(page,"#tabbtn-sponsor");expect(page.locator("#sponsorView")).to_contain_text("Fresh test pet")
        check("shared campaign survives reload and tab navigation",True)
        click(page,"#sponsorBtn");expect(page.locator("#checkout")).to_be_visible();page.wait_for_timeout(4200)
        page.locator("#coAmount").fill("63");click(page,"#coPay");expect(page.locator("#sponsorView")).to_contain_text("1 test gift")
        check("simulated donation only",True)
        click(page,"#tabbtn-planner");page.locator("#payLink").fill("https://paypal.com.evil.example");expect(page.locator("#payLinkMsg")).to_contain_text("Only https")
        check("lookalike payment link rejected",True)
        page.locator("#payLink").fill("https://paypal.com/");click(page,"#makeSponsor")
        expect(page.locator("#sponsorView")).to_contain_text("Payment totals are not verified")
        click(page,"#sponsorBtn");expect(page.locator("#coAmount")).to_be_hidden();click(page,"#checkout button[value=cancel]")
        check("external payment disclosure, no redirect executed",True)
        click(page,"#tabbtn-shelter");click(page,"#demoShelter");expect(page.locator("#shelterSummary")).to_contain_text("110,865");expect(page.locator("#shelterSummary")).to_contain_text("36 / 150")
        check("150-pet demo and totals",True)
        page.locator('[data-sort="days"]').focus();page.keyboard.press("Enter");expect(page.locator('th[aria-sort="descending"] [data-sort="days"]')).to_be_visible()
        page.locator(".pet-open").first.focus();page.keyboard.press("Enter");expect(page.locator("#tabbtn-planner")).to_have_attribute("aria-selected","true")
        check("keyboard sorting and opening pet",True)
        click(page,"#tabbtn-shelter")
        page.locator("#csvFile").set_input_files({"name":"bad.csv","mimeType":"text/csv","buffer":b"Type,Age\n9,3"})
        expect(page.locator("#shelterStatus")).to_contain_text("Invalid Type")
        expect(page.locator("#shelterSummary")).to_contain_text("110,865")
        check("invalid CSV rejected and prior results retained",True)
        page.locator("#csvFile").set_input_files({"name":"ok.csv","mimeType":"text/csv","buffer":b"Type,Age,Name,Description\n1,5,=1+1,Friendly"})
        expect(page.locator("#shelterStatus")).to_contain_text("Loaded 1 pets")
        with page.expect_download() as dl:click(page,"#exportCsv")
        check("fresh upload and spreadsheet-safe export","'=1+1" in Path(dl.value.path()).read_text())
        click(page,"#tabbtn-about");expect(page.locator("#impactNet")).to_contain_text("1,088.10")
        page.locator("#iconversion").fill("0");expect(page.locator("#impactNet")).to_contain_text("0.00")
        check("impact scenario reacts to fresh input",True)
        for width in [320,390,768]:
            page.set_viewport_size({"width":width,"height":844})
            for selector in ["#tabbtn-planner","#tabbtn-shelter","#tabbtn-about","#tabbtn-sponsor"]:
                click(page,selector)
                check(f"{width}px {selector} no page overflow",page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1"))
        check("no uncaught page errors",not errors)
        # Offline requires complete shell caching and service-worker support.
        page.goto("http://127.0.0.1:8765/")
        page.wait_for_function("navigator.serviceWorker && navigator.serviceWorker.controller !== null",timeout=20000)
        context.set_offline(True);page.reload();expect(page.locator("#result")).to_contain_text("1,379")
        click(page,"#tabbtn-shelter");click(page,"#demoShelter");expect(page.locator("#shelterSummary")).to_contain_text("110,865")
        check("offline planner and demo triage",True)
        context.set_offline(False);browser.close()
finally:
    server.terminate()
    print(json.dumps({"browser":kind,"passed":len(checks),"checks":checks},indent=2),flush=True)
