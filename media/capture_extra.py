"""Extra gallery shots: validation chart, phone view with the forecast bar, sponsor page safety + sharing.
python media/capture_extra.py [base_url]  -> media/1x_*.png
"""
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 else "https://saiprakash3-ai.github.io/carefund/"
OUT = Path(__file__).parent

with sync_playwright() as p:
    br = p.chromium.launch(channel="msedge", headless=True)

    ctx = br.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=2)
    page = ctx.new_page(); page.goto(BASE); page.wait_for_timeout(1500)
    page.click("[data-tab='about']"); page.wait_for_timeout(800)
    page.locator("#tab-about .card").first.screenshot(path=str(OUT / "10_validation_evidence.png"))

    page.click("[data-tab='planner']")
    page.get_by_role("button", name="Senior dog, 1 photo").click(); page.wait_for_timeout(500)
    page.fill("#payLink", "https://pay-now-rescue.example.com/donate"); page.dispatch_event("#payLink", "input")
    page.locator("#payLink").scroll_into_view_if_needed(); page.wait_for_timeout(400)
    page.locator("#payLink").locator("xpath=ancestor::div[contains(@class,'card')][1]").screenshot(path=str(OUT / "11_scam_link_refused.png"))
    page.fill("#payLink", ""); page.dispatch_event("#payLink", "input")
    page.click("#makeSponsor"); page.wait_for_timeout(800)
    page.locator("#sponsorView").screenshot(path=str(OUT / "12_sponsor_promise_and_sharing.png"))
    ctx.close()

    m = br.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=3, is_mobile=True, has_touch=True)
    page = m.new_page(); page.goto(BASE); page.wait_for_timeout(1500)
    page.evaluate("window.scrollTo(0, 420)"); page.wait_for_timeout(600)
    page.screenshot(path=str(OUT / "13_phone_forecast_bar.png"))
    m.close(); br.close()
print("ok")
