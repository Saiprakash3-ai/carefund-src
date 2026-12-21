"""Capture product screenshots of the live CareFund site for the Kaggle media gallery.
python media/capture.py [base_url]  -> media/*.png
"""
import sys, time
from pathlib import Path
from playwright.sync_api import sync_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 else "https://saiprakash3-ai.github.io/carefund/"
OUT = Path(__file__).parent
W, H = 1440, 900


def shot(page, name, full=False, clip_sel=None):
    path = OUT / f"{name}.png"
    if clip_sel:
        page.locator(clip_sel).screenshot(path=str(path))
    else:
        page.screenshot(path=str(path), full_page=full)
    print("saved", path.name)


with sync_playwright() as p:
    browser = p.chromium.launch(channel="msedge", headless=True)
    ctx = browser.new_context(viewport={"width": W, "height": H}, device_scale_factor=2)
    page = ctx.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: m.type == "error" and errors.append(m.text))

    # 1. Planner with the kitten-litter example: photos scored on-device, cover picked
    page.goto(BASE, wait_until="networkidle")
    page.get_by_role("button", name="Kitten litter + photos").click()
    page.wait_for_selector(".photo-grid figure.cover", timeout=90000)
    time.sleep(1.5)
    shot(page, "01_planner_forecast")
    # Photo panel + fixes: make the cage photo the cover so the app recommends switching back
    page.get_by_role("img", name="Pet photo 1").click()
    time.sleep(0.8)
    page.locator("#photoGrid").scroll_into_view_if_needed()
    page.evaluate("window.scrollBy(0, -260)")
    time.sleep(0.5)
    shot(page, "02_photo_cover_picker")
    shot(page, "03_what_shortens_the_wait", clip_sel="#fixes >> xpath=..")
    # put the best cover back before sharing
    page.get_by_role("img", name="Pet photo 2").click()
    time.sleep(0.5)

    # 2. Sponsor page from the share link (as a donor would open it)
    page.get_by_role("button", name="Open sponsor page").click()
    time.sleep(1)
    share_url = page.url
    donor = ctx.new_page()
    donor.goto(share_url, wait_until="networkidle")
    time.sleep(1)
    donor.evaluate("window.scrollTo(0,0)")
    shot(donor, "04_sponsor_page", full=True)
    # sandbox checkout dialog
    time.sleep(4.2)                       # minimum dwell time before checkout is allowed
    donor.get_by_role("button", name="Sponsor Midnight trio").click()
    time.sleep(0.6)
    shot(donor, "05_sandbox_checkout")
    donor.get_by_role("button", name="Confirm sandbox gift").click()
    time.sleep(1)
    donor.evaluate("window.scrollTo(0,0)")
    shot(donor, "06_sponsor_after_gift")
    (OUT / "share_link.txt").write_text(share_url)

    # 3. Shelter triage on the 150-pet demo shelter
    page.goto(BASE, wait_until="networkidle")
    page.get_by_role("tab", name="Shelter triage").click()
    page.get_by_role("button", name="Load demo shelter (150 pets)").click()
    page.wait_for_selector("#shelterTable tbody tr")
    time.sleep(1)
    shot(page, "07_shelter_triage")

    # 4. How it works: validation table
    page.get_by_role("tab", name="How it works").click()
    time.sleep(0.5)
    shot(page, "08_how_it_works", full=True)

    # 5. Mobile view of the sponsor page (donors mostly arrive on phones)
    m = browser.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=3, is_mobile=True)
    mp = m.new_page()
    mp.goto(share_url, wait_until="networkidle")
    time.sleep(1)
    shot(mp, "09_sponsor_mobile")

    browser.close()
    print("console/page errors:", errors or "none")
