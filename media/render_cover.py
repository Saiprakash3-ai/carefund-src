"""Render media/cover.html to the gallery cover, the 560x280 card and the YouTube thumbnail.
python media/render_cover.py"""
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright

M = Path(__file__).parent
with sync_playwright() as p:
    br = p.chromium.launch(channel="msedge", headless=True)
    page = br.new_page(viewport={"width": 1600, "height": 900}, device_scale_factor=1)
    page.goto((M / "cover.html").resolve().as_uri()); page.wait_for_timeout(600)
    page.screenshot(path=str(M / "00_cover_1600x900.png"))
    br.close()
im = Image.open(M / "00_cover_1600x900.png").convert("RGB")
im.resize((1280, 720), Image.LANCZOS).save(M / "youtube_thumbnail_1280x720.png")
w, h = im.size; ch = w // 2; top = (h - ch) // 2
im.crop((0, top, w, top + ch)).resize((1120, 560), Image.LANCZOS).save(M / "card_1120x560.png")
print("ok")
