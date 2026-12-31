from playwright.sync_api import sync_playwright
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from threading import Thread
from pathlib import Path
import os,json
os.chdir(Path(__file__).resolve().parents[1]/"app")
server=ThreadingHTTPServer(("127.0.0.1",0),SimpleHTTPRequestHandler);Thread(target=server.serve_forever,daemon=True).start()
with sync_playwright() as p:
 browser=p.chromium.launch(headless=True);ctx=browser.new_context(viewport={"width":320,"height":800},accept_downloads=True);page=ctx.new_page()
 errors=[];page.on("pageerror",lambda e:errors.append(str(e)))
 page.goto(f"http://127.0.0.1:{server.server_port}/pilot.html")
 assert page.locator("#stress tr").count()==3
 assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
 page.get_by_role("button",name="Load synthetic example").click();page.get_by_role("button",name="Calculate outcomes").click()
 assert "SYNTHETIC EXAMPLE" in page.locator("#result").inner_text()
 assert "Below the planned" in page.locator("#result").inner_text()
 with page.expect_download() as d:page.get_by_role("button",name="Export aggregate JSON").click()
 result=json.loads(Path(d.value.path()).read_text());assert result["mode"]=="example";assert result["arms"]["treatment"]["donors"]==2
 page.locator("#receipts").fill("bad");page.get_by_role("button",name="Calculate outcomes").click()
 assert "exact template" in page.locator("#status").inner_text() and page.locator("#save").is_disabled()
 page.get_by_role("button",name="Clear / begin actual pilot").click();assert page.locator("#receipts").input_value()==""
 assert not errors,errors
 browser.close();print("PASS: V7 browser smoke (mobile, example, reconciliation/export, input rejection, clear, no runtime errors)")
