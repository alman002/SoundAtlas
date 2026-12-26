"""Render a real dashboard screenshot and exercise upload, reset and error UI.

Optional developer tool: pip install playwright && playwright install chromium
Set CHROMIUM_PATH to use an existing Chromium instead of Playwright's bundle.
"""

import os, threading
from http.server import HTTPServer
from playwright.sync_api import sync_playwright
from soundatlas.audio import ROOT
from soundatlas.server import Handler


def main():
    service = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=service.serve_forever, daemon=True)
    thread.start()
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(
                executable_path=os.getenv("CHROMIUM_PATH") or None, headless=True
            )
            page = browser.new_page(
                viewport={"width": 1280, "height": 960},
                device_scale_factor=1,
                color_scheme="light",
            )
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(f"http://127.0.0.1:{service.server_port}")
            page.locator("#rank .row").nth(2).wait_for()
            page.locator("#stats .kpi").nth(3).wait_for()
            assert page.locator("#spec").evaluate("e => e.width===155 && e.height===48")
            page.screenshot(
                path=str(ROOT / "docs/dashboard.png"),
                full_page=True,
                animations="disabled",
            )
            page.locator("#file").set_input_files(str(ROOT / "assets/example.wav"))
            page.locator("#clipname").filter(has_text="example.wav").wait_for()
            page.locator("#file").set_input_files(
                {"name": "invalid.wav", "mimeType": "audio/wav", "buffer": b"broken"}
            )
            page.locator("#status.err").wait_for()
            page.locator("#demo").click()
            page.locator("#clipname").filter(has_text="Field sample").wait_for()
            page.locator("summary").click()
            assert page.locator("#matrix tr").count() == 11
            page.set_viewport_size({"width": 390, "height": 844})
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            assert not errors, errors
            browser.close()
    finally:
        service.shutdown()
        service.server_close()
        thread.join()


if __name__ == "__main__":
    main()
