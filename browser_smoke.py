"""Optional browser smoke test. Start uvicorn first and install Playwright + Chromium."""

from playwright.sync_api import sync_playwright
import sys, shutil

with sync_playwright() as a:
    browser = a.chromium.launch(executable_path=shutil.which("chromium"))
    page = browser.new_page()
    page.goto("http://127.0.0.1:" + (sys.argv[1] if len(sys.argv) > 1 else "8000"))
    page.locator("form button").click()
    page.wait_for_selector("#out strong", timeout=240000)
    print(page.locator("#out").inner_text()[:600])
    if page.title() == "FinAgent":
        page.get_by_text("Escalate case", exact=True).click()
        page.get_by_text("Reviewer decision · Escalated").wait_for()
    page.reload()
    page.wait_for_selector("#log button")
    if page.title() == "FinAgent":
        page.get_by_text("Reviewer decision · Escalated").wait_for()
    page.set_viewport_size({"width": 390, "height": 844})
    assert page.evaluate("document.documentElement.scrollWidth<=390")
    browser.close()
