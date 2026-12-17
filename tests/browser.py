import os

from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    b = p.chromium.launch(executable_path=os.getenv("CHROME"), args=["--no-sandbox"])
    page = b.new_page(viewport={"width": 1300, "height": 890})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto("http://127.0.0.1:8090")
    page.wait_for_selector("strong", timeout=8000)
    page.screenshot(path="reports/dashboard.png")
    for i, sel in enumerate(
        [
            "strong",
            "[data-j]",
            "strong",
            "#train",
            "#s1:not(:empty)",
            "strong",
            "strong",
            "table",
        ]
    ):
        page.locator("nav button").nth(i).click()
        page.wait_for_selector(sel, timeout=5000)
        if i == 3:
            page.click("#train")
            page.wait_for_function(
                "document.querySelector('pre').textContent.includes('Running')"
            )
            page.click("#end")
            page.wait_for_function(
                "document.querySelector('pre').textContent.includes('Exit')"
            )
        print(i, sel, flush=True)
    assert not errors, errors
    b.close()
