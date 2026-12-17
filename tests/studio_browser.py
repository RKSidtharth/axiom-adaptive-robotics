import os
from pathlib import Path

from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    b = p.chromium.launch(
        executable_path=os.getenv("CHROME"),
        args=[
            "--no-sandbox",
            "--use-gl=angle",
            "--use-angle=swiftshader",
            "--enable-unsafe-swiftshader",
        ],
    )
    for url in (
        "http://127.0.0.1:8090/studio",
        Path("reports/AXIOM-Replay.html").absolute().as_uri(),
    ):
        page = b.new_page(viewport={"width": 1400, "height": 880})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on(
            "console",
            lambda e: print(e.text[:120], flush=True) if e.type == "error" else None,
        )
        page.goto(url)
        page.wait_for_selector("canvas", timeout=18000)
        page.wait_for_function(
            "document.querySelector('#insight').innerText.includes('Disabled J3')",
            timeout=65000,
        )
        page.click("#pause")
        page.screenshot(
            path="reports/adaptive.png"
            if url.startswith("http")
            else "../offline-adaptive.png",
            full_page=True,
        )
        print("Verified integrated workflow", url[:4], flush=True)
        for i in range(9):
            page.locator("nav button").nth(i).click()
            page.wait_for_function(
                '!document.querySelector("#badge").textContent.includes("Starting") && parseInt(document.querySelector("#count").textContent)>=2',
                timeout=13000,
            )
            if i == 0:
                page.click("#pause")
                page.screenshot(
                    path="reports/studio.png"
                    if url.startswith("http")
                    else "../offline.png"
                )
                page.click("#pause")
            print(url[:4], i, page.locator("#badge").inner_text(), flush=True)
        assert not errors, errors
        page.close()
    b.close()
