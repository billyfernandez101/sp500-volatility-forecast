"""Visit each Streamlit site in a real browser so it never goes 12 hours without traffic.

Run every few hours by .github/workflows/keep-awake.yml. If a site is asleep, this clicks
Streamlit's "Yes, get this app back up!" button and waits for it to finish starting.
The sites to visit are listed in the APP_URLS setting of the workflow, separated by spaces.
"""
import os
import re
import sys
import time

from playwright.sync_api import sync_playwright

WAKE_BUTTON = re.compile(r"get this app back up", re.I)
STARTUP_LIMIT = 240  # seconds to wait for a sleeping app to start


def app_loaded(page):
    """True once the Streamlit app itself has rendered (Community Cloud shows it inside a frame)."""
    return any(f.locator('[data-testid="stApp"]').count() > 0 for f in page.frames)


def visit(browser, url):
    page = browser.new_page()
    page.goto(url, wait_until="domcontentloaded", timeout=90_000)
    page.wait_for_timeout(5_000)
    woke = False
    button = page.get_by_role("button", name=WAKE_BUTTON)
    if button.count() > 0:
        button.first.click()
        woke = True
    deadline = time.time() + STARTUP_LIMIT
    while time.time() < deadline and not app_loaded(page):
        page.wait_for_timeout(5_000)
    if not app_loaded(page):
        page.close()
        return False, f"{url}: the app didn't load within {STARTUP_LIMIT} seconds"
    page.wait_for_timeout(20_000)  # stay a little while so the visit registers
    page.close()
    return True, f"{url}: {'was asleep, now woken up' if woke else 'awake'}"


def main():
    urls = os.environ.get("APP_URLS", "").split() or sys.argv[1:]
    if not urls:
        sys.exit("No sites to visit. Add them to APP_URLS in the workflow file.")
    failures = 0
    with sync_playwright() as p:
        browser = p.chromium.launch()
        for url in urls:
            try:
                ok, message = visit(browser, url)
            except Exception as e:
                ok, message = False, f"{url}: couldn't open the page ({e.__class__.__name__}: {e})"
            print(message)
            failures += not ok
        browser.close()
    if failures:
        sys.exit(f"{failures} site(s) didn't load. Check the messages above.")


if __name__ == "__main__":
    main()
