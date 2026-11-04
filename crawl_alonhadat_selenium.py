"""Crawl Alonhadat with a automated browser (Selenium), as allowed by Alonhadat's reply email.

Conditions from that email, enforced here: at least 10 s between page loads, no personal data
(names, phones, accounts are never read; phone numbers in text are masked), raw data stays
internal, and the source "Alonhadat.com.vn" is named in reports and slides.
A plain `requests` crawler gets HTTP 429, so pages are loaded in headless Chrome.
Rows are appended after every page; rerunning resumes where it stopped.

Usage:
  python crawl_alonhadat_selenium.py verify      (once: a person solves the CAPTCHA in a visible Chrome)
  python crawl_alonhadat_selenium.py list   --start-page 41 --pages 240 --out data/alonhadat_list.csv
  python crawl_alonhadat_selenium.py detail --target 3000
"""
import argparse
import csv
import os
import random
import subprocess
import time
import urllib.robotparser

import pandas as pd
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.common.exceptions import TimeoutException, WebDriverException
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

from crawl_alonhadat_detail import FIELDS as DETAIL_FIELDS, OUT as DETAIL_OUT, balanced_sample, parse_detail
from crawl_alonhadat_pilot import BASE, FIELDS as LIST_FIELDS, load_seen, page_url, parse_article

MIN_DELAY_SECONDS = 10
PROFILE_DIR = "data/chrome_profile"
HUMAN_WAIT_SECONDS = 30 * 60
BLOCK_MARKERS = ("xác minh", "robot", "429", "too many requests", "just a moment", "access denied")


def wait(delay):
    time.sleep(max(delay, MIN_DELAY_SECONDS) * random.uniform(1, 1.5))


def start_browser(headed=False):
    """Chrome keeps its cookies in PROFILE_DIR, so a human check passed once is remembered."""
    options = webdriver.ChromeOptions()
    options.add_argument(f"--user-data-dir={os.path.abspath(PROFILE_DIR)}")
    if not headed:
        options.add_argument("--headless=new")
    options.add_argument("--window-size=1280,900")
    options.add_argument("--lang=vi-VN")
    # Alonhadat's reply email allows a browser fingerprint like a normal user's: hide the automation flags.
    options.add_argument("--disable-blink-features=AutomationControlled")
    options.add_experimental_option("excludeSwitches", ["enable-automation"])
    options.add_experimental_option("useAutomationExtension", False)
    driver = webdriver.Chrome(options=options)
    driver.set_page_load_timeout(45)
    user_agent = driver.execute_script("return navigator.userAgent").replace("HeadlessChrome", "Chrome")
    driver.execute_cdp_cmd("Network.setUserAgentOverride", {"userAgent": user_agent, "acceptLanguage": "vi-VN,vi;q=0.9,en;q=0.6"})
    driver.execute_cdp_cmd("Page.addScriptToEvaluateOnNewDocument", {"source":
        "Object.defineProperty(navigator, 'webdriver', {get: () => undefined});"
        "Object.defineProperty(navigator, 'languages', {get: () => ['vi-VN', 'vi', 'en']});"})
    return driver


def ask_person(driver, ready_selector):
    """CAPTCHA page shown: tell the person, wait for them to solve it in the open window."""
    print(f"{time.strftime('%H:%M')} CAPTCHA: solve it in the Chrome window (waiting up to 30 min)", flush=True)
    subprocess.run(["notify-send", "-u", "critical", "Alonhadat crawler", "Giải CAPTCHA trong cửa sổ Chrome"],
                   check=False, stderr=subprocess.DEVNULL)
    driver.switch_to.window(driver.current_window_handle)
    try:
        WebDriverWait(driver, HUMAN_WAIT_SECONDS, poll_frequency=3).until(
            EC.presence_of_element_located((By.CSS_SELECTOR, ready_selector)))
    except TimeoutException:
        return False
    print(f"{time.strftime('%H:%M')} CAPTCHA solved, continuing", flush=True)
    time.sleep(3)
    return True


def fetch(driver, url, ready_selector, interactive=False):
    """Load url, return page HTML, or None if the site refused (429/challenge) or nothing loaded."""
    try:
        driver.get(url)
        WebDriverWait(driver, 15).until(EC.presence_of_element_located((By.CSS_SELECTOR, ready_selector)))
    except TimeoutException:
        pass
    except WebDriverException as error:
        print(f"{time.strftime('%H:%M')} browser error on {url}: {error.__class__.__name__}", flush=True)
        return None
    html = driver.page_source
    if not driver.find_elements(By.CSS_SELECTOR, ready_selector):
        head = (driver.title + " " + BeautifulSoup(html, "lxml").get_text(" ", strip=True)[:300]).lower()
        reason = next((m for m in BLOCK_MARKERS if m in head), "page without expected content")
        print(f"{time.strftime('%H:%M')} {reason} on {url}", flush=True)
        if interactive and reason in ("xác minh", "robot") and ask_person(driver, ready_selector):
            return driver.page_source
        return None
    return html


def robots():
    parser = urllib.robotparser.RobotFileParser(f"{BASE}/robots.txt")
    parser.read()
    return parser


def crawl_list(args):
    seen = load_seen(args.out)
    rules, driver = robots(), start_browser(headed=args.interactive)
    is_new_file = not os.path.exists(args.out)
    try:
        with open(args.out, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=LIST_FIELDS)
            if is_new_file:
                writer.writeheader()
            for page in range(args.start_page, args.pages + 1):
                url = page_url(page)
                if not rules.can_fetch("*", url):
                    print(f"robots.txt disallows {url}; stopping")
                    return 1
                html = fetch(driver, url, "article.property-item", args.interactive)
                if html is None:
                    print(f"stopping at page {page}; rerun later to resume")
                    return 1
                articles = BeautifulSoup(html, "lxml").select("article.property-item")
                new_rows = 0
                for article in articles:
                    row = parse_article(article)
                    if row["listing_id"] and row["listing_id"] not in seen:
                        seen.add(row["listing_id"])
                        writer.writerow(row)
                        new_rows += 1
                f.flush()
                print(f"page {page}: {len(articles)} articles, {new_rows} new, {len(seen)} unique", flush=True)
                wait(args.delay)
    finally:
        driver.quit()
    return 0


def crawl_detail(args):
    sample, _ = balanced_sample(pd.read_csv(args.list, dtype={"listing_id": str}), args.target)
    done = set(pd.read_csv(DETAIL_OUT, dtype={"listing_id": str})["listing_id"]) if os.path.exists(DETAIL_OUT) else set()
    todo = sample[~sample["listing_id"].isin(done)]
    print("sample", len(sample), "already done", len(done), "to do", len(todo), flush=True)
    rules, driver = robots(), start_browser(headed=args.interactive)
    is_new_file = not os.path.exists(DETAIL_OUT)
    try:
        with open(DETAIL_OUT, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=DETAIL_FIELDS)
            if is_new_file:
                writer.writeheader()
            for count, (listing_id, url) in enumerate(zip(todo["listing_id"], todo["url"]), start=1):
                if count > args.max_requests:
                    break
                if not rules.can_fetch("*", url):
                    continue
                html = fetch(driver, url, "section.detail", args.interactive)
                if html is None:
                    print(f"stopping after {count - 1} detail pages; rerun later to resume")
                    return 1
                text, attributes = parse_detail(html)
                writer.writerow({"listing_id": listing_id, "description_full": text,
                                 "attributes_json": pd.Series(attributes).to_json(force_ascii=False),
                                 "http_status": 200})
                f.flush()
                if count % 50 == 0:
                    print(f"{count} detail pages done", flush=True)
                wait(args.delay)
    finally:
        driver.quit()
    return 0


def verify(args):
    """Open a visible browser; a person solves Alonhadat's CAPTCHA, then the crawl reuses the session."""
    driver = start_browser(headed=True)
    try:
        driver.get(page_url(1))
        print("Chrome window open: solve the CAPTCHA on the page (waiting up to 10 minutes)", flush=True)
        WebDriverWait(driver, 600, poll_frequency=3).until(
            EC.presence_of_element_located((By.CSS_SELECTOR, "article.property-item")))
        print("verified: list page visible", flush=True)
        time.sleep(3)
    finally:
        driver.quit()
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["verify", "list", "detail"])
    parser.add_argument("--start-page", type=int, default=41)
    parser.add_argument("--pages", type=int, default=240, help="last list page to fetch")
    parser.add_argument("--out", default="data/alonhadat_list.csv")
    parser.add_argument("--list", default="data/alonhadat_list.csv")
    parser.add_argument("--target", type=int, default=3000)
    parser.add_argument("--max-requests", type=int, default=5000)
    parser.add_argument("--interactive", action="store_true",
                        help="visible window; on a CAPTCHA wait for a person to solve it instead of stopping")
    parser.add_argument("--delay", type=float, default=12, help="seconds between page loads (min 10, plus up to 50%% jitter)")
    args = parser.parse_args()
    raise SystemExit({"verify": verify, "list": crawl_list, "detail": crawl_detail}[args.mode](args))


if __name__ == "__main__":
    main()
