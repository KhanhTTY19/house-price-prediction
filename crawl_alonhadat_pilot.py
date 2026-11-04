"""Crawl Alonhadat house-for-sale listing pages (IT4142E capstone).

Only list pages are fetched; they are allowed by https://alonhadat.com.vn/robots.txt.
Seller names and phone numbers are not collected. Rows are appended after every page,
so a stopped run can continue with --start-page.

Usage: python crawl_alonhadat_pilot.py --pages 1000 --out data/alonhadat_list.csv
"""
import argparse
import csv
import os
import random
import re
import time
import urllib.robotparser

import requests
from bs4 import BeautifulSoup

BASE = "https://alonhadat.com.vn"
USER_AGENT = "HUST-IT4142E-student-project/0.1 (academic pilot; low rate)"
DELAY_SECONDS = 5
BACKOFF_MINUTES = [15, 30, 60]
FIELDS = [
    "listing_id", "url", "title", "description_brief", "date_posted", "price_vnd",
    "price_text", "area_m2", "bedrooms", "floors", "street_width_text", "direction",
    "parking", "street", "ward", "province", "old_address", "source",
]


def text_of(node):
    return node.get_text(" ", strip=True) if node else ""


def parse_article(article):
    link = article.select_one("a[itemprop=url]")
    href = link["href"] if link else ""
    id_match = re.search(r"-(\d+)\.html?$", href)
    price = article.select_one(".price [itemprop=price]")
    brief = article.select_one(".brief")
    if brief and brief.select_one(".view-detail"):
        brief.select_one(".view-detail").extract()
    date = article.select_one("time[itemprop=datePosted]")
    return {
        "listing_id": id_match.group(1) if id_match else "",
        "url": BASE + href,
        "title": text_of(article.select_one(".property-title")),
        "description_brief": text_of(brief),
        "date_posted": date.get("datetime", "") if date else "",
        "price_vnd": price.get("content", "") if price else "",
        "price_text": text_of(price),
        "area_m2": text_of(article.select_one(".area [itemprop=value]")),
        "bedrooms": text_of(article.select_one(".bedroom [itemprop=value]")),
        "floors": text_of(article.select_one(".floors")),
        "street_width_text": text_of(article.select_one(".street-width")),
        "direction": text_of(article.select_one(".direction span")),
        "parking": int(article.select_one(".parking") is not None),
        "street": text_of(article.select_one("[itemprop=streetAddress]")),
        "ward": text_of(article.select_one("[itemprop=addressLocality]")),
        "province": text_of(article.select_one("[itemprop=addressRegion]")),
        "old_address": text_of(article.select_one(".old-address span")),
        "source": "alonhadat",
    }


def wait(delay):
    time.sleep(max(delay, DELAY_SECONDS) * random.uniform(1, 1.5))


def get_politely(session, url, backoff_minutes=BACKOFF_MINUTES):
    """GET url; on 429/503 or a network error, wait (Retry-After or backoff_minutes) and retry.

    Returns the last response, or None if the network never answered.
    """
    response = None
    for minutes in list(backoff_minutes) + [None]:
        try:
            response = session.get(url, timeout=30)
            if response.status_code not in (429, 503):
                return response
            status = f"HTTP {response.status_code}"
            retry_after = response.headers.get("Retry-After", "")
        except requests.RequestException as error:
            status, retry_after = f"network error {error.__class__.__name__}", ""
        if minutes is None:
            break
        seconds = max(int(retry_after) if retry_after.isdigit() else 0, minutes * 60)
        print(f"{time.strftime('%H:%M')} {status} on {url}; waiting {seconds // 60} min", flush=True)
        time.sleep(seconds)
    return response


def page_url(page):
    return f"{BASE}/can-ban-nha" if page == 1 else f"{BASE}/can-ban-nha/trang-{page}"


def load_seen(path):
    if not os.path.exists(path):
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        return {row["listing_id"] for row in csv.DictReader(f)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pages", type=int, default=30, help="last page to fetch")
    parser.add_argument("--start-page", type=int, default=1)
    parser.add_argument("--delay", type=float, default=DELAY_SECONDS, help="seconds between requests")
    parser.add_argument("--out", default="data/alonhadat_pilot.csv")
    parser.add_argument("--backoff-minutes", type=int, nargs="+", default=BACKOFF_MINUTES,
                        help="waits before each retry after HTTP 429/503")
    args = parser.parse_args()

    robots = urllib.robotparser.RobotFileParser(f"{BASE}/robots.txt")
    robots.read()
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    seen = load_seen(args.out)
    is_new_file = not os.path.exists(args.out)
    blocked = False

    with open(args.out, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if is_new_file:
            writer.writeheader()
        for page in range(args.start_page, args.pages + 1):
            url = page_url(page)
            if not robots.can_fetch(USER_AGENT, url):
                print(f"robots.txt disallows {url}; stopping")
                break
            response = get_politely(session, url, args.backoff_minutes)
            if response is None or response.status_code != 200:
                print(f"{time.strftime('%H:%M')} HTTP {getattr(response, 'status_code', '-')} on {url}; stopping")
                blocked = True
                break
            articles = BeautifulSoup(response.text, "lxml").select("article.property-item")
            new_rows = 0
            for article in articles:
                row = parse_article(article)
                if row["listing_id"] and row["listing_id"] not in seen:
                    seen.add(row["listing_id"])
                    writer.writerow(row)
                    new_rows += 1
            f.flush()
            print(f"page {page}: {len(articles)} articles, {new_rows} new, {len(seen)} unique", flush=True)
            if not articles:
                print("empty page; stopping")
                break
            wait(args.delay)
    print(f"saved {len(seen)} rows in {args.out}")
    if blocked:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
