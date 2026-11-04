"""Fetch Alonhadat detail pages for a province-balanced sample of crawled listings.

Each province gets an equal share of the target; provinces with fewer listings give their
spare share to the others. Contact names and phone numbers are never parsed, and phone
numbers inside descriptions are masked. Done listings are skipped, so runs can be repeated.

Usage: python crawl_alonhadat_detail.py --list data/alonhadat_list.csv --target 5000 --max-requests 1000
"""
import argparse
import csv
import os
import re
import time
import unicodedata
import urllib.robotparser

import pandas as pd
import requests
from bs4 import BeautifulSoup

from crawl_alonhadat_pilot import BACKOFF_MINUTES, BASE, DELAY_SECONDS, USER_AGENT, get_politely, wait
from crawl_chotot import mask_phones

OUT = "data/alonhadat_detail.csv"
EMPTY_VALUES = {"", "---", "_", "-"}
FIELDS = ["listing_id", "description_full", "attributes_json", "http_status"]


def slug(label):
    text = unicodedata.normalize("NFD", label.lower()).replace("đ", "d")
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    return re.sub(r"[^a-z0-9]+", "_", text).strip("_")


def parse_detail(page_html):
    soup = BeautifulSoup(page_html, "lxml")
    attributes = {}
    table = soup.select_one("section.moreinfor1 table")
    if table:
        for row in table.select("tr"):
            cells = row.select("td")
            for label_cell, value_cell in zip(cells[0::2], cells[1::2]):
                label = slug(label_cell.get_text(" ", strip=True))
                if value_cell.select_one("img[alt=check]"):
                    value = "1"
                else:
                    value = value_cell.get_text(" ", strip=True)
                if label and value not in EMPTY_VALUES:
                    attributes[label] = value
    description = soup.select_one("section.detail")
    text = ""
    if description:
        heading = description.select_one("h2, h3, .title")
        if heading:
            heading.extract()
        text = re.sub(r"\s+", " ", description.get_text(" ", strip=True))
        text = re.sub(r"^Thông tin chi tiết\s*", "", text)
    return mask_phones(text), attributes


def balanced_sample(listings, target):
    listings = listings.assign(province=listings["old_address"].fillna("").map(lambda a: a.rsplit(",", 1)[-1].strip()))
    sizes = listings["province"].value_counts()
    quota, remaining, open_groups = {}, target, sorted(sizes.index, key=lambda p: sizes[p])
    while open_groups:
        share = remaining // len(open_groups)
        province = open_groups[0]
        if sizes[province] <= share:
            quota[province] = int(sizes[province])
            remaining -= sizes[province]
            open_groups.pop(0)
        else:
            for province in open_groups:
                quota[province] = share
            break
    picked = [group.sample(min(len(group), quota[name]), random_state=42)
              for name, group in listings.groupby("province")]
    return pd.concat(picked), quota


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", default="data/alonhadat_list.csv")
    parser.add_argument("--target", type=int, default=5000)
    parser.add_argument("--max-requests", type=int, default=1000, help="requests in this run")
    parser.add_argument("--delay", type=float, default=DELAY_SECONDS, help="seconds between requests")
    parser.add_argument("--backoff-minutes", type=int, nargs="+", default=BACKOFF_MINUTES,
                        help="waits before each retry after HTTP 429/503")
    args = parser.parse_args()

    sample, quota = balanced_sample(pd.read_csv(args.list, dtype={"listing_id": str}), args.target)
    print("sample size", len(sample), "provinces", len(quota), "largest quota", max(quota.values()), flush=True)
    done = set()
    if os.path.exists(OUT):
        done = set(pd.read_csv(OUT, dtype={"listing_id": str})["listing_id"])
    todo = sample[~sample["listing_id"].isin(done)]
    print("already done", len(done), "to do", len(todo), "this run", min(len(todo), args.max_requests), flush=True)

    robots = urllib.robotparser.RobotFileParser(f"{BASE}/robots.txt")
    robots.read()
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    is_new_file = not os.path.exists(OUT)
    with open(OUT, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if is_new_file:
            writer.writeheader()
        for count, (listing_id, url) in enumerate(zip(todo["listing_id"], todo["url"]), start=1):
            if count > args.max_requests:
                break
            if not robots.can_fetch(USER_AGENT, url):
                print(f"robots.txt disallows {url}; skipping")
                continue
            response = get_politely(session, url, args.backoff_minutes)
            if response is None or response.status_code in (403, 429) or response.status_code >= 500:
                print(f"{time.strftime('%H:%M')} HTTP {getattr(response, 'status_code', '-')} on {url}; stopping")
                raise SystemExit(1)
            text, attributes = ("", {}) if response.status_code != 200 else parse_detail(response.text)
            writer.writerow({"listing_id": listing_id, "description_full": text,
                             "attributes_json": pd.Series(attributes).to_json(force_ascii=False),
                             "http_status": response.status_code})
            f.flush()
            if count % 100 == 0:
                print(f"{count} detail pages done", flush=True)
            wait(args.delay)


if __name__ == "__main__":
    main()
