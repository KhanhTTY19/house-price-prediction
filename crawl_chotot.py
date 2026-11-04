"""Collect Chợ Tốt house-for-sale ads through the endpoint permitted by email (IT4142E capstone).

Agreed limits: at most 50 ads per request, at least 3 seconds between calls, no
account_id / account_oid / account_name / avatar in storage, raw data never published.
Only fields in KEEP_FIELDS are written, so any other field in the response is dropped.

Usage:
  python crawl_chotot.py --max-pages 2 --out data/chotot_ads.csv
  python crawl_chotot.py --by-province --discover-pages 200 --pages-per-province 40 --out data/chotot_ads_v2.csv
"""
import argparse
import collections
import csv
import datetime
import os
import re
import time

import requests

ENDPOINT = "https://gateway.chotot.com/v1/public/ad-listing"
USER_AGENT = "HUST-IT4142E-student-project/0.1 (permitted by Cho Tot email; low rate)"
MAX_LIMIT = 50
MIN_DELAY_SECONDS = 3
# Field names beyond the published sample are assumptions; the run prints how often each one appears.
KEEP_FIELDS = [
    "list_id", "list_time", "orig_list_time", "subject", "body", "category", "price", "price_string", "size",
    "rooms", "toilets", "floors", "direction", "width", "length", "house_type",
    "property_legal_document", "region_v2", "region_name", "area_name", "ward_name",
]
COLUMNS = [
    "listing_id", "url", "title", "description_brief", "date_posted", "price_vnd", "price_text",
    "area_m2", "bedrooms", "floors", "street_width_text", "direction", "parking", "street", "ward",
    "province", "old_address", "source", "category", "toilets", "width", "length", "house_type",
    "legal_document", "region_v2", "orig_date_posted",
]
PHONE = re.compile(r"(?<!\d)(?:\+?84|0)(?:[\s.\-]?\d){8,10}(?!\d)")


def mask_phones(text):
    return PHONE.sub("[phone]", text or "")


def to_date(milliseconds):
    if not milliseconds:
        return ""
    return datetime.datetime.fromtimestamp(milliseconds / 1000, datetime.timezone.utc).date().isoformat()


def parse_ad(ad):
    kept = {name: ad.get(name, "") for name in KEEP_FIELDS}
    address = ", ".join(part for part in (kept["ward_name"], kept["area_name"], kept["region_name"]) if part)
    return {
        "listing_id": kept["list_id"],
        "url": f"https://www.chotot.com/{kept['list_id']}.htm",
        "title": mask_phones(kept["subject"]),
        "description_brief": mask_phones(kept["body"]),
        "date_posted": to_date(kept["list_time"]),
        "price_vnd": kept["price"],
        "price_text": kept["price_string"],
        "area_m2": kept["size"],
        "bedrooms": kept["rooms"],
        "floors": kept["floors"],
        "street_width_text": "",
        "direction": kept["direction"],
        "parking": "",
        "street": "",
        "ward": kept["ward_name"],
        "province": kept["region_name"],
        "old_address": address,
        "source": "chotot",
        "category": kept["category"],
        "toilets": kept["toilets"],
        "width": kept["width"],
        "length": kept["length"],
        "house_type": kept["house_type"],
        "legal_document": kept["property_legal_document"],
        "region_v2": kept["region_v2"],
        "orig_date_posted": to_date(kept["orig_list_time"]),
    }


def load_seen(path):
    if not os.path.exists(path):
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        return {row["listing_id"] for row in csv.DictReader(f)}


class Crawler:
    def __init__(self, out_path):
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self.seen = load_seen(out_path)
        self.is_new_file = not os.path.exists(out_path)
        self.out_path = out_path
        self.regions = collections.Counter()
        self.field_counts = collections.Counter()
        self.ads_read = 0
        self.blocked = False

    def crawl(self, writer, base_params, max_pages, start_offset=0):
        """Page through one query; stop on an empty page, a non-200 reply, or max_pages."""
        for page in range(max_pages):
            offset = start_offset + page * MAX_LIMIT
            params = dict(base_params, limit=MAX_LIMIT, o=offset)
            response = self.session.get(ENDPOINT, params=params, timeout=30)
            time.sleep(MIN_DELAY_SECONDS)
            if response.status_code != 200:
                print(f"HTTP {response.status_code} at {params}; stopping without retry")
                self.blocked = True
                return
            ads = response.json().get("ads", [])
            if not ads:
                return
            for ad in ads:
                self.ads_read += 1
                self.regions[(ad.get("region_v2"), ad.get("region_name"))] += 1
                self.field_counts.update(name for name in KEEP_FIELDS if ad.get(name) not in (None, ""))
                row = parse_ad(ad)
                if str(row["listing_id"]) not in self.seen:
                    self.seen.add(str(row["listing_id"]))
                    writer.writerow(row)
            print(f"{base_params} offset {offset}: {len(ads)} ads, {len(self.seen)} unique saved", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", type=int, default=1020)
    parser.add_argument("--region-v2", type=int, help="optional province id")
    parser.add_argument("--max-pages", type=int, default=2)
    parser.add_argument("--start-offset", type=int, default=0)
    parser.add_argument("--by-province", action="store_true",
                        help="discover province ids from the newest ads, then page through each province")
    parser.add_argument("--discover-pages", type=int, default=200)
    parser.add_argument("--pages-per-province", type=int, default=40)
    parser.add_argument("--out", default="data/chotot_ads.csv")
    args = parser.parse_args()

    crawler = Crawler(args.out)
    base = {"cg": args.category, "st": "s"}
    with open(args.out, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if crawler.is_new_file:
            writer.writeheader()
        if not args.by_province:
            params = dict(base, region_v2=args.region_v2) if args.region_v2 else base
            crawler.crawl(writer, params, args.max_pages, args.start_offset)
        else:
            crawler.crawl(writer, base, args.discover_pages)
            province_ids = sorted({rid for rid, _ in crawler.regions if rid})
            print("provinces discovered:", len(province_ids), flush=True)
            for region_id in province_ids:
                if crawler.blocked:
                    break
                crawler.crawl(writer, dict(base, region_v2=region_id), args.pages_per_province)
                f.flush()

    by_region = collections.Counter()
    for (rid, name), count in crawler.regions.items():
        by_region[f"{name} ({rid})"] += count
    print("ads read per province:", dict(by_region.most_common()))
    print("field coverage:", {name: f"{crawler.field_counts[name]}/{crawler.ads_read}" for name in KEEP_FIELDS})


if __name__ == "__main__":
    main()
