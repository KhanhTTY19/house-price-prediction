"""Append Alonhadat house-for-sale listings to a CSV using requests and BeautifulSoup."""
import argparse
import csv
import re
import time
from pathlib import Path
from urllib.parse import urlsplit

import requests
from bs4 import BeautifulSoup

from crawl_alonhadat import (
    COLUMNS,
    HOME,
    PROJECT_ROOT,
    detail_id,
    parse_detail,
    parse_listing,
    site_url,
)


class PageLoader:
    def __init__(self, session, delay):
        self.session = session
        self.delay = delay
        self.last_request = None

    def load(self, url):
        if self.last_request is not None:
            time.sleep(max(0, self.delay - (time.monotonic() - self.last_request)))
        try:
            response = self.session.get(url, timeout=(10, 30))
        finally:
            self.last_request = time.monotonic()

        if not site_url(response.url):
            raise ValueError(f"URL redirected outside Alonhadat: {response.url}")
        path = urlsplit(response.url).path.rstrip("/")
        if response.status_code in {401, 403, 429, 503} or path in {
            "/xac-thuc-nguoi-dung.html", "/vui-long-thu-lai.html"
        }:
            raise ValueError(f"Alonhadat requires verification or is limiting access (HTTP {response.status_code}): {url}")
        response.raise_for_status()

        # Let BeautifulSoup detect the encoding from the HTML instead of the
        # requests default ISO-8859-1 when Content-Type has no charset.
        charset = re.search(r"charset\s*=\s*([^;\s]+)", response.headers.get("Content-Type", ""), re.I)
        soup = BeautifulSoup(
            response.content, "html.parser",
            from_encoding=charset[1].strip("\"'") if charset else None,
        )
        title = soup.title.get_text(" ", strip=True) if soup.title else ""
        if re.search(
            r"just a moment|verify you are human|checking your browser|security verification"
            r"|access denied|too many requests|xác thực người dùng|xác minh không phải robot",
            title, re.I,
        ) or "truy cập quá nhiều" in soup.get_text(" ", strip=True).casefold():
            raise ValueError(f"Alonhadat returned a verification or access-limit page: {url}")
        return str(soup), response.url


def known_ids(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        if reader.fieldnames != COLUMNS:
            raise ValueError(f"CSV header does not match the 22 Alonhadat columns: {path}")
        ids = set()
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"CSV row with missing or extra columns near line {reader.line_num}: {path}")
            ids.update(key for key in (row["ma_tin"].strip(), detail_id(row["url"])) if key)
        return ids


def crawl(args, loader, first, seen):
    page_match = re.search(r"/trang-(\d+)/?$", urlsplit(first).path)
    first_page = int(page_match[1]) if page_match else 1
    visited = set()
    for page in range(first_page, first_page + (1 if args.detail_url else args.pages)):
        if not first or first in visited:
            return
        if args.detail_url:
            links, first = [first], None
        else:
            visited.add(first)
            html, final_url = loader.load(first)
            visited.add(final_url)
            links, first = parse_listing(html, final_url, page + 1)
            if not links:
                raise ValueError(f"No listing links found in the HTML of page {page}: {final_url}")
            print(f"Page {page}: {len(links)} links", flush=True)
        for url in links:
            listing_id = detail_id(url)
            if listing_id in seen:
                continue
            try:
                html, final_url = loader.load(url)
            except requests.HTTPError as error:
                if error.response.status_code not in {404, 410}:
                    raise
                print(f"Listing removed (HTTP {error.response.status_code}): {url}", flush=True)
                seen.add(listing_id)
                continue
            if detail_id(final_url) != listing_id:
                raise ValueError(f"Detail URL redirected to another page: {url} → {final_url}")
            record = parse_detail(html, final_url)
            if record is not None:
                required = ("tieu_de", "ngay_dang", "mo_ta", "gia", "dien_tich", "dia_chi")
                missing = [field for field in required if not record[field]]
                if missing:
                    raise ValueError(f"HTML is missing fields {', '.join(missing)}: {url}")
            seen.add(listing_id)
            if record is not None:
                yield record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--list-url", default=f"{HOME}/can-ban-nha")
    source.add_argument("--detail-url")
    parser.add_argument("--pages", type=int, default=5)
    parser.add_argument("--max-items", type=int, default=50, help="Maximum number of new listings per run")
    parser.add_argument("--delay", type=float, default=20, help="Seconds to wait between requests")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "raw" / "alonhadat_raw.csv")
    parser.add_argument("--dry-run", action="store_true", help="Check the HTML and duplicate IDs without writing the CSV")
    args = parser.parse_args()

    first = site_url(args.detail_url or args.list_url)
    if not first or (args.detail_url and not detail_id(first)):
        parser.error("A valid Alonhadat URL is required; a detail URL must end in -LISTING_ID.html")
    if args.pages < 1 or args.max_items < 1 or not 1 <= args.delay < float("inf"):
        parser.error("pages and max-items must be positive; delay at least 1 second")

    path = args.out.resolve()
    count = 0
    try:
        with requests.Session() as session:
            loader = PageLoader(session, args.delay)
            if args.dry_run:
                seen = known_ids(path) if path.exists() and path.stat().st_size else set()
                for record in crawl(args, loader, first, seen):
                    count += 1
                    print(f"[Dry run] {record['ma_tin']} | {record['gia']} | {record['dien_tich']}", flush=True)
                    if count >= args.max_items:
                        break
            else:
                count = append_records(path, args, loader, first)
    except (OSError, ValueError, csv.Error, requests.RequestException) as error:
        raise SystemExit(f"Crawler stopped: {error}") from None
    except KeyboardInterrupt:
        raise SystemExit("Crawler interrupted. Rows already written are kept.") from None
    print(f"{'New listings found' if args.dry_run else 'New listings added'}: {count}")


def append_records(path, args, loader, first):
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name(path.name + ".lock")
    try:
        lock.touch(exist_ok=False)
    except FileExistsError:
        raise ValueError(f"CSV is locked by {lock}. Only remove the lock if the crawler has stopped.") from None
    try:
        has_data = path.exists() and path.stat().st_size > 0
        seen = known_ids(path) if has_data else set()
        needs_newline = False
        if has_data:
            with path.open("rb") as source:
                source.seek(-1, 2)
                needs_newline = source.read(1) not in {b"\r", b"\n"}

        count = 0
        with path.open("a", encoding="utf-8-sig", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=COLUMNS)
            if not has_data:
                writer.writeheader()
                output.flush()
            for record in crawl(args, loader, first, seen):
                if needs_newline:
                    output.write("\r\n")
                    needs_newline = False
                writer.writerow(record)
                output.flush()
                count += 1
                print(f"[{count}] {record['ma_tin']} | {record['gia']} | {record['dien_tich']}", flush=True)
                if count >= args.max_items:
                    break
        return count
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
