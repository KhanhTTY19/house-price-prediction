"""Collect public house-for-sale listings from Alonhadat with Chrome/Selenium.

Only residential houses are saved (HOUSE_TYPES, by the site's "Loại BDS" field); parse_detail() is shared with
crawl_alonhadat_requests.py, so both crawlers apply the same filter.
"""
import argparse
import csv
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from bs4 import BeautifulSoup, NavigableString, Tag

VIETNAM_TIME = timezone(timedelta(hours=7))
# values of "Loại BDS" that are residential houses (compared after label() normalisation)
HOUSE_TYPES = {"nhà", "nhà mặt tiền", "nhà trong hẻm", "biệt thự, nhà liền kề"}
HOME = "https://alonhadat.com.vn"
DETAIL = re.compile(r"-(\d+)\.html$")
FIELDS = {
    "Mã tin": "ma_tin",
    "Loại BDS": "loai_bds",
    "Chiều ngang": "chieu_ngang",
    "Chiều dài": "chieu_dai",
    "Hướng": "huong",
    "Đường trước nhà": "duong_truoc_nha",
    "Pháp lý": "phap_ly",
    "Số lầu": "so_lau",
    "Số phòng ngủ": "so_phong_ngu",
    "Phòng ăn": "phong_an",
    "Nhà bếp": "nha_bep",
    "Sân thượng": "san_thuong",
    "Chỗ để xe hơi": "cho_de_xe_hoi",
    "Chính chủ": "chinh_chu",
}
COLUMNS = [
    "url", "tieu_de", "ngay_dang", "mo_ta", "gia", "dien_tich",
    "dia_chi", "dia_chi_cu", *FIELDS.values(),
]
SUMMARY = re.compile(r"(?<!\w)(Giá|Diện tích|Địa chỉ tài sản)\s*:\s*", re.I)


def split_description(text):
    """Split off the summary block at the end of the description, including labels on the same line."""
    result = dict.fromkeys(["gia", "dien_tich", "dia_chi", "dia_chi_cu"], "")
    result["mo_ta"] = text
    matches = list(SUMMARY.finditer(text))
    groups = [matches[i:i+3] for i in range(len(matches)-2)
              if [m[1].casefold() for m in matches[i:i+3]] ==
              ["giá", "diện tích", "địa chỉ tài sản"]]
    if not groups:
        return result
    price, area, address = groups[-1]
    result.update(mo_ta=text[:price.start()].strip(),
                  gia=clean(text[price.end():area.start()]),
                  dien_tich=clean(text[area.end():address.start()]))
    lines = [clean(line) for line in text[address.end():].splitlines() if clean(line)]
    old = re.compile(r"\s*\(địa chỉ cũ\)\s*", re.I)
    for i, line in enumerate(lines):
        if old.search(line):
            value = old.sub("", line).strip()
            if value:
                result["dia_chi_cu"] = value
                del lines[i]
            elif i > 0:
                result["dia_chi_cu"] = lines[i-1]
                del lines[i-1:i+1]
            break
    result["dia_chi"] = clean(" ".join(lines))
    return result


def clean(value):
    return " ".join(value.split())


def label(value):
    value = clean(value).rstrip(":").casefold()
    return value.replace("bđs", "bds").replace("chổ", "chỗ")


def site_url(value, base=HOME):
    url = urlsplit(urljoin(base, value))
    if url.scheme in {"http", "https"} and url.hostname in {
        "alonhadat.com.vn", "www.alonhadat.com.vn"
    }:
        return url._replace(fragment="").geturl()
    return None


def detail_id(url):
    match = DETAIL.search(urlsplit(url).path)
    return match[1] if match else ""


def marker(soup, name):
    for node in soup.find_all(string=True):
        if clean(node).rstrip(":").casefold() == name.casefold():
            return node.parent


def text_lines(start, end=None):
    parts = []
    for node in start.next_elements:
        if node is end:
            break
        if isinstance(node, Tag) and node.name in {
            "br", "div", "p", "li", "tr", "h1", "h2", "h3", "h4"
        }:
            parts.append("\n")
        elif isinstance(node, NavigableString) and node.parent.name not in {
            "script", "style", "noscript"
        }:
            parts.append(str(node).replace("\r", " ").replace("\n", " "))
    return [clean(line) for line in "".join(parts).splitlines() if clean(line)]


def cell_value(cell):
    value = cell.get_text(" ", strip=True)
    if value:
        return value
    image = cell.find("img")
    if image:
        return image.get("alt") or image.get("title") or image.get("src", "")
    return ""


def normalize_posted_date(value, fetched_at):
    value = clean(value)
    days_ago = {"hôm nay": 0, "hôm qua": 1}.get(value.casefold())
    if days_ago is None:
        return value
    fetched_date = fetched_at.astimezone(VIETNAM_TIME).date()
    return (fetched_date - timedelta(days=days_ago)).strftime("%d/%m/%Y")


def parse_detail(html, url, fetched_at=None):
    if fetched_at is None:
        fetched_at = datetime.now(VIETNAM_TIME)
    soup = BeautifulSoup(html, "html.parser")
    for node in soup.select("script, style, noscript"):
        node.decompose()

    title = soup.find("h1")
    intro = marker(soup, "Thông tin chi tiết")
    other = marker(soup, "Các thông tin khác")
    if not all((title, intro, other)):
        raise ValueError("Missing title or information section on the detail page")

    table = next(
        (t for t in other.find_all_next("table")
         if any(label(td.get_text(" ", strip=True)) == "mã tin"
                for td in t.select("td, th"))),
        None,
    )
    if table is None:
        raise ValueError("No table with a 'Mã tin' (listing ID) field found")

    listing_type = ""
    record = dict.fromkeys(COLUMNS, "")
    field_map = {label(key): field for key, field in FIELDS.items()}
    for row in table.select("tr"):
        cells = row.find_all(["td", "th"], recursive=False)
        for key_cell, value_cell in zip(cells[::2], cells[1::2]):
            key = key_cell.get_text(" ", strip=True)
            if not key:
                continue
            value = cell_value(value_cell)
            if label(key) == "loại tin":
                listing_type = label(value)
            field = field_map.get(label(key))
            if field:
                record[field] = value

    record["ma_tin"] = record["ma_tin"] or detail_id(url)
    if detail_id(url) and record["ma_tin"] != detail_id(url):
        raise ValueError("Listing ID in the table differs from the ID in the URL")

    before = text_lines(title, intro)
    date = re.search(r"Ngày đăng\s*:\s*([^\n]+)", "\n".join(before), re.I)
    lines = text_lines(intro, other)
    if lines and label(lines[0]) == "thông tin chi tiết":
        lines.pop(0)

    if listing_type != "cần bán":
        return None
    # Houses only: the site's own property-type field decides. Apartments, land, offices, hotels, boarding houses
    # and other types are never saved (decision D30). An empty type is kept and checked later in cleaning.
    if record["loai_bds"] and label(record["loai_bds"]) not in HOUSE_TYPES:
        return None
    record.update(split_description("\n".join(lines)))
    record.update(url=url, tieu_de=title.get_text(" ", strip=True),
                  ngay_dang=normalize_posted_date(date[1], fetched_at) if date else "")
    return record


def parse_listing(html, url, next_page):
    soup = BeautifulSoup(html, "html.parser")
    links = {}
    following = None
    for link in soup.select("a[href]"):
        target = site_url(link["href"], url)
        if not target:
            continue
        if detail_id(target):
            links.setdefault(detail_id(target), target)
        caption = clean(link.get_text(" ", strip=True)).casefold()
        same_category = urlsplit(target).path.startswith("/can-ban-nha")
        if same_category and target != url:
            if caption == str(next_page):
                following = target
            elif following is None and (
                "next" in link.get("rel", []) or caption in {"trang sau", "tiếp", "›", "»"}
            ):
                following = target
    return list(links.values()), following


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main():
    from selenium import webdriver
    from selenium.common.exceptions import WebDriverException
    from selenium.webdriver.support.ui import WebDriverWait

    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--list-url", default=f"{HOME}/can-ban-nha")
    source.add_argument("--detail-url")
    parser.add_argument("--pages", type=int, default=5000)
    parser.add_argument("--max-items", type=int, default=50000)
    parser.add_argument("--delay", type=float, default=20)
    parser.add_argument("--out", default=PROJECT_ROOT / "data" / "raw" / "alonhadat_raw.csv")
    parser.add_argument("--exclude-csv", action="append", default=None,
                        help="CSV containing previously crawled IDs; may be repeated")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Append to the CSV, skipping listing IDs already saved")
    parser.add_argument("--retries", type=int, default=0)
    parser.add_argument("--verification-wait", type=int, default=1800)
    parser.add_argument("--profile-dir", default=PROJECT_ROOT / ".runtime" / "alonhadat-chrome")
    args = parser.parse_args()
    first = site_url(args.detail_url or args.list_url)
    start_match = re.search(r"/trang-(\d+)/?$", urlsplit(first or "").path)
    start_page = int(start_match[1]) if start_match else 1
    if args.retries < 0 or not first or args.pages < 1 or args.max_items < 1 or not 1 <= args.delay < float("inf"):
        parser.error("URL must belong to Alonhadat. pages and max-items must be positive, delay at least 1 second.")
    if args.detail_url and not detail_id(first):
        parser.error("--detail-url needs a listing URL ending in -LISTING_ID.html")

    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    saved_ids = set()
    existing = 0
    if output_path.exists():
        if not args.resume:
            parser.error("File already exists. Use --resume or a new --out name.")
        with output_path.open(encoding="utf-8-sig", newline="") as saved:
            reader = csv.DictReader(saved)
            if reader.fieldnames != COLUMNS:
                parser.error("CSV columns differ from the current column set. Use --out with a new name.")
            for row in reader:
                if not row.get("ma_tin") or not row.get("url") or None in row or any(v is None for v in row.values()):
                    parser.error("CSV contains an invalid row. Check it before continuing.")
                saved_ids.add(row["ma_tin"])
                existing += 1
    excluded_ids = set()
    for filename in args.exclude_csv or []:
        source_path = Path(filename)
        if not source_path.exists():
            parser.error(f"Missing exclusion CSV: {source_path}")
        with source_path.open(encoding="utf-8-sig", newline="") as source_file:
            reader = csv.DictReader(source_file)
            if not reader.fieldnames or not {"ma_tin", "url"}.intersection(reader.fieldnames):
                parser.error(f"Exclusion CSV needs ma_tin or url: {source_path}")
            for row in reader:
                raw_id = (row.get("ma_tin") or "").strip()
                if raw_id.isdigit():
                    excluded_ids.add(raw_id)
                old_url = site_url(row.get("url") or "")
                if old_url and detail_id(old_url):
                    excluded_ids.add(detail_id(old_url))
    saved_ids.update(excluded_ids)
    print(f"Skipping {len(saved_ids)} previously saved IDs; output: {output_path}", flush=True)
    if existing >= args.max_items:
        print(f"CSV already has {existing} listings; --max-items reached.")
        return

    options = webdriver.ChromeOptions()
    options.add_argument("--disable-gpu")
    options.add_argument(f"--user-data-dir={Path(args.profile_dir).resolve()}")
    if args.headless:
        options.add_argument("--headless=new")
    driver = webdriver.Chrome(options=options)
    driver.set_page_load_timeout(35)
    visits = set()
    count = existing
    consecutive_failed = 0
    failed = 0

    def load_once(url, is_detail):
        if visits:
            time.sleep(args.delay)
        visits.add(url)
        print(f"Loading: {url}", flush=True)
        try:
            driver.get(url)
        except WebDriverException as error:
            if "timeout" not in str(error).lower():
                raise
        started = time.monotonic()
        announced = False
        while True:
            if not site_url(driver.current_url):
                raise ValueError("Redirected outside Alonhadat")
            html = driver.page_source
            fetched_at = datetime.now(VIETNAM_TIME)
            soup = BeautifulSoup(html, "html.parser")
            title = driver.title
            path = urlsplit(driver.current_url).path.rstrip("/")
            status = driver.execute_script(
                "return performance.getEntriesByType('navigation')[0]?.responseStatus"
            )
            limited = (
                status in {403, 429, 503}
                or path == "/vui-long-thu-lai.html"
                or bool(re.search(r"too many requests|access denied|temporarily blocked", title, re.I))
                or "truy c\u1eadp qu\u00e1 nhi\u1ec1u" in soup.get_text(" ", strip=True).lower()
            )
            if limited:
                # Headless runs cannot be helped by a person: stop at once. In a visible Chrome the person at the
                # keyboard may solve a CAPTCHA or wait out the limit; the crawler then only WAITS (no reloads, no extra
                # requests) for up to --verification-wait seconds and gives up if the page is still limited.
                if args.headless or time.monotonic() - started >= args.verification_wait:
                    raise SystemExit(f"Access limited or unavailable; stopping at {url}. Resume later.")
                if not announced:
                    print(f"WAITING: the site shows an access limit or a verification page. Look at the Chrome window: solve "
                          f"any CAPTCHA there. No automatic reloads for up to {args.verification_wait} seconds.", flush=True)
                    announced = True
                time.sleep(5)
                continue
            challenge = path == "/xac-thuc-nguoi-dung.html" or bool(re.search(
                r"just a moment|security verification|verify you are human|checking your browser"
                r"|x\u00e1c minh kh\u00f4ng ph\u1ea3i robot", title, re.I))
            if is_detail:
                ready = bool(soup.find("h1") and marker(soup, "C\u00e1c th\u00f4ng tin kh\u00e1c"))
            else:
                ready = any(detail_id(site_url(a["href"], driver.current_url) or "")
                            for a in soup.select("a[href]"))
            if ready and not challenge and (not is_detail or detail_id(driver.current_url) == detail_id(url)):
                return html, fetched_at
            elapsed = time.monotonic() - started
            if args.headless or elapsed >= args.verification_wait:
                raise SystemExit("Page not ready or verification required. Resume in visible Chrome.")
            if not announced:
                print(f"WAITING: If Chrome shows a CAPTCHA, complete it there. No automatic reloads for up to {args.verification_wait} seconds.", flush=True)
                announced = True
            time.sleep(5)

    def load(url, is_detail):
        for attempt in range(args.retries + 1):
            try:
                return load_once(url, is_detail)
            except WebDriverException:
                if attempt == args.retries:
                    raise
                print(f"Retry {attempt + 1}/{args.retries}: {url}")
                time.sleep(max(60, args.delay * 2 ** (attempt + 1)))

    try:
        with open(args.out, "a" if args.resume and output_path.exists() else "x",
                  encoding="utf-8-sig", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=COLUMNS)
            if output.tell() == 0:
                writer.writeheader()
            pending = first
            seen_ids = saved_ids
            for page in range(1, (1 if args.detail_url else args.pages) + 1):
                if args.detail_url:
                    links, pending = [first], None
                else:
                    if not pending or pending in visits:
                        break
                    page_html, _ = load(pending, False)
                    links, pending = parse_listing(page_html, driver.current_url, start_page + page)
                    print(f"Page {start_page + page - 1}: {len(links)} URLs, {count} listings saved")
                    if not links:
                        raise SystemExit("No detail URLs found on the listing page.")
                for url in links:
                    listing_id = detail_id(url)
                    if listing_id in seen_ids:
                        continue
                    try:
                        html, fetched_at = load(url, True)
                        record = parse_detail(html, url, fetched_at)
                    except (ValueError, WebDriverException) as error:
                        failed += 1
                        consecutive_failed += 1
                        print(f"Skipping {url}: {str(error).splitlines()[0]}")
                        if consecutive_failed >= 10:
                            raise SystemExit("10 consecutive listings failed. Stopping for inspection; use --resume to continue.")
                        continue
                    consecutive_failed = 0
                    if record is None:
                        continue
                    writer.writerow(record)
                    seen_ids.add(listing_id)
                    output.flush()
                    count += 1
                    print(f"[{count}] {listing_id} | {record['gia']} | {record['dien_tich']}")
                    if count >= args.max_items:
                        break
                if count >= args.max_items:
                    break
                if not args.detail_url and not pending and page < args.pages:
                    print("No link to the next page found.")
                    break
    except KeyboardInterrupt:
        print("Stopped. Use --resume to continue with the saved CSV.")
    except FileExistsError:
        raise SystemExit(f"File already exists: {args.out}. Use --out with a different name.")
    except (ValueError, WebDriverException) as error:
        raise SystemExit(f"Page load error: {str(error).splitlines()[0]}")
    finally:
        driver.quit()

    print(f"Saved {count} listings to {args.out}. Failed listings: {failed}.")
    if not count:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
