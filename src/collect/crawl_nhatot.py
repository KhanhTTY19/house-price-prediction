"""Crawl house-for-sale ads using the public listing endpoint in the supplied example.

Limits from the supplied example: <=50 ads/request, >=3 seconds between calls;
exclude seller/account/contact identifiers. No detail-page or unapproved endpoint calls.
The property's coordinates (latitude, longitude, location, location_id) are kept (added after the first
crawl, which did not store them). Image/video, advertising and seller identity fields are excluded.
The selected column order is fixed, including fields missing in this batch.
Only selected useful property fields are retained, with original API values. No prefix, alias,
unit conversion, date conversion, address construction, or text replacement.
Nested lists/objects are JSON cells. Explicit null is written as null; missing
fields are empty CSV cells. Only per-ad fields are columns, not response total.

python src/collect/crawl_nhatot.py --max-pages 1000 --max-items 50000
python src/collect/crawl_nhatot.py --max-pages 1000 --max-items 50000 --resume

The default checkpoint is in .runtime/. Custom outputs use an adjacent checkpoint.
CSV is exported every 60 seconds and at exit. Create data/raw/nhatot_raw.stop to stop safely.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import sqlite3
import time
import requests

ENDPOINT = 'https://gateway.chotot.com/v1/public/ad-listing'
USER_AGENT = 'HUST-IT4142E-student-project/0.2'
# Seller identity is excluded recursively, including nested shop/account payloads.
PRIVATE_KEYS = {'shop', 'seller', 'user', 'contact', 'phone', 'mobile', 'email',
                'avatar', 'account', 'account_id', 'account_oid', 'account_name',
                'shop_alias', 'user_id', 'seller_id', 'contact_name', 'full_name'}
# The last four are the PROPERTY's location (not the seller's): latitude/longitude as numbers,
# `location` = "lat,lon" with more decimals, `location_id` = OpenStreetMap object the ad was geocoded to.
GEO_COLUMNS = ['latitude', 'longitude', 'location', 'location_id']
# Other non-personal listing fields that may help a model, added after the first crawl:
#   region_v2 / area_v2 / ward = Chợ Tốt's own province / district / ward CODES (exact keys, no name normalisation),
#   unique_street_id = hashed street id, pty_project_name = housing project name, contain_videos = media code.
EXTRA_COLUMNS = ['region_v2', 'area_v2', 'ward', 'unique_street_id', 'pty_project_name', 'contain_videos', 'company_ad']
# (number_of_images is NOT kept: image_key() drops every key containing 'image', by design.)
# contain_videos only takes the values 1 or 2 (meaning not documented by the site); treat it as a code.
# company_ad: True when the ad is posted by a business account (broker/agency); the API omits the key otherwise
# (in a sample of 100 ads: True 78, absent 22, never False). It is a flag about the ad, not an identifier.
COLUMNS = ['list_id', 'url', 'subject', 'body', 'price', 'price_string', 'original_price', 'price_diff', 'price_million_per_m2', 'size', 'size_unit_string', 'living_size', 'width', 'length', 'rooms', 'toilets', 'floors', 'house_type', 'property_legal_document', 'direction', 'furnishing_sell', 'pty_characteristics', 'is_main_street', 'feature_params', 'region_name', 'region_name_v3', 'area_name', 'ward_name', 'ward_name_v3', 'street_name', 'street_number', 'list_time', 'orig_list_time', 'category_name', 'type', 'status', 'is_price_not_valid'] + GEO_COLUMNS + EXTRA_COLUMNS
BASE_COLUMNS = ["list_id"]


def private_key(key):
    key = key.casefold()
    return key in PRIVATE_KEYS or any(token in key for token in
        ('account', 'avatar', 'phone', 'mobile', 'email', 'seller', 'contact', 'username'))


def image_key(key):
    key = key.casefold()
    return 'image' in key or 'thumbnail' in key or key.startswith('pty_map')


def has_value(value):
    # False and zero are real values, not missing data.
    if value is None or isinstance(value, str) and not value.strip():
        return False
    if isinstance(value, dict):
        return any(has_value(v) for v in value.values())
    if isinstance(value, list):
        return any(has_value(v) for v in value)
    return True


def sanitize(value):
    if isinstance(value, dict):
        return {k: sanitize(v) for k, v in value.items() if not private_key(k) and not image_key(k)}
    if isinstance(value, list):
        return [sanitize(v) for v in value]
    return value


def parse_ad(original):
    """Keep original property fields and values; exclude seller identity and image fields."""
    if original.get('list_id') in (None, ''):
        raise ValueError('Ad missing list_id; refusing to save without a stable ID')
    row = {k: sanitize(original[k]) for k in COLUMNS if k in original}
    row["url"] = f"https://www.nhatot.com/{row['list_id']}.htm"
    return row


class Store:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute('CREATE TABLE IF NOT EXISTS ads (id TEXT PRIMARY KEY, row_json TEXT NOT NULL)')
        self.db.execute('CREATE TABLE IF NOT EXISTS checkpoints (query TEXT PRIMARY KEY, offset INTEGER NOT NULL)')
        first = self.db.execute('SELECT row_json FROM ads LIMIT 1').fetchone()
        if first and 'list_id' not in json.loads(first[0]):
            self.db.close()
            raise SystemExit('State uses the old processed schema. Use a new --out path instead.')
    def count(self):
        return self.db.execute('SELECT COUNT(*) FROM ads').fetchone()[0]
    def export(self, path):
        columns = set(COLUMNS)
        ordered = COLUMNS
        temporary = path.with_name(path.name + '.tmp')
        with temporary.open('w', encoding='utf-8-sig', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=ordered)
            writer.writeheader()
            for (payload,) in self.db.execute('SELECT row_json FROM ads ORDER BY rowid'):
                row = sanitize(json.loads(payload))
                writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list, bool)) or v is None else v
                                 for k,v in row.items() if k in columns})
        temporary.replace(path)
        return ordered


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "raw" / "nhatot_raw.csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default=DEFAULT_OUTPUT)
    parser.add_argument('--max-pages', type=int, default=1000, help='Pages per query in this run')
    parser.add_argument('--max-items', type=int, default=50000, help='Total unique rows including previous runs')
    parser.add_argument('--limit', type=int, default=50)
    parser.add_argument('--delay', type=float, default=5)
    parser.add_argument('--category', type=int, default=1020)
    parser.add_argument('--region-v2', type=int, action='append', help='Province ID; repeat for multiple provinces')
    parser.add_argument('--area-v2', type=int, action='append',
                        help='District ID (e.g. 13108); repeat for several. Slices a big province into smaller queries, because the '
                             'API only serves the first 20000 results of one query. Overrides --region-v2; --auto-regions is ignored.')
    parser.add_argument('--start-offset', type=int, default=0)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--auto-regions', action='store_true', help='Also query region IDs observed in API responses')
    args = parser.parse_args()
    if not 1 <= args.limit <= 50 or not math.isfinite(args.delay) or args.delay < 3:
        parser.error('limit must be 1..50; delay must be finite and >=3 seconds')
    if args.max_pages < 1 or args.max_items < 1 or args.start_offset < 0:
        parser.error('max-pages/max-items must be positive; start-offset must be nonnegative')
    out = Path(args.out)
    if out.resolve() == DEFAULT_OUTPUT:
        state = PROJECT_ROOT / ".runtime" / "nhatot_raw.csv.state.sqlite3"
    else:
        state = Path(str(out) + ".state.sqlite3")
    if not args.resume and (out.exists() or state.exists()):
        parser.error('Output/state exists. Use --resume or a new --out path')
    if args.resume and out.exists() and not state.exists():
        parser.error('Resume requires the matching checkpoint; use a new output name')
    out.parent.mkdir(parents=True, exist_ok=True)
    state.parent.mkdir(parents=True, exist_ok=True)
    store = Store(state)
    session = requests.Session()
    session.headers['User-Agent'] = USER_AGENT
    last_request = None
    last_export = time.monotonic()
    stop_file = out.with_suffix(".stop")
    try:
        key_name = 'area_v2' if args.area_v2 else 'region_v2'
        regions = list(args.area_v2 or args.region_v2 or [None])
        store.db.execute('CREATE TABLE IF NOT EXISTS discovered_regions (code INTEGER PRIMARY KEY)')
        if args.auto_regions and not args.area_v2:
            regions.extend(code for (code,) in store.db.execute('SELECT code FROM discovered_regions') if code not in regions)
        known_regions = set(regions)
        for region in regions:
            base = {'cg':args.category, 'st':'s'}
            if region is not None:
                base[key_name] = region
            query = json.dumps(base, sort_keys=True)
            checkpoint = store.db.execute('SELECT offset FROM checkpoints WHERE query=?', (query,)).fetchone()
            offset = checkpoint[0] if args.resume and checkpoint else args.start_offset
            page_signatures = set()
            for _ in range(args.max_pages):
                if stop_file.exists():
                    print(f"Stop requested via {stop_file}; saving.", flush=True)
                    return
                if store.count() >= args.max_items:
                    break
                if last_request is not None:
                    time.sleep(max(0, args.delay - (time.monotonic() - last_request)))
                last_request = time.monotonic()
                response = session.get(ENDPOINT, params=dict(base, limit=args.limit, o=offset), timeout=40)
                if response.status_code != 200:
                    print(f'HTTP {response.status_code}: stopping without retry; offset {offset} retained.', flush=True)
                    return
                try:
                    data = response.json()
                except ValueError:
                    print('Non-JSON response: stop; verification or service error may be present.')
                    return
                if not isinstance(data, dict) or not isinstance(data.get('ads'), list):
                    raise ValueError('Unexpected API schema; current offset retained')
                ads = data['ads']
                if args.auto_regions and not args.area_v2:
                    for ad in ads:
                        code = ad.get('region_v2') if isinstance(ad, dict) else None
                        if code is not None and str(code).isdigit():
                            code = int(code)
                            if code not in known_regions:
                                with store.db:
                                    store.db.execute("INSERT OR IGNORE INTO discovered_regions VALUES (?)", (code,))
                                regions.append(code)
                                known_regions.add(code)
                                print(f'Queued province query: {code}', flush=True)
                if not ads:
                    print(f'No more ads at offset {offset}; API total={data.get("total")}')
                    break
                signature = tuple(str(ad.get('list_id')) for ad in ads if isinstance(ad, dict))
                if signature in page_signatures:
                    print(f'Repeated API page at offset {offset}; stopping query.', flush=True)
                    break
                page_signatures.add(signature)
                new = 0
                full_page = True
                with store.db:
                    for ad in ads:
                        if store.count() >= args.max_items:
                            full_page = False
                            break
                        if not isinstance(ad, dict):
                            raise ValueError('Unexpected ad type')
                        row = parse_ad(ad)
                        cur = store.db.execute('INSERT OR IGNORE INTO ads VALUES (?,?)',
                            (str(row['list_id']), json.dumps(row, ensure_ascii=False)))
                        new += cur.rowcount
                    # Keep current offset when a page was only partially consumed.
                    next_offset = offset + len(ads) if full_page else offset
                    store.db.execute('INSERT OR REPLACE INTO checkpoints VALUES (?,?)', (query,next_offset))
                print(f'region={region} offset={offset}: {len(ads)} received, {new} new, '
                      f'{store.count()} saved; API total={data.get("total")}', flush=True)
                offset = next_offset
                if time.monotonic() - last_export >= 60:
                    try:
                        store.export(out)
                        last_export = time.monotonic()
                        print(f'CSV updated: {store.count()} rows.', flush=True)
                    except PermissionError:
                        print('CSV locked by another app; SQLite saved. Close CSV to allow export.', flush=True)
    except KeyboardInterrupt:
        print('Stopped by user; data and offset saved.')
    except (requests.RequestException, ValueError) as error:
        print(f'{type(error).__name__}: {error}. Stopped without automatic retry.', flush=True)
    finally:
        try:
            columns = store.export(out)
            print(f'Exported {store.count()} rows, {len(columns)} columns to {out}', flush=True)
            print('Empty cells mean unavailable in this endpoint, not a confirmed absence.', flush=True)
        finally:
            session.close()
            store.db.close()


if __name__ == '__main__':
    main()
