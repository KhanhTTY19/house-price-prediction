#!/usr/bin/env bash
# Alonhadat detail pages, slow mode (they rate-limited us at 12-18 s per page after ~200 pages).
# 45-68 s per page, at most 150 pages per run, so one run is ~2.5 h. Run it once or twice a day.
# A visible Chrome window opens; a CAPTCHA waits (up to 30 min) until a person solves it there.
# Rows are saved after every page and reruns resume, so stopping at any time is safe.
# Start:  setsid nohup bash run_alonhadat_selenium.sh >/dev/null 2>&1 &
# Watch:  tail -f data/alonhadat_selenium.log      Stop: kill $(cat data/alonhadat_selenium.pid)
set -u
cd "$(dirname "$0")"
echo $$ > data/alonhadat_selenium.pid
echo "== $(date '+%F %H:%M') detail pages, slow mode (45 s, max 150)" >> data/alonhadat_selenium.log
python3 crawl_alonhadat_selenium.py detail --target 5000 --interactive --delay 45 --max-requests 150 >> data/alonhadat_selenium.log 2>&1
echo "== $(date '+%F %H:%M') finished (exit $?)" >> data/alonhadat_selenium.log
rm -f data/alonhadat_selenium.pid
