#!/usr/bin/env bash
# Slow background crawl of Alonhadat: list pages up to 1000, then 5,000 province-balanced detail pages.
# Detail pages start only if the list crawl ended without being blocked. Safe to rerun: both steps resume.
# While blocked (HTTP 429) it sends one request every 4 hours, at most 12 times (~2 days), then stops.
# Start:  setsid nohup bash run_alonhadat_slow.sh >/dev/null 2>&1 &
# Watch:  tail -f data/alonhadat_list_crawl.log data/alonhadat_detail_crawl.log
# Stop:   kill $(cat data/alonhadat_slow.pid)
set -u
cd "$(dirname "$0")"
DELAY=60
BACKOFF="240 240 240 240 240 240 240 240 240 240 240 240"
echo $$ > data/alonhadat_slow.pid

last_page=$(grep -oP '^page \K\d+' data/alonhadat_list_crawl.log 2>/dev/null | tail -1)
start_page=$(( ${last_page:-0} + 1 ))
echo "== $(date '+%F %H:%M') list crawl from page $start_page, delay ${DELAY}s, backoff ${BACKOFF%% *} min" >> data/alonhadat_list_crawl.log
if python3 crawl_alonhadat_pilot.py --start-page "$start_page" --pages 1000 --delay "$DELAY" \
       --backoff-minutes $BACKOFF --out data/alonhadat_list.csv >> data/alonhadat_list_crawl.log 2>&1; then
    echo "== $(date '+%F %H:%M') detail crawl, delay ${DELAY}s" >> data/alonhadat_detail_crawl.log
    python3 crawl_alonhadat_detail.py --target 5000 --max-requests 5000 --delay "$DELAY" \
        --backoff-minutes $BACKOFF >> data/alonhadat_detail_crawl.log 2>&1
fi
echo "== $(date '+%F %H:%M') finished (exit $?)" >> data/alonhadat_list_crawl.log
rm -f data/alonhadat_slow.pid
