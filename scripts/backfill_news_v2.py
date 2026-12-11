import json
import sys
import time
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import quote_plus

import feedparser
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.fetch_live_news import TICKERS as ORIGINAL
from src.fusion.prospective_study import NAMES

OUT = Path("data/live_news/backfill_new78")
START = datetime(2024, 1, 1, tzinfo=timezone.utc)
END = datetime(2026, 10, 20, tzinfo=timezone.utc)
DELAY = 2.0


def windows():
    current = START
    while current < END:
        nxt = min(current + timedelta(days=30), END)
        yield current.strftime("%Y-%m-%d"), nxt.strftime("%Y-%m-%d")
        current = nxt


def fetch(ticker, name, after, before):
    query = f'"{name}" stock after:{after} before:{before}'
    url = f"https://news.google.com/rss/search?q={quote_plus(query)}&hl=en&gl=US&ceid=US:en"
    for attempt in range(4):
        time.sleep(DELAY * (attempt + 1))
        try:
            response = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
            response.raise_for_status()
            break
        except Exception:
            if attempt == 3:
                return None
    rows = []
    for entry in feedparser.parse(response.content).entries:
        parts = entry.get("title", "").rsplit(" - ", 1)
        try:
            published = parsedate_to_datetime(entry.get("published", "")).astimezone(timezone.utc).isoformat()
        except (TypeError, ValueError):
            continue
        if parts[0].strip() and entry.get("link"):
            rows.append({"ticker": ticker, "title": parts[0].strip(), "source": parts[1].strip() if len(parts) > 1 else "",
                         "url": entry["link"], "published_at": published, "window": after})
    return rows


def main(shard, shards):
    OUT.mkdir(parents=True, exist_ok=True)
    tickers = [t for t in NAMES if t not in ORIGINAL]
    for ticker in tickers[shard::shards]:
        done = OUT / f"{ticker}.done"
        if done.exists():
            continue
        seen, failures = set(), 0
        with (OUT / f"{ticker}.jsonl").open("w") as stream:
            for after, before in windows():
                rows = fetch(ticker, NAMES[ticker], after, before)
                if rows is None:
                    failures += 1
                    continue
                for row in rows:
                    if row["url"] not in seen:
                        seen.add(row["url"])
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
        done.write_text(json.dumps({"rows": len(seen), "window_failures": failures}))


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
