"""Stages 1 and 2: find question links, then save each question page.

Safe to stop and restart: finished pages are skipped on the next run.
Usage:  python collect.py [--limit 100]
"""
import argparse
import csv
import json
import re
import time
from datetime import datetime, timezone

import requests
from bs4 import BeautifulSoup

import config as c

DETAIL = re.compile(r"/en/business-of-parliament/parliamentary-questions/details/(\d+)/[^/\s]+$")


class AccessRefused(RuntimeError):
    """The site said no. Stop instead of trying to get around it."""


class Client:
    def __init__(self):
        self.session = requests.Session()
        self.session.headers["User-Agent"] = c.USER_AGENT

    def get(self, url):
        """Return page HTML, or None if the page is missing or keeps failing."""
        for attempt in range(1, c.MAX_RETRIES + 1):
            wait = c.BACKOFF_SECONDS * attempt
            try:
                r = self.session.get(url, timeout=c.TIMEOUT_SECONDS)
            except requests.RequestException as e:
                print(f"  attempt {attempt}: {type(e).__name__}, waiting {wait}s")
                time.sleep(wait)
                continue
            if r.status_code in (401, 403):
                raise AccessRefused(f"{r.status_code} for {url}")
            if r.status_code == 404:
                return None
            if r.ok:
                r.encoding = "utf-8"
                time.sleep(c.DELAY_SECONDS)
                return r.text
            print(f"  attempt {attempt}: HTTP {r.status_code}, waiting {wait}s")
            time.sleep(wait)
        return None


def read_csv(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def append_csv(path, rows, fields):
    new = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerows(rows)


def collect_links(client, limit=None):
    links = {row["source_id"]: row for row in read_csv(c.LINKS_FILE)}
    fields = ["source_id", "url", "found_in"]

    def add(urls, found_in):
        fresh = []
        for url in urls:
            m = DETAIL.search(url)
            if m and m.group(1) not in links:
                links[m.group(1)] = {"source_id": m.group(1), "url": url, "found_in": found_in}
                fresh.append(links[m.group(1)])
        append_csv(c.LINKS_FILE, fresh, fields)

    print("Reading the official sitemap")
    xml = client.get(c.SITEMAP) or ""
    in_scope = []
    for url in re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", xml):
        m = DETAIL.search(url)
        if m and any(lo <= int(m.group(1)) <= hi for lo, hi in c.SITEMAP_ID_RANGES):
            in_scope.append(url)
    add(in_scope, "sitemap")
    print(f"  {len(links)} links")
    if limit and len(links) >= limit:
        return list(links.values())

    done_file = c.LINKS_FILE.with_name("listing_pages_done.txt")
    done = set(done_file.read_text().splitlines()) if done_file.exists() else set()
    for query, step in c.LISTINGS:
        page, last = 1, 1
        while page <= last:
            key = f"{query}&page={page}"
            if key in done and page > 1:
                page += step
                continue
            html = client.get(f"{c.ARCHIVE}?{query}&itemCount={c.ITEMS_PER_PAGE}&page={page}")
            if html is None:
                append_csv(c.FAILURES_FILE, [{"item": key, "reason": "listing page failed"}], ["item", "reason"])
                page += step
                continue
            soup = BeautifulSoup(html, "html.parser")
            pages = [int(n) for a in soup.select('a[href*="page="]') for n in re.findall(r"[?&]page=(\d+)", a["href"])]
            last = max([last, *pages])
            add([a["href"] for a in soup.select('.news_box a[href*="/details/"]')], "listing")
            with done_file.open("a") as f:
                f.write(key + "\n")
            print(f"  {query}: page {page}/{last}, {len(links)} links")
            page += step
    return list(links.values())


def collect_details(client, links, limit=None):
    finished = set()
    if c.RAW_FILE.exists():
        with c.RAW_FILE.open(encoding="utf-8") as f:
            finished = {json.loads(line)["source_id"] for line in f if line.strip()}
    todo = [l for l in links if l["source_id"] not in finished]
    if limit:
        # Spread a pilot evenly over the ID range so it covers every term.
        todo = sorted(todo, key=lambda l: int(l["source_id"]))
        todo = todo[:: max(1, len(todo) // limit)][:limit]
    print(f"{len(finished)} pages already saved, {len(todo)} to go")

    with c.RAW_FILE.open("a", encoding="utf-8") as out:
        for n, link in enumerate(todo, 1):
            html = client.get(link["url"])
            boxes = BeautifulSoup(html, "html.parser").select(".container.white_box") if html else []
            if not boxes:
                append_csv(c.FAILURES_FILE, [{"item": link["url"], "reason": "no question block"}], ["item", "reason"])
                continue
            # Keep only the question and answer blocks, not the menus and footer.
            record = {**link, "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                      "html": "\n".join(re.sub(r"\s+", " ", str(b)) for b in boxes)}
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            if n % 25 == 0:
                print(f"  {n}/{len(todo)}")


def main(limit=None):
    c.RAW_FILE.parent.mkdir(parents=True, exist_ok=True)
    client = Client()
    try:
        collect_details(client, collect_links(client, limit), limit)
    except AccessRefused as e:
        raise SystemExit(f"Stopped: the site refused access ({e}). Do not work around this.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, help="pilot mode: only collect this many pages")
    main(ap.parse_args().limit)
