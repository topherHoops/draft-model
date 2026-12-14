"""Download NBA draft classes and season advanced stats from Basketball Reference.

Usage:
    python src/pull_bref.py

Fetches about 30 pages total (one per draft class, one per NBA season) and caches
the HTML in data/raw so reruns never hit the site again. Waits a few seconds
between requests because Basketball Reference blocks fast scrapers.

Writes:
    data/processed/bref_draft.csv     one row per drafted player
    data/processed/bref_seasons.csv   one row per player per NBA season
"""
import re
import time

import pandas as pd
import requests
from bs4 import BeautifulSoup, Comment

from config import (BREF_SLEEP_SECONDS, FIRST_DRAFT, LAST_DRAFT, OUTCOME_SEASONS,
                    PROCESSED, RAW, USER_AGENT)

DRAFT_URL = "https://www.basketball-reference.com/draft/NBA_{year}.html"
ADV_URL = "https://www.basketball-reference.com/leagues/NBA_{season}_advanced.html"


def fetch(url: str, cache_name: str) -> str:
    path = RAW / cache_name
    if path.exists():
        return path.read_text(encoding="utf-8")
    r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=60)
    if r.status_code == 429:
        raise RuntimeError("Rate limited by Basketball Reference. Wait an hour and rerun; cached pages are kept.")
    r.raise_for_status()
    r.encoding = "utf-8"  # the site is UTF-8; without this, accented names get garbled
    path.write_text(r.text, encoding="utf-8")
    time.sleep(BREF_SLEEP_SECONDS)
    return r.text


def find_table(html: str, ids: list[str]):
    """Find a table by id, including tables hidden inside HTML comments."""
    soup = BeautifulSoup(html, "html.parser")
    for tid in ids:
        t = soup.find("table", id=tid)
        if t is not None:
            return t
    for c in soup.find_all(string=lambda s: isinstance(s, Comment)):
        if "<table" in c:
            inner = BeautifulSoup(c, "html.parser")
            for tid in ids:
                t = inner.find("table", id=tid)
                if t is not None:
                    return t
    return None


def cell(row, *stats):
    """Return the first matching data-stat cell (column names vary across site versions)."""
    for s in stats:
        c = row.find(["td", "th"], attrs={"data-stat": s})
        if c is not None:
            return c
    return None


def player_id(c) -> str | None:
    if c is None:
        return None
    if c.get("data-append-csv"):
        return c["data-append-csv"]
    a = c.find("a")
    if a and a.get("href"):
        m = re.search(r"/players/\w/(\w+)\.html", a["href"])
        if m:
            return m.group(1)
    return None


def num(c):
    if c is None:
        return None
    try:
        return float(c.get_text(strip=True))
    except ValueError:
        return None


def parse_draft(year: int) -> list[dict]:
    html = fetch(DRAFT_URL.format(year=year), f"bref_draft_{year}.html")
    table = find_table(html, ["stats"])
    rows = []
    for tr in table.find("tbody").find_all("tr"):
        if "thead" in (tr.get("class") or []):
            continue
        pc = cell(tr, "player", "name_display")
        pid = player_id(pc)
        if pid is None:
            continue
        rows.append({
            "draft_year": year,
            "pick": num(cell(tr, "pick_overall")),
            "bref_id": pid,
            "nba_name": pc.get_text(strip=True),
            "college": (cell(tr, "college_name").get_text(strip=True) if cell(tr, "college_name") else ""),
        })
    return rows


def parse_season(season: int) -> list[dict]:
    """season = year the NBA season ends (2016 = 2015-16)."""
    html = fetch(ADV_URL.format(season=season), f"bref_adv_{season}.html")
    table = find_table(html, ["advanced", "advanced_stats"])
    rows = []
    for tr in table.find("tbody").find_all("tr"):
        pc = cell(tr, "name_display", "player")
        pid = player_id(pc)
        if pid is None:
            continue
        rows.append({
            "season": season,
            "bref_id": pid,
            "mp": num(cell(tr, "mp")) or 0.0,
            "bpm": num(cell(tr, "bpm")),
            "vorp": num(cell(tr, "vorp")) or 0.0,
            "ws": num(cell(tr, "ws")) or 0.0,
        })
    df = pd.DataFrame(rows)
    # Traded players have a total row plus one row per team; the total has the most minutes.
    df = df.sort_values("mp", ascending=False).drop_duplicates(["season", "bref_id"])
    return df.to_dict("records")


def main():
    draft_rows = []
    for y in range(FIRST_DRAFT, LAST_DRAFT + 1):
        draft_rows += parse_draft(y)
        print(f"draft {y}: done")
    pd.DataFrame(draft_rows).to_csv(PROCESSED / "bref_draft.csv", index=False)

    season_rows = []
    for s in range(FIRST_DRAFT + 1, LAST_DRAFT + OUTCOME_SEASONS + 1):
        season_rows += parse_season(s)
        print(f"season {s}: done")
    pd.DataFrame(season_rows).to_csv(PROCESSED / "bref_seasons.csv", index=False)
    print("Saved bref_draft.csv and bref_seasons.csv")


if __name__ == "__main__":
    main()
