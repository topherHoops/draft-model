"""Quick test: can this computer reach ESPN's data, and how fast?

Usage:
    python check_espn.py
"""
import time

import requests

TESTS = [
    ("NBA standings (small)", "https://site.api.espn.com/apis/v2/sports/basketball/nba/standings"),
    ("Kansas schedule (medium)", "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/teams/2305/schedule"),
    ("All college teams (large)", "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/teams?limit=1000"),
]
for label, url in TESTS:
    t = time.time()
    try:
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=(10, 120))
        print(f"{label}: HTTP {r.status_code}, {len(r.content) / 1e6:.1f} MB in {time.time() - t:.1f}s")
    except Exception as e:  # noqa: BLE001
        print(f"{label}: FAILED after {time.time() - t:.0f}s ({e.__class__.__name__})")
