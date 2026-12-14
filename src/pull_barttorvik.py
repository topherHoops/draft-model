"""Download Barttorvik player season stats (one CSV per college season).

Usage:
    python src/pull_barttorvik.py                 # all modeling seasons + current season
    python src/pull_barttorvik.py 2025 2026 2027  # specific seasons

Barttorvik's CSV export has no header row, so column names come from
BART_COLS below. Run check_columns() output carefully the first time: if the
sanity checks fail, the column order has changed and BART_COLS needs fixing.

If the site blocks the script (it sometimes shows a browser check), open
https://barttorvik.com/getadvstats.php?year=2015&csv=1 in your browser, save it as
data/raw/barttorvik_2015.csv, and repeat for each year. Everything else still works.
"""
import io
import sys
import time

import pandas as pd
import requests

from config import CURRENT_SEASON, FIRST_DRAFT, LAST_DRAFT, RAW, USER_AGENT

URL = "https://barttorvik.com/getadvstats.php?year={year}&csv=1"

# Column order of the headerless export, as documented by community packages
# (toRvik / cbbdata). Verify with check_columns().
BART_COLS = [
    "player_name", "team", "conf", "gp", "min_per", "ortg", "usg", "efg", "ts_per",
    "orb_per", "drb_per", "ast_per", "to_per", "ftm", "fta", "ft_per", "twopm", "twopa",
    "twop_per", "tpm", "tpa", "tp_per", "blk_per", "stl_per", "ftr", "yr", "ht", "num",
    "porpag", "adjoe", "pfr", "year", "pid", "type", "rec_rank", "ast_tov", "rimmade",
    "rim_att", "midmade", "mid_att", "rim_pct", "mid_pct", "dunksmade", "dunks_att",
    "dunk_pct", "pick", "drtg", "adrtg", "dporpag", "stops", "bpm", "obpm", "dbpm",
    "gbpm", "mp", "ogbpm", "dgbpm", "oreb", "dreb", "treb", "ast", "stl", "blk", "pts",
]


def name_columns(df: pd.DataFrame) -> pd.DataFrame:
    n = df.shape[1]
    if n >= len(BART_COLS):
        extra = [f"extra_{i}" for i in range(n - len(BART_COLS))]
        df.columns = BART_COLS + extra
    else:
        print(f"  WARNING: {n} columns, expected {len(BART_COLS)}. Check BART_COLS.")
        df.columns = BART_COLS[:n]
    return df


def check_columns(df: pd.DataFrame, year: int) -> bool:
    """Quick checks that the columns landed where we think they did."""
    problems = []
    ft = pd.to_numeric(df["ft_per"], errors="coerce")
    if not ft.dropna().between(0, 1).mean() > 0.95:
        problems.append("ft_per is not mostly between 0 and 1")
    if not df["yr"].astype(str).isin(["Fr", "So", "Jr", "Sr"]).mean() > 0.8:
        problems.append("yr is not mostly Fr/So/Jr/Sr")
    if not df["ht"].astype(str).str.match(r"^\d-\d{1,2}$").mean() > 0.8:
        problems.append("ht is not mostly like '6-5'")
    yr_vals = pd.to_numeric(df["year"], errors="coerce").dropna().unique()
    if len(yr_vals) and int(yr_vals[0]) != year:
        problems.append(f"year column says {yr_vals[0]}, expected {year}")
    for p in problems:
        print(f"  CHECK FAILED ({year}): {p}")
    return not problems


def pull(year: int, force: bool = False) -> pd.DataFrame:
    out = RAW / f"barttorvik_{year}.csv"
    if out.exists() and not force:
        raw = out.read_text()
    else:
        r = requests.get(URL.format(year=year), headers={"User-Agent": USER_AGENT}, timeout=60)
        r.raise_for_status()
        raw = r.text
        if raw.lstrip().startswith("<"):
            raise RuntimeError(
                f"Got HTML instead of CSV for {year} (probably a browser check). "
                f"Download it manually; see the note at the top of this file."
            )
        out.write_text(raw)
        time.sleep(2)
    df = pd.read_csv(io.StringIO(raw), header=None, low_memory=False)
    df = name_columns(df)
    ok = check_columns(df, year)
    print(f"{year}: {len(df):,} player rows {'(checks passed)' if ok else ''}")
    return df


if __name__ == "__main__":
    years = [int(y) for y in sys.argv[1:]] or list(range(FIRST_DRAFT - 1, LAST_DRAFT + 1)) + [CURRENT_SEASON]
    blocked = []
    for y in years:
        try:
            pull(y)
        except (requests.HTTPError, RuntimeError) as e:
            print(f"{y}: blocked ({e.__class__.__name__})")
            blocked.append(y)
    if blocked:
        print("\nBarttorvik blocked the script. Open each link below in your browser and")
        print("save it (Cmd+S) into your Downloads folder, then run: python import_downloads.py\n")
        for y in blocked:
            print("  " + URL.format(year=y))
