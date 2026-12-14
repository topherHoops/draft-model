"""Move Barttorvik files you saved from your browser into data/raw with the right names.

Usage:
    python import_downloads.py                 # looks in ~/Downloads
    python import_downloads.py /some/folder    # looks somewhere else

It doesn't matter what the browser named the files. Each file's season is read
from inside the data, and it is copied to data/raw/barttorvik_YEAR.csv.
"""
import io
import sys
from pathlib import Path

import pandas as pd

from config import CURRENT_SEASON, FIRST_DRAFT, LAST_DRAFT, RAW
from pull_barttorvik import check_columns, name_columns

folder = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "Downloads"
found = {}

# Oldest first, so if a season was downloaded more than once, the newest file wins.
for f in sorted(folder.iterdir(), key=lambda f: f.stat().st_mtime):
    if not f.is_file() or f.suffix.lower() not in {".csv", ".php", ".txt", ""}:
        continue
    if not any(k in f.name.lower() for k in ("getadvstats", "barttorvik", "trank")):
        continue
    try:
        text = f.read_text(errors="ignore")
        if text.lstrip().startswith("<"):
            print(f"skip {f.name}: it's a web page, not the data (the site's browser check?)")
            continue
        raw = pd.read_csv(io.StringIO(text), header=None, low_memory=False)
        # Drop a header row if the file has one (games played should be a number).
        if pd.isna(pd.to_numeric(raw.iloc[0, 3], errors="coerce")):
            raw = raw.iloc[1:].reset_index(drop=True)
        df = name_columns(raw)
        year = int(pd.to_numeric(df["year"], errors="coerce").mode().iloc[0])
    except Exception as e:  # noqa: BLE001
        print(f"skip {f.name}: couldn't read it ({e})")
        continue
    check_columns(df, year)
    raw.to_csv(RAW / f"barttorvik_{year}.csv", header=False, index=False)
    found[year] = f.name
    print(f"{f.name}  ->  barttorvik_{year}.csv  ({len(df):,} players)")

needed = list(range(FIRST_DRAFT - 1, LAST_DRAFT + 1)) + [CURRENT_SEASON]
have = [y for y in needed if (RAW / f"barttorvik_{y}.csv").exists()]
missing = [y for y in needed if y not in have]
print(f"\nHave {len(have)} of {len(needed)} seasons.")
if missing:
    print("Still missing:", ", ".join(map(str, missing)))
