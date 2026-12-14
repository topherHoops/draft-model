"""Get birthdates for every drafted player in the dataset from Basketball Reference.

Usage:
    python pull_ages.py
    python build_dataset.py     # adds age on draft night
    python train.py

About 600 pages at one every 4 seconds, so roughly 45 minutes. Progress is saved
to data/processed/birthdates.csv every few players. If it stops (rate limit,
closed laptop), just run it again and it continues where it left off.
"""
import re
import sys
import time

import pandas as pd
import requests

from config import BREF_SLEEP_SECONDS, PROCESSED, USER_AGENT

URL = "https://www.basketball-reference.com/players/{letter}/{pid}.html"
OUT = PROCESSED / "birthdates.csv"


def birthdate(pid: str) -> str | None:
    r = requests.get(URL.format(letter=pid[0], pid=pid), headers={"User-Agent": USER_AGENT}, timeout=60)
    if r.status_code == 429:
        raise RuntimeError("rate limited")
    r.raise_for_status()
    r.encoding = "utf-8"
    m = re.search(r'data-birth="(\d{4}-\d{2}-\d{2})"', r.text)
    return m.group(1) if m else None


def main():
    ids = pd.read_csv(PROCESSED / "bref_draft.csv").bref_id.dropna().unique().tolist()
    done = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["bref_id", "birth_date"])
    todo = [i for i in ids if i not in set(done.bref_id)]
    print(f"{len(done)} already saved, {len(todo)} to go (about {len(todo) * BREF_SLEEP_SECONDS / 60:.0f} minutes)")

    new = []
    for n, pid in enumerate(todo, 1):
        try:
            new.append({"bref_id": pid, "birth_date": birthdate(pid)})
        except RuntimeError:
            print("\nBasketball Reference rate limit hit. Progress saved; wait an hour and rerun.")
            break
        except requests.RequestException as e:
            print(f"  {pid}: {e.__class__.__name__}, skipping for now")
        if n % 10 == 0 or n == len(todo):
            done = pd.concat([done, pd.DataFrame(new)], ignore_index=True)
            done.to_csv(OUT, index=False)
            new = []
            print(f"  {n}/{len(todo)}")
        time.sleep(BREF_SLEEP_SECONDS)
    if new:
        pd.concat([done, pd.DataFrame(new)], ignore_index=True).to_csv(OUT, index=False)

    final = pd.read_csv(OUT)
    print(f"\nSaved {final.birth_date.notna().sum()} birthdates to {OUT.name}")
    sys.exit(0)


if __name__ == "__main__":
    main()
