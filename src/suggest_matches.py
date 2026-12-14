"""Find Barttorvik rows for players in unmatched.csv and add them to manual_matches.csv.

Usage:
    python suggest_matches.py
    python build_dataset.py      # rerun to pick up the new matches

For each unmatched player it looks in his draft-year season and the season
before, for someone with the same last name at the same school. Confident
matches are added to data/manual_matches.csv. Everything else is printed so
you can add it by hand (or leave it out if he never played college games).
"""
import difflib
import re

import pandas as pd

from build_dataset import load_barttorvik
from config import PROCESSED, ROOT
from features import fix_mojibake, norm_name


def norm_team(s: str) -> str:
    s = str(s).lower().replace("state", "st").replace("saint", "st")
    return re.sub(r"[^a-z]", "", s)


unmatched = pd.read_csv(PROCESSED / "unmatched.csv")
years = range(int(unmatched.draft_year.min()) - 1, int(unmatched.draft_year.max()) + 1)
bart = load_barttorvik(years)
bart["last"] = bart["name_key"].str.split().str[-1]
bart["team_key"] = bart["team"].map(norm_team)

manual_path = ROOT / "data" / "manual_matches.csv"
manual = pd.read_csv(manual_path) if manual_path.exists() else pd.DataFrame(columns=["bref_id", "player_name", "year"])
added, review = [], []

for _, p in unmatched.iterrows():
    if p.bref_id in set(manual.bref_id):
        continue
    name = fix_mojibake(p.nba_name)
    last = norm_name(name).split()[-1]
    team = norm_team(p.college)
    pool = bart[bart.season.isin([p.draft_year, p.draft_year - 1])]
    same_school = pool[pool.team_key.map(lambda t: difflib.SequenceMatcher(None, t, team).ratio() >= 0.8)]
    cand = same_school[same_school["last"] == last]
    if cand.empty:
        # Last name changed or misspelled: show the closest names at his school.
        close = difflib.get_close_matches(norm_name(name), same_school.name_key.unique(), n=3, cutoff=0.5)
        hint = ", ".join(same_school[same_school.name_key.isin(close)].player_name.unique()) or "none"
        review.append(f"{p.draft_year} {name} ({p.college}): no same-last-name player. Closest at school: {hint}")
        continue
    best = cand.sort_values(["season", "min_per"], ascending=False).iloc[0]
    added.append({"bref_id": p.bref_id, "player_name": best.player_name, "year": int(best.season)})
    print(f"MATCH  {name:<22} -> {best.player_name} ({best.team}, {int(best.season)})")

if added:
    manual = pd.concat([manual, pd.DataFrame(added)], ignore_index=True)
    manual.to_csv(manual_path, index=False)
print(f"\nAdded {len(added)} matches to data/manual_matches.csv.")
if review:
    print("\nNeeds a look (fine to leave out if he never played college games):")
    for r in review:
        print("  " + r)
