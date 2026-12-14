"""Join college stats to NBA outcomes and write the modeling dataset.

Usage:
    python src/build_dataset.py

Steps:
1. Compute each drafted player's outcome over his first 4 NBA seasons.
2. Match each drafted college player to his final college season on Barttorvik
   (same name, season ending in the draft year; falls back to the year before).
3. Write data/processed/model_data.csv and data/processed/unmatched.csv.

Fixing bad matches: add rows to data/manual_matches.csv with columns
bref_id,player_name,year using the exact Barttorvik name and season.
"""
import difflib

import pandas as pd

from config import OUTCOME_SEASONS, PROCESSED, RAW, ROOT, ROTATION_MINUTES
from features import build_features, norm_name
from pull_barttorvik import name_columns


def load_barttorvik(years) -> pd.DataFrame:
    frames = []
    for y in years:
        path = RAW / f"barttorvik_{y}.csv"
        if not path.exists():
            print(f"missing {path.name}, skipping")
            continue
        df = name_columns(pd.read_csv(path, header=None, low_memory=False))
        df["season"] = y
        frames.append(df)
    bart = build_features(pd.concat(frames, ignore_index=True))
    # Transfers can show up once per team; keep the row with the most minutes.
    return bart.sort_values("min_per", ascending=False).drop_duplicates(["name_key", "season", "team"])


def nba_outcomes(draft: pd.DataFrame, seasons: pd.DataFrame) -> pd.DataFrame:
    rows = []
    s = seasons.set_index(["bref_id", "season"])
    for _, p in draft.iterrows():
        window = [(p.bref_id, p.draft_year + k) for k in range(1, OUTCOME_SEASONS + 1)]
        got = s.reindex(window)
        mp = got["mp"].fillna(0)
        vorp = got["vorp"].fillna(0)
        vorp_floor = vorp.clip(lower=0)  # below replacement counts as 0, same as not playing
        bpm = got["bpm"]
        rows.append({
            "bref_id": p.bref_id,
            "nba_minutes_4yr": mp.sum(),
            "vorp_4yr": vorp.sum(),
            "vorp_floor_4yr": vorp_floor.sum(),
            "bpm_4yr": (bpm * mp).sum() / mp.sum() if mp.sum() > 0 else None,
            "rotation_player": int(mp.sum() >= ROTATION_MINUTES),
            "best_season_vorp": float(vorp_floor.max()) if len(vorp_floor) else 0.0,
        })
    return draft.merge(pd.DataFrame(rows), on="bref_id")


def match(draft: pd.DataFrame, bart: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    manual_path = ROOT / "data" / "manual_matches.csv"
    manual = pd.read_csv(manual_path) if manual_path.exists() else pd.DataFrame(columns=["bref_id", "player_name", "year"])
    manual = manual.set_index("bref_id")

    by_season = {y: g for y, g in bart.groupby("season")}
    matched, unmatched = [], []
    for _, p in draft.iterrows():
        if not p.college or pd.isna(p.college):
            continue  # international / G League / high school: no college stats
        hit = None
        if p.bref_id in manual.index:
            m = manual.loc[p.bref_id]
            pool = by_season.get(int(m.year), pd.DataFrame())
            cand = pool[pool.player_name == m.player_name]
            hit = cand.iloc[0] if len(cand) else None
        else:
            key = norm_name(p.nba_name)
            for yr in (p.draft_year, p.draft_year - 1):
                pool = by_season.get(yr)
                if pool is None:
                    continue
                cand = pool[pool.name_key == key]
                if cand.empty:
                    close = difflib.get_close_matches(key, pool.name_key.unique(), n=1, cutoff=0.9)
                    cand = pool[pool.name_key.isin(close)]
                if not cand.empty:
                    hit = cand.sort_values("min_per", ascending=False).iloc[0]
                    break
        if hit is None:
            unmatched.append(p.to_dict())
        else:
            row = hit.to_dict()
            row.update(p.to_dict())
            matched.append(row)
    return pd.DataFrame(matched), pd.DataFrame(unmatched)


def main():
    draft = pd.read_csv(PROCESSED / "bref_draft.csv")
    seasons = pd.read_csv(PROCESSED / "bref_seasons.csv")
    draft = nba_outcomes(draft, seasons)

    years = range(int(draft.draft_year.min()) - 1, int(draft.draft_year.max()) + 1)
    bart = load_barttorvik(years)
    data, unmatched = match(draft, bart)

    # Age on draft night (the draft is held in late June). Needs pull_ages.py.
    bd_path = PROCESSED / "birthdates.csv"
    if bd_path.exists():
        bd = pd.read_csv(bd_path, parse_dates=["birth_date"])
        data = data.merge(bd, on="bref_id", how="left")
        draft_day = pd.to_datetime(data.draft_year.astype(int).astype(str) + "-06-25")
        data["draft_age"] = (draft_day - data.birth_date).dt.days / 365.25
        print(f"Age on draft night added for {data.draft_age.notna().sum()} players.")
    else:
        print("No birthdates yet (run pull_ages.py). Training will use class year only.")

    data.to_csv(PROCESSED / "model_data.csv", index=False)
    unmatched.to_csv(PROCESSED / "unmatched.csv", index=False)
    college = draft.college.notna() & (draft.college != "")
    print(f"Matched {len(data):,} of {college.sum():,} drafted college players. "
          f"Review unmatched.csv for the rest.")


if __name__ == "__main__":
    main()
