"""Score current college players and write a dated big board.

Usage:
    python src/pull_barttorvik.py 2027   # refresh current season stats first
    python src/big_board.py

Writes outputs/big_board_YYYY-MM-DD.csv. Save one every couple of weeks so you
can show how the board moved over the season, then grade it after the draft.
"""
import datetime as dt
import json
import pickle

import numpy as np
import pandas as pd

from config import (BIG_DISCOUNT, BIG_INCHES, BOARD_MIN_GAMES, BOARD_MIN_MINUTES_PCT, CURRENT_SEASON,
                    INTL_REC_DEFAULT, OUTPUTS, RAW, ROOT, SHRINK_GAMES)
from features import build_features, shrink_stats
from fetch_espn import player_key
from pull_barttorvik import name_columns


def shrink_early_season(pool: pd.DataFrame, priors: pd.DataFrame) -> pd.DataFrame:
    """Blend early-season stats toward the typical line for a player's class and recruiting tier."""
    return shrink_stats(pool, priors, SHRINK_GAMES)


def apply_current_overrides(pool: pd.DataFrame) -> pd.DataFrame:
    """Fix two known data problems for current players.

    1. International players (ESPN birthplace outside the US) get placeholder recruiting
       ratings on Barttorvik, often 99. Replace with INTL_REC_DEFAULT unless overridden.
    2. Real birthdates, where known, replace the age estimated from class year. This matters
       most for older international pros listed as underclassmen.

    data/current_overrides.csv (optional) columns: player_name, team, birth_date, rec_score
    """
    pool = pool.copy()
    pool["key"] = [player_key(n, t) for n, t in zip(pool.player_name, pool.team)]
    pool["intl"] = False
    pool["birth_date"] = pd.NaT

    espn_path = OUTPUTS / "espn.json"
    if espn_path.exists():
        players = json.loads(espn_path.read_text()).get("players", {})
        for i, key in pool["key"].items():
            home = (players.get(key) or {}).get("hometown", "")
            if home:
                last = home.split(",")[-1].strip()
                pool.at[i, "intl"] = not (len(last) == 2 and last.isupper()) and last not in ("USA", "United States")

    ov_path = ROOT / "data" / "current_overrides.csv"
    if ov_path.exists():
        ov = pd.read_csv(ov_path, dtype=str).fillna("")
        ov["key"] = [player_key(n, t) for n, t in zip(ov.player_name, ov.team)]
        ov = ov.set_index("key")
    else:
        ov = pd.DataFrame(columns=["birth_date", "rec_score"])

    for i, p in pool.iterrows():
        o = ov.loc[p.key] if p.key in ov.index else None
        if o is not None and o.get("rec_score", ""):
            pool.at[i, "rec_score"] = float(o["rec_score"])
        elif p.intl:
            pool.at[i, "rec_score"] = INTL_REC_DEFAULT
        if o is not None and o.get("birth_date", ""):
            pool.at[i, "birth_date"] = pd.to_datetime(o["birth_date"], errors="coerce")
    pool["rec_elite"] = (pool["rec_score"] - 90).clip(lower=0)

    intl = pool[pool.intl]
    if len(intl):
        missing = intl[intl.birth_date.isna()]
        print(f"International players found: {len(intl)} (recruiting rating set to {INTL_REC_DEFAULT:g} "
              "unless overridden).")
        if len(missing):
            print("  No birthdate yet, so age is estimated from class year (often too young for pros): "
                  + ", ".join(f"{n} ({t})" for n, t in zip(missing.player_name, missing.team)))
            print("  Add them to data/current_overrides.csv.\n")
    return pool


def score_current():
    """Score every qualifying current college player. Returns (pool, value_model, features)."""
    path = RAW / f"barttorvik_{CURRENT_SEASON}.csv"
    bart = build_features(name_columns(pd.read_csv(path, header=None, low_memory=False)))
    pool = bart[(bart.gp >= BOARD_MIN_GAMES) & (bart.min_per >= BOARD_MIN_MINUTES_PCT)].copy()
    pool = apply_current_overrides(pool)

    # Stage 1 (train_draft_prob.py): chance he's drafted at all, plus priors for shrinkage.
    prob_path = OUTPUTS / "draft_prob_model.pkl"
    stage1 = None
    if prob_path.exists():
        with open(prob_path, "rb") as f:
            stage1 = pickle.load(f)
        if "priors" in stage1:
            pool = shrink_early_season(pool, stage1["priors"])
    else:
        print("Note: run train_draft_prob.py for the two-stage board. Showing value only.\n")

    with open(OUTPUTS / "model.pkl", "rb") as f:
        saved = pickle.load(f)
    model, feats = saved["model"], saved["features"]
    if "draft_age" in feats:
        # Real age where a birthdate is known; otherwise estimate from class year, using the
        # typical draft age for each class in the training data.
        draft_day = pd.Timestamp(f"{CURRENT_SEASON}-06-25")
        est = pool["class_num"].map(saved["age_by_class"])
        real = (draft_day - pool["birth_date"]).dt.days / 365.25
        pool["draft_age"] = real.fillna(est)
        pool["age_known"] = real.notna()
        print(f"Note: real age for {int(real.notna().sum())} players; the rest estimated from class year.\n")
    raw_pred = model.predict(pool[feats])
    pool["value_if_drafted"] = np.expm1(raw_pred) if saved.get("transform") == "log" else raw_pred

    # Modern-era big-man discount (see calibrate_bigs.py). 1.0 = off.
    pool["is_big"] = pool["height_in"] >= BIG_INCHES
    if BIG_DISCOUNT != 1.0:
        pool.loc[pool.is_big, "value_if_drafted"] *= BIG_DISCOUNT

    pool["p_drafted"] = stage1["model"].predict_proba(pool[stage1["features"]])[:, 1] if stage1 else 1.0
    pool["board_score"] = pool["p_drafted"] * pool["value_if_drafted"]
    pool["board_rank"] = pool["board_score"].rank(ascending=False, method="first").astype(int)
    return pool, model, feats


def add_basic_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Per-game box score stats for display (not used by the models)."""
    df = df.copy()
    nums = ["pts", "treb", "ast", "stl", "blk", "mp", "twopm", "twopa", "tpm", "tpa", "tp_per", "ft_per"]
    for c in nums:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # Barttorvik gives per-game averages; if a file ever has season totals instead, convert them.
    per_game = df["pts"].max() <= 60
    for c, out in [("pts", "ppg"), ("treb", "rpg"), ("ast", "apg"), ("stl", "spg"), ("blk", "bpg")]:
        df[out] = df[c] if per_game else df[c] / df["gp"]
    df["mpg"] = df["mp"]
    fga = df["twopa"] + df["tpa"]
    df["fg_pct"] = (df["twopm"] + df["tpm"]) / fga.where(fga > 0)
    df["tp_pct"] = df["tp_per"]
    return df


def main():
    pool, _, _ = score_current()
    pool = add_basic_stats(pool)
    board = pool.sort_values("board_score", ascending=False).reset_index(drop=True)
    board.index += 1
    # Display raw (unshrunk) stats so the board shows what actually happened on the court.
    for c in ["bpm", "usg", "ts_per", "stl_per", "blk_per", "ft_per", "tp_per"]:
        if f"raw_{c}" in board:
            board[c] = board[f"raw_{c}"]
    board["tp_pct"] = board["tp_per"]
    cols = ["player_name", "team", "conf", "yr", "ht", "gp", "mpg", "ppg", "rpg", "apg", "spg", "bpg",
            "fg_pct", "tp_pct", "ft_per", "ts_per", "usg", "bpm", "stl_per", "blk_per", "rec_score",
            "p_drafted", "value_if_drafted", "board_score", "intl", "age_known"]
    for c in ("intl", "age_known"):
        if c not in board:
            board[c] = False
    out = OUTPUTS / f"big_board_{dt.date.today():%Y-%m-%d}.csv"
    board[cols].round(2).to_csv(out, index_label="rank")
    show = ["player_name", "team", "yr", "gp", "ppg", "rpg", "apg", "bpm", "rec_score",
            "p_drafted", "value_if_drafted", "board_score", "intl"]
    print(board[show].head(25).round(2).to_string())
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
