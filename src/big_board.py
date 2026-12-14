"""Score current college players and write a dated big board.

Usage:
    python src/pull_barttorvik.py 2027   # refresh current season stats first
    python src/big_board.py

Writes outputs/big_board_YYYY-MM-DD.csv. Save one every couple of weeks so you
can show how the board moved over the season, then grade it after the draft.
"""
import datetime as dt
import pickle

import pandas as pd

from config import (BOARD_MIN_GAMES, BOARD_MIN_MINUTES_PCT, CURRENT_SEASON, OUTPUTS, RAW,
                    SHRINK_GAMES)
from features import STAT_FEATURES, build_features, rec_tier
from pull_barttorvik import name_columns


def shrink_early_season(pool: pd.DataFrame, priors: pd.DataFrame) -> pd.DataFrame:
    """Blend each player's stats with the typical full-season line for his class and recruiting tier.

    Weight on his own stats = games / (games + SHRINK_GAMES). Raw stats are kept as raw_<stat>.
    """
    pool = pool.copy()
    pool["tier"] = rec_tier(pool.rec_score)
    keys = pd.MultiIndex.from_arrays([pool["class_num"], pool["tier"]])
    prior = priors.reindex(keys).set_axis(pool.index)
    w = pool["gp"] / (pool["gp"] + SHRINK_GAMES)
    for col in STAT_FEATURES:
        pool[f"raw_{col}"] = pool[col]
        blended = w * pool[col] + (1 - w) * prior[col]
        pool[col] = blended.fillna(pool[col])  # no prior available: keep his own number
    return pool


def score_current():
    """Score every qualifying current college player. Returns (pool, value_model, features)."""
    path = RAW / f"barttorvik_{CURRENT_SEASON}.csv"
    bart = build_features(name_columns(pd.read_csv(path, header=None, low_memory=False)))
    pool = bart[(bart.gp >= BOARD_MIN_GAMES) & (bart.min_per >= BOARD_MIN_MINUTES_PCT)].copy()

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
        # No birthdates for current players yet: estimate age on draft night from class year,
        # using the typical draft age for each class in the training data.
        pool["draft_age"] = pool["class_num"].map(saved["age_by_class"])
        print("Note: age is estimated from class year for current players.\n")
    pool["value_if_drafted"] = model.predict(pool[feats])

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
            "p_drafted", "value_if_drafted", "board_score"]
    out = OUTPUTS / f"big_board_{dt.date.today():%Y-%m-%d}.csv"
    board[cols].round(2).to_csv(out, index_label="rank")
    show = ["player_name", "team", "yr", "gp", "ppg", "rpg", "apg", "bpm", "rec_score",
            "p_drafted", "value_if_drafted", "board_score"]
    print(board[show].head(25).round(2).to_string())
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
