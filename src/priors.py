"""Typical full-season stat lines by class year and recruiting tier, from all college players.

Used to blend small-sample stats toward what's normal (see SHRINK_GAMES in config.py).
Built once from the Barttorvik files and cached in data/processed/priors.csv.
"""
import pandas as pd

from build_dataset import load_barttorvik
from config import BOARD_MIN_GAMES, BOARD_MIN_MINUTES_PCT, PROCESSED, TEST_DRAFTS, TRAIN_DRAFTS
from features import STAT_FEATURES, rec_tier

CACHE = PROCESSED / "priors.csv"


def load_priors(rebuild: bool = False) -> pd.DataFrame:
    if CACHE.exists() and not rebuild:
        p = pd.read_csv(CACHE)
    else:
        bart = load_barttorvik(list(TRAIN_DRAFTS) + list(TEST_DRAFTS))
        pool = bart[(bart.gp >= BOARD_MIN_GAMES) & (bart.min_per >= BOARD_MIN_MINUTES_PCT)].copy()
        pool["tier"] = rec_tier(pool.rec_score).astype(str)
        p = pool.groupby(["class_num", "tier"])[STAT_FEATURES].mean().reset_index()
        p.to_csv(CACHE, index=False)
    p["tier"] = p["tier"].astype(str)
    return p.set_index(["class_num", "tier"])
