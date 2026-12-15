"""Turn a Barttorvik season row into model features.

Everything here is known on draft night (or mid-season, for the live board).
Draft position is deliberately NOT a feature: it is the baseline we try to beat.
"""
import re
import unicodedata

import numpy as np
import pandas as pd

POWER_CONFS = {"ACC", "B10", "B12", "SEC", "BE", "P12"}
CLASS_NUM = {"Fr": 1, "So": 2, "Jr": 3, "Sr": 4}

FEATURES = [
    "draft_age", "class_num", "height_in", "power_conf", "min_per", "usg", "ortg", "ts_per",
    "ast_per", "to_per", "orb_per", "drb_per", "stl_per", "blk_per", "ftr",
    "ft_per", "tp_per", "tpa_per40", "rim_pct", "bpm", "obpm", "dbpm", "rec_score",
    "rec_elite",
]

# Box-score stats that are noisy early in the season and get shrunk toward a prior on the board.
STAT_FEATURES = [
    "min_per", "usg", "ortg", "ts_per", "ast_per", "to_per", "orb_per", "drb_per", "stl_per",
    "blk_per", "ftr", "ft_per", "tp_per", "tpa_per40", "rim_pct", "bpm", "obpm", "dbpm",
]


def rec_tier(score: pd.Series) -> pd.Series:
    """Group recruiting ratings into tiers (top recruits are ~95-100 on Barttorvik's scale)."""
    return pd.cut(score, [-1, 0, 90, 95, 98, 101], labels=["unrated", "<90", "90-95", "95-98", "98+"])


def fix_mojibake(s: str) -> str:
    """Repair UTF-8 text that was decoded as Latin-1 (e.g. 'VuÄeviÄ' -> 'Vučević')."""
    s = str(s)
    for enc in ("latin-1", "cp1252"):
        try:
            return s.encode(enc).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
    return s


def norm_name(s: str) -> str:
    s = fix_mojibake(s)
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    s = s.lower().replace(".", "").replace("'", "")
    s = re.sub(r"[^a-z ]", " ", s)
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", s)
    return re.sub(r"\s+", " ", s).strip()


def height_inches(h) -> float:
    m = re.match(r"^(\d)-(\d{1,2})$", str(h))
    return int(m.group(1)) * 12 + int(m.group(2)) if m else np.nan


def build_features(bart: pd.DataFrame) -> pd.DataFrame:
    df = bart.copy()
    numeric = ["gp", "min_per", "usg", "ortg", "ts_per", "ast_per", "to_per", "orb_per",
               "drb_per", "stl_per", "blk_per", "ftr", "ft_per", "tp_per", "tpa", "mp",
               "rim_pct", "bpm", "obpm", "dbpm", "rec_rank"]
    for c in numeric:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["class_num"] = df["yr"].map(CLASS_NUM)
    df["height_in"] = df["ht"].map(height_inches)
    df["power_conf"] = df["conf"].isin(POWER_CONFS).astype(int)
    # tpa is a season total and mp is minutes per game, so this gives 3PA per 40 minutes.
    total_min = df["gp"] * df["mp"]
    df["tpa_per40"] = np.where(total_min > 0, df["tpa"] / total_min * 40, np.nan)
    # Barttorvik's "Rec Rank" column is a recruiting rating where higher is better
    # (top recruits are ~95-100). Unrated players get 0, the bottom of the scale.
    df["rec_score"] = df["rec_rank"].where(df["rec_rank"] > 0, 0).fillna(0)
    # The value of a recruiting rating jumps sharply at the top: a 99 is worth far more than a 90.
    # This gives linear models a way to see that.
    df["rec_elite"] = (df["rec_score"] - 90).clip(lower=0)
    df["name_key"] = df["player_name"].map(norm_name)
    return df


def shrink_stats(df: pd.DataFrame, priors: pd.DataFrame, k: float, only=None) -> pd.DataFrame:
    """Blend each player's box-score stats with the typical full-season line for his class and
    recruiting tier. Weight on his own stats = games / (games + k). Raw stats are kept as raw_<stat>.

    only: optional True/False mask of rows to blend; other rows keep their own numbers.
    """
    df = df.copy()
    df["tier"] = rec_tier(df.rec_score)
    pri = priors.copy()
    pri.index = pd.MultiIndex.from_arrays([pri.index.get_level_values(0).astype(float),
                                           pri.index.get_level_values(1).astype(str)])
    keys = pd.MultiIndex.from_arrays([df["class_num"].astype(float), df["tier"].astype(str)])
    prior = pri.reindex(keys).set_axis(df.index)
    gp = pd.to_numeric(df["gp"], errors="coerce")
    w = gp / (gp + k)
    if only is not None:
        w = w.where(only, 1.0)
    for col in STAT_FEATURES:
        df[f"raw_{col}"] = df[col]
        blended = w * df[col] + (1 - w) * prior[col]
        df[col] = blended.fillna(df[col])  # no prior available: keep his own number
    return df
