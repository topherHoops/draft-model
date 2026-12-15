"""Does shooting matter more for big men? Tests stretch-big features against the current model.

Usage:
    python shooting_check.py        # after build_dataset.py

Versions compared (all ridge regression, same target):
    current        the features the board uses now
    + big shooting adds, for players 6-9 and up only: 3-point attempts per 40,
                   a steadier 3-point percentage, and free throw percentage
    + recency      same as above, but recent drafts count more in training,
                   since stretch bigs matter more now than in 2010

"Steadier 3-point percentage" blends each player's 3P% toward the college average
based on how many threes he took (3-for-5 doesn't read as a 60% shooter):
    (makes + 20 x average) / (attempts + 20)

Each draft from 2010 to 2022 is predicted by a model trained on the other drafts.
Only keep a change if it helps accuracy across all 13 drafts, not just the test years.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import OUTPUTS, PROCESSED, TARGET, TEST_DRAFTS
from features import FEATURES
from position_check import GROUPS, class_spearman, height_group

warnings.filterwarnings("ignore", category=UserWarning)
BIG_INCHES = 81      # 6-9 and up
PRIOR_ATTEMPTS = 20  # how many "average" threes to blend in


def add_shooting(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    tpm = pd.to_numeric(df["tpm"], errors="coerce")
    tpa = pd.to_numeric(df["tpa"], errors="coerce")
    avg = tpm.sum() / tpa.sum()
    df["tp_steady"] = (tpm + PRIOR_ATTEMPTS * avg) / (tpa + PRIOR_ATTEMPTS)
    big = (df["height_in"] >= BIG_INCHES).astype(float)
    df["is_big"] = big
    df["big_tpa40"] = big * df["tpa_per40"].fillna(0)
    df["big_tp_steady"] = big * (df["tp_steady"] - avg).fillna(0)  # centered, so 0 = average shooter
    df["big_ft"] = big * (df["ft_per"] - df["ft_per"].mean()).fillna(0)
    return df


def loo_predict(df: pd.DataFrame, feats: list[str], recency: bool) -> pd.Series:
    preds = pd.Series(index=df.index, dtype=float)
    for year in sorted(df.draft_year.unique()):
        tr, te = df[df.draft_year != year], df[df.draft_year == year]
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10))
        w = None
        if recency:
            # Linear ramp: 2010 counts 1x, 2022 counts about 3x.
            w = 1 + 2 * (tr.draft_year - tr.draft_year.min()) / max(tr.draft_year.max() - tr.draft_year.min(), 1)
        m.fit(tr[feats], tr[TARGET], ridge__sample_weight=w)
        preds.loc[te.index] = m.predict(te[feats])
    return preds


def main():
    df = pd.read_csv(PROCESSED / "model_data.csv")
    df = add_shooting(df)
    df["hgroup"] = df["height_in"].map(height_group)
    base = [f for f in FEATURES if f in df.columns]
    shoot = base + ["tp_steady", "is_big", "big_tpa40", "big_tp_steady", "big_ft"]

    versions = {
        "current": (base, False),
        "+ big shooting": (shoot, False),
        "+ big shooting + recency": (shoot, True),
    }
    df["actual_rank"] = df.groupby("draft_year")[TARGET].rank(ascending=False)
    rows = []
    for name, (feats, rec) in versions.items():
        col = f"pred::{name}"
        df[col] = loo_predict(df, feats, rec)
        gap = df["actual_rank"] - df.groupby("draft_year")[col].rank(ascending=False)
        bigs = df.hgroup == GROUPS[2][0]
        shooters = bigs & (df["tpa_per40"] >= 2)
        nonshooters = bigs & (df["tpa_per40"] < 0.5)
        rows.append({
            "version": name,
            "all drafts": round(class_spearman(df, col), 3),
            "test 2019-22": round(class_spearman(df, col, TEST_DRAFTS), 3),
            "gap bigs": round(gap[bigs].mean(), 2),
            "gap non-shooting bigs": round(gap[nonshooters].mean(), 2),
            "gap shooting bigs": round(gap[shooters].mean(), 2),
        })

    res = pd.DataFrame(rows).set_index("version")
    n_shoot = int((df.hgroup.eq(GROUPS[2][0]) & (df.tpa_per40 >= 2)).sum())
    n_non = int((df.hgroup.eq(GROUPS[2][0]) & (df.tpa_per40 < 0.5)).sum())

    # What did the model learn? Coefficients of the big-shooting features, fit on all drafts.
    m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10))
    m.fit(df[shoot], df[TARGET])
    coefs = pd.Series(m[-1].coef_, index=shoot)[["big_tpa40", "big_tp_steady", "big_ft", "tpa_per40", "tp_steady", "ft_per"]]

    # How the most-overrated bigs move.
    worst = df[df.hgroup == GROUPS[2][0]].copy()
    for name in versions:
        worst[name] = (df["actual_rank"] - df.groupby("draft_year")[f"pred::{name}"].rank(ascending=False))[worst.index]
    worst = worst.sort_values("current", ascending=False).head(8)

    lines = [
        "Accuracy (within-class rank correlation, higher is better) and rank gaps",
        "(positive gap = ranked too high). Shooting bigs: 2+ threes per 40 minutes "
        f"({n_shoot} players). Non-shooting bigs: under 0.5 ({n_non} players).",
        "",
        res.to_string(),
        "",
        "What the model learned (standardized ridge weights, positive = more value):",
        *[f"  {k:<14} {v:+.3f}" for k, v in coefs.items()],
        "",
        "The bigs the current model overrated most, and their gap in each version:",
        worst[["draft_year", "pick", "nba_name", "ht", "tpa_per40", *versions]].round(1).to_string(index=False),
    ]
    text = "\n".join(lines)
    (OUTPUTS / "shooting_check.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
