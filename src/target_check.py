"""Train on typical outcomes instead of averages: does it fix the big-man lean?

Usage:
    python target_check.py        # after build_dataset.py, train.py, train_draft_prob.py

The value model is trained to predict each player's average 4-year VORP, but it's
graded on ranking. Big men are boom-or-bust: a few stars pull their average up even
though the typical big lands lower than ranked. Versions compared:

    current      train on 4-year VORP (floored), as now
    log value    train on log(1 + VORP), which compresses star outcomes
    class rank   train on where each player finished within his draft class
                 (0 = last, 1 = first), the same thing the accuracy score measures

All versions are graded the same way, against 4-year VORP rankings. For the board,
predictions are converted back to the VORP scale so they can still be multiplied by
the chance of being drafted.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from big_board import score_current
from config import OUTPUTS, PROCESSED, SHORT_SEASON_GAMES, SHRINK_GAMES, TARGET, TRAINING_SHRINK
from features import FEATURES, shrink_stats
from position_check import class_spearman
from priors import load_priors

warnings.filterwarnings("ignore", category=UserWarning)
BIG = 81
RECENT = range(2016, 2023)
TOP_N = 14


def make_targets(df: pd.DataFrame) -> dict:
    return {
        "current": df[TARGET],
        "log value": np.log1p(df[TARGET]),
        "class rank": df.groupby("draft_year")[TARGET].rank(pct=True),
    }


def to_vorp(name: str, pred: np.ndarray, history: pd.Series) -> np.ndarray:
    """Put predictions back on the VORP scale for the board."""
    if name == "log value":
        return np.expm1(pred)
    if name == "class rank":
        return np.quantile(history, np.clip(pred, 0, 1))
    return pred


def fit(X: pd.DataFrame, y: pd.Series):
    m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10))
    return m.fit(X, y)


def main():
    df = pd.read_csv(PROCESSED / "model_data.csv")
    if TRAINING_SHRINK != "none":
        only = pd.to_numeric(df["gp"], errors="coerce") < SHORT_SEASON_GAMES if TRAINING_SHRINK == "short" else None
        df = shrink_stats(df, load_priors(), SHRINK_GAMES, only=only)
    feats = [f for f in FEATURES if f in df.columns]
    targets = make_targets(df)

    pool, _, _ = score_current()
    pool["is_big"] = pool["height_in"] >= BIG
    df["is_big"] = df["height_in"] >= BIG
    df["actual_rank"] = df.groupby("draft_year")[TARGET].rank(ascending=False)
    recent = df.draft_year.isin(RECENT)

    rows, tops = [], {}
    for name, y in targets.items():
        preds = pd.Series(index=df.index, dtype=float)
        for year in sorted(df.draft_year.unique()):
            tr, te = df.draft_year != year, df.draft_year == year
            preds[te] = fit(df.loc[tr, feats], y[tr]).predict(df.loc[te, feats])
        df[name] = preds
        mrank = df.groupby("draft_year")[name].rank(ascending=False)
        gap_all = (df["actual_rank"] - mrank)[df.is_big]
        gap_recent = (df["actual_rank"] - mrank)[recent & df.is_big]

        value = to_vorp(name, fit(df[feats], y).predict(pool[feats]), df[TARGET])
        top = pool.assign(s=pool["p_drafted"] * value).sort_values("s", ascending=False).head(TOP_N)
        tops[name] = top
        rows.append({
            "version": name,
            "all drafts": round(class_spearman(df, name), 3),
            "test 2019-22": round(class_spearman(df, name, range(2019, 2023)), 3),
            "2016-22": round(class_spearman(df, name, RECENT), 3),
            "bigs gap, all": round(gap_all.mean(), 2),
            "bigs gap, 2016-22": round(gap_recent.mean(), 2),
            f"bigs in model top {TOP_N}, 2016-22": f"{(df[recent & (mrank <= TOP_N)].is_big).mean():.0%}",
            f"bigs in current top {TOP_N}": f"{top.is_big.mean():.0%}",
        })

    actual_share = (df[recent & (df.actual_rank <= TOP_N)].is_big).mean()
    res = pd.DataFrame(rows).set_index("version")
    pd.set_option("display.width", 220)
    lines = [
        "Accuracy = within-class rank correlation with 4-year VORP (higher is better).",
        "Bigs gap: positive = bigs ranked too high.",
        f"For reference, bigs were {actual_share:.0%} of the actual top {TOP_N} in 2016-2022.",
        "",
        res.to_string(),
        "",
        f"Current top {TOP_N} under each version (* = 6-9 or taller):",
    ]
    width = max(len(n) for n in targets)
    for name, top in tops.items():
        lines.append(f"  {name:<{width}}  " + ", ".join(f"{p}{'*' if b else ''}" for p, b in zip(top.player_name, top.is_big)))
    text = "\n".join(lines)
    (OUTPUTS / "target_check.txt").write_text(text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    main()
