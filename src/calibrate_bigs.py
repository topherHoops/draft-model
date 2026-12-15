"""Find the big-man discount that best corrects the modern-era lean.

Usage:
    python calibrate_bigs.py      # after build_dataset.py, train.py, train_draft_prob.py

The model overrates bigs (6-9 and up) in the 2016-2022 drafts, and five attempts to
let it learn that on its own didn't work. This tests a direct correction: multiply
modern bigs' projected value by a discount, and see what it does to accuracy.

Uses the same settings as train.py (short-season blending, log value). Each draft
2010-2022 is predicted by a model trained on the other drafts; the discount is only
applied to 2016+ drafts, the era where the lean shows up.

Pick the discount with the best 2016-2022 accuracy, as long as all-draft accuracy
doesn't drop, then set BIG_DISCOUNT in config.py.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from big_board import score_current
from config import (BIG_DISCOUNT, BIG_INCHES, OUTPUTS, PROCESSED, SHORT_SEASON_GAMES, SHRINK_GAMES, TARGET,
                    TRAINING_SHRINK, VALUE_TRANSFORM)
from features import FEATURES, shrink_stats
from position_check import class_spearman
from priors import load_priors

warnings.filterwarnings("ignore", category=UserWarning)
MODERN = 2016
RECENT = range(2016, 2023)
TOP_N = 14
GRID = [1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6]


def main():
    df = pd.read_csv(PROCESSED / "model_data.csv")
    if TRAINING_SHRINK != "none":
        only = pd.to_numeric(df["gp"], errors="coerce") < SHORT_SEASON_GAMES if TRAINING_SHRINK == "short" else None
        df = shrink_stats(df, load_priors(), SHRINK_GAMES, only=only)
    feats = [f for f in FEATURES if f in df.columns]
    fwd, inv = (np.log1p, np.expm1) if VALUE_TRANSFORM == "log" else ((lambda v: v), (lambda v: v))

    base = pd.Series(index=df.index, dtype=float)
    for year in sorted(df.draft_year.unique()):
        tr, te = df.draft_year != year, df.draft_year == year
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10))
        m.fit(df.loc[tr, feats], fwd(df.loc[tr, TARGET]))
        base[te] = inv(m.predict(df.loc[te, feats]))

    df["is_big"] = df["height_in"] >= BIG_INCHES
    df["actual_rank"] = df.groupby("draft_year")[TARGET].rank(ascending=False)
    modern_big = df.is_big & (df.draft_year >= MODERN)
    recent = df.draft_year.isin(RECENT)
    actual_share = (df[recent & (df.actual_rank <= TOP_N)].is_big).mean()

    pool, _, _ = score_current()
    undiscounted = pool["value_if_drafted"].where(~pool.is_big, pool["value_if_drafted"] / BIG_DISCOUNT)

    rows = []
    for f in GRID:
        df["pred"] = base.where(~modern_big, base * f)
        mrank = df.groupby("draft_year")["pred"].rank(ascending=False)
        gap = (df["actual_rank"] - mrank)[recent & df.is_big]
        score = pool["p_drafted"] * undiscounted.where(~pool.is_big, undiscounted * f)
        top = pool.assign(s=score).sort_values("s", ascending=False).head(TOP_N)
        rows.append({
            "discount": f,
            "all drafts": round(class_spearman(df, "pred"), 4),
            "2016-22": round(class_spearman(df, "pred", RECENT), 4),
            "bigs gap 2016-22": round(gap.mean(), 2),
            f"bigs in model top {TOP_N}, 2016-22": f"{(df[recent & (mrank <= TOP_N)].is_big).mean():.0%}",
            f"bigs in current top {TOP_N}": f"{top.is_big.mean():.0%}",
        })
    res = pd.DataFrame(rows).set_index("discount")
    start = res.loc[1.0, "all drafts"]
    ok = res[res["all drafts"] >= start - 0.002]
    best = ok["2016-22"].idxmax()

    pd.set_option("display.width", 200)
    lines = [
        f"Accuracy = within-class rank correlation (higher is better). Bigs were {actual_share:.0%} of the "
        f"actual top {TOP_N} in 2016-2022.",
        "",
        res.to_string(),
        "",
        f"Best discount that doesn't hurt all-draft accuracy: {best}",
        ("No discount needed." if best == 1.0 else
         f"Set BIG_DISCOUNT = {best} in config.py, then run big_board.py and build_site.py."),
    ]
    text = "\n".join(lines)
    (OUTPUTS / "calibrate_bigs.txt").write_text(text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    main()
