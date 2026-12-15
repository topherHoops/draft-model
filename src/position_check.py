"""Is the model biased toward big men? And does judging stats by height fix it?

Usage:
    python position_check.py        # after build_dataset.py

Groups players by height (Barttorvik has no positions):
    guards  6-3 and under
    wings   6-4 to 6-8
    bigs    6-9 and up

Two versions of the value model are compared:
    raw        the current features
    relative   box-score stats measured against players of the same height group
               (a 7-footer's block rate is compared with other 7-footers)

Each draft from 2010 to 2022 is predicted by a model trained on all the other
drafts ("leave one draft out"), so every player gets an honest prediction. Then,
within each draft class, it checks where each height group was ranked versus how
it actually turned out.

"Rank gap" = actual rank minus predicted rank, averaged over a group.
    Positive: the group was ranked too high (overrated).
    Negative: the group was ranked too low (underrated).
The same gap is shown for the real draft order, so you can see whether NBA teams
have the same blind spot.
"""
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import OUTPUTS, PROCESSED, TARGET, TEST_DRAFTS
from features import FEATURES, STAT_FEATURES

warnings.filterwarnings("ignore", category=UserWarning)

GROUPS = [("Guards (6-3 and under)", 0, 75), ("Wings (6-4 to 6-8)", 76, 80), ("Bigs (6-9 and up)", 81, 99)]


def height_group(h):
    for name, lo, hi in GROUPS:
        if lo <= h <= hi:
            return name
    return None


def add_relative(train: pd.DataFrame, other: pd.DataFrame, stats: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Replace each stat with a z-score inside its height group, using training-fold averages only."""
    ref = train.groupby("hgroup")[stats].agg(["mean", "std"])
    out = []
    for d in (train, other):
        d = d.copy()
        for s in stats:
            mu = d["hgroup"].map(ref[(s, "mean")])
            sd = d["hgroup"].map(ref[(s, "std")]).replace(0, np.nan)
            d[s] = (d[s] - mu) / sd
        out.append(d)
    return out[0], out[1]


def predict_all(df: pd.DataFrame, feats: list[str], relative: bool) -> pd.Series:
    stats = [s for s in STAT_FEATURES if s in feats]
    preds = pd.Series(index=df.index, dtype=float)
    for year in sorted(df.draft_year.unique()):
        tr, te = df[df.draft_year != year], df[df.draft_year == year]
        if relative:
            tr, te = add_relative(tr, te, stats)
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10))
        m.fit(tr[feats], tr[TARGET])
        preds.loc[te.index] = m.predict(te[feats])
    return preds


def class_spearman(df: pd.DataFrame, col: str, years=None) -> float:
    d = df if years is None else df[df.draft_year.isin(years)]
    vals = [spearmanr(g[col], g[TARGET]).correlation for _, g in d.groupby("draft_year") if len(g) > 5]
    return float(np.nanmean(vals))


def main():
    df = pd.read_csv(PROCESSED / "model_data.csv")
    df["hgroup"] = df["height_in"].map(height_group)
    df = df.dropna(subset=["hgroup"]).copy()
    feats = [f for f in FEATURES if f in df.columns]

    df["pred_raw"] = predict_all(df, feats, relative=False)
    df["pred_rel"] = predict_all(df, feats, relative=True)
    df["slot_score"] = -df["pick"]

    g = df.groupby("draft_year")
    df["actual_rank"] = g[TARGET].rank(ascending=False)
    for col, name in (("pred_raw", "raw"), ("pred_rel", "relative"), ("slot_score", "draft")):
        df[f"gap_{name}"] = df["actual_rank"] - df.groupby("draft_year")[col].rank(ascending=False)

    summary = df.groupby("hgroup").agg(
        players=(TARGET, "size"),
        avg_value=(TARGET, "mean"),
        gap_draft=("gap_draft", "mean"),
        gap_raw_model=("gap_raw", "mean"),
        gap_relative_model=("gap_relative", "mean"),
    ).reindex([n for n, _, _ in GROUPS]).round(2)

    lines = [
        "Average rank gap by height group, 2010-2022 drafts (leave one draft out)",
        "Positive = ranked too high (overrated), negative = ranked too low (underrated).",
        "",
        summary.to_string(),
        "",
        "Overall within-class rank correlation with the outcome (higher is better):",
        f"  all drafts 2010-2022   draft order {class_spearman(df, 'slot_score'):.3f}   "
        f"raw model {class_spearman(df, 'pred_raw'):.3f}   relative model {class_spearman(df, 'pred_rel'):.3f}",
        f"  test drafts 2019-2022  draft order {class_spearman(df, 'slot_score', TEST_DRAFTS):.3f}   "
        f"raw model {class_spearman(df, 'pred_raw', TEST_DRAFTS):.3f}   relative model {class_spearman(df, 'pred_rel', TEST_DRAFTS):.3f}",
    ]
    bigs = df[df.hgroup == GROUPS[2][0]]
    worst = bigs.sort_values("gap_raw", ascending=False).head(8)
    lines += ["", "Bigs the raw model overrated most:",
              worst[["draft_year", "pick", "nba_name", "ht", "actual_rank", "gap_raw", "gap_relative"]]
              .round(1).to_string(index=False)]

    text = "\n".join(lines)
    (OUTPUTS / "position_check.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
