"""Can the model learn that big men lost value in the spacing era?

Usage:
    python era_check.py        # after build_dataset.py, train.py, train_draft_prob.py

bigs_check.py showed the model overrates bigs (6-9 and up) in the 2016-2022 drafts,
while it was fine for 2010-2015. Versions compared:

    current      the model the board uses now
    recency      recent drafts count more in training (2022 counts ~3x as much as 2010)
    big x era    adds a "big man drafted 2016 or later" signal, so the model can learn
                 a separate value for modern bigs (current prospects count as modern)
    both         recency + big x era

For each: accuracy (leave one draft out), accuracy on 2016-2022, the bigs' rank gap
in 2016-2022, and what the version would do to the current board's top 14.
"""
import re
import warnings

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
BIG = 81           # 6-9 and up
MODERN = 2016      # first draft of the "spacing era" split
RECENT = range(2016, 2023)
TOP_N = 14


def add_era(df: pd.DataFrame, draft_year) -> pd.DataFrame:
    df = df.copy()
    big = (df["height_in"] >= BIG).astype(float)
    modern = (pd.Series(draft_year, index=df.index) >= MODERN).astype(float)
    df["big_modern"] = big * modern
    df["modern"] = modern
    return df


def weights(years: pd.Series):
    return 1 + 2 * (years - years.min()) / max(years.max() - years.min(), 1)


def fit(train: pd.DataFrame, feats: list[str], recency: bool):
    m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10))
    m.fit(train[feats], train[TARGET], ridge__sample_weight=weights(train.draft_year) if recency else None)
    return m


def main():
    df = pd.read_csv(PROCESSED / "model_data.csv")
    if TRAINING_SHRINK != "none":
        only = pd.to_numeric(df["gp"], errors="coerce") < SHORT_SEASON_GAMES if TRAINING_SHRINK == "short" else None
        df = shrink_stats(df, load_priors(), SHRINK_GAMES, only=only)
    df = add_era(df, df["draft_year"])
    base = [f for f in FEATURES if f in df.columns]
    era = base + ["big_modern", "modern"]
    versions = {"current": (base, False), "recency": (base, True), "big x era": (era, False), "both": (era, True)}

    # Current prospects, scored the same way the board does (blended early-season stats).
    pool, _, _ = score_current()
    pool = add_era(pool, 2027)
    pool["is_big"] = pool["height_in"] >= BIG
    board_now = pool.sort_values("board_score", ascending=False).head(TOP_N)

    df["actual_rank"] = df.groupby("draft_year")[TARGET].rank(ascending=False)
    df["is_big"] = df["height_in"] >= BIG
    rows, tops = [], {}
    for name, (feats, rec) in versions.items():
        preds = pd.Series(index=df.index, dtype=float)
        for year in sorted(df.draft_year.unique()):
            tr, te = df[df.draft_year != year], df[df.draft_year == year]
            preds.loc[te.index] = fit(tr, feats, rec).predict(te[feats])
        df[name] = preds
        mrank = df.groupby("draft_year")[name].rank(ascending=False)
        recent = df.draft_year.isin(RECENT)
        gap = (df["actual_rank"] - mrank)[recent & df.is_big]

        # Rescore the current board with this version's value model (stage 1 unchanged).
        value = fit(df, feats, rec).predict(pool[feats])
        score = pool["p_drafted"] * value
        top = pool.assign(s=score).sort_values("s", ascending=False).head(TOP_N)
        tops[name] = top
        rows.append({
            "version": name,
            "all drafts": round(class_spearman(df, name), 3),
            "2016-22": round(class_spearman(df, name, RECENT), 3),
            "bigs gap 2016-22": round(gap.mean(), 2),
            f"bigs in model top {TOP_N}, 2016-22": f"{(df[recent & (mrank <= TOP_N)].is_big).mean():.0%}",
            f"bigs in current top {TOP_N}": f"{top.is_big.mean():.0%}",
        })

    actual_share = (df[df.draft_year.isin(RECENT) & (df.actual_rank <= TOP_N)].is_big).mean()
    res = pd.DataFrame(rows).set_index("version")
    lines = [
        "Accuracy = within-class rank correlation (higher is better). Bigs gap: positive = overrated.",
        f"For reference, bigs were {actual_share:.0%} of the actual top {TOP_N} in 2016-2022.",
        "",
        res.to_string(),
        "",
        f"Current top {TOP_N} under each version:",
    ]
    width = max(len(n) for n in versions)
    for name, top in tops.items():
        names = ", ".join(f"{p}{'*' if b else ''}" for p, b in zip(top.player_name, top.is_big))
        lines.append(f"  {name:<{width}}  {names}")
    lines.append("  (* = 6-9 or taller)")
    text = "\n".join(lines)
    (OUTPUTS / "era_check.txt").write_text(text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    main()
