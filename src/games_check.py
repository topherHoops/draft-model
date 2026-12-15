"""Does blending small-sample college seasons help the model? (The James Wiseman fix.)

Usage:
    python games_check.py        # after build_dataset.py

Wiseman played 3 college games, and the model treated those 3 games like a full
season. This compares three ways of handling training data, using the same
blending the board already uses for current players:

    none    actual college stats (the model today)
    short   blend only seasons under SHORT_SEASON_GAMES games
    all     blend every season, exactly like the board

Each draft 2010-2022 is predicted by a model trained on the other drafts. Pick the
version with the best accuracy across all 13 drafts, then set TRAINING_SHRINK in
config.py to it and rerun train.py.
"""
import warnings

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import OUTPUTS, PROCESSED, SHORT_SEASON_GAMES, SHRINK_GAMES, TARGET, TEST_DRAFTS
from features import FEATURES, shrink_stats
from position_check import class_spearman
from priors import load_priors

warnings.filterwarnings("ignore", category=UserWarning)


def loo_predict(df: pd.DataFrame, feats: list[str]) -> pd.Series:
    preds = pd.Series(index=df.index, dtype=float)
    for year in sorted(df.draft_year.unique()):
        tr, te = df[df.draft_year != year], df[df.draft_year == year]
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10))
        m.fit(tr[feats], tr[TARGET])
        preds.loc[te.index] = m.predict(te[feats])
    return preds


def main():
    raw = pd.read_csv(PROCESSED / "model_data.csv")
    priors = load_priors()
    feats = [f for f in FEATURES if f in raw.columns]
    gp = pd.to_numeric(raw["gp"], errors="coerce")
    short = gp < SHORT_SEASON_GAMES

    versions = {
        "none": raw,
        "short": shrink_stats(raw, priors, SHRINK_GAMES, only=short),
        "all": shrink_stats(raw, priors, SHRINK_GAMES),
    }
    out = raw[["draft_year", "pick", "nba_name", "gp", TARGET]].copy()
    out["actual_rank"] = out.groupby("draft_year")[TARGET].rank(ascending=False)
    rows = []
    for name, d in versions.items():
        out[name] = loo_predict(d, feats)
        gap = out["actual_rank"] - out.groupby("draft_year")[name].rank(ascending=False)
        out[f"gap_{name}"] = gap
        rows.append({
            "version": name,
            "all drafts": round(class_spearman(out, name), 3),
            "test 2019-22": round(class_spearman(out, name, TEST_DRAFTS), 3),
            "short-season players, avg gap": round(gap[short].abs().mean(), 2),
            "everyone, avg gap": round(gap.abs().mean(), 2),
        })
    res = pd.DataFrame(rows).set_index("version")
    best = res["all drafts"].idxmax()

    shorts = out[short].sort_values("gap_none", ascending=False)
    lines = [
        f"Short seasons (under {SHORT_SEASON_GAMES} games): {int(short.sum())} of {len(raw)} drafted players.",
        "Accuracy = within-class rank correlation (higher is better).",
        "Avg gap = average distance, in draft spots, between predicted and actual rank (lower is better).",
        "",
        res.to_string(),
        "",
        f"Best across all 13 drafts: {best}"
        + (" (no change needed)" if best == "none" else f'  ->  set TRAINING_SHRINK = "{best}" in config.py, then rerun train.py'),
        "",
        "Short-season players (positive gap = ranked too high):",
        shorts[["draft_year", "pick", "nba_name", "gp", "actual_rank", "gap_none", "gap_short", "gap_all"]]
        .head(15).round(1).to_string(index=False),
    ]
    text = "\n".join(lines)
    (OUTPUTS / "games_check.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
