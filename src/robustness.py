"""Does the model-vs-draft result hold up on other ways of measuring success?

Usage:
    python robustness.py        # after build_dataset.py and train.py

For each outcome below, a model is trained on the 2010-2018 drafts for that
outcome and compared with the actual draft order on 2019-2022, the same way
train.py does it. A bootstrap (re-sampling the test players 1,000 times within
each draft class) shows how often the blend beats draft order, so a small edge
can be told apart from luck.

Outcomes:
  vorp_floor_4yr     main target: 4-year VORP, below-replacement seasons count as 0
  vorp_4yr           raw 4-year VORP (negative seasons count against the player)
  bpm_per_minute     minutes-weighted BPM, only players with 1,000+ NBA minutes.
                     Measures quality per minute, so it removes the minutes edge
                     that high picks get.
  best_season_vorp   best single season (floored VORP): ceiling, not volume
  rotation_player    3,000+ minutes in 4 seasons (yes/no), scored with AUC

Writes outputs/robustness.csv and outputs/robustness.json (read by the website).
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import (OUTPUTS, PROCESSED, SHORT_SEASON_GAMES, SHRINK_GAMES, TEST_DRAFTS, TRAIN_DRAFTS,
                    TRAINING_SHRINK)
from features import FEATURES, shrink_stats
from priors import load_priors

MIN_MINUTES_PER_MINUTE_TARGET = 1000
N_BOOT = 1000

TARGETS = [
    ("vorp_floor_4yr", "Floored VORP (main target)", "rank"),
    ("vorp_4yr", "Raw VORP", "rank"),
    ("bpm_per_minute", "Per-minute impact (BPM, 1,000+ min)", "rank"),
    ("best_season_vorp", "Best single season", "rank"),
    ("rotation_player", "Rotation player (yes/no)", "auc"),
]


def within_class_scores(test: pd.DataFrame, target: str, kind: str, rng=None) -> dict:
    """Average within-class Spearman (or AUC) for slot, model and blend. With rng, re-samples players."""
    out = {"slot": [], "model": [], "blend": []}
    pooled = []
    for _, g in test.groupby("draft_year"):
        if rng is not None:
            g = g.iloc[rng.integers(0, len(g), len(g))]
        if len(g) <= 5:
            continue
        slot = g["pick"].rank(pct=True, ascending=False)   # earlier pick = higher
        model = g["pred"].rank(pct=True)
        blend = 0.5 * slot + 0.5 * model
        if kind == "rank":
            for k, v in (("slot", slot), ("model", model), ("blend", blend)):
                out[k].append(spearmanr(v, g[target]).correlation)
        else:
            pooled.append(pd.DataFrame({"y": g[target], "slot": slot, "model": model, "blend": blend}))
    if kind == "auc":
        p = pd.concat(pooled)
        if p["y"].nunique() < 2:
            return {k: np.nan for k in out}
        return {k: roc_auc_score(p["y"], p[k]) for k in out}
    return {k: float(np.nanmean(v)) for k, v in out.items()}


def main():
    df = pd.read_csv(PROCESSED / "model_data.csv")
    if TRAINING_SHRINK != "none":  # use the same training data as train.py
        only = pd.to_numeric(df["gp"], errors="coerce") < SHORT_SEASON_GAMES if TRAINING_SHRINK == "short" else None
        df = shrink_stats(df, load_priors(), SHRINK_GAMES, only=only)
        print(f"Using blended training stats ({TRAINING_SHRINK}), same as train.py.")
    if "best_season_vorp" not in df:
        raise SystemExit("model_data.csv is missing best_season_vorp. Rerun build_dataset.py first.")
    df["bpm_per_minute"] = df["bpm_4yr"].where(df["nba_minutes_4yr"] >= MIN_MINUTES_PER_MINUTE_TARGET)
    feats = [f for f in FEATURES if f in df.columns]
    rng = np.random.default_rng(0)

    rows = []
    for target, label, kind in TARGETS:
        d = df.dropna(subset=[target])
        train = d[d.draft_year.isin(TRAIN_DRAFTS)]
        test = d[d.draft_year.isin(TEST_DRAFTS)].copy()
        if kind == "rank":
            model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10))
            model.fit(train[feats], train[target])
            test["pred"] = model.predict(test[feats])
        else:
            model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000))
            model.fit(train[feats], train[target])
            test["pred"] = model.predict_proba(test[feats])[:, 1]

        point = within_class_scores(test, target, kind)
        boots = [within_class_scores(test, target, kind, rng) for _ in range(N_BOOT)]
        b = pd.DataFrame(boots)
        diff = b["blend"] - b["slot"]
        rows.append({
            "target": target, "label": label, "metric": "AUC" if kind == "auc" else "rank corr",
            "n_test": len(test),
            "draft_slot": round(point["slot"], 3), "model": round(point["model"], 3), "blend": round(point["blend"], 3),
            "blend_minus_slot": round(point["blend"] - point["slot"], 3),
            "ci_low": round(float(diff.quantile(0.05)), 3), "ci_high": round(float(diff.quantile(0.95)), 3),
            "blend_wins_share": round(float((diff > 0).mean()), 3),
            "model_beats_slot_share": round(float((b["model"] > b["slot"]).mean()), 3),
        })
        print(f"  {label}: done")

    res = pd.DataFrame(rows)
    res.to_csv(OUTPUTS / "robustness.csv", index=False)
    (OUTPUTS / "robustness.json").write_text(json.dumps(rows, indent=2))

    pd.set_option("display.width", 200)
    show = res[["label", "metric", "n_test", "draft_slot", "model", "blend", "blend_minus_slot",
                "ci_low", "ci_high", "blend_wins_share"]]
    print("\n" + show.to_string(index=False))
    print("\nci_low / ci_high: 90% range for (blend minus draft slot) across 1,000 re-samples.")
    print("blend_wins_share: how often the blend beat draft order in those re-samples.")
    print("If ci_low is above 0, the blend's edge is unlikely to be luck.")


if __name__ == "__main__":
    main()
