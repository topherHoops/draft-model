"""Train the model on older drafts, test on newer ones, and compare with draft slot.

Usage:
    python src/train.py

Main question: within each test draft class, does the stats model rank players
closer to how their careers turned out than the actual draft order did?

Writes:
    outputs/metrics.txt             headline numbers
    outputs/test_predictions.csv    every test-set player with model and actual ranks
    outputs/biggest_disagreements.csv  where the model and NBA teams differed most
    outputs/model.pkl               fitted model for the big board
"""
import json
import pickle

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import (OUTPUTS, PROCESSED, SHORT_SEASON_GAMES, SHRINK_GAMES, TARGET, TEST_DRAFTS,
                    TRAIN_DRAFTS, TRAINING_SHRINK, VALUE_TRANSFORM)
from features import FEATURES, shrink_stats
from priors import load_priors



def class_spearman(df: pd.DataFrame, score_col: str) -> float:
    """Average rank correlation with the outcome, computed within each draft class."""
    vals = []
    for _, g in df.groupby("draft_year"):
        if len(g) > 5:
            vals.append(spearmanr(g[score_col], g[TARGET]).correlation)
    return float(np.nanmean(vals))


def main():
    df = pd.read_csv(PROCESSED / "model_data.csv")
    if TRAINING_SHRINK != "none":
        only = pd.to_numeric(df["gp"], errors="coerce") < SHORT_SEASON_GAMES if TRAINING_SHRINK == "short" else None
        df = shrink_stats(df, load_priors(), SHRINK_GAMES, only=only)
        print(f"Training stats blended toward class/tier averages ({TRAINING_SHRINK}).")
    feats = [f for f in FEATURES if f in df.columns]
    if "draft_age" not in feats:
        print("Note: no draft_age column, training without age. Run pull_ages.py then build_dataset.py.")
    train = df[df.draft_year.isin(TRAIN_DRAFTS)].copy()
    test = df[df.draft_year.isin(TEST_DRAFTS)].copy()
    X_tr, X_te = train[feats], test[feats]

    models = {
        "ridge": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10)),
        "gbm": HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=300,
                                             min_samples_leaf=20, random_state=0),
    }
    lines = [f"Train drafts {min(TRAIN_DRAFTS)}-{max(TRAIN_DRAFTS)}: {len(train)} players",
             f"Test drafts  {min(TEST_DRAFTS)}-{max(TEST_DRAFTS)}: {len(test)} players", ""]

    # Baseline: draft slot. Earlier pick = higher expected value, so negate the pick.
    test["draft_slot_score"] = -test["pick"]
    lines.append(f"Within-class rank correlation with {TARGET} (higher is better):")
    lines.append(f"  draft slot (what NBA teams did): {class_spearman(test, 'draft_slot_score'):.3f}")

    # Train on log(1 + value) if configured; rankings are unaffected by the transform.
    fwd = np.log1p if VALUE_TRANSFORM == "log" else (lambda v: v)
    if VALUE_TRANSFORM == "log":
        lines.insert(0, "Value model trained on log(1 + value).")
    for name, m in models.items():
        m.fit(X_tr, fwd(train[TARGET]))
        test[f"pred_{name}"] = m.predict(X_te)
        lines.append(f"  {name:<5} stats model:              {class_spearman(test, f'pred_{name}'):.3f}")

    scores = {"draft_slot": class_spearman(test, "draft_slot_score")}
    for name in models:
        scores[name] = class_spearman(test, f"pred_{name}")
    best = "ridge" if scores["ridge"] >= scores["gbm"] else "gbm"

    # Blend: does the better model add information on top of draft slot?
    test["slot_rank_pct"] = test.groupby("draft_year")["pick"].rank(pct=True, ascending=False)
    test["model_rank_pct"] = test.groupby("draft_year")[f"pred_{best}"].rank(pct=True)
    test["blend"] = 0.5 * test["slot_rank_pct"] + 0.5 * test["model_rank_pct"]
    scores["blend"] = class_spearman(test, "blend")
    lines.append(f"  50/50 blend of slot and {best}:   {scores['blend']:.3f}")

    # Yes/no version: did he become a rotation player?
    clf_lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000))
    clf_gb = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300,
                                            min_samples_leaf=20, random_state=0)
    lines += ["", "Rotation player (3000+ minutes in 4 seasons), AUC:"]
    rotation = {}
    if test["rotation_player"].nunique() == 2:
        rotation["draft_slot"] = roc_auc_score(test.rotation_player, test.draft_slot_score)
        lines.append(f"  draft slot: {rotation['draft_slot']:.3f}")
        for name, c in (("logistic", clf_lr), ("gbm", clf_gb)):
            c.fit(X_tr, train["rotation_player"])
            test[f"p_rotation_{name}"] = c.predict_proba(X_te)[:, 1]
            rotation[name] = roc_auc_score(test.rotation_player, test[f"p_rotation_{name}"])
            lines.append(f"  {name}: {rotation[name]:.3f}")

    # Where did the model and NBA teams disagree most, and who was right?
    test["model_pred"] = test[f"pred_{best}"]
    test["model_rank"] = test.groupby("draft_year")["model_pred"].rank(ascending=False)
    test["actual_rank"] = test.groupby("draft_year")[TARGET].rank(ascending=False)
    test["pick_rank"] = test.groupby("draft_year")["pick"].rank()
    test["model_minus_pick"] = test["pick_rank"] - test["model_rank"]  # positive = model liked him more
    cols = ["draft_year", "pick", "nba_name", "team", "yr", "pick_rank", "model_rank", "actual_rank",
            "model_pred", TARGET, "vorp_4yr", "nba_minutes_4yr", "model_minus_pick"]
    test[cols].sort_values(["draft_year", "pick"]).to_csv(OUTPUTS / "test_predictions.csv", index=False)
    dis = test.reindex(test["model_minus_pick"].abs().sort_values(ascending=False).index)
    dis[cols].head(30).to_csv(OUTPUTS / "biggest_disagreements.csv", index=False)

    # Refit the better model on all labeled drafts for the live board.
    final = models[best].fit(df[feats], fwd(df[TARGET]))
    age_by_class = df.groupby("class_num")["draft_age"].median().to_dict() if "draft_age" in feats else {}
    with open(OUTPUTS / "model.pkl", "wb") as f:
        pickle.dump({"model": final, "features": feats, "age_by_class": age_by_class, "name": best,
                     "transform": VALUE_TRANSFORM}, f)
    lines += ["", f"Saved {best} model for the big board, features: {len(feats)}"]

    # Machine-readable results for the website.
    (OUTPUTS / "metrics.json").write_text(json.dumps({
        "target": TARGET, "best_model": best,
        "train_drafts": [min(TRAIN_DRAFTS), max(TRAIN_DRAFTS)], "test_drafts": [min(TEST_DRAFTS), max(TEST_DRAFTS)],
        "n_train": len(train), "n_test": len(test),
        "rank_correlation": {k: round(v, 3) for k, v in scores.items()},
        "rotation_auc": {k: round(v, 3) for k, v in rotation.items()},
    }, indent=2))

    text = "\n".join(lines)
    (OUTPUTS / "metrics.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
