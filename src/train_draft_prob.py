"""Stage 1: will this college player be drafted after this season?

Usage:
    python train_draft_prob.py      # after build_dataset.py and train.py
    python big_board.py

The value model (train.py) only learned from drafted players, so it has never
seen the thousands of productive college players who went undrafted. This model
trains on every qualifying college player-season, labeled drafted or not. The
big board multiplies the two:

    board score = P(drafted) x expected value if drafted

Two models compete (logistic regression and gradient boosting). The one with the
better average precision on the test seasons is kept. Gradient boosting can learn
sharp cutoffs, like nearly every top-25 recruit getting drafted.

Also saves "priors": the typical full-season stat line for each class year and
recruiting tier. The board uses them to shrink noisy early-season stats.

Draft age isn't available for undrafted players, so this stage uses class year.
"""
import json
import pickle

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from build_dataset import load_barttorvik
from config import (BOARD_MIN_GAMES, BOARD_MIN_MINUTES_PCT, OUTPUTS, PROCESSED,
                    TEST_DRAFTS, TRAIN_DRAFTS)
from features import FEATURES, STAT_FEATURES, rec_tier

FEATS = [f for f in FEATURES if f != "draft_age"]


def top60_share(df: pd.DataFrame, col: str) -> float:
    """Share of each season's drafted players that the model had in its top 60."""
    hits = [g.nlargest(60, col).drafted.sum() / max(g.drafted.sum(), 1) for _, g in df.groupby("season")]
    return sum(hits) / len(hits)


def main():
    seasons = list(TRAIN_DRAFTS) + list(TEST_DRAFTS)
    bart = load_barttorvik(seasons)
    pool = bart[(bart.gp >= BOARD_MIN_GAMES) & (bart.min_per >= BOARD_MIN_MINUTES_PCT)].copy()

    # A player-season is labeled 1 if it is the season right before he was drafted.
    drafted = pd.read_csv(PROCESSED / "model_data.csv")[["player_name", "season", "team"]]
    drafted["drafted"] = 1
    pool = pool.merge(drafted.drop_duplicates(), on=["player_name", "season", "team"], how="left")
    pool["drafted"] = pool["drafted"].fillna(0).astype(int)

    train = pool[pool.season.isin(TRAIN_DRAFTS)]
    test = pool[pool.season.isin(TEST_DRAFTS)].copy()

    models = {
        "logistic": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                  LogisticRegression(max_iter=3000)),
        "gbm": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=400,
                                              min_samples_leaf=40, random_state=0),
    }
    lines = [f"Player-seasons: train {len(train):,} ({train.drafted.sum()} drafted), "
             f"test {len(test):,} ({test.drafted.sum()} drafted)",
             f"Random guessing would score average precision {test.drafted.mean():.3f}", ""]
    scores, summary = {}, {}
    for name, m in models.items():
        m.fit(train[FEATS], train.drafted)
        test[f"p_{name}"] = m.predict_proba(test[FEATS])[:, 1]
        scores[name] = average_precision_score(test.drafted, test[f"p_{name}"])
        summary[name] = {"auc": round(roc_auc_score(test.drafted, test[f"p_{name}"]), 3),
                         "avg_precision": round(scores[name], 3),
                         "top60_share": round(top60_share(test, f"p_{name}"), 3)}
        lines.append(f"{name:<9} AUC {roc_auc_score(test.drafted, test[f'p_{name}']):.3f}   "
                     f"avg precision {scores[name]:.3f}   top-60 share {top60_share(test, f'p_{name}'):.0%}")
    best = max(scores, key=scores.get)
    lines.append(f"\nKeeping {best} for the board.")

    # Sanity check on the thing we care about: how often were elite recruits drafted, and
    # does the model know it?
    test["tier"] = rec_tier(test.rec_score)
    check = test[test.class_num == 1].groupby("tier", observed=True).agg(
        freshmen=("drafted", "size"), actually_drafted=("drafted", "mean"), model_says=(f"p_{best}", "mean"))
    lines += ["", "Freshmen by recruiting tier (test seasons):", check.round(2).to_string()]

    if best == "logistic":
        coefs = pd.Series(models[best][-1].coef_[0], index=FEATS).sort_values()
        lines += ["", "Strongest signals (standardized coefficients):"]
        lines += [f"  {k:<10} {v:+.2f}" for k, v in pd.concat([coefs.tail(5)[::-1], coefs.head(3)]).items()]

    # Priors for early-season shrinkage: typical full-season stats by class year and tier.
    pool["tier"] = rec_tier(pool.rec_score)
    priors = pool.groupby(["class_num", "tier"], observed=True)[STAT_FEATURES].mean()

    final = models[best].fit(pool[FEATS], pool.drafted)  # refit on all seasons for the board
    with open(OUTPUTS / "draft_prob_model.pkl", "wb") as f:
        pickle.dump({"model": final, "features": FEATS, "name": best, "priors": priors}, f)

    (OUTPUTS / "draft_prob.json").write_text(json.dumps({
        "best_model": best, "models": summary,
        "n_train": len(train), "n_train_drafted": int(train.drafted.sum()),
        "n_test": len(test), "n_test_drafted": int(test.drafted.sum()),
        "freshmen_by_tier": check.round(3).reset_index().astype({"tier": str}).to_dict("records"),
    }, indent=2))

    text = "\n".join(lines)
    (OUTPUTS / "draft_prob_metrics.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
