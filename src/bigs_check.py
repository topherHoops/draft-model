"""Is the model overrating big men in the modern NBA specifically?

Usage:
    python bigs_check.py        # after build_dataset.py and big_board.py

The earlier position check averaged 2010-2022. If bigs were fine to draft early in
that window but overrated later (spacing era), the average hides it. This splits
the history into two eras and compares the current board with history.

Rank gap = actual rank minus predicted rank within the draft class.
    Positive = ranked too high (overrated).
"""
import re
import warnings

import pandas as pd

from config import OUTPUTS, PROCESSED, SHORT_SEASON_GAMES, SHRINK_GAMES, TARGET, TRAINING_SHRINK
from features import FEATURES, shrink_stats
from position_check import GROUPS, height_group, predict_all
from priors import load_priors

warnings.filterwarnings("ignore", category=UserWarning)
ERAS = [("2010-2015 drafts", range(2010, 2016)), ("2016-2022 drafts", range(2016, 2023))]
TOP_N = 14  # lottery-sized slice of each class


def inches(ht: str):
    m = re.match(r"^(\d)-(\d{1,2})$", str(ht))
    return int(m.group(1)) * 12 + int(m.group(2)) if m else None


def main():
    df = pd.read_csv(PROCESSED / "model_data.csv")
    if TRAINING_SHRINK != "none":
        only = pd.to_numeric(df["gp"], errors="coerce") < SHORT_SEASON_GAMES if TRAINING_SHRINK == "short" else None
        df = shrink_stats(df, load_priors(), SHRINK_GAMES, only=only)
    df["hgroup"] = df["height_in"].map(height_group)
    df = df.dropna(subset=["hgroup"]).copy()
    feats = [f for f in FEATURES if f in df.columns]
    df["pred"] = predict_all(df, feats, relative=False)

    g = df.groupby("draft_year")
    df["actual_rank"] = g[TARGET].rank(ascending=False)
    df["model_rank"] = g["pred"].rank(ascending=False)
    df["pick_rank"] = g["pick"].rank()
    df["gap_model"] = df["actual_rank"] - df["model_rank"]
    df["gap_draft"] = df["actual_rank"] - df["pick_rank"]
    big = GROUPS[2][0]

    lines = ["Rank gap for bigs (6-9 and up) by era. Positive = overrated.", ""]
    rows = []
    for name, years in ERAS:
        d = df[df.draft_year.isin(years)]
        b = d[d.hgroup == big]
        rows.append({
            "era": name, "bigs": len(b),
            "model gap": round(b.gap_model.mean(), 2), "draft gap": round(b.gap_draft.mean(), 2),
            f"bigs in model top {TOP_N}": f"{(d[d.model_rank <= TOP_N].hgroup == big).mean():.0%}",
            f"bigs in actual top {TOP_N}": f"{(d[d.actual_rank <= TOP_N].hgroup == big).mean():.0%}",
            f"bigs in draft top {TOP_N}": f"{(d[d.pick_rank <= TOP_N].hgroup == big).mean():.0%}",
        })
    lines.append(pd.DataFrame(rows).set_index("era").to_string())

    boards = sorted(OUTPUTS.glob("big_board_*.csv"))
    if boards:
        board = pd.read_csv(boards[-1])
        board["h"] = board["ht"].map(inches)
        for n in (TOP_N, 30):
            share = (board.head(n)["h"] >= GROUPS[2][1]).mean()
            lines.append(f"\nCurrent board: bigs are {share:.0%} of the top {n}.")
        bigs_top = board[board["h"] >= GROUPS[2][1]].head(12)
        lines.append("\nBigs on the current board:")
        lines.append(bigs_top[["rank", "player_name", "team", "yr", "ht", "gp", "bpm", "blk_per", "rec_score",
                               "p_drafted", "value_if_drafted"]].to_string(index=False))

    text = "\n".join(lines)
    (OUTPUTS / "bigs_check.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
