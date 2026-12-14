"""Sanity checks on the outcome variable. Run after build_dataset.py.

Usage:
    python check_target.py
"""
import pandas as pd
from scipy.stats import spearmanr

from config import PROCESSED

df = pd.read_csv(PROCESSED / "model_data.csv")

print("4-year VORP:")
print(f"  negative: {(df.vorp_4yr < 0).mean():.0%}   zero: {(df.vorp_4yr == 0).mean():.0%}   "
      f"positive: {(df.vorp_4yr > 0).mean():.0%}")
print(f"  never played an NBA minute: {(df.nba_minutes_4yr == 0).mean():.0%}")

print("\nAverage within-class rank correlation with draft slot:")
for col in ["vorp_floor_4yr", "vorp_4yr", "nba_minutes_4yr", "bpm_4yr"]:
    vals = [spearmanr(-g.pick, g[col], nan_policy="omit").correlation
            for _, g in df.groupby("draft_year") if len(g) > 5]
    print(f"  {col:<16} {pd.Series(vals).mean():.3f}")

print("\nAverage 4-year VORP by pick range:")
bins = pd.cut(df.pick, [0, 5, 10, 20, 30, 60], labels=["1-5", "6-10", "11-20", "21-30", "31-60"])
print(df.groupby(bins, observed=True)[["vorp_floor_4yr", "vorp_4yr", "nba_minutes_4yr"]].mean().round(1).to_string())

print("\nTop 3 picks, 2019-2021 (compare a few against Basketball Reference):")
cols = ["draft_year", "pick", "nba_name", "player_name", "team", "vorp_floor_4yr", "vorp_4yr", "nba_minutes_4yr", "bpm_4yr"]
print(df[(df.draft_year.between(2019, 2021)) & (df.pick <= 3)].sort_values(["draft_year", "pick"])[cols]
      .round(1).to_string(index=False))
