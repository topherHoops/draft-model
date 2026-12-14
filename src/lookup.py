"""Explain how the board scores a player.

Usage:
    python lookup.py "Tyran Stokes"
    python lookup.py stokes            # partial names work

Shows his board rank out of every qualifying player, both stages of the score,
and which stats push his value up or down (for the ridge model).
"""
import sys

import pandas as pd

from big_board import score_current

query = " ".join(sys.argv[1:]).lower()
if not query:
    sys.exit('Usage: python lookup.py "Player Name"')

pool, model, feats = score_current()
hits = pool[pool.player_name.str.lower().str.contains(query, regex=False)]
if hits.empty:
    sys.exit(f"No qualifying player matches '{query}'. He may be below the games or minutes minimum in config.py.")

pool["value_rank"] = pool["value_if_drafted"].rank(ascending=False, method="first").astype(int)
pool["prob_rank"] = pool["p_drafted"].rank(ascending=False, method="first").astype(int)
n = len(pool)

for idx, p in hits.iterrows():
    p = pool.loc[idx]
    print(f"\n{p.player_name} ({p.team}, {p.yr}, {p.ht}), {int(p.gp)} games")
    print(f"  Board rank:           {p.board_rank} of {n}")
    print(f"  Chance of being drafted: {p.p_drafted:.0%}   (rank {p.prob_rank})")
    print(f"  Value if drafted:     {p.value_if_drafted:.2f}   (rank {p.value_rank})")

    # Ridge contributions: standardized stat x coefficient, relative to an average player.
    if hasattr(model, "named_steps") and "ridge" in model.named_steps:
        X = model.named_steps["simpleimputer"].transform(pool.loc[[idx], feats])
        z = model.named_steps["standardscaler"].transform(X)[0]
        contrib = pd.Series(z * model.named_steps["ridge"].coef_, index=feats)
        raw = pool.loc[idx, feats]
        print("  Biggest pushes on value (vs. an average drafted player):")
        print(f"    {'stat':<10} {'his':>7} {'used':>7}   push")
        for f in contrib.abs().sort_values(ascending=False).index[:8]:
            own = pool.loc[idx, f"raw_{f}"] if f"raw_{f}" in pool else raw[f]
            print(f"    {f:<10} {own:>7.2f} {raw[f]:>7.2f}   {contrib[f]:+.2f}")
        if "raw_bpm" in pool:
            print("  ('his' = actual stats so far, 'used' = after early-season shrinkage)")
