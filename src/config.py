"""Shared settings for the college-to-NBA draft model."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
for p in (RAW, PROCESSED, OUTPUTS):
    p.mkdir(parents=True, exist_ok=True)

# Draft classes used for modeling. 2022 is the last class with four full
# NBA seasons finished (2022-23 through 2025-26).
FIRST_DRAFT = 2010
LAST_DRAFT = 2022

# Time-based split: train on older drafts, test on newer ones.
TRAIN_DRAFTS = range(2010, 2019)   # 2010-2018
TEST_DRAFTS = range(2019, 2023)    # 2019-2022

# Outcome window: the first N NBA seasons after the draft.
OUTCOME_SEASONS = 4
# Primary target. Each season's VORP is floored at 0 so a below-replacement rookie
# who plays a lot isn't ranked below one who never plays. Raw "vorp_4yr" is kept for comparison.
TARGET = "vorp_floor_4yr"
ROTATION_MINUTES = 3000  # total minutes in first 4 seasons to count as a "rotation player"

# Current college season for the live big board (2026-27 season = 2027).
CURRENT_SEASON = 2027
BOARD_MIN_GAMES = 5
BOARD_MIN_MINUTES_PCT = 40.0  # Barttorvik Min% (share of team minutes)
# Early-season shrinkage: a player's current stats get weight games / (games + SHRINK_GAMES),
# and the rest goes to the typical full-season line for his class and recruiting tier.
# At 10, stats count 50% after 10 games and about 75% after 30.
SHRINK_GAMES = 10
# Apply the same blending to the historical training data?
#   "none"  train on players' actual college stats (original behavior)
#   "short" blend only seasons under SHORT_SEASON_GAMES games (e.g. James Wiseman's 3 games)
#   "all"   blend every season, exactly like the board does for current players
# Run games_check.py to see which one predicts best before changing this.
TRAINING_SHRINK = "short"
SHORT_SEASON_GAMES = 15

# How the value model is trained. "log" trains on log(1 + VORP), which keeps a few star
# outcomes from dominating (more accurate in target_check.py). "raw" is the original.
VALUE_TRANSFORM = "log"

# International players (birthplace outside the US on ESPN) usually have placeholder
# recruiting ratings on Barttorvik (often 99). Their rating is replaced with this neutral
# value unless data/current_overrides.csv gives one.
INTL_REC_DEFAULT = 90.0

# Discount on projected value for bigs (6-9 and up), to correct the modern-era lean the
# model can't learn on its own. 1.0 = no discount. Set from calibrate_bigs.py.
BIG_DISCOUNT = 1.0
BIG_INCHES = 81

# Be polite to Basketball Reference: it blocks clients above ~20 requests/minute.
BREF_SLEEP_SECONDS = 4.0
USER_AGENT = "Mozilla/5.0 (personal research project; draft model)"
