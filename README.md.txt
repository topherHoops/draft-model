# College-to-NBA Draft Model

**Question:** Using only what's known on draft night, can a model rank college prospects closer to how their NBA careers actually turned out than NBA teams did with the draft order?

## Target definition

The primary target is **VORP over a player's first 4 NBA seasons** (`vorp_4yr`).

- **Why VORP:** it rewards both quality and playing time. A good player who barely plays, or a bad player who plays a lot, both score low.
- **Why 4 seasons:** that covers a rookie contract and gives every draft class the same window, so older classes don't get credit for longer careers.
- **Players who never played count as 0.** They are real outcomes, not missing data.

The secondary target is **rotation player** (yes/no): 3,000+ NBA minutes in the first 4 seasons, about 750 minutes a season.

**Success metric:** the average Spearman rank correlation with `vorp_4yr`, computed within each draft class. The draft is a ranking problem, so the model is judged on ranking, and it is compared directly against draft slot.

## Data

| Source | What | Script |
|---|---|---|
| Barttorvik | College player season stats, 2009 to present | `pull_barttorvik.py` |
| Basketball Reference | Draft classes 2010-2022 and NBA advanced stats by season | `pull_bref.py` |

**Universe:** drafted players who played college basketball, 2010-2022 drafts. 2022 is the last class with four completed NBA seasons.

## Run it

```bash
pip install -r requirements.txt
cd src
python pull_barttorvik.py     # ~20 CSVs; check that "checks passed" prints for each year
python pull_bref.py           # ~30 pages, takes a few minutes on purpose
python build_dataset.py       # then open data/processed/unmatched.csv
python train.py               # writes outputs/metrics.txt and more
python big_board.py           # live 2027 board
```

To refresh the board during the season, run `python pull_barttorvik.py 2027` after deleting `data/raw/barttorvik_2027.csv`, then run `python big_board.py`. Each run saves a dated file, so you build a history of how the board moved.

## Things to check on the first real run

1. **Barttorvik columns.** The CSV export has no headers, so the column order in `BART_COLS` comes from community documentation. If `pull_barttorvik.py` prints `CHECK FAILED`, compare a row against the player's page on barttorvik.com and fix the list.
2. **Unmatched players.** Names differ between sites (nicknames, suffixes, transfers). Fix them in `data/manual_matches.csv` using the Barttorvik spelling and season, then rerun `build_dataset.py`. Expect to fix a few dozen.
3. **If Barttorvik blocks the script,** download each season in your browser from `https://barttorvik.com/getadvstats.php?year=YEAR&csv=1` and save it as `data/raw/barttorvik_YEAR.csv`.

## Known limitations (the next steps)

- **Undrafted players are excluded.** This makes the question "among players teams drafted, who did they get wrong?" Adding undrafted players who made the NBA, like Fred VanVleet, is a good v2.
- **Class year stands in for age.** Real age on draft night is one of the strongest known predictors. Adding birthdates from Basketball Reference college pages is the highest-value upgrade.
- **Only the final college season is used.** Year-over-year improvement probably matters.
- **No physical measurements yet** (wingspan, standing reach from the NBA Draft Combine).

## Project structure

```
src/
  config.py           years, splits, thresholds
  pull_barttorvik.py  college stats download + column checks
  pull_bref.py        draft classes + NBA seasons (cached, rate-limited)
  features.py         feature engineering and name cleaning
  build_dataset.py    outcomes + college-to-NBA matching
  train.py            time-based split, models vs draft slot, disagreement table
  big_board.py        scores current college players
data/raw/             cached downloads
data/processed/       model_data.csv, unmatched.csv
outputs/              metrics, predictions, model, big boards
```
