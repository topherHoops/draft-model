# College-to-NBA Draft Model

**Question:** Using only what's known on draft night, can a model rank college prospects closer to how their NBA careers actually turned out than NBA teams did with the draft order?

## Target definition

The primary target is **floored VORP over a player's first 4 NBA seasons** (`vorp_floor_4yr`): each season's VORP is set to 0 if it was negative, then the four seasons are summed.

- **Why VORP:** it rewards both quality and playing time.
- **Why floor it:** the first version used raw VORP, and draft slot correlated with it at only 0.24, versus 0.67 with minutes. About 42% of players had negative 4-year VORP, often high picks playing heavy minutes on rebuilding teams (RJ Barrett, James Wiseman). Raw VORP ranked those players below second-rounders who never played, which penalizes teams for playing their picks. A below-replacement season is worth about as much as not playing, since a team could swap in a replacement-level player, so it counts as 0.
- **Why not minutes:** teams give high picks minutes partly because they drafted them high, so draft slot would look good on minutes for partly circular reasons.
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
python pull_ages.py           # birthdates for age on draft night (~50 min, resumable)
python build_dataset.py       # rerun to add ages
python train.py               # stage 2: value if drafted; writes outputs/metrics.txt
python train_draft_prob.py    # stage 1: chance of being drafted at all
python robustness.py          # same comparison on 4 other outcomes, with bootstrap ranges

Experiments (each compares a change against the current model, leave-one-draft-out):
python position_check.py      # is the model biased by height? does height-relative scoring fix it?
python shooting_check.py      # do three-point signals for bigs help?
python games_check.py         # does blending short college seasons (Wiseman's 3 games) help?
python bigs_check.py          # is the model overrating bigs in the modern era?
python era_check.py           # can recency or a "modern big" signal fix it? (no)
python target_check.py        # log value or class-rank training targets
python calibrate_bigs.py      # calibrates BIG_DISCOUNT for modern bigs

Current players: data/current_overrides.csv holds real birthdates (and optional recruiting
ratings) for current players. International players are flagged from their ESPN birthplace and
get INTL_REC_DEFAULT instead of Barttorvik's placeholder rating.
python big_board.py           # live 2027 board
python fetch_espn.py          # ESPN team links, schedules, NBA standings, bios and game logs (~1 min)
python build_site.py          # website in docs/index.html
```

To refresh the board during the season, run `python pull_barttorvik.py 2027` after deleting `data/raw/barttorvik_2027.csv`, then run `python big_board.py`. Each run saves a dated file, so you build a history of how the board moved.

## Two-stage big board

The value model (`train.py`) only learns from drafted players, so on its own it treats every productive unrated college player like the rare ones who made it. The first board showed exactly that: unrated players from mid-major schools filled the top 25. Stage 1 (`train_draft_prob.py`) fixes this by training on every qualifying college player-season, labeled drafted or not. The board ranks players by:

**board score = P(drafted) x expected value if drafted**

## Refreshing the board

The site doesn't update itself. To refresh it:

1. Download this season's stats in your browser: https://barttorvik.com/getadvstats.php?year=2027&csv=1 (Barttorvik blocks scripts, so this step is manual).
2. Run `python refresh.py`. It imports the download, rescores the board, pulls fresh ESPN data and rebuilds the site.
3. Push the `docs` folder to GitHub to publish.

The models don't need retraining for a refresh; only rerun `train.py` and `train_draft_prob.py` when the historical data or features change.

## Nightly updates

`bash install_nightly.sh` sets the Mac to run `src/nightly.py` every night at 11:59 PM: it opens the Barttorvik download in your browser, runs `refresh.py`, and pushes the `docs` folder to GitHub if the project is a repo. Logs go to `logs/nightly.log`. Turn it off with `bash install_nightly.sh remove`.

The Mac has to be awake, plugged in and logged in at 11:59 PM. If it's asleep, the update runs as soon as it wakes. The first run may ask for permission to read your Downloads folder, so do a test run while you're at the computer (`launchctl start com.draftmodel.nightly`).

## Website

`python build_site.py` turns the latest outputs into one page at `docs/index.html`, in tabs: the big board (searchable, sortable, with a stat legend, ESPN team links and expandable player stats), a mock draft using current NBA standings, upcoming games for the top 10, model vs. draft results, and a write-up. Clicking a player shows his last 5 games, and every player has a profile page (`#player/<name>-<school>`) with his bio, season averages, the model's view, his mock draft slot and full game log. Game logs cover the top 100 players (`PROFILE_PLAYERS` in fetch_espn.py). Edit the `SITE` settings at the top of `build_site.py` with your name and links. Rerun it after every board refresh.

To publish for free on GitHub Pages: push the project to a GitHub repo, then in the repo go to Settings, then Pages, and set the source to the `main` branch and the `/docs` folder.

## Things to check on the first real run

1. **Barttorvik columns.** The CSV export has no headers, so the column order in `BART_COLS` comes from community documentation. If `pull_barttorvik.py` prints `CHECK FAILED`, compare a row against the player's page on barttorvik.com and fix the list.
2. **Unmatched players.** Names differ between sites (nicknames, suffixes, transfers). Fix them in `data/manual_matches.csv` using the Barttorvik spelling and season, then rerun `build_dataset.py`. Expect to fix a few dozen.
3. **If Barttorvik blocks the script,** download each season in your browser from `https://barttorvik.com/getadvstats.php?year=YEAR&csv=1` and save it as `data/raw/barttorvik_YEAR.csv`.

## Known limitations (the next steps)

- **Undrafted players are excluded.** This makes the question "among players teams drafted, who did they get wrong?" Adding undrafted players who made the NBA, like Fred VanVleet, is a good v2.
- **Age on the live board is estimated.** The model trains on real age on draft night (birthdates from `pull_ages.py`), but current college players don't have birthdates in the data yet, so the board estimates their age from class year. Adding real birthdates for current prospects is the next upgrade.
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
