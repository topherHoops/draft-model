"""Update the board and website with the latest college stats, in one command.

Before running:
    Download this season's stats in your browser (Barttorvik blocks scripts):
    https://barttorvik.com/getadvstats.php?year=2027&csv=1
    Leave it in your Downloads folder.

Usage:
    python refresh.py

Runs: import_downloads -> big_board -> fetch_espn -> build_site.
It does not retrain the models; rerun train.py and train_draft_prob.py only when
the historical data or features change.
"""
import subprocess
import sys

STEPS = [
    ("Importing new Barttorvik downloads", "import_downloads.py", True),
    ("Scoring the board", "big_board.py", True),
    ("Getting ESPN links, games and NBA standings", "fetch_espn.py", False),
    ("Building the website", "build_site.py", True),
]

for label, script, required in STEPS:
    print(f"\n== {label} ==")
    code = subprocess.run([sys.executable, script]).returncode
    if code != 0:
        if required:
            sys.exit(f"\n{script} failed, so the refresh stopped. Fix the error above and run refresh.py again.")
        print(f"{script} had a problem; continuing without it.")

print("\nDone. Preview with: open ../docs/index.html")
print("To publish, push the updated docs folder to GitHub.")
