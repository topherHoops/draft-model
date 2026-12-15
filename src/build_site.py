"""Build the project website from the latest model outputs.

Usage:
    python build_site.py
    open ../docs/index.html      # preview it in your browser

Reads the newest outputs/big_board_*.csv plus metrics.json, draft_prob.json,
espn.json and biggest_disagreements.csv, and writes one self-contained page to docs/index.html
(GitHub Pages can publish straight from the docs folder).
Rerun it whenever you refresh the board.

Edit SITE below with your name and links before publishing.
"""
import json
import re

import pandas as pd

from config import BIG_DISCOUNT, OUTPUTS, PROCESSED, ROOT, SHRINK_GAMES, VALUE_TRANSFORM
from features import FEATURES
from fetch_espn import player_key

SITE = {
    "name": "Chris Galaviz",
    "links": [
        # {"label": "LinkedIn", "url": "https://www.linkedin.com/in/your-profile"},
        # {"label": "Resume", "url": "resume.pdf"},
    ],
    "repo": "",  # e.g. "https://github.com/yourname/draft-model"
}
BOARD_ROWS = 300  # how many players to put on the site


def latest_board() -> tuple[pd.DataFrame, str]:
    boards = sorted(OUTPUTS.glob("big_board_*.csv"))
    if not boards:
        raise SystemExit("No big board found. Run big_board.py first.")
    path = boards[-1]
    date = re.search(r"(\d{4}-\d{2}-\d{2})", path.name).group(1)
    return pd.read_csv(path).head(BOARD_ROWS), date


def records(df: pd.DataFrame) -> list[dict]:
    # NaN isn't valid JSON, so turn it into null.
    return json.loads(df.to_json(orient="records"))


def main():
    board, date = latest_board()
    board["key"] = [player_key(n, t) for n, t in zip(board.player_name, board.team)]
    metrics_path = OUTPUTS / "metrics.json"
    if not metrics_path.exists():
        raise SystemExit("No metrics.json. Rerun train.py (the updated version writes it).")
    metrics = json.loads(metrics_path.read_text())
    prob_path = OUTPUTS / "draft_prob.json"
    draft_prob = json.loads(prob_path.read_text()) if prob_path.exists() else None
    dis = pd.read_csv(OUTPUTS / "biggest_disagreements.csv").head(12)
    # Value scale for the explainer: average outcome by draft range, from the real data.
    scale = []
    md_path = PROCESSED / "model_data.csv"
    if md_path.exists():
        md = pd.read_csv(md_path)
        if "vorp_floor_4yr" in md:
            bins = pd.cut(md.pick, [0, 5, 10, 20, 30, 60], labels=["Picks 1-5", "Picks 6-10", "Picks 11-20", "Picks 21-30", "Second round"])
            g = md.groupby(bins, observed=True)["vorp_floor_4yr"].agg(["mean", "size"])
            scale = [{"range": str(k), "value": round(float(r["mean"]), 2), "n": int(r["size"])} for k, r in g.iterrows()]

    rob_path = OUTPUTS / "robustness.json"
    robustness = json.loads(rob_path.read_text()) if rob_path.exists() else []
    espn_path = OUTPUTS / "espn.json"
    espn = json.loads(espn_path.read_text()) if espn_path.exists() else {}
    if not espn:
        print("Note: no espn.json, so no team links, games or mock draft. Run fetch_espn.py first.")

    data = {
        "site": SITE,
        "board_date": pd.Timestamp(date).strftime("%B %-d, %Y"),
        "board": records(board),
        "metrics": metrics,
        "draft_prob": draft_prob,
        "disagreements": records(dis),
        "espn": espn,
        "robustness": robustness,
        "method": {"features": FEATURES, "shrink_games": SHRINK_GAMES, "value_scale": scale,
                   "big_discount": BIG_DISCOUNT, "value_transform": VALUE_TRANSFORM},
    }
    # Escape "</" so player names can never close the script tag early.
    payload = json.dumps(data).replace("</", "<\\/")
    html = (ROOT / "site_template.html").read_text(encoding="utf-8")
    html = html.replace("__DATA__", payload).replace("__TITLE__", f"2027 NBA Draft Big Board | {SITE['name']}")

    out_dir = ROOT / "docs"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "index.html").write_text(html, encoding="utf-8")
    print(f"Built docs/index.html with {len(board)} players (board from {date}).")
    print("Preview: open ../docs/index.html")


if __name__ == "__main__":
    main()
