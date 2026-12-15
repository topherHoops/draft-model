"""Nightly update: download fresh stats, rebuild the board and site, and publish.

Runs on its own every night once install_nightly.sh is set up. You can also run it
by hand:
    python nightly.py

Steps:
1. Opens the Barttorvik download link in your normal browser (Barttorvik blocks
   scripts but allows browsers), then waits for the file to land in Downloads.
2. Runs refresh.py: import, score the board, ESPN data, build the site.
3. If the project is a GitHub repo, commits the docs folder and pushes, so the
   live site updates.

Everything is logged to logs/nightly.log.
"""
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from config import CURRENT_SEASON, ROOT

URL = f"https://barttorvik.com/getadvstats.php?year={CURRENT_SEASON}&csv=1"
DOWNLOADS = Path.home() / "Downloads"
WAIT_SECONDS = 120
LOG = ROOT / "logs" / "nightly.log"
LOG.parent.mkdir(exist_ok=True)


def log(msg: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def new_download(since: float) -> Path | None:
    try:
        files = [f for f in DOWNLOADS.iterdir()
                 if f.is_file() and any(k in f.name.lower() for k in ("trank", "getadvstats", "barttorvik"))
                 and not f.name.endswith((".crdownload", ".download", ".part"))
                 and f.stat().st_mtime >= since]
    except PermissionError:
        log("ERROR: no permission to read Downloads. See 'Downloads permission' in the README.")
        return None
    return max(files, key=lambda f: f.stat().st_mtime) if files else None


def download_stats() -> bool:
    start = time.time() - 5
    log(f"Opening {URL} in the default browser")
    subprocess.run(["open", URL], check=False)
    for _ in range(WAIT_SECONDS // 3):
        time.sleep(3)
        f = new_download(start)
        if f:
            time.sleep(2)  # let the browser finish writing
            log(f"Downloaded {f.name}")
            return True
    log(f"No new download after {WAIT_SECONDS}s. Continuing with the last stats on file.")
    return False


def publish() -> None:
    if not (ROOT / ".git").exists():
        log("Not a git repo yet, skipping publish.")
        return

    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)

    if not git("remote").stdout.strip():
        log("No GitHub remote set up, skipping publish.")
        return
    git("add", "docs")
    if git("diff", "--cached", "--quiet").returncode == 0:
        log("Site unchanged, nothing to publish.")
        return
    c = git("commit", "-m", f"Nightly board update {datetime.now():%Y-%m-%d}")
    if c.returncode != 0:
        log("git commit failed: " + (c.stderr or c.stdout).strip()[:300])
        return
    # Catch up with anything changed on GitHub's side first (e.g. a settings change),
    # otherwise the push is rejected.
    pull = git("pull", "--rebase", "--autostash")
    if pull.returncode != 0:
        git("rebase", "--abort")
        log("git pull failed, so nothing was pushed: " + (pull.stderr or pull.stdout).strip()[:300])
        return
    p = git("push")
    log("Published to GitHub." if p.returncode == 0 else "git push failed: " + p.stderr.strip()[:300])


def main():
    log("=== Nightly update starting ===")
    download_stats()
    r = subprocess.run([sys.executable, "refresh.py"], cwd=Path(__file__).parent, capture_output=True, text=True)
    with LOG.open("a") as f:
        f.write(r.stdout[-4000:] + (r.stderr[-2000:] if r.stderr else ""))
    if r.returncode != 0:
        log("Refresh failed; see output above. Site not published.")
        sys.exit(1)
    log("Refresh finished.")
    publish()
    log("=== Done ===")


if __name__ == "__main__":
    main()
