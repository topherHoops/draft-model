"""Pull ESPN data for the website: team pages and logos, upcoming games, NBA draft order.

Usage:
    python fetch_espn.py        # after big_board.py, before build_site.py (about a minute)

Writes outputs/espn.json with:
  teams      each board school's ESPN page link and logo
  schedules  upcoming games (and last result) for the top 10 players' teams
  players    ESPN bio and full game log for the top 100 players on the board
  nba_order  projected draft order from current NBA standings (worst record picks first)

Every part is optional. If ESPN is unreachable, the site still builds without it.
To fix a school that links to the wrong ESPN page, add a row to
data/espn_team_overrides.csv with columns bart_team,espn_id.
"""
import difflib
import json
import re
import time
from datetime import datetime, timezone

import pandas as pd
import requests

from config import OUTPUTS, PROCESSED, ROOT, USER_AGENT
from features import norm_name

BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball"
TEAMS_URL = BASE + "/teams?limit=1000"
SCHED_URL = BASE + "/teams/{id}/schedule"
NBA_URL = "https://site.api.espn.com/apis/v2/sports/basketball/nba/standings"
ROSTER_URL = BASE + "/teams/{id}/roster"
GAMELOG_URL = ("https://site.web.api.espn.com/apis/common/v3/sports/basketball/"
               "mens-college-basketball/athletes/{id}/gamelog")
TEAMS_CACHE = PROCESSED / "espn_teams.json"
PROFILE_PLAYERS = 100  # game logs and bios for this many players from the top of the board

# Barttorvik name (normalized) -> ESPN location (normalized), for names that differ.
ALIASES = {
    "connecticut": "uconn", "miami fl": "miami", "miami oh": "miami oh", "tennessee martin": "ut martin",
    "mississippi": "ole miss", "louisiana lafayette": "louisiana", "north carolina state": "nc state", "texas a&m corpus chris": "texas a&m corpus christi",
    "illinois chicago": "uic", "cal st bakersfield": "cal state bakersfield",
    "cal st fullerton": "cal state fullerton", "cal st northridge": "cal state northridge",
    "texas a&m commerce": "east texas a&m",
    "southeastern louisiana": "se louisiana", "louisiana monroe": "ul monroe",
    "fiu": "florida international", "liu": "long island university", "umkc": "kansas city",
    "detroit": "detroit mercy", "loyola md": "loyola maryland", "usc upstate": "south carolina upstate",
    "seattle": "seattle u", "nicholls state": "nicholls", "mcneese state": "mcneese",
    "grambling state": "grambling", "queens": "queens university", "appalachian state": "app state",
}


SESSION = requests.Session()
SESSION.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})


def get_json(url: str, timeout: int = 60, tries: int = 3) -> dict:
    """GET with retries. ESPN sometimes stalls; waiting and retrying usually works."""
    for attempt in range(1, tries + 1):
        try:
            r = SESSION.get(url, timeout=(10, timeout))
            r.raise_for_status()
            return r.json()
        except (requests.Timeout, requests.ConnectionError) as e:
            if attempt == tries:
                raise
            wait = 3 * attempt
            print(f"  ESPN slow to respond ({e.__class__.__name__}), retrying in {wait}s...")
            time.sleep(wait)


def norm(s: str) -> str:
    s = str(s).lower().replace("&amp;", "&")
    s = re.sub(r"\bst\.?$", "state", s.strip())          # "Michigan St." -> "michigan state"
    s = s.replace("st.", "st").replace("-", " ").replace("'", "").replace(".", "").replace("(", "").replace(")", "")
    return re.sub(r"\s+", " ", s).strip()


def logo_of(team: dict) -> str:
    logos = team.get("logos") or []
    for lg in logos:
        if "default" in (lg.get("rel") or []):
            return lg.get("href", "")
    return logos[0].get("href", "") if logos else ""


def link_of(team: dict) -> str:
    for ln in team.get("links") or []:
        rel = ln.get("rel") or []
        if "clubhouse" in rel and "desktop" in rel:
            return ln.get("href", "")
    return f"https://www.espn.com/mens-college-basketball/team/_/id/{team.get('id')}/{team.get('slug', '')}"


def load_espn_teams() -> list[dict]:
    if TEAMS_CACHE.exists() and time.time() - TEAMS_CACHE.stat().st_mtime < 7 * 86400:
        cached = json.loads(TEAMS_CACHE.read_text())
        if cached and "color" in cached[0]:
            return cached
    data = get_json(TEAMS_URL, timeout=120)  # large response (~1.5 MB)
    teams = [t["team"] for t in data["sports"][0]["leagues"][0]["teams"]]
    slim = [{"id": t.get("id"), "location": t.get("location", ""), "short": t.get("shortDisplayName", ""),
             "name": t.get("displayName", ""), "abbr": t.get("abbreviation", ""),
             "logo": logo_of(t), "url": link_of(t),
             "color": t.get("color") or "", "alt_color": t.get("alternateColor") or ""} for t in teams]
    TEAMS_CACHE.write_text(json.dumps(slim))
    return slim


def match_teams(bart_teams: list[str], espn: list[dict]) -> dict:
    by_key = {}
    for t in espn:  # later keys don't overwrite earlier, more specific ones
        for k in (t["location"], t["short"], t["abbr"]):
            by_key.setdefault(norm(k), t)
    locations = {norm(t["location"]): t for t in espn}

    overrides = {}
    opath = ROOT / "data" / "espn_team_overrides.csv"
    if opath.exists():
        o = pd.read_csv(opath, dtype=str)
        ids = {t["id"]: t for t in espn}
        overrides = {r.bart_team: ids.get(r.espn_id) for r in o.itertuples() if ids.get(r.espn_id)}

    out, missed = {}, []
    for bt in bart_teams:
        if bt in overrides:
            t = overrides[bt]
        else:
            key = ALIASES.get(norm(bt), norm(bt))
            t = locations.get(key) or by_key.get(key)
            if t is None:
                close = difflib.get_close_matches(key, list(locations), n=1, cutoff=0.88)
                t = locations[close[0]] if close else None
        if t is None:
            missed.append(bt)
            out[bt] = {"url": "https://www.espn.com/search/_/q/" + requests.utils.quote(bt), "logo": "", "espn_id": None}
        else:
            out[bt] = {"url": t["url"], "logo": t["logo"], "espn_id": t["id"], "espn_name": t["name"],
                       "color": t.get("color", ""), "alt_color": t.get("alt_color", "")}
    return out, missed


def team_schedule(espn_id: str) -> dict:
    data = get_json(SCHED_URL.format(id=espn_id))
    upcoming, last = [], None
    for ev in data.get("events", []):
        comp = (ev.get("competitions") or [{}])[0]
        status = (comp.get("status") or {}).get("type") or {}
        cs = comp.get("competitors") or []
        me = next((c for c in cs if str(c.get("team", {}).get("id")) == str(espn_id)), None)
        opp = next((c for c in cs if c is not me), None)
        if me is None or opp is None:
            continue
        tv = [b.get("media", {}).get("shortName") for b in comp.get("broadcasts") or []
              if (b.get("type") or {}).get("shortName") == "TV"]
        game = {
            "date": ev.get("date"),
            "opponent": opp["team"].get("shortDisplayName") or opp["team"].get("displayName"),
            "opp_logo": logo_of(opp["team"]),
            "where": "vs" if comp.get("neutralSite") else ("vs" if me.get("homeAway") == "home" else "at"),
            "neutral": bool(comp.get("neutralSite")),
            "tv": ", ".join(x for x in tv if x),
            "detail": status.get("shortDetail", ""),
        }
        if status.get("completed"):
            ms = float((me.get("score") or {}).get("value") or 0)
            os_ = float((opp.get("score") or {}).get("value") or 0)
            game["result"] = f"{'W' if ms > os_ else 'L'} {int(ms)}-{int(os_)}"
            last = game  # events are in date order, so this ends on the latest result
        elif status.get("state") in ("pre", "in"):
            upcoming.append(game)
    upcoming.sort(key=lambda g: g["date"] or "")
    return {"upcoming": upcoming[:3], "last": last}


def player_key(name: str, team: str) -> str:
    """Stable id used in the site's URLs, e.g. 'tyran-stokes-kansas'."""
    return re.sub(r"[^a-z0-9]+", "-", f"{name} {team}".lower()).strip("-")


def roster(espn_team_id: str) -> list[dict]:
    data = get_json(ROSTER_URL.format(id=espn_team_id))
    out = []
    for a in data.get("athletes", []):
        url = ""
        for ln in a.get("links") or []:
            rel = ln.get("rel") or []
            if "playercard" in rel and "desktop" in rel:
                url = ln.get("href", "")
        out.append({
            "espn_id": a.get("id"), "name": a.get("displayName") or a.get("fullName", ""),
            "jersey": a.get("jersey", ""), "position": (a.get("position") or {}).get("displayName", ""),
            "height": a.get("displayHeight", ""), "weight": a.get("displayWeight", ""),
            "hometown": (a.get("birthPlace") or {}).get("displayText", ""),
            "experience": (a.get("experience") or {}).get("displayValue", ""),
            "url": url or f"https://www.espn.com/mens-college-basketball/player/_/id/{a.get('id')}/{a.get('slug', '')}",
        })
    return out


def find_on_roster(name: str, players: list[dict]) -> dict | None:
    key = norm_name(name)
    by_key = {norm_name(p["name"]): p for p in players}
    if key in by_key:
        return by_key[key]
    close = difflib.get_close_matches(key, list(by_key), n=1, cutoff=0.85)
    if close:
        return by_key[close[0]]
    last = key.split()[-1] if key else ""
    same_last = [p for k, p in by_key.items() if k.split() and k.split()[-1] == last]
    return same_last[0] if len(same_last) == 1 else None


def game_log(athlete_id: str) -> list[dict]:
    data = get_json(GAMELOG_URL.format(id=athlete_id))
    labels = data.get("labels") or []
    events = data.get("events") or {}
    rows = {}
    for st in data.get("seasonTypes") or []:
        for cat in st.get("categories") or []:  # college logs are often split by month
            for ev in cat.get("events") or []:
                if ev.get("eventId") and ev.get("stats"):
                    rows[ev["eventId"]] = ev["stats"]
    games = []
    for eid, stats in rows.items():
        e = events.get(eid) or {}
        opp = e.get("opponent") or {}
        g = {"date": e.get("gameDate", ""), "at_vs": e.get("atVs", ""), "result": e.get("gameResult", ""),
             "score": e.get("score", ""), "opp": opp.get("displayName", ""), "opp_abbr": opp.get("abbreviation", ""),
             "opp_logo": opp.get("logo", "")}
        g.update(dict(zip(labels, stats)))
        games.append(g)
    games.sort(key=lambda g: g["date"], reverse=True)  # newest first
    return games


NBA_ABBR = {  # full name -> ESPN abbreviation (also used for ESPN logo URLs)
    "Atlanta Hawks": "ATL", "Boston Celtics": "BOS", "Brooklyn Nets": "BKN", "Charlotte Hornets": "CHA",
    "Chicago Bulls": "CHI", "Cleveland Cavaliers": "CLE", "Dallas Mavericks": "DAL", "Denver Nuggets": "DEN",
    "Detroit Pistons": "DET", "Golden State Warriors": "GS", "Houston Rockets": "HOU", "Indiana Pacers": "IND",
    "Los Angeles Clippers": "LAC", "LA Clippers": "LAC", "Los Angeles Lakers": "LAL", "Memphis Grizzlies": "MEM",
    "Miami Heat": "MIA", "Milwaukee Bucks": "MIL", "Minnesota Timberwolves": "MIN", "New Orleans Pelicans": "NO",
    "New York Knicks": "NY", "Oklahoma City Thunder": "OKC", "Orlando Magic": "ORL", "Philadelphia 76ers": "PHI",
    "Phoenix Suns": "PHX", "Portland Trail Blazers": "POR", "Sacramento Kings": "SAC", "San Antonio Spurs": "SA",
    "Toronto Raptors": "TOR", "Utah Jazz": "UTAH", "Washington Wizards": "WSH",
}


def order_from(teams: list[dict]) -> list[dict]:
    teams.sort(key=lambda x: (x["pct"], x["wins"]))  # worst record picks first
    order = []
    for rnd in (1, 2):
        for i, t in enumerate(teams, 1):
            order.append({**t, "pick": (rnd - 1) * len(teams) + i, "round": rnd})
    return order


def nba_draft_order_bref() -> list[dict]:
    """Backup: current standings from Basketball Reference."""
    from bs4 import BeautifulSoup
    from config import CURRENT_SEASON
    url = f"https://www.basketball-reference.com/leagues/NBA_{CURRENT_SEASON}_standings.html"
    r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=60)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")
    teams = []
    for tid in ("confs_standings_E", "confs_standings_W"):
        table = soup.find("table", id=tid)
        for tr in table.find("tbody").find_all("tr") if table else []:
            name_cell = tr.find(attrs={"data-stat": "team_name"})
            if name_cell is None or not name_cell.find("a"):
                continue
            name = name_cell.find("a").get_text(strip=True)
            w = int(tr.find(attrs={"data-stat": "wins"}).get_text(strip=True) or 0)
            l = int(tr.find(attrs={"data-stat": "losses"}).get_text(strip=True) or 0)
            abbr = NBA_ABBR.get(name, "")
            teams.append({"team": name, "abbr": abbr, "wins": w, "losses": l, "pct": w / max(w + l, 1),
                          "logo": f"https://a.espncdn.com/i/teamlogos/nba/500/{abbr.lower()}.png" if abbr else ""})
    if len(teams) < 30:
        raise RuntimeError(f"only found {len(teams)} teams")
    return order_from(teams)


def nba_draft_order() -> list[dict]:
    data = get_json(NBA_URL)
    teams = []
    for conf in data.get("children", []):
        for e in (conf.get("standings") or {}).get("entries", []):
            stats = {s.get("name"): s.get("value") for s in e.get("stats", [])}
            t = e.get("team", {})
            teams.append({"team": t.get("displayName"), "abbr": t.get("abbreviation"), "logo": logo_of(t),
                          "wins": int(stats.get("wins") or 0), "losses": int(stats.get("losses") or 0),
                          "pct": float(stats.get("winPercent") or 0)})
    return order_from(teams)


def main():
    boards = sorted(OUTPUTS.glob("big_board_*.csv"))
    if not boards:
        raise SystemExit("Run big_board.py first.")
    board = pd.read_csv(boards[-1]).head(300)
    result = {"fetched_at": datetime.now(timezone.utc).isoformat(timespec="minutes")}

    try:
        espn = load_espn_teams()
        teams, missed = match_teams(sorted(board.team.unique()), espn)
        result["teams"] = teams
        print(f"Linked {len(teams) - len(missed)} of {len(teams)} schools to ESPN.")
        if missed:
            print("  No ESPN match (links go to ESPN search instead): " + ", ".join(missed))
    except Exception as e:  # noqa: BLE001
        print(f"ESPN team list failed ({e.__class__.__name__}: {e}). Site will build without team links.")
        teams = {}

    schedules = {}
    for team in board.head(10).team.unique():
        tid = (teams.get(team) or {}).get("espn_id")
        if not tid:
            continue
        try:
            schedules[team] = team_schedule(tid)
            time.sleep(0.5)
        except Exception as e:  # noqa: BLE001
            print(f"  Schedule failed for {team}: {e.__class__.__name__}")
    result["schedules"] = schedules
    print(f"Got schedules for {len(schedules)} teams.")

    # Bios and game logs for the top of the board.
    players, rosters, not_found = {}, {}, []
    for p in board.head(PROFILE_PLAYERS).itertuples():
        tid = (teams.get(p.team) or {}).get("espn_id")
        if not tid:
            continue
        try:
            if tid not in rosters:
                rosters[tid] = roster(tid)
                time.sleep(0.3)
            a = find_on_roster(p.player_name, rosters[tid])
            if a is None:
                not_found.append(f"{p.player_name} ({p.team})")
                continue
            a = dict(a)
            a["games"] = game_log(a["espn_id"])
            players[player_key(p.player_name, p.team)] = a
            time.sleep(0.3)
        except Exception as e:  # noqa: BLE001
            print(f"  {p.player_name}: {e.__class__.__name__}, skipping")
    result["players"] = players
    print(f"Got bios and game logs for {len(players)} of the top {PROFILE_PLAYERS} players.")
    if not_found:
        print(f"  Not found on ESPN rosters ({len(not_found)}): " + ", ".join(not_found[:15]) +
              (" ..." if len(not_found) > 15 else ""))

    try:
        result["nba_order"] = nba_draft_order()
        print(f"Got NBA standings for {len(result['nba_order']) // 2} teams from ESPN.")
    except Exception as e:  # noqa: BLE001
        print(f"ESPN standings failed ({e.__class__.__name__}), trying Basketball Reference...")
        try:
            result["nba_order"] = nba_draft_order_bref()
            print(f"Got NBA standings for {len(result['nba_order']) // 2} teams from Basketball Reference.")
        except Exception as e2:  # noqa: BLE001
            print(f"Basketball Reference standings failed too ({e2}). Mock draft tab will be empty.")

    # If a section failed this run, keep what the last successful run saved.
    old_path = OUTPUTS / "espn.json"
    if old_path.exists():
        old = json.loads(old_path.read_text())
        for k in ("teams", "schedules", "players", "nba_order"):
            if not result.get(k) and old.get(k):
                result[k] = old[k]
                print(f"  Kept {k} from the last successful run.")
    (OUTPUTS / "espn.json").write_text(json.dumps(result, indent=1))
    print("Saved outputs/espn.json")


if __name__ == "__main__":
    main()
