"""What-if brackets: put a different team in a playoff spot and re-simulate.

    python -m cfp simulate --swap "Boise State=USC"
    python -m cfp simulate --swap "Boise State=USC" --swap "Iowa=Ohio State"
    python -m cfp simulate --swap "BYU=Indiana"      # both already in: they trade seeds

"A=B" puts team B in team A's spot. If B is already in the bracket, A and B
trade places. A new team brings its own rating, campus and 2026 record; if it
takes a 5-8 seed it hosts its first-round game at its own stadium.
"""

import difflib
import re

import pandas as pd

from cfp import config
from cfp.bracket import _seeds_feeding


def parse_swaps(values):
    swaps = []
    for v in values or []:
        if v.count("=") != 1:
            raise SystemExit(f'--swap "{v}": use the form "Team in bracket=Team to put in", '
                             'for example --swap "Boise State=USC".')
        old, new = (x.strip() for x in v.split("="))
        if not old or not new:
            raise SystemExit(f'--swap "{v}": both team names are needed.')
        swaps.append((old, new))
    return swaps


# Common names that differ from CollegeFootballData.com's spelling
ALIASES = {
    "southern cal": "USC", "southern california": "USC", "miami (fl)": "Miami", "miami fl": "Miami",
    "miami florida": "Miami", "mississippi": "Ole Miss", "pitt": "Pittsburgh", "tamu": "Texas A&M",
    "texas a and m": "Texas A&M", "uconn": "UConn", "connecticut": "UConn", "ohio st": "Ohio State",
    "penn st": "Penn State", "michigan st": "Michigan State", "florida st": "Florida State",
    "boise st": "Boise State", "central florida": "UCF", "louisiana state": "LSU",
    "brigham young": "BYU", "southern methodist": "SMU", "texas christian": "TCU",
}


def _resolve(name, choices, what):
    """Match a team name to CFBD's spelling (case-insensitive), or stop with suggestions."""
    by_lower = {c.lower(): c for c in choices}
    key = " ".join(name.lower().replace(".", "").split())
    if key in by_lower:
        return by_lower[key]
    if ALIASES.get(key) in set(choices):
        return ALIASES[key]
    close = difflib.get_close_matches(name, list(choices), n=5, cutoff=0.5)
    hint = f" Did you mean: {', '.join(close)}?" if close else ""
    raise SystemExit(f'"{name}" is not {what}.{hint} Team names must match CollegeFootballData.com.')


def _text(v):
    return "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v)


def season_record(done, team, season=config.CURRENT_SEASON):
    g = done[(done["season"] == season) & ((done["home_team"] == team) | (done["away_team"] == team))]
    won = ((g["home_team"] == team) & (g["home_points"] > g["away_points"])) | \
          ((g["away_team"] == team) & (g["away_points"] > g["home_points"]))
    return f"{int(won.sum())}-{int((~won).sum())}"


def apply_swaps(seeds, games, swaps, teams, rated_teams, done):
    """Return (seeds, games, descriptions, changed_seeds) for the what-if bracket."""
    seeds, games = seeds.copy(), games.copy()
    original_host = {g["game_id"]: seeds.set_index("seed").loc[int(g["slot_a"].split(":")[1]), "team"]
                     for g in games[games["round"] == "first_round"].to_dict("records")}
    team_rows = teams.drop_duplicates("team").set_index("team")
    descriptions, changed = [], set()

    for old, new in swaps:
        old = _resolve(old, seeds["team"].tolist(), "in the bracket")
        new = _resolve(new, sorted(rated_teams), "a team with games in the data")
        if old == new:
            raise SystemExit(f'--swap "{old}={new}": that is the same team.')
        i_old = seeds.index[seeds["team"] == old][0]
        s_old = int(seeds.at[i_old, "seed"])
        if new in set(seeds["team"]):
            i_new = seeds.index[seeds["team"] == new][0]
            s_new = int(seeds.at[i_new, "seed"])
            cols = [c for c in seeds.columns if c != "seed"]
            row_old, row_new = seeds.loc[i_old, cols].copy(), seeds.loc[i_new, cols].copy()
            seeds.loc[i_old, cols], seeds.loc[i_new, cols] = row_new.values, row_old.values
            changed |= {s_old, s_new}
            descriptions.append(f"{new} and {old} trade places ({new} becomes the {s_old} seed, "
                                f"{old} the {s_new} seed)")
            continue
        if new not in team_rows.index or pd.isna(team_rows.at[new, "lat"]):
            raise SystemExit(f"No campus location for {new} in CFBD's team list, so travel can't be computed.")
        loc = team_rows.loc[new]
        seeds.loc[i_old, ["team", "record", "bid", "campus_lat", "campus_lon"]] = [
            new, season_record(done, new), f"What-if (replaces {old})", float(loc["lat"]), float(loc["lon"])]
        changed.add(s_old)
        descriptions.append(f"{new} replaces {old} as the {s_old} seed")

    # A 5-8 seed hosts on campus: move any first-round game whose host changed.
    team_info = seeds.set_index("seed")
    for idx, g in games[games["round"] == "first_round"].iterrows():
        host = team_info.loc[int(g["slot_a"].split(":")[1])]
        if host["team"] == original_host[g["game_id"]]:
            continue
        row = team_rows.loc[host["team"]].to_dict() if host["team"] in team_rows.index else {}
        games.loc[idx, ["venue_lat", "venue_lon"]] = [host["campus_lat"], host["campus_lon"]]
        games.loc[idx, "stadium"] = _text(row.get("stadium")) or f"{host['team']} home stadium"
        games.loc[idx, "city"] = _text(row.get("city"))
    return seeds, games, descriptions, changed


def keep_results(results, games, changed_seeds):
    """Drop finished-game results that the what-if bracket makes impossible."""
    by_id = {g["game_id"]: g for g in games.to_dict("records")}
    kept, dropped = {}, []
    for gid, winner in results.items():
        g = by_id[gid]
        feeds = _seeds_feeding(g["slot_a"], by_id) | _seeds_feeding(g["slot_b"], by_id)
        if feeds & changed_seeds:
            dropped.append(gid)
        else:
            kept[gid] = winner
    return kept, dropped


def slug(descriptions_or_swaps):
    text = "-".join(f"{new}-for-{old}" for old, new in descriptions_or_swaps)
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:80] or "scenario"
