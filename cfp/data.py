"""Turn raw CFBD responses into tidy pandas DataFrames, and describe coverage.

Every game ends up as one row with the same columns, whether it came from
the real API or from the synthetic fixture generator (see fixtures.py).
"""

import pandas as pd

from cfp import config

GAME_COLUMNS = [
    "game_id", "season", "week", "season_type", "kickoff_utc", "time_tbd",
    "completed", "neutral_site", "venue_id", "venue_name",
    "home_team", "away_team", "home_class", "away_class",
    "home_points", "away_points", "notes",
]


def _pick(record, *keys, default=None):
    """CFBD has used both camelCase and snake_case names. Return the first key present."""
    for key in keys:
        if key in record and record[key] is not None:
            return record[key]
    return default


def normalize_games(raw_games):
    rows = []
    for g in raw_games:
        rows.append({
            "game_id": _pick(g, "id"),
            "season": _pick(g, "season"),
            "week": _pick(g, "week"),
            "season_type": _pick(g, "seasonType", "season_type"),
            "kickoff_utc": _pick(g, "startDate", "start_date"),
            "time_tbd": bool(_pick(g, "startTimeTBD", "start_time_tbd", default=False)),
            "completed": bool(_pick(g, "completed", default=False)),
            "neutral_site": bool(_pick(g, "neutralSite", "neutral_site", default=False)),
            "venue_id": _pick(g, "venueId", "venue_id"),
            "venue_name": _pick(g, "venue"),
            "home_team": _pick(g, "homeTeam", "home_team"),
            "away_team": _pick(g, "awayTeam", "away_team"),
            "home_class": _pick(g, "homeClassification", "home_division", "homeDivision"),
            "away_class": _pick(g, "awayClassification", "away_division", "awayDivision"),
            "home_points": _pick(g, "homePoints", "home_points"),
            "away_points": _pick(g, "awayPoints", "away_points"),
            "notes": _pick(g, "notes"),
        })
    df = pd.DataFrame(rows, columns=GAME_COLUMNS)
    df["kickoff_utc"] = pd.to_datetime(df["kickoff_utc"], utc=True, errors="coerce")
    return df


def normalize_teams(raw_teams):
    rows = []
    for t in raw_teams:
        loc = t.get("location") or {}
        rows.append({
            "team": _pick(t, "school"),
            "classification": _pick(t, "classification", "division"),
            "lat": _pick(loc, "latitude"),
            "lon": _pick(loc, "longitude"),
            "stadium": _pick(loc, "name"),
            "city": ", ".join(x for x in [_pick(loc, "city"), _pick(loc, "state")] if x) or None,
        })
    return pd.DataFrame(rows).drop_duplicates("team")


def normalize_venues(raw_venues):
    rows = []
    for v in raw_venues:
        lat = _pick(v, "latitude")
        lon = _pick(v, "longitude")
        if lat is None and isinstance(v.get("location"), dict):  # older format: {x: lat, y: lon}
            lat, lon = v["location"].get("x"), v["location"].get("y")
        rows.append({"venue_id": _pick(v, "id"), "venue_lat": lat, "venue_lon": lon,
                     "venue_dome": _pick(v, "dome"), "venue_city": _pick(v, "city")})
    return pd.DataFrame(rows).drop_duplicates("venue_id")


def fetch_real_data(client, first_season=config.FIRST_SEASON, last_season=config.CURRENT_SEASON):
    """Download (or read from cache) games, teams and venues. Returns three DataFrames."""
    frames = []
    for season in range(first_season, last_season + 1):
        for season_type in ["regular", "postseason"]:
            raw = client.get("/games", year=season, seasonType=season_type, classification="fbs")
            frames.append(normalize_games(raw))
            print(f"  games {season} {season_type:<10} {len(raw):>5}")
    games = pd.concat(frames, ignore_index=True).drop_duplicates("game_id")
    teams = normalize_teams(client.get("/teams"))
    venues = normalize_venues(client.get("/venues"))
    return games, teams, venues


def attach_locations(games, teams, venues):
    """Add venue and team-home coordinates so travel distance can be computed."""
    games = games.merge(venues[["venue_id", "venue_lat", "venue_lon"]], on="venue_id", how="left")
    home = teams.rename(columns={"team": "home_team", "lat": "home_lat", "lon": "home_lon"})
    away = teams.rename(columns={"team": "away_team", "lat": "away_lat", "lon": "away_lon"})
    games = games.merge(home[["home_team", "home_lat", "home_lon"]], on="home_team", how="left")
    games = games.merge(away[["away_team", "away_lat", "away_lon"]], on="away_team", how="left")
    return games


def usable_games(games):
    """Completed games with a final score and a kickoff timestamp, sorted chronologically."""
    done = games[
        games["completed"]
        & games["home_points"].notna()
        & games["away_points"].notna()
        & games["kickoff_utc"].notna()
    ].copy()
    done["home_points"] = done["home_points"].astype(int)
    done["away_points"] = done["away_points"].astype(int)
    done = done[done["home_points"] != done["away_points"]]  # no ties since 1996, but be safe
    return done.sort_values(["kickoff_utc", "game_id"]).reset_index(drop=True)


def coverage_report(games):
    """One row per season: how many games, and how complete each field is."""
    g = games.copy()
    g["has_score"] = g["home_points"].notna() & g["away_points"].notna()
    g["has_kickoff_time"] = g["kickoff_utc"].notna() & ~g["time_tbd"]
    g["has_venue"] = g["venue_id"].notna()
    g["has_venue_coords"] = g.get("venue_lat", pd.Series(index=g.index)).notna()
    g["is_postseason"] = g["season_type"] == "postseason"
    report = g.groupby("season").agg(
        games=("game_id", "count"),
        completed=("completed", "sum"),
        with_final_score=("has_score", "sum"),
        with_exact_kickoff_time=("has_kickoff_time", "sum"),
        with_venue_id=("has_venue", "sum"),
        with_venue_coordinates=("has_venue_coords", "sum"),
        neutral_site=("neutral_site", "sum"),
        postseason=("is_postseason", "sum"),
    )
    return report.reset_index()
