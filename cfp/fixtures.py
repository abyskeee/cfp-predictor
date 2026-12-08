"""SYNTHETIC fixture data for testing the pipeline without an API key.

Nothing here is real. Scores come from made-up team strengths, so any model
accuracy measured on this data says nothing about real college football.
It exists only so every step (features, backtest, simulation) can run and be tested.
The 12 real playoff teams are included by name so the bracket code can run,
but their fixture games and results are invented.
"""

import numpy as np
import pandas as pd

from cfp import config

FIXTURE_LABEL = "FIXTURE_SYNTHETIC_NOT_REAL"


def make_fixture_data(seeds, first_season=config.FIRST_SEASON, last_season=config.CURRENT_SEASON,
                      seed=7):
    rng = np.random.default_rng(seed)
    playoff = seeds.sort_values("seed")
    fbs = playoff["team"].tolist() + [f"Fixture FBS {i:03d}" for i in range(1, 119)]
    fcs = [f"Fixture FCS {i:02d}" for i in range(1, 31)]

    lat = rng.uniform(27, 47, len(fbs) + len(fcs))
    lon = rng.uniform(-122, -72, len(fbs) + len(fcs))
    lat[:12], lon[:12] = playoff["campus_lat"].to_numpy(), playoff["campus_lon"].to_numpy()
    teams = pd.DataFrame({"team": fbs + fcs, "classification": ["fbs"] * len(fbs) + ["fcs"] * len(fcs),
                          "lat": lat, "lon": lon})
    home_venue = {t: i + 1 for i, t in enumerate(teams["team"])}
    venues = pd.DataFrame({"venue_id": list(home_venue.values()), "venue_lat": lat, "venue_lon": lon})
    bowl_ids = list(range(9001, 9041))
    venues = pd.concat([venues, pd.DataFrame({
        "venue_id": bowl_ids, "venue_lat": rng.uniform(26, 40, 40), "venue_lon": rng.uniform(-120, -78, 40)})])

    strength = {t: rng.normal(0, 10) for t in fbs} | {t: rng.normal(-22, 6) for t in fcs}
    rows, game_id = [], 1

    def play(season, week, season_type, kickoff, home, away, neutral, venue_id):
        nonlocal game_id
        margin = strength[home] - strength[away] + (0 if neutral else 2.8) + rng.normal(0, 14)
        total = max(rng.normal(54, 12), 10)
        hp, ap = round(max(0, (total + margin) / 2)), round(max(0, (total - margin) / 2))
        if hp == ap:
            hp += 3 if rng.random() < 0.5 else 0
            ap += 0 if hp != ap else 3
        rows.append({
            "game_id": game_id, "season": season, "week": week, "season_type": season_type,
            "kickoff_utc": kickoff, "time_tbd": False, "completed": True, "neutral_site": neutral,
            "venue_id": venue_id, "venue_name": f"Fixture venue {venue_id}",
            "home_team": home, "away_team": away,
            "home_class": "fbs" if home in fbs else "fcs", "away_class": "fbs" if away in fbs else "fcs",
            "home_points": hp, "away_points": ap, "notes": FIXTURE_LABEL,
        })
        game_id += 1

    for season in range(first_season, last_season + 1):
        for t in strength:  # strengths drift between seasons
            strength[t] = 0.75 * strength[t] + rng.normal(0, 5) + (0 if t in fbs else -5.5)
        if season == last_season:  # make the fixture playoff teams plausibly strong
            for k, t in enumerate(playoff["team"]):
                strength[t] = 20 - k * 0.8 + rng.normal(0, 2)
        opener = pd.Timestamp(f"{season}-08-31 16:00", tz="UTC")
        for week in range(1, 14):
            order = list(rng.permutation(fbs))
            day = opener + pd.Timedelta(weeks=week - 1)
            if week <= 2:  # early-season FBS vs FCS games
                for opp in rng.choice(fcs, 10, replace=False):
                    play(season, week, "regular", day + pd.Timedelta(hours=int(rng.choice([0, 3, 7]))),
                         order[-1], opp, False, home_venue[order[-1]])
                    order.pop()
            for i in range(0, len(order) - 1, 2):
                home, away = order[i], order[i + 1]
                neutral = rng.random() < 0.03
                play(season, week, "regular", day + pd.Timedelta(hours=int(rng.choice([0, 3, 7]))),
                     home, away, neutral, int(rng.choice(bowl_ids)) if neutral else home_venue[home])
        if season < last_season:  # bowl games between the stronger teams
            top = sorted(fbs, key=lambda t: -strength[t])[:70]
            rng.shuffle(top)
            for i in range(35):
                day = pd.Timestamp(f"{season}-12-20 20:00", tz="UTC") + pd.Timedelta(days=int(i % 15))
                play(season, 17, "postseason", day, top[2 * i], top[2 * i + 1], True, bowl_ids[i])

    games = pd.DataFrame(rows)
    games["kickoff_utc"] = pd.to_datetime(games["kickoff_utc"], utc=True)
    return games, teams, venues
