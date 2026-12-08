"""Pregame features built in one chronological pass over completed games.

How leakage is prevented: games are processed in kickoff order. For each game
we FIRST record the features from the current team state (built only from
earlier games), and only THEN update that state with the game's final score.
So a game's own result, and anything after it, can never reach its features.
"""

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from cfp import config

# Rolling-average defaults for teams with little history, as "pseudo-games"
DEFAULT_PF_PA = {"fbs": (28.0, 28.0), "other": (17.0, 38.0)}
PSEUDO_GAMES = 2


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km. Returns NaN if any coordinate is missing."""
    if any(v is None or (isinstance(v, float) and math.isnan(v)) for v in (lat1, lon1, lat2, lon2)):
        return float("nan")
    lat1, lon1, lat2, lon2 = map(math.radians, (lat1, lon1, lat2, lon2))
    a = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * math.asin(math.sqrt(a))


def elo_win_prob(elo_diff_with_hfa):
    return 1.0 / (1.0 + 10.0 ** (-np.asarray(elo_diff_with_hfa, dtype=float) / 400.0))


def _class_key(classification):
    return "fbs" if str(classification).lower() == "fbs" else "other"


@dataclass
class TeamState:
    """Everything we know about every team at a moment in time."""
    elo: dict = field(default_factory=dict)
    last_season: dict = field(default_factory=dict)
    recent: dict = field(default_factory=dict)  # team -> deque of (points_for, points_against)
    team_class: dict = field(default_factory=dict)

    def get_elo(self, team, classification, season, regress):
        # Use the division listed for this game, so a team that moved up from FCS counts
        # as FBS from then on; if a game lists none, keep the team's last known division.
        known = classification is not None and not (isinstance(classification, float) and math.isnan(classification))
        key = _class_key(classification) if known else self.team_class.get(team, "other")
        self.team_class[team] = key
        mean = config.ELO_MEAN if key == "fbs" else config.ELO_NEW_NON_FBS
        if team not in self.elo:
            self.elo[team] = mean
        elif self.last_season.get(team) != season:
            # New season: pull the rating part of the way back toward the mean
            self.elo[team] = mean + (1 - regress) * (self.elo[team] - mean)
        self.last_season[team] = season
        return self.elo[team]

    def rolling(self, team):
        """Average points for/against over recent games, shrunk toward a default."""
        default_pf, default_pa = DEFAULT_PF_PA[self.team_class.get(team, "other")]
        games = self.recent.get(team, ())
        n = len(games)
        pf = (sum(g[0] for g in games) + default_pf * PSEUDO_GAMES) / (n + PSEUDO_GAMES)
        pa = (sum(g[1] for g in games) + default_pa * PSEUDO_GAMES) / (n + PSEUDO_GAMES)
        return pf, pa

    def record_result(self, team, points_for, points_against, rolling_n):
        self.recent.setdefault(team, deque(maxlen=rolling_n)).append((points_for, points_against))


def travel_diff_km(neutral, venue_lat, venue_lon, home_lat, home_lon, away_lat, away_lon):
    """(away travel - home travel) in km; 0 when we cannot compute it reliably."""
    if not math.isnan(_f(venue_lat)) and not math.isnan(_f(venue_lon)):
        home_travel = haversine_km(home_lat, home_lon, venue_lat, venue_lon)
        away_travel = haversine_km(away_lat, away_lon, venue_lat, venue_lon)
    elif not neutral:  # true home game without venue coordinates: home team travels 0
        home_travel = 0.0
        away_travel = haversine_km(away_lat, away_lon, home_lat, home_lon)
    else:
        return 0.0
    diff = away_travel - home_travel
    return 0.0 if math.isnan(diff) else diff


def _f(x):
    return float("nan") if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


def build_features(games, k, hfa, regress, rolling_n=config.ROLLING_GAMES):
    """Return (one feature row per game, final TeamState).

    `games` must be completed games sorted by kickoff (see data.usable_games).
    """
    state = TeamState()
    rows = []
    for g in games.itertuples(index=False):
        is_home = 0 if g.neutral_site else 1

        # ---- 1) features from the state BEFORE this game ----
        elo_h = state.get_elo(g.home_team, g.home_class, g.season, regress)
        elo_a = state.get_elo(g.away_team, g.away_class, g.season, regress)
        pf_h, pa_h = state.rolling(g.home_team)
        pf_a, pa_a = state.rolling(g.away_team)
        travel = travel_diff_km(
            bool(g.neutral_site), getattr(g, "venue_lat", None), getattr(g, "venue_lon", None),
            getattr(g, "home_lat", None), getattr(g, "home_lon", None),
            getattr(g, "away_lat", None), getattr(g, "away_lon", None),
        )
        diff_with_hfa = elo_h - elo_a + hfa * is_home
        p_home = float(elo_win_prob(diff_with_hfa))
        rows.append({
            "game_id": g.game_id, "season": g.season, "season_type": g.season_type,
            "kickoff_utc": g.kickoff_utc, "home_team": g.home_team, "away_team": g.away_team,
            "home_points": g.home_points, "away_points": g.away_points,
            "elo_home_pre": elo_h, "elo_away_pre": elo_a,
            "elo_diff": elo_h - elo_a, "is_home": is_home,
            "travel_diff_1000km": travel / 1000.0,
            "roll_pf_diff": pf_h - pf_a, "roll_pa_diff": pa_h - pa_a,
            "elo_prob_home": p_home,
            "home_win": int(g.home_points > g.away_points),
        })

        # ---- 2) only now use the final score to update the state ----
        margin = g.home_points - g.away_points
        home_won = margin > 0
        winner_diff = diff_with_hfa if home_won else -diff_with_hfa
        # Margin-of-victory multiplier (FiveThirtyEight style): bigger wins move ratings
        # more, but less so when the favorite was expected to win big anyway.
        mov_mult = math.log(abs(margin) + 1) * 2.2 / (winner_diff * 0.001 + 2.2)
        change = k * mov_mult * (int(home_won) - p_home)
        state.elo[g.home_team] = elo_h + change
        state.elo[g.away_team] = elo_a - change
        state.record_result(g.home_team, g.home_points, g.away_points, rolling_n)
        state.record_result(g.away_team, g.away_points, g.home_points, rolling_n)

    return pd.DataFrame(rows), state


def matchup_features(state, team_a, team_b, is_home_a, travel_diff_km_value):
    """Feature row for a future game, using the current state (no regression: same season)."""
    pf_a, pa_a = state.rolling(team_a)
    pf_b, pa_b = state.rolling(team_b)
    return {
        "elo_diff": state.elo[team_a] - state.elo[team_b],
        "is_home": int(is_home_a),
        "travel_diff_1000km": travel_diff_km_value / 1000.0,
        "roll_pf_diff": pf_a - pf_b,
        "roll_pa_diff": pa_a - pa_b,
    }
