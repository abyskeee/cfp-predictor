"""Load, validate and simulate the 2026-27 CFP bracket."""

import numpy as np
import pandas as pd

from cfp import config
from cfp.features import elo_win_prob, haversine_km, matchup_features
from cfp.models import shrink_prob

# Standard 12-team CFP structure the bracket file must follow
FIRST_ROUND_PAIRS = {(5, 12), (6, 11), (7, 10), (8, 9)}
BYE_OPPONENT = {1: (8, 9), 2: (7, 10), 3: (6, 11), 4: (5, 12)}
SEMIFINAL_SIDES = [{1, 4}, {2, 3}]


def load_bracket(bracket_dir=config.BRACKET_DIR):
    seeds = pd.read_csv(bracket_dir / "seeds.csv")
    games = pd.read_csv(bracket_dir / "games.csv")
    games["neutral_site"] = games["neutral_site"].astype(str).str.lower() == "true"
    return seeds, games


def load_results(bracket_dir=config.BRACKET_DIR):
    """Finished playoff games you typed into results.csv: {game_id: winning team}."""
    path = bracket_dir / "results.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    return dict(zip(df["game_id"], df["winner"]))


def _seeds_feeding(slot, games_by_id):
    """All seeds that can arrive through a slot like 'seed:8' or 'winner:QF_ROSE'."""
    kind, value = slot.split(":")
    if kind == "seed":
        return {int(value)}
    game = games_by_id[value]
    return _seeds_feeding(game["slot_a"], games_by_id) | _seeds_feeding(game["slot_b"], games_by_id)


def validate_bracket(seeds, games):
    """Check the bracket file against the official 12-team format. Returns a list of problems."""
    problems = []
    if sorted(seeds["seed"]) != list(range(1, 13)):
        problems.append("Seeds must be exactly 1-12.")
    if seeds["team"].nunique() != 12:
        problems.append("Each team must appear once.")
    by_id = {g["game_id"]: g for g in games.to_dict("records")}
    seed_info = seeds.set_index("seed")

    first = games[games["round"] == "first_round"]
    pairs = set()
    for g in first.to_dict("records"):
        a, b = int(g["slot_a"].split(":")[1]), int(g["slot_b"].split(":")[1])
        pairs.add((min(a, b), max(a, b)))
        if a > b:
            problems.append(f"{g['game_id']}: the higher seed (slot_a) must host.")
        if g["neutral_site"]:
            problems.append(f"{g['game_id']}: first-round games are on campus, not neutral.")
        host = seed_info.loc[a]
        km = haversine_km(host["campus_lat"], host["campus_lon"], g["venue_lat"], g["venue_lon"])
        if not km < 25:
            problems.append(f"{g['game_id']}: venue is {km:.0f} km from {host['team']}'s campus.")
    if pairs != FIRST_ROUND_PAIRS:
        problems.append(f"First-round pairings {sorted(pairs)} != {sorted(FIRST_ROUND_PAIRS)}.")

    qf_sides = {}
    for g in games[games["round"] == "quarterfinal"].to_dict("records"):
        bye = int(g["slot_a"].split(":")[1])
        opp = _seeds_feeding(g["slot_b"], by_id)
        if opp != set(BYE_OPPONENT[bye]):
            problems.append(f"{g['game_id']}: seed {bye} should face {BYE_OPPONENT[bye]}, got {opp}.")
        qf_sides[g["game_id"]] = bye
    for g in games[games["round"].isin(["quarterfinal", "semifinal", "championship"])].to_dict("records"):
        if not g["neutral_site"]:
            problems.append(f"{g['game_id']}: rounds after the first should be neutral-site.")

    sides = []
    for g in games[games["round"] == "semifinal"].to_dict("records"):
        side = {qf_sides.get(s.split(":")[1]) for s in (g["slot_a"], g["slot_b"])}
        sides.append(side)
    if sorted(map(sorted, sides)) != sorted(map(sorted, SEMIFINAL_SIDES)):
        problems.append(f"Semifinal paths {sides} != {SEMIFINAL_SIDES}.")
    final = games[games["round"] == "championship"]
    if len(final) != 1 or _seeds_feeding(final.iloc[0]["slot_a"], by_id) | _seeds_feeding(
            final.iloc[0]["slot_b"], by_id) != set(range(1, 13)):
        problems.append("The championship must be fed by both semifinals.")
    return problems


def check_against_cfbd(seeds, games, cfbd_games):
    """Compare first-round home teams/sites with CFBD's 2026 postseason listing, if present."""
    team = seeds.set_index("seed")["team"]
    post = cfbd_games[(cfbd_games["season"] == config.CURRENT_SEASON)
                      & (cfbd_games["season_type"] == "postseason")]
    notes = []
    for g in games[games["round"] == "first_round"].to_dict("records"):
        home, away = team[int(g["slot_a"].split(":")[1])], team[int(g["slot_b"].split(":")[1])]
        match = post[((post["home_team"] == home) & (post["away_team"] == away))
                     | ((post["home_team"] == away) & (post["away_team"] == home))]
        if match.empty:
            notes.append(f"{g['game_id']} {away} at {home}: not listed in CFBD yet")
        else:
            m = match.iloc[0]
            ok = m["home_team"] == home and not m["neutral_site"]
            notes.append(f"{g['game_id']} {away} at {home}: CFBD lists {m['away_team']} at "
                         f"{m['home_team']}, neutral={m['neutral_site']}, venue={m['venue_name']} "
                         f"-> {'MATCH' if ok else 'MISMATCH'}")
    return notes


def results_from_cfbd(seeds, games, cfbd_games, window_days=2):
    """Find finished playoff games in CFBD's data and return their winners.

    Walks the bracket in order. A CFBD game counts only if it is a completed
    postseason game of the current season, between two teams that can meet in
    that bracket slot (once a round is decided, only its real winners), within
    `window_days` of the scheduled date. Returns ({game_id: details}, notes);
    details holds winner, loser, score and kickoff date.
    """
    team = seeds.set_index("seed")["team"]
    post = cfbd_games[(cfbd_games["season"] == config.CURRENT_SEASON)
                      & (cfbd_games["season_type"] == "postseason")
                      & cfbd_games["completed"].astype(bool)
                      & cfbd_games["home_points"].notna() & cfbd_games["away_points"].notna()
                      & cfbd_games["kickoff_utc"].notna()]
    games_by_id = {g["game_id"]: g for g in games.to_dict("records")}
    found, notes = {}, []

    def candidates(slot):
        kind, value = slot.split(":")
        if kind == "seed":
            return {team[int(value)]}
        if value in found:
            return {found[value]["winner"]}
        return {team[s] for s in _seeds_feeding(slot, games_by_id)}

    for g in games.to_dict("records"):
        side_a, side_b = candidates(g["slot_a"]), candidates(g["slot_b"])
        day = pd.Timestamp(g["date_et"])
        local_day = (post["kickoff_utc"] - pd.Timedelta(hours=5)).dt.tz_localize(None).dt.normalize()
        near = post[(local_day - day).abs() <= pd.Timedelta(days=window_days)]
        match = near[(near["home_team"].isin(side_a) & near["away_team"].isin(side_b))
                     | (near["home_team"].isin(side_b) & near["away_team"].isin(side_a))]
        if len(match) > 1:
            notes.append(f"{g['game_id']}: {len(match)} CFBD games could be this one; skipped "
                         "(add the winner to results.csv)")
        if len(match) != 1:
            continue
        m = match.iloc[0]
        hp, ap = int(m["home_points"]), int(m["away_points"])
        if hp == ap:
            continue
        win, lose = (m["home_team"], m["away_team"]) if hp > ap else (m["away_team"], m["home_team"])
        found[g["game_id"]] = {"winner": win, "loser": lose, "score": f"{max(hp, ap)}-{min(hp, ap)}",
                               "date": f"{m['kickoff_utc'] - pd.Timedelta(hours=5):%Y-%m-%d}",
                               "cfbd_game_id": int(m["game_id"]) if pd.notna(m.get("game_id")) else None}
    return found, notes


class MatchupModel:
    """P(team A beats team B) at a given site, from either Elo or the logistic regression."""

    def __init__(self, kind, state, team_coords, elo_hfa, logreg=None, shrink=1.0):
        self.kind, self.state, self.coords = kind, state, team_coords
        self.elo_hfa, self.logreg = elo_hfa, logreg
        self.shrink = shrink  # 1 = model as-is; below 1 pulls every game toward 50/50

    def prob(self, team_a, team_b, a_is_home, venue_lat, venue_lon):
        return float(shrink_prob(self._raw_prob(team_a, team_b, a_is_home, venue_lat, venue_lon),
                                 self.shrink))

    def _raw_prob(self, team_a, team_b, a_is_home, venue_lat, venue_lon):
        if self.kind == "elo":
            diff = self.state.elo[team_a] - self.state.elo[team_b] + self.elo_hfa * a_is_home
            return float(elo_win_prob(diff))
        (alat, alon), (blat, blon) = self.coords[team_a], self.coords[team_b]
        travel = haversine_km(blat, blon, venue_lat, venue_lon) - haversine_km(alat, alon, venue_lat, venue_lon)
        row = pd.DataFrame([matchup_features(self.state, team_a, team_b, a_is_home, travel)])
        return float(self.logreg.predict_proba(row[config.FEATURES])[0, 1])


def simulate(seeds, games, model, n_sims=config.N_SIMS, seed=config.RANDOM_SEED, results=None,
             with_matchups=False):
    """Simulate the bracket n_sims times. Returns (first-round table, team odds table).

    `results` maps game_id -> winner for games already played; those are not simulated.
    With `with_matchups=True` it also returns a third table: every pairing that
    happened in some simulation, how often it happened, and each side's win chance.
    """
    results = results or {}
    rng = np.random.default_rng(seed)
    teams = seeds.sort_values("seed")["team"].tolist()
    idx_of_seed = {s: i for i, s in enumerate(seeds.sort_values("seed")["seed"])}
    n = len(teams)

    winners = {}  # game_id -> array (n_sims,) of team indices
    reached = {r: np.zeros(n) for r in ["quarterfinal", "semifinal", "championship"]}
    first_round_rows, matchup_rows = [], []

    def slot_teams(slot):
        kind, value = slot.split(":")
        return np.full(n_sims, idx_of_seed[int(value)]) if kind == "seed" else winners[value]

    for g in games.to_dict("records"):  # games.csv is in bracket order
        a, b = slot_teams(g["slot_a"]), slot_teams(g["slot_b"])
        a_home = 0 if g["neutral_site"] else 1
        # Win probability for every possible pairing at this site (12 x 12 table)
        p = np.full((n, n), np.nan)
        for i in set(a):
            for j in set(b):
                p[i, j] = model.prob(teams[i], teams[j], a_home, g["venue_lat"], g["venue_lon"])
        a_wins = rng.random(n_sims) < p[a, b]
        if g["game_id"] in results:  # already played: everyone advances the real winner
            winner_idx = teams.index(results[g["game_id"]])
            if not (set(a) | set(b)) >= {winner_idx}:
                raise ValueError(f"results.csv: {results[g['game_id']]} is not in {g['game_id']}")
            a_wins = a == winner_idx
        winners[g["game_id"]] = np.where(a_wins, a, b)

        pairs, counts = np.unique(np.stack([a, b], axis=1), axis=0, return_counts=True)
        for (i, j), c in zip(pairs, counts):
            p_a = p[i, j]
            if g["game_id"] in results:  # already played: the real result
                p_a = 1.0 if teams[i] == results[g["game_id"]] else 0.0
            matchup_rows.append({
                "game_id": g["game_id"], "round": g["round"],
                "team_a": teams[i], "seed_a": i + 1, "team_b": teams[j], "seed_b": j + 1,
                "a_is_home": bool(a_home), "p_meet": c / n_sims,
                "p_a_wins": p_a, "p_b_wins": 1 - p_a,
            })

        if g["round"] == "first_round":
            i, j = a[0], b[0]
            first_round_rows.append({
                "game_id": g["game_id"], "date_et": g["date_et"], "kickoff_et": g["kickoff_et"],
                "site": f"{g['stadium']}, {g['city']}", "home_team": teams[i], "home_seed": i + 1,
                "away_team": teams[j], "away_seed": j + 1,
                "p_home_win": p[i, j], "p_away_win": 1 - p[i, j],
                "simulated_p_home_win": a_wins.mean(),
                "result": results.get(g["game_id"], "not played"),
            })
        next_round = {"first_round": "quarterfinal", "quarterfinal": "semifinal",
                      "semifinal": "championship"}.get(g["round"])
        if next_round:
            np.add.at(reached[next_round], winners[g["game_id"]], 1)
        if g["round"] == "quarterfinal":  # top-4 seeds reach the quarterfinal via bye
            np.add.at(reached["quarterfinal"], a, 1)

    champion_counts = np.bincount(winners["FINAL"], minlength=n)
    odds = pd.DataFrame({
        "seed": range(1, n + 1), "team": teams,
        "p_reach_quarterfinal": reached["quarterfinal"] / n_sims,
        "p_reach_semifinal": reached["semifinal"] / n_sims,
        "p_reach_final": reached["championship"] / n_sims,
        "p_win_title": champion_counts / n_sims,
    }).sort_values("p_win_title", ascending=False)
    if with_matchups:
        return pd.DataFrame(first_round_rows), odds, pd.DataFrame(matchup_rows)
    return pd.DataFrame(first_round_rows), odds
