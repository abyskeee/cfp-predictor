"""Tests run on SYNTHETIC fixture data (no API key needed).  Run: python -m pytest -q"""

import numpy as np
import pandas as pd
import pytest

from cfp import config
from cfp.bracket import MatchupModel, load_bracket, simulate, validate_bracket
from cfp.data import attach_locations, normalize_games, usable_games
from cfp.features import build_features
from cfp.fixtures import make_fixture_data
from cfp.market import american_to_implied, remove_vig

PARAMS = dict(k=20.0, hfa=55.0, regress=0.33)


@pytest.fixture(scope="module")
def games():
    seeds, _ = load_bracket()
    g, teams, venues = make_fixture_data(seeds, first_season=2020, last_season=2022)
    return usable_games(attach_locations(g, teams, venues))


FEATURE_COLS = ["elo_home_pre", "elo_away_pre", "travel_diff_1000km", "roll_pf_diff", "roll_pa_diff"]


def test_a_games_own_score_never_reaches_its_features(games):
    base, _ = build_features(games, **PARAMS)
    target = len(games) // 2
    changed = games.copy()
    changed.loc[target, "home_points"] += 50  # rewrite one final score
    after, _ = build_features(changed, **PARAMS)
    # That game and everything before it must be unchanged ...
    pd.testing.assert_frame_equal(base.loc[:target, FEATURE_COLS], after.loc[:target, FEATURE_COLS])
    # ... and only later games may differ.
    assert not base.loc[target + 1:, FEATURE_COLS].equals(after.loc[target + 1:, FEATURE_COLS])


def test_future_games_do_not_change_past_features(games):
    full, _ = build_features(games, **PARAMS)
    cutoff = games["kickoff_utc"].iloc[len(games) // 3]
    early = games[games["kickoff_utc"] <= cutoff]
    partial, _ = build_features(early, **PARAMS)
    pd.testing.assert_frame_equal(full.loc[: len(early) - 1, FEATURE_COLS], partial[FEATURE_COLS])


def test_real_bracket_file_is_valid():
    seeds, games = load_bracket()
    assert validate_bracket(seeds, games) == []


def test_validation_catches_a_wrong_path():
    seeds, games = load_bracket()
    bad = games.copy()
    bad.loc[bad["game_id"] == "QF_PEACH", "slot_b"] = "winner:R1_7v10"
    assert validate_bracket(seeds, bad)


def test_simulation_probabilities_add_up(games):
    seeds, bracket = load_bracket()
    _, state = build_features(games, **PARAMS)
    coords = {r.team: (r.campus_lat, r.campus_lon) for r in seeds.itertuples()}
    first, odds = simulate(seeds, bracket, MatchupModel("elo", state, coords, 55.0), n_sims=2000, seed=1)
    assert odds["p_win_title"].sum() == pytest.approx(1.0)
    assert odds["p_reach_final"].sum() == pytest.approx(2.0)
    assert odds["p_reach_semifinal"].sum() == pytest.approx(4.0)
    assert odds["p_reach_quarterfinal"].sum() == pytest.approx(8.0)
    assert np.allclose(first["p_home_win"] + first["p_away_win"], 1.0)
    # Same seed -> same answer
    _, again = simulate(seeds, bracket, MatchupModel("elo", state, coords, 55.0), n_sims=2000, seed=1)
    pd.testing.assert_frame_equal(odds, again)


def test_vig_removal():
    raw_home, raw_away = american_to_implied([-150])[0], american_to_implied([130])[0]
    assert raw_home + raw_away > 1  # bookmaker margin present
    p = remove_vig(raw_home, raw_away)
    assert p == pytest.approx(0.6 / (0.6 + 100 / 230))


def test_normalize_handles_camel_and_snake_case():
    camel = {"id": 1, "season": 2024, "week": 1, "seasonType": "regular",
             "startDate": "2024-08-31T16:00:00.000Z", "completed": True, "neutralSite": False,
             "homeTeam": "A", "awayTeam": "B", "homePoints": 21, "awayPoints": 14}
    snake = {"id": 2, "season": 2024, "week": 1, "season_type": "regular",
             "start_date": "2024-08-31T16:00:00.000Z", "completed": True, "neutral_site": True,
             "home_team": "C", "away_team": "D", "home_points": 7, "away_points": 10}
    df = normalize_games([camel, snake])
    assert df["home_team"].tolist() == ["A", "C"]
    assert df["neutral_site"].tolist() == [False, True]
    assert df["kickoff_utc"].notna().all()


def test_finished_games_are_locked_in(games):
    seeds, bracket = load_bracket()
    _, state = build_features(games, **PARAMS)
    coords = {r.team: (r.campus_lat, r.campus_lon) for r in seeds.itertuples()}
    model = MatchupModel("elo", state, coords, 55.0)
    first, odds = simulate(seeds, bracket, model, n_sims=1000, seed=1, results={"R1_8v9": "Indiana"})
    odds = odds.set_index("team")
    assert odds.loc["Indiana", "p_reach_quarterfinal"] == 1.0
    assert odds.loc["BYU", "p_reach_quarterfinal"] == 0.0


def test_shrink_pulls_toward_even_and_stays_symmetric():
    from cfp.models import fit_shrink, shrink_prob
    p = np.array([0.1, 0.3, 0.5, 0.8, 0.95])
    assert np.allclose(shrink_prob(p, 1.0), p)
    assert np.allclose(shrink_prob(p, 0.0), 0.5)
    half = shrink_prob(p, 0.5)
    assert np.all(np.abs(half - 0.5) <= np.abs(p - 0.5))
    assert np.allclose(shrink_prob(1 - p, 0.5), 1 - half)
    # coin-flip outcomes regardless of the prediction -> best shrink is near 0
    y = np.tile([0, 1], 50)
    assert fit_shrink(y, np.where(y == 1, 0.3, 0.7)) == 0.0


def test_shrunk_model_gives_underdogs_more_title_chance(games):
    seeds, bracket = load_bracket()
    _, state = build_features(games, **PARAMS)
    coords = {r.team: (r.campus_lat, r.campus_lon) for r in seeds.itertuples()}
    _, raw = simulate(seeds, bracket, MatchupModel("elo", state, coords, 55.0), n_sims=4000, seed=1)
    _, shr = simulate(seeds, bracket, MatchupModel("elo", state, coords, 55.0, shrink=0.5),
                      n_sims=4000, seed=1)
    raw, shr = raw.set_index("team")["p_win_title"], shr.set_index("team")["p_win_title"]
    assert shr.max() < raw.max()  # the favourite's edge shrinks
    assert abs(shr.sum() - 1) < 1e-9


def test_site_builds_one_safe_file(games, tmp_path):
    import json
    from cfp.site import TEMPLATE, build_site
    seeds, _ = load_bracket()
    pd.DataFrame([{"data_source": "X", "model": "elo", "seed": s, "team": t, "p_reach_quarterfinal": 1.0,
                   "p_reach_semifinal": 0.5, "p_reach_final": 0.25, "p_win_title": 1 / 12}
                  for s, t in zip(seeds["seed"], seeds["team"])]).to_csv(tmp_path / "bracket_odds.csv", index=False)
    (tmp_path / "simulation_info.json").write_text(json.dumps({"sims": 10, "note": "</script><b>x"}))
    html = build_site(tmp_path).read_text()
    assert "/*__CFP_DATA__*/null" in TEMPLATE.read_text() and "/*__CFP_DATA__*/null" not in html
    assert html.count("</script>") == TEMPLATE.read_text().count("</script>")  # data can't close the script
    assert "Boise State" in html


def test_matchups_cover_every_simulation(games):
    seeds, bracket = load_bracket()
    _, state = build_features(games, **PARAMS)
    coords = {r.team: (r.campus_lat, r.campus_lon) for r in seeds.itertuples()}
    first, odds, pairs = simulate(seeds, bracket, MatchupModel("elo", state, coords, 55.0),
                                  n_sims=3000, seed=1, with_matchups=True)
    per_game = pairs.groupby("game_id")["p_meet"].sum()
    assert len(per_game) == len(bracket) and np.allclose(per_game, 1.0)
    assert np.allclose(pairs["p_a_wins"] + pairs["p_b_wins"], 1.0)
    r1 = pairs[pairs["round"] == "first_round"].set_index("game_id")["p_a_wins"]
    assert np.allclose(r1.sort_index(), first.set_index("game_id")["p_home_win"].sort_index())
    assert (pairs.groupby("game_id").size()["FINAL"]) <= 36


def _cfbd_row(home, away, hp, ap, when, season_type="postseason"):
    return {"season": config.CURRENT_SEASON, "season_type": season_type, "completed": True,
            "home_team": home, "away_team": away, "home_points": hp, "away_points": ap,
            "kickoff_utc": pd.Timestamp(when, tz="UTC")}


def test_finished_playoff_games_are_read_from_cfbd():
    from cfp.bracket import results_from_cfbd
    seeds, bracket = load_bracket()
    cfbd = pd.DataFrame([
        _cfbd_row("BYU", "Indiana", 24, 31, "2026-12-19 01:00"),       # R1, 8pm ET Dec 18
        _cfbd_row("Georgia", "Indiana", 20, 27, "2027-01-01 21:00"),   # Peach Bowl QF, Indiana as away
        _cfbd_row("Texas", "Boise State", 35, 10, "2026-10-01 18:00", "regular"),  # not postseason
        _cfbd_row("Miami", "Texas Tech", 14, 17, "2026-11-01 18:00"),  # wrong date for R1
    ])
    found, notes = results_from_cfbd(seeds, bracket, cfbd)
    assert found["R1_8v9"]["winner"] == "Indiana" and found["R1_8v9"]["score"] == "31-24"
    assert found["QF_PEACH"]["winner"] == "Indiana"
    assert set(found) == {"R1_8v9", "QF_PEACH"} and not notes


def test_results_csv_overrides_cfbd(capsys):
    from cfp.cli import combine_results
    auto = {"R1_8v9": {"winner": "Indiana", "loser": "BYU", "score": "31-24", "date": "2026-12-18"}}
    results, detail = combine_results({"R1_8v9": "BYU"}, auto, [])
    assert results == {"R1_8v9": "BYU"} and detail["R1_8v9"]["source"] == "results.csv"
    assert "WARNING" in capsys.readouterr().out


def _whatif_inputs():
    seeds, bracket = load_bracket()
    g, teams, venues = make_fixture_data(seeds, first_season=2021, last_season=2022)
    done = usable_games(attach_locations(g, teams, venues))
    teams = teams.assign(stadium="Fixture Field", city="Somewhere, ST")
    rated = set(done["home_team"]) | set(done["away_team"])
    return seeds, bracket, teams, rated, done


def test_whatif_new_host_moves_the_first_round_game():
    from cfp.scenario import apply_swaps
    seeds, bracket, teams, rated, done = _whatif_inputs()
    new = "Fixture FBS 001"
    s2, g2, desc, changed = apply_swaps(seeds, bracket, [("texas", new)], teams, rated, done)  # any case
    assert s2.set_index("seed").loc[5, "team"] == new and changed == {5}
    assert not validate_bracket(s2, g2)  # still a valid bracket: venue is the new host's campus
    r1 = g2.set_index("game_id").loc["R1_5v12"]
    assert r1["stadium"] == "Fixture Field" and r1["venue_lat"] == teams.set_index("team").loc[new, "lat"]
    assert seeds.set_index("seed").loc[5, "team"] == "Texas"  # the real bracket is not modified


def test_whatif_trade_and_bad_names():
    from cfp.scenario import apply_swaps, keep_results
    seeds, bracket, teams, rated, done = _whatif_inputs()
    s2, g2, _, changed = apply_swaps(seeds, bracket, [("BYU", "Indiana")], teams, rated, done)
    by_seed = s2.set_index("seed")["team"]
    assert by_seed[8] == "Indiana" and by_seed[9] == "BYU" and changed == {8, 9}
    assert not validate_bracket(s2, g2)
    kept, dropped = keep_results({"R1_8v9": "Indiana", "R1_5v12": "Texas"}, g2, changed)
    assert kept == {"R1_5v12": "Texas"} and dropped == ["R1_8v9"]
    with pytest.raises(SystemExit, match="Did you mean"):
        apply_swaps(seeds, bracket, [("Boise State", "Fixture FBS 1")], teams, rated, done)
    with pytest.raises(SystemExit, match="not in the bracket"):
        apply_swaps(seeds, bracket, [("Alabama", "Indiana")], teams, rated, done)


def test_browser_model_inputs_reproduce_the_python_model(games):
    """The web page's what-if tool recomputes probabilities from model_inputs.json;
    doing the same arithmetic here must give MatchupModel's numbers."""
    import math
    from cfp.cli import model_inputs
    from cfp.features import haversine_km
    from cfp.models import make_logreg
    seeds, _ = load_bracket()
    feats, state = build_features(games, **PARAMS)
    logreg = make_logreg().fit(feats[config.FEATURES], feats["home_win"])
    _, teams, _ = make_fixture_data(seeds, first_season=2020, last_season=2022)
    coords = teams.set_index("team")[["lat", "lon"]]
    done = games.assign(season=config.CURRENT_SEASON)  # treat the last fixture games as "this season"
    mi = model_inputs(state, logreg, {"hfa": 55.0}, {"elo": 1.0, "logreg": 0.8}, teams, done, seeds, coords)
    ti = {t["team"]: t for t in mi["teams"]}
    assert set(seeds["team"]) <= set(ti)
    venue = (36.09, -115.18)
    for a, b, home in [("Georgia", "Indiana", 0), ("Texas", "Boise State", 1)]:
        model_coords = {t: (ti[t]["lat"], ti[t]["lon"]) for t in (a, b)}
        for kind in ["elo", "logreg"]:
            want = MatchupModel(kind, state, model_coords, 55.0, logreg, shrink=mi["shrink"][kind]).prob(a, b, home, *venue)
            x, y = ti[a], ti[b]
            if kind == "elo":
                p = 1 / (1 + 10 ** (-(x["elo"] - y["elo"] + 55.0 * home) / 400))
            else:
                f = {"elo_diff": x["elo"] - y["elo"], "is_home": home,
                     "travel_diff_1000km": (haversine_km(y["lat"], y["lon"], *venue) - haversine_km(x["lat"], x["lon"], *venue)) / 1000,
                     "roll_pf_diff": x["pf"] - y["pf"], "roll_pa_diff": x["pa"] - y["pa"]}
                z = sum(c * f[n] / sc for n, c, sc in zip(mi["logreg"]["features"], mi["logreg"]["coef"], mi["logreg"]["scale"]))
                p = 1 / (1 + math.exp(-z))
            p = 1 / (1 + math.exp(-mi["shrink"][kind] * math.log(p / (1 - p))))
            assert abs(p - want) < 1e-4, (kind, a, b, p, want)


def test_team_that_moves_up_to_fbs_uses_fbs_defaults():
    from cfp.features import TeamState
    st = TeamState()
    st.get_elo("Riser", "fcs", 2020, 0.3)
    assert st.team_class["Riser"] == "other"
    st.get_elo("Riser", "fbs", 2023, 0.3)          # moved up
    assert st.team_class["Riser"] == "fbs"
    st.get_elo("Riser", None, 2023, 0.3)           # missing classification keeps the last known one
    assert st.team_class["Riser"] == "fbs"
    assert st.rolling("Riser") == (28.0, 28.0)     # FBS defaults with no games yet


def test_pregame_odds_for_finished_playoff_games(games):
    from cfp.cli import add_pregame_odds
    feats, _ = build_features(games, **PARAMS)
    g = feats.iloc[-1]  # the last game: plenty of earlier games to fit on
    winner = g["home_team"] if g["home_win"] else g["away_team"]
    detail = {"FINAL": {"winner": winner, "cfbd_game_id": g["game_id"]}, "R1_8v9": {"winner": "BYU"}}
    add_pregame_odds(detail, feats.assign(season=config.DEV_SEASONS[0]), {"elo": 1.0, "logreg": 1.0})
    ch = detail["FINAL"]["pregame_winner_chance"]
    want_elo = g["elo_prob_home"] if g["home_win"] else 1 - g["elo_prob_home"]
    assert abs(ch["elo"] - want_elo) < 1e-4 and 0 < ch["logreg"] < 1
    assert "pregame_winner_chance" not in detail["R1_8v9"]  # hand-entered: nothing to look up


def test_whatif_presets_are_valid():
    import json
    path = config.BRACKET_DIR / "whatif_presets.json"
    if not path.exists():
        return
    presets = json.loads(path.read_text())
    seeds, _ = load_bracket()
    for p in presets:
        assert {"label", "team", "points"} <= p.keys()
        assert p["team"] in set(seeds["team"]), f"preset team {p['team']} is not in the bracket"
        assert isinstance(p["points"], (int, float)) and 0 < abs(p["points"]) <= 400
        assert p.get("source", "https://").startswith("https://")
