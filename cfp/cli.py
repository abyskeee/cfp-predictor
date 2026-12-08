"""Command-line entry point.

    python -m cfp fetch              download + cache CFBD data, write coverage report
    python -m cfp backtest           tune Elo, run the chronological backtest
    python -m cfp simulate           simulate the 2026-27 bracket
    python -m cfp site               rebuild the web page from the latest outputs
    python -m cfp all                fetch, backtest and simulate (also rebuilds the web page)

Add --fixtures to any command to use SYNTHETIC data instead of the API.
"""

import argparse
import json
import sys
from datetime import datetime, timezone

import pandas as pd

from cfp import config
from cfp.backtest import run_backtest
from cfp.bracket import (MatchupModel, check_against_cfbd, load_bracket, load_results,
                         results_from_cfbd, simulate, validate_bracket)
from cfp.cfbd import CFBDClient, load_api_key
from cfp.data import attach_locations, coverage_report, fetch_real_data, usable_games
from cfp.features import build_features
from cfp.fixtures import FIXTURE_LABEL, make_fixture_data
from cfp.models import make_logreg, shrink_prob, tune_elo
from cfp.scenario import apply_swaps, keep_results, parse_swaps, season_record
from cfp.scenario import slug as scenario_slug
from cfp.site import build_site


class Run:
    """Holds the data source, output folder and loaded data for one command."""

    def __init__(self, args):
        self.fixtures = args.fixtures
        self.source = FIXTURE_LABEL if self.fixtures else "CFBD_API"
        self.out_dir = config.OUTPUT_DIR / ("fixture" if self.fixtures else "real")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.args = args
        self._data = None

    def banner(self):
        if self.fixtures:
            print("=" * 78)
            print(" FIXTURE MODE: synthetic, made-up games. Numbers below test the code only;")
            print(" they are NOT real model performance or real playoff predictions.")
            print("=" * 78)

    def write(self, df, name):
        prefix = "FIXTURE_" if self.fixtures else ""
        df = df.copy()
        df.insert(0, "data_source", self.source)
        path = self.out_dir / f"{prefix}{name}.csv"
        df.to_csv(path, index=False, float_format="%.4f")
        return path

    def data(self):
        if self._data is not None:
            return self._data
        seeds, _ = load_bracket()
        if self.fixtures:
            games, teams, venues = make_fixture_data(seeds)
        else:
            key = load_api_key()
            if not key:
                sys.exit(f"{config.CFBD_KEY_ENV} is not set. Get a free key at "
                         "https://collegefootballdata.com/key and run\n"
                         f"  export {config.CFBD_KEY_ENV}=your_key\n"
                         "or rerun with --fixtures to test the pipeline on synthetic data.")
            client = CFBDClient(key, refresh=self.args.refresh)
            print("Fetching CFBD data (cached in data/cache/) ...")
            games, teams, venues = fetch_real_data(client)
            print(f"  live API calls this run: {client.api_calls}")
        games = attach_locations(games, teams, venues)
        self._data = (games, teams)
        return self._data


def cmd_fetch(run):
    games, _ = run.data()
    report = coverage_report(games)
    path = run.write(report, "data_coverage")
    done = usable_games(games)
    print(f"\nCoverage written to {path}")
    print(report.to_string(index=False))
    print(f"\nUsable completed games: {len(done)} "
          f"({done['kickoff_utc'].min():%Y-%m-%d} to {done['kickoff_utc'].max():%Y-%m-%d})")


def features_with_tuned_elo(run):
    games, _ = run.data()
    done = usable_games(games)
    print("Tuning Elo on development seasons "
          f"{config.DEV_SEASONS[0]}-{config.DEV_SEASONS[-1]} only ...")
    best, grid = tune_elo(done, config.DEV_SEASONS)
    run.write(pd.DataFrame(grid), "elo_tuning")
    print(f"  best: K={best['k']}, home-field={best['hfa']} Elo pts, "
          f"offseason regression={best['regress']}")
    feats, state = build_features(done, best["k"], best["hfa"], best["regress"])
    return done, feats, state, best


def cmd_backtest(run, prepared=None):
    done, feats, state, best = prepared or features_with_tuned_elo(run)
    result = run_backtest(feats, done)
    run.write(result["summary"], "backtest_summary")
    run.write(result["by_season"], "backtest_by_season")
    run.write(result["predictions"], "backtest_predictions")
    run.write(result["market"], "market_comparison")

    print("\nBacktest (expanding window; logistic regression retrained before each season)")
    show = result["summary"].copy()
    show["accuracy"] = show["accuracy"].map(pct)
    for col in ["log_loss", "brier"]:
        show[col] = show[col].round(4)
    print(show.to_string(index=False))
    print(f"\nPrimary model (lowest development log loss): {result['primary_model']}")
    if "status" in result["market"].columns:
        print(f"Market comparison: {result['market'].iloc[0]['reason']}")
    else:
        print("\nMarket comparison (same games only):")
        print(result["market"].to_string(index=False))
    run.write(result["calibration"], "postseason_calibration")
    cal = result["calibration"]
    if "holdout_log_loss_raw" in cal.columns:
        print("\nPostseason shrink check (held-out bowl/playoff games; lower log loss is better, "
              "50/50 scores 0.693):")
        for r in cal.itertuples():
            print(f"  {MODEL_NAMES.get(r.model, r.model):<20} as-is {r.holdout_log_loss_raw:.3f}  "
                  f"shrunk {r.holdout_log_loss_shrunk:.3f}  "
                  f"(--shrink-postseason would use x{r.shrink_final:.2f}, from {r.fitted_on})")
    info = backtest_info(result)
    with open(choice_file_path(run), "w") as f:
        json.dump({"data_source": run.source, "elo": best, **info}, f, indent=2)
    return info


def choice_file_path(run):
    return run.out_dir / (("FIXTURE_" if run.fixtures else "") + "model_choice.json")


def backtest_info(result):
    """The backtest facts the simulation needs: primary model, postseason record, shrink."""
    summary = result["summary"]
    post = summary[(summary["period"] == "holdout") & (summary["game_type"] == "postseason")]
    reg = summary[(summary["period"] == "holdout") & (summary["game_type"] == "regular")]
    holdout_seasons = result["predictions"].query("period == 'holdout' and season_type == 'postseason'")["season"]
    return {
        "primary_model": result["primary_model"],
        "postseason_shrink": result["shrink"],
        "postseason_holdout": {
            r.model: {"n_games": int(r.n_games), "accuracy": float(r.accuracy),
                      "log_loss": float(r.log_loss)} for r in post.itertuples()},
        "regular_holdout_accuracy": {r.model: float(r.accuracy) for r in reg.itertuples()},
        "postseason_holdout_seasons": sorted(int(x) for x in holdout_seasons.unique()),
    }


def load_backtest_info(run):
    """Read what the last `backtest` run saved, so `simulate` alone can use it."""
    path = choice_file_path(run)
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def pct(x):
    """Format a probability for the console, e.g. 0.1234 -> '12.3%'."""
    if pd.isna(x):
        return ""
    if 0 < x < 0.001:
        return "<0.1%"
    return f"{x:.1%}"


MODEL_NAMES = {"elo": "Elo", "logreg": "Logistic regression"}


def ordinal(n):
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def add_pregame_odds(detail, feats, shrink):
    """For finished playoff games found in CFBD, the winner's chance before kickoff.

    Elo's pregame probability is stored with each game. The logistic regression is
    refit on games before that kickoff only, so the game's own result can't leak in.
    """
    by_id = feats.set_index("game_id")
    for d in detail.values():
        gid = d.get("cfbd_game_id")
        if gid is None or gid not in by_id.index:
            continue
        row = by_id.loc[gid]
        before = feats[(feats["kickoff_utc"] < row["kickoff_utc"]) & (feats["season"] >= config.DEV_SEASONS[0])]
        lr = make_logreg().fit(before[config.FEATURES], before["home_win"])
        p_home = {"elo": float(row["elo_prob_home"]),
                  "logreg": float(lr.predict_proba(row[config.FEATURES].to_frame().T.astype(float))[:, 1][0])}
        home_won = d["winner"] == row["home_team"]
        d["pregame_winner_chance"] = {k: round(float(shrink_prob(p if home_won else 1 - p, shrink[k])), 4)
                                      for k, p in p_home.items()}


def combine_results(manual, auto, notes):
    """Merge finished playoff games: CFBD's results, overridden by anything in results.csv."""
    for note in notes:
        print("  " + note)
    detail = {gid: {**d, "source": "CFBD"} for gid, d in auto.items()}
    for gid, winner in manual.items():
        if gid in auto and auto[gid]["winner"] != winner:
            print(f"  WARNING {gid}: results.csv says {winner}, CFBD says {auto[gid]['winner']}. "
                  "Using results.csv; fix or delete that row if it is a typo.")
        detail[gid] = {"winner": winner, "source": "results.csv"}
    if detail:
        print("Finished playoff games locked in:")
        for gid, d in detail.items():
            score = f" {d['winner']} {d['score']} over {d['loser']} ({d['date']})" if "score" in d else f" {d['winner']}"
            print(f"  {gid}:{score} [from {d['source']}]")
    else:
        print("No playoff games finished yet (checked CFBD and results.csv).")
    return {gid: d["winner"] for gid, d in detail.items()}, detail


def cmd_simulate(run, prepared=None, info=None):
    seeds, bracket_games = load_bracket()
    problems = validate_bracket(seeds, bracket_games)
    if problems:
        sys.exit("Bracket file failed validation:\n  " + "\n  ".join(problems))
    print("\nBracket structure check: OK (12 seeds, campus first round, standard paths, neutral later rounds)")

    games, teams = run.data()
    if not run.fixtures:
        print("Checking first-round games against CFBD's 2026 postseason listing:")
        for note in check_against_cfbd(seeds, bracket_games, games):
            print("  " + note)

    info = info or load_backtest_info(run)
    base_dir = run.out_dir
    base_seeds, base_games = seeds, bracket_games
    swaps = parse_swaps(getattr(run.args, "swap", None))
    finished = usable_games(games)
    played = set(finished["home_team"]) | set(finished["away_team"])
    scenario = None
    if swaps:
        seeds, bracket_games, descriptions, changed = apply_swaps(
            seeds, bracket_games, swaps, teams, played, finished)
        problems = validate_bracket(seeds, bracket_games)
        if problems:
            sys.exit("The what-if bracket failed validation:\n  " + "\n  ".join(problems))
        scenario = {"description": descriptions, "changed_seeds": sorted(changed)}
        print("\n" + "=" * 78 + "\n WHAT-IF BRACKET: " + "; ".join(descriptions) + "\n" + "=" * 78)
    done, feats, state, best = prepared or features_with_tuned_elo(run)
    missing = [t for t in seeds["team"] if t not in state.elo]
    if missing:
        sys.exit(f"No games found for {missing}; check team spelling in seeds.csv matches CFBD.")
    print(f"Ratings use completed games through {done['kickoff_utc'].max():%Y-%m-%d %H:%M} UTC")

    train = feats[feats["season"] >= config.DEV_SEASONS[0]]
    logreg = make_logreg().fit(train[config.FEATURES], train["home_win"])
    coefs = pd.DataFrame({"feature": config.FEATURES,
                          "coefficient_per_std": logreg[-1].coef_[0]})
    run.write(coefs, "logreg_coefficients")

    cfbd_coords = teams.drop_duplicates("team").set_index("team")[["lat", "lon"]].dropna()

    primary = (info or {}).get("primary_model", "logreg")
    shrink = {"elo": 1.0, "logreg": 1.0}
    if run.args.shrink_postseason:
        if not info or "postseason_shrink" not in info:
            sys.exit("--shrink-postseason needs the backtest first: run `python -m cfp backtest` "
                     "(or `python -m cfp all --shrink-postseason`).")
        shrink = info["postseason_shrink"]

    results, results_detail = combine_results(load_results(), *results_from_cfbd(base_seeds, base_games, games))
    base_results = results
    add_pregame_odds(results_detail, feats, shrink)
    if scenario:
        results, dropped = keep_results(results, bracket_games, set(scenario["changed_seeds"]))
        results_detail = {g: d for g, d in results_detail.items() if g in results}
        if dropped:
            print(f"  What-if: ignoring finished games that involve the swapped spots: {', '.join(dropped)}")

    def run_models(seeds, bracket_games, results):
        coords = {r.team: (r.campus_lat, r.campus_lon) for r in seeds.itertuples()}
        for t in coords:  # prefer CFBD home-stadium coordinates when present
            if t in cfbd_coords.index:
                coords[t] = tuple(cfbd_coords.loc[t])
        frames = {"first": [], "odds": [], "pairs": []}
        for kind in ["elo", "logreg"]:
            model = MatchupModel(kind, state, coords, best["hfa"], logreg, shrink=shrink[kind])
            out = simulate(seeds, bracket_games, model, run.args.sims, run.args.seed, results, with_matchups=True)
            for name, df in zip(frames, out):
                df.insert(0, "model", kind)
                df.insert(1, "postseason_shrink", shrink[kind])
                frames[name].append(df)
        return [pd.concat(frames[k], ignore_index=True) for k in frames]

    first, odds, matchups = run_models(seeds, bracket_games, results)
    comparison = None
    if scenario:
        _, base_odds, _ = run_models(base_seeds, base_games, base_results)
        comparison = compare_odds(base_odds, odds)
        real, now = base_seeds.set_index("seed")["team"], seeds.set_index("seed")["team"]
        run.out_dir = base_dir / "whatif" / scenario_slug([(real[s], now[s]) for s in sorted(scenario["changed_seeds"])])
        run.out_dir.mkdir(parents=True, exist_ok=True)
        run.write(comparison, "comparison")
        seeds.to_csv(run.out_dir / "bracket_seeds.csv", index=False)
        bracket_games.to_csv(run.out_dir / "bracket_games.csv", index=False)
    ratings = pd.DataFrame({"seed": seeds["seed"], "team": seeds["team"],
                            "elo_now": [state.elo[t] for t in seeds["team"]]})
    ratings["elo_rank"] = ratings["elo_now"].rank(ascending=False, method="min").astype(int)
    run.write(first, "first_round_probabilities")
    run.write(odds, "bracket_odds")
    run.write(matchups, "matchups")
    if not scenario:
        with open(run.out_dir / (("FIXTURE_" if run.fixtures else "") + "model_inputs.json"), "w") as f:
            json.dump(model_inputs(state, logreg, best, shrink, teams, done, seeds, cfbd_coords), f)
    run.write(ratings, "playoff_team_ratings")
    with open(run.out_dir / (("FIXTURE_" if run.fixtures else "") + "simulation_info.json"), "w") as f:
        json.dump({
            "data_source": run.source,
            "data_through_utc": f"{done['kickoff_utc'].max():%Y-%m-%d %H:%M}",
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
            "sims": run.args.sims, "random_seed": run.args.seed,
            "primary_model": primary,
            "shrink_postseason": bool(run.args.shrink_postseason), "shrink": shrink,
            "results_locked": results,
            "results_detail": results_detail,
            "scenario": scenario,
        }, f, indent=2)

    print(f"\n{run.args.sims:,} simulated brackets, seed {run.args.seed}. "
          f"Primary model: {MODEL_NAMES.get(primary, primary)}")
    if run.args.shrink_postseason:
        print(f"Postseason shrink ON: every playoff game pulled toward 50/50 "
              f"(Elo x{shrink['elo']:.2f}, logistic regression x{shrink['logreg']:.2f} on the log-odds).")

    print("\nFirst round (home team = higher seed, on campus):")
    show_first = pd.DataFrame({
        "Model": first["model"].map(MODEL_NAMES),
        "Away": first["away_seed"].astype(str) + " " + first["away_team"],
        "Home": first["home_seed"].astype(str) + " " + first["home_team"],
        "Away wins": first["p_away_win"].map(pct),
        "Home wins": first["p_home_win"].map(pct),
    })
    print(show_first.to_string(index=False))

    print("\nPlayoff odds (chance of reaching each round):")
    main = odds[odds["model"] == primary].merge(ratings[["team", "elo_rank"]], on="team")
    show_odds = pd.DataFrame({
        "Seed": main["seed"],
        "Team": main["team"],
        "Strength rank": main["elo_rank"],
        "Quarterfinal": main["p_reach_quarterfinal"].map(pct),
        "Semifinal": main["p_reach_semifinal"].map(pct),
        "Final": main["p_reach_final"].map(pct),
        "Win title": main["p_win_title"].map(pct),
    })
    print(show_odds.to_string(index=False))
    print("(Strength rank = current Elo rating among the 12 playoff teams.)")

    mismatched = ratings[(ratings["seed"] - ratings["elo_rank"]).abs() >= 4]
    for r in mismatched.sort_values("seed").itertuples():
        side = "stronger" if r.elo_rank < r.seed else "weaker"
        print(f"Seed vs. strength: {r.team} is the {r.seed} seed but rates {ordinal(r.elo_rank)} "
              f"strongest ({side} than its seed).")

    if comparison is not None:
        c = comparison[comparison["model"] == primary].sort_values("whatif_p_win_title", ascending=False, na_position="last")
        print("\nTitle odds, real bracket vs. what-if:")
        print(pd.DataFrame({
            "Team": c["team"],
            "Seed (real)": c["real_seed"].map(lambda x: "out" if pd.isna(x) else int(x)),
            "Seed (what-if)": c["whatif_seed"].map(lambda x: "out" if pd.isna(x) else int(x)),
            "Real bracket": c["real_p_win_title"].map(lambda x: "-" if pd.isna(x) else pct(x)),
            "What-if": c["whatif_p_win_title"].map(lambda x: "-" if pd.isna(x) else pct(x)),
            "Change": c["change_points"].map(lambda x: "" if pd.isna(x) else ("0.0 pts" if abs(x) < 0.05 else f"{x:+.1f} pts")),
        }).to_string(index=False))

    print_postseason_caution(info, primary, run.args.shrink_postseason)
    print(f"\nCSV files written to {run.out_dir}/")
    print(f"Web page written to {build_site(run.out_dir, run.fixtures, backtest_dir=base_dir)}")
    if scenario:
        print("(What-if results stay in their own folder; the real results and site are unchanged.)")


def model_inputs(state, logreg, best, shrink, teams, done, seeds, cfbd_coords):
    """Everything a web browser needs to compute the same win probabilities for any FBS team.

    Used by the page's "What if?" tool. Elo: rating difference plus home-field bonus.
    Logistic regression: the same five features, divided by the fitted scale, times the
    coefficients (no intercept). Probabilities are then shrunk exactly as in the run.
    """
    season = done[done["season"] == config.CURRENT_SEASON]
    played = set(season["home_team"]) | set(season["away_team"])
    info = teams.drop_duplicates("team").set_index("team")
    seeded = set(seeds["team"])
    rows = []
    for team in sorted(played | seeded):
        is_fbs = team in info.index and str(info.at[team, "classification"]).lower() == "fbs"
        if team not in state.elo or not (is_fbs or team in seeded):
            continue
        if team in cfbd_coords.index:
            lat, lon = cfbd_coords.loc[team]
        elif team in seeded:
            r = seeds.set_index("team").loc[team]
            lat, lon = r["campus_lat"], r["campus_lon"]
        else:
            continue  # no location: travel can't be computed
        pf, pa = state.rolling(team)
        extra = info.loc[team].to_dict() if team in info.index else {}
        rows.append({"team": team, "elo": round(state.elo[team], 3), "pf": round(pf, 4), "pa": round(pa, 4),
                     "lat": float(lat), "lon": float(lon), "record": season_record(done, team),
                     "stadium": extra.get("stadium") if isinstance(extra.get("stadium"), str) else None,
                     "city": extra.get("city") if isinstance(extra.get("city"), str) else None})
    scaler, lr = logreg[0], logreg[-1]
    return {
        "elo_hfa": best["hfa"],
        "shrink": shrink,
        "logreg": {"features": config.FEATURES, "coef": [float(c) for c in lr.coef_[0]],
                   "scale": [float(x) for x in scaler.scale_]},
        "teams": rows,
    }


def compare_odds(base, whatif):
    """Title odds per team and model in the real and what-if brackets (teams in either)."""
    cols = ["model", "team", "seed", "p_win_title"]
    m = base[cols].merge(whatif[cols], on=["model", "team"], how="outer", suffixes=("_real", "_whatif"))
    m = m.rename(columns={"seed_real": "real_seed", "seed_whatif": "whatif_seed",
                          "p_win_title_real": "real_p_win_title", "p_win_title_whatif": "whatif_p_win_title"})
    m["change_points"] = (m["whatif_p_win_title"].fillna(0) - m["real_p_win_title"].fillna(0)) * 100
    return m


def print_postseason_caution(info, primary, shrink_on):
    """Remind the reader how well the model has done on past bowl and playoff games."""
    print()
    post = (info or {}).get("postseason_holdout", {}).get(primary)
    if not post:
        print("CAUTION: playoff games are harder to predict than regular-season games. "
              "Run the backtest to see how this model has done on past postseasons.")
        return
    seasons = info.get("postseason_holdout_seasons") or []
    span = f"{seasons[0]}-{seasons[-1]}" if seasons else "held-out seasons"
    reg_acc = info.get("regular_holdout_accuracy", {}).get(primary)
    coin = 0.6931
    verdict = ("no better than a 50/50 guess" if post["log_loss"] >= coin
               else "better than a 50/50 guess")
    print(f"CAUTION: on {post['n_games']} held-out bowl and playoff games ({span}), this model "
          f"picked {pct(post['accuracy'])} of winners")
    print(f"  (regular season: {pct(reg_acc)}), and its probabilities scored {verdict} "
          f"(log loss {post['log_loss']:.3f}; 50/50 scores {coin:.3f}).")
    print("  Treat these odds as rough.", end="")
    if not shrink_on:
        print(" To pull every playoff game toward 50/50, rerun with --shrink-postseason.")
    else:
        print()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m cfp", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["fetch", "backtest", "simulate", "site", "all"])
    parser.add_argument("--fixtures", action="store_true", help="use SYNTHETIC data (no API key needed)")
    parser.add_argument("--refresh", action="store_true", help="ignore the cache and re-download")
    parser.add_argument("--sims", type=int, default=config.N_SIMS)
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    parser.add_argument("--swap", action="append", metavar='"IN BRACKET=NEW TEAM"',
                        help='what-if: put NEW TEAM in that team\'s spot, e.g. --swap "Boise State=USC" '
                             "(simulate only; repeat for several swaps)")
    parser.add_argument("--shrink-postseason", action="store_true",
                        help="pull playoff win probabilities toward 50/50, by an amount fitted on past postseasons")
    args = parser.parse_args(argv)

    if args.swap and args.command != "simulate":
        parser.error('--swap works with the simulate command: python -m cfp simulate --swap "Boise State=USC"')
    run = Run(args)
    run.banner()
    if args.command == "fetch":
        cmd_fetch(run)
    elif args.command == "backtest":
        cmd_backtest(run)
    elif args.command == "simulate":
        cmd_simulate(run)
    elif args.command == "site":
        print(f"Web page written to {build_site(run.out_dir, run.fixtures)}")
    else:
        cmd_fetch(run)
        prepared = features_with_tuned_elo(run)
        info = cmd_backtest(run, prepared)
        cmd_simulate(run, prepared, info)
    run.banner()
