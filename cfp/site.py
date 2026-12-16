"""Build a one-file web page from the latest outputs.

    python -m cfp site      (also runs automatically at the end of `simulate` and `all`)

The page is plain HTML with the numbers embedded, so it opens straight from disk
and can be hosted anywhere (a shared link, GitHub Pages, Netlify). It holds only
finished results: no API key, no raw API data.
"""

import json
import math
from pathlib import Path

import pandas as pd

from cfp import config

TEMPLATE = Path(__file__).with_name("site_template.html")


def _records(path):
    """CSV rows as plain dicts (NaN -> None, floats rounded), or [] if the file is missing."""
    if not path.exists():
        return []
    df = pd.read_csv(path).drop(columns=["data_source"], errors="ignore")
    rows = df.to_dict("records")
    for row in rows:
        for k, v in row.items():
            if isinstance(v, float):
                row[k] = None if math.isnan(v) else round(v, 4)
    return rows


def _json(path):
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


def site_data(out_dir, fixtures=False, backtest_dir=None):
    """Everything the page shows. A what-if folder keeps its own bracket and odds,
    but the model's track record comes from `backtest_dir` (the main results)."""
    prefix = "FIXTURE_" if fixtures else ""
    f = lambda name: out_dir / f"{prefix}{name}"
    b = lambda name: Path(backtest_dir or out_dir) / f"{prefix}{name}"
    odds = _records(f("bracket_odds.csv"))
    if not odds:
        raise SystemExit(f"No simulation results in {out_dir}. Run `python -m cfp all` first.")
    bracket = lambda name: out_dir / f"bracket_{name}" if (out_dir / f"bracket_{name}").exists() \
        else config.BRACKET_DIR / name
    seeds = pd.read_csv(bracket("seeds.csv"))
    games = pd.read_csv(bracket("games.csv")).fillna("")
    games["neutral_site"] = games["neutral_site"].astype(str).str.lower() == "true"
    return {
        "fixtures": fixtures,
        "periods": {"development": [config.DEV_SEASONS[1], config.DEV_SEASONS[-1]],
                    "holdout": [config.HOLDOUT_SEASONS[0], config.HOLDOUT_SEASONS[-1]]},
        "run": _json(f("simulation_info.json")),
        "backtest": _json(b("model_choice.json")),
        "seeds": seeds[["seed", "team", "record", "bid"]].to_dict("records"),
        "games": games.to_dict("records"),
        "odds": odds,
        "first_round": _records(f("first_round_probabilities.csv")),
        "matchups": _records(f("matchups.csv")),
        "ratings": _records(f("playoff_team_ratings.csv")),
        "summary": _records(b("backtest_summary.csv")),
        "by_season": _records(b("backtest_by_season.csv")),
        "calibration": _records(b("postseason_calibration.csv")),
        "comparison": _records(f("comparison.csv")),
        "model_inputs": _json(f("model_inputs.json")),
        "season_upsets": season_upsets(b("backtest_predictions.csv")),
        "presets": _json(config.BRACKET_DIR / "whatif_presets.json") or [],
    }


def season_upsets(path, season=config.CURRENT_SEASON, top=10):
    """The current season's biggest upsets by each model's pregame odds, plus how often the underdog won.

    These are the backtest's out-of-sample predictions: the logistic regression for a
    season is trained only on earlier seasons, and Elo uses only games before kickoff.
    """
    if not path.exists():
        return {}
    p = pd.read_csv(path)
    p = p[p["season"] == season]
    if p.empty:
        return {}
    out = {"season": season, "n_games": int(len(p)), "underdog_wins": {}, "games": []}
    keep = set()
    for name, col in {"elo": "elo_prob_home", "logreg": "logreg_prob_home"}.items():
        win_p = p[col].where(p["home_win"] == 1, 1 - p[col])
        p = p.assign(**{f"w_{name}": win_p})
        out["underdog_wins"][name] = int((win_p < 0.5).sum())
        keep |= set(p.nsmallest(top, f"w_{name}").index)
    for _, r in p.loc[sorted(keep)].iterrows():
        home_won = r["home_win"] == 1
        out["games"].append({
            "date": str(pd.Timestamp(r["kickoff_utc"]).tz_convert("America/New_York").date()),
            "winner": r["home_team"] if home_won else r["away_team"],
            "loser": r["away_team"] if home_won else r["home_team"],
            "score": f"{max(r['home_points'], r['away_points'])}-{min(r['home_points'], r['away_points'])}",
            "winner_home": bool(home_won),
            "chance": {"elo": round(float(r["w_elo"]), 4), "logreg": round(float(r["w_logreg"]), 4)},
        })
    return out


def build_site(out_dir, fixtures=False, backtest_dir=None):
    """Write <out_dir>/site/index.html and return its path."""
    data = site_data(Path(out_dir), fixtures, backtest_dir)
    # "</" must not appear inside the <script> block, or a value could close it early.
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    html = TEMPLATE.read_text().replace("/*__CFP_DATA__*/null", payload, 1)
    site_dir = Path(out_dir) / "site"
    site_dir.mkdir(exist_ok=True)
    path = site_dir / "index.html"
    path.write_text(html)
    return path
