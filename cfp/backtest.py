"""Chronological, season-by-season backtest of Elo vs logistic regression.

For every test season S, the logistic regression is trained only on seasons
before S (an expanding window), then predicts every game in S. Its inputs are
pregame features, so nothing from S's results is used to predict S.

Seasons are split into:
  * development (config.DEV_SEASONS): used to tune Elo and pick the primary model
  * held-out (config.HOLDOUT_SEASONS): scored once at the end, never used for choices
"""

import numpy as np
import pandas as pd

from cfp import config
from cfp.market import load_market_probs
from cfp.models import fit_shrink, make_logreg, score, shrink_prob


def rolling_predictions(feats):
    first_train = config.DEV_SEASONS[0]
    test_seasons = config.DEV_SEASONS[1:] + config.HOLDOUT_SEASONS
    out = []
    for season in test_seasons:
        train = feats[(feats["season"] >= first_train) & (feats["season"] < season)]
        test = feats[feats["season"] == season]
        if test.empty or train.empty:
            continue
        model = make_logreg().fit(train[config.FEATURES], train["home_win"])
        pred = test[["game_id", "season", "season_type", "kickoff_utc", "home_team",
                     "away_team", "home_points", "away_points", "home_win", "elo_prob_home"]].copy()
        pred["logreg_prob_home"] = model.predict_proba(test[config.FEATURES])[:, 1]
        pred["period"] = "holdout" if season in config.HOLDOUT_SEASONS else "development"
        pred["train_seasons"] = f"{first_train}-{season - 1}"
        out.append(pred)
    return pd.concat(out, ignore_index=True)


def _metric_rows(preds, models, group_cols):
    rows = []
    subsets = {"all": preds, "regular": preds[preds["season_type"] == "regular"],
               "postseason": preds[preds["season_type"] == "postseason"]}
    for game_type, sub in subsets.items():
        for keys, grp in (sub.groupby(group_cols) if group_cols else [((), sub)]):
            if grp.empty:
                continue
            keys = keys if isinstance(keys, tuple) else (keys,)
            for name, col in models.items():
                row = dict(zip(group_cols, keys))
                row.update({"game_type": game_type, "model": name})
                row.update(score(grp["home_win"], grp[col]))
                rows.append(row)
    return pd.DataFrame(rows)


MODELS = {"elo": "elo_prob_home", "logreg": "logreg_prob_home"}


def postseason_calibration(preds):
    """How much to pull postseason probabilities toward 50/50, and whether that has helped.

    * shrink_final: fitted on every completed postseason game so far; used by
      `simulate --shrink-postseason`.
    * holdout_*: each held-out season S uses a shrink fitted only on postseasons
      before S (the same expanding window as the logistic regression), so the
      comparison shows what the shrink would really have done.
    """
    post = preds[preds["season_type"] == "postseason"]
    rows, shrink = [], {}
    for name, col in MODELS.items():
        shrink[name] = fit_shrink(post["home_win"], post[col]) if len(post) else 1.0
        scored = []
        for season in sorted(post.loc[post["period"] == "holdout", "season"].unique()):
            before, test = post[post["season"] < season], post[post["season"] == season].copy()
            a = fit_shrink(before["home_win"], before[col]) if len(before) else 1.0
            test["shrunk"] = shrink_prob(test[col], a)
            scored.append(test)
        row = {"model": name, "shrink_final": shrink[name],
               "fitted_on": f"{int(post['season'].min())}-{int(post['season'].max())} postseasons"
               if len(post) else "none"}
        if scored:
            h = pd.concat(scored)
            raw, shr = score(h["home_win"], h[col]), score(h["home_win"], h["shrunk"])
            row.update({"holdout_n_games": raw["n_games"], "holdout_accuracy": raw["accuracy"],
                        "holdout_log_loss_raw": raw["log_loss"],
                        "holdout_log_loss_shrunk": shr["log_loss"],
                        "coin_flip_log_loss": np.log(2)})
        rows.append(row)
    return pd.DataFrame(rows), shrink


def run_backtest(feats, games):
    preds = rolling_predictions(feats)
    summary = _metric_rows(preds, MODELS, ["period"])
    by_season = _metric_rows(preds, MODELS, ["season"])
    by_season = by_season[by_season["game_type"] == "all"]

    # Pick the primary model on DEVELOPMENT log loss only
    dev = summary[(summary["period"] == "development") & (summary["game_type"] == "all")]
    primary = dev.sort_values("log_loss").iloc[0]["model"]

    # Optional market comparison, on exactly the same games
    market = load_market_probs(games)
    if market is not None:
        both = preds.merge(market, on="game_id", how="inner")
        market_cmp = _metric_rows(both, {**MODELS, "market_no_vig": "market_prob_home"}, ["period"])
        market_cmp["provider"] = both["market_provider"].iloc[0] if len(both) else None
    else:
        market_cmp = pd.DataFrame([{
            "status": "skipped",
            "reason": "No timestamped pregame moneylines (data/moneylines.csv). CFBD /lines "
                      "has no capture timestamps, so it is not used.",
        }])
    calibration, shrink = postseason_calibration(preds)
    return {"predictions": preds, "summary": summary, "by_season": by_season,
            "market": market_cmp, "primary_model": primary,
            "calibration": calibration, "shrink": shrink}
