"""The two models (Elo baseline, logistic regression) and the scoring metrics."""

import itertools

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cfp import config
from cfp.features import build_features


def make_logreg():
    """Logistic regression on "home minus away" features.

    No intercept and no centering: every feature flips sign when you swap the
    two teams, so P(A beats B) = 1 - P(B beats A) at a neutral site. Home-field
    advantage is learned through the `is_home` feature instead of an intercept.
    """
    return make_pipeline(
        StandardScaler(with_mean=False),
        LogisticRegression(C=config.LOGREG_C, fit_intercept=False, max_iter=1000),
    )


def score(y_true, p_home):
    """Winner accuracy, log loss and Brier score for home-win probabilities."""
    y_true = np.asarray(y_true)
    p = np.clip(np.asarray(p_home, dtype=float), 1e-6, 1 - 1e-6)
    return {
        "n_games": len(y_true),
        "accuracy": accuracy_score(y_true, p >= 0.5),
        "log_loss": log_loss(y_true, p, labels=[0, 1]),
        "brier": brier_score_loss(y_true, p),
    }


def shrink_prob(p, a):
    """Pull a probability toward 50/50: scale its log-odds by `a` (1 = unchanged, 0 = coin flip).

    Symmetric, so shrink_prob(1 - p, a) == 1 - shrink_prob(p, a).
    """
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return 1 / (1 + np.exp(-a * np.log(p / (1 - p))))


def fit_shrink(y_true, p_home, grid=np.linspace(0, 1, 101)):
    """The shrink factor in [0, 1] with the lowest log loss on these games."""
    losses = [log_loss(y_true, shrink_prob(p_home, a), labels=[0, 1]) for a in grid]
    return float(grid[int(np.argmin(losses))])


def tune_elo(games, tune_seasons):
    """Grid-search Elo settings by log loss on `tune_seasons`.

    Only games up to the last tuning season are passed in, so later
    (held-out) seasons cannot influence the chosen settings.
    """
    last = max(tune_seasons)
    subset = games[games["season"] <= last]
    results = []
    for k, hfa, regress in itertools.product(*config.ELO_GRID.values()):
        feats, _ = build_features(subset, k=k, hfa=hfa, regress=regress)
        scored = feats[feats["season"].isin(tune_seasons)]
        ll = score(scored["home_win"], scored["elo_prob_home"])["log_loss"]
        results.append({"k": k, "hfa": hfa, "regress": regress, "log_loss": ll})
    results.sort(key=lambda r: r["log_loss"])
    return results[0], results
