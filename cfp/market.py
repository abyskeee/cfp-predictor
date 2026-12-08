"""Optional comparison against betting-market win probabilities.

This only runs if you supply data/moneylines.csv with TIMESTAMPED pregame
moneylines. CFBD's /lines endpoint has no capture timestamps, so we cannot
prove those lines were set before kickoff, and we don't use them.

Expected columns in data/moneylines.csv:
    game_id, provider, captured_at_utc, home_moneyline, away_moneyline
"""

import numpy as np
import pandas as pd

from cfp import config

MONEYLINE_FILE = config.DATA_DIR / "moneylines.csv"


def american_to_implied(moneyline):
    """-150 -> 0.600, +130 -> 0.435 (these still include the bookmaker's margin)."""
    ml = np.asarray(moneyline, dtype=float)
    return np.where(ml < 0, -ml / (-ml + 100.0), 100.0 / (ml + 100.0))


def remove_vig(p_home_raw, p_away_raw):
    """Scale the two implied probabilities so they add to 1 (proportional method)."""
    total = p_home_raw + p_away_raw
    return p_home_raw / total


def load_market_probs(games_with_kickoff):
    """Return game_id -> no-vig home win probability, or None if the file is missing.

    Keeps only lines captured before kickoff, from the single provider that
    covers the most games, using the last capture before kickoff.
    """
    if not MONEYLINE_FILE.exists():
        return None
    lines = pd.read_csv(MONEYLINE_FILE)
    lines["captured_at_utc"] = pd.to_datetime(lines["captured_at_utc"], utc=True)
    lines = lines.merge(games_with_kickoff[["game_id", "kickoff_utc"]], on="game_id")
    lines = lines[lines["captured_at_utc"] < lines["kickoff_utc"]]
    lines = lines.dropna(subset=["home_moneyline", "away_moneyline"])
    if lines.empty:
        return None
    provider = lines.groupby("provider")["game_id"].nunique().idxmax()
    lines = lines[lines["provider"] == provider].sort_values("captured_at_utc")
    last = lines.groupby("game_id").tail(1)
    p_home = remove_vig(american_to_implied(last["home_moneyline"]),
                        american_to_implied(last["away_moneyline"]))
    return pd.DataFrame({"game_id": last["game_id"].values, "market_prob_home": p_home,
                         "market_provider": provider})
