"""Project-wide settings. Change values here instead of hunting through the code."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
BRACKET_DIR = DATA_DIR / "bracket_2026"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# CollegeFootballData API
CFBD_BASE_URL = "https://api.collegefootballdata.com"
CFBD_KEY_ENV = "CFBD_API_KEY"
# Cached responses for the current season expire so that a rerun before
# kickoff picks up newly completed games. Past seasons never expire.
CURRENT_SEASON_CACHE_HOURS = 6

# Seasons to pull, and how each one is used
FIRST_SEASON = 2012
CURRENT_SEASON = 2026
BURN_IN_SEASONS = [2012, 2013, 2014]  # Elo/rolling warm-up only, never scored
DEV_SEASONS = list(range(2015, 2023))  # 2015-2022: tuning and model selection
HOLDOUT_SEASONS = [2023, 2024, 2025, 2026]  # final held-out period (2026 = completed games so far)

# Elo settings. These are starting values; `tune_elo` searches a small grid
# using DEV_SEASONS only, so the held-out seasons never influence them.
ELO_MEAN = 1500.0
ELO_NEW_NON_FBS = 1200.0  # FCS and lower teams start well below FBS average
ELO_GRID = {
    "k": [20.0, 25.0, 30.0],
    "hfa": [45.0, 55.0, 65.0],  # home-field advantage, in Elo points
    "regress": [0.25, 0.33, 0.50],  # fraction pulled back toward the mean each offseason
}

# Rolling scoring features: averages over each team's last N completed games
ROLLING_GAMES = 8

# Logistic regression inputs. Each is "home minus away" (or a home flag),
# so the model can run without an intercept and treat neutral-site games symmetrically.
FEATURES = [
    "elo_diff",  # pregame Elo, home minus away
    "is_home",  # 1 if true home game, 0 if neutral site
    "travel_diff_1000km",  # (away travel - home travel) / 1000 km
    "roll_pf_diff",  # rolling points scored, home minus away
    "roll_pa_diff",  # rolling points allowed, home minus away
]
LOGREG_C = 1.0

# Bracket simulation
N_SIMS = 20_000
RANDOM_SEED = 2026
