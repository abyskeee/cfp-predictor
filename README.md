# 2026–27 College Football Playoff predictor

A command-line project that:

1. pulls historical FBS games from the [CollegeFootballData (CFBD) API](https://collegefootballdata.com) and caches them locally,
2. builds an **Elo** baseline and a **logistic regression** from pregame-only features,
3. backtests both **chronologically**, season by season, with a final held-out period,
4. simulates the real 2026–27 CFP bracket 20,000 times with a fixed random seed.

Built with pandas, NumPy, scikit-learn and requests.

> **Status:** the [live page](https://abyskeee.github.io/cfp-predictor/) runs on **real CollegeFootballData.com data**.
> GitHub Actions reruns the full pipeline every 6 hours using the `CFBD_API_KEY` repository secret (see *Web page* below).
> Fixture mode (`--fixtures`) still exists for tests and for trying the code without a key. Its outputs go to
> `outputs/fixture/`, and every number there is made up.

---

## Setup (macOS / Linux)

```bash
cd ~/cfp-predictor
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Get a free API key at <https://collegefootballdata.com/key>, then do **one** of these:

```bash
export CFBD_API_KEY=your_key_here         # for this shell session only
# or
cp .env.example .env                      # then paste the key into .env (git ignores .env)
```

## Run

```bash
python -m cfp all              # fetch -> backtest -> simulate (real data, needs the key)
python -m cfp fetch            # download/cache data and write the coverage report
python -m cfp backtest         # tune Elo + chronological backtest
python -m cfp simulate         # simulate the bracket (20,000 runs, seed 2026)
python -m cfp all --fixtures   # same pipeline on SYNTHETIC data, no key needed
python -m cfp site            # rebuild the web page from the latest outputs
python -m pytest -q            # tests (run on synthetic data)
```

Options: `--sims 50000`, `--seed 7`, `--refresh` (ignore the cache and re-download everything),
`--shrink-postseason` (pull every playoff game toward 50/50; see *Postseason caution* below).

The first real run makes about 32 API calls: 2 per season for 2012–2026, plus `/teams` and `/venues`.
After that, past seasons come from `data/cache/`. Cached 2026 responses expire after 6 hours.

## Your bracket vs. the model

The page's "Your bracket vs. the model" section lets visitors pick a winner for all 11 games and compares them with
the model's bracket (the favourite in every game): expected points (1/2/4/8 per round, 28 in all), best possible
score, the champion pick's title chance, the chance every pick is right, and a list of disagreements. Once games are
played it shows points so far and marks each pick right or wrong. A pick made after a game is decided earns nothing.

Picks are saved in the visitor's browser (localStorage), so they come back on every visit on that device. Copy link
puts the picks in the address (`#picks-…`, one character per game) to open them on another device or share them;
a shared link opens read-only with an option to save it. There is no server, so nothing is collected.
The model's bracket is re-picked until the first game is decided, then saved alongside the visitor's picks.

## What-if brackets

**On the web page:** the "What if…?" section lets anyone pick a playoff spot and type any FBS team
(or a playoff team, to make two teams trade seeds). The browser then simulates the real and what-if brackets with the
same random numbers and switches the whole page to the what-if bracket, with a "Back to real bracket" button.
It uses `model_inputs.json`, which each run exports: every FBS team's rating, recent scoring, campus and record,
plus the logistic regression's weights. A test checks that this reproduces the Python model's probabilities.

**Strength adjustments (web page only):** the same section can raise or lower a team's rating for news the model
can't see, such as an injured or ineligible player. Rating points feed both models; −100 takes a team from 50% to
about 36% in an even game. One-click presets live in `data/bracket_2026/whatif_presets.json`
(`label`, `team`, `points`, and optional `reason`, `note`, `source`); edit or empty that file and rerun
`python -m cfp site`. The main forecast never uses these adjustments.

**From the command line** (also writes CSVs and a separate what-if page):

```bash
python -m cfp simulate --swap "Boise State=USC"                  # USC takes Boise State's spot
python -m cfp simulate --swap "Texas=USC"                        # USC as the 5 seed hosts at the Coliseum
python -m cfp simulate --swap "BYU=Indiana"                      # two bracket teams trade seeds
python -m cfp simulate --swap "Boise State=USC" --swap "Iowa=Ohio State"   # several at once
```

`"A=B"` puts team B in team A's spot; if B is already in the bracket, the two trade places.
Any team with games in the data can be used, with its current rating, campus location and 2026 record.
A new 5–8 seed hosts its first-round game at its own stadium. Names follow CollegeFootballData.com
(common nicknames like "Southern Cal" and "Miami (FL)" also work; a misspelling gets suggestions).

The run prints every team's title odds in the real bracket next to the what-if one, using the same random seed.
Everything goes to `outputs/real/whatif/<scenario>/`, including `comparison.csv` and a what-if web page
(`site/index.html`) with a banner and each team's change. The real results and the public site are not touched.
Finished playoff games that involve a swapped spot are ignored in the what-if.

## Rerunning before kickoff

```bash
source .venv/bin/activate
python -m cfp all        # picks up newly completed 2026 games once the 6-hour cache expires
python -m cfp all --refresh   # force a fresh download right now
```

* **Before the first round (Fri Dec 18):** run `python -m cfp all`. Every playoff team has finished its season, so ratings should barely change.
* **Before the quarterfinals, semifinals or final:** just rerun. Finished playoff games are read from CFBD automatically:
  the program matches each completed 2026 postseason game to its bracket slot (only teams that can meet there,
  within 2 days of the scheduled date) and locks in the winner. The run prints each game it found, with the score.
* `data/bracket_2026/results.csv` is now only for corrections, or for a game CFBD hasn't posted yet
  (for example `R1_8v9,Indiana`). Its rows override CFBD, and the run warns you if the two disagree.
* Check the printed line `Ratings use completed games through ...` to confirm the data is current.

## Web page

**Live site: https://abyskeee.github.io/cfp-predictor/** — rebuilt by GitHub Actions
(`.github/workflows/update-site.yml`) every 6 hours, on every push to `main`, and on demand
from the repository's Actions tab ("Run workflow"). Each run tests the code first and publishes nothing if a test fails.
The API key lives in the repository secret `CFBD_API_KEY`; CFBD downloads are cached between runs.


Every `simulate` or `all` run also writes `outputs/real/site/index.html`, a one-file page with the title odds,
the bracket with each team's chance to win every game, seed vs. strength, the postseason caution and the backtest record.
Open it in a browser, or host it anywhere (it holds only finished results, never your API key).
`python -m cfp site` redraws it from the latest outputs without rerunning anything.
The page is built from `cfp/site_template.html` by `cfp/site.py`.

## Outputs (`outputs/real/`; fixture runs write `outputs/fixture/FIXTURE_*.csv`)

Every CSV starts with a `data_source` column: `CFBD_API` or `FIXTURE_SYNTHETIC_NOT_REAL`.

| File | Contents |
|---|---|
| `data_coverage.csv` | Per season: games, completed games, final scores, exact kickoff times, venue IDs/coordinates, neutral-site and postseason counts |
| `elo_tuning.csv` | Log loss for every Elo setting in the grid (development seasons only) |
| `backtest_summary.csv` | Accuracy, log loss and Brier score by period (development / holdout) × game type (all / regular / postseason) × model, with `n_games` |
| `backtest_by_season.csv` | The same metrics for each season |
| `backtest_predictions.csv` | Every game's pregame probabilities from both models |
| `market_comparison.csv` | Model vs no-vig market probabilities on the same games, or the reason it was skipped |
| `logreg_coefficients.csv` | Standardized coefficients of the final logistic regression |
| `first_round_probabilities.csv` | Win probabilities for each first-round game (both models), plus the simulated rate as a check |
| `bracket_odds.csv` | For each team: P(reach quarterfinal), P(reach semifinal), P(reach final), P(win title), for both models |
| `matchups.csv` | Every pairing that can happen in each playoff game: how often it happened in the simulations (`p_meet`) and each side's win chance (`p_a_wins`, `p_b_wins`), for both models |
| `playoff_team_ratings.csv` | Each playoff team's current Elo rating and its rank among the 12 (`elo_rank`) |
| `postseason_calibration.csv` | Held-out bowl/playoff log loss with and without the postseason shrink, and the shrink factor `--shrink-postseason` uses |
| `simulation_info.json` | Data date, number of simulations, random seed and shrink setting for the latest simulation (shown on the web page) |
| `model_choice.json` | Tuned Elo settings, the primary model, its held-out postseason record and the shrink factors |

---

## How it works

### Data (`cfp/cfbd.py`, `cfp/data.py`)
* `/games` for 2012–2026, regular season and postseason, `classification=fbs` (FBS teams and their FCS opponents).
  Fields used: final score, `startDate` (kickoff, UTC), `startTimeTBD`, `neutralSite`, `venueId`.
* `/venues` for stadium coordinates, and `/teams` for each team's home-stadium coordinates (used for travel distance).
* **Coverage:** `python -m cfp fetch` writes `data_coverage.csv` so you can see the actual coverage instead of trusting a claim.
  CFBD has FBS game results going back many decades. Kickoff times and venue IDs are generally present in the modern era, and games with a TBD time are counted separately in the report.
  Only completed games with both scores and a kickoff timestamp are used.

### Features: no future information (`cfp/features.py`)
One pass through the games in kickoff order. For each game, the code **records the features from the current state first**,
and **then** updates the state with that game's final score. A game's own result, and anything after it, can never reach its features.
`tests/test_pipeline.py` checks this two ways: it rewrites one game's score, and it truncates the data at a cutoff date.

| Feature | Meaning |
|---|---|
| `elo_diff` | Pregame Elo, home − away (Elo built only from earlier games) |
| `is_home` | 1 for a true home game, 0 for a neutral site |
| `travel_diff_1000km` | (away travel − home travel) to the venue, in 1000 km |
| `roll_pf_diff`, `roll_pa_diff` | Points scored and allowed over each team's last 8 games, home − away. These are shrunk toward a default when a team has few games |

Nothing uses that game's box score or any full-season rating such as SP+ or end-of-season Elo.

**Elo:** margin-of-victory multiplier, home-field bonus in Elo points, and each team pulled part of the way back toward the mean every offseason.
New FBS teams start at 1500; FCS and lower teams start at 1200.
K, home-field bonus and offseason regression are chosen by grid search on **development seasons only**.

**Logistic regression:** standardized features, **no intercept**. Every feature flips sign when the two teams swap,
so at a neutral site P(A beats B) = 1 − P(B beats A), and home-field advantage comes from `is_home`.

### Backtest (`cfp/backtest.py`)
* 2012–2014: burn-in only (ratings warm up; these seasons are never scored).
* **Development, 2015–2022:** Elo tuning and choosing the primary model. Scored seasons are 2016–2022.
* **Held-out, 2023, 2024, 2025 and completed 2026 games:** scored once. No setting is chosen from these seasons.
* For each test season S, the logistic regression is retrained on seasons 2015 to S−1 (an expanding window).
* Postseason games are reported separately, with their sample size (`n_games`). The samples are small (a few dozen to ~40 bowl/playoff games per season), so expect wide uncertainty.

### Market comparison (`cfp/market.py`)
This only runs if you provide `data/moneylines.csv` with **timestamped** pregame moneylines:
`game_id, provider, captured_at_utc, home_moneyline, away_moneyline`.
It keeps the last line captured before kickoff, uses the single provider with the most games,
removes the bookmaker margin by proportional normalization, and compares on exactly the same games.
CFBD's `/lines` data has no capture timestamps, so this project does not use it.

### Bracket (`data/bracket_2026/`, `cfp/bracket.py`)
* `seeds.csv` and `games.csv` hold the bracket announced on Dec 6, 2026. `SOURCES.md` lists where it came from and how it was checked.
* `validate_bracket` checks the official 12-team structure:
  * seeds 5–8 host 9–12 on campus, and the venue matches the host's campus,
  * byes go to seeds 1–4, and each faces the correct first-round winner,
  * the semifinal paths are 1/4 vs 2/3,
  * all later rounds are at neutral sites.
* With real data, the first-round games are also checked against CFBD's 2026 postseason listing (the home team and the neutral flag).
* The simulator computes win probabilities for every possible pairing at each game's site, then plays the bracket 20,000 times (`numpy.random.default_rng(2026)`).

### Postseason caution and `--shrink-postseason`
Bowl and playoff games are much harder to predict than regular-season games (opt-outs, long layoffs).
In the held-out seasons both models picked only about 53–55% of postseason winners, and their probabilities
scored about the same as a 50/50 guess. With only 134 games that could be bad luck, but it could also be real.
The simulation prints this caution under the odds table, using the numbers from your latest backtest.

`--shrink-postseason` multiplies each playoff game's log-odds by a factor between 0 and 1, which pulls every game toward 50/50.
The factor is fitted on every completed postseason game so far.
To check that it helps, the backtest scores each held-out season using a factor fitted only on earlier postseasons.
**It is off by default:** in that check it made Elo slightly worse and the logistic regression only slightly better.
Compare the two runs and treat the gap between them as part of the uncertainty.

The odds table also shows each team's **strength rank** (Elo among the 12 playoff teams) next to its seed,
and names any team whose seed and strength rank differ by 4 or more.

## Limitations worth knowing
* Ratings are fixed during a simulation; a team's rating doesn't change between rounds within one simulated bracket.
* The model knows nothing about injuries, opt-outs, coaching changes or quarterback changes.
* Quarterfinals and later are treated as neutral (`is_home = 0`), but the travel feature still counts distance.
  This matters most for Georgia playing the Peach Bowl in Atlanta, about 100 km from campus.
* The 2020 (COVID) season is included as-is.
* The official CFP website could not be read automatically. The bracket was cross-checked against four secondary sources; compare it with collegefootballplayoff.com yourself.
