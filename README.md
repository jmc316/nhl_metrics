# nhl_metrics

nhl_metrics is a Python project that forecasts NHL regular-season game results, projects final standings, and simulates playoff outcomes.

The project pulls schedule and standings data from the NHL API, engineers team performance and travel features, trains and applies a scikit-learn random forest model, writes daily prediction artifacts to CSV, and generates visual outputs (including per-game SHAP explanations) to summarize predictions.

## Overview

- Builds and updates a multi-season NHL game dataset in output/season_schedules/ from live API data.
- Engineers a broad set of schedule, team, player, and goalie features from historical results (see [Model](#model) below for the subset actually used to train the model), including:
  - team Elo ratings
  - points percentage, goal differential, corsi/fenwick, power play/penalty kill percentage (season-to-date and rolling windows)
  - starting goalie save percentage and goals-against average (overall and by strength state)
  - lineup strength, based on a weighted value of each roster player's recent production
  - rest days, games played, travel distance, and time zones crossed over recent windows
  - rivalry, market intensity, and other schedule/venue context (outdoor venues, altitude, home openers, etc.)
  - playoff series state features
- Predicts future game scores day by day for the active schedule.
- Converts predicted game outcomes into projected standings with NHL tiebreak logic and playoff seeding.
- Simulates playoff brackets (Rounds 1-4) and predicts series and game progression.
- Runs Monte Carlo-style simulations (n iterations) to estimate probabilities for:
  - playoff qualification
  - seed outcomes
  - reaching later rounds
  - winning the Stanley Cup
- Refreshes upcoming moneylines from The Odds API and tracks simulated Kelly-criterion betting returns against the model's predictions.
- Tracks model versions and live prediction accuracy with MLflow (see [Model Versioning And Monitoring](#model-versioning-and-monitoring)).
- Provides a terminal UI for:
  - updating schedule and feature data
  - training the model
  - running current, historical, or date-range predictions
  - running playoff probability simulations
- Provides `daily_update.py` to run the full pipeline (schedule, features, training, predictions) without prompts.

![Playoff Probabilities](images/sample_playoff_tree.png)

## Model

Game outcomes (home team win/loss) are predicted with a scikit-learn `RandomForestClassifier` (300 trees, `max_depth=10`, `min_samples_leaf=45`, `max_features='sqrt'`), defined in [utils/skl_utils.py](utils/skl_utils.py). The model is validated with a walk-forward, season-by-season split: for each season N (after the first), the model trains on all prior seasons and validates on season N, so validation always predicts strictly future data. A final model is then re-fit on all completed games for live predictions.

### Features

The model is trained on the following relative (home-minus-away, unless noted) and standalone features, selected in `preprocess_feature_data()` from the full engineered feature set:

- Relative team Elo rating
- Home team's regular season game-number percentage (a proxy for how far into the season the game falls)
- Relative lineup strength (weighted value of each team's active roster)
- Relative time zones crossed over the last 7 and 4 days
- Relative games played over the last 7 days
- Relative penalty kill percentage over the last 5 and 20 games
- Relative corsi percentage over the last 5 and 20 games
- Relative even-strength and power-play starting goalie save percentage over the last 3 games
- Whether the home team is returning home after a 3+ game road trip (boolean)
- Rivalry level of the matchup (division/conference/neither)
- Venue (label encoded) and venue timezone (target encoded)

### Validation Metrics

Metrics below are averaged across all walk-forward validation folds:

| Metric | Value |
| --- | --- |
| Baseline Accuracy (always pick home team) | 0.537 |
| Model Validation Accuracy | 0.5869 |
| Target AUC | 0.68 |
| Model Validation AUC | 0.6177 |
| Model Validation Log Loss | 0.6704 |
| Model Validation Brier Score | 0.2389 |

Permutation importance and pairwise feature correlations (>|0.7|) are also printed to the terminal at the end of each training run for further feature diagnostics.

### Prediction Explainability (SHAP)

For each predicted game, a SHAP waterfall chart is generated via `explain_predictions()` in [utils/skl_utils.py](utils/skl_utils.py), showing how each feature pushed the predicted home win probability up or down from the model's baseline. These are saved alongside the day's other prediction artifacts as `shap_{home}_{away}_{date}.png` under output/season_predictions/{date}/.

### Starting Goalie Model

[The XGBoost goalie model](start_goalie/start_goalie_xgb.py) scores one row per
candidate goalie per team-game. Historical candidates are goalies who started
or backed up in the team's previous five games; future candidates come from
current NHL rosters. The model uses recent starts, workload, prior-start
performance, team usage patterns, rest, and opponent strength. Five boosters
trained with different seeds average their probabilities, which sum to 1 within
each team-game.

Walk-forward validation trains on prior seasons and reports top-pick accuracy,
candidate coverage, and log loss. Games whose actual starter wasn't in the
historical candidate pool are excluded from fitting. The all-games log loss
still counts them, assigning the missed starter a probability of 0.01.

For the remaining regular-season schedule, [the simulator](start_goalie/start_goalie_sim.py)
rolls forward 20 times by default. Each run samples a starter and backup for
each team's next game, so later games use updated rest and start histories.
The final probabilities average the scores across runs, not the sampled picks.
The game-outcome features use each team's highest-probability starter.

## Requirements

- Python 3.12+ (required by the pinned `shap` release)
- pip
- Internet access (for live NHL API pulls)

## Installation

1. Create and activate a virtual environment (recommended).
2. Install dependencies from project root:

```bash
pip install -r requirements.txt
```

## Running The App

Start from main.py, which launches the terminal UI:

```bash
python main.py
```

The menu offers:
  1. Update Schedule Data (pulls results and future games from the NHL API; does not refresh odds)
  2. Update Feature Data (predicts starters with the registered goalie champion first)
  3. Train Model (trains and registers both models in MLflow; requires saved game-outcome features)
  4. Run Inference:
     - Update to-date predictions
     - Update historic predictions (as-of date)
     - Update a range of historic predictions (start and end dates)
  5. Playoff Spot Probability (to-date or as-of date; prompts for simulation count n)
  6. Exit

To run the whole pipeline without the menu:

```bash
python daily_update.py
```

The daily update calls standalone steps in order. They share saved files and
registered models rather than passing data in memory:

| Step | Output |
| --- | --- |
| `sched_update` | `output/season_schedules` |
| `update_odds_file` | `util_data/all_time_schedule_odds.csv` |
| `update_start_goalie_features` | `output/start_goalie_feature_sets` |
| `train_daily_start_goalie_model` | MLflow: `start_goalie_xgb_model` |
| `run_start_goalie_inference` | `output/start_goalie_predictions` |
| `update_game_features` | `output/season_feature_sets` |
| `train_model` | MLflow: `skl_rf_model` |
| `yesterday_predict` and `todate_predict` | `output/season_predictions` |

Goalie candidate features are saved as one `{season}_start_goalie_feature_data.csv`
per season. Goalie training and inference load and combine those files. Training is
skipped once no regular-season games remain. Inference uses the registered
champion and simulates only unplayed regular-season games. Goalie predictions are
saved as `{season}_start_goalie_predictions.csv` and overwritten on refresh.
Playoff rounds score starters directly in memory without writing goalie
prediction or feature CSVs. The sklearn feature step reads the saved seasonal
predictions alongside the schedule without modifying the schedule CSVs.

### MLflow Dashboard

From the project root, start the dashboard in a separate terminal:

```powershell
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Keep that terminal open and visit <http://127.0.0.1:5000>. Training can write
to the SQLite database even when the dashboard is off.

### Model Versioning And Monitoring

Both models use the local `mlflow.db` tracking store. The game-outcome model
uses the `nhl_metrics` experiment; the starting-goalie model uses
`nhl_metrics_start_goalie`.

**Game-outcome versioning**
  - Each training run logs validation metrics (Brier, log loss, constant-rate
    baseline), params, SHAP and permutation importance, and registers the model
    as `skl_rf_model`.
  - A new version gets the `champion` alias only if it passes a sanity check:
    validation log loss must beat the baseline and be no more than 2% worse than
    the current champion. The run is tagged `promoted` and `promotion_reason`.
    The first model is always promoted.
  - Inference loads the `champion` version and tags each inference run with
    `model_version` (`temporary_fit` for historic replays that fit a model on the fly).
  - To roll back, point the alias at an older version:

```python
from mlflow import MlflowClient
MlflowClient().set_registered_model_alias("skl_rf_model", "champion", <version>)
```

**Starting-goalie versioning**
  - Training registers `start_goalie_xgb_model` and logs walk-forward metrics
    and feature importance. After the first promotion, a new version must beat
    the previous-starter baseline in top-pick accuracy and stay within 2% of
    the champion's covered-games log loss, when that metric is available.
  - Both regular-season and playoff inference require a compatible
    `BaggedSoftmaxModel` version tagged with the `champion` alias. If the alias
    still points to the old single XGBoost classifier, train and promote a
    compatible version before running inference. Only load model artifacts
    from a trusted registry and artifact store.

**Monitoring**
  - Each prediction pass (`todate_predict`, `historic_predict`) opens an `inf_` run
    that logs live metrics from saved predictions vs. actual results:
    `live_[reg_|playoff_]{n_scored,n_unscored,brier,log_loss,brier_baseline}_{30d|season}`.
  - Alerts are printed as `*** MODEL ALERT: ... ***` and logged as `alert_count`
    plus `alert` / `alert_reasons` tags when:
    - completed games in the last 30 days have no saved prediction, or
    - the 30-day live Brier exceeds the champion's validation Brier by more than 0.02
      (checked once at least 100 games are scored).
  - Thresholds live in `constants.py` (`promotion_max_log_loss_increase`,
    `live_alert_min_games`, `live_alert_max_brier_increase`).

## Automatic Odds Updates (Free)

After the schedule update, `daily_update.py` calls `update_odds_file()` in
[odds.py](odds.py) as a separate step. It reads scores from the saved schedule,
refreshes upcoming NHL moneylines from [The Odds API](https://the-odds-api.com/),
and writes to `util_data/all_time_schedule_odds.csv`. The saved odds feed the
Kelly-criterion returns tracking and the per-game bet sizing printed with each
prediction run (see [pred_returns.py](pred_returns.py)). Only the free `h2h`
(moneyline) endpoint is used; no historical odds are pulled.

### Configuration

The endpoint URL and sportsbook are set in [constants.py](constants.py) (`odds_url`,
`odds_book`). The API key is read from the `ODDS_API_KEY` environment variable
(`odds_api_key`) and must never be committed. [odds.py](odds.py) has no
command-line entry point. To refresh only the odds from the saved schedule,
run `python -c "from odds import update_odds_file; update_odds_file()"` from the
project root.

1. Get a free API key at <https://the-odds-api.com/#get-access> (500 credits/month).
2. Set the key in your environment, for example in PowerShell for the current session:

   ```powershell
   $env:ODDS_API_KEY = '<your API key>'
   ```

   To persist it, add `ODDS_API_KEY` under Windows Environment Variables and restart
   any terminal or editor that launches the app.
3. DraftKings is the default sportsbook. To change it, set `odds_book` to a
   [bookmaker slug](https://the-odds-api.com/sports-odds-data/bookmaker-apis.html).
   Both prices always come from the same bookmaker and two-way `h2h` market
   (full-game winner, including overtime and shootout). Keep the bookmaker
   consistent over time: existing prices are preserved and the CSV does not
   record their source.

Each refresh makes one bulk request for all available NHL games, costing one
credit for one market and one bookmaker, not one credit per game. The remaining
credit count is printed after each successful request.

### Behavior and Limitations

- Events are matched to NHL `gameId` using normalized home/away names and the
  Eastern game date. Ambiguous or duplicate matches raise an error instead of guessing.
- Only games that start from the beginning of the current UTC day through about
  30 hours later, have a future start time, and have no recorded result are refreshed.
  Live and completed games retain their saved pregame prices.
- An event with no matching scheduled game, a missing bookmaker or moneyline, or an
  incomplete two-way moneyline is reported and skipped; existing values are retained.
  Games not yet offered remain blank.
- A quote timestamped at or after the game start, or an invalid American price
  (non-numeric or between -100 and 100), raises an error.
- The last saved pregame price is **not guaranteed to be the closing line**.
  This integration cannot backfill missed games or historical closing odds.
- Without `ODDS_API_KEY`, the schedule update prints a warning and keeps the saved odds.
- Request, HTTP, JSON, and validation errors stop the schedule update. Odds are
  refreshed before the season schedule CSVs are saved, so resolve the error and rerun.
  There are no automatic retries.

## Continuous Integration

[.github/workflows/ci.yml](.github/workflows/ci.yml) runs on every push and pull
request to `main`:

- **Lint:** `ruff check . --select E9,F63,F7,F82` (syntax errors and undefined names).
- **Test:** on Python 3.12 and 3.13, installs `requirements.txt`, runs `pip check`,
  byte-compiles the sources, and runs `pytest` once `test_*.py` files exist.

Run the unit tests with `pip install pytest` then `python -m pytest`. They live in
[tests/](tests) and never call the live NHL or Odds APIs or touch real data files.

Run the same checks locally with `pip install ruff pytest`, then
`ruff check . --select E9,F63,F7,F82` and `python -m pytest`. Dependabot
([.github/dependabot.yml](.github/dependabot.yml)) opens weekly PRs for pip and
GitHub Actions updates. Consider requiring the CI checks via a branch protection
rule on `main` (Settings > Branches).

## Main Outputs

Generated files are saved under dated folders in output/season_predictions/{date}/, including:

- regularseason_predictions_{date}.csv
- regularseason_standings_{date}.csv
- playoff_tree_predictions_{date}.csv
- {season}_playoff_tree_{date}.png (predicted playoff bracket)
- prediction_returns_{date_since}_to_{date}.csv and .png (Kelly-criterion betting returns and cumulative bankroll chart)
- shap_{home}_{away}_{date}.png (per-game SHAP explanation charts)
- season_results_probabilities_{date}_n{n}.csv and {season}_playoff_probability_{date}_n{n}.png (when playoff spot probabilities are requested)

Trained models are stored in the MLflow registry (`mlflow.db`, `mlruns/`), not as standalone files.

## Data And API

- NHL API client: nhl-api-py
- API reference: https://pypi.org/project/nhl-api-py/#description

## Project Structure (Key Files)

- main.py: terminal entry point
- daily_update.py: non-interactive orchestration for schedule, odds, and both models
- trn_inf.py: training and inference workflows behind the menu, including MLflow logging
- predict.py: season prediction and playoff spot simulation functions
- schedule.py: schedule/results updates
- odds.py: The Odds API moneyline refresh
- pred_returns.py: Kelly-criterion returns tracking and bet sizing
- analyze.py: prediction accuracy, live performance metrics, and alerts
- start_goalie/: starting-goalie candidates and features, XGBoost training and inference, and schedule simulation
- constants.py: shared column names, paths, thresholds, and odds settings
- postseason/: playoff series and bracket simulation logic (playoffs.py, playoff_matchup.py)
- comp_vision/: OpenCV image rendering (final standings, playoff tree, playoff probability)
- features/features.py: feature engineering orchestration (see also features/feat_*.py)
- utils/skl_utils.py: model training, inference, MLflow promotion, and SHAP explanation
- utils/: shared file, NHL, and player-feature helpers
- param_tuning/: hyperparameter and player-value grid search scripts
- nhl_client.py: NHL API access
- indiv_files/: one-off data backfill scripts (backup goalies, player database, venue geolocation)
- util_data/: static reference data (odds history, venue geolocations)

## Notes

- First runs can take longer because schedule data, features, and models are generated and cached to output/.
- Game-outcome predictions are written to dated folders under output/season_predictions/. Starting-goalie predictions use season-based files under output/start_goalie_predictions/.
- To run the pipeline without the UI, execute daily_update.py.
