# nhl_metrics

nhl_metrics is a Python project that forecasts NHL regular-season game results, projects final standings, and simulates playoff outcomes.

The project pulls schedule, standings, and play-by-play data from the NHL API;
builds expected-goals and starting-goalie models; engineers team performance and
travel features; trains and applies a scikit-learn random forest game model;
writes daily prediction artifacts to CSV; and generates visual outputs,
including per-game SHAP explanations.

## Overview

- Builds and updates a multi-season NHL game dataset in output/season_schedules/ from live API data.
- Pulls completed-game play-by-play data and builds an XGBoost expected-goals
  (xG) model; game-level xG is then fed into the game-outcome feature set.
- Engineers a broad set of schedule, team, player, and goalie features from historical results (see [Model](#model) below for the subset actually used to train the model), including:
  - team Elo ratings
  - points percentage, goal differential, corsi/fenwick, xG share, and power play/penalty kill percentage (season-to-date and rolling windows)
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
- Refreshes upcoming moneylines from The Odds API and compares simulated Kelly and flat-stake betting returns against the model's predictions.
- Tracks model versions and live prediction accuracy with MLflow (see [Model Versioning And Monitoring](#model-versioning-and-monitoring)).
- Provides a terminal UI for:
  - updating schedule and feature data
  - training the model
  - running current, historical, or date-range predictions
  - running playoff probability simulations
- Provides `daily_update.py` to run the full pipeline (schedule, odds, play-by-play,
  player game and shift data, xG, starting goalies, game features, training, and predictions) without prompts.

All outbound NHL and odds requests are isolated in the `api/` package. Application
modules use its fetch functions so HTTP endpoints and connection setup remain in one
place; domain transformations and retry behavior stay in their calling modules.

The daily pipeline can run all stages or only selected stages:

```bash
python daily_update.py
python daily_update.py raw
python daily_update.py xgoal
python daily_update.py goalies
python daily_update.py game
python daily_update.py game-features game-train game-predict
```

Stages always execute in dependency order. The raw stage is the only stage that
refreshes API-backed data; feature, training, and prediction stages use saved data.

Add `--incremental` to rebuild xG shot features only for games that are new, whose
play-by-play changed, or whose shooter handedness became known, instead of every
season. The first incremental run (or one with no `xgoal_features_manifest.json` in
the xG feature folder) performs a full rebuild and records the state. Run without
the flag after changing the feature logic.

```bash
python daily_update.py xgoal --incremental
```

The `talent-data` stage (part of `game`) adds only new games to the player-game table
(`output/player_game_table`) and the 5v5 stints (`output/rapm_stints`), then refits
the monthly RAPM ratings (`output/rapm_ratings`). Saved rows keep the xG values they
were built with, so after changing the xG or table logic rebuild both in full:

```bash
python -m torch_nn.build_player_game_table
python -m rapm.build_stints
```

The interactive "Update range of historic predictions" option loads the saved features
once and asks whether to render the per-date SHAP, standings, playoff tree, and
bankroll images. Answer no to skip them; all CSVs and MLflow metrics are still written.

![Playoff Probabilities](images/sample_playoff_tree.png)

## Model

Game outcomes (home team win/loss) are predicted with `RFLogisticBlend`, a 50/50 probability blend of a tuned scikit-learn `RandomForestClassifier` and regularized logistic regression, defined in [utils/blend_model.py](utils/blend_model.py) and [utils/skl_utils.py](utils/skl_utils.py). The random forest uses 300 trees, `max_depth=14`, `min_samples_leaf=20`, `max_features='sqrt'`, and `max_samples=1.0`; the logistic component uses median imputation, standardization, and the tuned regularization setting. The venue is excluded from the linear component. The model is validated with a walk-forward, season-by-season split: for each season N (after the first), the model trains on all prior seasons and validates on season N, so validation always predicts strictly future data. A final model is then re-fit on all completed games for live predictions.

### Features

The model is trained on the following relative (home-minus-away, unless noted) and standalone features, selected in `preprocess_feature_data()` from the full engineered feature set:

- Relative team Elo rating
- Home team's regular season game-number percentage (a proxy for how far into the season the game falls)
- Relative lineup strength (weighted value of each team's active roster)
- Relative RAPM: each skater's 5v5 xG impact from ridge regression on earlier stints, weighted by expected ice time ([rapm/](rapm/features.py))
- Relative finishing talent: extra goals expected from the dressed skaters' past goals above xG
- Relative goalie talent: the starting goalies' past goals saved above xG per shot
- Relative days of rest and games played over the last 3 days
- Relative penalty kill percentage over the last 15 games
- Relative corsi percentage over the last 3 games
- Relative all-strength xG share over the last 15 and 30 games
- Relative even-strength starting goalie save percentage over the last 1 game
- Relative power-play starting goalie save percentage over the last 15 games
- Venue (label encoded)

### Validation Metrics

Metrics below are averaged across all walk-forward validation folds:

| Metric | Value |
| --- | --- |
| Baseline Accuracy (always pick home team) | 0.5353 |
| Model Validation Accuracy | 0.5920 |
| Target AUC | 0.64 |
| Model Validation AUC | 0.6326 |
| Model Validation Log Loss | 0.6635 |
| Model Validation Brier Score | 0.2357 |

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
  3. Train Model (trains and registers the starting-goalie and game-outcome models in MLflow; requires saved features)
  4. Run Inference:
     - Update to-date predictions
     - Update historic predictions (as-of date)
     - Update a range of historic predictions (start and end dates)
  5. Playoff Spot Probability (to-date or as-of date; prompts for simulation count n)
  6. Exit

The terminal menu does not refresh play-by-play data or run the xG pipeline.
Use `daily_update.py` for that complete flow, or call
`python -c "from xgoals.xgoal import run_xgoal_pipeline; run_xgoal_pipeline()"`
after saved play-by-play data is available.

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
| `update_pbp_data` | `output/pbp_data` |
| `run_xgoal_pipeline` | `output/xgoal_feature_sets`, `output/xgoal_predictions`, `output/xgoal_game_level`; MLflow: `xgoal_xgb_model` |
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

### Expected-Goals Model

[The xG pipeline](xgoals/) adds an XGBoost model between play-by-play collection
and the game-outcome feature step. For each completed NHL game, it:

1. Adds shot location and angle, game state, shot type, strength state, rebound,
   rush, possession, ice-side, and shooter handedness features.
2. Trains an XGBoost shot-goal classifier with walk-forward season validation.
   Empty-net and blocked shots are retained in the data but excluded from training
   and scoring.
3. Generates out-of-fold shot-level xG using a model trained on every other
   season, then aggregates each team's xG, goals, and eligible shot count at the
   game level for all strengths and 5-on-5.
4. Saves the game-level values as rolling all-strength and 5-on-5 xG-share
   candidates for the game-outcome feature set. The current model selects the
   all-strength xG-share windows.

Shooter and goalie identities are deliberately omitted from the shot model so
goals above expected remains a separate measure of player skill. The model uses
400 boosting rounds with a monotone constraint that prevents xG from increasing
as distance from the net increases. Its registered MLflow model is
`xgoal_xgb_model`.

### MLflow Dashboard

From the project root, start the dashboard in a separate terminal:

```powershell
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Keep that terminal open and visit <http://127.0.0.1:5000>. Training can write
to the SQLite database even when the dashboard is off.

### Model Versioning And Monitoring

All three models use the local `mlflow.db` tracking store. The game-outcome
model uses the `nhl_metrics` experiment, the starting-goalie model uses
`nhl_metrics_start_goalie`, and the xG model uses `nhl_metrics_xgoal`.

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

**Expected-goals versioning**
  - Training registers `xgoal_xgb_model` and logs walk-forward log loss, AUC,
    Brier score, calibration error, xG-to-goals ratio, and feature importance.
  - The xG champion must beat the league-goal-rate log-loss baseline and remain
    within 2% of the current champion's validation log loss.
  - Saved event- and game-level xG values are out-of-fold predictions, so a
    shot's assigned xG was not generated by a model trained on that shot's season.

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
betting returns report and the per-game Kelly bet sizing printed with each
prediction run (see [pred_returns.py](pred_returns.py)). Only the free `h2h`
(moneyline) endpoint is used; no historical odds are pulled.

### Betting returns

- **Half Kelly** and **Quarter Kelly** size bets as a fraction of the current
  bankroll and only bet when the model's pick has positive expected value.
  Full Kelly is disabled.
- **1u All Games** bets one unit on the model's favorite in every completed
  game with usable odds for that pick.
- **1u +EV** bets one unit on the model's favorite only when the pick has
  strictly positive expected value, using the same game selection as Kelly.

The flat stakes do not change with bankroll size. Both strategies appear in the
per-game CSV, the cumulative returns chart, and the printed date-range and
playoff summaries (when applicable).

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
- prediction_returns_{date_since}_to_{date}.csv and .png (per-game betting returns and cumulative returns chart for Kelly and flat-stake strategies)
- shap_{home}_{away}_{date}.png (per-game SHAP explanation charts)
- season_results_probabilities_{date}_n{n}.csv and {season}_playoff_probability_{date}_n{n}.png (when playoff spot probabilities are requested)

Playoff spot probabilities use `n` full season-and-bracket simulations, so raising
`n` still increases runtime roughly linearly. Simulations reuse the registered
game model while its champion version is unchanged and sample from game probabilities
without running a separate winner prediction.

Trained models are stored in the MLflow registry (`mlflow.db`, `mlruns/`), not as standalone files.

Supporting model outputs are saved by season:

- `output/pbp_data/{season}_pbp_data.csv`: raw completed-game play-by-play events.
- `output/player_game_data/{season}_player_game_data.csv`: boxscore stats per player per completed game.
- `output/player_shift_data/{season}_player_shift_data.csv`: one row per player shift per completed game.
- `output/xgoal_feature_sets/{season}_xgoal_features.csv`: engineered shot rows.
- `output/xgoal_predictions/{season}_xgoal_predictions.csv`: shot-level xG and identifiers.
- `output/xgoal_game_level/{season}_xgoal_game.csv`: aggregated home/away xG, goals, and eligible shots.
- `output/start_goalie_predictions/{season}_start_goalie_predictions.csv`: starting-goalie probabilities.

## Data And API

- NHL API client: nhl-api-py
- API reference: https://pypi.org/project/nhl-api-py/#description

## Project Structure (Key Files)

- main.py: terminal entry point
- daily_update.py: non-interactive orchestration for schedule, odds, xG, starting-goalie, and game-outcome workflows
- trn_inf.py: training and inference workflows behind the menu, including MLflow logging
- predict.py: season prediction and playoff spot simulation functions
- schedule.py: schedule/results updates
- odds.py: The Odds API moneyline refresh
- pred_returns.py: Kelly and flat-stake returns tracking, plus Kelly bet sizing
- analyze.py: prediction accuracy, live performance metrics, and alerts
- start_goalie/: starting-goalie candidates and features, XGBoost training and inference, and schedule simulation
- player_data/: completed-game boxscore stat and shift updates
- xgoals/: completed-game play-by-play updates, shot feature engineering, XGBoost xG training, and event/game-level predictions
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
