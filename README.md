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
- Provides a terminal UI for:
  - updating current or historical as-of-date predictions
  - running playoff probability simulations
  - reviewing model accuracy summaries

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

Then follow terminal prompts:
  - Update Predictions (to-date or historical as-of date)
  - Playoff Spot Probability (simulation count n)

### MLflow Dashboard

From the project root, start the dashboard in a separate terminal:

```powershell
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Keep that terminal open and visit <http://127.0.0.1:5000>. Training can write
to the SQLite database even when the dashboard is off.

### Model Versioning And Monitoring

Everything is tracked in MLflow (experiment `nhl_metrics`, store `mlflow.db`).

**Versioning**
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

The schedule update also refreshes upcoming NHL moneylines from
[The Odds API](https://the-odds-api.com/) when `ODDS_API_KEY` is configured.
The existing CSV schema in `util_data/all_time_schedule_odds.csv` is unchanged.
No paid or historical endpoints are used.

1. Sign up for a free API key (currently 500 credits/month).
2. Set the key in PowerShell, then run either the full daily pipeline or the
   lightweight odds-only refresh from the project root:

   ```powershell
   $env:ODDS_API_KEY = '<your API key>'
   python odds.py
   # Or refresh schedules, odds, features and predictions:
   python daily_update.py
   ```

The odds-only command uses the schedule already in the CSV; run the schedule
update first if the file does not exist or games have been rescheduled. The
standalone command resolves the CSV relative to the project, not the shell's
working directory.

DraftKings is the default sportsbook. Set `ODDS_API_BOOKMAKER` to a single
[bookmaker slug](https://the-odds-api.com/sports-odds-data/bookmaker-apis.html)
to choose another supported book. Both prices always come from the same
bookmaker and two-way `h2h` market (full-game winner, including overtime and
shootout); no alternative book or regulation-only market is substituted.
Keep the bookmaker consistent over time: existing manual/historical prices
are preserved, and the CSV does not record their source.

Each run makes one bulk request for all available NHL games, costing one
credit for one market and one bookmaker, not one credit per game. Four
refreshes daily cost up to 124 credits in a 31-day month. Full schedule updates
also make this request, so include them in your budget. The remaining credit
count is printed after each successful request.

### Behavior and Limitations

- Events are matched to NHL `gameId` using normalized home/away names and the
  Eastern game date. Ambiguous or duplicate matches fail instead of guessing.
- Only games with future start times and no recorded results are refreshed.
  Live and completed games retain their saved pregame prices.
- A missing bookmaker, incomplete moneyline, or unmatched event is reported;
  existing values are retained. Games not yet offered remain blank.
- The last saved pregame price is **not guaranteed to be the closing line**.
  This integration cannot backfill missed games or historical closing odds.
- Without a key, schedule updates warn and preserve saved odds; the standalone
  odds command requires a key. HTTP, validation and file-write failures stop
  the update. The existing CSV is replaced atomically only after success.
- A failed odds fetch stops the full pipeline before updated schedule files
  are saved; resolve the error and rerun. No automatic retries consume credits.

### Scheduling on Windows

Use Windows Task Scheduler to run `odds.py` a few times daily without retraining:

- **Program/script:** the full path to your Python executable
  (`python -c "import sys; print(sys.executable)"`).
- **Arguments:** `"C:\Users\JCarl\Desktop\nhl_metrics\odds.py"`.
- **Start in:** `C:\Users\JCarl\Desktop\nhl_metrics`.
- Set the desired daily triggers and select **Do not start a new instance**
  if the task is already running. Avoid overlap with the full daily update.

The scheduled task's Windows account must have `ODDS_API_KEY` in its persistent
user environment; `$env:ODDS_API_KEY` above only sets it for the current shell.
Configure it locally through Windows Environment Variables, not in source code,
task arguments, or committed files. Restart the task's launching process/session
after changing its environment. Do not share the key in chat or commit it.

Run the offline ETL tests with `python -m unittest test_odds -v`. They do not
call the live API or change the real odds CSV.

## Continuous Integration

[.github/workflows/ci.yml](.github/workflows/ci.yml) runs on every push and pull
request to `main`:

- **Lint:** `ruff check . --select E9,F63,F7,F82` (syntax errors and undefined names).
- **Test:** on Python 3.12 and 3.13, installs `requirements.txt`, runs `pip check`,
  byte-compiles the sources, and runs `pytest` once `test_*.py` files exist.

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
- skl_rf_model_features.txt
- shap_{home}_{away}_{date}.png (per-game SHAP explanation charts)
- simulation probability outputs (when requested)

## Data And API

- NHL API client: nhl-api-py
- API reference: https://pypi.org/project/nhl-api-py/#description

## Project Structure (Key Files)

- main.py: terminal entry point
- predict.py: direct prediction pipeline execution
- postseason/: playoff series and bracket simulation logic (playoffs.py, playoff_matchup.py)
- comp_vision/: OpenCV image rendering (final standings, playoff tree, playoff probability)
- features/features.py: feature engineering orchestration (see also features/feat_*.py)
- utils/skl_utils.py: model training, inference, and SHAP explanation
- nhl_client.py: NHL API access

## Notes

- First runs can take longer because schedule data, features, and models are generated and cached to output/.
- Prediction artifacts are written to dated folders under output/season_predictions/.
- To run the prediction pipeline directly (without UI), execute predict.py.
