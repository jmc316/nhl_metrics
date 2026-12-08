import numpy as np
import pandas as pd
import pytest

import analyze
import constants as cons


def test_score_probabilities_perfect_and_baseline():
    df = pd.DataFrame({
        cons.home_team_score_col: [3, 1, 4, 0],
        cons.away_team_score_col: [1, 2, 2, 5],
        cons.home_win_prob_col: [1.0, 0.0, 1.0, 0.0],
    })
    result = analyze.score_probabilities(df)
    assert result['brier'] == pytest.approx(0.0)
    assert result['log_loss'] == pytest.approx(0.0, abs=1e-10)
    assert result['brier_baseline'] == pytest.approx(0.25)  # 50% home win rate


def test_score_probabilities_uninformative_model():
    df = pd.DataFrame({
        cons.home_team_score_col: [3, 1],
        cons.away_team_score_col: [1, 2],
        cons.home_win_prob_col: [0.5, 0.5],
    })
    result = analyze.score_probabilities(df)
    assert result['brier'] == pytest.approx(0.25)
    assert result['log_loss'] == pytest.approx(np.log(2))


def _comparison(rows):
    return pd.DataFrame(rows, columns=[cons.game_id_col, cons.starttime_est_col, cons.home_win_prob_col,
                                       cons.home_team_score_col, cons.away_team_score_col, cons.last_period_col])


@pytest.fixture
def live_inputs(monkeypatch):
    comparison = _comparison([
        (1, '2026-03-30', 0.7, 3, 1, 'REG'),      # in 30d window, regular season, scored
        (2, '2026-03-31', np.nan, 2, 1, 'REG'),   # in 30d window, regular season, no saved prediction
        (3, '2026-01-15', 0.4, 1, 2, 'OT'),       # season only
        (4, '2026-04-01', 0.6, 4, 3, 'REG'),      # playoff, scored
        (5, '2026-04-02', 0.6, np.nan, np.nan, np.nan),  # not completed
    ])
    actuals = pd.DataFrame({cons.game_id_col: [1, 2, 3, 4, 5], cons.game_type_col: [2, 2, 2, 3, 2]})
    monkeypatch.setattr(analyze, 'prediction_analysis', lambda *a, **k: comparison)
    return actuals


def test_live_performance_metrics_counts_by_window_and_phase(live_inputs):
    m = analyze.live_performance_metrics(live_inputs, '2026-01-01', '2026-04-10')
    assert m['live_n_scored_30d'] == 2
    assert m['live_n_unscored_30d'] == 1
    assert m['live_n_scored_season'] == 3
    assert m['live_n_unscored_season'] == 1
    assert m['live_reg_n_scored_30d'] == 1
    assert m['live_playoff_n_scored_30d'] == 1
    assert m['live_playoff_n_scored_season'] == 1
    assert m['live_brier_30d'] == pytest.approx(((0.7 - 1) ** 2 + (0.6 - 1) ** 2) / 2)


def test_live_performance_metrics_empty_when_no_predictions(monkeypatch):
    monkeypatch.setattr(analyze, 'prediction_analysis', lambda *a, **k: pd.DataFrame())
    assert analyze.live_performance_metrics(pd.DataFrame(), '2026-01-01', '2026-04-10') == {}


def test_live_alerts_none_when_healthy():
    metrics = {'live_n_unscored_30d': 0, 'live_n_scored_30d': 200, 'live_brier_30d': 0.24}
    assert analyze.live_alerts(metrics, 0.24) == []


def test_live_alerts_flags_unscored_games():
    alerts = analyze.live_alerts({'live_n_unscored_30d': 3}, None)
    assert len(alerts) == 1 and '3 completed games' in alerts[0]


def test_live_alerts_flags_brier_degradation():
    metrics = {'live_n_scored_30d': cons.live_alert_min_games,
               'live_brier_30d': 0.24 + cons.live_alert_max_brier_increase + 0.01}
    alerts = analyze.live_alerts(metrics, 0.24)
    assert len(alerts) == 1 and 'Brier' in alerts[0]


def test_live_alerts_ignores_brier_with_too_few_games_or_no_reference():
    few = {'live_n_scored_30d': cons.live_alert_min_games - 1, 'live_brier_30d': 0.9}
    assert analyze.live_alerts(few, 0.24) == []
    enough = {'live_n_scored_30d': cons.live_alert_min_games, 'live_brier_30d': 0.9}
    assert analyze.live_alerts(enough, None) == []
