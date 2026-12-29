from types import SimpleNamespace

import mlflow
import numpy as np
import pandas as pd

import constants as cons
import utils.skl_utils as sklu


def _champion(log_loss, version='3'):
    return {'version': version, 'val_tot_log_loss': log_loss, 'val_tot_brier': 0.24}


def test_first_model_is_always_promoted(monkeypatch):
    monkeypatch.setattr(sklu, 'get_champion_validation_metrics', lambda: None)
    promote, reason = sklu.should_promote(new_log_loss=9.0, baseline_log_loss=0.69)
    assert promote and reason == 'no existing champion'


def test_model_worse_than_baseline_is_blocked(monkeypatch):
    monkeypatch.setattr(sklu, 'get_champion_validation_metrics', lambda: _champion(0.67))
    promote, reason = sklu.should_promote(new_log_loss=0.70, baseline_log_loss=0.69)
    assert not promote and 'baseline' in reason


def test_model_within_tolerance_of_champion_is_promoted(monkeypatch):
    monkeypatch.setattr(sklu, 'get_champion_validation_metrics', lambda: _champion(0.67))
    new = 0.67 * (1 + cons.promotion_max_log_loss_increase) - 1e-6
    promote, _ = sklu.should_promote(new_log_loss=new, baseline_log_loss=0.80)
    assert promote


def test_model_beyond_tolerance_of_champion_is_blocked(monkeypatch):
    monkeypatch.setattr(sklu, 'get_champion_validation_metrics', lambda: _champion(0.67))
    new = 0.67 * (1 + cons.promotion_max_log_loss_increase) + 1e-6
    promote, reason = sklu.should_promote(new_log_loss=new, baseline_log_loss=0.80)
    assert not promote and 'champion version 3' in reason


def test_missing_champion_log_loss_skips_comparison(monkeypatch):
    monkeypatch.setattr(sklu, 'get_champion_validation_metrics', lambda: _champion(None))
    promote, _ = sklu.should_promote(new_log_loss=0.68, baseline_log_loss=0.69)
    assert promote


class FakeClient:
    def __init__(self, champion=None, metrics=None):
        self._champion = champion
        self._metrics = metrics or {}

    def get_model_version_by_alias(self, name, alias):
        if self._champion is None:
            raise mlflow.exceptions.MlflowException('no alias')
        assert (name, alias) == (cons.mlflow_model_name, cons.mlflow_champion_alias)
        return self._champion

    def get_run(self, run_id):
        return SimpleNamespace(data=SimpleNamespace(metrics=self._metrics))


def test_get_champion_metrics_none_without_champion(monkeypatch):
    monkeypatch.setattr(sklu, 'MlflowClient', lambda: FakeClient())
    assert sklu.get_champion_validation_metrics() is None


def test_get_champion_metrics_reads_run_metrics(monkeypatch):
    champion = SimpleNamespace(version='7', run_id='abc')
    monkeypatch.setattr(sklu, 'MlflowClient', lambda: FakeClient(champion, {'val_tot_log_loss': 0.66}))
    assert sklu.get_champion_validation_metrics() == {'version': '7', 'val_tot_log_loss': 0.66, 'val_tot_brier': None}


def test_simulated_inference_uses_only_probabilities_and_reloads_when_champion_changes(monkeypatch):
    class Model:
        def predict_proba(self, features):
            assert features.index.tolist() == [1, 2]
            return np.array([[0.25, 0.75], [0.75, 0.25]])

    version = SimpleNamespace(version='101')
    monkeypatch.setattr(sklu, 'MlflowClient', lambda: FakeClient(version))
    loaded = []

    def load_model(uri):
        loaded.append(uri)
        return Model()

    monkeypatch.setattr(mlflow.sklearn, 'load_model', load_model)
    monkeypatch.setattr(np.random, 'random', lambda size: np.full(size, 0.5))
    frame = pd.DataFrame({
        'feature': [0, 1, 2],
        cons.home_team_win_col: [0.0, np.nan, np.nan],
        cons.home_win_prob_col: [0.0, np.nan, np.nan],
        cons.away_win_prob_col: [1.0, np.nan, np.nan],
    })

    try:
        result, first = sklu.model_inference(frame.copy(), ['feature'], '2026-12-28', rnd_prob=True)
        _, second = sklu.model_inference(frame.copy(), ['feature'], '2026-12-28', rnd_prob=True)
        version.version = '102'
        _, third = sklu.model_inference(frame.copy(), ['feature'], '2026-12-28', rnd_prob=True)
        assert result[cons.home_team_win_col].tolist() == [0, 1, 0]
        assert result[cons.home_win_prob_col].tolist() == [0, 1, 0]
        assert result[cons.away_win_prob_col].tolist() == [1, 0, 1]
        assert first is second and third is not first
        assert third.mlflow_model_version == '102'
        assert loaded == [f'models:/{cons.mlflow_model_name}/{v}' for v in ('101', '102')]
    finally:
        sklu._load_registered_model.cache_clear()
