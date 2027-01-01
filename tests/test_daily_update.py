from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

import constants as cons
import daily_update
from features import features
from start_goalie import start_goalie


def test_run_daily_update_supports_groups_in_dependency_order(monkeypatch):
    calls = []
    for _, function_name in daily_update.STAGES:
        monkeypatch.setattr(
            daily_update,
            function_name,
            lambda stage=function_name: calls.append(stage),
        )

    daily_update.run_daily_update(['game', 'xgoal'])

    assert calls == [
        'build_xgoal_features',
        'train_xgoal',
        'predict_xgoal',
        'build_talent_data',
        'build_game_features',
        'train_game_model',
        'make_game_predictions',
    ]


def test_run_daily_update_can_run_only_raw_refresh(monkeypatch):
    raw = Mock()
    downstream = Mock()
    monkeypatch.setattr(daily_update, 'refresh_raw_data', raw)
    monkeypatch.setattr(daily_update, 'build_xgoal_features', downstream)

    daily_update.run_daily_update('raw')

    raw.assert_called_once_with()
    downstream.assert_not_called()


def test_current_rostered_goalies_are_cached_per_season(monkeypatch, tmp_path):
    monkeypatch.setattr(cons, 'util_data_folder', str(tmp_path))
    teams = Mock()
    teams.teams.return_value = [{'abbr': 'TST', 'name': 'Test Team'}]
    teams.team_roster.return_value = {
        'goalies': [{'id': 10}, {'id': 11}],
    }
    monkeypatch.setattr(start_goalie.nhlc.nhl_client, 'teams', teams)
    start_goalie.get_current_rostered_goalies.cache_clear()

    first = start_goalie.get_current_rostered_goalies('20252026')
    second = start_goalie.get_current_rostered_goalies('20252026')

    assert first is second
    assert first == {'Test Team': [10, 11]}
    teams.teams.assert_called_once_with()
    teams.team_roster.assert_called_once_with(team_abbr='TST', season='20252026')

    # a fresh process (empty in-memory cache) reuses the same-day file instead of calling the API again
    start_goalie.get_current_rostered_goalies.cache_clear()
    assert start_goalie.get_current_rostered_goalies('20252026') == first
    teams.teams.assert_called_once_with()


@pytest.mark.parametrize('game_type', [2, 3])
def test_daily_update_uses_saved_goalie_features_and_predictions(monkeypatch, tmp_path, game_type):
    schedule = pd.DataFrame({
        cons.game_id_col: [1, 2],
        cons.season_name_col: ['20252026', '20262027'],
        cons.game_type_col: [2, game_type],
        cons.starttime_utc_col: pd.to_datetime(['2026-01-01T00:00Z', '2026-10-01T00:00Z']),
        cons.home_team_score_col: [2.0, np.nan],
        cons.away_team_score_col: [1.0, np.nan],
        cons.last_period_col: ['REG', None],
        cons.home_goalie_id_col: [np.nan, np.nan],
        cons.away_goalie_id_col: [np.nan, np.nan],
        cons.home_goalie_name_col: [None, None],
        cons.away_goalie_name_col: [None, None],
    })
    candidates = pd.DataFrame({
        cons.game_id_col: [2, 1, 2, 2],
        cons.season_name_col: ['20262027', '20252026', '20262027', '20262027'],
        cons.team_name_col: ['Away', 'Home', 'Home', 'Home'],
        cons.game_type_col: [game_type, 2, game_type, game_type],
        cons.starttime_est_col: pd.to_datetime(['2026-09-30 20:00', '2025-12-31 19:00',
                                               '2026-09-30 20:00', '2026-09-30 20:00']),
        cons.start_goalie_label_col: [np.nan, 1.0, np.nan, np.nan],
        'is_home': [0, 1, 1, 1],
        'starter_id': [12, 20, 10, 11],
        'starter_name': ['Away starter', 'Previous starter', 'Home starter', 'Home backup'],
    })
    feature_folder = tmp_path / 'start_goalie_feature_sets'
    prediction_folder = tmp_path / 'start_goalie_predictions'
    monkeypatch.setattr(cons, 'start_goalie_feature_sets_folder', str(feature_folder))
    monkeypatch.setattr(cons, 'start_goalie_predictions_folder', str(prediction_folder))
    monkeypatch.setattr(cons, 'season_pred_folder', str(tmp_path / 'season_predictions' / '{date}'))
    monkeypatch.setattr(daily_update, 'sched_update', Mock())
    monkeypatch.setattr(start_goalie, 'load_sched_df', lambda: schedule.copy())
    monkeypatch.setattr(features, 'load_sched_df', lambda: schedule.copy())
    monkeypatch.setattr(start_goalie, 'build_start_goalie_df', Mock(return_value=candidates))
    goalie_training = Mock()
    monkeypatch.setattr(start_goalie, 'train_start_goalie_model', goalie_training)
    champion = Mock()
    champion.predict_proba.return_value = np.array([1.0, 1.0, 0.7, 0.3])
    monkeypatch.setattr(start_goalie.sgx, 'load_champion_model', lambda: champion)
    simulation = Mock(return_value=pd.Series({0: 1.0, 2: 0.3, 3: 0.7}))
    monkeypatch.setattr(start_goalie.sgs, 'simulate_future_probs', simulation)
    game_features = Mock()
    monkeypatch.setattr(features, 'feat_update', game_features)
    monkeypatch.setattr(daily_update, 'update_player_cache_from_pbp', Mock())
    monkeypatch.setattr(daily_update, 'get_current_rostered_goalies', Mock())
    monkeypatch.setattr(daily_update, 'update_venue_geolocations', Mock())
    for name in ('update_odds_file', 'update_pbp_data', 'update_player_game_data', 'update_player_shift_data',
                 'train_xgoal_model', 'update_talent_data',
                 'generate_xgoal_predictions', 'train_model', 'yesterday_predict',
                 'todate_predict'):
        monkeypatch.setattr(daily_update, name, Mock())
    monkeypatch.setattr(daily_update, 'update_xgoal_feature_sets', Mock(return_value=pd.DataFrame()))
    monkeypatch.setattr(daily_update, 'load_xgoal_features', Mock(return_value=pd.DataFrame()))

    daily_update.main()

    if game_type == 2:
        goalie_training.assert_called_once()
        pd.testing.assert_frame_equal(goalie_training.call_args.args[0], candidates)
        simulation.assert_called_once()
    else:
        goalie_training.assert_not_called()
        simulation.assert_not_called()
    expected_games = {'20252026_start_goalie_feature_data.csv': [1],
                      '20262027_start_goalie_feature_data.csv': [2, 2, 2]}
    assert {path.name: pd.read_csv(path)[cons.game_id_col].tolist()
            for path in feature_folder.glob('*.csv')} == expected_games
    expected_picks = {
        '20252026_start_goalie_predictions.csv': [20],
        '20262027_start_goalie_predictions.csv': [12, 10, 11],
    }
    assert {path.name: pd.read_csv(path)['starter_id'].tolist()
            for path in prediction_folder.glob('*.csv')} == expected_picks
    assert not (tmp_path / 'season_predictions').exists()

    args, kwargs = game_features.call_args
    assert kwargs == {'save_feat_data': True, 'verbose': True}
    assert args[0].loc[1, cons.home_goalie_id_col] == (11 if game_type == 2 else 10)
    assert args[0].loc[1, cons.away_goalie_id_col] == 12
    assert pd.isna(schedule.loc[1, cons.home_goalie_id_col])

    saved_predictions = {path.name: path.read_bytes() for path in prediction_folder.glob('*.csv')}
    in_memory = start_goalie.predict_starting_goalies(schedule.copy(), simulate=False, save_predictions=False)
    assert in_memory.loc[1, cons.home_goalie_id_col] == 10
    assert {path.name: path.read_bytes() for path in prediction_folder.glob('*.csv')} == saved_predictions
