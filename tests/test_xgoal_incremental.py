import pandas as pd

import constants as cons
import trn_inf
import xgoals.xgoal as xgoal


def _pbp(game_ids, events=3):
    rows = [(f'20252026', game_id, order) for game_id in game_ids for order in range(events)]
    return pd.DataFrame(rows, columns=[cons.season_name_col, cons.game_id_col, 'sortOrder'])


def _setup(monkeypatch, tmp_path):
    monkeypatch.setattr(cons, 'xgoal_feature_sets_folder', str(tmp_path / 'features'))
    monkeypatch.setattr(xgoal, 'load_player_cache',
                        lambda: pd.DataFrame({'playerId': [1], 'shootsCatches': ['L']}))
    built = []

    def fake_features(pbp_df):
        built.append(sorted(pbp_df[cons.game_id_col].unique()))
        return pbp_df[[cons.season_name_col, cons.game_id_col, 'sortOrder']].assign(
            shootingPlayerId=pd.array([1] * len(pbp_df), dtype='Int64'), shootsCatches='L')

    monkeypatch.setattr(xgoal.xgf, 'update_xgoal_features', fake_features)
    return built


def _saved(tmp_path):
    return pd.read_csv(tmp_path / 'features' / '20252026_xgoal_features.csv')


def test_incremental_update_rebuilds_only_new_and_changed_games(monkeypatch, tmp_path):
    built = _setup(monkeypatch, tmp_path)
    xgoal.update_xgoal_feature_sets(_pbp([1, 2, 3]))
    assert built == [[1, 2, 3]]

    # a new game (4) and a game whose event count changed (2) are rebuilt; the others are kept
    pbp = pd.concat([_pbp([1, 3]), _pbp([2], events=4), _pbp([4])], ignore_index=True)
    assert xgoal.update_xgoal_feature_sets(pbp, incremental=True) is None
    assert built[1] == [2, 4]

    saved = _saved(tmp_path)
    assert saved.groupby(cons.game_id_col).size().to_dict() == {1: 3, 2: 4, 3: 3, 4: 3}
    assert saved[[cons.game_id_col, 'sortOrder']].equals(
        saved[[cons.game_id_col, 'sortOrder']].sort_values([cons.game_id_col, 'sortOrder'], ignore_index=True))

    xgoal.update_xgoal_feature_sets(pbp, incremental=True)
    assert len(built) == 2


def test_incremental_update_without_recorded_state_rebuilds_everything(monkeypatch, tmp_path):
    built = _setup(monkeypatch, tmp_path)

    xgoal.update_xgoal_feature_sets(_pbp([1, 2]), incremental=True)

    assert built == [[1, 2]]
    assert _saved(tmp_path)[cons.game_id_col].nunique() == 2
    assert (tmp_path / 'features' / xgoal._MANIFEST_FILENAME).exists()


def test_incremental_update_refreshes_games_whose_shooter_hand_became_known(monkeypatch, tmp_path):
    built = _setup(monkeypatch, tmp_path)
    monkeypatch.setattr(xgoal, 'load_player_cache',
                        lambda: pd.DataFrame({'playerId': [1], 'shootsCatches': [None]}))
    monkeypatch.setattr(xgoal.xgf, 'update_xgoal_features', lambda pbp_df: pbp_df[
        [cons.season_name_col, cons.game_id_col, 'sortOrder']].assign(
            shootingPlayerId=pd.array([1] * len(pbp_df), dtype='Int64'), shootsCatches=None))
    pbp = _pbp([1, 2])
    xgoal.update_xgoal_feature_sets(pbp)

    monkeypatch.setattr(xgoal, 'load_player_cache',
                        lambda: pd.DataFrame({'playerId': [1], 'shootsCatches': ['L']}))
    monkeypatch.setattr(xgoal.xgf, 'update_xgoal_features', lambda pbp_df: built.append(
        sorted(pbp_df[cons.game_id_col].unique())) or pbp_df[
        [cons.season_name_col, cons.game_id_col, 'sortOrder']].assign(
            shootingPlayerId=pd.array([1] * len(pbp_df), dtype='Int64'), shootsCatches='L'))
    xgoal.update_xgoal_feature_sets(pbp, incremental=True)

    assert built == [[1, 2]]
    assert _saved(tmp_path)['shootsCatches'].eq('L').all()


def test_historic_range_loads_features_once_and_passes_render_flag(monkeypatch):
    features = pd.DataFrame({'x': [1]})
    loads, calls = [], []
    monkeypatch.setattr(trn_inf, 'feature_data_load', lambda: loads.append(1) or features)
    monkeypatch.setattr(trn_inf, 'historic_predict',
                        lambda today_dt, feature_df, render: calls.append((today_dt, feature_df is features, render)))

    trn_inf.historic_range_predict('2026-11-10', '2026-11-12', render=False)

    assert len(loads) == 1
    assert calls == [('2026-11-10', True, False), ('2026-11-11', True, False), ('2026-11-12', True, False)]
