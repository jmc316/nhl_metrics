import numpy as np
import pandas as pd
import pytest

import constants as cons
import xgoals.xgoal_xgb as xgx

FEATURES = ['distance', 'angle', 'shotType']


def _shot_df(n_seasons=3, n_shots=3000, seed=0):
    '''Goal probability falls with distance; each season also has empty-net and blocked shots that must be ignored.'''
    rng = np.random.default_rng(seed)
    frames = []
    for season in range(n_seasons):
        distance = rng.uniform(3, 60, n_shots)
        frames.append(pd.DataFrame({
            cons.season_name_col: f'{2021 + season}{2022 + season}',
            cons.game_id_col: np.arange(n_shots),
            'sortOrder': np.arange(n_shots),
            'distance': distance,
            'angle': rng.uniform(0, 80, n_shots),
            'shotType': rng.choice(['wrist', 'slap', 'tip-in'], n_shots),
            'is_empty_net': (rng.random(n_shots) < 0.02).astype(int),
            'is_blocked': (rng.random(n_shots) < 0.2).astype(int),
            cons.xgoal_label_col: (rng.random(n_shots) < 0.35 * np.exp(-distance / 15)).astype(int),
        }))
    return pd.concat(frames, ignore_index=True)


def test_walk_forward_trains_only_on_earlier_seasons_and_beats_baseline():
    fold_results_df, totals = xgx.walk_forward_validate(_shot_df(), FEATURES)

    assert fold_results_df['val_season'].tolist() == ['20222023', '20232024']
    assert fold_results_df['train_seasons'].tolist() == [['20212022'], ['20212022', '20222023']]
    assert totals['log_loss'] < totals['baseline_log_loss']
    assert totals['auc'] > 0.6


def test_out_of_fold_xg_skips_unmodelable_shots():
    shot_df = _shot_df()
    xg = xgx.out_of_fold_xgoals(shot_df, FEATURES)

    modelable = (shot_df['is_empty_net'] == 0) & (shot_df['is_blocked'] == 0)
    assert xg[modelable].notna().all()
    assert xg[~modelable].isna().all()


def test_unseen_category_is_scored_without_error_and_xg_falls_with_distance():
    shot_df = _shot_df()
    model = xgx.XGoalModel().fit(shot_df, FEATURES)

    near_far = pd.DataFrame({'distance': [5.0, 50.0], 'angle': [10.0, 10.0], 'shotType': ['never-seen', 'never-seen']})
    near_xg, far_xg = model.predict_proba(near_far)
    assert near_xg > far_xg


def test_walk_forward_needs_two_seasons():
    with pytest.raises(ValueError):
        xgx.walk_forward_validate(_shot_df(n_seasons=1), FEATURES)
