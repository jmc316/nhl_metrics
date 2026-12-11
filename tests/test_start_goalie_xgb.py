import numpy as np
import pandas as pd

import constants as cons
import start_goalie.start_goalie_xgb as sgx

FEATURES = ['back_to_back_game', 'is_backup', cons.start_goalie_baseline_col]


def _candidate_df(n_seasons=3, n_games=120, seed=0):
    '''Two candidates per team-game; the backup starts on back-to-backs, the starter otherwise.'''
    rng = np.random.default_rng(seed)
    rows = []
    game_id = 0
    for season in range(n_seasons):
        for team in ['A', 'B']:
            prev_backup = 0
            for g in range(n_games):
                game_id += 1
                back_to_back = int(rng.random() < 0.25)
                backup_starts = back_to_back
                for is_backup in (0, 1):
                    rows.append({
                        cons.game_id_col: game_id,
                        cons.team_name_col: team,
                        cons.season_name_col: f'{2021 + season}{2022 + season}',
                        cons.game_type_col: 3 if g >= n_games - 10 else 2,
                        cons.starttime_est_col: pd.Timestamp('2021-10-01') + pd.Timedelta(days=season * 365 + g),
                        'back_to_back_game': back_to_back,
                        'is_backup': is_backup,
                        cons.start_goalie_baseline_col: int(is_backup == prev_backup),
                        cons.start_goalie_label_col: int(is_backup == backup_starts),
                    })
                prev_backup = backup_starts
    return pd.DataFrame(rows)


def test_probabilities_sum_to_one_within_each_team_game():
    df = _candidate_df(n_seasons=1, n_games=5)
    scored = sgx.score_team_games(df, np.linspace(0.1, 0.9, len(df)))
    assert np.allclose(scored.groupby(sgx._GROUP_KEYS)['p'].sum(), 1.0)


def test_team_game_metrics_count_missing_starter_as_a_miss():
    df = _candidate_df(n_seasons=1, n_games=4)
    first_game = df[cons.game_id_col] == df[cons.game_id_col].min()
    df.loc[first_game, cons.start_goalie_label_col] = 0
    # probabilities favor the true starter, so the only miss is the game whose starter is not a candidate
    probs = df[cons.start_goalie_label_col].to_numpy() * 0.8 + 0.1
    metrics = sgx.team_game_metrics(sgx.score_team_games(df, probs))
    assert metrics['n_games'] == 8
    assert metrics['coverage'] == 7 / 8
    assert metrics['top1_accuracy'] == 7 / 8


def test_model_train_beats_previous_starter_baseline():
    df = _candidate_df()
    model = sgx.model_train(df, feature_list=FEATURES, save_model=False)
    _, totals = sgx.walk_forward_validate(df, FEATURES)
    probs = model.predict_proba(df)
    assert probs.shape == (len(df),)
    assert np.allclose(pd.Series(probs).groupby([df[cons.game_id_col], df[cons.team_name_col]]).sum(), 1.0)
    assert totals['coverage'] == 1.0
    assert totals['top1_accuracy'] > 0.95
    assert totals['top1_accuracy'] > totals['baseline_top1_accuracy']
    assert totals['playoff_top1_accuracy'] > 0.9


def test_model_train_ignores_unplayed_games():
    df = _candidate_df()
    future = df[df[cons.season_name_col] == df[cons.season_name_col].max()].tail(20).copy()
    future[cons.start_goalie_label_col] = np.nan
    sgx.model_train(pd.concat([df, future], ignore_index=True), feature_list=FEATURES, save_model=False)


def test_promotion_requires_beating_baseline_and_champion_tolerance(monkeypatch):
    monkeypatch.setattr(sgx, 'get_champion_validation_metrics', lambda: None)
    assert sgx.should_promote(9.0, 0.5, 0.9) == (True, 'no existing champion')

    champion = {'version': '2', 'val_tot_log_loss': 0.50}
    monkeypatch.setattr(sgx, 'get_champion_validation_metrics', lambda: champion)
    promote, reason = sgx.should_promote(0.40, 0.70, 0.70)
    assert not promote and 'baseline' in reason

    ok_loss = 0.50 * (1 + cons.promotion_max_log_loss_increase) - 1e-6
    assert sgx.should_promote(ok_loss, 0.80, 0.70)[0]
    promote, reason = sgx.should_promote(ok_loss + 1e-3, 0.80, 0.70)
    assert not promote and 'champion version 2' in reason
