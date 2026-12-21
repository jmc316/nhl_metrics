import pandas as pd
import pytest

import constants as cons
import start_goalie.start_goalie_feats as sgf


def _candidate(game_id, goalie_id, start_time, label, starter_gsax=None):
    return {
        cons.game_id_col: game_id,
        cons.team_name_col: 'A',
        cons.starttime_est_col: pd.Timestamp(start_time),
        'starter_id': goalie_id,
        'backup_id': None,
        cons.start_goalie_label_col: label,
        'toi': 3600.0 if label == 1 else float('nan'),
        'sa': 30.0 if label == 1 else float('nan'),
        'start_gsax': starter_gsax,
    }


def test_add_start_xgoals_aggregates_only_scored_shots_for_matching_goalie():
    candidates = pd.DataFrame([
        {cons.game_id_col: 1, 'starter_id': 10},
        {cons.game_id_col: 1, 'starter_id': 11},
    ])
    predictions = pd.DataFrame([
        {cons.game_id_col: 1, 'goalieInNetId': 10.0, cons.xgoal_prob_col: 0.2, cons.xgoal_label_col: 1},
        {cons.game_id_col: 1, 'goalieInNetId': 10.0, cons.xgoal_prob_col: 0.1, cons.xgoal_label_col: 0},
        {cons.game_id_col: 1, 'goalieInNetId': 10.0, cons.xgoal_prob_col: None, cons.xgoal_label_col: 0},
        {cons.game_id_col: 1, 'goalieInNetId': None, cons.xgoal_prob_col: 0.5, cons.xgoal_label_col: 0},
    ])

    result = sgf.add_start_xgoals(candidates, predictions)

    assert result['start_gsax'].iloc[0] == pytest.approx(-0.7)
    assert pd.isna(result['start_gsax'].iloc[1])


def test_goalie_feats_uses_only_strictly_prior_start_gsax():
    candidates = pd.DataFrame([
        _candidate(1, 10, '2025-01-01', 1, 1.25),
        _candidate(2, 11, '2025-01-02', 1, -0.5),
        _candidate(3, 10, '2025-01-03', 1, 0.75),
        _candidate(4, 11, '2025-01-04', 0),
        _candidate(4, 10, '2025-01-04', 1, 0.5),
    ])

    result = sgf.goalie_feats(candidates)

    goalie_10 = result[(result[cons.game_id_col] == 3) & (result['starter_id'] == 10)].iloc[0]
    goalie_11 = result[(result[cons.game_id_col] == 4) & (result['starter_id'] == 11)].iloc[0]
    goalie_10_next = result[(result[cons.game_id_col] == 4) & (result['starter_id'] == 10)].iloc[0]
    assert goalie_10['prev_start_gsax'] == 1.25
    assert goalie_11['prev_start_gsax'] == -0.5
    assert goalie_10['gsax_last_5'] == 1.25
    assert goalie_10_next['gsax_last_5'] == 1.0
