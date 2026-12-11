import numpy as np
import pandas as pd

import constants as cons
import start_goalie.start_goalie_sim as sgs


def _games():
    return pd.DataFrame({
        cons.game_id_col: [1, 1, 1, 2, 2],
        cons.team_name_col: ['A', 'A', 'A', 'A', 'A'],
        'opp': ['B'] * 5,
        'starter_id': [10, 11, 12, 10, 11],
    })


def test_sample_one_draws_exactly_one_row_per_team_game_in_proportion_to_probability():
    df = _games()
    prob = np.array([0.8, 0.1, 0.1, 0.0, 1.0])
    rng = np.random.default_rng(0)
    picks = [sgs._sample_one(df, prob, rng) for _ in range(2000)]
    assert all(len(p) == 2 for p in picks)
    assert all(p.iloc[1] == 4 for p in picks)  # game 2 always picks the only candidate with probability
    share_first = np.mean([p.iloc[0] == 0 for p in picks])
    assert 0.75 < share_first < 0.85


def test_universes_give_each_simulation_its_own_teams_and_game_ids():
    out = sgs._universes(_games(), 3)
    assert len(out) == 15
    assert out[cons.team_name_col].nunique() == 3
    assert out[cons.game_id_col].nunique() == 6
    assert set(out['opp']) == {'B#0', 'B#1', 'B#2'}
    assert set(out[sgs._ORIG_TEAM]) == {'A'}
