import pandas as pd
import pytest

import torch_nn.lineup_ridge as lr


def _player_row(player_id, season, goals, position='forward'):
    row = {stat: 0 for stat in lr.STAT_COLS}
    row.update(playerId=player_id, seasonName=season, position=position,
               goals=goals, gamesPlayed=10, totToi=10000)
    return row


def test_lineup_features_use_only_prior_seasons_and_skip_goalies():
    player_df = pd.DataFrame([
        _player_row(1, '20212022', 10),
        _player_row(1, '20222023', 99),  # same season as the game, must be ignored
        _player_row(3, '20212022', 50, position='goalie'),
    ])
    games_df = pd.DataFrame({'seasonName': ['20222023'],
                             'homeTeamLineup': ['[1, 3]'], 'awayTeamLineup': ['[2]']})

    diff = lr.lineup_diff_features(games_df, player_df).iloc[0]

    assert diff['goals_per60'] == pytest.approx(10 * 3600 / (10000 + lr.SHRINK_TOI_SECS))
    assert diff['has_history'] == 1.0


def test_lineup_change_compares_tonight_with_earlier_games_only():
    player_df = pd.DataFrame([_player_row(1, '20212022', 10), _player_row(2, '20212022', 0)])
    # team A dresses its scorer in the first and third games but not the second
    games_df = pd.DataFrame({'seasonName': ['20222023'] * 3,
                             'homeTeamName': ['A'] * 3, 'awayTeamName': ['B'] * 3,
                             'homeTeamLineup': ['[1]', '[2]', '[1]'], 'awayTeamLineup': ['[2]'] * 3})

    change = lr.lineup_change_features(games_df, player_df)['goals_per60']
    scorer_rate = 10 * 3600 / (10000 + lr.SHRINK_TOI_SECS)

    assert change.tolist() == pytest.approx([0, -scorer_rate, scorer_rate / 2])

