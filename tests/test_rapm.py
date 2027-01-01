import numpy as np
import pandas as pd
import pytest

from rapm.build_stints import HOME_COLS, AWAY_COLS, game_stints
from rapm.features import rapm_scores
from rapm.model import RapmData
from rapm.talent import pregame_rate


def test_stints_split_on_line_changes_and_credit_shots_to_the_players_leaving():
    # home: skaters 1-5, goalie 6, skater 7 replaces skater 1 at 0:30; away: skaters 11-15, goalie 16
    home, away = [1, 2, 3, 4, 5, 6, 7], [11, 12, 13, 14, 15, 16]
    players_df = pd.DataFrame([
        {'seasonName': '20242025', 'gameId': 2024020001, 'gameDate': '2024-10-04', 'playerId': pid,
         'positionGroup': 'goalies' if pid in (6, 16) else 'forwards', 'teamId': 100 if pid in home else 200,
         'homeOrAway': 'home' if pid in home else 'away'}
        for pid in home + away])
    spans = {pid: (0, 60) for pid in home + away} | {1: (0, 30), 7: (30, 60)}
    shifts_df = pd.DataFrame([{'playerId': pid, 'teamId': 100 if pid in home else 200, 'period': 1,
                               'startTimeSecs': start, 'durationSecs': end - start}
                              for pid, (start, end) in spans.items()])
    shots_df = pd.DataFrame({'shotTeamId': [200, 100, 200], 'onice_strength': ['5v5'] * 3,
                             'xg': [0.1, 0.5, 0.2], 'outcome': [0, 1, 0], 'gameSecs': [10, 30, 31]})

    stints = game_stints(players_df, shifts_df, shots_df)

    assert stints['startSecs'].tolist() == [0, 30]
    assert stints['durationSecs'].tolist() == [30, 30]
    assert stints['home_score_diff'].tolist() == [0, 1]
    assert stints['home_xg'].tolist() == [0.5, 0]
    assert stints['away_xg'].tolist() == [0.1, 0.2]
    assert sorted(stints.iloc[0][HOME_COLS]) == [1, 2, 3, 4, 5]
    assert sorted(stints.iloc[1][HOME_COLS]) == [2, 3, 4, 5, 7]


def test_talent_rate_uses_only_earlier_games_and_shrinks_toward_average():
    history = pd.DataFrame({'playerId': [1, 1], 'gameDate': ['2024-01-01', '2024-12-31'],
                            'residual': [2.0, 4.0], 'exposure': [1.0, 1.0]})
    rows = pd.DataFrame({'playerId': [1, 1, 2], 'gameDate': ['2024-01-01', '2024-12-31', '2024-12-31']})

    rates = pregame_rate(history, rows, prior=3, halflife_days=365)

    # the first game is 365 days old at the second, so it counts half
    np.testing.assert_allclose(rates, [0, 1.0 / 3.5, 0])


def test_lineup_values_weight_by_ice_time_and_treat_unknown_players_as_average():
    lineups = pd.DataFrame({'gameId': 1, 'gameDate': '2024-11-05', 'side': ['home', 'home', 'away'],
                            'playerId': [1, 99, 2], 'expected_toi_5v5': [900, 300, 600]})
    ratings = pd.DataFrame({'month': '2024-11', 'playerId': [1, 2], 'net': [0.6, 0.1]})

    scores = rapm_scores(lineups, ratings)

    assert scores.loc[1] == pytest.approx(0.6 * 900 / 1200 - 0.1)
    # upcoming games past the latest fit use it; games before the first fit have no value
    later = rapm_scores(lineups.assign(gameDate='2025-03-01'), ratings)
    assert later.loc[1] == pytest.approx(scores.loc[1])
    assert np.isnan(rapm_scores(lineups.assign(gameDate='2024-10-01'), ratings).loc[1])


def make_stints(month, home_xg, count=40):
    rng = np.random.default_rng(int(month[-2:]))
    rows = []
    for _ in range(count):
        skaters = rng.permutation(np.arange(1, 21))[:10]
        rows.append({'gameDate': f'{month}-10', 'durationSecs': 60, 'home_score_diff': 0,
                     'home_xg': home_xg(set(skaters[:5])), 'away_xg': home_xg(set(skaters[5:])),
                     **dict(zip(HOME_COLS, skaters[:5])), **dict(zip(AWAY_COLS, skaters[5:]))})

    return pd.DataFrame(rows)


def test_walk_forward_finds_the_strong_player_using_only_earlier_months():
    boosted = lambda player: lambda attackers: 0.1 if player in attackers else 0.02
    first = make_stints('2024-10', boosted(1))
    later = make_stints('2024-11', boosted(2))

    ratings = RapmData(pd.concat([first, later])).ratings(prior_secs=60, halflife_days=365)

    november = ratings[ratings['month'] == '2024-11'].set_index('playerId')
    december = ratings[ratings['month'] == '2024-12'].set_index('playerId')
    assert november['off'].idxmax() == 1
    # November's stints only reach the ratings from December
    assert december.loc[2, 'off'] > november.loc[2, 'off'] + 0.5
    only_first = RapmData(first).ratings(prior_secs=60, halflife_days=365).set_index('playerId')
    np.testing.assert_allclose(november['net'], only_first.loc[november.index, 'net'])
