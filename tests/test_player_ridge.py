import pandas as pd

import torch_nn.player_ridge as pr


def test_context_features_only_use_earlier_games():
    def game(game_id, date, player, team, xgf):
        return {'gameId': game_id, 'gameDate': date, 'playerId': player, 'teamId': team,
                'opponentTeamId': 30 - team, 'homeOrAway': 'home' if team == 10 else 'away',
                'hasShiftData': True, 'xGF_5v5': xgf, 'xGA_5v5': 0.0, 'toiSecs_5v5': 600}

    games = pd.DataFrame([game(1, '2021-10-01', 1, 10, 1.0), game(1, '2021-10-01', 2, 20, 0.0),
                          game(2, '2021-10-03', 1, 10, 5.0), game(2, '2021-10-03', 2, 20, 0.0)])
    changed = games.copy()
    changed.loc[changed['gameId'] == 2, 'xGF_5v5'] = 50.0

    cols = [col for group in pr.CONTEXT_GROUPS.values() for col in group]
    second_game = games[games['gameId'] == 2]
    features = pr.add_context_features(second_game, games)

    pd.testing.assert_frame_equal(features[cols], pr.add_context_features(second_game, changed)[cols])
    assert features['is_home'].tolist() == [1, 0]
    # the away player's opponent is the home team, which had the stronger first game
    assert features['opp_xGF_per60'].iloc[1] == features['team_xGF_per60'].iloc[0]


def test_pregame_features_only_use_earlier_games():
    games = pd.DataFrame([{'seasonName': '20212022', 'gameId': game_id, 'gameDate': date, 'playerId': 1,
                           'hasShiftData': True,
                           **{col: 0 for col in pr.ON_ICE_STATS + pr.BOX_STATS},
                           'toiSecs': 1000, 'toiSecs_5v5': toi}
                          for game_id, date, toi in [(1, '2021-10-01', 600), (2, '2021-10-03', 900)]])

    rows = pd.DataFrame({'playerId': [1, 1, 1, 2], 'gameDate': ['2021-10-01', '2021-10-03', '2021-10-05', '2021-10-05']})
    features = pr.add_pregame_features(rows, pr.player_states(games))

    assert features['has_history'].tolist() == [0, 1, 1, 0]
    # the second game's row sees only the first game; a later row sees both
    assert features['expected_toi_5v5'].iloc[1] == 600
    assert 600 < features['expected_toi_5v5'].iloc[2] < 900
    assert features['expected_toi_5v5'].iloc[0] == pr.DEFAULT_TOI_5V5_SECS
