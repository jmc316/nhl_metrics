import pandas as pd

import torch_nn.player_ridge as pr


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
