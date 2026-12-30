import pandas as pd
import pytest

from torch_nn.build_player_game_table import BOXSCORE_COLS, game_rows


def test_on_ice_shot_counts_credit_the_players_leaving_at_a_shift_change():
    # home: skaters 1-5, goalie 6, skater 7 replaces skater 1 at 0:30; away: skaters 11-15, goalie 16
    home, away = [1, 2, 3, 4, 5, 6, 7], [11, 12, 13, 14, 15, 16]
    players_df = pd.DataFrame([
        {'seasonName': '20242025', 'gameId': 2024020001, 'gameType': 2, 'gameDate': '2024-10-04', 'playerId': pid,
         'name': str(pid), 'position': 'C', 'positionGroup': 'goalies' if pid in (6, 16) else 'forwards',
         'teamId': 100 if pid in home else 200, 'teamName': 'x', 'homeOrAway': 'home' if pid in home else 'away',
         **dict.fromkeys(BOXSCORE_COLS, 0)}
        for pid in home + away])
    spans = {pid: (0, 60) for pid in home + away} | {1: (0, 30), 7: (30, 60)}
    shifts_df = pd.DataFrame([{'playerId': pid, 'teamId': 100 if pid in home else 200, 'period': 1,
                               'startTimeSecs': start, 'durationSecs': end - start}
                              for pid, (start, end) in spans.items()])
    # a blocked away shot, then a home goal at the moment of the change
    shots_df = pd.DataFrame({'shootingPlayerId': [11, 1], 'shotTeamId': [200, 100], 'onice_strength': ['5v5'] * 2,
                             'xg': [None, 0.5], 'outcome': [0, 1], 'gameSecs': [10, 30]})

    rows, _ = game_rows(players_df, shifts_df, shots_df)
    rows = rows.set_index('playerId')

    assert rows.loc[2, ['CF_5v5', 'CA_5v5', 'GF_5v5']].tolist() == [1, 1, 1]
    assert rows.loc[11, ['CF_5v5', 'CA_5v5', 'GA_5v5']].tolist() == [1, 1, 1]
    assert rows.loc[1, 'xGF_5v5'] == 0.5 and rows.loc[7, 'xGF_5v5'] == 0
    assert rows.loc[1, 'xGD_per60_5v5'] == pytest.approx(0.5 * 3600 / 30)
