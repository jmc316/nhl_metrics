import pandas as pd

from torch_nn.backfill_player_shift_data import _parse_json_shifts


def test_json_shifts_skip_repeated_rows_and_teams_not_in_the_game():
    game = pd.Series({'seasonName': '20212022', 'gameId': 1, 'gameType': 2, 'gameDate': '2022-04-28',
                      'homeTeamId': 2, 'homeTeamAbbrev': 'NYI', 'awayTeamId': 15, 'awayTeamAbbrev': 'WSH'})
    shift = {'typeCode': 517, 'teamId': 2, 'playerId': 10, 'shiftNumber': 1, 'period': 1,
             'startTime': '00:00', 'endTime': '00:40', 'duration': '00:40'}

    shifts_df = _parse_json_shifts([shift, dict(shift), {**shift, 'teamId': 19, 'playerId': 11}], game)

    assert shifts_df['playerId'].tolist() == [10]
