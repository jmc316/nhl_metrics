import pandas as pd
from unittest.mock import Mock

import constants as cons
import utils.nhl_utils as nhlu
import nhl_client
from start_goalie import backfill_goalie_data as bg


def _games(rows):
    return pd.DataFrame(rows, columns=[cons.home_win_prob_col, cons.away_win_prob_col, cons.last_period_col])


def test_assign_game_points_regulation_win_and_loss():
    out = nhlu.assign_game_points(_games([(0.6, 0.4, 'REG'), (0.3, 0.7, 'REG')]))
    assert list(out[cons.home_team_points_col]) == [2, 0]
    assert list(out[cons.away_team_points_col]) == [0, 2]


def test_assign_game_points_overtime_loser_gets_one_point():
    out = nhlu.assign_game_points(_games([(0.6, 0.4, 'OT'), (0.3, 0.7, 'SO')]))
    assert list(out[cons.home_team_points_col]) == [2, 1]
    assert list(out[cons.away_team_points_col]) == [1, 2]


def test_assign_game_points_does_not_mutate_input():
    games = _games([(0.6, 0.4, 'REG')])
    nhlu.assign_game_points(games)
    assert cons.home_team_points_col not in games.columns


def test_home_away_accumulation_fills_missing_teams_and_totals():
    home_df = pd.DataFrame({cons.home_team_name_col: ['Boston Bruins', 'Dallas Stars'], 'homeTeamPts': [10, 4]})
    away_df = pd.DataFrame({cons.away_team_name_col: ['Boston Bruins'], 'awayTeamPts': [6]})

    out = nhlu.home_away_accumulation(home_df, away_df, 'Pts')

    assert len(out) == len(cons.team_info)
    totals = out.set_index(cons.team_name_col)['totalPts']
    assert totals['Boston Bruins'] == 16
    assert totals['Dallas Stars'] == 4
    assert out['totalPts'].is_monotonic_decreasing
    assert 'homeTeamPts' not in out.columns and cons.away_team_name_col not in out.columns


def test_home_away_accumulation_keeps_segregated_columns():
    home_df = pd.DataFrame({cons.home_team_name_col: ['Boston Bruins'], 'homeTeamPts': [10]})
    away_df = pd.DataFrame({cons.away_team_name_col: ['Boston Bruins'], 'awayTeamPts': [6]})

    out = nhlu.home_away_accumulation(home_df, away_df, 'Pts', keep_segregated_cols=True)

    row = out.set_index(cons.team_name_col).loc['Boston Bruins']
    assert (row['totalHomePts'], row['totalAwayPts'], row['totalPts']) == (10, 6, 16)


def _goalie(player_id, name, starter):
    return {
        'playerId': player_id,
        'name': {'default': name},
        'starter': starter,
        'toi': '60:00' if starter else '00:00',
        'evenStrengthShotsAgainst': '20/20',
        'evenStrengthGoalsAgainst': 0,
        'shorthandedShotsAgainst': '5/5',
        'shorthandedGoalsAgainst': 0,
        'powerPlayShotsAgainst': '3/3',
        'powerPlayGoalsAgainst': 0,
        'shotsAgainst': 28,
        'saves': 28,
        'goalsAgainst': 0,
    }


def test_get_goalie_data_keeps_starter_and_backup_separate(monkeypatch):
    boxscore = {
        'startTimeUTC': '2025-10-10T23:00:00Z',
        'playerByGameStats': {
            'homeTeam': {
                'goalies': [
                    _goalie(20, 'Home Backup', False),
                    _goalie(10, 'Home Starter', True),
                ],
            },
            'awayTeam': {
                'goalies': [
                    _goalie(40, 'Away Backup', False),
                    _goalie(30, 'Away Starter', True),
                ],
            },
        },
    }
    response = Mock()
    response.json.return_value = boxscore
    monkeypatch.setattr(nhl_client.http_session, 'get', Mock(return_value=response))

    row = nhl_client.get_goalie_data(123).iloc[0]

    assert row['home_goalie_id'] == 10
    assert row['home_goalie_name'] == 'Home Starter'
    assert row['home_backup_id'] == 20
    assert row['home_backup_name'] == 'Home Backup'
    assert row['away_goalie_id'] == 30
    assert row['away_goalie_name'] == 'Away Starter'
    assert row['away_backup_id'] == 40
    assert row['away_backup_name'] == 'Away Backup'


def test_backfill_normalizes_same_goalie_starter_and_backup(monkeypatch):
    schedule = pd.DataFrame({
        cons.game_id_col: [123, 124],
        cons.season_name_col: ['20252026', '20252026'],
        cons.last_period_col: ['REG', None],
        cons.home_goalie_id_col: [10, 11],
        cons.home_goalie_name_col: ['Home Starter', 'Projected Starter'],
        cons.home_backup_id_col: [10, 12],
        cons.home_backup_name_col: ['Home Starter', 'Projected Backup'],
        cons.away_goalie_id_col: [30, 31],
        cons.away_goalie_name_col: ['Away Starter', 'Projected Away Starter'],
        cons.away_backup_id_col: [40, 41],
        cons.away_backup_name_col: ['Away Backup', 'Projected Away Backup'],
    })

    monkeypatch.setattr(
        bg,
        '_fetch_goalie_data',
        lambda game_id: pd.DataFrame([{
            cons.game_id_col: game_id,
            cons.home_goalie_id_col: 10,
            cons.home_goalie_name_col: 'Correct Starter',
            cons.home_backup_id_col: 20,
            cons.home_backup_name_col: 'Correct Backup',
            cons.away_goalie_id_col: 30,
            cons.away_goalie_name_col: 'Correct Away Starter',
            cons.away_backup_id_col: 40,
            cons.away_backup_name_col: 'Correct Away Backup',
        }]),
    )

    result = bg.backfill_goalie_data(schedule, dry_run=True)
    completed = result.loc[result[cons.game_id_col] == 123].iloc[0]

    assert completed[cons.home_goalie_id_col] == 10
    assert completed[cons.home_backup_id_col] == 20
    assert completed[cons.away_goalie_id_col] == 30
    assert completed[cons.away_backup_id_col] == 40

    future = result.loc[result[cons.game_id_col] == 124].iloc[0]
    assert future[cons.home_goalie_id_col] == 11
    assert future[cons.home_backup_id_col] == 12
