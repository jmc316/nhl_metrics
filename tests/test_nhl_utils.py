import pandas as pd

import constants as cons
import utils.nhl_utils as nhlu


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
