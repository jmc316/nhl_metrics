import pandas as pd
import pytest

import constants as cons
from features.feat_player import lineup_strength
from features.feat_schedule import time_zones_crossed_last_n_days
from utils.player_feat_utils import DEFAULT_VALUE


def test_time_zone_travel_tracks_both_sides_and_resets_each_season():
    games = pd.DataFrame({
        cons.starttime_est_col: pd.to_datetime([
            '2025-03-11 19:00', '2025-03-07 19:00', '2025-03-10 19:00', '2025-10-10 19:00',
        ]),
        cons.venue_timezone_col: ['America/New_York', 'America/New_York', 'America/Phoenix', None],
        cons.season_name_col: ['20242025', '20242025', '20242025', '20252026'],
        cons.home_team_name_col: ['A', 'A', 'B', 'A'],
        cons.away_team_name_col: ['B', 'B', 'A', 'B'],
    }, index=[30, 10, 20, 40])

    time_zones_crossed_last_n_days(games, cons.home_team_name_col, n=2)
    time_zones_crossed_last_n_days(games, cons.away_team_name_col, n=1)

    assert games[cons.crossed_tz_n_days_col.format(pre='home', n=2)].tolist() == [5, 0, 2, 0]
    assert games[cons.crossed_tz_n_days_col.format(pre='away', n=1)].tolist() == [3, 0, 2, 0]


def test_repeated_lineup_uses_player_values_as_of_each_games_season():
    games = pd.DataFrame({
        cons.season_name_col: ['20242025', '20232024'],
        cons.home_lineup_col: ['[1, 999]', '[1, 999]'],
        cons.away_lineup_col: [None, '[1]'],
    })
    players = pd.DataFrame({
        'playerId': [1, 1, 1],
        cons.season_name_col: ['20232024', '20242025', '20222023'],
        'value': [8.0, 99.0, 3.0],
        'value_per60': [8.0, 99.0, 3.0],
    })

    result = lineup_strength(games, players)

    assert result[cons.lineup_strength_col.format(pre='home')].tolist() == pytest.approx([
        (3.0 * 0.7 + 8.0) / 1.7 + DEFAULT_VALUE, 3.0 + DEFAULT_VALUE,
    ])
    assert result[cons.lineup_strength_col.format(pre='away')].tolist() == [0, 3.0]
