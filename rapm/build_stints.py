'''
Build the stints used by RAPM: stretches of 5v5 play with the same skaters, goalies and score.

Run from the project root with `python -m rapm.build_stints`.
'''

import argparse
import os

import numpy as np
import pandas as pd
import constants as cons
import utils.player_feat_utils as pl_ut

from utils.file_utils import csvLoad, csvSave
from torch_nn.build_player_game_table import data_seasons, event_seconds, on_ice_matrix, saved_game_ids

HOME_COLS = [f'home_{i}' for i in range(1, 6)]
AWAY_COLS = [f'away_{i}' for i in range(1, 6)]
STINT_COLS = [cons.season_name_col, cons.game_id_col, cons.game_date_col, 'startSecs', 'durationSecs',
              'home_score_diff', 'home_xg', 'away_xg'] + HOME_COLS + AWAY_COLS


def player_names(boxscore_df):
    '''
    Names by playerId: full names from the player data, else the abbreviated boxscore name.

    Parameters:
    boxscore_df (pd.DataFrame): Rows with playerId and name.

    Returns:
    pd.Series: name indexed by playerId.
    '''

    player_df = pl_ut.load_player_df().drop_duplicates('playerId', keep='last').set_index('playerId')
    full = player_df['firstName'] + ' ' + player_df['lastName']

    return full.combine_first(boxscore_df.drop_duplicates('playerId', keep='last').set_index('playerId')['name'])


def game_stints(players_df, shifts_df, shots_df):
    '''
    Split one game's 5v5 time into stints.

    Parameters:
    players_df (pd.DataFrame): Boxscore rows for every player in the game, including goalies.
    shifts_df (pd.DataFrame): The game's shifts; must not be empty.
    shots_df (pd.DataFrame): The game's shot events with gameSecs.

    Returns:
    pd.DataFrame: One row of STINT_COLS per stint.
    '''

    team_ids = players_df.drop_duplicates('homeOrAway').set_index('homeOrAway')['teamId']
    player_ids, on_ice, team, is_goalie, full_strength = on_ice_matrix(players_df, shifts_df, team_ids)
    seconds = on_ice.shape[1]

    # index i covers (i, i + 1], so an event at second t ends second index t - 1
    is_home_shot = (shots_df['shotTeamId'] == team_ids['home']).to_numpy()
    times = shots_df['gameSecs'].to_numpy(dtype=int)
    goals = shots_df[cons.xgoal_label_col].to_numpy() == 1
    margin = np.zeros(seconds)
    scored = goals & (times < seconds)
    np.add.at(margin, times[scored], np.where(is_home_shot[scored], 1, -1))
    margin = np.cumsum(margin)

    changed = np.ones(seconds, dtype=bool)
    changed[1:] = (on_ice[:, 1:] != on_ice[:, :-1]).any(axis=0) | (margin[1:] != margin[:-1])
    stint_of_second = np.cumsum(changed) - 1
    starts = np.flatnonzero(changed)

    xg = shots_df['xg'].fillna(0).to_numpy(dtype=float)
    counted = (shots_df['onice_strength'] == '5v5').to_numpy() & (times >= 1) & (times <= seconds)
    stint_xg = {side: np.bincount(stint_of_second[times[counted & mask] - 1], weights=xg[counted & mask],
                                  minlength=len(starts))
                for side, mask in (('home', is_home_shot), ('away', ~is_home_shot))}

    stints = pd.DataFrame({
        cons.season_name_col: players_df[cons.season_name_col].iloc[0],
        cons.game_id_col: players_df[cons.game_id_col].iloc[0],
        cons.game_date_col: players_df[cons.game_date_col].iloc[0],
        'startSecs': starts,
        'durationSecs': np.bincount(stint_of_second),
        'home_score_diff': margin[starts].astype(int),
        'home_xg': stint_xg['home'],
        'away_xg': stint_xg['away'],
    })[full_strength[starts]].copy()

    ids = np.asarray(player_ids)
    skaters = on_ice[:, stints['startSecs'].to_numpy()] & ~is_goalie[:, None]
    for side, cols in (('home', HOME_COLS), ('away', AWAY_COLS)):
        side_on = skaters & (team == team_ids[side])[:, None]
        stints[cols] = np.array([ids[column] for column in side_on.T], dtype='int64').reshape(len(stints), 5)

    return stints[STINT_COLS]


def _pending_games(season):
    '''Games with boxscore stats and shifts that are not in the saved stints; None if there are no stints.'''
    filename = cons.rapm_stints_filename.format(season=season)
    if not os.path.exists(os.path.join(cons.rapm_stints_folder, filename)):
        return None

    players = saved_game_ids(cons.player_game_data_folder, cons.player_game_data_filename.format(season=season))
    shifts = saved_game_ids(cons.player_shift_data_folder, cons.player_shift_data_filename.format(season=season))

    return (players & shifts) - saved_game_ids(cons.rapm_stints_folder, filename)


def build_season(season, incremental=False):
    '''
    Build and save one season's stints.

    Parameters:
    season (str): Season name, e.g. '20252026'.
    incremental (bool, optional): Only build games missing from the saved stints, keeping the others.

    Returns:
    pd.DataFrame: The saved stints, or None if an incremental build had nothing to add.
    '''

    pending = _pending_games(season) if incremental else None
    if pending is not None and not pending:
        return None

    players_df = csvLoad(cons.player_game_data_folder, cons.player_game_data_filename.format(season=season))
    if pending is not None:
        players_df = players_df[players_df[cons.game_id_col].isin(pending)]
    shifts_df = csvLoad(cons.player_shift_data_folder, cons.player_shift_data_filename.format(season=season))
    pbp_df = csvLoad(cons.pbp_data_folder, cons.pbp_data_filename.format(season=season))
    xg_df = csvLoad(cons.xgoal_predictions_folder, cons.xgoal_predictions_filename.format(season=season))

    shifts = dict(tuple(shifts_df.groupby(cons.game_id_col)))
    shots = dict(tuple(event_seconds(pbp_df, xg_df).groupby(cons.game_id_col)))

    game_ids = [game_id for game_id in players_df[cons.game_id_col].unique() if game_id in shifts and game_id in shots]
    if not game_ids:
        return None
    players = dict(tuple(players_df.groupby(cons.game_id_col)))
    names = player_names(players_df)

    stints = pd.concat([game_stints(players[game_id], shifts[game_id], shots[game_id])
                        for game_id in sorted(game_ids)], ignore_index=True)
    for col in HOME_COLS + AWAY_COLS:
        stints[f'{col}_name'] = stints[col].map(names)
    print(f'{season}: {len(stints)} stints from {len(game_ids)} games, '
          f"{stints['durationSecs'].sum() / 60 / len(game_ids):.1f} 5v5 minutes per game")

    if pending is not None:
        saved = csvLoad(cons.rapm_stints_folder, cons.rapm_stints_filename.format(season=season))
        stints = pd.concat([saved, stints], ignore_index=True).sort_values(
            [cons.game_id_col, 'startSecs'], kind='stable', ignore_index=True)
    os.makedirs(cons.rapm_stints_folder, exist_ok=True)
    csvSave(stints, cons.rapm_stints_folder, cons.rapm_stints_filename.format(season=season))

    return stints


def main():
    parser = argparse.ArgumentParser(description='Build the 5v5 RAPM stints.')
    parser.add_argument('--season', dest='seasons', nargs='+', help='Only build these season names, e.g. 20252026')
    args = parser.parse_args()

    for season in args.seasons or data_seasons():
        build_season(season)


if __name__ == '__main__':
    main()
