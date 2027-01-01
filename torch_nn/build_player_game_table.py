'''
Build one row per skater per game from the boxscore stats, shifts, play-by-play and xG predictions.

Run from the project root with `python -m torch_nn.build_player_game_table`. Columns ending in `_5v5` are
5v5 with both goalies in net; `xGF`/`CF`/`GF` are on-ice for the player's team and `xGA`/`CA`/`GA` against.
'''

import argparse
import os

import numpy as np
import pandas as pd
import constants as cons

from utils.file_utils import csvLoad, csvSave

PERIOD_SECS = 1200
REGULAR_SEASON_OT_SECS = 300
ON_ICE_COLS = ['toiSecs_5v5', 'xGF_5v5', 'xGA_5v5', 'CF_5v5', 'CA_5v5', 'GF_5v5', 'GA_5v5']
INDIVIDUAL_COLS = ['ixG', 'ixG_5v5', 'iCF_5v5']
BOXSCORE_COLS = ['toiSecs', 'goals', 'assists', 'points', 'plusMinus', 'pim', 'hits', 'powerPlayGoals', 'sog',
                 'faceoffWinningPctg', 'blockedShots', 'shifts', 'giveaways', 'takeaways']
ID_COLS = [cons.season_name_col, cons.game_id_col, cons.game_type_col, cons.game_date_col, 'playerId', 'name',
           'position', 'positionGroup', 'teamId', cons.team_name_col, 'opponentTeamId', 'homeOrAway']


def event_seconds(pbp_df, xg_df):
    '''
    Add each shot's elapsed game time to the xG rows.

    Parameters:
    pbp_df (pd.DataFrame): Play-by-play with periodDescriptor and timeRemaining.
    xg_df (pd.DataFrame): Shot events with xG.

    Returns:
    pd.DataFrame: xg_df with a gameSecs column.
    '''

    times = pbp_df[[cons.game_id_col, 'eventId', 'periodDescriptor', 'timeRemaining']].drop_duplicates(
        subset=[cons.game_id_col, 'eventId'])
    shots = xg_df.merge(times, on=[cons.game_id_col, 'eventId'], how='left', validate='many_to_one')

    descriptor = shots['periodDescriptor'].astype(str)
    period = descriptor.str.extract(r"'number': (\d+)")[0].astype(int)
    # only regular season overtime is shorter than a regulation period
    is_short = descriptor.str.contains("'OT'") & (shots[cons.game_id_col] // 10000 % 100 == 2)
    length = np.where(is_short, REGULAR_SEASON_OT_SECS, PERIOD_SECS)

    remaining = shots['timeRemaining'].astype(str)
    if remaining.str.contains(':').any():
        parts = remaining.str.split(':', expand=True).astype(int)
        remaining = parts[0] * 60 + parts[1]
    shots['gameSecs'] = (period - 1) * PERIOD_SECS + length - remaining.astype(int)

    return shots.drop(columns=['periodDescriptor', 'timeRemaining'])


def on_ice_matrix(players_df, shifts_df, team_ids):
    '''
    Mark who was on the ice during every second of a game.

    Parameters:
    players_df (pd.DataFrame): Boxscore rows for every player in the game, including goalies.
    shifts_df (pd.DataFrame): The game's shifts; must not be empty.
    team_ids (pd.Series): The two teams' ids.

    Returns:
    tuple: (player_ids, on_ice with one row per player and one column per second, each player's team id,
        goalie flags, per-second flags for 5v5 with both goalies in net).
    '''

    start = ((shifts_df['period'] - 1) * PERIOD_SECS + shifts_df['startTimeSecs']).to_numpy(dtype=int)
    end = start + shifts_df['durationSecs'].to_numpy(dtype=int)
    codes, player_ids = pd.factorize(shifts_df['playerId'])

    on_ice = np.zeros((len(player_ids), end.max()), dtype=bool)
    for code, first, last in zip(codes, start, end):
        on_ice[code, first:last] = True

    team = shifts_df.drop_duplicates('playerId').set_index('playerId')['teamId'].reindex(player_ids).to_numpy()
    goalie_ids = players_df.loc[players_df['positionGroup'] == 'goalies', 'playerId']
    is_goalie = np.isin(player_ids, goalie_ids)
    full_strength = np.ones(on_ice.shape[1], dtype=bool)
    for team_id in team_ids:
        full_strength &= on_ice[(team == team_id) & ~is_goalie].sum(axis=0) == 5
        full_strength &= on_ice[(team == team_id) & is_goalie].sum(axis=0) == 1

    return player_ids, on_ice, team, is_goalie, full_strength


def game_rows(players_df, shifts_df, shots_df):
    '''
    Build the skater rows for one game.

    Parameters:
    players_df (pd.DataFrame): Boxscore rows for every player in the game, including goalies.
    shifts_df (pd.DataFrame): The game's shifts; empty if the game has none.
    shots_df (pd.DataFrame): The game's shot events with gameSecs.

    Returns:
    tuple: (skater rows, dict of shift matching check counts).
    '''

    team_ids = players_df.drop_duplicates('homeOrAway').set_index('homeOrAway')['teamId']
    skaters = players_df.loc[players_df['positionGroup'] != 'goalies'].copy()
    skaters['opponentTeamId'] = np.where(skaters['teamId'] == team_ids['home'], team_ids['away'], team_ids['home'])
    checks = {'shots_5v5': 0, 'shots_5_skaters': 0, 'shooter_on_ice': 0}

    shots_df = shots_df.assign(teamId=shots_df['shotTeamId'])
    is_5v5 = shots_df['onice_strength'] == '5v5'

    for col, values in (('ixG', shots_df.groupby('shootingPlayerId')['xg'].sum()),
                        ('ixG_5v5', shots_df[is_5v5].groupby('shootingPlayerId')['xg'].sum()),
                        ('iCF_5v5', shots_df[is_5v5].groupby('shootingPlayerId').size())):
        skaters[col] = skaters['playerId'].map(values).fillna(0)

    if shifts_df.empty:
        skaters[ON_ICE_COLS] = np.nan
    else:
        player_ids, on_ice, team, is_goalie, full_strength = on_ice_matrix(players_df, shifts_df, team_ids)

        shots = shots_df[is_5v5]
        # a shot at second t belongs to the shifts with start < t <= end, so goals go to players leaving the ice
        index = np.clip(shots['gameSecs'].to_numpy(dtype=int) - 1, 0, on_ice.shape[1] - 1)
        present = on_ice[:, index]
        same_team = team[:, None] == shots['teamId'].to_numpy()[None, :]
        shot_for = (present & same_team).astype(float)
        shot_against = (present & ~same_team).astype(float)
        xg = shots['xg'].fillna(0).to_numpy(dtype=float)
        goal = shots[cons.xgoal_label_col].fillna(0).to_numpy(dtype=float)

        on_ice_df = pd.DataFrame({
            'toiSecs_5v5': (on_ice & full_strength).sum(axis=1),
            'xGF_5v5': shot_for @ xg,
            'xGA_5v5': shot_against @ xg,
            'CF_5v5': shot_for.sum(axis=1),
            'CA_5v5': shot_against.sum(axis=1),
            'GF_5v5': shot_for @ goal,
            'GA_5v5': shot_against @ goal,
        }, index=player_ids)
        skaters = skaters.join(on_ice_df, on='playerId')
        skaters[ON_ICE_COLS] = skaters[ON_ICE_COLS].fillna(0)

        skaters_on = present[~is_goalie]
        checks = {
            'shots_5v5': len(shots),
            'shots_5_skaters': int(((skaters_on & same_team[~is_goalie]).sum(axis=0) == 5).__and__(
                (skaters_on & ~same_team[~is_goalie]).sum(axis=0) == 5).sum()),
            'shooter_on_ice': int((present & (player_ids.to_numpy()[:, None]
                                              == shots['shootingPlayerId'].to_numpy()[None, :])).any(axis=0).sum()),
        }

    toi = skaters['toiSecs_5v5'].where(skaters['toiSecs_5v5'] > 0)
    skaters['xGD_per60_5v5'] = (skaters['xGF_5v5'] - skaters['xGA_5v5']) * 3600 / toi
    skaters['hasShiftData'] = not shifts_df.empty

    return skaters[ID_COLS + BOXSCORE_COLS + INDIVIDUAL_COLS + ON_ICE_COLS + ['xGD_per60_5v5', 'hasShiftData']], checks


def data_seasons():
    '''Every season with saved boxscore stats.'''
    return sorted(name[:8] for name in os.listdir(cons.player_game_data_folder) if name.endswith('.csv'))


def saved_game_ids(folder, filename):
    '''The gameIds in a saved season file, read without loading its other columns.'''
    path = os.path.join(folder, filename)

    return set(pd.read_csv(path, usecols=[cons.game_id_col])[cons.game_id_col])


def _pending_games(season):
    '''Games missing from the saved table, or saved without shifts that have since arrived; None if no table.'''
    filename = cons.player_game_table_filename.format(season=season)
    if not os.path.exists(os.path.join(cons.player_game_table_folder, filename)):
        return None

    saved = pd.read_csv(os.path.join(cons.player_game_table_folder, filename),
                        usecols=[cons.game_id_col, 'hasShiftData'])
    players = saved_game_ids(cons.player_game_data_folder, cons.player_game_data_filename.format(season=season))
    shifts = saved_game_ids(cons.player_shift_data_folder, cons.player_shift_data_filename.format(season=season))
    gained_shifts = set(saved.loc[~saved['hasShiftData'], cons.game_id_col]) & shifts

    return (players - set(saved[cons.game_id_col])) | gained_shifts


def build_season(season, incremental=False):
    '''
    Build and save one season's player-game table.

    Parameters:
    season (str): Season name, e.g. '20252026'.
    incremental (bool, optional): Only build games that are new or have gained shift data, keeping the saved rows of
        the others. Rebuild in full after changing the table's logic.

    Returns:
    pd.DataFrame: The saved table, or None if an incremental build had nothing to add.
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
    shots_df = event_seconds(pbp_df, xg_df)
    shots = dict(tuple(shots_df.groupby(cons.game_id_col)))

    frames, totals = [], {}
    no_shots = []
    for game_id, game_players in players_df.groupby(cons.game_id_col):
        # without shot events, individual and on-ice stats would wrongly read as zero
        if game_id not in shots:
            no_shots.append(game_id)
            continue
        rows, checks = game_rows(game_players, shifts.get(game_id, shifts_df.iloc[:0]), shots[game_id])
        frames.append(rows)
        for key, value in checks.items():
            totals[key] = totals.get(key, 0) + value

    if not frames:
        print(f'{season}: no xG shots yet for {len(no_shots)} game(s)')
        return None

    table = pd.concat(frames, ignore_index=True)
    shot_count = max(totals['shots_5v5'], 1)
    unmatched = '' if pending is not None else f'{len(set(shots) - set(players_df[cons.game_id_col]))} without boxscore stats, '
    print(f"{season}: {len(table)} rows from {len(frames)} games, "
          f"{int((~table['hasShiftData']).groupby(table[cons.game_id_col]).any().sum())} without shifts, "
          f"{unmatched}{len(no_shots)} without shots; "
          f"5v5 shots with 5 skaters a side {totals['shots_5_skaters'] / shot_count:.2%}, "
          f"shooter on ice {totals['shooter_on_ice'] / shot_count:.2%}")

    if pending is not None:
        saved = csvLoad(cons.player_game_table_folder, cons.player_game_table_filename.format(season=season))
        saved = saved[~saved[cons.game_id_col].isin(table[cons.game_id_col])]
        table = pd.concat([saved, table], ignore_index=True).sort_values(cons.game_id_col, kind='stable',
                                                                          ignore_index=True)
    csvSave(table, cons.player_game_table_folder, cons.player_game_table_filename.format(season=season))

    return table


def main():
    parser = argparse.ArgumentParser(description='Build the per-skater, per-game table.')
    parser.add_argument('--season', dest='seasons', nargs='+', help='Only build these season names, e.g. 20252026')
    args = parser.parse_args()

    for season in args.seasons or data_seasons():
        build_season(season)


if __name__ == '__main__':
    main()
