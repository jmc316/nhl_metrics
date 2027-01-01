'''
Save every player's boxscore stats for each completed game to one CSV file per season.

The daily update calls this; run it alone from the project root with `python -m player_data.player_game_data`.
Games already saved are skipped, so an interrupted run can be restarted and later runs only fetch new games.
'''

import argparse
import os
import time

import pandas as pd
import constants as cons

from api import nhl as nhl_api
from schedule import load_sched_df
from utils.file_utils import csvLoad, csvSave

REQUEST_DELAY_SECS = 0.25
BACKOFF_BASE_SECS = 5
COOLDOWN_SECS = 120
COOLDOWN_AFTER_FAILURES = 3
SAVE_EVERY_N_GAMES = 100
POSITION_GROUPS = ['forwards', 'defense', 'goalies']


def _toi_to_secs(toi):
    minutes, seconds = toi.split(':')
    return int(minutes) * 60 + int(seconds)


def parse_boxscore(boxscore, game):
    '''
    Flatten a boxscore into one row per player.

    Parameters:
    boxscore (dict): Boxscore response from the NHL API.
    game (pd.Series): The game's row from the schedule.

    Returns:
    pd.DataFrame: Player stats for both teams, keeping every stat field the API returns.
    '''

    rows = []
    for home_or_away, team_name_col in (('home', cons.home_team_name_col), ('away', cons.away_team_name_col)):
        team_key = f'{home_or_away}Team'
        for group in POSITION_GROUPS:
            for player in boxscore['playerByGameStats'][team_key][group]:
                stats = dict(player)
                row = {cons.season_name_col: game[cons.season_name_col],
                       cons.game_id_col: game[cons.game_id_col],
                       cons.game_type_col: game[cons.game_type_col],
                       cons.game_date_col: boxscore['gameDate'],
                       'teamId': boxscore[team_key]['id'],
                       cons.team_name_col: game[team_name_col],
                       'homeOrAway': home_or_away,
                       'positionGroup': group,
                       'playerId': stats.pop('playerId'),
                       'name': stats.pop('name')['default'],
                       **stats}
                row['toiSecs'] = _toi_to_secs(row['toi'])
                rows.append(row)

    return pd.DataFrame(rows)


def _fetch_game(game, retries=4):
    game_id = game[cons.game_id_col]
    for attempt in range(retries):
        try:
            game_df = parse_boxscore(nhl_api.fetch_boxscore(game_id), game)
            if not game_df.empty:
                return game_df
        except Exception as ex:
            print(f'\tError fetching game {game_id} ({attempt + 1}/{retries}): {ex}')

        # exponential backoff, since failures are most likely API rate limiting
        if attempt + 1 < retries:
            time.sleep(BACKOFF_BASE_SECS * 2 ** attempt)

    return None


def _save_season(season, frames):
    season_df = pd.concat(frames, ignore_index=True).sort_values(
        by=[cons.game_id_col, 'homeOrAway', 'positionGroup', 'playerId'])
    # goalie-only columns leave gaps for skaters and vice versa, which would turn whole numbers into floats
    season_df = season_df.convert_dtypes()
    csvSave(season_df, cons.player_game_data_folder, cons.player_game_data_filename.format(season=season))


def update_player_game_data(sched_df=None, seasons=None):
    '''
    Fetch player stats for every completed game in the schedule that has not been saved yet.

    Parameters:
    sched_df (pd.DataFrame, optional): Schedule data. Defaults to all saved season schedules.
    seasons (list, optional): Season names to limit the update to. Defaults to all seasons.

    Returns:
    list: gameIds that could not be fetched.
    '''

    if sched_df is None:
        sched_df = load_sched_df()

    completed_df = sched_df.loc[sched_df[cons.last_period_col].notna()]
    if seasons:
        completed_df = completed_df.loc[completed_df[cons.season_name_col].isin(seasons)]

    failed = []
    for season, season_games in completed_df.groupby(cons.season_name_col):
        filename = cons.player_game_data_filename.format(season=season)
        frames = []
        saved_ids = set()
        if os.path.exists(os.path.join(cons.player_game_data_folder, filename)):
            saved_df = csvLoad(cons.player_game_data_folder, filename)
            frames.append(saved_df)
            saved_ids = set(saved_df[cons.game_id_col])

        pending = season_games.loc[~season_games[cons.game_id_col].isin(saved_ids)]
        print(f'{season}: {len(saved_ids)} games already saved, fetching {len(pending)}...')

        fetched = 0
        consecutive_failures = 0
        for idx, (_, game) in enumerate(pending.iterrows(), start=1):
            print(f'\t... game {idx}/{len(pending)}: {game[cons.game_id_col]}')
            game_df = _fetch_game(game)
            if game_df is None:
                failed.append(game[cons.game_id_col])
                consecutive_failures += 1
                if consecutive_failures >= COOLDOWN_AFTER_FAILURES:
                    print(f'\tLikely rate limited; cooling down for {COOLDOWN_SECS}s...')
                    time.sleep(COOLDOWN_SECS)
                    consecutive_failures = 0
                continue

            consecutive_failures = 0
            frames.append(game_df)
            fetched += 1
            if fetched % SAVE_EVERY_N_GAMES == 0:
                _save_season(season, frames)
            time.sleep(REQUEST_DELAY_SECS)

        if fetched:
            _save_season(season, frames)

    if failed:
        print(f'Failed to fetch {len(failed)} games, run again to retry them: {failed}')

    return failed


def main():
    parser = argparse.ArgumentParser(description='Update per-game player stats from NHL boxscores.')
    parser.add_argument('--season', dest='seasons', nargs='+', help='Only update these season names, e.g. 20252026')
    args = parser.parse_args()

    update_player_game_data(seasons=args.seasons)


if __name__ == '__main__':
    main()
