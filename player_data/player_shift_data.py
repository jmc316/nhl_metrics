'''
Save one row per player shift for every completed game, with an HTML fallback for missing or wrong JSON data.

The daily update calls this; run it alone from the project root with `python -m player_data.player_shift_data`.
Games already saved are skipped, so an interrupted run can be resumed.
'''

import argparse
import os
import time

import pandas as pd
import requests
from bs4 import BeautifulSoup

import constants as cons
from api import nhl as nhl_api
from schedule import load_sched_df
from utils.file_utils import csvLoad, csvSave


REQUEST_DELAY_SECS = 0.25
BACKOFF_BASE_SECS = 5
COOLDOWN_SECS = 120
COOLDOWN_AFTER_FAILURES = 3
SAVE_EVERY_N_GAMES = 100
REQUEST_TIMEOUT_SECS = 20
SHIFT_TYPE_CODE = 517
TOI_TOLERANCE_SECS = 2
HTML_CODES = {'home': 'H', 'away': 'V'}
http_session = requests.Session()


def _toi_to_secs(value):
    minutes, seconds = value.split(':')
    return int(minutes) * 60 + int(seconds)


def _shift_row(game, player_id, team_id, team_abbrev, home_or_away, shift_number,
               period, start_secs, end_secs, duration_secs, source):
    return {
        cons.season_name_col: str(game[cons.season_name_col]),
        cons.game_id_col: game[cons.game_id_col],
        cons.game_type_col: game[cons.game_type_col],
        cons.game_date_col: game[cons.game_date_col],
        'teamId': team_id,
        'teamAbbrev': team_abbrev,
        'homeOrAway': home_or_away,
        'playerId': int(player_id),
        'shiftNumber': int(shift_number),
        'period': int(period),
        'startTimeSecs': int(start_secs),
        'endTimeSecs': int(end_secs),
        'durationSecs': int(duration_secs),
        'source': source,
    }


def _parse_json_shifts(data, game):
    rows = []
    team_ids = {
        int(game['homeTeamId']): ('home', game['homeTeamAbbrev']),
        int(game['awayTeamId']): ('away', game['awayTeamAbbrev']),
    }

    for shift in data:
        if shift.get('typeCode') != SHIFT_TYPE_CODE or not shift.get('duration'):
            continue

        # the feed sometimes mixes in shifts from teams that did not play this game
        team_id = int(shift['teamId'])
        if team_id not in team_ids:
            continue
        home_or_away, team_abbrev = team_ids[team_id]
        rows.append(_shift_row(
            game, shift['playerId'], team_id, team_abbrev, home_or_away,
            shift['shiftNumber'], shift['period'],
            _toi_to_secs(shift['startTime']), _toi_to_secs(shift['endTime']),
            _toi_to_secs(shift['duration']), 'json'))

    shifts_df = pd.DataFrame(rows)
    if not shifts_df.empty:
        # some games repeat shifts under different row ids
        shifts_df = shifts_df.drop_duplicates(subset=['playerId', 'period', 'startTimeSecs', 'endTimeSecs'])
    return shifts_df


def _toi_mismatches(shifts_df, boxscore_teams):
    '''Return (playerId, shift total, boxscore TOI) for players whose shifts do not add up.'''
    totals = shifts_df.groupby('playerId')['durationSecs'].sum()
    mismatches = []
    for box_team in boxscore_teams:
        for position_group in box_team.values():
            for player in position_group:
                expected = _toi_to_secs(player['toi'])
                actual = int(totals.get(player['playerId'], 0))
                if expected and abs(actual - expected) > TOI_TOLERANCE_SECS:
                    mismatches.append((player['playerId'], actual, expected))

    return mismatches


def _period_number(value):
    if value == 'OT':
        return 4
    return int(value)


def _parse_html_shift_rows(response, game, home_or_away, box_team):
    soup = BeautifulSoup(response.content, 'html.parser')
    sweater_number = None
    rows = []
    malformed = 0
    player_ids = {
        int(player['sweaterNumber']): int(player['playerId'])
        for position_group in box_team.values()
        for player in position_group
    }
    team_id = int(game[f'{home_or_away}TeamId'])
    team_abbrev = game[f'{home_or_away}TeamAbbrev']

    for tr in soup.find_all('tr'):
        cells = tr.find_all('td', recursive=False)
        if cells and 'playerHeading' in (cells[0].get('class') or []):
            try:
                sweater_number = int(cells[0].get_text().split()[0])
            except (IndexError, ValueError):
                sweater_number = None
            continue

        values = [cell.get_text(strip=True) for cell in cells]
        if sweater_number is None or len(values) != 6 or not values[0].isdigit() or '/' not in values[2]:
            continue

        try:
            period = _period_number(values[1])
            start_secs = _toi_to_secs(values[2].split('/')[0].strip())
            end_secs = _toi_to_secs(values[3].split('/')[0].strip())
            duration_secs = _toi_to_secs(values[4])
            player_id = player_ids[sweater_number]
        except (KeyError, ValueError):
            malformed += 1
            continue

        rows.append(_shift_row(
            game, player_id, team_id, team_abbrev, home_or_away,
            values[0], period, start_secs, end_secs, duration_secs, 'html'))

    shifts_df = pd.DataFrame(rows)
    if shifts_df.empty:
        raise ValueError(f'No shifts parsed from {home_or_away} HTML report')
    if malformed:
        raise ValueError(f'{malformed} shift rows could not be parsed from {home_or_away} HTML report')

    mismatches = _toi_mismatches(shifts_df, [box_team])
    if mismatches:
        raise ValueError(f'HTML shift totals do not match boxscore TOI: {mismatches[:5]}')

    return shifts_df


def _fetch_html_fallback(game, boxscore):
    frames = []
    season = game[cons.season_name_col]
    report_game_id = str(int(game[cons.game_id_col]))[-6:]
    for home_or_away, code in HTML_CODES.items():
        url = f'https://www.nhl.com/scores/htmlreports/{season}/T{code}{report_game_id}.HTM'
        response = http_session.get(url, timeout=REQUEST_TIMEOUT_SECS)
        response.raise_for_status()
        frames.append(_parse_html_shift_rows(
            response, game, home_or_away,
            boxscore['playerByGameStats'][f'{home_or_away}Team']))

    return pd.concat(frames, ignore_index=True)


def _fetch_game(game, retries=4):
    game_id = int(game[cons.game_id_col])
    for attempt in range(retries):
        try:
            boxscore = nhl_api.fetch_boxscore(game_id)
            game = game.copy()
            game[cons.game_date_col] = boxscore['gameDate']
            for home_or_away, team_key in (('home', 'homeTeam'), ('away', 'awayTeam')):
                game[f'{home_or_away}TeamId'] = boxscore[team_key]['id']
                game[f'{home_or_away}TeamAbbrev'] = boxscore[team_key]['abbrev']

            url = 'https://api.nhle.com/stats/rest/en/shiftcharts'
            response = http_session.get(
                url, params={'cayenneExp': f'gameId={game_id}'}, timeout=REQUEST_TIMEOUT_SECS)
            response.raise_for_status()
            data = response.json().get('data', [])
            shifts_df = _parse_json_shifts(data, game)
            if shifts_df.empty:
                print(f'\tNo JSON shifts for game {game_id}; using HTML fallback')
            else:
                box_teams = [boxscore['playerByGameStats'][key] for key in ('homeTeam', 'awayTeam')]
                mismatches = _toi_mismatches(shifts_df, box_teams)
                if not mismatches:
                    return shifts_df
                print(f'\tJSON shifts for game {game_id} do not match boxscore TOI for '
                      f'{len(mismatches)} players; using HTML fallback')

            return _fetch_html_fallback(game, boxscore)
        except Exception as ex:
            print(f'\tError fetching shifts for game {game_id} ({attempt + 1}/{retries}): {ex}')
            if attempt + 1 < retries:
                time.sleep(BACKOFF_BASE_SECS * 2 ** attempt)

    return None


def _save_season(season, frames):
    season_df = pd.concat(frames, ignore_index=True).sort_values(
        by=[cons.game_id_col, 'period', 'startTimeSecs', 'teamId', 'playerId', 'shiftNumber'])
    csvSave(season_df, cons.player_shift_data_folder,
            cons.player_shift_data_filename.format(season=season))


def update_player_shift_data(sched_df=None, seasons=None, dry_run=False):
    '''
    Fetch player shifts for every completed game not already present in the season CSV.

    Returns:
    list: gameIds that could not be fetched after retries.
    '''

    if sched_df is None:
        sched_df = load_sched_df()

    completed_df = sched_df.loc[sched_df[cons.last_period_col].notna()
                                & ~sched_df[cons.game_id_col].isin(cons.player_shift_unavailable_game_ids)]
    if seasons:
        completed_df = completed_df.loc[completed_df[cons.season_name_col].isin(seasons)]

    failed = []
    for season, season_games in completed_df.groupby(cons.season_name_col):
        filename = cons.player_shift_data_filename.format(season=season)
        frames = []
        saved_ids = set()
        path = os.path.join(cons.player_shift_data_folder, filename)
        if os.path.exists(path):
            saved_df = csvLoad(cons.player_shift_data_folder, filename)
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
            if not dry_run and fetched % SAVE_EVERY_N_GAMES == 0:
                _save_season(season, frames)
            time.sleep(REQUEST_DELAY_SECS)

        if not dry_run and fetched:
            _save_season(season, frames)

    if failed:
        print(f'Failed to fetch {len(failed)} games, run again to retry them: {failed}')
    return failed


def main():
    parser = argparse.ArgumentParser(description='Update per-player shift data from NHL shift charts.')
    parser.add_argument('--season', dest='seasons', nargs='+',
                        help='Only update these season names, e.g. 20252026')
    parser.add_argument('--dry-run', action='store_true',
                        help='Fetch shifts without creating or updating CSV files')
    args = parser.parse_args()

    update_player_shift_data(seasons=args.seasons, dry_run=args.dry_run)


if __name__ == '__main__':
    main()
