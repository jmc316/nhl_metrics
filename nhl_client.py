import time
import json
import requests

import pandas as pd
import constants as cons
import utils.player_feat_utils as pl_ut

from nhlpy import NHLClient

# Create an instance of the NHLClient
nhl_client = NHLClient()

# reuse a single session for connection pooling across all raw HTTP calls
http_session = requests.Session()
REQUEST_TIMEOUT_SECS = 10


def get_sched_data(week, dow, is_historical):
    '''
    Fetches the NHL schedule data for a given week and day of the week.

    Parameters:
    week (datetime): The week for which to fetch the schedule.
    dow (int): The day of the week (0 = Monday, 6 = Sunday).
    is_historical (bool): Whether to fetch historical data or not.

    Returns:
    pd.DataFrame: A DataFrame containing the schedule data for the specified week and day.
    '''

    while True:
        try:
            # fetch the schedule data for this week and day of week from the NHL API
            weekly_sched_raw = pd.DataFrame(nhl_client.schedule.weekly_schedule(date=week.strftime("%Y-%m-%d"))['gameWeek'][dow]['games'])
        except Exception as ex:
            # re-try this week's schedule if there was a timeout error
            print(f'\t\t... {ex} ...')
            time.sleep(cons.api_timeout_wait_time)

            continue

        # if there are no games in this week, skip to the next week
        if weekly_sched_raw.empty:
            return pd.DataFrame()

        # initialize columns that are the same as the raw data
        weekly_sched = weekly_sched_raw[['id', cons.season_col, cons.game_type_col, cons.starttime_utc_col, cons.venue_timezone_col]]

        weekly_sched = weekly_sched.rename(columns={'id': cons.game_id_col, 'season': cons.season_name_col})

        # only include NHL games (gameType 2 = regular season, 3 = playoffs)
        weekly_sched = weekly_sched.loc[weekly_sched[cons.game_type_col].isin([2, 3])]
        weekly_sched_raw = weekly_sched_raw.loc[weekly_sched_raw[cons.game_type_col].isin([2, 3])]

        # if there are no valid NHL games in this week, skip to the next week
        if weekly_sched.empty:
            return pd.DataFrame()

        # create columns that are derived from the raw data
        weekly_sched[cons.venue_col] = [item['default'] for item in weekly_sched_raw['venue']]
        weekly_sched[cons.away_team_name_col] = [item['placeName']['default'] + ' ' + item['commonName']['default'] for item in weekly_sched_raw[cons.away_team_col]]
        weekly_sched[cons.home_team_name_col] = [item['placeName']['default'] + ' ' + item['commonName']['default'] for item in weekly_sched_raw[cons.home_team_col]]

        # if the game has already been played, extract the scores and last period type from the raw data; otherwise, set these columns to None for now and they will be filled in with predictions later
        if cons.game_outcome_col in weekly_sched_raw.columns:
            try:
                weekly_sched[cons.away_team_score_col] = [item['score'] for item in weekly_sched_raw[cons.away_team_col]]
                weekly_sched[cons.home_team_score_col] = [item['score'] for item in weekly_sched_raw[cons.home_team_col]]
                weekly_sched[cons.last_period_col] = [item['lastPeriodType'] for item in weekly_sched_raw[cons.game_outcome_col]]
            except (KeyError, TypeError):
                weekly_sched[cons.away_team_score_col] = None
                weekly_sched[cons.home_team_score_col] = None
                weekly_sched[cons.last_period_col] = None
        else:
            weekly_sched[cons.away_team_score_col] = None
            weekly_sched[cons.home_team_score_col] = None
            weekly_sched[cons.last_period_col] = None

        # if there have been games that have already been played, need to fill in more data
        if is_historical:
            goalie_dfs = []
            team_dfs = []

            # pre-create lineup columns as object dtype so lists can be assigned to individual cells
            weekly_sched['homeTeamLineup'] = None
            weekly_sched['awayTeamLineup'] = None

            for idx, gameId in weekly_sched[cons.game_id_col].items():

                pbp_data = nhl_client.game_center.play_by_play(gameId)

                # get the lineup data
                home_team_roster, away_team_roster = get_game_lineups(gameId, pbp_data=pbp_data)
                weekly_sched.at[idx, 'homeTeamLineup'] = home_team_roster
                weekly_sched.at[idx, 'awayTeamLineup'] = away_team_roster

                # collect the goalie and team stats data for this game to merge in once after the loop
                goalie_data = get_goalie_data(gameId)
                if goalie_data is not None:
                    goalie_dfs.append(goalie_data)
                team_dfs.append(get_team_data(gameId, pbp_data=pbp_data))

            if goalie_dfs:
                weekly_sched = pd.merge(weekly_sched, pd.concat(goalie_dfs, ignore_index=True), how='left', on=cons.game_id_col)
            if team_dfs:
                weekly_sched = pd.merge(weekly_sched, pd.concat(team_dfs, ignore_index=True), how='left', on=cons.game_id_col)

        return weekly_sched


def get_team_goalies(sched_df, player_df, team_name):
    '''
    Retrieves the list of goalies for a given team and season, along with their associated values from the player DataFrame.

    Parameters:
    sched_df (pd.DataFrame): The schedule DataFrame containing game information.
    player_df (pd.DataFrame): The player DataFrame containing player values.
    team_name (str): The name of the team for which to retrieve goalies.

    Returns:
    dict: A dictionary containing goalie IDs as keys and their names and values as nested dictionaries.
    '''

    goalies_list = []
    team_abbv = cons.team_name_addrev_map[team_name]
    cur_season = sched_df[cons.season_name_col].max()

    # get the goalies listed on the team roster
    while True:
        try:
            team_roster_goalies_data = nhl_client.teams.team_roster(team_abbr=team_abbv, season=cur_season)['goalies']
            break
        except Exception as ex:
            # re-try the roster retrieval if there was a timeout error
            print(f'\t\t... {ex} ...')
            time.sleep(cons.api_timeout_wait_time)
            continue
        
    team_roster_goalies = {goalie['id']: f'{goalie['firstName']['default'][0]}. {goalie['lastName']['default']}' for goalie in team_roster_goalies_data}

    # add player value to each goalie on the team roster
    for goalie_id in team_roster_goalies.keys():
        if goalie_id in list(player_df['playerId']):
            value = player_df.loc[(player_df['playerId']==goalie_id), 'value'].values[0]
        else:
            value = pl_ut.DEFAULT_VALUE

        team_roster_goalies[goalie_id] = {
            'goalie_name': team_roster_goalies[goalie_id],
            'value': value
        }

    # sort the goalies by value
    team_roster_goalies = dict(sorted(team_roster_goalies.items(), key=lambda item: item[1]['value'], reverse=True))

    # get the last two goalies to start games for this team in home or away games
    home_starts = sched_df.loc[(sched_df[cons.home_team_name_col] == team_name) & (sched_df['home_starter'])].copy()
    home_starts['goalie_name'] = home_starts['home_goalie_name']
    home_starts['goalie_id'] = home_starts['home_goalie_id']
    away_starts = sched_df.loc[(sched_df[cons.away_team_name_col] == team_name) & (sched_df['away_starter'])].copy()
    away_starts['goalie_name'] = away_starts['away_goalie_name']
    away_starts['goalie_id'] = away_starts['away_goalie_id']
    if cons.starttime_utc_col in home_starts.columns and cons.starttime_utc_col in away_starts.columns:
        team_starts = pd.concat([home_starts, away_starts]).sort_values(by=cons.starttime_utc_col, ascending=False)[['goalie_name', 'goalie_id']].drop_duplicates()
    else:
        team_starts = pd.concat([home_starts, away_starts]).sort_values(by=cons.starttime_est_col, ascending=False)[['goalie_name', 'goalie_id']].drop_duplicates()
    prior_start_goalies = {int(row['goalie_id']): row['goalie_name'] for _, row in team_starts.head(2).iterrows()}

    # loop through the prior starting goalies
    for goalie_id in prior_start_goalies.keys():
        if goalie_id in team_roster_goalies:
            goalies_list.append({'goalie_id': goalie_id,
                                 'goalie_name': team_roster_goalies[goalie_id]['goalie_name'],
                                 'value': team_roster_goalies[goalie_id]['value']
                                 })

    if len(goalies_list) < 2:

        # fill in with the highest value goalies from the team roster
        for goalie_id, goalie_info in team_roster_goalies.items():
            if goalie_id not in [g['goalie_id'] for g in goalies_list]:
                # print(f'\tAdding goalie {team_roster_goalies[goalie_id]["goalie_name"]}')
                goalies_list.append({'goalie_id': goalie_id,
                                     'goalie_name': goalie_info['goalie_name'],
                                     'value': goalie_info['value']
                                     })
            if len(goalies_list) >= 2:
                break

    return goalies_list


def get_team_data(gameId, pbp_data=None):
    '''
    Retrieves team data for a given game, including shots on goal, missed shots, blocked shots, penalties, and power play goals.

    Parameters:
    gameId (str): The ID of the game for which to retrieve team data.
    pbp_data (dict, optional): The play-by-play data for the game. If not provided, it will be fetched from the NHL client.

    Returns:
    dict: A dictionary containing team data for the specified game.
    '''

    if pbp_data is None:
        pbp_data = nhl_client.game_center.play_by_play(gameId)

    team_data = {}
    valid_event_types = ['shot-on-goal', 'missed-shot', 'blocked-shot', 'penalty']

    home_id = pbp_data['homeTeam']['id']
    away_id = pbp_data['awayTeam']['id']

    team_data[gameId] = {
        'home_shot-on-goal': 0,
        'away_shot-on-goal': 0,
        'home_missed-shot': 0,
        'away_missed-shot': 0,
        'home_blocked-shot': 0,
        'away_blocked-shot': 0,
        'home_penalty': 0,
        'away_penalty': 0,
        'home_pp_goal': 0,
        'away_pp_goal': 0,
    }

    # loop through each recorded play in the game and accumulate important stats
    for play in pbp_data['plays']:
        event_type = play.get('typeDescKey')
        event_team = play.get('details', {}).get('eventOwnerTeamId')

        if event_type in valid_event_types:
            if event_team == home_id:
                if event_type == 'shot-on-goal':
                    team_data[gameId]['home_shot-on-goal'] += 1
                elif event_type == 'missed-shot':
                    team_data[gameId]['home_missed-shot'] += 1
                elif event_type == 'blocked-shot':
                    team_data[gameId]['home_blocked-shot'] += 1
                elif event_type == 'penalty':
                    team_data[gameId]['home_penalty'] += 1
            elif event_team == away_id:
                if event_type == 'shot-on-goal':
                    team_data[gameId]['away_shot-on-goal'] += 1
                elif event_type == 'missed-shot':
                    team_data[gameId]['away_missed-shot'] += 1
                elif event_type == 'blocked-shot':
                    team_data[gameId]['away_blocked-shot'] += 1
                elif event_type == 'penalty':
                    team_data[gameId]['away_penalty'] += 1

    # need match summary for power play goals
    match_summary = nhl_client.game_center.match_up(game_id=gameId)

    # loop through the scoring summary and accumulate a count of PP goals
    i = 0
    while i < len(match_summary['summary']['scoring']):
        goals_by_period = match_summary['summary']['scoring'][i]['goals']
        if len(goals_by_period) == 0:
            i += 1
            continue
        for goal_play in goals_by_period:
            if goal_play.get('strength') == 'pp':
                if goal_play.get('isHome') == True:
                    team_data[gameId]['home_pp_goal'] += 1
                else:
                    team_data[gameId]['away_pp_goal'] += 1
        i += 1

    team_data_df = pd.DataFrame(team_data).T.reset_index(names=cons.game_id_col)

    return team_data_df


def get_goalie_data(gameId):
    '''
    Retrieves goalie data for a given game, including time on ice, shots against, saves, goals against, and decisions.

    Parameters:
    gameId (str): The ID of the game for which to retrieve goalie data.

    Returns:
    pd.DataFrame: A DataFrame containing goalie data for the specified game.
    '''

    url = f"https://api-web.nhle.com/v1/gamecenter/{gameId}/boxscore"
    try:
        boxscore_data = http_session.get(url, timeout=REQUEST_TIMEOUT_SECS).json()
    except (requests.exceptions.RequestException, ValueError):
        print(f"Failed to fetch data for game {gameId}. Skipping...")
        return None

    game_row = {
        cons.game_id_col: gameId,
        cons.starttime_est_col: pd.to_datetime(boxscore_data['startTimeUTC']).tz_convert(cons.est_tz).tz_localize(None),
    }

    # Build a single wide row per game with home_/away_ prefixed goalie stats.
    # Starter fields must come from the goalie marked starter=True, while backup fields
    # must come only from a non-starter. Do not let array order overwrite starter stats.
    for team, goalies in (('home', boxscore_data['playerByGameStats']['homeTeam']['goalies']),
                          ('away', boxscore_data['playerByGameStats']['awayTeam']['goalies'])):
        starters = [goalie for goalie in goalies if goalie['starter']]
        backups = [goalie for goalie in goalies if not goalie['starter']]

        if backups:
            backup = backups[0]
            game_row[f'{team}_backup_name'] = backup['name']['default']
            game_row[f'{team}_backup_id'] = backup['playerId']
        else:
            game_row[f'{team}_backup_name'] = None
            game_row[f'{team}_backup_id'] = None

        if not starters:
            continue

        goalie = starters[0]
        game_row[f'{team}_goalie_name'] = goalie['name']['default']
        game_row[f'{team}_goalie_id'] = goalie['playerId']
        game_row[f'{team}_starter'] = goalie['starter']
        game_row[f'{team}_toi_secs'] = int(goalie['toi'].split(':')[0])*60+int(goalie['toi'].split(':')[1])
        game_row[f'{team}_ev_shots_against'] = int(goalie['evenStrengthShotsAgainst'].split('/')[1])
        game_row[f'{team}_ev_saves'] = int(goalie['evenStrengthShotsAgainst'].split('/')[0])
        game_row[f'{team}_ev_goals_against'] = int(goalie['evenStrengthGoalsAgainst'])
        game_row[f'{team}_sh_shots_against'] = int(goalie['shorthandedShotsAgainst'].split('/')[1])
        game_row[f'{team}_sh_saves'] = int(goalie['shorthandedShotsAgainst'].split('/')[0])
        game_row[f'{team}_sh_goals_against'] = int(goalie['shorthandedGoalsAgainst'])
        game_row[f'{team}_pp_shots_against'] = int(goalie['powerPlayShotsAgainst'].split('/')[1])
        game_row[f'{team}_pp_saves'] = int(goalie['powerPlayShotsAgainst'].split('/')[0])
        game_row[f'{team}_pp_goals_against'] = int(goalie['powerPlayGoalsAgainst'])
        game_row[f'{team}_tot_shots_against'] = goalie['shotsAgainst']
        game_row[f'{team}_tot_saves'] = goalie['saves']
        game_row[f'{team}_tot_goals_against'] = goalie['goalsAgainst']
        game_row[f'{team}_decision'] = goalie['decision'] if 'decision' in goalie else None

    return pd.DataFrame([game_row])


def get_game_lineups(gameId, pbp_data=None):
    '''
    Retrieves the lineups for the home and away teams for a given game.

    Parameters:
    gameId (str): The ID of the game for which to retrieve lineups.
    pbp_data (dict, optional): The play-by-play data for the game. If not provided, it will be fetched from the NHL client.

    Returns:
    tuple: A tuple containing two lists - the sorted home team roster and the sorted away team roster.
    '''

    if pbp_data == None:
        pbp_data = nhl_client.game_center.play_by_play(gameId)
                    
    home_team_id = pbp_data['homeTeam']['id']
    away_team_id = pbp_data['awayTeam']['id']

    roster_data = pbp_data['rosterSpots']
    home_team_roster = [player['playerId'] for player in roster_data if player['teamId']==home_team_id]
    away_team_roster = [player['playerId'] for player in roster_data if player['teamId']==away_team_id]

    return sorted(home_team_roster), sorted(away_team_roster)


def get_offseason_lineups(player_df, cur_season, sched_df_cur, term_out=True):
    '''
    Generates the offseason lineups for each team based on the player values from the player DataFrame.

    Parameters:
    player_df (pd.DataFrame): The player DataFrame containing player values.
    cur_season (str): The current season for which to generate lineups.
    sched_df_cur (pd.DataFrame): The schedule DataFrame for the current season.
    term_out (bool, optional): Whether to print progress messages. Defaults to True.

    Returns:
    dict: A dictionary containing the top 12 forwards, 6 defensemen, and 2 goalies for each team.
    '''

    # get the current lineup availability for each team
    team_lineups = {}

    if term_out: print('\nGenerating team lineups from offseason rosters...')
    for team_name in sched_df_cur.loc[sched_df_cur[cons.season_name_col] == cur_season, cons.home_team_name_col].unique():
        team_roster_values = {}
        team_abbv = cons.team_name_addrev_map[team_name]
        while True:
            try:
                team_roster = nhl_client.teams.team_roster(team_abbr=team_abbv, season=cur_season)
                break
            except Exception as ex:
                # re-try the roster retrieval if there was a timeout error
                print(f'\t\t... {ex} ...')
                time.sleep(cons.api_timeout_wait_time)
                continue

        # get the value for each player
        for position in team_roster:
            for player in team_roster[position]:
                player_id = player['id']
                if player_id in player_df['playerId'].values:
                    value = player_df.loc[player_df['playerId']==player_id, 'value'].iloc[0]
                else:
                    value = pl_ut.DEFAULT_VALUE
                team_roster_values.setdefault(position, {})[player_id] = value

        # get the top 12 forwards, 6 defensemen, and 2 goalies from the roster
        team_lineups[team_name] = {
            'forwards': sorted(team_roster_values.get('forwards', {}).items(), key=lambda x: x[1], reverse=True)[:12],
            'defensemen': sorted(team_roster_values.get('defensemen', {}).items(), key=lambda x: x[1], reverse=True)[:6],
            'goalies': sorted(team_roster_values.get('goalies', {}).items(), key=lambda x: x[1], reverse=True)[:2],
        }

    return team_lineups


def fill_future_lineup(sched_df, player_df, season_type, term_out=True):
    '''
    Fills in the future lineup data for each game in the schedule DataFrame based on the current best roster or previous lineups.

    Parameters:
    sched_df (pd.DataFrame): The schedule DataFrame containing game information.
    player_df (pd.DataFrame): The player DataFrame containing player values.
    season_type (int): The type of season (e.g., regular season, playoffs).
    term_out (bool, optional): Whether to print progress messages. Defaults to True.

    Returns:
    pd.DataFrame: The updated schedule DataFrame with future lineups filled in.
    '''

    # the dataframe for the current season
    sched_df_cur = sched_df.loc[(sched_df[cons.season_name_col] == sched_df[cons.season_name_col].max())]
    cur_season = sched_df_cur[cons.season_name_col].max()

    # if there have been no games played yet this season, construct lineups based off of offseason rosters
    if (sched_df_cur.loc[sched_df_cur[cons.last_period_col].notna()].empty) and season_type==2:

        team_lineups = get_offseason_lineups(player_df, cur_season, sched_df_cur, term_out=term_out)

        # fill in the future lineup data based on the current best roster
        for idx, row in sched_df.loc[sched_df[cons.season_name_col] == cur_season].iterrows():
            home_team_name = row[cons.home_team_name_col]
            away_team_name = row[cons.away_team_name_col]
            sched_df.at[idx, cons.home_lineup_col] = str([player_id for player_id, _ in team_lineups.get(home_team_name, {}).get('forwards', []) +
                                                                 team_lineups.get(home_team_name, {}).get('defensemen', []) +
                                                                 team_lineups.get(home_team_name, {}).get('goalies', [])])
            sched_df.at[idx, cons.away_lineup_col] = str([player_id for player_id, _ in team_lineups.get(away_team_name, {}).get('forwards', []) +
                                                                 team_lineups.get(away_team_name, {}).get('defensemen', []) +
                                                                 team_lineups.get(away_team_name, {}).get('goalies', [])])

    # if games have been played this season, construct lineups based on previous lineups
    else:
        # get the last available lineup for each team from the previous games
        last_lineups = {}

        for idx, row in sched_df_cur.iterrows():
            home_team_name = row[cons.home_team_name_col]
            away_team_name = row[cons.away_team_name_col]
            if (home_team_name not in last_lineups) or isinstance(row[cons.home_lineup_col], str):
                if isinstance(row[cons.home_lineup_col], str) and row[cons.home_lineup_col].strip().startswith('['):
                    last_lineups[home_team_name] = json.loads(row[cons.home_lineup_col])
                else:
                    last_lineups[home_team_name] = []
            if (away_team_name not in last_lineups) or isinstance(row[cons.away_lineup_col], str):
                if isinstance(row[cons.away_lineup_col], str) and row[cons.away_lineup_col].strip().startswith('['):
                    last_lineups[away_team_name] = json.loads(row[cons.away_lineup_col])
                else:
                    last_lineups[away_team_name] = []

        # if some teams haven't played yet, get offseason lineups for them
        if [team for team in last_lineups if last_lineups[team]==[]]:
            team_lineups = get_offseason_lineups(player_df, cur_season, sched_df_cur, term_out=term_out)
            for team in last_lineups:
                if last_lineups[team] == []:
                    last_lineups[team] = [player_id for player_id, _ in team_lineups.get(team, {}).get('forwards', []) +
                                             team_lineups.get(team, {}).get('defensemen', []) +
                                             team_lineups.get(team, {}).get('goalies', [])]

        # fill in the future lineup data based on the last available lineups
        for idx, row in sched_df.loc[(sched_df[cons.season_name_col] == cur_season) & (sched_df[cons.home_lineup_col].isna() | sched_df[cons.away_lineup_col].isna())].iterrows():
            home_team_name = row[cons.home_team_name_col]
            away_team_name = row[cons.away_team_name_col]
            sched_df.at[idx, cons.home_lineup_col] = str(last_lineups.get(home_team_name, []))
            sched_df.at[idx, cons.away_lineup_col] = str(last_lineups.get(away_team_name, []))

    return sched_df


def get_nhl_team_standings():
    '''
    Retrieves the current NHL team standings.

    Returns:
    pd.DataFrame: A DataFrame containing the current NHL team standings.
    '''

    print('Fetching live NHL team standings...')
    while True:
        try:
            # Fetch the standings
            data_df = pd.DataFrame(nhl_client.standings.league_standings()['standings'])
        except Exception as ex:
            # re-try this week's schedule if there was a timeout error
            print(f'\t\t... {ex} ...')
            time.sleep(cons.api_timeout_wait_time)

        finally:
            return data_df