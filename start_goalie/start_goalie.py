import numpy as np
import pandas as pd
import constants as cons
import nhl_client as nhlc
import start_goalie.start_goalie_feats as sgf
from nhl_client import get_team_goalies


def predict_starting_goalies_simple(sched_df, player_df, season_type, term_out=True):
    '''
    Predicts the starting goalies for each team based on the current season's schedule and player data.

    Parameters:
    sched_df (pd.DataFrame): The DataFrame containing the schedule data.
    player_df (pd.DataFrame): The DataFrame containing player data.
    season_type (int): The type of the season (e.g., regular season, playoffs).
    term_out (bool, optional): Whether to print terminal output (default: True).

    Returns:
    sched_df (pd.DataFrame): The updated schedule DataFrame with predicted starting goalies.
    '''

    # data taken from PuckPedia
    set_starting_goalies = {
        'Anaheim Ducks': 'L. Dostal',
        'Boston Bruins': 'J. Swayman',
        'Buffalo Sabres': 'U. Luukkonen',
        'Calgary Flames': 'D. Wolf',
        'Carolina Hurricanes': 'B. Bussi',
        'Chicago Blackhawks': 'S. Knight',
        'Colorado Avalanche': 'S. Wedgewood',
        'Columbus Blue Jackets': 'J. Greaves',
        'Dallas Stars': 'J. Oettinger',
        'Detroit Red Wings': 'J. Gibson',
        'Edmonton Oilers': 'T. Jarry',
        'Florida Panthers': 'A. Schmid',
        'Los Angeles Kings': 'D. Kuemper',
        'Minnesota Wild': 'J. Wallstedt',
        'Montréal Canadiens': 'J. Dobes',
        'Nashville Predators': 'J. Saros',
        'New Jersey Devils': 'C. Hellebuyck',
        'New York Islanders': 'I. Sorokin',
        'New York Rangers': 'D. Garand',
        'Ottawa Senators': 'J. Johansson',
        'Philadelphia Flyers': 'D. Vladar',
        'Pittsburgh Penguins': 'A. Silovs',
        'San Jose Sharks': 'Y. Askarov',
        'Seattle Kraken': 'J. Daccord',
        'St. Louis Blues': 'J. Hofer',
        'Tampa Bay Lightning': 'A. Vasilevskiy',
        'Toronto Maple Leafs': 'S. Bobrovsky',
        'Utah Mammoth': 'K. Vejmelka',
        'Vancouver Canucks': 'K. Lankinen',
        'Vegas Golden Knights': 'C. Hart',
        'Washington Capitals': 'L. Thompson',
        'Winnipeg Jets': 'S. Skinner',
    }

    # sched_df_cur = sched_df.loc[(sched_df[cons.season_name_col] == sched_df[cons.season_name_col].max()) &
    #                             (sched_df[cons.game_type_col] == season_type)]

    goalies_per_team = {}

    # get the current goalies for every team
    if term_out: print('\nGenerating current goalies per team...')

    # get the starting goalie for each team based on each team's highest valued goalie
    starting_goalies = {}
    for team_name, goalies in goalies_per_team.items():

        top_goalies = [goalie for goalie in goalies if set_starting_goalies[team_name]==goalie['goalie_name']]

        # if the expected starting goalie is found in the list of goalies, use it;
        # otherwise, fall back to the highest rated available goalie
        if top_goalies:
            top_goalie = top_goalies[0]
        else:
            goalies_per_team[team_name] = get_team_goalies(sched_df, player_df=player_df, team_name=team_name)
            top_goalie = max(goalies_per_team[team_name], key=lambda g: g['value'])

        # top_goalie = max(goalies, key=lambda g: g['value'])
        # print(f"{team_name} starting goalie: {top_goalie['goalie_name']} (Value: {top_goalie['value']})")
        starting_goalies[team_name] = top_goalie

    # SIMPLE SOLUTION, MORE INTELLIGENT PREDICTION CAN BE IMPLEMENTED LATER BASED ON ADDITIONAL DATA
    # add the starting goalie as the starter for all future games
    for team_name, top_goalie in starting_goalies.items():
        sched_df.loc[(sched_df[cons.last_period_col].isna()) & (sched_df[cons.home_team_name_col] == team_name), 'home_goalie_id'] = top_goalie['goalie_id']
        sched_df.loc[(sched_df[cons.last_period_col].isna()) & (sched_df[cons.home_team_name_col] == team_name), 'home_goalie_name'] = top_goalie['goalie_name']
        sched_df.loc[(sched_df[cons.last_period_col].isna()) & (sched_df[cons.away_team_name_col] == team_name), 'away_goalie_id'] = top_goalie['goalie_id']
        sched_df.loc[(sched_df[cons.last_period_col].isna()) & (sched_df[cons.away_team_name_col] == team_name), 'away_goalie_name'] = top_goalie['goalie_name']

    return sched_df


def predict_starting_goalies(sched_df):
    '''
    Predicts the starting goalies for each team based on the provided set of starting goalies and player data.

    Parameters:
    sched_df (pd.DataFrame): The DataFrame containing the schedule data.

    Returns:
    sched_df (pd.DataFrame): The updated schedule DataFrame with predicted starting goalies.
    '''

    # if there are any NULL start times, fill them with the timezone converted UTC start time
    if sched_df[cons.starttime_est_col].isna().any():
        sched_df[cons.starttime_est_col] = sched_df[cons.starttime_utc_col].dt.tz_convert(cons.est_tz).dt.tz_localize(None)

    # create base per-game starting goalie df
    base_cols = [cons.game_id_col, cons.season_name_col, cons.game_type_col, cons.venue_col, cons.starttime_est_col]
    home_df = sched_df[base_cols].assign(
        teamName=sched_df[cons.home_team_name_col],
        opp=sched_df[cons.away_team_name_col],
        is_home=1,
        points_for=np.where(sched_df[cons.home_team_score_col] > sched_df[cons.away_team_score_col], 2, np.where(sched_df[cons.last_period_col].isin(['OT', 'SO']), 1, 0)),
        starter_id=sched_df[cons.home_goalie_id_col],
        starter_name=sched_df[cons.home_goalie_name_col],
        toi=sched_df[cons.home_toi_secs_col],
        sa=sched_df[cons.home_tot_shots_against_col],
        saves=sched_df[cons.home_tot_saves_col],
        ga=sched_df[cons.home_tot_goals_against_col],
        decision=sched_df[cons.home_decision_col],
        corsi_for=sched_df[cons.home_shot_og_col]+sched_df[cons.home_shot_miss_col]+sched_df[cons.home_shot_blk_col],
        corsi_against=sched_df[cons.away_shot_og_col]+sched_df[cons.away_shot_miss_col]+sched_df[cons.away_shot_blk_col]
        )
    away_df = sched_df[base_cols].assign(
        teamName=sched_df[cons.away_team_name_col],
        opp=sched_df[cons.home_team_name_col],
        is_home=0,
        points_for=np.where(sched_df[cons.away_team_score_col] > sched_df[cons.home_team_score_col], 2, np.where(sched_df[cons.last_period_col].isin(['OT', 'SO']), 1, 0)),
        starter_id=sched_df[cons.away_goalie_id_col],
        starter_name=sched_df[cons.away_goalie_name_col],
        toi=sched_df[cons.away_toi_secs_col],
        sa=sched_df[cons.away_tot_shots_against_col],
        saves=sched_df[cons.away_tot_saves_col],
        ga=sched_df[cons.away_tot_goals_against_col],
        decision=sched_df[cons.away_decision_col],
        corsi_against=sched_df[cons.home_shot_og_col]+sched_df[cons.home_shot_miss_col]+sched_df[cons.home_shot_blk_col],
        corsi_for=sched_df[cons.away_shot_og_col]+sched_df[cons.away_shot_miss_col]+sched_df[cons.away_shot_blk_col]
    )
    start_goalie_df = pd.concat([home_df, away_df]).sort_values([cons.team_name_col, cons.starttime_est_col]).reset_index(drop=True)

    # get the current rostered goalies for each team
    print('Fetching current rostered goalies...')
    team_goalies_dict = {}
    for team in nhlc.nhl_client.teams.teams():
        goalies = nhlc.nhl_client.teams.team_roster(team_abbr=team['abbr'], season=cons.cur_season_name)['goalies']
        team_goalies_dict[team['abbr']] = [goalie['id'] for goalie in goalies]

    start_goalie_df = sgf.goalie_feats(start_goalie_df)
    start_goalie_df = sgf.team_feats(start_goalie_df)
    start_goalie_df = sgf.opp_feats(start_goalie_df)

    return start_goalie_df


def create_starting_goalie_data(sched_df):
    '''
    Creates a DataFrame containing the starting goalie information for each game.

    Parameters:
    sched_df (pd.DataFrame): The DataFrame containing the schedule data.

    Returns:
    start_goalie_df (pd.DataFrame): The DataFrame containing the starting goalie information for each game.
    '''

    start_goalie_df = pd.DataFrame()

    # for every game in sched_df, create two rows in the start_goalie_df: one for the home team and one for the away team
    for _, game in sched_df.iterrows():
        start_goalie_df = pd.concat([
            start_goalie_df,
            pd.DataFrame([{
                cons.game_id_col: game[cons.game_id_col],
                cons.team_name_col: game[cons.home_team_name_col],
                cons.start_goalie_id_col: game['home_goalie_id'],
                cons.start_goalie_name_col: game['home_goalie_name']
            }])
        ], ignore_index=True)
        start_goalie_df = pd.concat([
            start_goalie_df,
            pd.DataFrame([{
                cons.game_id_col: game[cons.game_id_col],
                cons.team_name_col: game[cons.away_team_name_col],
                cons.start_goalie_id_col: game['away_goalie_id'],
                cons.start_goalie_name_col: game['away_goalie_name']
            }])
        ], ignore_index=True)

    return start_goalie_df.sort_values(by=[cons.game_id_col, cons.team_name_col])