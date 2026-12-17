import os
import ast
import pandas as pd
import constants as cons
from nhlpy import NHLClient
from schedule import load_sched_df
from utils.file_utils import csvLoad, csvSave

nhl_client = NHLClient()


def update_pbp_data():
    '''
    Update the play-by-play data for all seasons by checking for missing games and retrieving their data from the NHL API.

    Returns:
        DataFrame: The updated play-by-play data for all seasons.
    '''

    # load the play-by-play data for all seasons
    pbp_df = load_pbp_data()

    # load the schedule data for all seasons
    sched_df_saved = load_sched_df()

    # check to see if there are any gameIds in the play-by-play data that are not in the schedule data
    pbp_game_ids = set(pbp_df['gameId'].unique())
    sched_game_ids = set(sched_df_saved.loc[sched_df_saved[cons.last_period_col].notna(), 'gameId'].unique())
    missing_game_ids = sched_game_ids - pbp_game_ids

    # get the unique seasons for the missing games
    missing_seasons = set()
    for gameId in missing_game_ids:
        season_name = sched_df_saved.loc[sched_df_saved['gameId'] == gameId, cons.season_name_col].iloc[0]
        missing_seasons.add(season_name)

    if not missing_game_ids:
        print('Play-by-play data is consistent with the schedule data.')
        return

    for gameId in missing_game_ids:
        print(f'Processing game: {gameId}')
        
        # retrieve the play-by-play data for the game
        try:
            pbp_response = nhl_client.game_center.play_by_play(game_id=gameId)
        except Exception as e:
            print(f'Failed to process game {gameId}: {e}')
            raise e

        pbp_df_indiv = pd.DataFrame(pbp_response['plays'])
        pbp_df_indiv['gameId'] = gameId
        pbp_df_indiv['seasonName'] = sched_df_saved.loc[sched_df_saved['gameId'] == gameId, cons.season_name_col].iloc[0]
        pbp_df_indiv[cons.home_team_name_col] = sched_df_saved.loc[sched_df_saved[cons.game_id_col] == gameId, cons.home_team_name_col].values[0]
        pbp_df_indiv[cons.away_team_name_col] = sched_df_saved.loc[sched_df_saved[cons.game_id_col] == gameId, cons.away_team_name_col].values[0]
        pbp_df_indiv['homeTeamId'] = pbp_response['homeTeam']['id']
        pbp_df_indiv['awayTeamId'] = pbp_response['awayTeam']['id']
        pbp_df_indiv['timeRemaining'] = pbp_df_indiv['timeRemaining'].str.split(':').apply(lambda x: int(x[0]) * 60 + int(x[1]))
        pbp_df_indiv['details'] = pbp_df_indiv['details'].fillna('{}')
        pbp_df_indiv.drop(columns=['timeInPeriod'], inplace=True)
        pbp_df_indiv.insert(0, 'gameId', pbp_df_indiv.pop('gameId'))
        pbp_df_indiv.insert(0, 'seasonName', pbp_df_indiv.pop('seasonName'))
        pbp_df_indiv.insert(0, 'gameId', pbp_df_indiv.pop('gameId'))
        pbp_df = pd.concat([pbp_df, pbp_df_indiv], ignore_index=True)

    # create a list of the files to save
    seasons_to_update = list(missing_seasons)

    # save the updated play-by-play data
    pbp_df.sort_values(by=[cons.game_id_col, 'sortOrder'], inplace=True)
    pbp_df.reset_index(drop=True, inplace=True)
    for seasonname in seasons_to_update:
        print(f'\nSaving updated play-by-play data for {seasonname[:4]}-{seasonname[4:]} season to CSV file...')
        csvSave(pbp_df.loc[pbp_df[cons.season_name_col] == seasonname], cons.pbp_data_folder, cons.pbp_data_filename.format(season=seasonname))

    return pbp_df


def load_pbp_data():
    '''
    Load play-by-play data from the source.

    Returns:
        DataFrame: A DataFrame containing the play-by-play data.
    '''

    # a list of schedule files that have already been generated
    season_pbp_list = [file for file in os.listdir(cons.pbp_data_folder) if file.endswith(cons.pbp_data_filename.format(season=''))]

    # initialize empty dataframe to store the saved season schedule data
    pbp_df_saved = pd.DataFrame()

    # loop through each schedule file and concatenate it to the season schedule dataframe
    for filename in season_pbp_list:
        print(f'\tLoading PBP data for season: {filename[:8]}...')
        if pbp_df_saved.empty:
            pbp_df_saved = load_pbp_df(filename[:8])
        else:
            pbp_df_saved = pd.concat([pbp_df_saved, load_pbp_df(filename[:8])], ignore_index=True)

    return pbp_df_saved


def load_pbp_df(season_name):
    '''
    Load play-by-play data for a specific season.

    Parameters:
    season_name (str): The season to load data for.

    Returns:
    DataFrame: A DataFrame containing the play-by-play data for the specified season.
    '''

    pbp_filename = cons.pbp_data_filename.format(season=season_name)
    pbp_df = csvLoad(cons.pbp_data_folder, pbp_filename)
    pbp_df = clean_pbp_df(pbp_df)

    return pbp_df


def clean_pbp_df(data_df):
    '''
    Cleans the play-by-play DataFrame by converting date columns to datetime, sorting, and ensuring correct data types.

    Parameters:
    data_df (pd.DataFrame): The DataFrame containing the play-by-play data.

    Returns:
    data_df (pd.DataFrame): The cleaned play-by-play DataFrame.
    '''

    data_df['situationCode'] = data_df['situationCode'].astype('Int64')
    data_df['periodDescriptor'] = data_df['periodDescriptor'].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)
    data_df['details'] = data_df['details'].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)

    return data_df