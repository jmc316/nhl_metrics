import os

import pandas as pd
import constants as cons
import rapm.features as talent

from utils.file_utils import csvLoad, csvSave
from features.feat_team import team_features_update
from features.feat_player import player_features_update
from features.feat_goalie import goalie_features_update
from features.feat_schedule import sched_features_update
from schedule import load_sched_df, prepare_sched_df_features
from start_goalie.start_goalie import load_start_goalie_predictions, merge_predicted_starters


def feature_data_update(sched_feat_df, team_feat_df, player_feat_df, goalie_feat_df, save_feat_data):
    '''
    Merge the schedule, team, player, and goalie feature dataframes into one dataframe.
    
    Parameters:
    sched_feat_df (pd.DataFrame): Schedule feature dataframe.
    team_feat_df (pd.DataFrame): Team feature dataframe.
    player_feat_df (pd.DataFrame): Player feature dataframe.
    goalie_feat_df (pd.DataFrame): Goalie feature dataframe.
    save_feat_data (bool): Whether to save the merged feature dataframe per season.

    Returns:
    pd.DataFrame: Merged feature dataframe.
    '''
    
    # merge all feature dataframes into a single dataframe
    merge_cols = [cons.game_id_col, cons.season_name_col, cons.game_type_col, cons.starttime_est_col,
                  cons.venue_timezone_col, cons.venue_col, cons.home_team_name_col, cons.away_team_name_col,
                  cons.home_team_score_col, cons.away_team_score_col, cons.last_period_col, cons.home_team_win_col,
                  cons.home_win_prob_col, cons.away_win_prob_col]
    sched_df = sched_feat_df.merge(team_feat_df, how='left', on=merge_cols)
    sched_df = sched_df.merge(player_feat_df, how='left', on=merge_cols)
    sched_df = sched_df.merge(goalie_feat_df, how='left', on=merge_cols)

    if save_feat_data:
        sched_df = sched_df.sort_values(by=[cons.game_id_col, cons.starttime_est_col, cons.home_team_name_col])
        _save_season_features(sched_df, cons.season_feature_sets_folder, cons.feat_data_filename)

    return sched_df


def _save_season_features(data_df, folder, filename):
    for season, season_df in data_df.groupby(cons.season_name_col, sort=False):
        csvSave(season_df, folder, filename.format(season=season))


def clean_feature_df(data_df):
    '''
    Normalize dtypes and sort order of a loaded feature dataframe.

    Parameters:
    data_df (pd.DataFrame): Input feature dataframe to clean.

    Returns:
    pd.DataFrame: Cleaned and sorted feature dataframe.
    '''

    data_df[cons.starttime_est_col] = pd.to_datetime(data_df[cons.starttime_est_col], format='mixed')

    data_df = data_df.sort_values(by=[cons.game_id_col, cons.starttime_est_col, cons.home_team_name_col])
    data_df = data_df.reset_index(drop=True)

    for col in data_df.columns:
        if pd.api.types.is_integer_dtype(data_df[col]):
            data_df[col] = data_df[col].astype(int)

    return data_df


def feature_data_load():
    '''
    Load and concatenate all previously saved per-season feature files into one dataframe.

    Returns:
    pd.DataFrame: Concatenated feature dataframe.
    '''
    
    # the list of feature files that have already been generated
    season_sched_list = [file for file in os.listdir(cons.season_feature_sets_folder) if file.endswith(cons.feat_data_filename.format(season='$').split('$')[1])]

    # initialize empty dataframe to store the feature data
    feat_df = pd.DataFrame()

    # loop through each feature file and concatenate it to the feature data dataframe;
    # if there are no feature files, throw an error
    if not season_sched_list:
        raise FileNotFoundError(f"No feature files found in {cons.season_feature_sets_folder}")
    for filename in season_sched_list:
        temp_df = csvLoad(cons.season_feature_sets_folder, filename)
        feat_df = pd.concat([feat_df, temp_df], ignore_index=True)

    feat_df = clean_feature_df(feat_df)

    return feat_df


def update_game_features():
    '''Save game-outcome features using the stored schedule and seasonal goalie predictions.'''
    sched_df = prepare_sched_df_features(load_sched_df())
    scored_goalies = load_start_goalie_predictions()
    feat_update(merge_predicted_starters(sched_df, scored_goalies), save_feat_data=True, verbose=True)


def feat_update(data_df=None, term_out=True, save_feat_data=False, verbose=False, player_value_formula=None):
    '''
    Rebuild schedule, team, player, and goalie features and merge them into one feature dataframe.

    Parameters:
    data_df (pd.DataFrame, optional): Input data frame containing game data. Defaults to an empty DataFrame.
    term_out (bool, optional): Whether to print terminal output. Defaults to True.
    save_feat_data (bool, optional): Whether to save the merged feature dataframe per season. Defaults to False.
    verbose (bool, optional): Whether to print verbose output. Defaults to False.
    player_value_formula (str, optional): Formula to compute player value. Defaults to None.

    Returns:
    pd.DataFrame: Merged feature dataframe with all features updated.
    '''

    if term_out: print('Updating skl feature data...')

    sched_feat_df, _ = sched_features_update(data_df, verbose)
    team_feat_df, _ = team_features_update(data_df, verbose)
    player_feat_df, _ = player_features_update(data_df, verbose, player_value_formula=player_value_formula)
    goalie_feat_df, _ = goalie_features_update(data_df, verbose)

    # RAPM, finishing and goalie talent need the lineups and starting goalies together
    games_df = data_df
    if games_df is None or games_df.empty:
        games_df = merge_predicted_starters(prepare_sched_df_features(load_sched_df()),
                                            load_start_goalie_predictions())
    player_feat_df[talent.FEATURE_COLS] = talent.game_features(games_df).to_numpy()

    # The individual builders only save their own files when they load the schedule themselves.
    if save_feat_data and data_df is not None and not data_df.empty:
        for feature_set, folder, filename in (
            (sched_feat_df, cons.sched_features_folder, cons.sched_features_filename),
            (team_feat_df, cons.team_features_folder, cons.team_features_filename),
            (player_feat_df, cons.player_features_folder, cons.player_features_filename),
            (goalie_feat_df, cons.goalie_features_folder, cons.goalie_features_filename),
        ):
            _save_season_features(feature_set, folder, filename)

    feature_df = feature_data_update(sched_feat_df, team_feat_df, player_feat_df, goalie_feat_df, save_feat_data)

    if term_out: print('skl feature data updated.\n')

    feature_df = feature_df.sort_values(by=cons.starttime_est_col)

    return feature_df
