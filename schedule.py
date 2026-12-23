import os

import numpy as np
import pandas as pd
import constants as cons
import nhl_client as nhlc
import utils.player_feat_utils as pl_ut

from zoneinfo import ZoneInfo
from datetime import datetime as dt
from utils.file_utils import csvLoad, csvSave


def sched_update():
    '''
    Updates the NHL season schedule with actual game results by checking for missing data and fetching it from the API.

    Returns:
    pd.DataFrame: The updated schedule, before model predictions.
    '''

    ################################################
    ### 1. LOAD THE SAVED SCHEDULE DATA WITH ACTUALS
    ################################################
    print('\nLoading saved season schedule data...')

    sched_df_saved = load_sched_df()

    # the day after the last played game in the schedule dataframe; this is the first day that needs to be updated with actual results
    sched_last_act_dttm = max(sched_df_saved.loc[sched_df_saved[cons.last_period_col].notna(), cons.starttime_utc_col]).astimezone(ZoneInfo(cons.est_tz)) + pd.Timedelta(days=1)
    sched_last_act_dt = sched_last_act_dttm.date()

    # keep saved future games so games beyond the API refresh window are not dropped
    sched_df_saved_future = sched_df_saved.loc[sched_df_saved[cons.starttime_utc_col].dt.tz_convert(cons.est_tz) > sched_last_act_dttm]
    sched_df_act = sched_df_saved.loc[sched_df_saved[cons.starttime_utc_col].dt.tz_convert(cons.est_tz) <= sched_last_act_dttm]
    del sched_df_saved

    print('... Finished loading saved season schedule data')

    ########################################
    ### 2. CHECK FOR UPDATES TO ACTUALS DATA
    ########################################
    print('\nChecking for updates to actual game results...')

    # today's date in EST timezone
    today_dt = dt.now().date()

    # initialize empty dataframe to store any missing schedule data that needs to be updated with actual results
    sched_df_missing = pd.DataFrame()

    # if the date of the first unplayed game is in the past, the schedule dataframe is missing some data
    if today_dt > sched_last_act_dt:
        print('\tSchedule data actuals update required...')

        # the last possible day of the season, no need to check games beyond this date
        if today_dt.month > int(cons.season_enddt.split('-')[0]):
            cur_season_enddt = pd.to_datetime(f'{cons.season_enddt}-{str(today_dt.year+1)}')
        else:
            cur_season_enddt = pd.to_datetime(f'{cons.season_enddt}-{str(today_dt.year)}')

        update_range = pd.date_range(start=sched_last_act_dt, end=min(cur_season_enddt, pd.Timestamp(today_dt) - pd.Timedelta(days=1)), freq='D')

        # remove any dates in the range that are in the offseason
        cur_offseason_start = pd.to_datetime(f'{cons.season_enddt}-{str(today_dt.year)}')
        cur_offseason_end = pd.to_datetime(f'{cons.season_stdt}-{str(today_dt.year)}')
        update_range = update_range[(update_range < cur_offseason_start) | (update_range > cur_offseason_end)]

        # add schedule actuals data one date at a time
        for game_date in update_range:
            print(f'\t\t... {game_date.strftime("%Y-%m-%d")} ...')
            new_data = nhlc.get_sched_data(game_date, 0, True)

            # if there were no games on this date, check the next date
            if new_data.empty:
                continue

            # if the games on this date have not yet been played, there are no more games to check for actuals, so break out of the loop
            if new_data.loc[new_data[cons.last_period_col].notna()].empty:
                break

            # there were games on this date found with completed final scores, so add them to the missing schedule dataframe
            sched_df_missing = pd.concat([sched_df_missing, new_data], ignore_index=True)

        if sched_df_missing.empty:
            print('\tNo missing actuals data found\n')
        else:
            # clean the missing schedule dataframe
            sched_df_missing = clean_schedule_df(sched_df_missing)

    # real_last_act_dt is the last date of a completed game
    if not sched_df_missing.empty:
        real_last_act_dt = max(sched_df_missing[cons.starttime_utc_col]).astimezone(ZoneInfo(cons.est_tz)).date()
    else:
        real_last_act_dt = sched_last_act_dt

    # remove the "missing" games from the actuals dataframe
    sched_df_act = sched_df_act.loc[sched_df_act[cons.last_period_col].notna()]

    print('...Finished checking for updates to actual game results')

    ####################################################
    ### 3. UPDATE FUTURE GAMES IN THE SCHEDULE DATAFRAME
    ####################################################
    print('\nUpdating future schedule data...')
    sched_df_future = pd.DataFrame()

    # find the last day of the current nhl season
    real_season_name = cons.cur_season_name # the name corresponding to the latest season schedule released by the NHL
    real_last_sched_dt = pd.to_datetime(f'{real_season_name[4:]}-{cons.season_enddt}', format=cons.date_format_yyyy_mm_dd).date()

    # get the last Sunday before the real_last_sched_dt
    last_sunday = real_last_act_dt - pd.Timedelta(days=real_last_act_dt.weekday() + 1)

    future_refresh_end_dt = min(
        real_last_sched_dt,
        today_dt + pd.Timedelta(weeks=cons.schedule_future_update_weeks),
    )

    # Only refresh near-term games; the saved schedule retains games farther out.
    for week in pd.date_range(start=last_sunday, end=future_refresh_end_dt, freq='W'):

        # if the week is in the offseason, skip to the next week
        cur_year_offseason_begin_dt = pd.to_datetime(f'{week.year}-{cons.season_enddt}', format=cons.date_format_yyyy_mm_dd) + pd.Timedelta(days=1)
        cur_year_offseason_end_dt = pd.to_datetime(f'{week.year}-{cons.season_stdt}', format=cons.date_format_yyyy_mm_dd) - pd.Timedelta(days=1)
        if week >= cur_year_offseason_begin_dt and week <= cur_year_offseason_end_dt:
            continue

        print(f'\t... {week.strftime("%Y-%m-%d")} ...')
        for dow in range(0, 7):
            sched_df_future = pd.concat([sched_df_future, nhlc.get_sched_data(week, dow, False)], ignore_index=True)

    if sched_df_future.empty:
        sched_df_future_refresh = sched_df_future
        saved_future_dates = sched_df_saved_future[cons.starttime_utc_col].dt.tz_convert(cons.est_tz).dt.date
        sched_df_future = sched_df_saved_future.loc[saved_future_dates > future_refresh_end_dt]
    else:
        sched_df_future = clean_schedule_df(sched_df_future)
        future_refresh_dates = sched_df_future[cons.starttime_utc_col].dt.tz_convert(cons.est_tz).dt.date
        sched_df_future_refresh = sched_df_future.loc[future_refresh_dates <= future_refresh_end_dt].copy()

        saved_future_dates = sched_df_saved_future[cons.starttime_utc_col].dt.tz_convert(cons.est_tz).dt.date
        sched_df_future = pd.concat([
            sched_df_future_refresh,
            sched_df_saved_future.loc[saved_future_dates > future_refresh_end_dt],
        ], ignore_index=True)

    # get rid of any future games that are already covered in the missing schedule dataframe
    if not sched_df_missing.empty:
        sched_df_future = sched_df_future.loc[sched_df_future[cons.starttime_utc_col]>max(sched_df_missing[cons.starttime_utc_col])]
    else:
        sched_df_future = sched_df_future.loc[sched_df_future[cons.starttime_utc_col]>max(sched_df_act[cons.starttime_utc_col])]

    sched_df = pd.concat([sched_df_act, sched_df_missing, sched_df_future], ignore_index=True)

    # front fill missing schedule data for future games
    sched_df = fill_fut_sched_data(sched_df, season_type=2)

    sched_df = sched_df.sort_values(by=cons.starttime_utc_col)
    sched_df = sched_df.reset_index(drop=True)

    print('\nFinished updating future schedule data')

    ##############################################
    ### 4. SAVE ALL UPDATED SCHEDULES TO CSV FILES
    ##############################################

    # create a list of the files to save
    seasons_to_update = []
    if not sched_df_missing.empty:
        seasons_to_update.extend(list(sched_df_missing[cons.season_name_col].unique()))
    if not sched_df_future_refresh.empty:
        seasons_to_update.extend(list(sched_df_future_refresh[cons.season_name_col].unique()))
    seasons_to_update = list(set(seasons_to_update))  # remove duplicates

    sched_df = sched_df.sort_values(by=[cons.game_id_col, cons.starttime_utc_col, cons.home_team_name_col])
    sched_df = sched_df.reset_index(drop=True)
    for seasonname in seasons_to_update:
        print(f'\nSaving updated schedule data for {seasonname[:4]}-{seasonname[4:]} season to CSV file...')
        csvSave(sched_df.loc[sched_df[cons.season_name_col] == seasonname], cons.season_sched_folder, cons.season_sched_filename.format(season=seasonname))

    return sched_df


def fill_fut_sched_data(sched_df, season_type, term_out=True):
    '''
    Fills in future lineups for the given season type.

    Parameters:
    sched_df (pd.DataFrame): The DataFrame containing the schedule data.
    season_type (int): The type of the season (e.g., regular season, playoffs).
    term_out (bool, optional): Whether to print terminal output (default: True).

    Returns:
    sched_df (pd.DataFrame): The updated schedule DataFrame with future data filled in.
    '''

    player_df = pl_ut.load_player_df()
    player_df = pl_ut.compute_player_value(player_df)
    player_df = player_df.sort_values(by=['playerId', cons.season_name_col], ascending=[False, False])

    # front fill lineup data based on current lineup availability
    return nhlc.fill_future_lineup(sched_df, player_df=player_df, season_type=season_type, term_out=term_out)


def load_sched_df_features(feat_set_label=None):
    '''
    Loads the schedule DataFrame and prepares the feature DataFrame for model training or prediction.

    Parameters:
    feat_set_label (str, optional): The label indicating which feature set to include ('team' or 'goalie').

    Returns:
    feature_df (pd.DataFrame): The DataFrame containing the features for the specified feature set.
    '''

    feature_df = prepare_sched_df_features(load_sched_df())

    # re-order the columns
    col_order = [cons.game_id_col, cons.season_name_col, cons.game_type_col, cons.starttime_est_col,
                 cons.venue_timezone_col, cons.venue_col, cons.home_team_name_col, cons.away_team_name_col,
                 cons.home_team_score_col, cons.away_team_score_col, cons.last_period_col,
                 cons.home_team_win_col, cons.home_win_prob_col, cons.away_win_prob_col]

    if feat_set_label == 'team':
        col_order.extend([cons.home_shot_og_col, cons.away_shot_og_col, cons.home_shot_miss_col,
                         cons.away_shot_miss_col, cons.home_shot_blk_col, cons.away_shot_blk_col,
                         cons.home_penalty_col, cons.away_penalty_col, cons.home_pp_goal_col,
                         cons.away_pp_goal_col])
    if feat_set_label == 'goalie':
        col_order.extend([cons.home_goalie_name_col, cons.home_goalie_id_col, cons.home_starter_col, cons.home_toi_secs_col,
                          cons.home_ev_shots_against_col, cons.home_ev_saves_col, cons.home_ev_goals_against_col,
                          cons.home_sh_shots_against_col, cons.home_sh_saves_col, cons.home_sh_goals_against_col,
                          cons.home_pp_shots_against_col, cons.home_pp_saves_col, cons.home_pp_goals_against_col,
                          cons.home_tot_shots_against_col, cons.home_tot_saves_col, cons.home_tot_goals_against_col,
                          cons.home_decision_col,
                          cons.away_goalie_name_col, cons.away_goalie_id_col, cons.away_starter_col,
                          cons.away_toi_secs_col, cons.away_ev_shots_against_col, cons.away_ev_saves_col,
                          cons.away_ev_goals_against_col, cons.away_sh_shots_against_col, cons.away_sh_saves_col,
                          cons.away_sh_goals_against_col, cons.away_pp_shots_against_col, cons.away_pp_saves_col,
                          cons.away_pp_goals_against_col, cons.away_tot_shots_against_col, cons.away_tot_saves_col,
                          cons.away_tot_goals_against_col, cons.away_decision_col,
                          cons.home_backup_name_col, cons.home_backup_id_col,
                          cons.away_backup_name_col, cons.away_backup_id_col])
    if feat_set_label == 'player':
        col_order.extend([cons.home_lineup_col, cons.away_lineup_col])
    
    feature_df = feature_df[col_order]

    return feature_df


def prepare_sched_df_features(sched_df):
    '''Add local start times and outcome columns while retaining the inputs for all feature builders.'''
    feature_df = sched_df.copy()
    feature_df[cons.starttime_est_col] = feature_df[cons.starttime_utc_col].dt.tz_convert(cons.est_tz).dt.tz_localize(None)
    feature_df[cons.home_team_win_col] = np.where(feature_df[cons.home_team_score_col].isna(), np.nan,
        np.where(feature_df[cons.home_team_score_col] > feature_df[cons.away_team_score_col], 1.0, 0.0))
    feature_df[cons.home_win_prob_col] = feature_df[cons.home_team_win_col]
    feature_df[cons.away_win_prob_col] = np.where(feature_df[cons.home_team_score_col].isna(), np.nan,
        np.where(feature_df[cons.home_team_score_col] < feature_df[cons.away_team_score_col], 1.0, 0.0))
    return feature_df.drop(columns=[cons.starttime_utc_col])


def load_sched_df():
    '''
    Loads all available season schedule CSV files and concatenates them into a single DataFrame.

    Returns:
    sched_df_saved (pd.DataFrame): The DataFrame containing the combined season schedule data.
    '''

    # a list of schedule files that have already been generated
    season_sched_list = [file for file in os.listdir(cons.season_sched_folder) if file.endswith(cons.season_sched_filename.format(season=''))]

    # initialize empty dataframe to store the saved season schedule data
    sched_df_saved = pd.DataFrame()

    # loop through each schedule file and concatenate it to the season schedule dataframe
    for filename in season_sched_list:
        if sched_df_saved.empty:
            sched_df_saved = load_season_df(filename[:8])
        else:
            sched_df_saved = pd.concat([sched_df_saved, load_season_df(filename[:8])], ignore_index=True)

    sched_df_saved = clean_schedule_df(sched_df_saved)

    return sched_df_saved


def load_season_df(season_name):
    '''
    Loads the season schedule DataFrame for the given season from CSV and cleans it.

    Parameters:
    season_name (str): The name of the season in 'YYYYYYYY' format (e.g., '20232024').

    Returns:
    season_df (pd.DataFrame): The cleaned season schedule DataFrame for the specified season.
    '''

    season_filename = cons.season_sched_filename.format(season=season_name)
    season_df = csvLoad(cons.season_sched_folder, season_filename)
    season_df = clean_schedule_df(season_df)

    return season_df


def clean_schedule_df(data_df):
    '''
    Cleans the schedule DataFrame by converting date columns to datetime, sorting, and ensuring correct data types.

    Parameters:
    data_df (pd.DataFrame): The DataFrame containing the schedule data.

    Returns:
    data_df (pd.DataFrame): The cleaned schedule DataFrame.
    '''

    data_df[cons.starttime_utc_col] = pd.to_datetime(data_df[cons.starttime_utc_col], format='ISO8601')
    data_df[cons.season_name_col] = data_df[cons.season_name_col].astype(str)

    data_df = data_df.sort_values(by=[cons.game_id_col, cons.starttime_utc_col, cons.home_team_name_col])
    data_df = data_df.reset_index(drop=True)

    for col in data_df.columns:
        if pd.api.types.is_integer_dtype(data_df[col]):
            data_df[col] = data_df[col].astype(int)

    return data_df
