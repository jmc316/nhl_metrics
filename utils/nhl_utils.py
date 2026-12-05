import numpy as np
import pandas as pd
import constants as cons
import nhl_client as nhlc

from tabulate import tabulate
from datetime import datetime as dt
from utils.file_utils import csvSave
from comp_vision.nhl_final_standings import main as nhl_final_standings_main


def nhl_team_standings(season_name, today_dt=dt.now().date().strftime(cons.date_format_yyyy_mm_dd), data_df=None):
    '''
    Retrieves and processes NHL team standings for a given season.

    Parameters:
    season_name (str): The name of the season to retrieve standings for.
    today_dt (str): The current date in the format specified by cons.date_format_yyyy_mm_dd.
    data_df (pd.DataFrame, optional): Preloaded data frame containing team standings. If None, data will be fetched from the NHL client.

    Returns:
    None
    '''

    if data_df is None:
        data_df = nhlc.get_nhl_team_standings()
        data_df.loc[data_df[cons.wildcard_sequence_col]<3, cons.playoff_seed_col] = 'wc_' + data_df.loc[
            data_df[cons.wildcard_sequence_col]<3, cons.wildcard_sequence_col].astype(str)
        data_df.loc[data_df[cons.wildcard_sequence_col]==0, cons.playoff_seed_col] = 'div_' + data_df.loc[
            data_df[cons.wildcard_sequence_col]==0, cons.division_sequence_col].astype(str)
        data_df.loc[data_df[cons.wildcard_sequence_col]>=3, cons.playoff_seed_col] = cons.missed_val

        data_df.rename(columns={'points': cons.total_points_col}, inplace=True)
        data_df[cons.team_name_col] = data_df[cons.team_name_col]

        # rename the team name column to be the default team name column for consistency across dataframes
        data_df[cons.team_name_col] = pd.Series([teamname['default'] for teamname in data_df[cons.team_name_col]])

    data_df[cons.wildcard_seed_col] = None
    data_df.loc[data_df[cons.playoff_seed_col].str[:3] == 'div', cons.wildcard_seed_col] = 0
    data_df.loc[data_df[cons.playoff_seed_col].str[:2] == 'wc', cons.wildcard_seed_col] = data_df.loc[
        data_df[cons.playoff_seed_col].str[:2] == 'wc', cons.playoff_seed_col].str[-1:].astype(int)
    data_df.loc[data_df[cons.playoff_seed_col] == cons.missed_val, cons.wildcard_seed_col] = 3
        
    # eastern conference playoff seeding
    east_conf_spots = _sort_conference_wildcard_spots(data_df.loc[data_df[cons.conference_name_col] == 'Eastern'])
    print_wildcard_standings(east_conf_spots, 'Eastern')

    # western conference playoff seeding
    west_conf_spots = _sort_conference_wildcard_spots(data_df.loc[data_df[cons.conference_name_col] == 'Western'])
    print_wildcard_standings(west_conf_spots, 'Western')

    # generate the NHL final standings png image
    nhl_final_standings_main(today_dt, season_name, False)

    print()


def _sort_conference_wildcard_spots(conf_df):
    '''
    Sorts the wildcard spots within a conference based on playoff seed and points.

    Parameters:
    conf_df (pd.DataFrame): Data frame containing team standings for a specific conference.

    Returns:
    pd.DataFrame: Sorted data frame with wildcard spots ordered appropriately.
    '''

    sort_df = conf_df.copy()
    playoff_seed_str = sort_df[cons.playoff_seed_col].fillna(cons.missed_val).astype(str).str.lower()

    seed_group = '_seed_group'
    div_sort = '_division_sort'
    points_sort = '_points_sort'

    # Group ordering: division seeds first, wildcard seeds second, then missed teams.
    sort_df[seed_group] = np.where(
        playoff_seed_str.str.startswith('div'),
        0,
        np.where(playoff_seed_str.str.startswith('wc'), 1, 2)
    )

    # Division name should only influence ordering inside division seed rows.
    sort_df[div_sort] = np.where(
        sort_df[seed_group] == 0,
        sort_df[cons.division_name_col],
        ''
    )
    sort_df[points_sort] = pd.to_numeric(sort_df[cons.total_points_col], errors='coerce').fillna(-np.inf)

    sort_df.sort_values(
        by=[seed_group, div_sort, points_sort],
        ascending=[True, True, False],
        inplace=True
    )
    sort_df.drop(columns=[seed_group, div_sort, points_sort], inplace=True)

    return sort_df


def print_wildcard_standings(data_df, conference_name):
    '''
    Prints the wildcard standings for a given conference.

    Parameters:
    data_df (pd.DataFrame): Data frame containing team standings for the conference.
    conference_name (str): Name of the conference (e.g., 'Eastern' or 'Western').

    Returns:
    None
    '''

    print(f'\n--- {conference_name} Conference Wild Card ---')
    for _, team in data_df.iterrows():
        space = ''.join([ ' ' for _ in range(1, 23 - len(team[cons.team_name_col]))])
        if team[cons.playoff_seed_col] == cons.div_3_val:
            print(team[cons.playoff_seed_col][-1:], team[cons.team_name_col], space, team[cons.total_points_col])
            print('----------------------------')
        elif team[cons.playoff_seed_col] == cons.wc_2_val:
            print(team[cons.playoff_seed_col][-1:], team[cons.team_name_col], space, team[cons.total_points_col])
            print('----------------------------')
        elif team[cons.playoff_seed_col] != cons.missed_val:
            print(team[cons.playoff_seed_col][-1:], team[cons.team_name_col], space, team[cons.total_points_col])
        else:
            print('-', team[cons.team_name_col], space, team[cons.total_points_col])

    
def assign_game_points(season_results, to_csv=False):
    '''
    Assigns game points to each team based on predicted scores and last period type.

    Parameters:
    season_results (pd.DataFrame): Data frame containing season game results.
    to_csv (bool, optional): Whether to save the results to a CSV file. Defaults to False.

    Returns:
    pd.DataFrame: Updated data frame with assigned game points.
    '''

    print('Assigning game points...')

    # de-fragment the frame (it typically arrives with many previously inserted columns)
    season_results = season_results.copy()

    # assign points to each team based on the predicted scores and last period type
    # (2 points for a win in regulation, 1 point for an OT/SO loss, 0 points for a regulation loss)
    season_results[cons.home_team_points_col] = np.where(
        season_results[cons.home_win_prob_col] > season_results[cons.away_win_prob_col], 2, np.where(
            season_results[cons.last_period_col].isin(['OT', 'SO']), 1, np.where(
                season_results[cons.home_win_prob_col] < season_results[cons.away_win_prob_col], 0, 0)))
    season_results[cons.away_team_points_col] = np.where(
        season_results[cons.away_win_prob_col] > season_results[cons.home_win_prob_col], 2, np.where(
            season_results[cons.last_period_col].isin(['OT', 'SO']), 1, np.where(
                season_results[cons.away_win_prob_col] < season_results[cons.home_win_prob_col], 0, 0)))

    return season_results


def home_away_accumulation(home_df, away_df, stat_col, keep_segregated_cols=False, debug=False):
    '''
    Accumulates home and away statistics for each team and optionally keeps segregated columns.

    Parameters:
    home_df (pd.DataFrame): Data frame containing home team statistics.
    away_df (pd.DataFrame): Data frame containing away team statistics.
    stat_col (str): The column name of the statistic to accumulate.
    keep_segregated_cols (bool, optional): Whether to keep the original home and away columns. Defaults to False.
    debug (bool, optional): Whether to print debug information. Defaults to False.

    Returns:
    pd.DataFrame: Data frame with accumulated statistics for each team.
    '''

    # fill in missing teams in the homeTeam dataframe with a single set-difference + concat instead of a per-team membership scan
    missing_home_teams = [team for team in cons.team_info.keys() if team not in set(home_df[cons.home_team_name_col])]
    if missing_home_teams:
        if debug: print(f'\t... Adding {missing_home_teams} to homeTeam{stat_col} dataframe with 0 {stat_col} ...')
        home_df = pd.concat([home_df, pd.DataFrame({cons.home_team_name_col: missing_home_teams, f'homeTeam{stat_col}': 0})], ignore_index=True)

    # fill in missing teams in the awayTeam dataframe with a single set-difference + concat instead of a per-team membership scan
    missing_away_teams = [team for team in cons.team_info.keys() if team not in set(away_df[cons.away_team_name_col])]
    if missing_away_teams:
        if debug: print(f'\t... Adding {missing_away_teams} to awayTeam{stat_col} dataframe with 0 {stat_col} ...')
        away_df = pd.concat([away_df, pd.DataFrame({cons.away_team_name_col: missing_away_teams, f'awayTeam{stat_col}': 0})], ignore_index=True)

    # merge the home and away dataframes on the team name column, then sum the home and away stats to get the total stat for each team
    merged_df = pd.merge(home_df, away_df, left_on=cons.home_team_name_col, right_on=cons.away_team_name_col)
    merged_df[f'total{stat_col}'] = merged_df[f'homeTeam{stat_col}'] + merged_df[f'awayTeam{stat_col}']
    if not keep_segregated_cols:
        merged_df.drop(columns=[f'homeTeam{stat_col}', f'awayTeam{stat_col}'], inplace=True)
    else:
        merged_df.rename(columns={f'homeTeam{stat_col}': f'totalHome{stat_col}',
                                  f'awayTeam{stat_col}': f'totalAway{stat_col}'}, inplace=True)
    merged_df.drop(columns=[cons.away_team_name_col], inplace=True)
    merged_df.rename(columns={cons.home_team_name_col: cons.team_name_col}, inplace=True)
    merged_df.sort_values(by=f'total{stat_col}', ascending=False, inplace=True)
    merged_df.reset_index(drop=True, inplace=True)

    return merged_df


def generate_final_standings(season_results, today_dt, to_csv=False):
    '''
    Generates the final standings for the current NHL season based on season results.

    Parameters:
    season_results (pd.DataFrame): Data frame containing season game results.
    today_dt (str): The current date in the format specified by cons.date_format_yyyy_mm_dd.
    to_csv (bool, optional): Whether to save the final standings to a CSV file. Defaults to False.

    Returns:
    pd.DataFrame: Data frame containing the final standings for each team.
    '''

    print('Generating final standings...')
    
    # filter the final schedule on the current season
    current_season = str(int(max(season_results[cons.season_name_col].str[4:]))-1) + max(season_results[cons.season_name_col].str[4:])
    season_results = season_results.loc[season_results[cons.season_name_col] == current_season]

    # calculate games played for each team
    home_games = season_results.groupby(cons.home_team_name_col)[cons.home_team_name_col].count().reset_index(name=cons.home_team_games_col)
    away_games = season_results.groupby(cons.away_team_name_col)[cons.away_team_name_col].count().reset_index(name=cons.away_team_games_col)
    games_played_df = home_away_accumulation(home_games, away_games, 'Games')

    # calculate total points for each team
    home_points = season_results.groupby(cons.home_team_name_col)[cons.home_team_points_col].sum().reset_index()
    away_points = season_results.groupby(cons.away_team_name_col)[cons.away_team_points_col].sum().reset_index()
    points_df = home_away_accumulation(home_points, away_points, 'Points')

    # calculate total wins for each team
    home_wins = season_results.loc[season_results[cons.home_team_win_col] == 1].groupby(
        cons.home_team_name_col).size().reset_index(name=cons.home_team_wins_col)
    away_wins = season_results.loc[season_results[cons.home_team_win_col] == 0].groupby(
        cons.away_team_name_col).size().reset_index(name=cons.away_team_wins_col)
    wins_df = home_away_accumulation(home_wins, away_wins, 'Wins', keep_segregated_cols=True)

    # calculate total losses for each team
    home_losses = season_results.loc[(~season_results[cons.last_period_col].isin(['OT', 'SO'])) &
                                     (season_results[cons.home_team_win_col] == 0)].groupby(
                                         cons.home_team_name_col).size().reset_index(name=cons.home_team_losses_col)
    away_losses = season_results.loc[(~season_results[cons.last_period_col].isin(['OT', 'SO'])) &
                                     (season_results[cons.home_team_win_col] == 1)].groupby(
                                         cons.away_team_name_col).size().reset_index(name=cons.away_team_losses_col)
    losses_df = home_away_accumulation(home_losses, away_losses, 'Losses', keep_segregated_cols=True)

    # calculate total OT/SO losses for each team 
    home_otls = season_results.loc[(season_results[cons.last_period_col].isin(['OT', 'SO'])) &
                                   (season_results[cons.home_team_win_col] == 0)].groupby(
                                       cons.home_team_name_col).size().reset_index(name=cons.home_team_otls_col)
    away_otls = season_results.loc[(season_results[cons.last_period_col].isin(['OT', 'SO'])) &
                                   (season_results[cons.home_team_win_col] == 1)].groupby(
                                       cons.away_team_name_col).size().reset_index(name=cons.away_team_otls_col)
    otls_df = home_away_accumulation(home_otls, away_otls, 'OTLs', keep_segregated_cols=True)

    # calculate total regulation wins for each team (used for tiebreakers in the standings)
    home_reg_wins = season_results.loc[(~season_results[cons.last_period_col].isin(['OT', 'SO'])) &
                                       (season_results[cons.home_team_win_col] == 1)].groupby(
                                           cons.home_team_name_col).size().reset_index(name=cons.home_team_reg_wins_col)
    away_reg_wins = season_results.loc[(~season_results[cons.last_period_col].isin(['OT', 'SO'])) &
                                       (season_results[cons.home_team_win_col] == 0)].groupby(
                                           cons.away_team_name_col).size().reset_index(name=cons.away_team_reg_wins_col)
    reg_wins_df = home_away_accumulation(home_reg_wins, away_reg_wins, 'RegWins')

    # calculate total regulation/OT wins for each team (used for tiebreakers in the standings)
    home_reg_ot_wins = season_results.loc[(season_results[cons.last_period_col]!='SO') &
                                          (season_results[cons.home_team_win_col] == 1)].groupby(
                                              cons.home_team_name_col).size().reset_index(name=cons.home_team_reg_ot_wins_col)
    away_reg_ot_wins = season_results.loc[(season_results[cons.last_period_col]!='SO') &
                                          (season_results[cons.home_team_win_col] == 0)].groupby(
                                              cons.away_team_name_col).size().reset_index(name=cons.away_team_reg_ot_wins_col)
    reg_ot_wins_df = home_away_accumulation(home_reg_ot_wins, away_reg_ot_wins, 'RegOTWins')

    # calculate total Goals For and Goals Against for each team (used for tiebreakers in the standings)
    home_goals_for = season_results.groupby(
        cons.home_team_name_col)[cons.home_team_score_col].sum().reset_index(name=cons.home_team_goals_for_col)
    away_goals_for = season_results.groupby(
        cons.away_team_name_col)[cons.away_team_score_col].sum().reset_index(name=cons.away_team_goals_for_col)
    goals_for_df = home_away_accumulation(home_goals_for, away_goals_for, 'GoalsFor')
    home_goals_against = season_results.groupby(
        cons.home_team_name_col)[cons.away_team_score_col].sum().reset_index(name=cons.home_team_goals_against_col)
    away_goals_against = season_results.groupby(
        cons.away_team_name_col)[cons.home_team_score_col].sum().reset_index(name=cons.away_team_goals_against_col)
    goals_against_df = home_away_accumulation(home_goals_against, away_goals_against, 'GoalsAgainst')

    # merge the points, wins, losses, and OT losses dataframes together to create the final standings dataframe
    final_standings = pd.merge(points_df, wins_df, on=cons.team_name_col)
    final_standings = pd.merge(final_standings, losses_df, on=cons.team_name_col)
    final_standings = pd.merge(final_standings, otls_df, on=cons.team_name_col)
    final_standings = pd.merge(final_standings, reg_wins_df, on=cons.team_name_col)
    final_standings = pd.merge(final_standings, reg_ot_wins_df, on=cons.team_name_col)
    final_standings = pd.merge(final_standings, goals_for_df, on=cons.team_name_col)
    final_standings = pd.merge(final_standings, goals_against_df, on=cons.team_name_col)
    final_standings = pd.merge(final_standings, games_played_df, on=cons.team_name_col)

    # free memory by deleting the intermediate dataframes that are no longer needed
    del points_df, wins_df, losses_df, otls_df, reg_wins_df, reg_ot_wins_df, goals_for_df, goals_against_df, games_played_df

    # calculate functional columns
    final_standings[cons.goal_diff_col] = final_standings[cons.total_goals_for_col] - final_standings[cons.total_goals_against_col]
    final_standings[cons.points_percentage_col] = final_standings[cons.total_points_col] / (final_standings[cons.total_games_col] * 2)

    # load individual team info to merge with final standings for wildcard setup
    # team_info_df = team_info()
    team_info_df = pd.DataFrame(cons.team_info).transpose().reset_index().rename(columns={'index': cons.team_name_col, 'division': cons.division_name_col, 'conference': cons.conference_name_col})
    final_standings = pd.merge(final_standings, team_info_df[[cons.team_name_col, cons.division_name_col, cons.conference_name_col]], on=cons.team_name_col)

    # fake tiebreaker for when everything is equal, take the higher alphabetized team
    final_standings[cons.fake_tiebreaker_col] = final_standings[cons.team_name_col]
    if cons.fake_tiebreaker_col not in cons.tiebreaker_cols:
        cons.tiebreaker_cols.append(cons.fake_tiebreaker_col)
    if cons.fake_tiebreaker_col not in cons.final_standings_col_order:
        cons.final_standings_col_order.append(cons.fake_tiebreaker_col)

    # assign divisionSeed, conferenceSeed based on total points and tiebreakers within each division, conference
    final_standings.sort_values(by=[cons.division_name_col] + cons.tiebreaker_cols, ascending=[True] + [False]*len(cons.tiebreaker_cols), inplace=True)
    final_standings[cons.division_seed_col] = [val%8+1 for val in list(final_standings.reset_index(drop=True).reset_index().index)]
    final_standings.sort_values(by=[cons.conference_name_col] + cons.tiebreaker_cols, ascending=[True] + [False]*len(cons.tiebreaker_cols), inplace=True)
    final_standings[cons.conference_seed_col] = [val%16+1 for val in list(final_standings.reset_index(drop=True).reset_index().index)]
    final_standings.sort_values(by=cons.tiebreaker_cols, ascending=[False]*len(cons.tiebreaker_cols), inplace=True)

    # calculate playoff seed by including the top three teams from every division and then the top two remaining teams from each conference
    # division playoff spots are labelled as 'div_x', where x=[1, 2, 3] represents the division seed
    final_standings[cons.playoff_seed_col] = np.where(final_standings[cons.division_seed_col] <= 3, 'div_' + final_standings[cons.division_seed_col].astype(str), cons.missed_val)
    
    # wildcard playoff spots are labelled as 'wc_x', where x=[1, 2] represents the wildcard seed; non-playoff teams are labelled as 'Missed'
    missed_mask = final_standings[cons.playoff_seed_col] == cons.missed_val
    missed_df = final_standings.loc[missed_mask].copy()
    missed_df.sort_values(
        by=[cons.conference_name_col] + cons.tiebreaker_cols + [cons.team_name_col],
        ascending=[True] + [False] * len(cons.tiebreaker_cols) + [True],
        inplace=True
    )
    missed_df['wildcard_rank'] = missed_df.groupby(cons.conference_name_col).cumcount() + 1
    missed_df[cons.playoff_seed_col] = np.where(
        missed_df['wildcard_rank'] <= 2,
        'wc_' + missed_df['wildcard_rank'].astype(str),
        cons.missed_val
    )
    final_standings.loc[missed_df.index, cons.playoff_seed_col] = missed_df[cons.playoff_seed_col]

    # reorder the columns and sort the final standings by the tiebreaker columns in descending order
    final_standings = final_standings[cons.final_standings_col_order]
    final_standings.sort_values(by=cons.tiebreaker_cols, ascending=[False]*len(cons.tiebreaker_cols), inplace=True)

    # save the updated season schedule with predictions to a new CSV file
    if to_csv:
        print('Saving final standings to CSV...')
        csvSave(final_standings, cons.season_pred_folder.format(date=today_dt), cons.final_standings_filename.format(date=today_dt))

    return final_standings


def playoff_probabilities_printer(count_df):
    '''
    Prints the playoff probabilities for each team based on the count data frame.

    Parameters:
    count_df (pd.DataFrame): Data frame containing playoff spot counts and probabilities for each team.

    Returns:
    None
    '''

    percent_cols = [cons.team_name_col, f'{cons.div_1_val}_%', f'{cons.div_2_val}_%', f'{cons.div_3_val}_%', f'{cons.wc_1_val}_%', f'{cons.wc_2_val}_%', f'{cons.missed_val}_%', f'{cons.playoff_per_col}']

    count_df = count_df.sort_values(by=[cons.playoff_per_col, f'{cons.div_1_val}_%', f'{cons.div_2_val}_%', f'{cons.div_3_val}_%', f'{cons.wc_1_val}_%', f'{cons.wc_2_val}_%'], ascending=False).reset_index(drop=True)[percent_cols]
    print('\nPlayoff Spot Probabilities:')

    print(tabulate(count_df, headers='keys', tablefmt='grid'))