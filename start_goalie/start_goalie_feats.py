import pandas as pd
import constants as cons


def add_features(start_goalie_df, team_goalies):
    '''
    Adds features to the starting goalie DataFrame based on the current rostered goalies.

    Parameters:
    start_goalie_df (pd.DataFrame): The DataFrame containing the starting goalie information for each game.
    team_goalies (pd.DataFrame): The DataFrame containing the current rostered goalies for each team.

    Returns:
    start_goalie_df (pd.DataFrame): The updated starting goalie DataFrame with added features.
    '''

    # add days_since_last_start and games_since_last_start features
    start_goalie_df['days_since_last_start'] = 14
    start_goalie_df['games_since_last_start'] = 14
    for team in start_goalie_df[cons.team_name_col].unique():
        team_df = start_goalie_df[start_goalie_df[cons.team_name_col] == team]
        last_start = {}
        for idx, row in team_df.iterrows():
            goalie_id = row['starter_id']
            if goalie_id in last_start:
                start_goalie_df.at[idx, 'days_since_last_start'] = (row[cons.starttime_est_col] - last_start[goalie_id]).days + 1
                start_goalie_df.at[idx, 'games_since_last_start'] = len(team_df.loc[(team_df[cons.starttime_est_col] > last_start[goalie_id]) & (team_df[cons.starttime_est_col] < row[cons.starttime_est_col])])
            last_start[goalie_id] = row[cons.starttime_est_col]
    start_goalie_df.loc[start_goalie_df['days_since_last_start'] > 14, 'days_since_last_start'] = 14
    start_goalie_df.loc[start_goalie_df['games_since_last_start'] > 14, 'games_since_last_start'] = 14

    # add is_started_prev_game feature
    start_goalie_df['is_started_prev_game'] = 0
    start_goalie_df.loc[start_goalie_df['games_since_last_start'] == 0, 'is_started_prev_game'] = 1

    # add start share over 5/10/20 game windows
    for window in [5, 10, 20]:
        col_name = f'start_share_last_{window}_games'
        start_goalie_df[col_name] = 0.0
        for team in start_goalie_df[cons.team_name_col].unique():
            team_df = start_goalie_df[start_goalie_df[cons.team_name_col] == team]
            for idx, row in team_df.iterrows():
                goalie_id = row['starter_id']
                past_games = team_df.loc[team_df[cons.starttime_est_col] < row[cons.starttime_est_col]].tail(window)
                if not past_games.empty:
                    start_goalie_df.at[idx, col_name] = (past_games['starter_id'] == goalie_id).sum() / len(past_games)

    # add starts in the last x days for 7/14 day windows
    for window in [7, 14]:
        col_name = f'starts_last_{window}_days'
        start_goalie_df[col_name] = 0
        for team in start_goalie_df[cons.team_name_col].unique():
            team_df = start_goalie_df[start_goalie_df[cons.team_name_col] == team]
            for idx, row in team_df.iterrows():
                goalie_id = row['starter_id']
                past_games = team_df.loc[(team_df[cons.starttime_est_col] < row[cons.starttime_est_col]) & (team_df[cons.starttime_est_col] >= row[cons.starttime_est_col] - pd.Timedelta(days=window))]
                if not past_games.empty:
                    start_goalie_df.at[idx, col_name] = (past_games['starter_id'] == goalie_id).sum()

    # add previous start's GAA and Save%
    start_goalie_df['prev_start_gaa'] = None
    start_goalie_df['prev_start_save_pct'] = None
    for team in start_goalie_df[cons.team_name_col].unique():
        team_df = start_goalie_df[start_goalie_df[cons.team_name_col] == team]
        last_start_stats = {}
        for idx, row in team_df.iterrows():
            goalie_id = row['starter_id']
            if goalie_id in last_start_stats:
                start_goalie_df.at[idx, 'prev_start_gaa'] = last_start_stats[goalie_id]['gaa']
                start_goalie_df.at[idx, 'prev_start_save_pct'] = last_start_stats[goalie_id]['save_pct']
            if not pd.isna(row['ga']) and not pd.isna(row['saves']) and not pd.isna(row['toi']) and not pd.isna(row['sa']):
                if row['sa'] > 0:
                    last_start_stats[goalie_id] = {'gaa': row['ga'] / (row['toi'] / 3600), 'save_pct': row['saves'] / row['sa']}
                else:
                    last_start_stats[goalie_id] = {'gaa': row['ga'] / (row['toi'] / 3600), 'save_pct': 1.0}

    # add feature for if the goalie was pulled in their previous start
    start_goalie_df['prev_start_pulled'] = 0
    for team in start_goalie_df[cons.team_name_col].unique():
        team_df = start_goalie_df[start_goalie_df[cons.team_name_col] == team]
        last_start_pulled = {}
        for idx, row in team_df.iterrows():
            goalie_id = row['starter_id']
            if goalie_id in last_start_pulled:
                start_goalie_df.at[idx, 'prev_start_pulled'] = last_start_pulled[goalie_id]
            if not pd.isna(row['toi']):
                last_start_pulled[goalie_id] = 1 if row['toi'] < 3300 else 0

    return start_goalie_df