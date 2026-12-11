import numpy as np
import pandas as pd
import constants as cons
import nhl_client as nhlc
import start_goalie.start_goalie_feats as sgf
import start_goalie.start_goalie_sim as sgs
import start_goalie.start_goalie_xgb as sgx
from nhl_client import get_team_goalies
from utils.file_utils import csvSave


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


def build_start_goalie_df(sched_df):
    '''
    Builds the candidate goalie DataFrame (one row per candidate goalie per team-game) with all model features.

    Parameters:
    sched_df (pd.DataFrame): The DataFrame containing the schedule data, including the backup goalie columns.

    Returns:
    start_goalie_df (pd.DataFrame): The candidate rows with the features, labeled 1/0 for played games and NaN for unplayed games.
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
        corsi_against=sched_df[cons.away_shot_og_col]+sched_df[cons.away_shot_miss_col]+sched_df[cons.away_shot_blk_col],
        backup_name=sched_df[cons.home_backup_name_col],
        backup_id=sched_df[cons.home_backup_id_col],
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
        corsi_for=sched_df[cons.away_shot_og_col]+sched_df[cons.away_shot_miss_col]+sched_df[cons.away_shot_blk_col],
        backup_name=sched_df[cons.away_backup_name_col],
        backup_id=sched_df[cons.away_backup_id_col]
    )
    start_goalie_df = pd.concat([home_df, away_df]).sort_values([cons.team_name_col, cons.starttime_est_col]).reset_index(drop=True)

    # get the current rostered goalies for each team
    print('Fetching current rostered goalies...')
    team_goalies_dict = {}
    for team in nhlc.nhl_client.teams.teams():
        goalies = nhlc.nhl_client.teams.team_roster(team_abbr=team['abbr'], season=cons.cur_season_name)['goalies']
        team_goalies_dict[team['name']] = [goalie['id'] for goalie in goalies]

    start_goalie_df = sgf.add_possible_starters(start_goalie_df, team_goalies_dict)

    # add all features for the XGB model
    start_goalie_df = sgf.goalie_feats(start_goalie_df)
    start_goalie_df = sgf.pool_feats(start_goalie_df)
    start_goalie_df = sgf.team_feats(start_goalie_df)
    start_goalie_df = sgf.opp_feats(start_goalie_df)

    return start_goalie_df


def train_start_goalie_model(sched_df):
    '''
    Trains the starting goalie model on all completed games and registers it in MLflow, promoting it to champion if it passes the sanity check.

    Parameters:
    sched_df (pd.DataFrame): The DataFrame containing the schedule data, including the backup goalie columns.

    Returns:
    BaggedSoftmaxModel: The trained model.
    '''

    return sgx.model_train(build_start_goalie_df(sched_df), save_model=True)


def predict_starting_goalies(sched_df, today_dt, train_model=True):
    '''
    Predicts the starting goalies for each team based on the provided set of starting goalies and player data.

    Parameters:
    sched_df (pd.DataFrame): The DataFrame containing the schedule data.
    today_dt (datetime): The current date used for saving predictions.
    train_model (bool, optional): Whether to train a new model (default: True). If False, the champion model is loaded from MLflow and only predicts.

    Returns:
    sched_df (pd.DataFrame): The updated schedule DataFrame with predicted starting goalies.
    '''

    # projected playoff games have no game id, but the candidate rows and the simulation are keyed on it,
    # so give them temporary unique ids that are removed again before returning
    orig_game_ids = sched_df[cons.game_id_col].copy()
    no_game_id = orig_game_ids.isna().to_numpy()
    if no_game_id.any():
        sched_df = sched_df.copy()
        temp_ids = orig_game_ids.max() + 1 + np.arange(no_game_id.sum())
        sched_df[cons.game_id_col] = orig_game_ids.to_numpy(dtype='float64')
        sched_df.loc[no_game_id, cons.game_id_col] = temp_ids
        sched_df[cons.game_id_col] = sched_df[cons.game_id_col].astype('int64')

    start_goalie_df = build_start_goalie_df(sched_df)

    # train the model and add start probabilities to the DataFrame; in the playoffs, only predict with the champion model
    model = sgx.model_train(start_goalie_df, save_model=False) if train_model else sgx.load_champion_model()
    # roll the schedule forward so features of later games build on simulated starters; must run before the label is filled
    print('Simulating the remaining schedule...')
    future_probs = sgs.simulate_future_probs(start_goalie_df, model)
    start_goalie_df = sgx.add_start_probabilities(start_goalie_df, model, future_probs=future_probs)
    csvSave(start_goalie_df, cons.season_pred_folder.format(date=today_dt), cons.goalie_start_filename.format(date=today_dt))

    sched_df = merge_predicted_starters(sched_df, start_goalie_df)
    sched_df[cons.game_id_col] = orig_game_ids.to_numpy()

    return sched_df


def merge_predicted_starters(sched_df, start_goalie_df):
    '''
    Fills the home and away goalies of every unplayed game with each team's most probable starter.

    Parameters:
    sched_df (pd.DataFrame): The DataFrame containing the schedule data.
    start_goalie_df (pd.DataFrame): Candidate goalie rows with the cons.start_goalie_prob_col probability.

    Returns:
    sched_df (pd.DataFrame): The schedule with predicted goalie id and name filled in for unplayed games.
    '''

    future_ids = sched_df.loc[sched_df[cons.last_period_col].isna(), cons.game_id_col]
    future_df = start_goalie_df[start_goalie_df[cons.game_id_col].isin(future_ids)]
    top_df = future_df.loc[future_df.groupby([cons.game_id_col, cons.team_name_col])[cons.start_goalie_prob_col].idxmax()]

    for is_home, id_col, name_col in [(1, cons.home_goalie_id_col, cons.home_goalie_name_col),
                                      (0, cons.away_goalie_id_col, cons.away_goalie_name_col)]:
        picks = top_df.loc[top_df['is_home'] == is_home, [cons.game_id_col, 'starter_id', 'starter_name']] \
            .set_index(cons.game_id_col)
        is_future = sched_df[cons.game_id_col].isin(picks.index)
        game_ids = sched_df.loc[is_future, cons.game_id_col]
        sched_df.loc[is_future, id_col] = game_ids.map(picks['starter_id']).to_numpy()
        sched_df.loc[is_future, name_col] = game_ids.map(picks['starter_name']).to_numpy()

    return sched_df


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