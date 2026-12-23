import datetime
import matplotlib

import pandas as pd
import constants as cons
import matplotlib.pyplot as plt

from datetime import datetime as dt
from schedule import clean_schedule_df
from analyze import prediction_analysis
from utils.file_utils import csvLoad, csvSave

# avoid garbage collection
matplotlib.use('Agg')


def picks_home(odds_data):
    '''
    Returns a boolean Series that is True where the model picks the home team (higher win probability). Ties go to the
    side with the higher American odds.
    '''

    home_prob, away_prob = odds_data[cons.home_win_prob_col], odds_data[cons.away_win_prob_col]
    return (home_prob > away_prob) | ((home_prob == away_prob) & (odds_data[cons.home_odds_col] >= odds_data[cons.away_odds_col]))


def add_kelly_columns(odds_data):
    '''
    Adds net odds, expected value, and full/half/quarter Kelly stake fractions to a data frame of predictions with
    American odds. Only the side the model picks (higher win probability) is considered, and a stake fraction is
    only set when that side has positive expected value.

    Parameters:
    odds_data (pd.DataFrame): Predictions with home/away American odds and home/away win probabilities.

    Returns:
    pd.DataFrame: The same data frame with the added columns.
    '''

    odds_data.loc[odds_data[cons.home_odds_col] > 0, cons.home_net_odds_col] = odds_data[cons.home_odds_col] / 100
    odds_data.loc[odds_data[cons.home_odds_col] < 0, cons.home_net_odds_col] = 100 / abs(odds_data[cons.home_odds_col])
    odds_data.loc[odds_data[cons.away_odds_col] > 0, cons.away_net_odds_col] = odds_data[cons.away_odds_col] / 100
    odds_data.loc[odds_data[cons.away_odds_col] < 0, cons.away_net_odds_col] = 100 / abs(odds_data[cons.away_odds_col])
    pick_home = picks_home(odds_data)
    odds_data.loc[pick_home, cons.expected_value_col] = odds_data[cons.home_win_prob_col] * odds_data[cons.home_net_odds_col] - odds_data[cons.away_win_prob_col]
    odds_data.loc[~pick_home, cons.expected_value_col] = odds_data[cons.away_win_prob_col] * odds_data[cons.away_net_odds_col] - odds_data[cons.home_win_prob_col]

    kelly_full_col = cons.kelly_per_col.format(size='full')
    kelly_hlf_col = cons.kelly_per_col.format(size='hlf')
    kelly_qtr_col = cons.kelly_per_col.format(size='qtr')
    odds_data.loc[pick_home & (odds_data[cons.expected_value_col] > 0), kelly_full_col] = odds_data[cons.expected_value_col] / odds_data[cons.home_net_odds_col]
    odds_data.loc[~pick_home & (odds_data[cons.expected_value_col] > 0), kelly_full_col] = odds_data[cons.expected_value_col] / odds_data[cons.away_net_odds_col]
    odds_data[kelly_qtr_col] = odds_data[kelly_full_col] / 4
    odds_data[kelly_hlf_col] = odds_data[kelly_full_col] / 2

    return odds_data


def daily_bankrolls(odds_data, kelly_col, bankroll_init):
    '''
    Compounds a bankroll day by day, staking the Kelly fraction of the bankroll at the start of each day on each game.

    Parameters:
    odds_data (pd.DataFrame): Games with a game date, the stake multiplier, and the Kelly stake fraction column.
    kelly_col (str): The Kelly stake fraction column to use.
    bankroll_init (float): The starting bankroll.

    Returns:
    tuple: (dict mapping each game date to the bankroll at the start of that date, final bankroll)
    '''

    bankroll = bankroll_init
    bankroll_by_date = {}
    for game_date in sorted(odds_data[cons.game_date_col].unique()):
        bankroll_by_date[game_date] = bankroll
        day_mask = odds_data[cons.game_date_col] == game_date
        day_stakes = bankroll * odds_data.loc[day_mask, kelly_col].fillna(0)
        bankroll += (day_stakes * odds_data.loc[day_mask, cons.stake_multiplier_col]).sum()

    return bankroll_by_date, bankroll


def daily_probability(today_dt, date_since, season, display_graphic=True):
    '''
    Computes Kelly and flat one-unit betting returns for predicted games between date_since and today_dt.

    Parameters:
    today_dt (str): The current date in 'YYYY-MM-DD' format.
    date_since (str): The start date for the analysis in 'YYYY-MM-DD' format.
    season (str): The season identifier.
    display_graphic (bool, optional): Whether to draw and save the cumulative bankroll growth graph (default: True).

    Returns:
    tuple: The ending half- and quarter-Kelly bankrolls, or None if predictions are unavailable.
    '''

    # load the schedule data with game results
    season_actual_df = csvLoad(cons.season_sched_folder, cons.season_sched_filename.format(season=season))
    season_actual_df = clean_schedule_df(season_actual_df)
    season_actual_df[cons.starttime_est_col] = season_actual_df[cons.starttime_utc_col].dt.tz_convert(cons.est_tz).dt.tz_localize(None)

    # load a dataframe with all predictions in this date range
    pred_df = prediction_analysis(season_actual_df, date_since, today_dt)

    if pred_df.empty:
        print('Prediction analysis not available - invalid date range\n')
        return

    # load dataframe containing all odds data
    odds_data = csvLoad(cons.util_data_folder, cons.sched_odds_filename)

    # merge the predictions into the odds data
    merge_cols = [cons.game_id_col, cons.home_team_name_col, cons.away_team_name_col]
    odds_data = pd.merge(pred_df, odds_data[merge_cols+[cons.home_odds_col, cons.away_odds_col]], on=merge_cols, how='left')

    if odds_data[cons.home_odds_col].isnull().any() or odds_data[cons.away_odds_col].isnull().any():
        missing_games = odds_data[cons.home_odds_col].isnull().sum() + odds_data[cons.away_odds_col].isnull().sum()
        print(f"*** WARNING: Missing odds data for {missing_games} entries! ***")

    # add implied probability based off odds
    odds_data.loc[odds_data[cons.home_odds_col] > 0, cons.home_implied_prob_col] = (100 / (odds_data[cons.home_odds_col]+100)) * 100
    odds_data.loc[odds_data[cons.away_odds_col] > 0, cons.away_implied_prob_col] = (100 / (odds_data[cons.away_odds_col]+100)) * 100
    odds_data.loc[odds_data[cons.home_odds_col] < 0, cons.home_implied_prob_col] = (abs(odds_data[cons.home_odds_col]) / (abs(odds_data[cons.home_odds_col])+100)) * 100
    odds_data.loc[odds_data[cons.away_odds_col] < 0, cons.away_implied_prob_col] = (abs(odds_data[cons.away_odds_col]) / (abs(odds_data[cons.away_odds_col])+100)) * 100

    # create value column and Kelly stake fractions
    odds_data = add_kelly_columns(odds_data)

    pick_home = picks_home(odds_data)
    home_won = odds_data[cons.home_team_score_col] > odds_data[cons.away_team_score_col]
    away_won = odds_data[cons.home_team_score_col] < odds_data[cons.away_team_score_col]
    pick_won = (pick_home & home_won) | (~pick_home & away_won)
    pick_odds = odds_data[cons.home_odds_col].where(pick_home, odds_data[cons.away_odds_col])
    pick_net_odds = odds_data[cons.home_net_odds_col].where(pick_home, odds_data[cons.away_net_odds_col])
    odds_data[cons.winner_odds_col] = pick_odds.where(pick_won, 0)

    # kelly_full_col = cons.kelly_per_col.format(size='full')
    kelly_hlf_col = cons.kelly_per_col.format(size='hlf')
    kelly_qtr_col = cons.kelly_per_col.format(size='qtr')

    # implement betting strategy here: track a compounding bankroll, wagering kellyStake_full% of the
    # bankroll on each game, where a day's bankroll reflects the prior day's wins/losses
    odds_data[cons.game_date_col] = odds_data[cons.starttime_est_col].dt.date

    # Use net odds on a win and -1 on a loss; leave games without a result or usable odds unsettled.
    odds_data[cons.stake_multiplier_col] = pick_net_odds.where(pick_won, -1.0).where(
        pick_net_odds.notna() & (home_won | away_won))
    flat_all_col = f'{cons.winnings_col}_1u_all'
    flat_ev_col = f'{cons.winnings_col}_1u_ev'
    odds_data[flat_all_col] = odds_data[cons.stake_multiplier_col]
    odds_data[flat_ev_col] = odds_data[flat_all_col].where(odds_data[cons.expected_value_col] > 0, 0.0)

    bankroll_init = 100.0
    # bankroll_full_by_date, _ = daily_bankrolls(odds_data, kelly_full_col, bankroll_init)
    bankroll_hlf_by_date, _ = daily_bankrolls(odds_data, kelly_hlf_col, bankroll_init)
    bankroll_qtr_by_date, _ = daily_bankrolls(odds_data, kelly_qtr_col, bankroll_init)

    # bankroll_full_col = f'{cons.bankroll_col}_full'
    bankroll_hlf_col = f'{cons.bankroll_col}_hlf'
    bankroll_qtr_col = f'{cons.bankroll_col}_qtr'
    # odds_data[bankroll_full_col] = odds_data[cons.game_date_col].map(bankroll_full_by_date)
    odds_data[bankroll_hlf_col] = odds_data[cons.game_date_col].map(bankroll_hlf_by_date)
    odds_data[bankroll_qtr_col] = odds_data[cons.game_date_col].map(bankroll_qtr_by_date)

    # odds_data[f'{cons.winnings_col}_full'] = odds_data[kelly_full_col] * odds_data[bankroll_full_col] * odds_data[cons.stake_multiplier_col]
    odds_data[f'{cons.winnings_col}_hlf'] = odds_data[kelly_hlf_col] * odds_data[bankroll_hlf_col] * odds_data[cons.stake_multiplier_col]
    odds_data[f'{cons.winnings_col}_qtr'] = odds_data[kelly_qtr_col] * odds_data[bankroll_qtr_col] * odds_data[cons.stake_multiplier_col]

    odds_data = odds_data.drop(columns=[cons.stake_multiplier_col, cons.home_implied_prob_col, cons.away_implied_prob_col, cons.home_net_odds_col, cons.away_net_odds_col])

    # save the prediction return data to the prediction folder
    csvSave(odds_data, cons.season_pred_folder.format(date=today_dt), cons.pred_ret_filename.format(date_since=date_since, today_dt=today_dt))

    # the date that playoffs starts for this season
    playoff_st_dt = season_actual_df.loc[season_actual_df[cons.game_type_col]==3, cons.starttime_est_col].dt.date.min()

    # full_kelly_return = odds_data.loc[odds_data[cons.starttime_est_col].dt.date >= pd.to_datetime(date_since).date(), f'{cons.winnings_col}_full'].sum()
    half_kelly_return = odds_data.loc[odds_data[cons.starttime_est_col].dt.date >= pd.to_datetime(date_since).date(), f'{cons.winnings_col}_hlf'].sum()
    qtr_kelly_return = odds_data.loc[odds_data[cons.starttime_est_col].dt.date >= pd.to_datetime(date_since).date(), f'{cons.winnings_col}_qtr'].sum()
    flat_returns = odds_data.loc[odds_data[cons.game_date_col] >= pd.to_datetime(date_since).date(), [flat_all_col, flat_ev_col]].sum()

    if pd.notna(playoff_st_dt):
        # full_kelly_playoff_return = odds_data.loc[odds_data[cons.starttime_est_col].dt.date >= playoff_st_dt, f'{cons.winnings_col}_full'].sum()
        half_kelly_playoff_return = odds_data.loc[odds_data[cons.starttime_est_col].dt.date >= playoff_st_dt, f'{cons.winnings_col}_hlf'].sum()
        qtr_kelly_playoff_return = odds_data.loc[odds_data[cons.starttime_est_col].dt.date >= playoff_st_dt, f'{cons.winnings_col}_qtr'].sum()
        flat_playoff_returns = odds_data.loc[odds_data[cons.game_date_col] >= playoff_st_dt, [flat_all_col, flat_ev_col]].sum()

    # print a bunch of stats to the terminal for two date ranges: total season and playoffs
    total_daily_return = odds_data.loc[odds_data[cons.starttime_est_col].dt.date == (pd.to_datetime(today_dt) - datetime.timedelta(days=1)).date(), f'{cons.winnings_col}_qtr'].sum()
    if odds_data.loc[odds_data[cons.starttime_est_col].dt.date == (pd.to_datetime(today_dt) - datetime.timedelta(days=1)).date()].empty:
        print('No games yesterday.')
    else:
        print(f'Yesterday\'s games and returns ({total_daily_return:.2f}):')
        for _, row in odds_data.loc[odds_data[cons.starttime_est_col].dt.date == (pd.to_datetime(today_dt) - datetime.timedelta(days=1)).date()].iterrows():
            ot_str = ' (OT)' if row[cons.last_period_col]=='OT' else ''
            winnings = f"{row[f'{cons.winnings_col}_qtr']:.2f}" if pd.notna(row[f'{cons.winnings_col}_qtr']) else 'N/A'
            if row[cons.home_team_score_col] > row[cons.away_team_score_col]:
                print(f"\t{cons.team_name_addrev_map[row[cons.away_team_name_col]].lower()} {int(row[cons.away_team_score_col])} at {cons.team_name_addrev_map[row[cons.home_team_name_col]]} {int(row[cons.home_team_score_col])}{ot_str}: {winnings}")
            else:
                print(f"\t{cons.team_name_addrev_map[row[cons.away_team_name_col]]} {int(row[cons.away_team_score_col])} at {cons.team_name_addrev_map[row[cons.home_team_name_col]].lower()} {int(row[cons.home_team_score_col])}{ot_str}: {winnings}")

    num_correct_preds = odds_data.loc[odds_data[cons.starttime_est_col].dt.date >= pd.to_datetime(date_since).date(), cons.cor_outcome_col].sum()
    num_games = len(odds_data.loc[odds_data[cons.starttime_est_col].dt.date >= pd.to_datetime(date_since).date()])
    num_correct_ev_preds = odds_data.loc[(odds_data[cons.starttime_est_col].dt.date >= pd.to_datetime(date_since).date()) & (odds_data[cons.expected_value_col] > 0.0), cons.cor_outcome_col].sum()
    num_ev_games = len(odds_data.loc[(odds_data[cons.starttime_est_col].dt.date >= pd.to_datetime(date_since).date()) & (odds_data[cons.expected_value_col] > 0.0)])
    print(f'\nSince {date_since}:')
    print(f'\tModel Win Accuracy (all): {num_correct_preds/num_games:.2%} ({num_correct_preds}/{num_games})')
    print(f'\tModel Win Accuracy (+EV): {num_correct_ev_preds/num_ev_games:.2%} ({num_correct_ev_preds}/{num_ev_games})')
    # print(f'\tFull Kelly return: {full_kelly_return:.2f}')
    print(f'\tHalf Kelly return: {half_kelly_return:.2f}')
    print(f'\tQuarter Kelly return: {qtr_kelly_return:.2f}')
    print(f'\t1u All Games return: {flat_returns[flat_all_col]:.2f}')
    print(f'\t1u +EV return: {flat_returns[flat_ev_col]:.2f}\n')

    if pd.notna(playoff_st_dt) and (pd.to_datetime(today_dt).date() > playoff_st_dt):
        num_correct_preds = odds_data.loc[odds_data[cons.starttime_est_col].dt.date >= playoff_st_dt, cons.cor_outcome_col].sum()
        num_games = len(odds_data.loc[odds_data[cons.starttime_est_col].dt.date>=playoff_st_dt])
        print(f'Since playoffs start ({playoff_st_dt}):')
        print(f'\tModel Win Accuracy (all): {num_correct_preds/num_games:.2%} ({num_correct_preds}/{num_games})')
        num_correct_ev_preds = odds_data.loc[(odds_data[cons.starttime_est_col].dt.date >= playoff_st_dt) & (odds_data[cons.expected_value_col] > 0.0), cons.cor_outcome_col].sum()
        num_ev_games = len(odds_data.loc[(odds_data[cons.starttime_est_col].dt.date >= playoff_st_dt) & (odds_data[cons.expected_value_col] > 0.0)])
        print(f'\tModel Win Accuracy (+EV): {num_correct_ev_preds/num_ev_games:.2%} ({num_correct_ev_preds}/{num_ev_games})')
        # print(f'\tFull Kelly return: {full_kelly_playoff_return:.2f}')
        print(f'\tHalf Kelly return: {half_kelly_playoff_return:.2f}')
        print(f'\tQuarter Kelly return: {qtr_kelly_playoff_return:.2f}')
        print(f'\t1u All Games return: {flat_playoff_returns[flat_all_col]:.2f}')
        print(f'\t1u +EV return: {flat_playoff_returns[flat_ev_col]:.2f}\n')

# create a column that is the sum of each day's winnings
    odds_data_daily_full = odds_data.groupby(cons.game_date_col)[[f'{cons.winnings_col}_hlf', f'{cons.winnings_col}_qtr', flat_all_col, flat_ev_col]].sum().reset_index()
    # odds_data_daily_full['full_daily_return'] = odds_data_daily_full[f'{cons.winnings_col}_full'].cumsum()
    odds_data_daily_full['hlf_daily_return'] = odds_data_daily_full[f'{cons.winnings_col}_hlf'].cumsum()
    odds_data_daily_full['qtr_daily_return'] = odds_data_daily_full[f'{cons.winnings_col}_qtr'].cumsum()

    half_kelly_bankroll = bankroll_init + odds_data_daily_full['hlf_daily_return'].iloc[-1]
    qtr_kelly_bankroll = bankroll_init + odds_data_daily_full['qtr_daily_return'].iloc[-1]

    if not display_graphic:
        return half_kelly_bankroll, qtr_kelly_bankroll

    _, ax = plt.subplots()

    # create y=0 line
    ax.axhline(0, color='black', linewidth=0.8, linestyle='-')

    # create x=playoff_st_dt line (playoffs start)
    if pd.notna(playoff_st_dt) and (pd.to_datetime(today_dt).date() > playoff_st_dt):
        ax.axvline(playoff_st_dt, color='green', linewidth=0.8, linestyle='--', label='Playoffs Start')

    # Define condition: green if perfect, red if 0% accuracy, blue otherwise
    colors = []
    for date in odds_data_daily_full[cons.game_date_col]:
        if odds_data.loc[(pd.to_datetime(odds_data[cons.game_date_col]) == dt.strftime(date, cons.date_format_yyyy_mm_dd)) & odds_data[f'{cons.winnings_col}_hlf'].notna(), cons.cor_outcome_col].mean() == 1.0:
            colors.append('green')
        elif odds_data.loc[(pd.to_datetime(odds_data[cons.game_date_col]) == dt.strftime(date, cons.date_format_yyyy_mm_dd)) & odds_data[f'{cons.winnings_col}_hlf'].notna(), cons.cor_outcome_col].mean() == 0.0:
            colors.append('red')
        else:
            colors.append('lightblue')

    # Create bar chart
    daily_revenue = list(odds_data_daily_full[f'{cons.winnings_col}_hlf'] + odds_data_daily_full[f'{cons.winnings_col}_qtr'])
    ax.bar(list(odds_data_daily_full[cons.game_date_col]), daily_revenue, color=colors, label='Daily Return')

    # Create line chart on the same axis
    # ax.plot(list(odds_data_daily_full[cons.game_date_col]), list(odds_data_daily_full['full_daily_return']), color='red', label='Full Kelly')
    ax.plot(list(odds_data_daily_full[cons.game_date_col]), list(odds_data_daily_full['hlf_daily_return']), color='blue', label='Half Kelly')
    ax.plot(list(odds_data_daily_full[cons.game_date_col]), list(odds_data_daily_full['qtr_daily_return']), color='purple', label='Quarter Kelly')
    ax.plot(odds_data_daily_full[cons.game_date_col], odds_data_daily_full[flat_all_col].cumsum(), color='orange', label='1u All Games')
    ax.plot(odds_data_daily_full[cons.game_date_col], odds_data_daily_full[flat_ev_col].cumsum(), color='teal', label='1u +EV')

    # generate a plot chart for returns over the course of the time frame
    ax.set_title(f'Predictions Returns for {date_since} to {today_dt}')
    ax.set_xlabel('Date')
    ax.set_ylabel('Return (Units)')
    ax.legend()
    plt.xticks(rotation=45, ha='right')
    plt.savefig(cons.season_pred_folder.format(date=today_dt) + cons.pred_ret_filename.format(date_since=date_since, today_dt=today_dt).replace('.csv', '.png'), bbox_inches='tight')
    # plt.show()
    plt.close()

    return half_kelly_bankroll, qtr_kelly_bankroll


def new_pred_disp(pred_df, today_dt, half_kelly_bankroll, qtr_kelly_bankroll):
    '''
    Displays the predicted returns for upcoming games based on the provided predictions and current bankrolls.

    Parameters:
    pred_df (pd.DataFrame): The DataFrame containing predicted outcomes for upcoming games.
    today_dt (str): The current date in 'YYYY-MM-DD' format.
    half_kelly_bankroll (float): The current bankroll for half Kelly betting.
    qtr_kelly_bankroll (float): The current bankroll for quarter Kelly betting.

    Returns:
    None
    '''

    # load dataframe containing all odds data
    odds_data = csvLoad(cons.util_data_folder, cons.sched_odds_filename)

    # merge the predictions into the odds data
    merge_cols = [cons.game_id_col, cons.home_team_name_col, cons.away_team_name_col]
    fut_odds_data = pd.merge(pred_df, odds_data[merge_cols+[cons.home_odds_col, cons.away_odds_col]], on=merge_cols, how='left')

    # get games for the next prediction date
    fut_odds_data = fut_odds_data.loc[pd.notna(fut_odds_data['homeTeamOdds']) & pd.isna(fut_odds_data['homeTeamScore'])]

    # create value column and Kelly stake fractions
    fut_odds_data = add_kelly_columns(fut_odds_data)

    kelly_full_col = cons.kelly_per_col.format(size='full')
    kelly_hlf_col = cons.kelly_per_col.format(size='hlf')
    kelly_qtr_col = cons.kelly_per_col.format(size='qtr')

    fut_odds_data = fut_odds_data.loc[fut_odds_data[cons.expected_value_col] > 0]

    if fut_odds_data.empty:
        print(f'No recommended plays for {today_dt}\n')
    else:
        print(f'Recommended plays for {today_dt}:')
        for (_, row), home_picked in zip(fut_odds_data.iterrows(), picks_home(fut_odds_data)):
            # the stake is sized for the side the model picks
            if home_picked:
                odds_str = f"{row[cons.home_odds_col]:.0f}" if row[cons.home_odds_col] < 0 else f"+{row[cons.home_odds_col]:.0f}"
                print(f"{row[cons.away_team_name_col]} at {row[cons.home_team_name_col].upper()} ({odds_str})")
                print(f"\tModel Prediction: {row[cons.home_win_prob_col]:.2f}; Value: {row[cons.expected_value_col]:.2f}")
                print(f"\tHalf Kelly: {row[kelly_hlf_col]*half_kelly_bankroll:.2f} units; Quarter Kelly: {row[kelly_qtr_col]*qtr_kelly_bankroll:.2f}\n")
            else:
                odds_str = f"{row[cons.away_odds_col]:.0f}" if row[cons.away_odds_col] < 0 else f"+{row[cons.away_odds_col]:.0f}"
                print(f"{row[cons.away_team_name_col].upper()} ({odds_str}) at {row[cons.home_team_name_col]}")
                print(f"\tModel Prediction: {row[cons.away_win_prob_col]:.2f}; Value: {row[cons.expected_value_col]:.2f}")
                print(f"\tHalf Kelly: {row[kelly_hlf_col]*half_kelly_bankroll:.2f} units; Quarter Kelly: {row[kelly_qtr_col]*qtr_kelly_bankroll:.2f}\n")