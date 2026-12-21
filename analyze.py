import os

import numpy as np
import pandas as pd
import constants as cons

from datetime import datetime as dt
from utils.file_utils import csvLoad
from features.features import clean_feature_df


def prediction_analysis(actuals_df, date_since, date_until):
    '''
    Analyze the accuracy of game outcome predictions within a specified date range.

    Parameters:
    actuals_df (pd.DataFrame): Data frame containing actual game results.
    date_since (str): Start date for the analysis (inclusive).
    date_until (str): End date for the analysis (exclusive).

    Returns:
    pd.DataFrame: Data frame containing comparison of predicted and actual outcomes, including correctness of predictions.
    '''

    predict_df = pd.DataFrame()

    # loop through every folder in the season prediction folder and create a dataframe with all predictions for the most recent game date
    for pred_date in os.listdir(cons.season_pred_base_folder):
        if (pred_date < date_since) | (pred_date >= date_until):
            continue
        if os.path.exists(cons.season_pred_base_folder + pred_date + '/' + cons.season_pred_filename.format(date=pred_date)):
            predict_df_indiv = csvLoad(cons.season_pred_base_folder + pred_date + '/', cons.season_pred_filename.format(date=pred_date))
        else:
            predict_df_indiv = csvLoad(cons.season_pred_base_folder + pred_date + '/', cons.playoff_pred_filename.format(date=pred_date))
        # print(f'Analyzing predictions for {pred_date}...')
        game_dates = pd.to_datetime(predict_df_indiv[cons.starttime_est_col]).dt.date
        min_predict_date = game_dates.loc[game_dates == dt.strptime(pred_date, '%Y-%m-%d').date()].min()
        predict_df = pd.concat([predict_df, predict_df_indiv.loc[game_dates == min_predict_date]], ignore_index=True)

        if predict_df_indiv.loc[game_dates == min_predict_date].empty:
            # print(f'\t... No games found')
            pass

    # not a valid date range to do comparison for
    if date_since > date_until:
        return pd.DataFrame()

    if predict_df.empty:
        print(f'No predictions found for the date range {date_since} to {date_until}.')
        return pd.DataFrame()
    else:
        predict_df = clean_feature_df(predict_df)

    home_prob_col = cons.home_win_prob_col
    away_prob_col = cons.away_win_prob_col

    comparison_df = pd.merge(predict_df, actuals_df, on=[cons.game_id_col, cons.starttime_est_col], suffixes=(cons.pred_suf, cons.act_suf))

    comparison_df = comparison_df[[cons.game_id_col, cons.starttime_est_col, cons.home_team_name_col+cons.pred_suf,
                                   cons.away_team_name_col+cons.pred_suf, home_prob_col, away_prob_col,
                                   cons.home_team_score_col+cons.act_suf, cons.away_team_score_col+cons.act_suf,
                                   cons.last_period_col+cons.act_suf]]
    
    comparison_df = comparison_df.rename(columns={cons.game_date_col+cons.pred_suf: cons.game_date_col, cons.home_team_name_col+cons.pred_suf: cons.home_team_name_col,
                                  cons.away_team_name_col+cons.pred_suf: cons.away_team_name_col, cons.home_team_score_col+cons.act_suf: cons.home_team_score_col,
                                  cons.away_team_score_col+cons.act_suf: cons.away_team_score_col, cons.last_period_col+cons.act_suf: cons.last_period_col})

    comparison_df[cons.cor_outcome_col] = np.where(
        ((comparison_df[cons.home_team_score_col] > comparison_df[cons.away_team_score_col]) &
        (comparison_df[home_prob_col] > comparison_df[away_prob_col])) |
        ((comparison_df[cons.home_team_score_col] < comparison_df[cons.away_team_score_col]) &
        (comparison_df[home_prob_col] < comparison_df[away_prob_col])) |
        ((comparison_df[cons.home_team_score_col] == comparison_df[cons.away_team_score_col]) &
        (comparison_df[home_prob_col] == comparison_df[away_prob_col])),
        1, 0
        )
    
    # print(f"\nGames with correct outcome prediction: {sum(comparison_df[cons.cor_outcome_col])} / {len(comparison_df)} ({sum(comparison_df[cons.cor_outcome_col]) / len(comparison_df):.2%})\n")

    return comparison_df


def score_probabilities(scored_df):
    '''
    Score home-win probabilities against final results.

    Parameters:
    scored_df (pd.DataFrame): Completed games with a final score and home win probability.

    Returns:
    dict: Brier score, log loss, and the Brier score of always predicting the observed home win rate.
    '''

    home_won = (scored_df[cons.home_team_score_col] > scored_df[cons.away_team_score_col]).astype(int).to_numpy()
    home_prob = scored_df[cons.home_win_prob_col].astype(float).clip(1e-15, 1 - 1e-15).to_numpy()

    return {
        'brier': np.mean((home_prob - home_won) ** 2),
        'log_loss': -np.mean(home_won * np.log(home_prob) + (1 - home_won) * np.log(1 - home_prob)),
        'brier_baseline': np.mean((home_won.mean() - home_won) ** 2)
    }


def live_performance_metrics(actuals_df, date_since, date_until, window_days=30):
    '''
    Score the saved predictions against completed games over a rolling window and the season to date.

    Parameters:
    actuals_df (pd.DataFrame): Data frame containing actual game results, including the game type.
    date_since (str): Start date for the analysis (inclusive).
    date_until (str): End date for the analysis (exclusive).
    window_days (int, optional): Length of the rolling window ending at date_until (default: 30).

    Returns:
    dict: Metric names mapped to values. Names end in '_<window_days>d' or '_season' and are prefixed with
        'live_', 'live_reg_' (regular season), or 'live_playoff_'. Completed games without a saved probability
        are counted in the n_unscored metrics.
    '''

    comparison_df = prediction_analysis(actuals_df, date_since, date_until)
    if comparison_df.empty:
        return {}

    game_types_df = actuals_df[[cons.game_id_col, cons.game_type_col]].drop_duplicates(cons.game_id_col)
    completed_df = comparison_df.merge(game_types_df, on=cons.game_id_col, how='left')
    completed_df = completed_df.loc[completed_df[cons.last_period_col].notna() &
                                    completed_df[cons.game_type_col].isin([2, 3])].copy()
    completed_df[cons.starttime_est_col] = pd.to_datetime(completed_df[cons.starttime_est_col])

    window_start = pd.Timestamp(date_until) - pd.Timedelta(days=window_days)
    windows = {f'{window_days}d': completed_df[cons.starttime_est_col] >= window_start,
               'season': completed_df[cons.starttime_est_col].notna()}
    phases = {'': None, 'reg_': 2, 'playoff_': 3}

    metrics = {}
    for window_name, window_mask in windows.items():
        for phase_name, game_type in phases.items():
            group_df = completed_df.loc[window_mask]
            if game_type is not None:
                group_df = group_df.loc[group_df[cons.game_type_col] == game_type]
            scored_df = group_df.loc[group_df[cons.home_win_prob_col].notna()]

            metrics[f'live_{phase_name}n_scored_{window_name}'] = len(scored_df)
            metrics[f'live_{phase_name}n_unscored_{window_name}'] = len(group_df) - len(scored_df)
            if scored_df.empty:
                continue
            for metric_name, value in score_probabilities(scored_df).items():
                metrics[f'live_{phase_name}{metric_name}_{window_name}'] = value

    return metrics


def live_alerts(metrics, reference_brier):
    '''
    Check live performance metrics for conditions worth investigating.

    Parameters:
    metrics (dict): Output of live_performance_metrics.
    reference_brier (float or None): The champion model's validation Brier score, or None if unavailable.

    Returns:
    list: Descriptions of each active alert; empty if none.
    '''

    alerts = []

    if metrics.get('live_n_unscored_30d', 0) > 0:
        alerts.append(f"{metrics['live_n_unscored_30d']} completed games in the last 30 days have no saved prediction")

    if (reference_brier is not None and metrics.get('live_n_scored_30d', 0) >= cons.live_alert_min_games and
            metrics['live_brier_30d'] > reference_brier + cons.live_alert_max_brier_increase):
        alerts.append(f"30-day live Brier score {metrics['live_brier_30d']:.4f} is more than {cons.live_alert_max_brier_increase} "
                      f"above the champion's validation Brier score {reference_brier:.4f}")

    return alerts


if __name__ == '__main__':

    # cons.last_actual_game_date = pd.to_datetime('2026-04-13').date()
    today_dt = dt.now().date().strftime(cons.date_format_yyyy_mm_dd)

    season_prediction_df = csvLoad(cons.season_pred_folder.format(date=today_dt), cons.season_pred_filename.format(date=today_dt))

    prediction_analysis(season_prediction_df, '2026-02-24', today_dt) # last day before Olympic Break ended