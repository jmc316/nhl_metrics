import mlflow

import playoffs

import pandas as pd
import constants as cons
import utils.nhl_utils as nhlu
import utils.skl_utils as sklu

from datetime import datetime as dt
from utils.file_utils import csvLoad
from analyze import prediction_analysis
from pred_returns import daily_probability, new_pred_disp
from features.features import feature_data_load
from predict import predict_season, playoff_spot_predictions


def get_asofdate():

    # get user input for date
    print('Select a date to run the simulations from:')
    today_dt = input('> ')
    print()

    return today_dt


def todate_predict():

    today_dt = dt.now().date().strftime(cons.date_format_yyyy_mm_dd)

    with mlflow.start_run(run_name=f'inf_{today_dt.replace("-", "")}_{dt.now().strftime("%Y%m%d")}'):

        print('Updating predictions for current season...\n')
        feature_df, model = predict_season(to_csv=True, rnd_prob=False, today_dt=today_dt)
        feature_df_game_points = nhlu.assign_game_points(feature_df.loc[(feature_df[cons.game_type_col]==2) & (feature_df[cons.season_name_col]==max(feature_df[cons.season_name_col]))])
        season_results_df = nhlu.generate_final_standings(feature_df_game_points, today_dt, to_csv=True)
        if not feature_df.loc[(feature_df[cons.game_type_col]==2) &
                        (feature_df[cons.season_name_col]==max(feature_df[cons.season_name_col])) &
                        feature_df[cons.last_period_col].isna()].empty:
            season_name = feature_df[cons.season_name_col].max()[:4] + '-' + feature_df[cons.season_name_col].max()[4:]
            nhlu.nhl_team_standings(season_name, today_dt, season_results_df)
        playoff_df, _, _, _ = playoffs.playoff_tree_predictions(feature_df, season_results_df, today_dt)

        # set the first comparison date to the first date of the current season
        prob_date_since = playoff_df.loc[playoff_df[cons.season_name_col]==playoff_df[cons.season_name_col].max(),
                                        cons.starttime_est_col].dt.date.min().strftime(cons.date_format_yyyy_mm_dd)
        half_kelly_bankroll, qtr_kelly_bankroll = daily_probability(today_dt, season=playoff_df[cons.season_name_col].max(), date_since=prob_date_since)
        new_pred_disp(playoff_df, today_dt, half_kelly_bankroll, qtr_kelly_bankroll)

        # mlflow metrics logging
        mlflow_inf_metric_log(playoff_df, model)

        mlflow.end_run()


def historic_predict(today_dt=None):

    if today_dt is None:
        today_dt = get_asofdate()

    with mlflow.start_run(run_name=f'inf_{today_dt.replace("-", "")}_{dt.now().strftime("%Y%m%d")}'):

        print(f'Updating predictions for current season as of {today_dt}...\n')
        feature_df, model = predict_season(to_csv=True, rnd_prob=False, today_dt=today_dt)
        feature_df_game_points = nhlu.assign_game_points(feature_df.loc[(feature_df[cons.game_type_col]==2) & (feature_df[cons.season_name_col]==max(feature_df[cons.season_name_col]))])
        season_results_df = nhlu.generate_final_standings(feature_df_game_points, today_dt, to_csv=True)
        if not feature_df.loc[(feature_df[cons.game_type_col]==2) &
                        (feature_df[cons.season_name_col]==max(feature_df[cons.season_name_col])) &
                        feature_df[cons.last_period_col].isna()].empty:
            nhlu.nhl_team_standings(season_results_df, today_dt=today_dt)
        playoff_df, _, _, _ = playoffs.playoff_tree_predictions(feature_df, season_results_df, today_dt)

        # set the first comparison date to the first date of the current season
        prob_date_since = playoff_df.loc[playoff_df[cons.season_name_col]==playoff_df[cons.season_name_col].max(),
                                            cons.starttime_est_col].dt.date.min().strftime(cons.date_format_yyyy_mm_dd)
        daily_probability(today_dt, date_since=prob_date_since, season=playoff_df[cons.season_name_col].max())

        # mlflow metrics logging
        mlflow_inf_metric_log(playoff_df, model)

        mlflow.end_run()


def mlflow_inf_metric_log(playoff_df, model):

    data_df_fut = playoff_df[playoff_df[cons.last_period_col].isna()]
    mlflow.log_metric("mean_home_win_prob", data_df_fut[cons.home_win_prob_col].mean())
    mlflow.log_metric("pct_pred_home_win", data_df_fut[cons.home_team_win_col].sum()/len(data_df_fut))
    mlflow.log_metric("n_games_pred", len(data_df_fut))

    # add the mean and std values of the features used for prediction to a dict
    feat_metrics_dict = {}
    for feature in model.feature_names_in_:
        if data_df_fut[feature].dtype == 'float64':
            feat_metrics_dict[feature] = {
                "mean": data_df_fut[feature].mean(),
                "std": data_df_fut[feature].std(),
                "min": data_df_fut[feature].min(),
                "max": data_df_fut[feature].max()
            }
        else:
            feat_metrics_dict[feature] = {
                "unique_values": list(data_df_fut[feature].unique()),
                "num_unique_values": data_df_fut[feature].nunique()
            }
    # log the metrics to mlflow to detect data drift
    mlflow.log_dict(feat_metrics_dict, "feature_metrics.json")


def historic_range_predict():

    start_dt = get_asofdate()

    print('Select date to generate predictions through:')
    end_date = input('> ')
    print()

    for single_date in pd.date_range(start=start_dt, end=end_date):
        historic_predict(today_dt=single_date.strftime(cons.date_format_yyyy_mm_dd))


def todate_playoff_spot_predict():

    today_dt = dt.now().date().strftime(cons.date_format_yyyy_mm_dd)

    # get user input for n
    print('Select the number of iterations to run the simulation for:')
    n_in = int(input('> '))
    print()

    playoff_spot_predictions(today_dt, n=n_in)


def historic_playoff_spot_predict():

    today_dt = get_asofdate()

    # get user input for n
    print('Select the number of iterations to run the simulation for:')
    n_in = int(input('> '))
    print()

    playoff_spot_predictions(today_dt, n=n_in)


def run_inference():

    print('1. Update to-date Predictions')
    print('2. Update historic Predictions')
    print('3. Update range of historic predictions')
    user_response = input('> ')
    print()

    match user_response:
        case '1': # 'Update to-date Predictions'
            todate_predict()
        case '2': # 'Update historic Predictions'
            historic_predict()
        case '3': # 'Update range of historic predictions'
            historic_range_predict()


def update_playoff_spot_probabilities():

    print('1. Update to-date Playoff Spot Probabilities')
    print('2. Update historic Playoff Spot Probabilities')
    user_response = input('> ')
    print()

    match user_response:
        case '1': # 'Update to-date Playoff Spot Probabilities'
            todate_playoff_spot_predict()
        case '2': # 'Update historic Playoff Spot Probabilities'
            historic_playoff_spot_predict()


# def model_accuracy():

#     today_dt = dt.now().date().strftime(cons.date_format_yyyy_mm_dd)

#     since_dt = get_asofdate().strftime(cons.date_format_yyyy_mm_dd)

#     season_prediction_df = csvLoad(cons.season_pred_folder.format(date=today_dt), cons.season_pred_filename.format(date=today_dt))

#     prediction_analysis(season_prediction_df, since_dt, today_dt)


def train_model():
    print('Training model...')

    # load all of the feature data with all actuals
    feature_df = feature_data_load()

    # cons.last_actual_game_date = feature_df.loc[feature_df[cons.last_period_col].notna(), cons.starttime_est_col].dt.date.max()

    # pre-process the feature data
    processed_df, feature_list = sklu.preprocess_feature_data(feature_df)

    # train the model on the training set and save the model to a file for future use
    _ = sklu.model_train(processed_df, feature_list, save_model=True)

    print('Model training execution complete.\n')