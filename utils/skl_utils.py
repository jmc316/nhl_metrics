import os
import shap
import mlflow
import warnings
import matplotlib
import mlflow.sklearn

import numpy as np
import pandas as pd
import constants as cons
import matplotlib.pyplot as plt

from mlflow import MlflowClient
from datetime import datetime as dt
from mlflow.models import infer_signature
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss, brier_score_loss
from utils.mlflow_utils import suppress_dependency_mismatch_warning
from utils.blend_model import RFLogisticBlend, tree_component

# avoid garbage collection
matplotlib.use('Agg')

# harmless warning from RandomForestClassifier(n_jobs=-1) fit/predict parallelism;
# set via env var (not just warnings.filterwarnings) so it also applies inside spawned joblib worker processes
os.environ.setdefault('PYTHONWARNINGS', 'ignore::UserWarning:sklearn.utils.parallel')


def silence_parallel_warning():
    '''
    (Re)install the sklearn parallel/delayed warning filters. Called at module import and again at the
    start of each fit/predict entry point, because warnings.catch_warnings() (used by this repo and by
    mlflow/shap) restores a saved filter list on exit and is not thread-safe, which can silently drop
    the filters partway through a long multi-date run.
    '''
    warnings.filterwarnings('ignore', category=UserWarning, module=r'sklearn\.utils\.parallel')
    warnings.filterwarnings('ignore', message='.*sklearn.utils.parallel.delayed.*')


silence_parallel_warning()

# local DB; the MLFlow Model Registry needs a DB backend
mlflow.set_tracking_uri("sqlite:///mlflow.db")   
mlflow.set_experiment("nhl_metrics")
suppress_dependency_mismatch_warning()


def preprocess_feature_data(data_df_in):
    '''
    Select and encode the feature columns used by the model, returning (encoded_df, feature_list).

    Parameters:
    data_df_in (pd.DataFrame): Input data frame containing raw feature data.

    Returns:
    tuple: (encoded_df, feature_list) where encoded_df is the data frame with encoded features,
           and feature_list is the list of feature column names used by the model.
    '''

    data_df = data_df_in.copy()

    num_feats_nonwindow = [cons.elo_rat_col.format(pre='rel'), cons.reg_game_num_perc_col.format(team='home'),
                           cons.lineup_strength_col.format(pre='rel')]
    
    num_feats_window = []
    num_feats_window.append(cons.days_rest_col.format(pre='rel'))
    num_feats_window.append(cons.games_played_n_days_col.format(pre='rel', n=3))
    num_feats_window.append(cons.pk_per_n_col.format(pre='rel', n=15))
    num_feats_window.append(cons.corsi_per_n_col.format(pre='rel', n=3))
    num_feats_window.append(cons.xgoal_per_n_col.format(pre='rel', n=15))
    num_feats_window.append(cons.xgoal_per_n_col.format(pre='rel', n=30))
    num_feats_window.append('ev_'+cons.save_per_n_col.format(pre='rel', n=1))
    num_feats_window.append('pp_'+cons.save_per_n_col.format(pre='rel', n=15))
    num_feats = num_feats_nonwindow + num_feats_window

    # boolean categorical features, keep as is for the model
    bool_feats = []

    # very low cardinality numeric categorical features (< 5 values), keep as is for the model
    low_card_feats = []

    # categorical features to be custom encoded with target encoding
    target_encoding_feats = [cons.venue_timezone_col]
    target_encoding_map = {
        cons.venue_timezone_col: cons.venue_timezone_map
    }
    for feat in target_encoding_feats:
        data_df[feat] = data_df[feat].map(target_encoding_map[feat])

    # larger cardinality categorical features to be label encoded
    label_encode_feats = [cons.venue_col]
    label_encoder = LabelEncoder()
    for col in label_encode_feats:
        data_df[col] = label_encoder.fit_transform(data_df[col])

    feature_list = num_feats + bool_feats + low_card_feats + label_encode_feats

    return data_df, feature_list


def model_train(data_df, feature_list, save_model=True):
    '''
    Train and validate the scikit-learn model using a walk-forward approach season-by-season.

    Parameters:
    data_df (pd.DataFrame): Input data frame containing game data.
    feature_list (list): List of feature column names to use for training.
    save_model (bool, optional): Whether to save the trained model using mlflow. Defaults to True.

    Returns:
    model: The final trained model on all completed games.
    '''

    silence_parallel_warning()

    act_thrudate = str(data_df.loc[data_df[cons.last_period_col].notna(), cons.starttime_est_col].dt.date.max()).replace('-', '')

    # create a sorted dataframe with specifically completed games for training and validation
    actual_df = data_df[data_df[cons.home_team_win_col].notna()].sort_values(by=[cons.game_id_col, cons.starttime_est_col, cons.home_team_name_col], ascending=True)

    if save_model:
        with mlflow.start_run(run_name=f'trn_{act_thrudate}_{dt.now().strftime("%Y%m%d")}') as run:

            mlflow_run_id = run.info.run_id
        
            # log the most recent game date to mlflow as a tag
            mlflow.set_tag("data_through", act_thrudate)
    
            # log feature list to mlflow
            mlflow.log_dict({"features": feature_list}, "features.json")

            # get the unique seasons in the dataframe, sorted
            seasons = sorted(actual_df[cons.season_name_col].unique())

            # Walk-forward loop: train on all seasons up to N, validate on season N+1
            fold_results = []

            # loop through each season as a fold for validation sets
            for i in range(1, len(seasons)):
                train_seasons = seasons[:i]
                val_season = seasons[i]

                train_df = actual_df[actual_df[cons.season_name_col].isin(train_seasons)]
                val_df = actual_df[actual_df[cons.season_name_col] == val_season]

                X_train, y_train = train_df[feature_list], train_df[cons.home_team_win_col]
                X_val, y_val = val_df[feature_list], val_df[cons.home_team_win_col]

                val_model = init_model(random_state_in=42)
                val_model.fit(X_train[feature_list], y_train)

                preds = val_model.predict(X_val)
                probs = val_model.predict_proba(X_val)[:, 1]  # probability of the positive class

                fold_result = {
                    'train_seasons': train_seasons,
                    'val_season': val_season,
                    'n_train': len(X_train),
                    'n_val': len(X_val),
                    'accuracy': accuracy_score(y_val, preds),
                    'auc': roc_auc_score(y_val, probs),
                    'log_loss': log_loss(y_val, probs),
                    'baseline_log_loss': log_loss(y_val, np.full(len(y_val), y_train.mean()), labels=[0, 1]),
                    'brier': brier_score_loss(y_val, probs)
                }
                fold_results.append(fold_result)

                # log fold results to mlflow
                mlflow.log_metric("val_auc", fold_result['auc'], step=i)
                mlflow.log_metric("val_accuracy", fold_result['accuracy'], step=i)
                mlflow.log_metric("val_log_loss", fold_result['log_loss'], step=i)
                mlflow.log_metric("val_brier", fold_result['brier'], step=i)
                mlflow.log_metric("val_n_train", fold_result['n_train'], step=i)
                mlflow.log_metric("val_n_val", fold_result['n_val'], step=i)

            fold_results_df = pd.DataFrame(fold_results)
            print('\nValidation Set Results:')
            print(fold_results_df)

            # calculate overall validation metrics weighted by the number of validation samples
            tot_accuracy = (fold_results_df['accuracy'] * fold_results_df['n_val']).sum() / fold_results_df['n_val'].sum()
            tot_auc = (fold_results_df['auc'] * fold_results_df['n_val']).sum() / fold_results_df['n_val'].sum()
            tot_log_loss = (fold_results_df['log_loss'] * fold_results_df['n_val']).sum() / fold_results_df['n_val'].sum()
            tot_brier = (fold_results_df['brier'] * fold_results_df['n_val']).sum() / fold_results_df['n_val'].sum()
            tot_baseline_log_loss = (fold_results_df['baseline_log_loss'] * fold_results_df['n_val']).sum() / fold_results_df['n_val'].sum()
            
            # log overall validation metrics to mlflow
            mlflow.log_metric("val_tot_baseline_log_loss", tot_baseline_log_loss)
            mlflow.log_metric("val_tot_accuracy", tot_accuracy)
            mlflow.log_metric("val_tot_auc", tot_auc)
            mlflow.log_metric("val_tot_log_loss", tot_log_loss)
            mlflow.log_metric("val_tot_brier", tot_brier)

            # terminal updates on overall validation metrics
            baseline_acc = (actual_df[cons.home_team_win_col] == 1).mean()
            print(f"Baseline Accuracy:              {baseline_acc:.3f}")
            print(f"Avg Model Validation Accuracy:      {tot_accuracy:.4f}")
            print(f"Target AUC:                     0.64")
            print(f"Avg Model Validation AUC:           {tot_auc:.4f}")
            print(f"Avg Model Validation Log Loss:      {tot_log_loss:.4f}")
            print(f"Avg Model Validation Brier Score:  {tot_brier:.4f}")

            # train a final model on all actual data to use for the prediction set
            print('\nFinalizing model data...')

    final_model = init_model(random_state_in=42)
    final_model.fit(actual_df[feature_list], actual_df[cons.home_team_win_col])

    if save_model:
        with mlflow.start_run(run_id=mlflow_run_id):
        
            X_all, y_all = actual_df[feature_list], actual_df[cons.home_team_win_col]

            # n_jobs=-1 spawns loky worker processes that re-emit the harmless delayed-propagation UserWarning
            # regardless of module-level filters, so suppress it locally around this call too
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', category=UserWarning, module=r'sklearn\.utils\.parallel')
                perm_imp_result = permutation_importance(
                    final_model,
                    X_all,
                    y_all,
                    n_repeats=10,    # shuffle each feature 10x, average the effect
                    random_state=42,
                    n_jobs=-1,       # parallelize across cores
                    scoring='accuracy'     # or 'neg_mean_squared_error', etc.
                )

            # create a dataframe for permutation importance resultss
            perm_imp_df = pd.DataFrame({
                'feature': X_all.columns,
                'importance_mean': perm_imp_result.importances_mean,
                'importance_std': perm_imp_result.importances_std
            }).sort_values('importance_mean', ascending=False)
            print('\nPermutation Importance:')
            print(perm_imp_df)

            # log permutation importance table to mlflow
            mlflow.log_table(perm_imp_df, "permutation_importance.json")

            print('\nFeature Correlation Analysis:')
            corr_matrix = X_all.corr()

            # find all correlations that are greater than .7
            high_corr_pairs = []
            for i in range(len(corr_matrix.columns)):
                for j in range(i):
                    if abs(corr_matrix.iloc[i, j]) > 0.7:
                        high_corr_pairs.append((corr_matrix.columns[i], corr_matrix.columns[j], corr_matrix.iloc[i, j]))

            print('High Correlation Pairs (>|0.7|):')
            for pair in high_corr_pairs:
                print(f'{pair[0]} - {pair[1]}: {pair[2]:.2f}')

            print('\nSaving model file...')
            # pklSave(final_model, cons.model_files_folder, cons.sklearn_model_filename)

            # prepare input example and signature for MLflow model logging
            X_log = X_all.astype("float64")
            X_log.columns = X_log.columns.astype(object)
            signature = infer_signature(X_log, final_model.predict_proba(X_log))
            mlflow_info = mlflow.sklearn.log_model(
                final_model,
                name="model", # older MLflow versions use artifact_path="model"
                skops_trusted_types=["sklearn.tree._tree.Tree", "numpy.dtype", "utils.blend_model.RFLogisticBlend"],
                signature=signature,
                input_example=X_log.head(5),
                registered_model_name=cons.mlflow_model_name,
            )

            # only promote the new version to champion if it passes the sanity check
            promote, promote_reason = should_promote(tot_log_loss, tot_baseline_log_loss)
            mlflow.set_tag("promoted", str(promote).lower())
            mlflow.set_tag("promotion_reason", promote_reason)
            if promote:
                MlflowClient().set_registered_model_alias(cons.mlflow_model_name, cons.mlflow_champion_alias, mlflow_info.registered_model_version)
            print(f'\nModel version {mlflow_info.registered_model_version} {"promoted to" if promote else "NOT promoted to"} {cons.mlflow_champion_alias}: {promote_reason}')

            # log final model parameters to mlflow
            mlflow.log_params(final_model.get_params())

            mlflow.end_run()

    return final_model


def get_champion_validation_metrics():
    '''
    Look up the validation metrics logged by the training run of the current champion model version.

    Returns:
    dict or None: The champion's 'version', 'val_tot_log_loss' and 'val_tot_brier' (None for any missing metric),
        or None if no champion exists.
    '''

    client = MlflowClient()
    try:
        champion = client.get_model_version_by_alias(cons.mlflow_model_name, cons.mlflow_champion_alias)
    except mlflow.exceptions.MlflowException:
        return None

    run_metrics = client.get_run(champion.run_id).data.metrics
    return {
        'version': champion.version,
        'val_tot_log_loss': run_metrics.get('val_tot_log_loss'),
        'val_tot_brier': run_metrics.get('val_tot_brier')
    }


def should_promote(new_log_loss, baseline_log_loss):
    '''
    Sanity check for promoting a newly trained model version to champion. Validation windows change as games are
    added, so this blocks broken models rather than requiring each version to beat the last.

    Parameters:
    new_log_loss (float): The new version's weighted validation log loss.
    baseline_log_loss (float): Validation log loss of always predicting the training home win rate.

    Returns:
    tuple: (promote (bool), reason (str))
    '''

    champion = get_champion_validation_metrics()
    if champion is None:
        return True, 'no existing champion'

    if new_log_loss > baseline_log_loss:
        return False, f'validation log loss {new_log_loss:.4f} is worse than the baseline {baseline_log_loss:.4f}'

    champion_log_loss = champion['val_tot_log_loss']
    if champion_log_loss is not None and new_log_loss > champion_log_loss * (1 + cons.promotion_max_log_loss_increase):
        return False, (f'validation log loss {new_log_loss:.4f} is more than {cons.promotion_max_log_loss_increase:.0%} '
                       f'worse than champion version {champion["version"]} ({champion_log_loss:.4f})')

    return True, 'passed sanity check'


def model_inference(data_df, feature_list, today_dt, rnd_prob=False, model=None):
    '''
    Predict outcomes and win probabilities for all not-yet-played games and merge them back into data_df.

    Parameters:
    data_df (pd.DataFrame): Input data frame containing game data.
    feature_list (list): List of feature column names to use for prediction.
    today_dt (str): Current date for saving feature files.
    rnd_prob (bool, optional): Whether to introduce randomness in predicted probabilities. Defaults to False.
    model (optional): Pre-trained model to use for inference. If None, the model is loaded from mlflow.

    Returns:
    pd.DataFrame: Updated data frame with predicted outcomes and win probabilities.
    '''

    silence_parallel_warning()

    # if the model is not passed in, load it from the pkl file
    if not model:
        # model = pklLoad(cons.model_files_folder, cons.sklearn_model_filename)
        champion_version = MlflowClient().get_model_version_by_alias(cons.mlflow_model_name, cons.mlflow_champion_alias).version
        model = mlflow.sklearn.load_model(f"models:/{cons.mlflow_model_name}/{champion_version}")

        # remember the exact registered version so inference runs can record it (the champion alias moves)
        model.mlflow_model_version = champion_version

    x_predict_df = data_df[data_df[cons.home_team_win_col].isna()][feature_list]

    # save the features used to create this model for future reference
    # txtSave(feature_list, cons.season_pred_folder.format(date=today_dt), cons.model_features_filename.format(model='skl_rf'))
        
    # make predictions on the prediction set
    predictset_predictions = model.predict(x_predict_df)

    # update the original data_df with the predictions for the target variables and determine the last period based on the predicted scores
    predict_df = data_df[data_df[cons.home_team_win_col].isna()]

    probs = model.predict_proba(x_predict_df)
    home_win_prob = probs[:, 1]  # column 1 = probability of class "1" (home win)
    away_win_prob = probs[:, 0]  # column 0 = probability of class "0" (away win)

    # if rnd_prob, introduce some randomness
    if rnd_prob:
        random_draws = np.random.random(len(predict_df))
        sim_home_wins = random_draws < home_win_prob
        predict_df[cons.home_team_win_col] = sim_home_wins.astype(int)
        predict_df[cons.home_win_prob_col] = sim_home_wins.astype(int)
        predict_df[cons.away_win_prob_col] = (~sim_home_wins).astype(int)
    else:
        predict_df[cons.home_team_win_col] = predictset_predictions
        predict_df[cons.home_win_prob_col] = home_win_prob
        predict_df[cons.away_win_prob_col] = away_win_prob

    data_df.update(predict_df[[cons.home_team_win_col,
                            cons.home_win_prob_col,
                            cons.away_win_prob_col
                            ]])

    # fix for bug where prediction is split exactly 50/50
    if not data_df.loc[(data_df[cons.home_win_prob_col]==0.5) & (data_df[cons.away_win_prob_col]==0.5)].empty:
        data_df.loc[(data_df[cons.home_win_prob_col]==0.5) & (data_df[cons.away_win_prob_col]==0.5),
                    [cons.home_team_win_col, cons.home_win_prob_col, cons.away_win_prob_col]] = [1, np.float64(0.5000001), np.float64(0.499999)]
    
    return data_df, model


def init_model(random_state_in=None):
    '''
    Construct the RandomForestClassifier with this project's tuned hyperparameters.

    SciKit Learn RandomForestRegressor parameters:
    - n_estimators:  The number of trees in the forest (default is 100)
    - criterion:  The function to measure the quality of a split (default is 'squared_error' for regression)
    - max_depth:  The maximum depth of the tree (default is None, which means nodes are expanded until all leaves are pure or until all leaves contain less than min_samples_split samples)
    - min_samples_split:  The minimum number of samples required to split an internal node (default is 2)
    - min_samples_leaf:  The minimum number of samples required to be at a leaf node (default is 1)
    - min_weight_fraction_leaf:  The minimum weighted fraction of the sum total of weights (of all the input samples) required to be at a leaf node (default is 0.0)
    - max_features:  The number of features to consider when looking for the best split (default is 'auto')
    - max_leaf_nodes:  Grow trees with max_leaf_nodes in best-first fashion. Best nodes are defined as relative reduction in impurity. If None then unlimited number of leaf nodes (default is None)
    - min_impurity_decrease:  A node will be split if this split induces a decrease of the impurity greater than or equal to this value (default is 0.0)
    - bootstrap:  Whether bootstrap samples are used when building trees (default is True)
    - oob_score:  Whether to use out-of-bag samples to estimate the generalization score (default is False)
    - n_jobs:  The number of jobs to run in parallel (default is None, which means 1)
    - random_state:  Controls the randomness of the estimator (default is None)
    - verbose:  Controls the verbosity when fitting and predicting (default is 0)
    - warm_start:  When set to True, reuse the solution of the previous call to fit and add more estimators to the ensemble (default is False)
    - ccp_alpha:  Complexity parameter used for Minimal Cost-Complexity Pruning. The subtree with the largest cost complexity that is smaller than ccp_alpha will be chosen. (default is 0.0)
    - max_samples:  If bootstrap is True, the number of samples to draw from X to train each base estimator (default is None, which means draw X.shape[0] samples)
    - monotonic_cst:  Monotonic constraints (default is None)
    '''

    silence_parallel_warning()

    rf = RandomForestClassifier(
        n_estimators=300,
        random_state=random_state_in,
        n_jobs=-1,
        max_depth=14,           # tuned jointly with the blend
        min_samples_leaf=20,    # tuned jointly with the blend
        max_features='sqrt',    # tuned hyperparameter
        max_samples=1.0         # tuned hyperparameter
        )

    # the blend tolerates a less regularized forest than the forest alone; weight and alpha (1/C = 1/0.003) were tuned with it
    return RFLogisticBlend(rf=rf, rf_weight=0.5, lr_alpha=1 / 0.003, lr_exclude_features=(cons.venue_col,))


def explain_predictions(pred_data_x, model, home_team, away_team, game_date, today_dt, explainer=None):
    '''
    Generate and save a SHAP waterfall plot explaining a single game's home-win prediction.

    Parameters:
    pred_data_x (pd.DataFrame): Feature data for the game to explain.
    model: Trained scikit-learn model used for prediction.
    home_team (str): Name of the home team.
    away_team (str): Name of the away team.
    game_date (str): Date of the game.
    today_dt (str): Current date for saving the plot.
    explainer (optional): Pre-built SHAP explainer. If None, a new explainer is created.

    Returns:
    None
    '''

    # allow the caller to build and reuse a single explainer across many predictions
    if explainer is None:
        explainer = shap.TreeExplainer(tree_component(model))

    # Get SHAP values for the predictions you want to explain
    explanation = explainer(pred_data_x)
    explanation_class1 = explanation[:, :, 1]

    # plot SHAP values
    shap.plots.waterfall(explanation_class1[0], max_display=12, show=False)

    fig = plt.gcf()
    fig.set_size_inches(10, 6)
    plt.title(f"Predicted Home Win Probability — {away_team} at {home_team}, {game_date}", fontsize=14, pad=20)
    plt.tight_layout()
    # plt.show()
    try:
        plt.savefig(cons.season_pred_folder.format(date=today_dt) + cons.shap_filename.format(home=home_team, away=away_team, date=game_date))
    except FileNotFoundError as e:
        os.makedirs(cons.season_pred_folder.format(date=today_dt), exist_ok=True)
        plt.savefig(cons.season_pred_folder.format(date=today_dt) + cons.shap_filename.format(home=home_team, away=away_team, date=game_date))
    except Exception as e:
        print(f"Error saving SHAP plot: {e}")
    finally:
        plt.close()
