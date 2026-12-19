import logging
import warnings
import mlflow
import mlflow.pyfunc

import numpy as np
import pandas as pd
import xgboost as xgb
import constants as cons

from mlflow import MlflowClient
from datetime import datetime as dt
from mlflow.models import infer_signature
from utils.mlflow_utils import suppress_dependency_mismatch_warning
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

# the same local DB the other models use
mlflow.set_tracking_uri("sqlite:///mlflow.db")

# the CloudPickle/signature-validation messages are expected for a custom python_model object
logging.getLogger('mlflow.pyfunc').setLevel(logging.ERROR)
suppress_dependency_mismatch_warning()

_BOOSTER_PARAMS = {
    'objective': 'binary:logistic',
    'eval_metric': 'logloss',
    'max_depth': 4,
    'learning_rate': 0.05,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'min_child_weight': 30,
    'n_jobs': -1,
    'seed': 42,
}
_N_ROUNDS = 400
_MONOTONE_DECREASING = ['distance'] # xG must not rise as the shot gets farther from the net
_champion_cache = {}


def modelable_rows(df):
    '''Shots the xG model is trained and scored on: unblocked shots at a goalie in net.'''
    return df[(df['is_empty_net'] == 0) & (df['is_blocked'] == 0)]


def monotone_constraints(columns):
    '''XGBoost monotone_constraints string for the model columns: -1 for features xG must not increase with, else 0.'''
    return '(' + ','.join('-1' if col in _MONOTONE_DECREASING else '0' for col in columns) + ')'


class XGoalModel(mlflow.pyfunc.PythonModel):
    '''
    Gradient-boosted probability that an unblocked shot is a goal. Categorical features are one-hot encoded with the
    columns seen in training, so categories the model has not seen are scored as all zeros.
    '''

    def __init__(self, n_rounds=_N_ROUNDS, params=None):
        self.n_rounds = n_rounds
        self.params = {**_BOOSTER_PARAMS, **(params or {})}
        self.feature_list = []
        self.columns = []
        self.booster = None

    def _design(self, df, fit=False):
        '''One-hot encoded float matrix of the features, aligned to the training columns.'''
        categorical = [col for col in cons.xgoal_categorical_features if col in self.feature_list]
        # float32 keeps the encoded matrices and DMatrix inputs lightweight and consistent.
        x = pd.get_dummies(df[self.feature_list], columns=categorical, dtype='float32')
        if fit:
            self.columns = list(x.columns)
        return x.reindex(columns=self.columns, fill_value=0.0).astype('float32')

    def fit(self, df, feature_list, label=cons.xgoal_label_col):
        '''Trains the booster on the modelable shots of df.'''
        self.feature_list = list(feature_list)
        df = modelable_rows(df)
        dtrain = xgb.DMatrix(self._design(df, fit=True), label=df[label].to_numpy())
        self.booster = xgb.train({**self.params, 'monotone_constraints': monotone_constraints(self.columns)}, dtrain, self.n_rounds)
        return self

    def predict_proba(self, df):
        '''Goal probability of every row of df.'''
        return self.booster.predict(xgb.DMatrix(self._design(df)))

    @property
    def feature_importances_(self):
        '''Normalized gain importance of each model column.'''
        gains = self.booster.get_score(importance_type='gain')
        gains = np.array([gains.get(name, 0.0) for name in self.columns])
        return gains / gains.sum()

    def get_params(self):
        return {**self.params, 'n_estimators': self.n_rounds, 'monotone_decreasing': str(_MONOTONE_DECREASING)}

    def predict(self, context, model_input: pd.DataFrame) -> pd.Series:
        '''MLflow entry point: the input holds the feature columns.'''
        return pd.Series(self.predict_proba(model_input), index=model_input.index)


def xgoal_metrics(label, probs, baseline_rate):
    '''
    Score predicted goal probabilities.

    Parameters:
    label (array-like): 1 for goals, 0 otherwise.
    probs (array-like): Predicted goal probability of each shot.
    baseline_rate (float): Goal rate of the training shots, used as the constant-probability baseline.

    Returns:
    dict: n_shots, log_loss, baseline_log_loss, auc, brier, calibration_error (shot-weighted mean absolute gap between
        mean predicted and actual goal rate across quantile bins of predicted xG) and xg_ratio (total xG / total goals).
    '''

    label = np.asarray(label)
    probs = np.clip(np.asarray(probs, dtype=float), 1e-6, 1 - 1e-6)

    bins = pd.qcut(probs, cons.xgoal_n_calibration_bins, duplicates='drop')
    calibration = pd.DataFrame({'p': probs, 'y': label}).groupby(bins, observed=True).agg(p=('p', 'mean'), y=('y', 'mean'), n=('y', 'size'))

    return {
        'n_shots': len(label),
        'log_loss': log_loss(label, probs, labels=[0, 1]),
        'baseline_log_loss': log_loss(label, np.full(len(label), baseline_rate), labels=[0, 1]),
        'auc': roc_auc_score(label, probs),
        'brier': brier_score_loss(label, probs),
        'calibration_error': np.average((calibration['p'] - calibration['y']).abs(), weights=calibration['n']),
        'xg_ratio': probs.sum() / label.sum(),
    }


def walk_forward_validate(actual_df, feature_list):
    '''
    Train on all seasons before season N and validate on season N, for every season after the first.

    Parameters:
    actual_df (pd.DataFrame): Shots with the label column filled in and a seasonName column.
    feature_list (list): Feature column names to train on.

    Returns:
    tuple: (fold_results_df, totals) where totals are the fold metrics weighted by the number of validation shots.
    '''

    seasons = sorted(actual_df[cons.season_name_col].unique())
    if len(seasons) < 2:
        raise ValueError('Walk-forward validation needs at least two seasons of shots.')

    label = cons.xgoal_label_col
    fold_results = []
    modelable_df = modelable_rows(actual_df)
    # Split once and reuse each season frame for both training and validation folds.
    season_frames = {
        season: season_df
        for season, season_df in modelable_df.groupby(cons.season_name_col, sort=False)
    }
    for i in range(1, len(seasons)):
        train_df = pd.concat([season_frames[season] for season in seasons[:i]], ignore_index=True)
        val_df = season_frames[seasons[i]]

        val_model = XGoalModel().fit(train_df, feature_list)
        metrics = xgoal_metrics(val_df[label], val_model.predict_proba(val_df), train_df[label].mean())
        fold_results.append({
            'train_seasons': seasons[:i],
            'val_season': seasons[i],
            'n_train': len(train_df),
            **metrics,
        })

    fold_results_df = pd.DataFrame(fold_results)

    totals = {metric: np.average(fold_results_df[metric], weights=fold_results_df['n_shots'])
              for metric in ['log_loss', 'baseline_log_loss', 'auc', 'brier', 'calibration_error', 'xg_ratio']}

    return fold_results_df, totals


def out_of_fold_xgoals(shot_df, feature_list=None):
    '''
    Predict each season's shots with a model trained on every other season, so a shot's xG never comes from a model
    that saw that season's goals. This keeps goals above expected a fair skill measure.

    Parameters:
    shot_df (pd.DataFrame): Shots with the features, the label and a seasonName column.
    feature_list (list, optional): Feature column names to use. Defaults to cons.xgoal_model_features.

    Returns:
    pd.Series: xG of each shot, indexed like shot_df. NaN for shots the model does not score (empty net, blocked).
    '''

    if feature_list is None:
        feature_list = cons.xgoal_model_features

    seasons = sorted(shot_df[cons.season_name_col].unique())
    if len(seasons) < 2:
        raise ValueError('Out-of-fold xG needs at least two seasons of shots.')

    xg = pd.Series(np.nan, index=shot_df.index, name=cons.xgoal_prob_col)
    modelable_df = modelable_rows(shot_df)
    # Cache season splits so holdout predictions do not repeatedly filter the full shot table.
    season_frames = {
        season: season_df
        for season, season_df in modelable_df.groupby(cons.season_name_col, sort=False)
    }
    for season in seasons:
        # Leave the current season out so its shots are never used to train their own xG values.
        train_df = pd.concat([season_frames[other] for other in seasons if other != season], ignore_index=True)
        model = XGoalModel().fit(train_df, feature_list)
        season_df = season_frames[season]
        xg.loc[season_df.index] = model.predict_proba(season_df)

    return xg


def model_train(shot_df, feature_list=None, save_model=True):
    '''
    Train and validate the expected goals XGBoost model with a walk-forward approach season-by-season.

    Parameters:
    shot_df (pd.DataFrame): Output of update_xgoal_features for several seasons, including the is_empty_net and
        is_blocked flags, the seasonName column and the cons.xgoal_label_col label.
    feature_list (list, optional): Feature column names to use. Defaults to cons.xgoal_model_features.
    save_model (bool, optional): Whether to log and register the trained model in MLflow. Defaults to True.

    Returns:
    XGoalModel: The final model trained on all seasons.
    '''

    if feature_list is None:
        feature_list = cons.xgoal_model_features

    actual_df = shot_df.sort_values(by=[cons.season_name_col, cons.game_id_col, 'sortOrder']).copy()
    last_season = actual_df[cons.season_name_col].max()

    fold_results_df, totals = walk_forward_validate(actual_df, feature_list)
    print('\nValidation Set Results:')
    print(fold_results_df)
    print(f"Baseline (league goal rate) Log Loss: {totals['baseline_log_loss']:.4f}")
    print(f"Avg Model Validation Log Loss:        {totals['log_loss']:.4f}")
    print(f"Avg Model Validation AUC:             {totals['auc']:.4f}")
    print(f"Avg Model Validation Brier:           {totals['brier']:.4f}")
    print(f"Avg Calibration Error:                {totals['calibration_error']:.4f}")
    print(f"Avg xG / Goals:                       {totals['xg_ratio']:.4f}")

    print('\nFinalizing model data...')
    final_df = modelable_rows(actual_df)
    final_model = XGoalModel().fit(final_df, feature_list)

    if save_model:
        # pass the experiment explicitly; mlflow.set_experiment would redirect the other models' runs
        experiment = mlflow.get_experiment_by_name(cons.xgoal_experiment_name)
        experiment_id = experiment.experiment_id if experiment else mlflow.create_experiment(cons.xgoal_experiment_name)

        with mlflow.start_run(experiment_id=experiment_id, run_name=f'trn_{last_season}_{dt.now().strftime("%Y%m%d")}'):
            mlflow.set_tag('data_through', last_season)
            mlflow.log_dict({'features': feature_list}, 'features.json')

            for _, fold in fold_results_df.iterrows():
                step = int(fold['val_season'][:4])
                for metric in ['log_loss', 'auc', 'brier', 'calibration_error', 'xg_ratio', 'n_shots']:
                    mlflow.log_metric(f'val_{metric}', fold[metric], step=step)
            mlflow.log_metrics({f'val_tot_{metric}': value for metric, value in totals.items()})

            mlflow.log_table(pd.DataFrame({
                'feature': final_model.columns,
                'importance': final_model.feature_importances_,
            }).sort_values('importance', ascending=False), 'feature_importance.json')

            model_input = final_df[feature_list].copy()
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', message='Hint: Inferred schema contains integer column')
                signature = infer_signature(model_input, final_model.predict_proba(final_df))
                mlflow_info = mlflow.pyfunc.log_model(
                    name='model',
                    python_model=final_model,
                    signature=signature,
                    input_example=model_input.head(5),
                    registered_model_name=cons.xgoal_mlflow_model_name,
                )

            # only promote the new version to champion if it passes the sanity check
            promote, promote_reason = should_promote(totals['log_loss'], totals['baseline_log_loss'])
            mlflow.set_tag('promoted', str(promote).lower())
            mlflow.set_tag('promotion_reason', promote_reason)
            if promote:
                MlflowClient().set_registered_model_alias(cons.xgoal_mlflow_model_name, cons.mlflow_champion_alias,
                                                          mlflow_info.registered_model_version)
            print(f'\nModel version {mlflow_info.registered_model_version} {"promoted to" if promote else "NOT promoted to"} '
                  f'{cons.mlflow_champion_alias}: {promote_reason}')

            mlflow.log_params({key: value for key, value in final_model.get_params().items() if value is not None})

    return final_model


def load_champion_model():
    '''
    Load the champion xG model from MLflow so it can predict without retraining. The loaded model is cached by version.

    Returns:
    XGoalModel: The champion model.
    '''

    version = MlflowClient().get_model_version_by_alias(cons.xgoal_mlflow_model_name, cons.mlflow_champion_alias).version
    if version not in _champion_cache:
        _champion_cache.clear()
        _champion_cache[version] = mlflow.pyfunc.load_model(
            f'models:/{cons.xgoal_mlflow_model_name}/{version}').unwrap_python_model()
    return _champion_cache[version]


def get_champion_validation_metrics():
    '''
    Look up the validation metrics logged by the training run of the current champion xG model.

    Returns:
    dict or None: The champion's 'version' and 'val_tot_log_loss' (None if missing), or None if no champion exists.
    '''

    client = MlflowClient()
    try:
        champion = client.get_model_version_by_alias(cons.xgoal_mlflow_model_name, cons.mlflow_champion_alias)
    except mlflow.exceptions.MlflowException:
        return None

    run_metrics = client.get_run(champion.run_id).data.metrics
    return {'version': champion.version, 'val_tot_log_loss': run_metrics.get('val_tot_log_loss')}


def should_promote(new_log_loss, baseline_log_loss):
    '''
    Sanity check for promoting a newly trained model version to champion. It blocks models that cannot beat the
    constant league goal rate or that are much worse than the current champion.

    Parameters:
    new_log_loss (float): The new version's weighted validation log loss.
    baseline_log_loss (float): Weighted validation log loss of predicting the league goal rate for every shot.

    Returns:
    tuple: (promote (bool), reason (str))
    '''

    champion = get_champion_validation_metrics()
    if champion is None:
        return True, 'no existing champion'

    if new_log_loss >= baseline_log_loss:
        return False, f'validation log loss {new_log_loss:.4f} does not beat the baseline {baseline_log_loss:.4f}'

    champion_log_loss = champion['val_tot_log_loss']
    if champion_log_loss is not None and new_log_loss > champion_log_loss * (1 + cons.promotion_max_log_loss_increase):
        return False, (f'validation log loss {new_log_loss:.4f} is more than {cons.promotion_max_log_loss_increase:.0%} '
                       f'worse than champion version {champion["version"]} ({champion_log_loss:.4f})')

    return True, 'passed sanity check'
