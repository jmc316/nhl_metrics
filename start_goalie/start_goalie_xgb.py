import logging
import warnings
import mlflow
import mlflow.pyfunc
import mlflow.xgboost

import numpy as np
import pandas as pd
import xgboost as xgb
import constants as cons

from mlflow import MlflowClient
from datetime import datetime as dt
from mlflow.models import infer_signature
from utils.mlflow_utils import suppress_dependency_mismatch_warning

# the same local DB the sklearn model uses; set here so this module also works without importing skl_utils
mlflow.set_tracking_uri("sqlite:///mlflow.db")

# one row per candidate goalie per team-game; probabilities are normalized within each of these groups
_GROUP_KEYS = [cons.game_id_col, cons.team_name_col]
# the CloudPickle/signature-validation messages are expected for a custom python_model object
logging.getLogger('mlflow.pyfunc').setLevel(logging.ERROR)
suppress_dependency_mismatch_warning()


_BOOSTER_PARAMS = {
    'max_depth': 5,
    'learning_rate': 0.05,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'min_child_weight': 5,
    'n_jobs': -1,
    'disable_default_eval_metric': 1,
}
_N_ROUNDS = 500
_champion_cache = {}


def _group_ids(df):
    '''Integer id of each row's team-game, numbered in order of first appearance.'''
    return pd.factorize(pd.MultiIndex.from_frame(df[_GROUP_KEYS]))[0]


def _softmax_objective(group_ids):
    '''Custom XGBoost objective: a softmax over each team-game's candidates, so exactly one goalie starts per game.'''
    n_groups = group_ids.max() + 1

    def objective(scores, dtrain):
        label = dtrain.get_label()
        group_max = np.full(n_groups, -np.inf)
        np.maximum.at(group_max, group_ids, scores)
        # Subtract each group's maximum so exponentiation stays finite without changing the softmax.
        exp = np.exp(scores - group_max[group_ids])
        prob = exp / np.bincount(group_ids, exp, n_groups)[group_ids]
        # XGBoost takes one Hessian value per row, so use the diagonal of the grouped Hessian.
        return prob - label, np.maximum(prob * (1 - prob), 1e-6)

    return objective


class BaggedSoftmaxModel(mlflow.pyfunc.PythonModel):
    '''
    Scores each candidate goalie's chance of starting the team's game. Each booster is trained with a softmax over
    the team-game's candidates, and the normalized probabilities are averaged across boosters trained with different seeds.
    '''

    def __init__(self, seeds=None, n_rounds=_N_ROUNDS):
        self.seeds = list(seeds) if seeds is not None else list(cons.start_goalie_bag_seeds)
        self.n_rounds = n_rounds
        self.feature_list = []
        self.boosters = []

    def fit(self, df, feature_list, label=cons.start_goalie_label_col):
        '''Trains one booster per seed on rows that are complete team-games with a label.'''
        self.feature_list = list(feature_list)
        # the objective needs each team-game's rows to be contiguous
        df = df.sort_values(_GROUP_KEYS, kind='stable')
        dtrain = xgb.DMatrix(df[self.feature_list].astype('float64'), label=df[label].to_numpy())
        objective = _softmax_objective(_group_ids(df))
        self.boosters = [xgb.train({**_BOOSTER_PARAMS, 'seed': seed}, dtrain, self.n_rounds, obj=objective) for seed in self.seeds]
        return self

    def predict_proba(self, df):
        '''Start probability of every row, summing to 1 within each team-game.'''
        dmatrix = xgb.DMatrix(df[self.feature_list].astype('float64'))
        keys = [df[key].to_numpy() for key in _GROUP_KEYS]
        probs = []
        for booster in self.boosters:
            margin = pd.Series(booster.predict(dmatrix, output_margin=True), index=df.index)
            exp = np.exp(margin - margin.groupby(keys).transform('max'))
            probs.append(exp / exp.groupby(keys).transform('sum'))
        return np.mean(probs, axis=0)

    @property
    def feature_importances_(self):
        '''Average normalized gain importance of each feature across the boosters.'''
        gains = np.array([[booster.get_score(importance_type='gain').get(name, 0.0) for name in self.feature_list]
                          for booster in self.boosters])
        gains = gains / gains.sum(axis=1, keepdims=True)
        return gains.mean(axis=0)

    def get_params(self):
        return {**_BOOSTER_PARAMS, 'objective': 'group_softmax', 'n_estimators': self.n_rounds, 'seeds': str(self.seeds)}

    def predict(self, context, model_input: pd.DataFrame) -> pd.Series:
        '''MLflow entry point: the input holds the features plus the gameId and teamName columns.'''
        return pd.Series(self.predict_proba(model_input), index=model_input.index)


def score_team_games(val_df, probs):
    '''
    Normalize candidate probabilities so they sum to 1 within each team-game.

    Parameters:
    val_df (pd.DataFrame): Candidate rows that were scored.
    probs (np.ndarray): Raw start probability for each row of val_df.

    Returns:
    pd.DataFrame: Keys, game type, label, baseline flag and the normalized probability 'p' for each candidate row.
    '''

    scored = val_df[_GROUP_KEYS + [cons.game_type_col, cons.start_goalie_label_col, cons.start_goalie_baseline_col]] \
        .reset_index(drop=True)
    scored['p'] = np.asarray(probs, dtype=float)
    scored['p'] = scored['p'] / scored.groupby(_GROUP_KEYS)['p'].transform('sum')

    return scored


def team_game_metrics(scored):
    '''
    Score normalized predictions at the team-game level.

    Parameters:
    scored (pd.DataFrame): Output of score_team_games.

    Returns:
    dict: n_games, top1_accuracy (the most likely candidate started), coverage (the real starter was a candidate),
        log_loss (of the real starter's probability, covered games only), baseline_top1_accuracy (the previous
        game's starter started again) and playoff_top1_accuracy (NaN without playoff games).
    '''

    label = cons.start_goalie_label_col
    groups = scored.groupby(_GROUP_KEYS)
    n_games = groups.ngroups

    top_pick = scored.loc[groups['p'].idxmax()]
    starters = scored.loc[scored[label] == 1]
    baseline_hits = starters[starters[cons.start_goalie_baseline_col] == 1]
    playoff_picks = top_pick.loc[top_pick[cons.game_type_col] == 3, label]

    return {
        'n_games': n_games,
        'top1_accuracy': top_pick[label].mean(),
        'coverage': len(starters) / n_games,
        'log_loss': -np.log(starters['p'].clip(lower=1e-6)).mean() if len(starters) else np.nan,
        'baseline_top1_accuracy': len(baseline_hits) / n_games,
        'playoff_top1_accuracy': playoff_picks.mean() if len(playoff_picks) else np.nan,
    }


def _covered_rows(df):
    '''Rows of games whose real starter the candidate rule listed; uncovered games would leak the label, so they are excluded.'''
    if cons.start_goalie_covered_col not in df.columns:
        return df
    return df[df[cons.start_goalie_covered_col] == 1]


def walk_forward_validate(actual_df, feature_list, seeds=None):
    '''
    Train on all seasons before season N and validate on season N, for every season after the first.

    Parameters:
    actual_df (pd.DataFrame): Candidate rows for completed games, with the label column filled in.
    feature_list (list): Feature column names to train on.
    seeds (list, optional): Seeds of the bagged boosters. Defaults to cons.start_goalie_bag_seeds.

    Returns:
    tuple: (fold_results_df, totals) where totals are the fold metrics weighted by the number of validation games.
    '''

    seasons = sorted(actual_df[cons.season_name_col].unique())
    if len(seasons) < 2:
        raise ValueError('Walk-forward validation needs at least two seasons of completed games.')

    label = cons.start_goalie_label_col
    fold_results = []
    for i in range(1, len(seasons)):
        train_df = _covered_rows(actual_df[actual_df[cons.season_name_col].isin(seasons[:i])])
        season_df = actual_df[actual_df[cons.season_name_col] == seasons[i]]
        val_df = _covered_rows(season_df)

        val_model = BaggedSoftmaxModel(seeds).fit(train_df, feature_list)
        probs = val_model.predict_proba(val_df)

        metrics = team_game_metrics(score_team_games(val_df, probs))
        # coverage is the share of all completed games whose starter the candidate rule found
        n_total, n_covered = season_df.groupby(_GROUP_KEYS).ngroups, metrics['n_games']
        metrics['coverage'] = n_covered / n_total
        # all-games log loss scores each missed game as if the model had given its real starter a small fixed probability
        metrics['log_loss_all_games'] = (metrics['log_loss'] * n_covered - (n_total - n_covered) * np.log(cons.start_goalie_miss_prob)) / n_total
        fold_results.append({
            'train_seasons': seasons[:i],
            'val_season': seasons[i],
            'n_train': len(train_df),
            **metrics,
        })

    fold_results_df = pd.DataFrame(fold_results)

    # a metric that is NaN for a fold (e.g. no playoff games) is left out of that metric's weighted average
    totals = {}
    for metric in ['top1_accuracy', 'coverage', 'log_loss', 'log_loss_all_games', 'baseline_top1_accuracy', 'playoff_top1_accuracy']:
        valid = fold_results_df[metric].notna()
        totals[metric] = np.average(fold_results_df.loc[valid, metric], weights=fold_results_df.loc[valid, 'n_games']) \
            if valid.any() else np.nan

    return fold_results_df, totals


def model_train(start_goalie_df, feature_list=None, save_model=True):
    '''
    Train and validate the starting goalie XGBoost model with a walk-forward approach season-by-season.

    Parameters:
    start_goalie_df (pd.DataFrame): One row per candidate goalie per team-game with the model features, the game keys
        (gameId, teamName), seasonName, gameType, startTimeEST and the cons.start_goalie_label_col label
        (1 for the goalie who started, 0 for other candidates, NaN for unplayed games).
    feature_list (list, optional): Feature column names to use. Defaults to cons.start_goalie_model_features.
    save_model (bool, optional): Whether to log and register the trained model in MLflow. Defaults to True.

    Returns:
    xgb.XGBClassifier: The final model trained on all completed games.
    '''

    if feature_list is None:
        feature_list = cons.start_goalie_model_features
    label = cons.start_goalie_label_col

    actual_df = start_goalie_df[start_goalie_df[label].notna()] \
        .sort_values(by=[cons.starttime_est_col, cons.game_id_col, cons.team_name_col]).copy()
    actual_df[label] = actual_df[label].astype(int)
    act_thrudate = str(actual_df[cons.starttime_est_col].dt.date.max()).replace('-', '')

    fold_results_df, totals = walk_forward_validate(actual_df, feature_list)
    print('\nValidation Set Results:')
    print(fold_results_df)
    print(f"Baseline (same starter as previous game) Top-1 Accuracy: {totals['baseline_top1_accuracy']:.4f}")
    print(f"Avg Model Validation Top-1 Accuracy:  {totals['top1_accuracy']:.4f}")
    print(f"Avg Model Validation Playoff Top-1:   {totals['playoff_top1_accuracy']:.4f}")
    print(f"Avg Candidate Coverage:               {totals['coverage']:.4f}")
    print(f"Avg Model Validation Log Loss:        {totals['log_loss']:.4f} (covered games only)")
    print(f"Avg Model Validation Log Loss (all):  {totals['log_loss_all_games']:.4f}")

    print('\nFinalizing model data...')
    covered_df = _covered_rows(actual_df)
    final_model = BaggedSoftmaxModel().fit(covered_df, feature_list)

    if save_model:
        # pass the experiment explicitly; mlflow.set_experiment would redirect the sklearn model's runs
        experiment = mlflow.get_experiment_by_name(cons.start_goalie_experiment_name)
        experiment_id = experiment.experiment_id if experiment else mlflow.create_experiment(cons.start_goalie_experiment_name)

        with mlflow.start_run(experiment_id=experiment_id, run_name=f'trn_{act_thrudate}_{dt.now().strftime("%Y%m%d")}'):
            mlflow.set_tag('data_through', act_thrudate)
            mlflow.log_dict({'features': feature_list}, 'features.json')

            for _, fold in fold_results_df.iterrows():
                step = int(fold['val_season'][:4])
                mlflow.log_metric('val_top1_accuracy', fold['top1_accuracy'], step=step)
                mlflow.log_metric('val_coverage', fold['coverage'], step=step)
                mlflow.log_metric('val_log_loss', fold['log_loss'], step=step)
                mlflow.log_metric('val_baseline_top1_accuracy', fold['baseline_top1_accuracy'], step=step)
                mlflow.log_metric('val_n_games', fold['n_games'], step=step)
            mlflow.log_metrics({f'val_tot_{metric}': value for metric, value in totals.items() if pd.notna(value)})

            mlflow.log_table(pd.DataFrame({
                'feature': feature_list,
                'importance': final_model.feature_importances_,
            }).sort_values('importance', ascending=False), 'feature_importance.json')

            # the model needs the game keys to group candidates, so they are part of the input signature
            model_input = covered_df[feature_list + _GROUP_KEYS].copy()
            model_input[feature_list] = model_input[feature_list].astype('float64')
            model_input.columns = model_input.columns.astype(object)
            # game_id is an int key that is never missing at inference, so the integer-column hint doesn't apply
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', message='Hint: Inferred schema contains integer column')
                signature = infer_signature(model_input, final_model.predict_proba(covered_df))
                mlflow_info = mlflow.pyfunc.log_model(
                    name='model',
                    python_model=final_model,
                    signature=signature,
                    input_example=model_input.head(5),
                    registered_model_name=cons.start_goalie_mlflow_model_name,
                )

            # only promote the new version to champion if it passes the sanity check
            promote, promote_reason = should_promote(totals['log_loss'], totals['top1_accuracy'], totals['baseline_top1_accuracy'])
            mlflow.set_tag('promoted', str(promote).lower())
            mlflow.set_tag('promotion_reason', promote_reason)
            if promote:
                MlflowClient().set_registered_model_alias(cons.start_goalie_mlflow_model_name, cons.mlflow_champion_alias,
                                                          mlflow_info.registered_model_version)
            print(f'\nModel version {mlflow_info.registered_model_version} {"promoted to" if promote else "NOT promoted to"} '
                  f'{cons.mlflow_champion_alias}: {promote_reason}')

            mlflow.log_params({key: value for key, value in final_model.get_params().items() if value is not None})

    return final_model


def add_start_probabilities(start_goalie_df, model, feature_list=None, future_probs=None):
    '''
    Score every candidate row with the trained model and store each goalie's chance of starting the team's game.

    Parameters:
    start_goalie_df (pd.DataFrame): One row per candidate goalie per team-game with the model features.
    model: The fitted model returned by model_train.
    feature_list (list, optional): Feature column names the model was trained on. Defaults to cons.start_goalie_model_features.
    future_probs (pd.Series, optional): Simulated start probabilities of unplayed candidate rows, indexed like
        start_goalie_df. They replace the single-step model probabilities of those rows.

    Returns:
    pd.DataFrame: start_goalie_df with cons.start_goalie_prob_col added. Probabilities sum to 1 within each team-game.
        Completed games are scored in-sample, since the final model trains on them. The label column is filled with
        the probability for unplayed games, so call this after training; model_train treats a non-null label as completed.
    '''

    if feature_list is None:
        feature_list = cons.start_goalie_model_features

    raw = model.predict_proba(start_goalie_df)
    start_goalie_df[cons.start_goalie_prob_col] = np.asarray(raw, dtype='float64')
    if future_probs is not None:
        start_goalie_df.loc[future_probs.index, cons.start_goalie_prob_col] = future_probs

    # unplayed games have no label yet, so fill it with the predicted start probability
    label = cons.start_goalie_label_col
    start_goalie_df[label] = start_goalie_df[label].fillna(start_goalie_df[cons.start_goalie_prob_col])

    return start_goalie_df

def load_champion_model():
    '''
    Load the champion starting goalie model from MLflow so it can predict without retraining. The loaded model is
    cached by version, since the playoff simulations request it once per simulated season.

    Returns:
    BaggedSoftmaxModel: The champion model.
    '''

    version = MlflowClient().get_model_version_by_alias(cons.start_goalie_mlflow_model_name, cons.mlflow_champion_alias).version
    if version not in _champion_cache:
        _champion_cache.clear()
        _champion_cache[version] = mlflow.pyfunc.load_model(
            f'models:/{cons.start_goalie_mlflow_model_name}/{version}').unwrap_python_model()
    return _champion_cache[version]


def get_champion_validation_metrics():
    '''
    Look up the validation metrics logged by the training run of the current champion starting goalie model.

    Returns:
    dict or None: The champion's 'version' and 'val_tot_log_loss' (None if missing), or None if no champion exists.
    '''

    client = MlflowClient()
    try:
        champion = client.get_model_version_by_alias(cons.start_goalie_mlflow_model_name, cons.mlflow_champion_alias)
    except mlflow.exceptions.MlflowException:
        return None

    run_metrics = client.get_run(champion.run_id).data.metrics
    return {'version': champion.version, 'val_tot_log_loss': run_metrics.get('val_tot_log_loss')}


def should_promote(new_log_loss, new_accuracy, baseline_accuracy):
    '''
    Sanity check for promoting a newly trained model version to champion. It blocks models that cannot beat the
    "same starter as the previous game" baseline or that are much worse than the current champion.

    Parameters:
    new_log_loss (float): The new version's weighted validation log loss.
    new_accuracy (float): The new version's weighted validation top-1 accuracy.
    baseline_accuracy (float): Weighted validation top-1 accuracy of picking the previous game's starter.

    Returns:
    tuple: (promote (bool), reason (str))
    '''

    champion = get_champion_validation_metrics()
    if champion is None:
        return True, 'no existing champion'

    if new_accuracy <= baseline_accuracy:
        return False, f'validation top-1 accuracy {new_accuracy:.4f} does not beat the baseline {baseline_accuracy:.4f}'

    champion_log_loss = champion['val_tot_log_loss']
    if champion_log_loss is not None and new_log_loss > champion_log_loss * (1 + cons.promotion_max_log_loss_increase):
        return False, (f'validation log loss {new_log_loss:.4f} is more than {cons.promotion_max_log_loss_increase:.0%} '
                       f'worse than champion version {champion["version"]} ({champion_log_loss:.4f})')

    return True, 'passed sanity check'
