import mlflow
import mlflow.xgboost

import numpy as np
import pandas as pd
import xgboost as xgb
import constants as cons

from mlflow import MlflowClient
from datetime import datetime as dt
from mlflow.models import infer_signature

# the same local DB the sklearn model uses; set here so this module also works without importing skl_utils
mlflow.set_tracking_uri("sqlite:///mlflow.db")

# one row per candidate goalie per team-game; probabilities are normalized within each of these groups
_GROUP_KEYS = [cons.game_id_col, cons.team_name_col]


def init_model(random_state_in=None):
    '''
    Construct the XGBClassifier that scores how likely each candidate goalie is to start a team's game.

    Parameters:
    random_state_in (int, optional): Seed for reproducibility. Defaults to None.

    Returns:
    xgb.XGBClassifier: The unfitted model.
    '''

    return xgb.XGBClassifier(
        objective='binary:logistic',
        n_estimators=500,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        eval_metric='logloss',
        random_state=random_state_in,
        n_jobs=-1,
    )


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


def walk_forward_validate(actual_df, feature_list, random_state_in=42):
    '''
    Train on all seasons before season N and validate on season N, for every season after the first.

    Parameters:
    actual_df (pd.DataFrame): Candidate rows for completed games, with the label column filled in.
    feature_list (list): Feature column names to train on.
    random_state_in (int, optional): Seed for the models. Defaults to 42.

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

        val_model = init_model(random_state_in)
        val_model.fit(train_df[feature_list].astype('float64'), train_df[label])
        probs = val_model.predict_proba(val_df[feature_list].astype('float64'))[:, 1]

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
    X_all, y_all = covered_df[feature_list].astype('float64'), covered_df[label]
    final_model = init_model(random_state_in=42)
    final_model.fit(X_all, y_all)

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

            # object-typed columns avoid an MLflow signature failure with pandas' string column index
            X_log = X_all.copy()
            X_log.columns = X_log.columns.astype(object)
            signature = infer_signature(X_log, final_model.predict_proba(X_log))
            mlflow_info = mlflow.xgboost.log_model(
                final_model,
                name='model',
                signature=signature,
                input_example=X_log.head(5),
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


def add_start_probabilities(start_goalie_df, model, feature_list=None):
    '''
    Score every candidate row with the trained model and store each goalie's chance of starting the team's game.

    Parameters:
    start_goalie_df (pd.DataFrame): One row per candidate goalie per team-game with the model features.
    model (xgb.XGBClassifier): The fitted model returned by model_train.
    feature_list (list, optional): Feature column names the model was trained on. Defaults to cons.start_goalie_model_features.

    Returns:
    pd.DataFrame: start_goalie_df with cons.start_goalie_prob_col added. Probabilities sum to 1 within each team-game.
        Completed games are scored in-sample, since the final model trains on them. The label column is filled with
        the probability for unplayed games, so call this after training; model_train treats a non-null label as completed.
    '''

    if feature_list is None:
        feature_list = cons.start_goalie_model_features

    raw = model.predict_proba(start_goalie_df[feature_list].astype('float64'))[:, 1]
    prob = pd.Series(raw, index=start_goalie_df.index)
    start_goalie_df[cons.start_goalie_prob_col] = prob / prob.groupby([start_goalie_df[key] for key in _GROUP_KEYS]).transform('sum')

    # unplayed games have no label yet, so fill it with the predicted start probability
    label = cons.start_goalie_label_col
    start_goalie_df[label] = start_goalie_df[label].fillna(start_goalie_df[cons.start_goalie_prob_col])

    return start_goalie_df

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
