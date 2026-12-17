import os
import json
import numpy as np
import pandas as pd
import xgboost as xgb
import constants as cons
import xgoals.xgoal as xg
import xgoals.xgoal_xgb as xgx

RESULTS_DIR = os.path.dirname(os.path.abspath(__file__))
MAX_ROUNDS = 800
METRICS = ['log_loss', 'auc', 'brier', 'calibration_error', 'xg_ratio']

# stage 1: tree size and learning rate; stage 2: regularization and sampling around the stage 1 winner
STAGE1_SPACE = {
    'max_depth': [3, 4, 5, 6, 7],
    'min_child_weight': [10, 20, 30, 50, 80, 120],
    'learning_rate': [0.05, 0.1],
}
STAGE2_SPACE = {
    'subsample': [0.5, 0.7, 0.8, 0.9, 1.0],
    'colsample_bytree': [0.5, 0.7, 0.8, 0.9, 1.0],
    'gamma': [0, 0.5, 1, 2, 5],
    'reg_lambda': [1, 3, 10, 20],
    'reg_alpha': [0, 0.1, 0.5, 2],
}


def complete_seasons(shot_df):
    '''Seasons with nearly a full set of shots; a partial current season is left out of tuning.'''
    counts = shot_df.groupby(cons.season_name_col).size()
    return sorted(counts[counts >= 0.8 * counts.median()].index)


def build_folds(shot_df, feature_list, seasons):
    '''Walk-forward folds (train on earlier seasons, validate on the next) with their DMatrix objects built once.'''
    label = cons.xgoal_label_col
    folds = []
    for i in range(1, len(seasons)):
        train_df = xgx.modelable_rows(shot_df[shot_df[cons.season_name_col].isin(seasons[:i])])
        val_df = xgx.modelable_rows(shot_df[shot_df[cons.season_name_col] == seasons[i]])
        design = xgx.XGoalModel()
        design.feature_list = list(feature_list)
        folds.append({
            'val_season': seasons[i],
            'dtrain': xgb.DMatrix(design._design(train_df, fit=True), label=train_df[label].to_numpy()),
            'dval': xgb.DMatrix(design._design(val_df), label=val_df[label].to_numpy()),
            'columns': design.columns,
            'label': val_df[label].to_numpy(),
            'baseline_rate': train_df[label].mean(),
        })
    return folds


def evaluate_config(folds, params):
    '''
    Train one booster per fold with the given params and find the round count with the lowest average validation log loss.

    Parameters:
    folds (list): Output of build_folds.
    params (dict): Booster parameters that override xgoal_xgb defaults.

    Returns:
    dict: The params, best_rounds and the shot-weighted fold metrics at that round count.
    '''

    boosters, curves = [], []
    for fold in folds:
        result = {}
        booster = xgb.train({**xgx._BOOSTER_PARAMS, **params, 'monotone_constraints': xgx.monotone_constraints(fold['columns'])},
                            fold['dtrain'], MAX_ROUNDS, evals=[(fold['dval'], 'val')], evals_result=result, verbose_eval=False)
        boosters.append(booster)
        curves.append(np.array(result['val']['logloss']))

    weights = np.array([len(fold['label']) for fold in folds])
    best_rounds = int(np.argmin(np.average(curves, axis=0, weights=weights)) + 1)

    fold_metrics = [xgx.xgoal_metrics(fold['label'], booster.predict(fold['dval'], iteration_range=(0, best_rounds)), fold['baseline_rate'])
                    for fold, booster in zip(folds, boosters)]
    totals = {metric: float(np.average([m[metric] for m in fold_metrics], weights=weights)) for metric in METRICS}

    return {'params': params, 'best_rounds': best_rounds, **totals, 'fold_log_losses': [m['log_loss'] for m in fold_metrics]}


def sample_configs(space, n_configs, seed, base_params=None):
    '''Random distinct configs from the space, each layered on top of base_params.'''
    rng = np.random.default_rng(seed)
    configs, seen = [], set()
    n_possible = int(np.prod([len(values) for values in space.values()]))
    while len(configs) < min(n_configs, n_possible):
        config = {name: values[rng.integers(len(values))] for name, values in space.items()}
        key = tuple(sorted(config.items()))
        if key not in seen:
            seen.add(key)
            configs.append({**(base_params or {}), **config})
    return configs


def run_stage(folds, configs, stage_name):
    '''Evaluate every config, save the results ranked by log loss and return them.'''
    results = []
    for n, params in enumerate(configs, start=1):
        result = evaluate_config(folds, params)
        results.append(result)
        print(f"[{stage_name} {n}/{len(configs)}] {params} rounds={result['best_rounds']} log_loss={result['log_loss']:.5f} "
              f"auc={result['auc']:.4f} cal_err={result['calibration_error']:.4f} xg_ratio={result['xg_ratio']:.3f}")

    results.sort(key=lambda r: r['log_loss'])
    with open(os.path.join(RESULTS_DIR, f'xgoal_search_{stage_name}.json'), 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(pd.DataFrame([{**r['params'], 'rounds': r['best_rounds'], **{m: r[m] for m in METRICS}} for r in results]).head(10).to_string())

    return results


def holdout_check(shot_df, feature_list, seasons, holdout_season, params, n_rounds):
    '''Score a config on a season that was not used for tuning, training on all the tuning seasons.'''
    label = cons.xgoal_label_col
    train_df = xgx.modelable_rows(shot_df[shot_df[cons.season_name_col].isin(seasons)])
    val_df = xgx.modelable_rows(shot_df[shot_df[cons.season_name_col] == holdout_season])
    model = xgx.XGoalModel(n_rounds=n_rounds, params=params).fit(train_df, feature_list)
    return xgx.xgoal_metrics(val_df[label], model.predict_proba(val_df), train_df[label].mean())


def tune_xgoal_model(n_stage1=24, n_stage2=24, seed=42):
    '''
    Two-stage random search of the xG XGBoost parameters, scored by walk-forward validation log loss. The most recent
    complete season is held out of the search and used once to compare the tuned parameters with the current defaults.
    '''

    shot_df = xg.load_xgoal_features()
    feature_list = cons.xgoal_model_features
    seasons = complete_seasons(shot_df)
    tune_seasons, holdout_season = seasons[:-1], seasons[-1]
    print(f'Tuning on {tune_seasons}, holdout {holdout_season}')

    folds = build_folds(shot_df, feature_list, tune_seasons)

    default = evaluate_config(folds, {})
    print(f"Defaults: rounds={default['best_rounds']} log_loss={default['log_loss']:.5f}")

    stage1 = run_stage(folds, sample_configs(STAGE1_SPACE, n_stage1, seed), 'stage1')
    stage2 = run_stage(folds, sample_configs(STAGE2_SPACE, n_stage2, seed + 1, base_params=stage1[0]['params']), 'stage2')
    best = min([default, *stage1, *stage2], key=lambda r: r['log_loss'])

    print('\nHoldout season check:')
    default_holdout = holdout_check(shot_df, feature_list, tune_seasons, holdout_season, {}, xgx._N_ROUNDS)
    best_holdout = holdout_check(shot_df, feature_list, tune_seasons, holdout_season, best['params'], best['best_rounds'])
    for name, metrics in [('default', default_holdout), ('tuned', best_holdout)]:
        print(f"{name}: " + ' '.join(f'{m}={metrics[m]:.5f}' for m in METRICS))

    summary = {'best_params': best['params'], 'best_rounds': best['best_rounds'], 'cv_log_loss': best['log_loss'],
               'default_cv_log_loss': default['log_loss'], 'holdout_season': holdout_season,
               'holdout_default': default_holdout, 'holdout_tuned': best_holdout}
    with open(os.path.join(RESULTS_DIR, 'xgoal_search_best.json'), 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nBest params: {best['params']}, n_rounds={best['best_rounds']}")

    return summary


if __name__ == '__main__':
    tune_xgoal_model()
