'''
Compare the sklearn game model with and without the lineup ridge score and the lineup change score
(tonight's lineups against each team's previous 10). Run with `python compare_lineup_ridge.py`.
'''

import numpy as np
import pandas as pd
import constants as cons
import torch_nn.lineup_ridge as lr
import utils.skl_utils as sklu
import utils.player_feat_utils as pl_ut

from sklearn.metrics import accuracy_score, roc_auc_score, log_loss, brier_score_loss
from features.features import feature_data_load

RIDGE_COL = 'rel_lineup_ridge'
CHANGE_COL = 'rel_lineup_change'
SEEDS = [42, 7, 123]


def walk_forward_probs(data_df, feature_list, val_seasons, seeds=SEEDS):
    '''Seed-averaged home-win probabilities, training only on seasons before each validation season.'''
    probs = pd.Series(np.nan, index=data_df.index)
    for season in val_seasons:
        train_df = data_df[data_df[cons.season_name_col] < season]
        val_df = data_df[data_df[cons.season_name_col] == season]
        seed_probs = []
        for seed in seeds:
            model = sklu.init_model(random_state_in=seed)
            model.fit(train_df[feature_list], train_df[cons.home_team_win_col])
            seed_probs.append(model.predict_proba(val_df[feature_list])[:, 1])
        probs.loc[val_df.index] = np.mean(seed_probs, axis=0)

    return probs


def load_comparison_data():
    '''
    Load completed games with the sklearn features plus the walk-forward ridge and lineup change scores.

    Returns:
    tuple: (data_df, feature_list) with the current model's feature names.
    '''

    ridge_df = lr.load_model_data(pl_ut.load_player_df())
    ridge_df[RIDGE_COL] = lr.walk_forward_predict(ridge_df, lr.FEATURE_COLS)
    change_df = lr.lineup_change_features(ridge_df, pl_ut.load_player_df())
    ridge_df[CHANGE_COL] = lr.walk_forward_predict(ridge_df, lr.FEATURE_COLS, apply_df=change_df)

    data_df, feature_list = sklu.preprocess_feature_data(feature_data_load())
    data_df = data_df[data_df[cons.home_team_win_col].notna()]
    data_df = data_df.merge(ridge_df[[cons.game_id_col, RIDGE_COL, CHANGE_COL]], on=cons.game_id_col,
                            how='left', validate='one_to_one')

    # the first season has no ridge weights, so it gets neutral scores to avoid losing training data
    first_season = data_df[cons.season_name_col].min()
    data_df.loc[data_df[cons.season_name_col] == first_season, [RIDGE_COL, CHANGE_COL]] = 0.0
    missing = int(data_df[RIDGE_COL].isna().sum())
    if missing:
        print(f'Dropping {missing} games without a ridge score.')
        data_df = data_df.dropna(subset=[RIDGE_COL])

    return data_df, feature_list


def main():
    data_df, feature_list = load_comparison_data()
    # start where both ridge scores have real training values
    val_seasons = sorted(data_df[cons.season_name_col].unique())[2:]

    base_feats = [feat for feat in feature_list if feat != cons.lineup_strength_col.format(pre='rel')]
    variants = {
        'current': feature_list,
        '+ ridge': feature_list + [RIDGE_COL],
        '+ change': feature_list + [CHANGE_COL],
        '+ ridge + change': feature_list + [RIDGE_COL, CHANGE_COL],
        'no lineup': base_feats,
        'ridge only': base_feats + [RIDGE_COL],
        'change only': base_feats + [CHANGE_COL],
        'ridge + change only': base_feats + [RIDGE_COL, CHANGE_COL],
    }

    val_df = data_df[data_df[cons.season_name_col].isin(val_seasons)]
    actual = val_df[cons.home_team_win_col]
    # games where tonight's lineups differ most from recent ones
    size = val_df[CHANGE_COL].abs()
    big_change = (size >= size.quantile(0.8)).to_numpy()
    game_losses, results, season_results = {}, [], []
    for name, feats in variants.items():
        print(f'Scoring variant: {name}...')
        probs = walk_forward_probs(data_df, feats, val_seasons).loc[val_df.index].to_numpy()
        game_losses[name] = -(actual * np.log(probs) + (1 - actual) * np.log(1 - probs)).to_numpy()
        results.append({'variant': name, 'log_loss': log_loss(actual, probs),
                        'brier': brier_score_loss(actual, probs), 'auc': roc_auc_score(actual, probs),
                        'accuracy': accuracy_score(actual, probs > 0.5),
                        'big_change_log_loss': log_loss(actual[big_change], probs[big_change])})
        for season in val_seasons:
            mask = (val_df[cons.season_name_col] == season).to_numpy()
            season_results.append({'variant': name, 'season': season, 'games': int(mask.sum()),
                                   'log_loss': log_loss(actual[mask], probs[mask]),
                                   'auc': roc_auc_score(actual[mask], probs[mask])})

    season_df = pd.DataFrame(season_results)
    print('\nAUC by season:')
    print(season_df.pivot(index='season', columns='variant', values='auc').T.round(5).to_string())
    # same season-size weighting as val_tot_auc in model_train
    print('\nSeason-weighted AUC:')
    weighted = season_df.groupby('variant', sort=False).apply(
        lambda group: np.average(group['auc'], weights=group['games']), include_groups=False)
    print(weighted.round(5).to_string())

    print(f'\nWalk-forward results over {len(val_df)} games ({val_seasons[0]} to {val_seasons[-1]}), '
          f'{big_change.sum()} with a big lineup change:')
    print(pd.DataFrame(results).set_index('variant').round(5).to_string())
    print('\nLog loss by season:')
    print(pd.DataFrame(season_results).pivot(index='season', columns='variant', values='log_loss').round(5).to_string())

    # paired bootstrap over games: negative means better than the current features
    rng = np.random.default_rng(42)
    samples = rng.integers(0, len(val_df), size=(5000, len(val_df)))
    print('\nLog loss change vs current (95% bootstrap interval):')
    for name in variants:
        if name == 'current':
            continue
        diff = game_losses[name] - game_losses['current']
        low, high = np.percentile(diff[samples].mean(axis=1), [2.5, 97.5])
        print(f'{name:>20}: {diff.mean():+.5f}  [{low:+.5f}, {high:+.5f}]')


if __name__ == '__main__':
    main()
