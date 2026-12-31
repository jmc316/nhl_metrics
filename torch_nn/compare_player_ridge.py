'''
Compare the sklearn game model with the player ridge lineup score added to, or replacing, rel_lineup_strength.
Run with `python -m torch_nn.compare_player_ridge`; nothing is logged to MLflow.
'''

import numpy as np
import pandas as pd
import constants as cons
import utils.skl_utils as sklu
import torch_nn.player_ridge as pr

from sklearn.metrics import roc_auc_score, log_loss, mean_squared_error
from features.features import feature_data_load
from torch_nn.compare_lineup_ridge import SEEDS, walk_forward_probs

RIDGE_COL = 'rel_lineup_ridge'
NEUTRAL_COL = 'rel_lineup_ridge_neutral'
STRENGTH_COL = cons.lineup_strength_col.format(pre='rel')


def report_player_fit(player_rows):
    '''Print how well ridge predicts the player-game target, next to a constant-zero prediction.'''
    rows = player_rows[player_rows['ridge_pred'].notna() & (player_rows[pr.WEIGHT_COL] > 0)]
    actual, weights = rows[pr.TARGET_COL], rows[pr.WEIGHT_COL]
    ridge = mean_squared_error(actual, rows['ridge_pred'], sample_weight=weights)
    zero = mean_squared_error(actual, np.zeros(len(rows)), sample_weight=weights)
    print(f'\nPlayer-game fit over {len(rows)} rows: weighted RMSE {np.sqrt(ridge):.5f} '
          f'(predicting zero {np.sqrt(zero):.5f}), R^2 {1 - ridge / zero:.5f}')


def main():
    scores, player_rows = pr.ridge_game_scores()
    report_player_fit(player_rows)
    neutral_scores, _ = pr.ridge_game_scores(neutral_context=True)

    data_df, feature_list = sklu.preprocess_feature_data(feature_data_load())
    data_df = data_df[data_df[cons.home_team_win_col].notna()].sort_values(
        [cons.game_id_col, cons.starttime_est_col, cons.home_team_name_col])
    data_df[RIDGE_COL] = data_df[cons.game_id_col].map(scores)
    data_df[NEUTRAL_COL] = data_df[cons.game_id_col].map(neutral_scores)
    # games before ridge has any history get a neutral score, so every variant trains on the same games
    print(f'Games without a ridge score (set to 0): {int(data_df[RIDGE_COL].isna().sum())}')
    data_df[[RIDGE_COL, NEUTRAL_COL]] = data_df[[RIDGE_COL, NEUTRAL_COL]].fillna(0)

    base_feats = [feat for feat in feature_list if feat != STRENGTH_COL]
    variants = {
        'current': feature_list,
        'add ridge': feature_list + [RIDGE_COL],
        'replace with ridge': base_feats + [RIDGE_COL],
        'add neutral ridge': feature_list + [NEUTRAL_COL],
        'replace with neutral': base_feats + [NEUTRAL_COL],
        'no lineup feature': base_feats,
    }

    val_seasons = sorted(data_df[cons.season_name_col].unique())[1:]
    val_df = data_df[data_df[cons.season_name_col].isin(val_seasons)]
    actual = val_df[cons.home_team_win_col].astype(int).to_numpy()
    season = val_df[cons.season_name_col].to_numpy()

    def weighted_auc(probs, idx):
        parts = [(roc_auc_score(actual[rows], probs[rows]), len(rows))
                 for rows in (idx[season[idx] == name] for name in val_seasons)]
        return np.average([auc for auc, _ in parts], weights=[games for _, games in parts])

    every_game = np.arange(len(val_df))
    # seed 42 alone matches val_tot_auc; the seed average is less noisy
    for label, seeds in (('seed 42', [42]), (f'average of seeds {SEEDS}', SEEDS)):
        probs = {name: walk_forward_probs(data_df, feats, val_seasons, seeds).loc[val_df.index].to_numpy()
                 for name, feats in variants.items()}

        print(f'\n=== {label}: {len(val_df)} games ===')
        print(pd.DataFrame({name: {
            **{f'auc_{s}': roc_auc_score(actual[season == s], p[season == s]) for s in val_seasons},
            'auc_weighted': weighted_auc(p, every_game),
            'log_loss': log_loss(actual, p),
        } for name, p in probs.items()}).T.round(5).to_string())

    # paired bootstrap on the seed average; positive means better AUC than the current features
    rng = np.random.default_rng(42)
    samples = [rng.integers(0, len(val_df), len(val_df)) for _ in range(1000)]
    current = np.array([weighted_auc(probs['current'], idx) for idx in samples])
    print('\nWeighted AUC change vs current (95% bootstrap interval, seed average):')
    for name in list(variants)[1:]:
        diff = np.array([weighted_auc(probs[name], idx) for idx in samples]) - current
        change = weighted_auc(probs[name], every_game) - weighted_auc(probs['current'], every_game)
        low, high = np.percentile(diff, [2.5, 97.5])
        print(f'{name:>20}: {change:+.5f}  [{low:+.5f}, {high:+.5f}]')


if __name__ == '__main__':
    main()
