'''
Drop each feature in turn, with and without the lineup ridge and change scores, and rank by
season-weighted AUC. Run with `python feature_ablation.py`.
'''

import numpy as np
import pandas as pd
import constants as cons
import torch_nn.compare_lineup_ridge as clr

from sklearn.metrics import roc_auc_score

SELECT_SEASONS = ['20232024', '20242025']
CHECK_SEASONS = ['20252026', '20262027']
N_BOOTSTRAP = 1000


def weighted_auc(season_values, actual, probs):
    '''Average per-season AUC weighted by games, as val_tot_auc is in model_train.'''
    total = 0.0
    for season in np.unique(season_values):
        mask = season_values == season
        total += roc_auc_score(actual[mask], probs[mask]) * mask.sum()

    return total / len(actual)


def main():
    data_df, feature_list = clr.load_comparison_data()
    strength_col = cons.lineup_strength_col.format(pre='rel')
    new_cols = [clr.RIDGE_COL, clr.CHANGE_COL]

    corr = data_df.loc[data_df[cons.season_name_col] > data_df[cons.season_name_col].min(),
                       feature_list + new_cols].corr()
    print('\nCorrelation with the lineup features:')
    print(corr[[strength_col] + new_cols].round(2).to_string())
    pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
    print('\nAll feature pairs with |correlation| >= 0.5:')
    print(pairs[pairs.abs() >= 0.5].sort_values(key=np.abs, ascending=False).round(2).to_string())

    bases = {
        'current': feature_list,
        'current + both': feature_list + new_cols,
        'both, no strength': [feat for feat in feature_list if feat != strength_col] + new_cols,
    }
    val_seasons = SELECT_SEASONS + CHECK_SEASONS
    val_df = data_df[data_df[cons.season_name_col].isin(val_seasons)]
    seasons = val_df[cons.season_name_col].to_numpy(dtype=str)
    actual = val_df[cons.home_team_win_col].to_numpy()

    all_probs, results, scored = {}, [], {}
    for base_name, feats in bases.items():
        for dropped in [None, *feats]:
            subset = [feat for feat in feats if feat != dropped]
            name = (base_name, dropped or '(nothing)')
            key = frozenset(subset)
            if key not in scored:
                print(f'Scoring {base_name}, dropping {dropped}...')
                probs = clr.walk_forward_probs(data_df, subset, val_seasons)
                scored[key] = probs.loc[val_df.index].to_numpy()
            all_probs[name] = scored[key]
            row = {'base': base_name, 'dropped': name[1], 'auc': weighted_auc(seasons, actual, scored[key])}
            for label, group in (('auc_select', SELECT_SEASONS), ('auc_check', CHECK_SEASONS)):
                mask = np.isin(seasons, group)
                row[label] = weighted_auc(seasons[mask], actual[mask], scored[key][mask])
            results.append(row)

    results_df = pd.DataFrame(results)
    current = results_df[(results_df['base'] == 'current') & (results_df['dropped'] == '(nothing)')].iloc[0]
    for col in ('auc', 'auc_select', 'auc_check'):
        results_df[f'{col}_change'] = results_df[col] - current[col]
    cols = ['base', 'dropped', 'auc', 'auc_change', 'auc_select_change', 'auc_check_change']
    print('\nAll variants, ranked on the selection seasons (changes are vs current):')
    ranked = results_df.sort_values('auc_select', ascending=False)
    print(ranked[cols].round(5).to_string(index=False))

    # resample games within each season to show how much an AUC gap moves by chance
    rng = np.random.default_rng(42)
    season_rows = [np.flatnonzero(seasons == season) for season in val_seasons]
    samples = [np.concatenate([rng.choice(rows, len(rows)) for rows in season_rows]) for _ in range(N_BOOTSTRAP)]
    current_probs = all_probs[('current', '(nothing)')]
    current_boot = np.array([weighted_auc(seasons[i], actual[i], current_probs[i]) for i in samples])
    print('\nAUC change vs current, 95% bootstrap interval (best 5 overall):')
    for _, row in results_df.sort_values('auc', ascending=False).head(5).iterrows():
        probs = all_probs[(row['base'], row['dropped'])]
        diff = np.array([weighted_auc(seasons[i], actual[i], probs[i]) for i in samples]) - current_boot
        low, high = np.percentile(diff, [2.5, 97.5])
        print(f"{row['base']} minus {row['dropped']}: {row['auc_change']:+.5f}  [{low:+.5f}, {high:+.5f}]")


if __name__ == '__main__':
    main()
