import itertools
import numpy as np
import pandas as pd
import constants as cons

from features.feat_team import compute_elo_ratings
from param_tuning.tuning_common import (feature_df, raw_df, feature_list, seasons, fold_aucs, rel_corsi, rel_xg,
                                        rel_pk, rel_save, rel_games, rel_lineup)

N_SAMPLES = 60
rng = np.random.default_rng(0)

# one entry per tunable constant: (model feature column, candidate values, function building the column)
space = {
    'corsi_n': (cons.corsi_per_n_col.format(pre='rel', n=5), [3, 5, 10, 15, 20, 30], rel_corsi),
    'xg_short': (cons.xgoal_per_n_col.format(pre='rel', n=5), [3, 5, 10, 15], rel_xg),
    'xg_long': (cons.xgoal_per_n_col.format(pre='rel', n=20), [15, 20, 30, 40], rel_xg),
    'pk_short': (cons.pk_per_n_col.format(pre='rel', n=5), [3, 5, 10, 15], rel_pk),
    'pk_long': (cons.pk_per_n_col.format(pre='rel', n=20), [15, 20, 30, 40], rel_pk),
    'ev_save': ('ev_' + cons.save_per_n_col.format(pre='rel', n=3), [1, 3, 5, 10, 15], lambda d, n: rel_save(d, n, 'ev')),
    'pp_save': ('pp_' + cons.save_per_n_col.format(pre='rel', n=3), [1, 3, 5, 10, 15], lambda d, n: rel_save(d, n, 'pp')),
    'games_days': (cons.games_played_n_days_col.format(pre='rel', n=7), [3, 5, 7, 10, 14], rel_games),
    'decay': (cons.lineup_strength_col.format(pre='rel'), [0.35, 0.5, 0.7, 0.85, 1.0], rel_lineup),
}
elo_space = {'k': [4, 6, 10, 14, 20], 'ha': [0, 25, 50, 75, 100], 'rg': [0.25, 0.5, 0.75, 1.0]}

# 'old' is what the project used before tuning (Elo 6/25/0.75, lineup weights favouring the OLDEST seasons,
# which is the same as new-style decay 1/0.7); 'new' is the current defaults after the Elo change and weighting fix
OLD = {'k': 6, 'ha': 25, 'rg': 0.75, 'corsi_n': 5, 'xg_short': 5, 'xg_long': 20, 'pk_short': 5, 'pk_long': 20,
       'ev_save': 3, 'pp_save': 3, 'games_days': 7, 'decay': 1 / 0.7}
NEW = {**OLD, 'k': 10, 'ha': 100, 'rg': 0.5, 'decay': 0.7}

col_cache, elo_cache = {}, {}


def build(cfg):
    key = (cfg['k'], cfg['ha'], cfg['rg'])
    if key not in elo_cache:
        elo_cache[key] = compute_elo_ratings(feature_df.copy(), k=key[0], home_advantage=key[1],
                                             season_regress_factor=key[2])[cons.elo_rat_col.format(pre='rel')].to_numpy()
    df = feature_df.copy()
    df[cons.elo_rat_col.format(pre='rel')] = elo_cache[key]
    for name, (col, _, fn) in space.items():
        if (name, cfg[name]) not in col_cache:
            col_cache[(name, cfg[name])] = fn(raw_df, cfg[name]).to_numpy()
        df[col] = col_cache[(name, cfg[name])]
    return df


n_folds = len(seasons)
tune_folds = list(range(1, n_folds - 1))
holdout_fold = [n_folds - 1]
n_holdout = int(((feature_df[cons.season_name_col] == seasons[-1]) & feature_df[cons.home_team_win_col].notna()).sum())
print(f'tune folds: {[seasons[i] for i in tune_folds]}; holdout: {seasons[-1]} ({n_holdout} completed games)', flush=True)

candidates = {'old': OLD, 'new': NEW}
for s in range(N_SAMPLES):
    candidates[f'rand{s}'] = {**{k: int(rng.choice(v)) if k != 'rg' else float(rng.choice(v)) for k, v in elo_space.items()},
                              **{n: (float(rng.choice(v)) if n == 'decay' else int(rng.choice(v)))
                                 for n, (_, v, _) in space.items()}}

rows = []
for name, cfg in candidates.items():
    df = build(cfg)
    rows.append({'name': name, 'tune_auc': np.mean(fold_aucs(df, feature_list, tune_folds)), **cfg})
    print(f"{name}: tune_auc={rows[-1]['tune_auc']:.4f}", flush=True)

res = pd.DataFrame(rows).sort_values('tune_auc', ascending=False).reset_index(drop=True)
res.to_csv('param_tuning/joint_search_results.csv', index=False)
pd.set_option('display.width', 250)
print(res.head(10).to_string())

best_name = res.loc[~res['name'].isin(['old', 'new']), 'name'].iloc[0]
print(f'best random config: {best_name}')

# final check: more seeds, every fold, plus the held-out season the search never saw
many_seeds = [1, 2, 3, 4, 5]
print('\nfinal comparison (5 seeds):')
report = {}
for name in ['old', 'new', best_name]:
    df = build(candidates[name])
    all_aucs = fold_aucs(df, feature_list, seeds=many_seeds)
    hold = fold_aucs(df, feature_list, holdout_fold, many_seeds)[0]
    report[name] = all_aucs
    print(f'{name}: per-fold={np.round(all_aucs, 4).tolist()} mean_all_folds={np.mean(all_aucs):.4f} holdout={hold:.4f}', flush=True)
for name in ['new', best_name]:
    diff = np.array(report[name]) - np.array(report['old'])
    print(f'{name} - old per-fold diff: {np.round(diff, 4).tolist()} mean={diff.mean():+.4f}')
