import sys
import numpy as np
import pandas as pd
import constants as cons

from features.feat_team import compute_elo_ratings
from param_tuning.tuning_common import (feature_df, raw_df, feature_list, fold_aucs, rel_corsi, rel_xg, rel_pk,
                                        rel_save, rel_games, rel_lineup)

windows = [3, 5, 10, 15, 20, 30, 40]
save_windows = [1, 3, 5, 10, 15, 25]
games_days = [3, 5, 7, 10, 14]
decay_values = [0.2, 0.35, 0.5, 0.7, 0.85, 1.0]

base_df = compute_elo_ratings(feature_df)  # current default Elo constants

# (feature column in model, candidate values, function producing the replacement column, current value)
experiments = [
    (cons.corsi_per_n_col.format(pre='rel', n=5), windows, rel_corsi, 5),
    (cons.xgoal_per_n_col.format(pre='rel', n=5), windows, rel_xg, 5),
    (cons.xgoal_per_n_col.format(pre='rel', n=20), windows, rel_xg, 20),
    (cons.pk_per_n_col.format(pre='rel', n=5), windows, rel_pk, 5),
    (cons.pk_per_n_col.format(pre='rel', n=20), windows, rel_pk, 20),
    ('ev_' + cons.save_per_n_col.format(pre='rel', n=3), save_windows, lambda d, n: rel_save(d, n, 'ev'), 3),
    ('pp_' + cons.save_per_n_col.format(pre='rel', n=3), save_windows, lambda d, n: rel_save(d, n, 'pp'), 3),
    (cons.games_played_n_days_col.format(pre='rel', n=7), games_days, rel_games, 7),
    (cons.lineup_strength_col.format(pre='rel'), decay_values, rel_lineup, 0.7),
]

# optional filter: python -m param_tuning.window_tuning lineup
if len(sys.argv) > 1:
    experiments = [e for e in experiments if sys.argv[1] in e[0]]

base_auc = np.mean(fold_aucs(base_df, feature_list))
print(f'baseline: auc={base_auc:.4f}', flush=True)

rows = []
for col, values, fn, current in experiments:
    assert col in feature_list, col
    for v in values:
        trial = base_df.copy()
        trial[col] = fn(raw_df, v).to_numpy()
        aucs = fold_aucs(trial, feature_list)
        rows.append({'feature': col, 'value': v, 'is_current': v == current, 'auc': np.mean(aucs), 'std': np.std(aucs)})
        print(f'{col} = {v}: auc={np.mean(aucs):.4f} (delta {np.mean(aucs) - base_auc:+.4f})', flush=True)

res = pd.DataFrame(rows)
res.to_csv('param_tuning/window_tuning_results.csv', index=False)
print(res.sort_values(['feature', 'auc'], ascending=[True, False]).to_string())
