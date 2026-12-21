import numpy as np
import pandas as pd
import constants as cons

from sklearn.metrics import roc_auc_score
from features.features import feature_data_load
from features.feat_team import compute_elo_ratings
from utils.skl_utils import preprocess_feature_data
from sklearn.ensemble import RandomForestClassifier


k_values = [4, 6, 10, 14, 20]
home_adv_values = [0, 25, 50, 75, 100]
regress_values = [0.25, 0.5, 0.75, 1.0]

feature_df = feature_data_load()
feature_df, feature_list = preprocess_feature_data(feature_df)
feature_df = feature_df.sort_values(cons.starttime_est_col).reset_index(drop=True)

seasons = sorted(feature_df[cons.season_name_col].unique())
rel_col = cons.elo_rat_col.format(pre='rel')
results = []

for k in k_values:
    for ha in home_adv_values:
        for rg in regress_values:
            # Elo is strictly chronological and only uses pre-game ratings, so one pass over all games
            # gives the same values per game as recomputing it for each fold
            elo_df = compute_elo_ratings(feature_df.copy(), k=k, home_advantage=ha, season_regress_factor=rg)
            fold_aucs = []
            elo_aucs = []

            for i in range(1, len(seasons)):
                train_df = elo_df[elo_df[cons.season_name_col].isin(seasons[:i])]
                val_df = elo_df[elo_df[cons.season_name_col] == seasons[i]]
                val_df = val_df[val_df[cons.home_team_win_col].notna()]

                model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
                model.fit(train_df[feature_list], train_df[cons.home_team_win_col])
                probs = model.predict_proba(val_df[feature_list])[:, 1]

                fold_aucs.append(roc_auc_score(val_df[cons.home_team_win_col], probs))
                elo_aucs.append(roc_auc_score(val_df[cons.home_team_win_col], val_df[rel_col]))

            results.append({
                'k': k,
                'home_advantage': ha,
                'regress': rg,
                'avg_auc': np.mean(fold_aucs),
                'std_auc': np.std(fold_aucs),
                'elo_only_auc': np.mean(elo_aucs),
            })
            print(f"k={k}, ha={ha}, regress={rg}: model_auc={np.mean(fold_aucs):.4f}, elo_only_auc={np.mean(elo_aucs):.4f}", flush=True)

results_df = pd.DataFrame(results).sort_values('avg_auc', ascending=False)
pd.set_option('display.width', 200)
print(results_df.head(15))
print(results_df.sort_values('elo_only_auc', ascending=False).head(10))
results_df.to_csv('elo_grid_results.csv', index=False)
