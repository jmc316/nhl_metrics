import numpy as np
import constants as cons
import utils.player_feat_utils as pl_ut

from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from features.features import feature_data_load
from features.feat_team import prevN_corsi, prevN_xgoal, add_pkper, _add_game_xgoal_shares
from features.feat_goalie import save_per_n, load_goalie_df
from features.feat_schedule import games_played_last_n_days
from features.feat_player import lineup_strength
from utils.skl_utils import preprocess_feature_data

SEEDS = [42, 7]

# raw_df keeps the unprocessed columns the feature functions need; feature_df is the model-ready frame
loaded_df = feature_data_load()
raw_df = loaded_df.copy(deep=True)
feature_df, feature_list = preprocess_feature_data(loaded_df)
feature_df = feature_df.sort_values(cons.starttime_est_col, kind='stable').reset_index(drop=True)
raw_df = raw_df.sort_values(cons.starttime_est_col, kind='stable').reset_index(drop=True)
assert (feature_df[cons.starttime_est_col] == raw_df[cons.starttime_est_col]).all()
seasons = sorted(feature_df[cons.season_name_col].unique())

goalie_df = load_goalie_df()
player_df = pl_ut.compute_player_value(pl_ut.load_player_df())


def fold_aucs(df, feats, folds=None, seeds=SEEDS):
    '''Expanding-window AUC per validation season (index into `seasons`), averaged over seeds.'''
    folds = range(1, len(seasons)) if folds is None else folds
    aucs = []
    for i in folds:
        train_df = df[df[cons.season_name_col].isin(seasons[:i])]
        val_df = df[(df[cons.season_name_col] == seasons[i]) & df[cons.home_team_win_col].notna()]
        per_seed = []
        for seed in seeds:
            model = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
            model.fit(train_df[feats], train_df[cons.home_team_win_col])
            per_seed.append(roc_auc_score(val_df[cons.home_team_win_col], model.predict_proba(val_df[feats])[:, 1]))
        aucs.append(np.mean(per_seed))
    return aucs


def rel_corsi(df, n):
    out = df.copy()
    for side, team_col in (('home', cons.home_team_name_col), ('away', cons.away_team_name_col)):
        out = prevN_corsi(out, backfill=True, target_col=f'_{side}', team_col=team_col, n=n)
    return (out['_home'] - out['_away']).where(out[['_home', '_away']].notna().all(axis=1))


def rel_xg(df, n):
    out = _add_game_xgoal_shares(df.drop(columns=['home_xg', 'away_xg', '_home_xg_per', '_away_xg_per']), 'all')
    out = prevN_xgoal(out, '_home', cons.home_team_name_col, n)
    out = prevN_xgoal(out, '_away', cons.away_team_name_col, n)
    return (out['_home'] - out['_away']).where(out[['_home', '_away']].notna().all(axis=1))


def rel_pk(df, n):
    out = add_pkper(df.copy(), cons.home_team_name_col, n)
    out = add_pkper(out, cons.away_team_name_col, n)
    return out[cons.pk_per_n_col.format(pre='home', n=n)] - out[cons.pk_per_n_col.format(pre='away', n=n)]


def rel_save(df, n, filt):
    out = save_per_n(df.copy(), goalie_df, 'home', n, filt=filt)
    out = save_per_n(out, goalie_df, 'away', n, filt=filt)
    pre = f'{filt}_' if filt else ''
    return out[pre + cons.save_per_n_col.format(pre='home', n=n)] - out[pre + cons.save_per_n_col.format(pre='away', n=n)]


def rel_games(df, n):
    out = games_played_last_n_days(df.copy(), cons.home_team_name_col, n)
    out = games_played_last_n_days(out, cons.away_team_name_col, n)
    return out[cons.games_played_n_days_col.format(pre='home', n=n)] - out[cons.games_played_n_days_col.format(pre='away', n=n)]


def rel_lineup(df, decay):
    out = lineup_strength(df.copy(), player_df, decay=decay)
    return out[cons.lineup_strength_col.format(pre='home')] - out[cons.lineup_strength_col.format(pre='away')]
