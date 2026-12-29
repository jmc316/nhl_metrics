import json
from functools import cache

import numpy as np
import pandas as pd
import constants as cons
import utils.player_feat_utils as pl_ut

from utils.file_utils import csvSave
from schedule import load_sched_df_features


def player_features_update(data_df_in=None, verbose=False, player_value_formula=None):
    '''
    Add all player features to data_df_in (or a freshly loaded feature set if empty).

    Parameters:
    data_df_in (pd.DataFrame, optional): Input data frame containing game data. Defaults to an empty DataFrame.
    verbose (bool, optional): Whether to print verbose output. Defaults to False.
    player_value_formula (str, optional): Formula to compute player value. Defaults to None.

    Returns:
    pd.DataFrame: Updated data frame with player features added.
    list: List of player features added.
    '''

    if data_df_in is None:
        data_df_in = pd.DataFrame()

    if data_df_in.empty:
        data_df = load_sched_df_features(feat_set_label='player')
    else:
        data_df = data_df_in[cons.player_feature_cols]

    # add player-based features
    player_features = ['lineup_strength']

    # features to add in the future
    # future_features = []

    # windows to perform rolling calculations over for certain features
    # windows = [4, 7]

    player_df = pl_ut.load_player_df()

    # if verbose: print(f'\tComputing Player values...')
    player_df = pl_ut.compute_player_value(player_df, formula=player_value_formula)

    for feature in player_features:

        # if verbose: print(f'\tAdding {feature}...')

        if feature == 'lineup_strength':
            data_df = lineup_strength(data_df, player_df)
            # data_df[cons.lineup_strength_per60_col.format(pre='rel')] = data_df[cons.lineup_strength_per60_col.format(pre='home')] - data_df[cons.lineup_strength_per60_col.format(pre='away')]
            data_df[cons.lineup_strength_col.format(pre='rel')] = data_df[cons.lineup_strength_col.format(pre='home')] - data_df[cons.lineup_strength_col.format(pre='away')]
            data_df = data_df.drop([cons.lineup_strength_col.format(pre='home'), cons.lineup_strength_col.format(pre='away')], axis=1)

    if data_df_in.empty:
        print(f'Writing player features...')
        for season in data_df[cons.season_name_col].unique():
            data_df_season = data_df.loc[data_df[cons.season_name_col] == season].copy()
            csvSave(data_df_season, cons.player_features_folder, cons.player_features_filename.format(season=season))

    return data_df, player_features


def lineup_strength(data_df, player_df, decay=0.7):
    '''
    Add each matchup's home/away lineup strength as the sum of each player's as-of value.

    Parameters:
    data_df (pd.DataFrame): Input data frame containing game data.
    player_df (pd.DataFrame): Data frame containing per-game player stats.
    decay (float): Geometric weight base per season of age; the most recent prior season has weight 1.

    Returns:
    pd.DataFrame: Updated data frame with home/away lineup strength columns added.
    '''

    # Precompute each player's prior-season values once so every matchup can be scored with a
    # direct lookup instead of re-filtering the full player history for each lineup member.
    seasons = player_df[cons.season_name_col].to_numpy()
    values = player_df['value'].to_numpy(dtype=float)
    player_histories = {}
    for player_id, indices in player_df.groupby('playerId', sort=False).indices.items():
        indices = indices[np.argsort(seasons[indices])]
        player_histories[player_id] = seasons[indices], values[indices]

    @cache
    def get_asof_value(player_id, season_label):
        history = player_histories.get(player_id)
        if history is None:
            return pl_ut.DEFAULT_VALUE

        # only consider seasons strictly before season_label, to avoid leaking future data
        player_seasons, player_values = history
        prior_idx = np.searchsorted(player_seasons, season_label, side='left')
        if prior_idx == 0:
            return pl_ut.DEFAULT_VALUE

        weights = [decay ** (prior_idx - 1 - i) for i in range(prior_idx)]
        return np.average(player_values[:prior_idx], weights=weights)

    @cache
    def score_lineup(season_label, lineup):
        strength = 0
        for player in json.loads(lineup):
            strength += get_asof_value(player, season_label)
        return strength

    for side, lineup_col in (('home', cons.home_lineup_col), ('away', cons.away_lineup_col)):
        data_df[lineup_col] = data_df[lineup_col].fillna('[]')
        data_df[cons.lineup_strength_col.format(pre=side)] = [
            score_lineup(season_label, lineup)
            for season_label, lineup in zip(data_df[cons.season_name_col], data_df[lineup_col])
        ]

    return data_df