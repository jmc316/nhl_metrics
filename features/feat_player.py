import json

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
    player_histories = {}
    for player_id, group in player_df.groupby('playerId', sort=False):
        group = group.sort_values(by=cons.season_name_col, ascending=True)
        player_histories[player_id] = {
            cons.season_name_col: group[cons.season_name_col].to_numpy(),
            'value': group['value'].to_numpy(dtype=float),
            'value_per60': group['value_per60'].to_numpy(dtype=float),
        }

    asof_cache = {}

    def get_asof_value(player_id, season_label):

        # cache repeated (player, season) lookups since the same lineup often recurs across games
        cache_key = (player_id, season_label)
        if cache_key in asof_cache:
            return asof_cache[cache_key]

        history = player_histories.get(player_id)
        if history is None:
            asof_cache[cache_key] = (pl_ut.DEFAULT_VALUE_PER60, pl_ut.DEFAULT_VALUE)
            return asof_cache[cache_key]

        # only consider seasons strictly before season_label, to avoid leaking future data
        seasons = history[cons.season_name_col]
        prior_idx = np.searchsorted(seasons, season_label, side='left')
        prior_value_per60 = history['value_per60'][:prior_idx]
        prior_values = history['value'][:prior_idx]

        if len(prior_value_per60) == 0:
            asof_cache[cache_key] = (pl_ut.DEFAULT_VALUE_PER60, pl_ut.DEFAULT_VALUE)
            return asof_cache[cache_key]

        weights = [decay ** (len(prior_values) - 1 - i) for i in range(len(prior_values))]
        value_per60 = np.average(prior_value_per60, weights=weights)
        value = np.average(prior_values, weights=weights)
        asof_cache[cache_key] = (value_per60, value)
        return asof_cache[cache_key]

    # for every matchup, compute the sum value of each lineup's player values based off a weighted average of each player's previous season's value and value_per60
    home_lineup_strengths_per60 = []
    away_lineup_strengths_per60 = []
    home_lineup_strengths = []
    away_lineup_strengths = []

    data_df.loc[data_df[cons.home_lineup_col].isnull(), cons.home_lineup_col] = '[]'
    data_df.loc[data_df[cons.away_lineup_col].isnull(), cons.away_lineup_col] = '[]'

    # parse each lineup's JSON once per row (vectorized column op) instead of inside the per-row loop
    home_lineups = data_df[cons.home_lineup_col].map(json.loads)
    away_lineups = data_df[cons.away_lineup_col].map(json.loads)

    for season_label, home_lineup, away_lineup in zip(data_df[cons.season_name_col], home_lineups, away_lineups):

        home_strength_per60 = 0
        away_strength_per60 = 0
        home_strength = 0
        away_strength = 0

        for player in home_lineup:
            value_per60, value = get_asof_value(player, season_label)
            home_strength_per60 += value_per60 if value_per60 is not None else 0
            home_strength += value if value is not None else 0

        for player in away_lineup:
            value_per60, value = get_asof_value(player, season_label)
            away_strength_per60 += value_per60 if value_per60 is not None else 0
            away_strength += value if value is not None else 0

        home_lineup_strengths_per60.append(home_strength_per60)
        away_lineup_strengths_per60.append(away_strength_per60)
        home_lineup_strengths.append(home_strength)
        away_lineup_strengths.append(away_strength)

    # data_df[cons.lineup_strength_per60_col.format(pre='home')] = home_lineup_strengths_per60
    # data_df[cons.lineup_strength_per60_col.format(pre='away')] = away_lineup_strengths_per60
    data_df[cons.lineup_strength_col.format(pre='home')] = home_lineup_strengths
    data_df[cons.lineup_strength_col.format(pre='away')] = away_lineup_strengths

    return data_df