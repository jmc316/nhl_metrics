'''
The three lineup features for the sklearn game model, each home minus away: RAPM, finishing and goalie talent.

Run from the project root with `python -m rapm.features` (or `python daily_update.py talent-data`) to add new games
to the player-game table and stints, then refit RAPM and save each player's monthly values.
'''

import glob
import os
from functools import lru_cache

import numpy as np
import pandas as pd
import constants as cons
import torch_nn.player_ridge as pr
import torch_nn.build_player_game_table as player_game_table
import utils.player_feat_utils as pl_ut

from rapm import build_stints
from utils.file_utils import csvSave
from rapm.model import RapmData, load_stints
from rapm.talent import load_shots, finishing_scores, goalie_scores

PRIOR_SECS = 500 * 60  # average ice time each player's RAPM is shrunk with
HALFLIFE_DAYS = 365
FEATURE_COLS = [cons.rapm_col, cons.finishing_col, cons.goalie_talent_col]


def rapm_scores(lineups, ratings):
    '''
    Home minus away net RAPM, each side averaged by expected 5v5 ice time.

    Parameters:
    lineups (pd.DataFrame): gameId, gameDate, side, playerId and expected_toi_5v5 rows.
    ratings (pd.DataFrame): Output of RapmData.ratings.

    Returns:
    pd.Series: One value per gameId; NaN before the first month with ratings.
    '''

    # upcoming games can be months past the latest fit, so each game uses the latest ratings up to its month
    months = np.sort(ratings['month'].unique().astype(str))
    position = np.searchsorted(months, lineups['gameDate'].str[:7].to_numpy(dtype=str), side='right') - 1
    keys = pd.MultiIndex.from_arrays([months[np.maximum(position, 0)], lineups['playerId']])
    net = ratings.set_index(['month', 'playerId'])['net'].reindex(keys).to_numpy()
    # players without history are average
    net = np.where(position >= 0, np.nan_to_num(net), np.nan)

    toi = lineups['expected_toi_5v5']
    keys = [lineups[cons.game_id_col], lineups['side']]
    weighted = pd.Series(net * toi.to_numpy(), index=lineups.index)
    sides = weighted.groupby(keys).sum(min_count=1).div(toi.groupby(keys).sum()).unstack('side')

    return (sides['home'] - sides['away']).rename('rapm')


@lru_cache(maxsize=1)
def _load_history(signature):
    '''Load what the features are computed from; signature changes whenever one of the saved files does.'''
    player_games = pr.load_player_games()
    ratings = pd.read_csv(os.path.join(cons.rapm_ratings_folder, cons.rapm_ratings_filename), dtype={'month': str})
    player_df = pl_ut.load_player_df()
    goalie_ids = set(player_df.loc[player_df['position'] == 'goalie', 'playerId'])

    return player_games, pr.player_states(player_games), load_shots(player_games), ratings, goalie_ids


def _file_signature():
    paths = [os.path.join(cons.rapm_ratings_folder, cons.rapm_ratings_filename)]
    for folder in (cons.player_game_table_folder, cons.xgoal_predictions_folder):
        paths.extend(sorted(glob.glob(f'{folder}*.csv')))
    if not os.path.exists(paths[0]):
        raise FileNotFoundError('No RAPM ratings; run `python daily_update.py talent-data`')

    return tuple((path, os.path.getmtime(path)) for path in paths)


def game_features(games_df):
    '''
    Build the three features from information available before each game, for played and upcoming games.

    Parameters:
    games_df (pd.DataFrame): Schedule rows with gameId (may be missing for projected games), local start time,
        lineups and the starting (or predicted) goalie ids.

    Returns:
    pd.DataFrame: FEATURE_COLS with games_df's index; 0 where there is nothing to compare.
    '''

    player_games, states, shots, ratings, goalie_ids = _load_history(_file_signature())

    played = player_games.drop_duplicates('gameId').set_index('gameId')['gameDate']
    sched_df = games_df.reset_index(drop=True)
    game_date = sched_df[cons.game_id_col].map(played).fillna(
        pd.to_datetime(sched_df[cons.starttime_est_col]).dt.strftime(cons.date_format_yyyy_mm_dd))
    # projected playoff games have no gameId, so the row position identifies each game
    sched_df = sched_df.assign(**{cons.game_id_col: np.arange(len(sched_df)), 'gameDate': game_date,
                                  cons.home_lineup_col: sched_df[cons.home_lineup_col].fillna('[]'),
                                  cons.away_lineup_col: sched_df[cons.away_lineup_col].fillna('[]')})
    lineups = pr.add_pregame_features(pr.lineup_rows(sched_df, goalie_ids), states)

    features = pd.concat([rapm_scores(lineups, ratings), finishing_scores(player_games, shots, lineups),
                          goalie_scores(shots, sched_df)], axis=1)
    features.columns = FEATURE_COLS

    return features.reindex(range(len(sched_df))).fillna(0).set_axis(games_df.index)


def save_ratings():
    '''Fit RAPM on all saved stints and save each player's monthly values.'''
    ratings = RapmData(load_stints()).ratings(PRIOR_SECS, HALFLIFE_DAYS)
    ratings.insert(2, 'name', ratings['playerId'].map(build_stints.player_names(pr.load_player_games())))
    os.makedirs(cons.rapm_ratings_folder, exist_ok=True)
    csvSave(ratings, cons.rapm_ratings_folder, cons.rapm_ratings_filename)


def update_talent_data():
    '''Add new games to the player-game table and stints, then refit the RAPM ratings.'''
    for season in player_game_table.data_seasons():
        player_game_table.build_season(season, incremental=True)
        build_stints.build_season(season, incremental=True)
    save_ratings()


if __name__ == '__main__':
    update_talent_data()
