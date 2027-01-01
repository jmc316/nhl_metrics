'''
The three lineup features for the sklearn game model, each home minus away: RAPM, finishing and goalie talent.

Run from the project root with `python -m rapm.features`, after `python -m rapm.build_stints`, to fit RAPM and
save each player's monthly values.
'''

import os

import numpy as np
import pandas as pd
import constants as cons
import torch_nn.player_ridge as pr
import utils.player_feat_utils as pl_ut

from schedule import load_sched_df
from utils.file_utils import csvSave
from rapm.build_stints import player_names
from rapm.model import RapmData, load_stints
from rapm.talent import load_shots, finishing_scores, goalie_scores

PRIOR_SECS = 500 * 60  # average ice time each player's RAPM is shrunk with
HALFLIFE_DAYS = 365


def load_lineups(games_df):
    '''Every scheduled game's lineups with each player's ice time expected before the game.'''
    player_df = pl_ut.load_player_df()
    goalie_ids = set(player_df.loc[player_df['position'] == 'goalie', 'playerId'])
    game_dates = games_df.drop_duplicates('gameId').set_index('gameId')['gameDate']
    sched_df = load_sched_df()
    sched_df = sched_df.assign(gameDate=sched_df[cons.game_id_col].map(game_dates)).dropna(
        subset=['gameDate', cons.home_lineup_col, cons.away_lineup_col])
    lineups = pr.add_pregame_features(pr.lineup_rows(sched_df, goalie_ids), pr.player_states(games_df))

    return sched_df, lineups


def rapm_scores(lineups, ratings):
    '''
    Home minus away net RAPM, each side averaged by expected 5v5 ice time.

    Parameters:
    lineups (pd.DataFrame): gameId, gameDate, side, playerId and expected_toi_5v5 rows.
    ratings (pd.DataFrame): Output of RapmData.ratings.

    Returns:
    pd.Series: One value per gameId; NaN in months without ratings.
    '''

    month = lineups['gameDate'].str[:7]
    keys = pd.MultiIndex.from_arrays([month, lineups['playerId']])
    net = ratings.set_index(['month', 'playerId'])['net'].reindex(keys).to_numpy()
    # players without history are average
    net = np.where(month.isin(ratings['month']), np.nan_to_num(net), np.nan)

    toi = lineups['expected_toi_5v5']
    keys = [lineups[cons.game_id_col], lineups['side']]
    weighted = pd.Series(net * toi.to_numpy(), index=lineups.index)
    sides = weighted.groupby(keys).sum(min_count=1).div(toi.groupby(keys).sum()).unstack('side')

    return (sides['home'] - sides['away']).rename('rapm')


def game_features(games_df, ratings):
    '''
    Build the three features from information available before each game.

    Parameters:
    games_df (pd.DataFrame): Player-game table rows.
    ratings (pd.DataFrame): Output of RapmData.ratings.

    Returns:
    pd.DataFrame: rapm, finishing and goalie per gameId.
    '''

    sched_df, lineups = load_lineups(games_df)
    shots = load_shots(games_df)

    return pd.concat([rapm_scores(lineups, ratings), finishing_scores(games_df, shots, lineups),
                      goalie_scores(shots, sched_df)], axis=1)


def main():
    ratings = RapmData(load_stints()).ratings(PRIOR_SECS, HALFLIFE_DAYS)
    ratings.insert(2, 'name', ratings['playerId'].map(player_names(pr.load_player_games())))
    os.makedirs(cons.rapm_ratings_folder, exist_ok=True)
    csvSave(ratings, cons.rapm_ratings_folder, cons.rapm_ratings_filename)


if __name__ == '__main__':
    main()
