'''
Finishing and goaltending talent: how far a shooter or goalie has beaten xG in earlier games, shrunk toward
average.
'''

import numpy as np
import pandas as pd
import constants as cons
import torch_nn.player_ridge as pr

from utils.file_utils import csvLoad

FINISHING_PRIOR_XG = 80  # goals of xG a shooter is shrunk with
FINISHING_HALFLIFE_DAYS = 1460
GOALIE_PRIOR_SHOTS = 2000  # shots faced a goalie is shrunk with
GOALIE_HALFLIFE_DAYS = 730
IXG_HALFLIFE = 10  # games


def pregame_rate(history, rows, prior, halflife_days):
    '''
    Each player's decayed residual per unit of exposure from games strictly before the row's date.

    Parameters:
    history (pd.DataFrame): playerId, gameDate, residual and exposure per player-game.
    rows (pd.DataFrame): playerId and gameDate to rate.
    prior (float): Exposure with no residual added to every player, shrinking small samples toward zero.
    halflife_days (float): Age at which a game counts half.

    Returns:
    np.ndarray: One rate per row; 0 for players without earlier games.
    '''

    start = pd.to_datetime(history['gameDate']).min()
    days = (pd.to_datetime(history['gameDate']) - start).dt.days
    # growing weights let a plain cumulative sum hold the decayed totals
    weight = 2.0 ** (days / halflife_days)
    totals = history[['playerId', 'gameDate']].assign(residual=history['residual'] * weight,
                                                      exposure=history['exposure'] * weight)
    totals = totals.sort_values(['playerId', 'gameDate'], kind='stable')
    totals[['residual', 'exposure']] = totals.groupby('playerId')[['residual', 'exposure']].cumsum()

    earlier = pr._join_earlier(rows, totals, 'playerId', 'playerId').fillna(0)
    now = 2.0 ** ((pd.to_datetime(rows['gameDate']) - start).dt.days / halflife_days)

    return (earlier['residual'] / now / (earlier['exposure'] / now + prior)).to_numpy()


def load_shots(games_df):
    '''Every season's unblocked shots at a goalie in net, the ones with xG, with their game dates.'''
    dates = games_df.drop_duplicates('gameId').set_index('gameId')['gameDate']
    shots = pd.concat([csvLoad(cons.xgoal_predictions_folder, cons.xgoal_predictions_filename.format(season=season))
                       for season in sorted(games_df['seasonName'].unique())], ignore_index=True)
    shots = shots[(shots['is_blocked'] == 0) & (shots['is_empty_net'] == 0) & shots['xg'].notna()]

    return shots.assign(gameDate=shots[cons.game_id_col].map(dates)).dropna(subset=['gameDate'])


def shooter_games(games_df, shots):
    '''Goals and xG of every skater in every game he played, including games without a shot.'''
    totals = shots.groupby([cons.game_id_col, 'shootingPlayerId'])[[cons.xgoal_label_col, 'xg']].sum()
    games = games_df[['playerId', 'gameId', 'gameDate']].copy()
    totals = totals.reindex(pd.MultiIndex.from_frame(games[['gameId', 'playerId']]), fill_value=0)
    games['goals'], games['xg'] = totals[cons.xgoal_label_col].to_numpy(), totals['xg'].to_numpy()

    return games


def goalie_games(shots):
    '''Shots faced, goals allowed and xG faced of every goalie in every game.'''
    faced = shots.dropna(subset=['goalieInNetId']).astype({'goalieInNetId': 'int64'})

    return (faced.groupby(['goalieInNetId', 'gameId', 'gameDate'], as_index=False)
            .agg(shots=('xg', 'size'), goals=(cons.xgoal_label_col, 'sum'), xg=('xg', 'sum'))
            .rename(columns={'goalieInNetId': 'playerId'}))


def finishing_scores(games_df, shots, lineups):
    '''Home minus away goals above xG expected from the dressed skaters, indexed by gameId.'''
    history = shooter_games(games_df, shots)
    history = history.assign(residual=history['goals'] - history['xg'], exposure=history['xg'])
    states = history.sort_values(['playerId', 'gameDate', 'gameId'])
    ixg = states.groupby('playerId')['xg'].ewm(halflife=IXG_HALFLIFE).mean().droplevel(0)
    states = states[['playerId', 'gameDate']].assign(ixg=ixg)
    expected_xg = pr._join_earlier(lineups, states, 'playerId', 'playerId')['ixg'].fillna(0)

    extra = pregame_rate(history, lineups, FINISHING_PRIOR_XG, FINISHING_HALFLIFE_DAYS) * expected_xg
    sides = extra.groupby([lineups[cons.game_id_col], lineups['side']]).sum().unstack('side')

    return (sides['home'] - sides['away']).rename('finishing')


def goalie_scores(shots, sched_df):
    '''Home minus away starting goalies' goals saved above xG per shot, indexed by gameId.'''
    history = goalie_games(shots)
    history = history.assign(residual=history['xg'] - history['goals'], exposure=history['shots'])
    games = sched_df.drop_duplicates(cons.game_id_col).set_index(cons.game_id_col)
    rates = {}
    for side in ('home', 'away'):
        starters = pd.DataFrame({'playerId': games[f'{side}_goalie_id'].fillna(0).astype('int64'),
                                 'gameDate': games['gameDate']})
        rates[side] = pd.Series(pregame_rate(history, starters, GOALIE_PRIOR_SHOTS, GOALIE_HALFLIFE_DAYS),
                                index=games.index)

    return (rates['home'] - rates['away']).rename('goalie')
