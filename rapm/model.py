'''
Linear RAPM: weighted ridge regression of each stint's 5v5 xG per 60 on which skaters were attacking and
defending, refit every month on earlier stints only, with older months down-weighted.
'''

import glob

import numpy as np
import pandas as pd
import constants as cons

from scipy import sparse
from scipy.linalg import solve
from rapm.build_stints import HOME_COLS, AWAY_COLS

SCORE_STATES = [-2, -1, 1, 2]  # attacking team's lead, clipped; tied is the baseline


def load_stints():
    '''Load every season of stints.'''
    paths = sorted(glob.glob(f'{cons.rapm_stints_folder}*.csv'))
    if not paths:
        raise FileNotFoundError(f'No stints in {cons.rapm_stints_folder}; run `python -m rapm.build_stints`')

    return pd.concat([pd.read_csv(path, dtype={cons.season_name_col: str}) for path in paths], ignore_index=True)


def design_matrix(stints, player_ids):
    '''
    Turn each stint into two rows, one per attacking team.

    Parameters:
    stints (pd.DataFrame): Stint rows.
    player_ids (pd.Index): Every skater, fixing the column order.

    Returns:
    tuple: (X, y, weights). X has an offense column per player, then a defense column per player, then the
        covariates. y is the attacking team's xG per 60 and weights are stint seconds.
    '''

    players, count = len(player_ids), len(stints)
    duration = stints['durationSecs'].to_numpy(dtype=float)
    lead = stints['home_score_diff'].to_numpy()
    blocks, targets = [], []
    for attack, defend, sign, xg_col in ((HOME_COLS, AWAY_COLS, 1, 'home_xg'), (AWAY_COLS, HOME_COLS, -1, 'away_xg')):
        state = np.clip(sign * lead, SCORE_STATES[0], SCORE_STATES[-1])
        covariates = np.column_stack([np.ones(count), np.full(count, float(sign == 1))]
                                     + [(state == value).astype(float) for value in SCORE_STATES])
        cols = np.hstack([player_ids.get_indexer(stints[attack].to_numpy().ravel()).reshape(count, 5),
                          player_ids.get_indexer(stints[defend].to_numpy().ravel()).reshape(count, 5) + players])
        on_ice = sparse.csr_matrix((np.ones(cols.size), (np.repeat(np.arange(count), 10), cols.ravel())),
                                   shape=(count, 2 * players))
        blocks.append(sparse.hstack([on_ice, sparse.csr_matrix(covariates)], format='csr'))
        targets.append(stints[xg_col].to_numpy(dtype=float) * 3600 / duration)

    return sparse.vstack(blocks, format='csr'), np.concatenate(targets), np.concatenate([duration, duration])


class RapmData:
    '''Stints grouped by calendar month, with each month's normal equations computed once.'''

    def __init__(self, stints):
        self.player_ids = pd.Index(np.unique(stints[HOME_COLS + AWAY_COLS].to_numpy()))
        self.months = {}
        for month, month_stints in stints.groupby(stints[cons.game_date_col].str[:7]):
            x, y, w = design_matrix(month_stints, self.player_ids)
            weighted = x.multiply(w[:, None]).tocsr()
            self.months[month] = ((weighted.T @ x).tocsr(), weighted.T @ y)

    def walk_forward(self, prior_secs, halflife_days):
        '''
        Fit one model per month from the months before it.

        Parameters:
        prior_secs (float): Ridge penalty on player columns, in seconds of average play each player is shrunk with.
        halflife_days (float): Age at which a month of stints counts half.

        Yields:
        tuple: (month, coefficients, decayed offense then defense seconds per player). The first month is skipped,
            and one month after the last is added for upcoming games.
        '''

        names = sorted(self.months)
        upcoming = str(pd.Period(names[-1], freq='M') + 1)
        players = len(self.player_ids)
        size = self.months[names[0]][0].shape[0]
        penalty = np.full(size, 1e-6)
        penalty[:2 * players] = prior_secs
        gram, moment = np.zeros((size, size)), np.zeros(size)
        current = pd.Timestamp(f'{names[0]}-01')

        for previous, month in zip(names, names[1:] + [upcoming]):
            month_gram, month_moment = self.months[previous]
            gram += month_gram.toarray()
            moment += month_moment
            start = pd.Timestamp(f'{month}-01')
            decay = 0.5 ** ((start - current).days / halflife_days)
            current = start
            gram *= decay
            moment *= decay
            coef = solve(gram + np.diag(penalty), moment, assume_a='pos')
            yield month, coef, np.diag(gram)[:2 * players].copy()

    def ratings(self, prior_secs, halflife_days):
        '''
        Each player's value at the start of every month.

        Returns:
        pd.DataFrame: month, playerId, off and def (xG per 60 added for and against), net and minutes of history.
        '''

        players = len(self.player_ids)
        frames = []
        for month, coef, seconds in self.walk_forward(prior_secs, halflife_days):
            offense, defense = coef[:players], coef[players:2 * players]
            frame = pd.DataFrame({'month': month, 'playerId': self.player_ids, 'off': offense, 'def': defense,
                                  'net': offense - defense, 'minutes': seconds[:players] / 60})
            frames.append(frame[seconds[:players] > 0])

        return pd.concat(frames, ignore_index=True)
