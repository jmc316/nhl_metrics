'''
Ridge regression predicting a skater's 5v5 xG differential per 60 in a game from his earlier games, averaged over
each lineup into a home minus away game score. Run with `python -m torch_nn.compare_player_ridge`.
'''

import glob
import json

import numpy as np
import pandas as pd
import constants as cons
import utils.player_feat_utils as pl_ut

from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from schedule import load_sched_df

LONG_HALFLIFE = 40  # games
SHORT_HALFLIFE = 10
SHRINK_SECS = 200 * 60  # pulls the rates of low-minute players toward the league rate
DEFAULT_TOI_5V5_SECS = 10 * 60  # expected ice time of a player with no earlier game
ALPHAS = np.logspace(-1, 5, 31)
TARGET_COL = 'xGD_per60_5v5'
WEIGHT_COL = 'toiSecs_5v5'

ON_ICE_STATS = ['xGF_5v5', 'xGA_5v5', 'CF_5v5', 'CA_5v5', 'GF_5v5', 'GA_5v5', 'ixG_5v5', 'iCF_5v5']
BOX_STATS = ['goals', 'assists', 'sog', 'powerPlayGoals', 'blockedShots', 'hits', 'takeaways', 'giveaways', 'pim']
SHORT_STATS = ['xGF_5v5', 'xGA_5v5', 'ixG_5v5']
TOI_COLS = ['toiSecs', 'toiSecs_5v5']


def load_player_games():
    '''Load every season of the player-game table.'''
    paths = sorted(glob.glob(f'{cons.player_game_table_folder}*.csv'))
    if not paths:
        raise FileNotFoundError(f'No player-game table in {cons.player_game_table_folder}')

    return pd.concat([pd.read_csv(path, dtype={'seasonName': str}) for path in paths], ignore_index=True)


def player_states(games_df):
    '''
    Summarize each player's form after every one of his games, using that game and the ones before it.

    Parameters:
    games_df (pd.DataFrame): Player-game table rows.

    Returns:
    pd.DataFrame: One row per player-game with playerId, gameDate, the features and expected_toi_5v5.
    '''

    df = games_df.sort_values(['playerId', 'gameDate', 'gameId']).reset_index(drop=True)
    has_shifts = df['hasShiftData'].astype(bool)
    # games without shift data have no 5v5 numbers, so they must not count as scoreless ice time
    df.loc[~has_shifts, ON_ICE_STATS + ['toiSecs_5v5']] = 0.0
    player = df['playerId']

    # league rates of the first season only, so later games never feed their own prior
    first = df[df['seasonName'] == df['seasonName'].min()]
    league = {stat: first[stat].sum() / first['toiSecs_5v5'].sum() for stat in ON_ICE_STATS}
    league.update({stat: first[stat].sum() / first['toiSecs'].sum() for stat in BOX_STATS})

    def decayed(cols, halflife):
        means = df[cols].astype(float).groupby(player).ewm(halflife=halflife).mean()
        return means.droplevel(0).sort_index()

    states = df[['playerId', 'gameDate']].copy()
    games = df.groupby('playerId').cumcount() + 1
    for prefix, halflife, on_ice, box in (('long', LONG_HALFLIFE, ON_ICE_STATS, BOX_STATS),
                                          ('short', SHORT_HALFLIFE, SHORT_STATS, [])):
        means = decayed(on_ice + box + TOI_COLS, halflife)
        # effective number of games behind the decayed means, to size the shrinkage
        decay = 0.5 ** (1 / halflife)
        effective_games = (1 - decay ** games) / (1 - decay)
        for stat in on_ice + box:
            toi_col = 'toiSecs_5v5' if stat in on_ice else 'toiSecs'
            total = means[stat] * effective_games + SHRINK_SECS * league[stat]
            states[f'{prefix}_{stat}_per60'] = total * 3600 / (means[toi_col] * effective_games + SHRINK_SECS)
        for toi_col in TOI_COLS:
            states[f'{prefix}_{toi_col}_per_game'] = means[toi_col] / 60

    states['log_games'] = np.log1p(games)
    states['has_history'] = 1.0
    states['expected_toi_5v5'] = states['short_toiSecs_5v5_per_game'] * 60

    return states


def add_pregame_features(rows_df, states_df):
    '''
    Attach to each (playerId, gameDate) row the player's state from his last game strictly before that date.

    Parameters:
    rows_df (pd.DataFrame): Rows with playerId and gameDate; may include games not yet played.
    states_df (pd.DataFrame): Output of player_states.

    Returns:
    pd.DataFrame: rows_df with the features; players with no earlier game get zeros.
    '''

    rows = rows_df.assign(date=pd.to_datetime(rows_df['gameDate']), order=np.arange(len(rows_df)))
    states = states_df.assign(date=pd.to_datetime(states_df['gameDate'])).drop(columns='gameDate')
    joined = pd.merge_asof(rows.sort_values('date'), states.sort_values('date', kind='stable'), on='date',
                           by='playerId', allow_exact_matches=False)
    joined = joined.sort_values('order').drop(columns=['date', 'order']).set_index(rows_df.index)
    new_cols = [col for col in states.columns if col not in ('playerId', 'date')]
    joined['expected_toi_5v5'] = joined['expected_toi_5v5'].fillna(DEFAULT_TOI_5V5_SECS)
    joined[new_cols] = joined[new_cols].fillna(0)

    return joined


def feature_columns(states_df):
    return [col for col in states_df.columns if col not in ('playerId', 'gameDate', 'expected_toi_5v5')] + ['is_defense']


TEAM_HALFLIFE = 20  # games
TEAM_SHRINK_GAMES = 5  # pulls the rates of teams with little history toward the league rate

# context features by group, added with add_context_features
CONTEXT_GROUPS = {
    'opponent': ['opp_xGF_per60', 'opp_xGA_per60'],
    'team': ['team_xGF_per60', 'team_xGA_per60'],
    'home': ['is_home'],
    'relative': ['rel_xgd_per60'],
}
CONTEXT_COLS = [col for group in CONTEXT_GROUPS.values() for col in group]


def _team_game_totals(games_df):
    '''Total each team's skater on-ice 5v5 xG and ice time in every game that has shift data.'''
    df = games_df[games_df['hasShiftData'].astype(bool)]

    return df.groupby(['teamId', 'gameDate', 'gameId'], as_index=False)[['xGF_5v5', 'xGA_5v5', 'toiSecs_5v5']].sum()


def team_states(games_df):
    '''
    Summarize each team's 5v5 xG rates after every one of its games, using that game and the ones before it.

    Returns:
    pd.DataFrame: teamId, gameDate, xGF_per60 and xGA_per60.
    '''

    totals = _team_game_totals(games_df).sort_values(['teamId', 'gameDate', 'gameId']).reset_index(drop=True)
    team = totals['teamId']
    cols = ['xGF_5v5', 'xGA_5v5', 'toiSecs_5v5']
    means = totals[cols].groupby(team).ewm(halflife=TEAM_HALFLIFE).mean().droplevel(0).sort_index()
    decay = 0.5 ** (1 / TEAM_HALFLIFE)
    effective_games = (1 - decay ** (totals.groupby('teamId').cumcount() + 1)) / (1 - decay)

    first_date = totals.groupby('teamId')['gameDate'].transform('min')
    first = totals[totals['gameDate'] == first_date]  # opening games stand in for the league average
    typical_toi = first['toiSecs_5v5'].mean()
    states = totals[['teamId', 'gameDate']].copy()
    for stat in ('xGF', 'xGA'):
        league = first[f'{stat}_5v5'].sum() / first['toiSecs_5v5'].sum()
        total = means[f'{stat}_5v5'] * effective_games + TEAM_SHRINK_GAMES * typical_toi * league
        toi = means['toiSecs_5v5'] * effective_games + TEAM_SHRINK_GAMES * typical_toi
        states[f'{stat}_per60'] = total * 3600 / toi

    return states


def relative_states(games_df):
    '''
    Each player's on-ice 5v5 xG differential per 60 minus his team's in the same games, after each of his games.

    Returns:
    pd.DataFrame: playerId, gameDate and rel_xgd_per60.
    '''

    totals = _team_game_totals(games_df)
    totals['team_rate'] = (totals['xGF_5v5'] - totals['xGA_5v5']) / totals['toiSecs_5v5'].replace(0, np.nan)
    df = games_df.merge(totals[['teamId', 'gameId', 'team_rate']], on=['teamId', 'gameId'], how='left')
    df = df.sort_values(['playerId', 'gameDate', 'gameId']).reset_index(drop=True)
    has_shifts = df['hasShiftData'].astype(bool)
    player = df['playerId']

    values = pd.DataFrame({
        'rel': (df['xGF_5v5'] - df['xGA_5v5'] - df['toiSecs_5v5'] * df['team_rate']).where(has_shifts, 0).fillna(0),
        'toi': df['toiSecs_5v5'].where(has_shifts, 0).astype(float),
    })
    means = values.groupby(player).ewm(halflife=LONG_HALFLIFE).mean().droplevel(0).sort_index()
    decay = 0.5 ** (1 / LONG_HALFLIFE)
    effective_games = (1 - decay ** (df.groupby('playerId').cumcount() + 1)) / (1 - decay)

    states = df[['playerId', 'gameDate']].copy()
    states['rel_xgd_per60'] = (means['rel'] * effective_games * 3600
                               / (means['toi'] * effective_games + SHRINK_SECS))

    return states


def _join_earlier(rows_df, states_df, key, state_key):
    '''Join to each row the latest state of rows_df[key] from strictly before the row's gameDate.'''
    rows = pd.DataFrame({state_key: rows_df[key].to_numpy(), 'date': pd.to_datetime(rows_df['gameDate']).to_numpy(),
                         'order': np.arange(len(rows_df))})
    states = states_df.assign(date=pd.to_datetime(states_df['gameDate'])).drop(columns='gameDate')
    joined = pd.merge_asof(rows.sort_values('date'), states.sort_values('date', kind='stable'), on='date',
                           by=state_key, allow_exact_matches=False)
    joined = joined.sort_values('order').drop(columns=['date', 'order', state_key])

    return joined.set_index(rows_df.index)


def add_context_features(rows_df, games_df):
    '''
    Add the CONTEXT_GROUPS features, each known before the game.

    Parameters:
    rows_df (pd.DataFrame): Rows with playerId, gameDate, teamId, opponentTeamId and homeOrAway.
    games_df (pd.DataFrame): Player-game table that supplies the history.

    Returns:
    pd.DataFrame: rows_df with the context features.
    '''

    teams = team_states(games_df)
    result = rows_df.copy()
    for prefix, key in (('team', 'teamId'), ('opp', 'opponentTeamId')):
        joined = _join_earlier(rows_df, teams, key, 'teamId')
        for stat in ('xGF_per60', 'xGA_per60'):
            # a team with no earlier game gets the average of all known team states
            result[f'{prefix}_{stat}'] = joined[stat].fillna(teams[stat].mean())
    result['is_home'] = (rows_df['homeOrAway'] == 'home').astype(float)
    result['rel_xgd_per60'] = _join_earlier(rows_df, relative_states(games_df), 'playerId',
                                            'playerId')['rel_xgd_per60'].fillna(0)

    return result


def monthly_predict(train_df, apply_df, feature_cols):
    '''
    Predict each calendar month of apply_df with a ridge model trained on every player-game before that month.

    Returns:
    pd.Series: Predictions indexed like apply_df; NaN for the first month, which has nothing to train on.
    '''

    preds = pd.Series(np.nan, index=apply_df.index)
    for month, month_df in apply_df.groupby(apply_df['gameDate'].str[:7]):
        history = train_df[train_df['gameDate'] < f'{month}-01']
        if history.empty:
            continue
        model = make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS))
        weights = history[WEIGHT_COL] / history[WEIGHT_COL].mean()
        model.fit(history[feature_cols], history[TARGET_COL], standardscaler__sample_weight=weights,
                  ridgecv__sample_weight=weights)
        preds.loc[month_df.index] = model.predict(month_df[feature_cols])

    return preds


def lineup_rows(sched_df, goalie_ids):
    '''Explode the completed games' lineups into one row per game, side and skater.'''
    frames = []
    for side, lineup_col in (('home', cons.home_lineup_col), ('away', cons.away_lineup_col)):
        rows = sched_df[[cons.game_id_col, 'gameDate']].assign(side=side, playerId=sched_df[lineup_col].map(json.loads))
        frames.append(rows.explode('playerId'))
    rows = pd.concat(frames, ignore_index=True).dropna(subset=['playerId'])
    rows['playerId'] = rows['playerId'].astype('int64')

    return rows[~rows['playerId'].isin(goalie_ids)].reset_index(drop=True)


def ridge_game_scores(neutral_context=False):
    '''
    Build the walk-forward ridge lineup score of every completed game.

    Parameters:
    neutral_context (bool, optional): Score lineups with an average team, opponent and venue, so the score reflects
        only the players. Training and the player-game predictions are unchanged.

    Returns:
    tuple: (scores, player_rows) where scores is a Series of home minus away scores indexed by gameId (NaN for the
        first month) and player_rows holds the player-games with their pre-game features and prediction.
    '''

    games_df = load_player_games()
    states = player_states(games_df)
    feature_cols = feature_columns(states) + CONTEXT_COLS
    defense_ids = set(games_df.loc[games_df['positionGroup'].str.upper().str.startswith('D'), 'playerId'])

    player_rows = add_pregame_features(games_df, states)
    player_rows['is_defense'] = player_rows['playerId'].isin(defense_ids).astype(float)
    player_rows = add_context_features(player_rows, games_df)
    train_df = player_rows[player_rows['hasShiftData'].astype(bool) & (player_rows[WEIGHT_COL] > 0)]
    player_rows['ridge_pred'] = monthly_predict(train_df, player_rows, feature_cols)

    player_df = pl_ut.load_player_df()
    goalie_ids = set(player_df.loc[player_df['position'] == 'goalie', 'playerId'])
    sched_df = load_sched_df()
    game_dates = games_df.drop_duplicates('gameId').set_index('gameId')['gameDate']
    sched_df = sched_df.assign(gameDate=sched_df[cons.game_id_col].map(game_dates)).dropna(
        subset=['gameDate', cons.home_lineup_col, cons.away_lineup_col])

    lineups = add_pregame_features(lineup_rows(sched_df, goalie_ids), states)
    lineups['is_defense'] = lineups['playerId'].isin(defense_ids).astype(float)
    sides = games_df.drop_duplicates(['gameId', 'homeOrAway']).set_index(['gameId', 'homeOrAway'])
    lineups = lineups.join(sides[['teamId', 'opponentTeamId']], on=[cons.game_id_col, 'side'])
    lineups = add_context_features(lineups.assign(homeOrAway=lineups['side']), games_df)
    if neutral_context:
        # any constant cancels in a linear model's home minus away difference
        for group in ('opponent', 'team', 'home'):
            lineups[CONTEXT_GROUPS[group]] = train_df[CONTEXT_GROUPS[group]].mean().to_numpy()
    lineups['ridge_pred'] = monthly_predict(train_df, lineups, feature_cols)

    lineups['weighted'] = lineups['ridge_pred'] * lineups['expected_toi_5v5']
    totals = lineups.groupby([cons.game_id_col, 'side'])[['weighted', 'expected_toi_5v5']].sum(min_count=1)
    sides = (totals['weighted'] / totals['expected_toi_5v5']).unstack('side')

    return sides['home'] - sides['away'], player_rows
