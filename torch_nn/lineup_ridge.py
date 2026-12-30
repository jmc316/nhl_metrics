'''
Ridge regression predicting a game's 5v5 xG differential (home - away) from the difference in the
two lineups' prior-season skater stats. Run with `python lineup_ridge.py`.
'''

import json

import numpy as np
import pandas as pd
import constants as cons
import utils.player_feat_utils as pl_ut

from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from features.feat_player import lineup_strength
from schedule import load_sched_df
from xgoals.xgoal import load_xgoal_game_data

DECAY = 0.7  # weight per season of age, matching lineup_strength
SHRINK_TOI_SECS = 200 * 60  # pulls the rates of low-minute players toward zero
RATE_STATS = ['goals', 'assists', 'shots', 'powerPlayPoints', 'shorthandedPoints']
STAT_COLS = RATE_STATS + ['plusMinus', 'gamesPlayed', 'totToi']
FEATURE_COLS = [f'{stat}_per60' for stat in RATE_STATS] + [
    'plusMinus_per_game', 'toi_per_game', 'games_per_season', 'is_defense', 'has_history']
TARGET_COL = 'xg_diff_5v5'
ALPHAS = np.logspace(-1, 4, 26)


def prior_skater_features(player_df, season_names):
    '''
    Build each skater's features for each season using only the seasons before it.

    Parameters:
    player_df (pd.DataFrame): Per-season player stats, possibly several rows per player and season.
    season_names (iterable): Seasons to build features for.

    Returns:
    pd.DataFrame: Features indexed by (seasonName, playerId). Skaters with no prior season have no row.
    '''

    skaters = player_df[player_df['position'] != 'goalie']
    totals = skaters.groupby([cons.season_name_col, 'playerId'], as_index=False)[STAT_COLS].sum()
    positions = skaters.groupby('playerId')['position'].first()

    frames = []
    for season in season_names:
        prior = totals[totals[cons.season_name_col] < season]
        if prior.empty:
            continue

        # age 0 is each player's most recent prior season
        age = prior.groupby('playerId')[cons.season_name_col].rank(ascending=False) - 1
        weights = DECAY ** age
        summed = prior[STAT_COLS].mul(weights, axis=0).groupby(prior['playerId']).sum()

        feats = pd.DataFrame(index=summed.index)
        for stat in RATE_STATS:
            feats[f'{stat}_per60'] = summed[stat] * 3600 / (summed['totToi'] + SHRINK_TOI_SECS)
        games = summed['gamesPlayed'].replace(0, np.nan)
        feats['plusMinus_per_game'] = summed['plusMinus'] / games
        feats['toi_per_game'] = summed['totToi'] / games / 60
        feats['games_per_season'] = summed['gamesPlayed'] / weights.groupby(prior['playerId']).sum()
        feats['is_defense'] = (positions.reindex(feats.index) == 'defense').astype(float)
        feats['has_history'] = 1.0
        feats[cons.season_name_col] = season
        frames.append(feats.fillna(0).reset_index())

    if not frames:
        return pd.DataFrame(columns=[cons.season_name_col, 'playerId'] + FEATURE_COLS).set_index(
            [cons.season_name_col, 'playerId'])

    return pd.concat(frames, ignore_index=True).set_index([cons.season_name_col, 'playerId'])[FEATURE_COLS]


def lineup_diff_features(games_df, player_df):
    '''
    Compute home minus away mean skater features for each game.

    Parameters:
    games_df (pd.DataFrame): Games with seasonName and JSON-encoded home/away lineups.
    player_df (pd.DataFrame): Per-season player stats.

    Returns:
    pd.DataFrame: One row of FEATURE_COLS per game, sharing the index of games_df.
    '''

    features = prior_skater_features(player_df, games_df[cons.season_name_col].unique())
    goalie_ids = set(player_df.loc[player_df['position'] == 'goalie', 'playerId'])

    sides = {side: _mean_skater_features(games_df[cons.season_name_col], games_df[lineup_col], features, goalie_ids)
             for side, lineup_col in (('home', cons.home_lineup_col), ('away', cons.away_lineup_col))}

    return sides['home'] - sides['away']


def _mean_skater_features(seasons, lineups, features, goalie_ids):
    '''Average the skater features of each lineup as of the given season; seasons and lineups share an index.'''
    rows = pd.DataFrame({cons.season_name_col: seasons, 'playerId': lineups.map(json.loads)})
    rows = rows.explode('playerId')
    rows = rows[~rows['playerId'].isin(goalie_ids)]
    rows['playerId'] = rows['playerId'].astype('Int64')
    # skaters without history count as zeros, which has_history lets the model correct for
    joined = rows.join(features, on=[cons.season_name_col, 'playerId'])

    return joined[FEATURE_COLS].astype(float).fillna(0).groupby(level=0).mean().reindex(seasons.index)


def lineup_change_features(games_df, player_df, n=10):
    '''
    Compare each team's lineup with its previous n lineups, returning the home change minus the away change.

    Past lineups are valued with the same player stats as tonight's, so only personnel changes register.

    Parameters:
    games_df (pd.DataFrame): Games in chronological order with season, team names, and lineups.
    player_df (pd.DataFrame): Per-season player stats.
    n (int): Number of previous games to average; a team with no previous game has no change.

    Returns:
    pd.DataFrame: One row of FEATURE_COLS per game, sharing the index of games_df.
    '''

    team_games = pd.concat([
        pd.DataFrame({'game': games_df.index, 'side': side, 'team': games_df[team_col],
                      cons.season_name_col: games_df[cons.season_name_col], 'lineup': games_df[lineup_col]})
        for side, team_col, lineup_col in (('home', cons.home_team_name_col, cons.home_lineup_col),
                                           ('away', cons.away_team_name_col, cons.away_lineup_col))])
    team_games['order'] = games_df.index.get_indexer(team_games['game'])
    team_games = team_games.sort_values(['team', 'order']).reset_index(drop=True)

    # one row per (team game, previous lineup), keeping the season of the game being predicted
    by_team = team_games.groupby('team')['lineup']
    past = pd.concat([team_games[[cons.season_name_col]].assign(lineup=by_team.shift(lag), team_game=team_games.index)
                      for lag in range(1, n + 1)])
    past = past.dropna(subset=['lineup']).reset_index(drop=True)

    features = prior_skater_features(player_df, games_df[cons.season_name_col].unique())
    goalie_ids = set(player_df.loc[player_df['position'] == 'goalie', 'playerId'])
    tonight = _mean_skater_features(team_games[cons.season_name_col], team_games['lineup'], features, goalie_ids)
    recent = _mean_skater_features(past[cons.season_name_col], past['lineup'], features, goalie_ids)
    change = (tonight - recent.groupby(past['team_game']).mean().reindex(team_games.index)).fillna(0)
    change.index = pd.MultiIndex.from_frame(team_games[['side', 'game']])

    return (change.loc['home'] - change.loc['away']).reindex(games_df.index)


def walk_forward_predict(data_df, feature_cols, apply_df=None):
    '''
    Predict each season's xG differential with a ridge model trained only on earlier seasons.

    Parameters:
    data_df (pd.DataFrame): Games with seasonName, the feature columns, and the target.
    feature_cols (list): Columns to use as ridge inputs.
    apply_df (pd.DataFrame, optional): Feature differences, indexed like data_df, to score with the weights
        alone (no intercept or centering) instead of predicting the games themselves.

    Returns:
    pd.Series: Out-of-sample predictions; NaN for the first season, which has nothing to train on.
    '''

    preds = pd.Series(np.nan, index=data_df.index)
    for season in sorted(data_df[cons.season_name_col].unique())[1:]:
        train_df = data_df[data_df[cons.season_name_col] < season]
        val_df = data_df[data_df[cons.season_name_col] == season]
        model = make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS))
        model.fit(train_df[feature_cols], train_df[TARGET_COL])
        if apply_df is None:
            preds.loc[val_df.index] = model.predict(val_df[feature_cols])
        else:
            change = apply_df.loc[val_df.index, feature_cols]
            preds.loc[val_df.index] = model.predict(change) - model.predict(change * 0)

    return preds


def baseline_predict(data_df):
    '''Predict each season as the mean target of all earlier seasons (home advantage only).'''
    preds = pd.Series(np.nan, index=data_df.index)
    for season in sorted(data_df[cons.season_name_col].unique())[1:]:
        train = data_df.loc[data_df[cons.season_name_col] < season, TARGET_COL]
        preds.loc[data_df[cons.season_name_col] == season] = train.mean()

    return preds


def load_model_data(player_df):
    '''Load completed games with xG, lineup difference features, and the current lineup strength.'''
    sched_df = load_sched_df()
    sched_df = sched_df.loc[sched_df[cons.last_period_col].notna()
                            & sched_df[cons.home_lineup_col].notna()
                            & sched_df[cons.away_lineup_col].notna()].sort_values(
                                [cons.starttime_utc_col, cons.game_id_col])
    xg_df = load_xgoal_game_data()[[cons.game_id_col, 'home_xg_5v5', 'away_xg_5v5']]
    data_df = sched_df[[cons.game_id_col, cons.season_name_col, cons.home_team_name_col, cons.away_team_name_col,
                        cons.home_lineup_col, cons.away_lineup_col]].merge(
        xg_df, on=cons.game_id_col, validate='one_to_one')
    data_df[TARGET_COL] = data_df['home_xg_5v5'] - data_df['away_xg_5v5']
    data_df = data_df.dropna(subset=[TARGET_COL]).reset_index(drop=True)

    data_df = data_df.join(lineup_diff_features(data_df, player_df))

    strength_df = lineup_strength(data_df.copy(), pl_ut.compute_player_value(player_df), decay=DECAY)
    data_df[cons.lineup_strength_col.format(pre='rel')] = (
        strength_df[cons.lineup_strength_col.format(pre='home')]
        - strength_df[cons.lineup_strength_col.format(pre='away')])

    return data_df


def main():
    data_df = load_model_data(pl_ut.load_player_df())

    predictions = {
        'home advantage only': baseline_predict(data_df),
        'current lineup strength': walk_forward_predict(data_df, [cons.lineup_strength_col.format(pre='rel')]),
        'lineup prior stats': walk_forward_predict(data_df, FEATURE_COLS),
    }

    scored = predictions['home advantage only'].notna()
    seasons = data_df.loc[scored, cons.season_name_col]
    results = []
    for name, preds in predictions.items():
        for season in [*sorted(seasons.unique()), 'all']:
            mask = scored if season == 'all' else data_df[cons.season_name_col] == season
            actual = data_df.loc[mask, TARGET_COL]
            results.append({'model': name, 'season': season, 'games': int(mask.sum()),
                            'rmse': np.sqrt(mean_squared_error(actual, preds[mask])),
                            'r2': r2_score(actual, preds[mask])})

    results_df = pd.DataFrame(results)
    for metric in ('rmse', 'r2'):
        print(f'\nWalk-forward {metric}:')
        print(results_df.pivot(index='season', columns='model', values=metric).round(4).to_string())
    print('\nGames per season:')
    print(seasons.value_counts().sort_index().to_string())


if __name__ == '__main__':
    main()
