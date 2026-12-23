import json
import pandas as pd
import constants as cons
from pathlib import Path
import xgoals.xgoal_xgb as xgx
import xgoals.xgoal_feats as xgf
from xgoals.play_by_play import load_pbp_data, load_pbp_df
from xgoals.player_cache import load_player_cache

# records the play-by-play row count of every game behind the saved features, to find the games that changed
_MANIFEST_FILENAME = 'xgoal_features_manifest.json'

# identifiers and flags kept next to each shot's xG so it can be joined to goals, players and teams
_PREDICTION_COLS = [cons.season_name_col, cons.game_id_col, 'eventId', 'sortOrder', 'homeTeamId', 'awayTeamId', 'shotTeamId',
                    'shootingPlayerId', 'goalieInNetId', cons.xgoal_label_col, 'is_empty_net', 'is_blocked', 'onice_strength']


def _save_xgoal_data(data_df, folder, filename):
    '''Save the xG data to CSV files, one per season.'''

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    # Keep season files independent so later updates and model runs can replace only affected seasons.
    for season, season_df in data_df.groupby(cons.season_name_col, sort=False):
        season_df.to_csv(folder / filename.format(season=season), index=False)


def _load_xgoal_data(folder, filename):
    '''Load the xG data from CSV files, one per season.'''

    folder = Path(folder)
    pattern = filename.format(season='*')
    season_files = sorted(folder.glob(pattern))
    if not season_files:
        raise FileNotFoundError(f'No {pattern} files found in {folder}')
    return pd.concat([pd.read_csv(path, dtype={cons.season_name_col: str}) for path in season_files], ignore_index=True)


def update_xgoal_feature_sets(pbp_data_df=None, incremental=False):
    '''
    Build the shot features from the play-by-play data (loaded from disk if not given) and save one file per season.

    Parameters:
    pbp_data_df (pd.DataFrame, optional): Play-by-play data for all seasons.
    incremental (bool, optional): Only rebuild the games that are new or changed since the saved features were built, and
        read just those games' seasons. Falls back to a full rebuild when there is no usable record of the previous build.
        A change to the feature logic itself needs a full rebuild (incremental=False).

    Returns:
    pd.DataFrame or None: The shots of every season after a full rebuild; None after an incremental update, whose
        result is read back with load_xgoal_features().
    '''

    if incremental:
        if _update_changed_games(pbp_data_df):
            return None
        print('No usable incremental state for the xG features; rebuilding them in full.')

    if pbp_data_df is None or pbp_data_df.empty:
        pbp_data_df = load_pbp_data()
    shot_df = xgf.update_xgoal_features(pbp_data_df)
    _save_xgoal_data(shot_df, cons.xgoal_feature_sets_folder, cons.xgoal_features_filename)
    _write_manifest(pbp_data_df.groupby(cons.game_id_col).size())
    return shot_df


def _manifest_path():
    return Path(cons.xgoal_feature_sets_folder) / _MANIFEST_FILENAME


def _read_manifest():
    '''Return {gameId: play-by-play row count} recorded by the last build, or None if there is no record.'''

    if not _manifest_path().exists():
        return None
    with open(_manifest_path()) as manifest_file:
        return {int(game_id): count for game_id, count in json.load(manifest_file).items()}


def _write_manifest(event_counts):
    Path(cons.xgoal_feature_sets_folder).mkdir(parents=True, exist_ok=True)
    with open(_manifest_path(), 'w') as manifest_file:
        json.dump({str(game_id): int(count) for game_id, count in event_counts.items()}, manifest_file)


def _pbp_game_counts(pbp_data_df):
    '''Return {season: Series of play-by-play rows per gameId}; the saved files are read for just their gameId column.'''

    if pbp_data_df is not None and not pbp_data_df.empty:
        counts = pbp_data_df.groupby([cons.season_name_col, cons.game_id_col]).size()
        return {season: counts.loc[season] for season in counts.index.get_level_values(0).unique()}

    counts = {}
    for path in sorted(Path(cons.pbp_data_folder).glob(cons.pbp_data_filename.format(season='*'))):
        counts[path.name[:8]] = pd.read_csv(path, usecols=[cons.game_id_col])[cons.game_id_col].value_counts()
    return counts


def _games_missing_handedness():
    '''Return {season: gameIds} whose saved shots lack a shooter hand that the player cache can now supply.'''

    player_cache = load_player_cache()
    known_hands = set(player_cache.loc[player_cache['shootsCatches'].notna(), 'playerId'])
    stale = {}
    for path in sorted(Path(cons.xgoal_feature_sets_folder).glob(cons.xgoal_features_filename.format(season='*'))):
        shots = pd.read_csv(path, usecols=[cons.game_id_col, 'shootingPlayerId', 'shootsCatches'])
        missing = shots['shootsCatches'].isna() & shots['shootingPlayerId'].isin(known_hands)
        if missing.any():
            stale[path.name[:8]] = set(shots.loc[missing, cons.game_id_col])
    return stale


def _update_changed_games(pbp_data_df):
    '''
    Rebuild the shot features of games that are new, whose play-by-play row count changed, or whose shooter handedness
    became known, and replace just those games in the affected season files.
    Shot features only depend on events within the same game, so each game can be rebuilt independently.

    Returns:
    bool: True if the saved features are up to date, False if a full rebuild is needed instead.
    '''

    manifest = _read_manifest()
    if manifest is None:
        return False

    counts = _pbp_game_counts(pbp_data_df)
    changed = {season: {game_id for game_id, count in season_counts.items() if manifest.get(game_id) != count}
               for season, season_counts in counts.items()}
    for season, game_ids in _games_missing_handedness().items():
        known_games = set(counts[season].index) if season in counts else set()
        changed[season] = changed.get(season, set()) | (game_ids & known_games)
    changed = {season: game_ids for season, game_ids in changed.items() if game_ids}

    if not changed:
        print('xG features are up to date.')
        return True

    # build every affected season before writing, so a schema mismatch can still fall back without a partial update
    updated_seasons = {}
    for season, game_ids in changed.items():
        print(f'Rebuilding xG features for {len(game_ids)} game(s) in {season}...')
        if pbp_data_df is not None and not pbp_data_df.empty:
            season_pbp = pbp_data_df[pbp_data_df[cons.game_id_col].isin(game_ids)]
        else:
            season_pbp = load_pbp_df(season)
            season_pbp = season_pbp[season_pbp[cons.game_id_col].isin(game_ids)]
        new_shots = xgf.update_xgoal_features(season_pbp)

        path = Path(cons.xgoal_feature_sets_folder) / cons.xgoal_features_filename.format(season=season)
        if path.exists():
            kept = pd.read_csv(path, dtype={cons.season_name_col: str})
            kept = kept[~kept[cons.game_id_col].isin(game_ids)]
            if set(kept.columns) != set(new_shots.columns):
                return False
            nullable_int_cols = {col: dtype for col, dtype in new_shots.dtypes.items() if str(dtype) == 'Int64'}
            new_shots = pd.concat([kept[new_shots.columns].astype(nullable_int_cols), new_shots], ignore_index=True)
        updated_seasons[season] = new_shots.sort_values([cons.game_id_col, 'sortOrder'], ignore_index=True)

    for season_df in updated_seasons.values():
        _save_xgoal_data(season_df, cons.xgoal_feature_sets_folder, cons.xgoal_features_filename)

    for season_counts in counts.values():
        manifest.update(season_counts.to_dict())
    _write_manifest(manifest)
    return True


def load_xgoal_features():
    '''Load the saved season shot feature files, sorted chronologically.'''

    shot_df = _load_xgoal_data(cons.xgoal_feature_sets_folder, cons.xgoal_features_filename)
    return shot_df.sort_values([cons.season_name_col, cons.game_id_col, 'sortOrder'], ignore_index=True)


def load_xgoal_predictions():
    '''Load the saved season xG predictions.'''

    return _load_xgoal_data(cons.xgoal_predictions_folder, cons.xgoal_predictions_filename)


def train_xgoal_model(shot_df):
    '''
    Trains the xG model on all saved seasons and registers it in MLflow, promoting it to champion if it passes the sanity check.

    Parameters:
    shot_df (pd.DataFrame): The shot features returned by load_xgoal_features.

    Returns:
    XGoalModel: The trained model.
    '''

    return xgx.model_train(shot_df, save_model=True)


def aggregate_game_xgoals(scored_df):
    '''
    Aggregate shot-level xG to one row per game with home and away columns, so it can be merged onto the schedule by gameId.
    Only shots with an xG (unblocked, non-empty-net) are counted. Goals and shots are counted on the same shots as the xG,
    so G - xG compares like for like. Columns ending in '_5v5' use even-strength 5v5 shots only; 'for' for one team is 'against' for the other.

    Parameters:
    scored_df (pd.DataFrame): Shot rows returned by predict_xgoals.

    Returns:
    pd.DataFrame: One row per game with seasonName, gameId, homeTeamId, awayTeamId and the home_/away_ xG, goals and shot counts.
    '''

    shots = scored_df.dropna(subset=[cons.xgoal_prob_col]).copy()
    shots['is_home'] = shots['shotTeamId'] == shots['homeTeamId']
    shots['is_5v5'] = shots['onice_strength'] == '5v5'

    game_df = scored_df.groupby(cons.game_id_col, sort=False)[[cons.season_name_col, 'homeTeamId', 'awayTeamId']].first()
    for side, is_home in [('home', True), ('away', False)]:
        side_shots = shots[shots['is_home'] == is_home]
        for suffix, subset in [('', side_shots), ('_5v5', side_shots[side_shots['is_5v5']])]:
            by_game = subset.groupby(cons.game_id_col)
            game_df[f'{side}_xg{suffix}'] = by_game[cons.xgoal_prob_col].sum()
            game_df[f'{side}_xg_goals{suffix}'] = by_game[cons.xgoal_label_col].sum()
            game_df[f'{side}_xg_shots{suffix}'] = by_game[cons.xgoal_prob_col].size()

    count_cols = [col for col in game_df.columns if col.startswith(('home_xg', 'away_xg'))]
    game_df[count_cols] = game_df[count_cols].fillna(0)
    shot_cols = [col for col in count_cols if 'shots' in col or 'goals' in col]
    game_df[shot_cols] = game_df[shot_cols].astype(int)

    return game_df.reset_index()


def load_xgoal_game_data():
    '''Load the saved season game-level xG files.'''

    return _load_xgoal_data(cons.xgoal_game_folder, cons.xgoal_game_filename)


def predict_xgoals(shot_df, *, save_predictions=True):
    '''
    Add each shot's out-of-fold xG (from a model that did not train on the shot's season) and optionally save one file per season,
    both event-level and aggregated to one row per game. Empty-net and blocked shots have no xG.
    '''

    scored_df = shot_df[_PREDICTION_COLS].copy()
    scored_df[cons.xgoal_prob_col] = xgx.out_of_fold_xgoals(shot_df)
    if save_predictions:
        print(f'Saving xG event-level predictions to {cons.xgoal_predictions_folder}/{cons.xgoal_predictions_filename}')
        _save_xgoal_data(scored_df, cons.xgoal_predictions_folder, cons.xgoal_predictions_filename)
        print(f'Saving xG game-level data to {cons.xgoal_game_folder}/{cons.xgoal_game_filename}')
        _save_xgoal_data(aggregate_game_xgoals(scored_df), cons.xgoal_game_folder, cons.xgoal_game_filename)
    
    return scored_df


def run_xgoal_pipeline(pbp_data_df=None):
    '''Rebuild the shot features, train and register the xG model, then save out-of-fold xG for every shot.'''

    update_xgoal_feature_sets(pbp_data_df)
    shot_df = load_xgoal_features()
    train_xgoal_model(shot_df)

    return predict_xgoals(shot_df)


if __name__ == '__main__':
    run_xgoal_pipeline()
