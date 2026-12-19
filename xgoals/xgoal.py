import pandas as pd
import constants as cons
from pathlib import Path
import xgoals.xgoal_xgb as xgx
import xgoals.xgoal_feats as xgf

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


def update_xgoal_feature_sets(pbp_data_df=None):
    '''Build the shot features from the play-by-play data (loaded from disk if not given) and save one file per season.'''

    shot_df = xgf.update_xgoal_features(pbp_data_df)
    _save_xgoal_data(shot_df, cons.xgoal_feature_sets_folder, cons.xgoal_features_filename)
    return shot_df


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
