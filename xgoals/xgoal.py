import pandas as pd
import constants as cons
import xgoals.xgoal_feats as xgf
import xgoals.xgoal_xgb as xgx

from pathlib import Path

# identifiers and flags kept next to each shot's xG so it can be joined to goals, players and teams
_PREDICTION_COLS = [cons.season_name_col, cons.game_id_col, 'eventId', 'sortOrder', 'homeTeamId', 'awayTeamId', 'shotTeamId',
                    'shootingPlayerId', 'goalieInNetId', cons.xgoal_label_col, 'is_empty_net', 'is_blocked']


def _save_xgoal_data(data_df, folder, filename):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for season, season_df in data_df.groupby(cons.season_name_col, sort=False):
        season_df.to_csv(folder / filename.format(season=season), index=False)


def _load_xgoal_data(folder, filename):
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


def predict_xgoals(shot_df, *, save_predictions=True):
    '''
    Add each shot's out-of-fold xG (from a model that did not train on the shot's season) and optionally save one file per season.
    Empty-net and blocked shots have no xG.
    '''

    scored_df = shot_df[_PREDICTION_COLS].copy()
    scored_df[cons.xgoal_prob_col] = xgx.out_of_fold_xgoals(shot_df)
    if save_predictions:
        _save_xgoal_data(scored_df, cons.xgoal_predictions_folder, cons.xgoal_predictions_filename)
    return scored_df


def run_xgoal_pipeline(pbp_data_df=None):
    '''Rebuild the shot features, train and register the xG model, then save out-of-fold xG for every shot.'''
    update_xgoal_feature_sets(pbp_data_df)
    shot_df = load_xgoal_features()
    train_xgoal_model(shot_df)
    return predict_xgoals(shot_df)


if __name__ == '__main__':
    run_xgoal_pipeline()
