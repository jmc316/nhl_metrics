import argparse
import pandas as pd

import constants as cons

from odds import update_odds_file
from schedule import sched_update
from indiv_files.geolocate import update_venue_geolocations
from start_goalie.start_goalie import (
    get_current_rostered_goalies,
    run_start_goalie_inference,
    train_daily_start_goalie_model,
    update_start_goalie_features,
)
from player_data.player_game_data import update_player_game_data
from player_data.player_shift_data import update_player_shift_data
from xgoals.player_cache import update_player_cache_from_pbp
from xgoals.play_by_play import update_pbp_data
from xgoals.xgoal import (
    load_xgoal_features,
    predict_xgoals as generate_xgoal_predictions,
    train_xgoal_model,
    update_xgoal_feature_sets,
)
from features.features import update_game_features
from rapm.features import update_talent_data
from trn_inf import train_model, yesterday_predict, todate_predict


def refresh_raw_data():
    '''Refresh and save API-backed schedule, odds, event, player, and roster data.'''
    print('\n--- UPDATING SCHEDULE ---')
    sched_update()

    print('\n--- UPDATING ODDS DATA ---')
    update_odds_file()

    # print('\n--- UPDATING VENUE LOCATIONS ---')
    # update_venue_geolocations()

    print('\n--- UPDATING PLAY-BY-PLAY DATA ---')
    pbp_data_df = update_pbp_data()

    print('\n--- UPDATING PLAYER GAME DATA ---')
    update_player_game_data()

    print('\n--- UPDATING PLAYER SHIFT DATA ---')
    update_player_shift_data()

    print('\n--- UPDATING PLAYER CACHE ---')
    update_player_cache_from_pbp(pbp_data_df)

    print('\n--- UPDATING CURRENT ROSTER CACHE ---')
    get_current_rostered_goalies(cons.cur_season_name, refresh=True)

    return pbp_data_df


def build_xgoal_features(pbp_data_df=None, incremental=False):
    '''Build and save shot features from saved play-by-play data; incrementally, only the new or changed games.'''
    print('\n--- UPDATING xGOAL FEATURES ---')
    return update_xgoal_feature_sets(pbp_data_df, incremental=incremental)


def train_xgoal(pbp_features=None):
    '''Train and register the xG model from saved shot features.'''
    print('\n--- TRAINING xGOAL MODEL ---')
    shot_df = load_xgoal_features() if pbp_features is None else pbp_features
    return train_xgoal_model(shot_df)


def predict_xgoal(pbp_features=None):
    '''Generate and save event- and game-level xG predictions.'''
    print('\n--- GENERATING xGOAL PREDICTIONS ---')
    shot_df = load_xgoal_features() if pbp_features is None else pbp_features
    return generate_xgoal_predictions(shot_df)


def run_xgoal_pipeline(pbp_data_df=None):
    '''Run the complete xG stage using explicit feature, train, and prediction methods.'''
    shot_df = build_xgoal_features(pbp_data_df)
    train_xgoal(shot_df)
    return predict_xgoal(shot_df)


def build_start_goalie_feature_data():
    '''Build and save starting-goalie candidate features from saved inputs.'''
    print('\n--- UPDATING START GOALIE FEATURES ---')
    return update_start_goalie_features()


def train_start_goalies():
    '''Train the starting-goalie model from saved candidate features.'''
    print('\n--- TRAINING START GOALIE MODEL ---')
    return train_daily_start_goalie_model()


def predict_start_goalies():
    '''Generate and save starting-goalie probabilities.'''
    print('\n--- PREDICTING STARTING GOALIES ---')
    return run_start_goalie_inference()


def build_talent_data():
    '''Add new games to the player-game table and 5v5 stints and refit the RAPM ratings.'''
    print('\n--- UPDATING PLAYER TALENT DATA ---')
    return update_talent_data()


def build_game_features():
    '''Build and save game-outcome model features from saved inputs.'''
    print('\n--- UPDATING SKL FEATURES ---')
    return update_game_features()


def train_game_model():
    '''Train and register the game-outcome model.'''
    print('\n--- TRAINING SKL MODEL ---')
    return train_model()


def make_game_predictions():
    '''Generate the previous-day and current-day prediction artifacts.'''
    print('\n--- YESTERDAY\'S GAME PREDICTIONS ---')
    yesterday_predict()

    print('\n--- TODAY\'S GAME PREDICTIONS ---')
    return todate_predict()


STAGES = (
    ('raw', 'refresh_raw_data'),
    ('xgoal-features', 'build_xgoal_features'),
    ('xgoal-train', 'train_xgoal'),
    ('xgoal-predict', 'predict_xgoal'),
    ('goalie-features', 'build_start_goalie_feature_data'),
    ('goalie-train', 'train_start_goalies'),
    ('goalie-predict', 'predict_start_goalies'),
    ('talent-data', 'build_talent_data'),
    ('game-features', 'build_game_features'),
    ('game-train', 'train_game_model'),
    ('game-predict', 'make_game_predictions'),
)

STAGE_GROUPS = {
    'xgoal': ('xgoal-features', 'xgoal-train', 'xgoal-predict'),
    'goalies': ('goalie-features', 'goalie-train', 'goalie-predict'),
    'game': ('talent-data', 'game-features', 'game-train', 'game-predict'),
}


def _expand_stages(stages):
    if isinstance(stages, str):
        requested = [stages]
    else:
        requested = list(stages or ('all',))
    if 'all' in requested:
        return [name for name, _ in STAGES]

    expanded = []
    for stage in requested:
        stage_names = STAGE_GROUPS.get(stage, (stage,))
        for stage_name in stage_names:
            if stage_name not in expanded:
                expanded.append(stage_name)

    valid_names = {name for name, _ in STAGES}
    unknown = [stage for stage in expanded if stage not in valid_names]
    if unknown:
        raise ValueError(f'Unknown daily-update stage(s): {", ".join(unknown)}')
    return expanded


def run_daily_update(stages=None, incremental=False):
    '''
    Run selected daily pipeline stages in dependency order.

    With incremental=True the xG feature stage only rebuilds new or changed games instead of every season.
    '''
    selected = set(_expand_stages(stages))
    results = {}

    for stage_name, stage_func_name in STAGES:
        if stage_name in selected:
            stage_kwargs = {}
            if stage_name == 'xgoal-features':
                # reuse the PBP data the raw stage already loaded instead of parsing it from disk again
                if isinstance(results.get('raw'), pd.DataFrame):
                    stage_kwargs['pbp_data_df'] = results['raw']
                if incremental:
                    stage_kwargs['incremental'] = True
            results[stage_name] = globals()[stage_func_name](**stage_kwargs)

    return results


def main(stages=None, incremental=False):
    '''Run the complete daily update, or the selected stages when provided.'''
    return run_daily_update(stages, incremental=incremental)


def _parse_args():
    choices = ['all', *STAGE_GROUPS, *(name for name, _ in STAGES)]
    parser = argparse.ArgumentParser(description='Run the NHL metrics daily update pipeline.')
    parser.add_argument(
        'stages',
        nargs='*',
        default=None,
        choices=choices,
        help='Pipeline stages to run in dependency order.',
    )
    parser.add_argument(
        '--incremental',
        action='store_true',
        help='Rebuild xG shot features only for new or changed games. Omit after changing the feature logic.',
    )
    return parser.parse_args()


if __name__ == '__main__':
    args = _parse_args()
    main(args.stages, incremental=args.incremental)
