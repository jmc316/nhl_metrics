import pandas as pd
import constants as cons
from api import nhl as nhl_api
from utils.file_utils import csvLoad, csvSave


def update_player_cache(xgoal_feats_df=None):
    '''
    Updates the player cache with new players found in the xgoal features dataframe.
    If no dataframe is provided, it will load the xgoal features itself.

    Args:
        xgoal_feats_df (pd.DataFrame): DataFrame containing xgoal features. If empty, it will be loaded internally.
    Returns:
        None
    '''

    # imported here because xgoal imports xgoal_feats, which imports this module
    from xgoals.xgoal import load_xgoal_features

    # Use None instead of a shared DataFrame default, which avoids retaining mutable state across calls.
    if xgoal_feats_df is None or xgoal_feats_df.empty:
        xgoal_feats_df = load_xgoal_features()

    # load the current cache
    player_df = load_player_cache()

    # get list of players in xgoal_feat_df
    players_in_feats = list(xgoal_feats_df['shootingPlayerId'].dropna().astype('Int64').unique()) + list(xgoal_feats_df['goalieInNetId'].dropna().astype('Int64').unique())

    # get list of players already in the cache
    players_in_cache = player_df['playerId'].dropna().unique()

    # find new players not in the cache
    new_players = set(players_in_feats) - set(players_in_cache)

    if new_players:
        print(f"Found {len(new_players)} new players...")
        new_player_frames = []
        # Sorting makes API updates and cache writes deterministic across runs.
        sorted_new_players = sorted(new_players)
        for index, player_id in enumerate(sorted_new_players, start=1):
            print(f"\tUpdating {player_id} [{index}/{len(sorted_new_players)}]")

            player_info = nhl_api.fetch_player_bio(player_id)

            player_hand = player_info.get('vitals', {}).get('shootsCatches', None)
            player_fname = player_info.get('bio', {}).get('firstName', {}).get('default', None)
            player_lname = player_info.get('bio', {}).get('lastName', {}).get('default', None)

            new_player_frames.append(pd.DataFrame({
                'playerId': [player_id],
                'shootsCatches': [player_hand],
                'firstName': [player_fname],
                'lastName': [player_lname]
                }))

        # update the cache file
        player_df = pd.concat([player_df, *new_player_frames], ignore_index=True)
        csvSave(player_df, cons.util_data_folder, 'player_handedness.csv')


def update_player_cache_from_pbp(pbp_data_df):
    '''Refresh player handedness data for player IDs found in saved play-by-play data.'''
    if pbp_data_df is None or pbp_data_df.empty:
        return

    player_ids = []
    for details in pbp_data_df.get('details', pd.Series(dtype=object)):
        if not isinstance(details, dict):
            continue
        for key in ('shootingPlayerId', 'scoringPlayerId', 'goalieInNetId'):
            player_id = details.get(key)
            if player_id is not None:
                player_ids.append(player_id)

    if not player_ids:
        return

    player_events = pd.DataFrame({
        'shootingPlayerId': pd.Series(player_ids, dtype='Int64'),
        'goalieInNetId': pd.Series(pd.NA, index=range(len(player_ids)), dtype='Int64'),
    })
    update_player_cache(player_events)


def load_player_cache():
    '''
    Loads the player cache from the CSV file.

    Returns:
        pd.DataFrame: DataFrame containing the cached player information.
    '''

    return csvLoad(cons.util_data_folder, 'player_handedness.csv')
