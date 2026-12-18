import pandas as pd
import constants as cons
from nhlpy import NHLClient
from utils.file_utils import csvLoad, csvSave

nhl_client = NHLClient()


def update_player_cache(xgoal_feats_df=pd.DataFrame()):

    # imported here because xgoal imports xgoal_feats, which imports this module
    from xgoals.xgoal import load_xgoal_features

    if xgoal_feats_df.empty:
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
        for player_id in new_players:
            print(f"\tUpdating {player_id} [{list(new_players).index(player_id)+1}/{len(new_players)}]")

            player_info = nhl_client.players.player_bio(player_id=player_id)

            player_hand = player_info.get('vitals', {}).get('shootsCatches', None)
            player_fname = player_info.get('bio', {}).get('firstName', {}).get('default', None)
            player_lname = player_info.get('bio', {}).get('lastName', {}).get('default', None)

            new_player_df = pd.DataFrame({
                'playerId': [player_id],
                'shootsCatches': [player_hand],
                'firstName': [player_fname],
                'lastName': [player_lname]
                })
            player_df = pd.concat([player_df, new_player_df], ignore_index=True)

        # update the cache file
        csvSave(player_df, cons.util_data_folder, 'player_handedness.csv')


def load_player_cache():
    return csvLoad(cons.util_data_folder, 'player_handedness.csv')
