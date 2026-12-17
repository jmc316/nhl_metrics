import pandas as pd
import constants as cons
from nhlpy import NHLClient
from schedule import load_sched_df

nhl_client = NHLClient()


def main():

    # get the prior game ids to iterate through
    sched_df = load_sched_df()

    for season in sched_df[cons.season_name_col].unique():
        pbp_df = pd.DataFrame()
        tot_len = sched_df.loc[sched_df[cons.season_name_col] == season].shape[0]
        for idx, game_id in enumerate(sched_df.loc[sched_df[cons.season_name_col] == season, cons.game_id_col].unique()):
            print(f'Processing game {idx + 1}/{tot_len}: {game_id}')

            # retrieve the play-by-play data for the game
            try:
                pbp_response = nhl_client.game_center.play_by_play(game_id=game_id)
            except Exception as e:
                print(f'Failed to process game {game_id}: {e}')
                continue

            if pbp_response is None:
                print(f'No play-by-play data for game {game_id}')
                continue

            # process the play-by-play data for the game
            pbp_df_indiv = pd.DataFrame(pbp_response['plays'])
            pbp_df_indiv['seasonName'] = season
            pbp_df_indiv['gameId'] = game_id
            pbp_df_indiv['timeRemaining'] = pbp_df_indiv['timeRemaining'].str.split(':').apply(lambda x: int(x[0]) * 60 + int(x[1]))
            pbp_df_indiv['details'] = pbp_df_indiv['details'].fillna('{}')
            pbp_df_indiv.drop(columns=['timeInPeriod'], inplace=True)
            pbp_df_indiv.insert(0, 'gameId', pbp_df_indiv.pop('gameId'))
            pbp_df_indiv.insert(0, 'seasonName', pbp_df_indiv.pop('seasonName'))
            pbp_df = pd.concat([pbp_df, pbp_df_indiv], ignore_index=True)
            # shot_play_types = ['shot-on-goal', 'blocked-shot', 'missed-shot', 'goal']
            # pbp_df_indiv = pbp_df_indiv.loc[pbp_df_indiv['typeDescKey'].isin(shot_play_types)]

            # # expand details column into separate columns
            # details_df = pd.json_normalize(pbp_df_indiv['details'])
            # pbp_df_indiv = pd.concat([pbp_df_indiv.drop(columns=['details']), details_df], axis=1)

            # # expand periodDescriptor column into seperate columns
            # period_df = pd.json_normalize(pbp_df_indiv['periodDescriptor'])
            # period_df['periodNumber'] = period_df['number']
            # period_df.drop(columns=['number'], inplace=True)
            # pbp_df_indiv = pd.concat([pbp_df_indiv.drop(columns=['periodDescriptor']), period_df], axis=1)

            # # data type handling
            # pbp_df_indiv['awaySOG'] = pbp_df_indiv['awaySOG'].astype('Int64')
            # pbp_df_indiv['homeSOG'] = pbp_df_indiv['homeSOG'].astype('Int64')
            # pbp_df_indiv['shootingPlayerId'] = pbp_df_indiv['shootingPlayerId'].astype('Int64')
            # pbp_df_indiv['goalieInNetId'] = pbp_df_indiv['goalieInNetId'].astype('Int64')

            # pass

        pbp_df.to_csv(f'{season}_pbp_data.csv', index=False)