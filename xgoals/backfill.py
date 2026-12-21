import pandas as pd
import constants as cons
from nhlpy import NHLClient
from schedule import load_sched_df

nhl_client = NHLClient()


def main():

    # get the prior game ids to iterate through
    sched_df = load_sched_df()

    for season in sched_df[cons.season_name_col].unique():
        season_pbp_frames = []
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
            if pbp_df_indiv.empty:
                print(f'No play-by-play data for game {game_id}')
                break
            pbp_df_indiv['seasonName'] = season
            pbp_df_indiv['gameId'] = game_id
            pbp_df_indiv[cons.home_team_name_col] = sched_df.loc[sched_df[cons.game_id_col] == game_id, cons.home_team_name_col].values[0]
            pbp_df_indiv[cons.away_team_name_col] = sched_df.loc[sched_df[cons.game_id_col] == game_id, cons.away_team_name_col].values[0]
            pbp_df_indiv['homeTeamId'] = pbp_response['homeTeam']['id']
            pbp_df_indiv['awayTeamId'] = pbp_response['awayTeam']['id']
            # Convert MM:SS strings once per game to elapsed seconds for this period.
            time_parts = pbp_df_indiv['timeRemaining'].str.split(':', expand=True).astype(int)
            pbp_df_indiv['timeRemaining'] = time_parts[0] * 60 + time_parts[1]
            pbp_df_indiv['details'] = pbp_df_indiv['details'].fillna('{}')
            pbp_df_indiv = pbp_df_indiv.drop(columns=['timeInPeriod'])
            pbp_df_indiv.insert(0, 'gameId', pbp_df_indiv.pop('gameId'))
            pbp_df_indiv.insert(0, 'seasonName', pbp_df_indiv.pop('seasonName'))
            # Collect game frames and concatenate once per season rather than growing one large frame per game.
            season_pbp_frames.append(pbp_df_indiv)

        pbp_df = pd.concat(season_pbp_frames, ignore_index=True) if season_pbp_frames else pd.DataFrame()
        pbp_df.to_csv(f'output/pbp_data/{season}_pbp_data.csv', index=False)