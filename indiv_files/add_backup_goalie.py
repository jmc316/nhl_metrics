import time
import pandas as pd
import constants as cons
from nhlpy import NHLClient
from schedule import load_sched_df

nhl_client = NHLClient()

def main():
    sched_df = load_sched_df()
    sched_df['home_backup_name'] = None
    sched_df['home_backup_id'] = None
    sched_df['away_backup_name'] = None
    sched_df['away_backup_id'] = None

    for season in sched_df[cons.season_name_col].unique():
        tot_len = sched_df.loc[sched_df[cons.season_name_col] == season].shape[0]
        for idx, game_id in enumerate(sched_df.loc[sched_df[cons.season_name_col] == season, cons.game_id_col].unique()):
            print(f'Processing game {idx + 1}/{tot_len}: {game_id}')
            try:
                # fetch the schedule data for this week and day of week from the NHL API
                boxscore = nhl_client.game_center.boxscore(game_id=game_id)
            except Exception as ex:
                # re-try this week's schedule if there was a timeout error
                print(f'\t\t... {ex} ...')
                time.sleep(cons.api_timeout_wait_time)
            else:
                home_backup_goalie = [goalie for goalie in boxscore['playerByGameStats']['homeTeam']['goalies'] if not goalie['starter']]
                if len(home_backup_goalie) > 1:
                    pass
                if home_backup_goalie:
                    sched_df.loc[sched_df[cons.game_id_col] == game_id, 'home_backup_name'] = home_backup_goalie[0]['name']['default']
                    sched_df.loc[sched_df[cons.game_id_col] == game_id, 'home_backup_id'] = home_backup_goalie[0]['playerId']
                    print('home backup:', home_backup_goalie[0]['name']['default'])

                away_backup_goalie = [goalie for goalie in boxscore['playerByGameStats']['awayTeam']['goalies'] if not goalie['starter']]
                if len(away_backup_goalie) > 1:
                    pass
                if away_backup_goalie:
                    sched_df.loc[sched_df[cons.game_id_col] == game_id, 'away_backup_name'] = away_backup_goalie[0]['name']['default']
                    sched_df.loc[sched_df[cons.game_id_col] == game_id, 'away_backup_id'] = away_backup_goalie[0]['playerId']
                    print('away backup:', away_backup_goalie[0]['name']['default'])

        sched_df.loc[sched_df[cons.season_name_col] == season].to_csv(f'sched_{season}.csv', index=False)
