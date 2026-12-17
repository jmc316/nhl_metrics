from odds import update_odds_file
from schedule import sched_update
from xgoals.play_by_play import update_pbp_data
from xgoals.xgoal import run_xgoal_pipeline
from features.features import update_game_features
from trn_inf import train_model, yesterday_predict, todate_predict
from start_goalie.start_goalie import run_start_goalie_inference, train_daily_start_goalie_model, update_start_goalie_features


def main():

    print('\n--- UPDATING SCHEDULE ---')
    sched_update()

    print('\n--- UPDATING ODDS DATA ---')
    update_odds_file()

    print('\n--- UPDATING PLAY-BY-PLAY DATA ---')
    pbp_data_df = update_pbp_data()

    print('\n--- UPDATING xGOAL DATA AND MODEL ---')
    if pbp_data_df is None:
        print('No new play-by-play data; xGoal features, model and predictions are up to date.')
    else:
        run_xgoal_pipeline(pbp_data_df)

    print('\n--- UPDATING START GOALIE FEATURES ---')
    update_start_goalie_features()

    print('\n--- TRAINING START GOALIE MODEL ---')
    train_daily_start_goalie_model()

    print('\n--- PREDICTING STARTING GOALIES ---')
    run_start_goalie_inference()

    print('\n--- UPDATING SKL FEATURES ---')
    update_game_features()

    print('\n--- TRAINING SKL MODEL ---')
    train_model()

    print('\n--- YESTERDAY\'S GAME PREDICTIONS ---')
    yesterday_predict()

    print('\n--- TODAY\'S GAME PREDICTIONS ---')
    todate_predict()


if __name__ == '__main__':
    main()