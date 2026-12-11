from odds import update_odds_file
from schedule import sched_update
from features.features import update_game_features
from trn_inf import train_model, yesterday_predict, todate_predict
from start_goalie.start_goalie import run_start_goalie_inference, train_daily_start_goalie_model, update_start_goalie_features


def main():
    print('\n--- UPDATING SCHEDULE ---')
    sched_update()

    print('\n--- UPDATING ODDS DATA ---')
    update_odds_file()

    print('\n--- CREATING STARTING GOALIE FEATURES ---')
    update_start_goalie_features()

    print('\n--- TRAINING STARTING GOALIE MODEL ---')
    train_daily_start_goalie_model()

    print('\n--- PREDICTING STARTING GOALIES ---')
    run_start_goalie_inference()

    print('\n--- UPDATING FEATURES ---')
    update_game_features()

    print('\n--- TRAINING MODEL ---')
    train_model()

    print('\n--- YESTERDAY\'S PREDICTIONS ---')
    yesterday_predict()

    print('\n--- TODAY\'S PREDICTIONS ---')
    todate_predict()


if __name__ == '__main__':
    main()