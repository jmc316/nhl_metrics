from schedule import load_sched_df, prepare_sched_df_features, sched_update
from features.features import feat_update
from start_goalie.start_goalie import build_start_goalie_df, predict_starting_goalies, train_start_goalie_model
from trn_inf import train_model, run_inference, update_playoff_spot_probabilities


def main():

    # display intro ui
    print('\nWelcome to NHL Metrics!')
    print('This program allows you to analyze team data, and view ML predictions.\n')

    while True:

        print('1. Update Schedule Data')
        print('2. Update Feature Data')
        print('3. Train Model')
        print('4. Run Inference')
        print('5. Playoff Spot Probability')
        print('6. Exit')
        user_response = input('> ')
        print()

        match user_response:
            case '1': # 'Update Schedule Data'
                sched_update()
            case '2': # 'Update Feature Data'
                sched_df = prepare_sched_df_features(load_sched_df())
                feat_update(predict_starting_goalies(sched_df), save_feat_data=True, verbose=True)
            case '3': # 'Train Model'
                sched_df = prepare_sched_df_features(load_sched_df())
                train_start_goalie_model(build_start_goalie_df(sched_df))
                train_model()
            case '4': # 'Run Inference'
                run_inference()
            case '5': # 'Playoff Spot Probability'
                update_playoff_spot_probabilities()
            case '6': # 'Exit'
                print('\nExiting the program. Goodbye!\n')
                exit()


if __name__ == "__main__":
    main()