from schedule import sched_update
from features.features import feat_update
from datetime import datetime as dt, timedelta
from trn_inf import train_model, historic_predict, todate_predict


def main():
    # print('\n--- UPDATING SCHEDULE ---')
    # sched_update()

    # print('\n--- UPDATING FEATURES ---')
    # feat_update(save_feat_data=True, verbose=True)

    # print('\n--- TRAINING MODEL ---')
    # train_model()

    # print('\n--- YESTERDAY\'S PREDICTIONS ---')
    # historic_predict(today_dt=dt.strftime(dt.today() - timedelta(days=1), '%Y-%m-%d'))

    print('\n--- TODAY\'S PREDICTIONS ---')
    todate_predict()


if __name__ == '__main__':
    main()