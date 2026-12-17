from xgoals.play_by_play import load_pbp_data


def update_xgoal_features():

    # load the play by play data
    pbp_data_df = load_pbp_data()

    # create dataframe for shot events
    shot_play_types = ['shot-on-goal', 'blocked-shot', 'missed-shot', 'goal']
    shot_data_df = pbp_data_df.loc[pbp_data_df['typeDescKey'].isin(shot_play_types)]

    # FEATURES TO ADD:
    # outcome (goal, no goal)
    shot_data_df['outcome'] = shot_data_df['typeDescKey'].apply(lambda x: 1 if x == 'goal' else 0)

    # location distance
    pass

    # location angle
    # location ice side
    # shot type (wrist, slap, backhand, etc.)
    # shooter id
    # goalie id
    # skater numbers situation (5v5, 6v4, etc.)
    # period number
    # time remaining in period
    # score
    # home or away
    # team id
    # is rebound
    # is rush
    # previous event
    # distance moved since previous event
    # shot angle change?