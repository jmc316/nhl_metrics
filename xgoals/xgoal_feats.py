import numpy as np
import pandas as pd
from xgoals.play_by_play import load_pbp_data
from xgoals.player_cache import update_player_cache, load_player_cache

SHOT_PLAY_TYPES = ['shot-on-goal', 'blocked-shot', 'missed-shot', 'goal']
NONPLAY_EVENTS = ['period-start', 'stoppage', 'game-end', 'delayed-penalty', 'shootout-complete']  # keep period-end
NET_X = 89
NET_HALF_WIDTH = 3
POSSESSION_GAP_SECS = 10
REBOUND_SECS = 3
RUSH_DZONE_SECS = 5
RUSH_NZONE_SECS = 3
CROSS_CENTER_SECS = 3


def update_xgoal_features(pbp_data_df=None):
    '''
    Update xgoal features for the given play-by-play data.
    Requires 'homeTeamId' and 'awayTeamId' to be NHL team ids (the same ids as 'eventOwnerTeamId').
    Empty-net shots are kept and flagged with 'is_empty_net'; filter them out before model training and xG sums.

    Args:
        pbp_data_df (DataFrame): Play-by-play data.

    Returns:
        DataFrame with updated xgoal features for each shot event.
    '''

    # load the play by play data
    if pbp_data_df is None or pbp_data_df.empty:
        pbp_data_df = load_pbp_data()

    # event-level frame so the previous-event features can see non-shot events
    ev = build_event_frame(pbp_data_df)
    ev = add_score_state(ev)
    ev = add_prev_event_features(ev)
    ev = add_possession_features(ev)

    # create dataframe for shot events; exclude shootouts and shots without a location
    shot_data_df = ev.loc[ev['typeDescKey'].isin(SHOT_PLAY_TYPES) & (ev['periodType'] != 'SO')].copy()
    shot_data_df = shot_data_df.dropna(subset=['xCoord', 'yCoord', 'attack_dir', 'situationCode'])

    # outcome (goal, no goal)
    shot_data_df['outcome'] = (shot_data_df['typeDescKey'] == 'goal').astype(int)

    # location distance, angle, ice side
    shot_data_df = add_shot_geometry(shot_data_df)

    # shot type (wrist, slap, backhand, etc.)
    shot_data_df['shotType'] = shot_data_df['details'].str.get('shotType')

    # shooter id; goals store the shooter as scoringPlayerId
    shot_data_df['shootingPlayerId'] = (shot_data_df['details'].str.get('shootingPlayerId')
                                        .fillna(shot_data_df['details'].str.get('scoringPlayerId'))).astype('Int64')

    # goalie id
    shot_data_df['goalieInNetId'] = shot_data_df['details'].str.get('goalieInNetId').astype('Int64')

    # blocked shots are flagged because typeDescKey is dropped; most xG models use unblocked shots only
    shot_data_df['is_blocked'] = (shot_data_df['typeDescKey'] == 'blocked-shot').astype(int)

    # skater numbers situation (5v5, 6v4, etc.)
    shot_data_df = add_situation_features(shot_data_df)

    # time remaining in period is the existing 'timeRemaining' column

    # score_diff is created in add_score_state

    # home or away (shooting team)
    shot_data_df['homeOrAway'] = np.where(shot_data_df['shotTeamId'] == shot_data_df['homeTeamId'], 'home', 'away')

    # shooter handedness
    shot_data_df = add_player_hand(shot_data_df)

    # remove non-feature or helper columns
    drop_cols = ['attack_dir', 'prev_attack_x', 'prev_attack_y', 'prev_zone_rel', 'prev_owner_team',     'prev_type', 'poss_team',
                 'periodDescriptor', 'homeTeamDefendingSide', 'typeCode', 'pptReplayUrl', 'homeTeamName', 'awayTeamName',
                 'eventOwnerTeamId', 'zoneCode', 'periodType', 'xCoord', 'yCoord']
    shot_data_df.drop(columns=drop_cols, inplace=True, errors='ignore')

    return shot_data_df


def build_event_frame(pbp_data_df):
    '''
    Build the event-level frame used by all features: parsed details, shooting team and attack direction.

    Args:
        pbp_data_df (DataFrame): Play-by-play data.

    Returns:
        DataFrame of play events (non-play events removed), sorted by game and event order.
    '''

    ev = pbp_data_df.sort_values(by=['gameId', 'sortOrder'], ignore_index=True)
    ev = ev.loc[~ev['typeDescKey'].isin(NONPLAY_EVENTS)].reset_index(drop=True)

    ev['eventOwnerTeamId'] = ev['details'].str.get('eventOwnerTeamId').astype('Int64')
    ev['xCoord'] = pd.to_numeric(ev['details'].str.get('xCoord'), errors='coerce')
    ev['yCoord'] = pd.to_numeric(ev['details'].str.get('yCoord'), errors='coerce')
    ev['zoneCode'] = ev['details'].str.get('zoneCode')
    ev['periodNumber'] = ev['periodDescriptor'].str.get('number')
    ev['periodType'] = ev['periodDescriptor'].str.get('periodType')

    # blocked-shot coordinates are reported in the blocking team's frame (180 degree rotated), so restore the true location
    blocked = ev['typeDescKey'] == 'blocked-shot'
    ev.loc[blocked, ['xCoord', 'yCoord']] = -ev.loc[blocked, ['xCoord', 'yCoord']]

    # eventOwnerTeamId of a blocked-shot is the BLOCKING team, so the shooting team is the other team
    other_team = ev['homeTeamId'].where(ev['eventOwnerTeamId'] == ev['awayTeamId'], ev['awayTeamId'])
    ev['shotTeamId'] = ev['eventOwnerTeamId'].where(ev['typeDescKey'] != 'blocked-shot', other_team)

    # +1 means the shooting team attacks the net at x=+89 (the home team attacks right when it defends left)
    # events without 'homeTeamDefendingSide' stay NaN and are dropped later
    home_dir = ev['homeTeamDefendingSide'].map({'left': 1, 'right': -1})
    ev['attack_dir'] = home_dir.where(ev['shotTeamId'] == ev['homeTeamId'], -home_dir)

    return ev


def add_score_state(ev):
    '''
    Add the score before each event from the shooting team's perspective.
    Goal events carry the running score including that goal, so the score before an event is the
    last goal's score from the previous rows of the same game.

    Args:
        ev (DataFrame): Event frame from build_event_frame.

    Returns:
        DataFrame with added 'score_diff' (shooting team goals minus opponent goals) column.
    '''

    goals = ev['typeDescKey'] == 'goal'
    ev['home_score'] = pd.to_numeric(ev['details'].str.get('homeScore'), errors='coerce').where(goals)
    ev['away_score'] = pd.to_numeric(ev['details'].str.get('awayScore'), errors='coerce').where(goals)

    grp = ev.groupby('gameId', sort=False)
    prior_home = grp['home_score'].transform(lambda s: s.ffill().shift(1)).fillna(0)
    prior_away = grp['away_score'].transform(lambda s: s.ffill().shift(1)).fillna(0)

    is_home = (ev['shotTeamId'] == ev['homeTeamId']).fillna(False).to_numpy(dtype=bool)
    ev['score_diff'] = np.where(is_home, prior_home - prior_away, prior_away - prior_home).astype(int)
    ev.drop(columns=['home_score', 'away_score'], inplace=True)

    return ev


def add_shot_geometry(data_df):
    '''
    Calculate shot distance, angle and side relative to the net at x=+89, after flipping
    coordinates into the shooting team's attacking direction.

    Args:
        data_df (DataFrame): Shot events with 'xCoord', 'yCoord' and 'attack_dir' columns.

    Returns:
        DataFrame with added 'distance', 'angle', 'angle_signed' and 'shot_side' columns.
    '''

    # rotating the rink 180 degrees flips both x and y
    x_norm = data_df['xCoord'] * data_df['attack_dir']
    y_norm = data_df['yCoord'] * data_df['attack_dir']

    dx = NET_X - x_norm
    dy = y_norm
    data_df['distance'] = np.hypot(dx, dy)
    data_df['angle'] = np.degrees(np.arctan2(np.abs(dy), dx))

    # signed angle carries the ice side: positive is the shooter's left when facing the net
    data_df['angle_signed'] = np.degrees(np.arctan2(dy, dx))
    data_df['shot_side'] = np.select([dy > 0, dy < 0], ['left', 'right'], default='center')

    # angle the net (posts at y=+-NET_HALF_WIDTH) subtends at the shot location
    to_left_post = np.stack([dx, -NET_HALF_WIDTH - dy])
    to_right_post = np.stack([dx, NET_HALF_WIDTH - dy])
    cross = to_left_post[0] * to_right_post[1] - to_left_post[1] * to_right_post[0]
    dot = (to_left_post * to_right_post).sum(axis=0)
    data_df['net_view_angle'] = np.degrees(np.arctan2(np.abs(cross), dot))

    return data_df


def add_situation_features(data_df):
    '''
    Add situation features based on the 'situationCode' column (digits: away goalie, away skaters, home skaters, home goalie).

    Args:
        data_df (DataFrame): Shot events with 'situationCode' and 'shotTeamId' columns.

    Returns:
        DataFrame with added 'skater_diff' and 'onice_strength' columns; 'situationCode' is dropped.
    '''

    sc = data_df['situationCode'].astype(int).astype(str).str.zfill(4)
    away_g, away_s = sc.str[0].astype(int), sc.str[1].astype(int)
    home_s, home_g = sc.str[2].astype(int), sc.str[3].astype(int)

    is_home = (data_df['shotTeamId'] == data_df['homeTeamId']).to_numpy()

    skaters_for = np.where(is_home, home_s, away_s)
    skaters_against = np.where(is_home, away_s, home_s)
    opp_goalie_in = np.where(is_home, away_g, home_g)

    data_df['skater_diff'] = skaters_for - skaters_against
    empty_net = opp_goalie_in == 0
    data_df['onice_strength'] = np.select(
        [empty_net,
         data_df['skater_diff'] > 0,
         data_df['skater_diff'] < 0,
         skaters_for == 5,
         skaters_for == 4,
         skaters_for == 3],
        ['empty_net', 'pp', 'pk', '5v5', '4v4', '3v3'],
        default='other',
    )

    # add extra flag for if there is an empty net
    data_df['is_empty_net'] = empty_net.astype(int)

    data_df.drop(columns=['situationCode', 'typeDescKey', 'details'], inplace=True)

    return data_df


def add_prev_event_features(ev):
    '''
    Add features based on the previous play event in the same game and period:
    time since the previous event, rebound, rush, distance moved and shot angle change.
    The previous event's coordinates are flipped into the current shooting team's attacking frame.

    Args:
        ev (DataFrame): Event frame from build_event_frame.

    Returns:
        DataFrame with the added previous-event columns.
    '''

    grp = ev.groupby(['gameId', 'periodNumber'], sort=False)
    prev_time = grp['timeRemaining'].shift(1)
    ev['prev_type'] = grp['typeDescKey'].shift(1)
    ev['prev_owner_team'] = grp['eventOwnerTeamId'].shift(1)
    prev_zone = grp['zoneCode'].shift(1)
    prev_shot_team = grp['shotTeamId'].shift(1)

    # timeRemaining counts down, so the previous event has the larger value
    ev['time_since_prev'] = prev_time - ev['timeRemaining']
    within = lambda secs: (ev['time_since_prev'] >= 0) & (ev['time_since_prev'] <= secs)

    # a rebound is a shot by the same team within three seconds of its previous shot on goal
    ev['is_rebound'] = ((ev['prev_type'] == 'shot-on-goal') & (prev_shot_team == ev['shotTeamId']) & within(REBOUND_SECS)).fillna(False).astype(int)

    # a rush is a previous event in the shooter's defensive zone within 5 seconds or neutral zone within 3 seconds
    # zoneCode is relative to the event owner, so flip O/D when the previous event belongs to the other team
    flipped_zone = prev_zone.map({'O': 'D', 'D': 'O', 'N': 'N'})
    ev['prev_zone_rel'] = prev_zone.where(ev['prev_owner_team'] == ev['eventOwnerTeamId'], flipped_zone)
    ev['is_rush'] = (((ev['prev_zone_rel'] == 'D') & within(RUSH_DZONE_SECS)) | ((ev['prev_zone_rel'] == 'N') & within(RUSH_NZONE_SECS))).fillna(False).astype(int)

    # rink coordinates are absolute, so flip the previous event with the current shot's direction
    cur_x = ev['xCoord'] * ev['attack_dir']
    cur_y = ev['yCoord'] * ev['attack_dir']
    ev['prev_attack_x'] = grp['xCoord'].shift(1) * ev['attack_dir']
    ev['prev_attack_y'] = grp['yCoord'].shift(1) * ev['attack_dir']

    ev['distance_moved'] = np.hypot(cur_x - ev['prev_attack_x'], cur_y - ev['prev_attack_y'])
    prev_angle = np.degrees(np.arctan2(ev['prev_attack_y'], NET_X - ev['prev_attack_x']))
    cur_angle = np.degrees(np.arctan2(cur_y, NET_X - cur_x))
    ev['angle_change'] = (cur_angle - prev_angle).abs()

    # the previous event was on the other side of the y=0 centerline within CROSS_CENTER_SECS
    ev['crossed_center'] = ((ev['prev_attack_y'] * cur_y < 0) & within(CROSS_CENTER_SECS)).astype(int)

    return ev


def add_possession_features(ev):
    '''
    Add faceoff and possession-run features (within each game and period):
    time_since_faceoff is the seconds since the last faceoff.
    poss_run_events is the number of earlier events in the current possession run of the shooting team, and
    poss_run_seconds is how long that run has lasted. A run is a string of consecutive events credited to one team;
    it restarts at a faceoff, after a gap over POSSESSION_GAP_SECS, or when the other team (or a penalty) has the event.

    Args:
        ev (DataFrame): Event frame from build_event_frame.

    Returns:
        DataFrame with the added columns.
    '''

    grp = ev.groupby(['gameId', 'periodNumber'], sort=False)

    # timeRemaining counts down, so elapsed time since the faceoff is faceoff time - current time
    faceoff_time = ev['timeRemaining'].where(ev['typeDescKey'] == 'faceoff')
    ev['time_since_faceoff'] = faceoff_time.groupby([ev['gameId'], ev['periodNumber']]).ffill() - ev['timeRemaining']

    # the team that has the puck at each event; a hit is made on the other team's puck carrier and a giveaway loses the puck
    owner_has_puck = ev['typeDescKey'].isin(['faceoff', 'takeaway'])
    shooter_has_puck = ev['typeDescKey'].isin(SHOT_PLAY_TYPES)
    other_team = ev['homeTeamId'].where(ev['eventOwnerTeamId'] == ev['awayTeamId'], ev['awayTeamId'])
    ev['poss_team'] = pd.Series(pd.NA, index=ev.index, dtype='Int64')
    ev.loc[owner_has_puck, 'poss_team'] = ev.loc[owner_has_puck, 'eventOwnerTeamId']
    ev.loc[shooter_has_puck, 'poss_team'] = ev.loc[shooter_has_puck, 'shotTeamId']
    gives_puck = ev['typeDescKey'].isin(['giveaway', 'hit'])
    ev.loc[gives_puck, 'poss_team'] = other_team[gives_puck]

    # a new run starts when the possession team changes, there is no possession team, at a faceoff, or after a long gap
    gap = grp['timeRemaining'].shift(1) - ev['timeRemaining']
    same_team = ev['poss_team'] == grp['poss_team'].shift(1)
    new_run = ~(same_team.fillna(False).astype(bool)) | (ev['typeDescKey'] == 'faceoff') | (gap > POSSESSION_GAP_SECS) | gap.isna()
    run_id = new_run.groupby([ev['gameId'], ev['periodNumber']]).cumsum()
    run = ev.groupby([ev['gameId'], ev['periodNumber'], run_id], sort=False)

    # count only the events before the current one so the shot itself is not included
    ev['poss_run_events'] = run.cumcount()
    ev['poss_run_seconds'] = run['timeRemaining'].transform('first') - ev['timeRemaining']

    # earlier shot attempts (shot on goal, miss, block, goal) in the same run
    is_attempt = shooter_has_puck.astype(int)
    ev['prior_shots_in_chain'] = is_attempt.groupby([ev['gameId'], ev['periodNumber'], run_id]).cumsum() - is_attempt

    # the run only describes the shooting team when it holds the puck at this event
    no_run = ev['poss_team'] != ev['shotTeamId']
    ev.loc[no_run, ['poss_run_events', 'poss_run_seconds', 'prior_shots_in_chain']] = 0

    return ev


def add_player_hand(shot_data_df):
    '''
    Adds the shooting player's handedness to the shot data DataFrame.

    Args:
        shot_data_df (DataFrame): The shot data.

    Returns:
        DataFrame with the added 'shootsCatches' column.
    '''

    # load the player handedness cache file and update it with any new players from the shot data
    update_player_cache(shot_data_df)
    player_hand_df = load_player_cache()

    # merge the handedness information into the shot data
    shot_data_df = shot_data_df.merge(player_hand_df[['playerId', 'shootsCatches']], how='left', left_on='shootingPlayerId', right_on='playerId')
    shot_data_df.drop(columns=['playerId'], inplace=True)

    # 1 when the shot comes from the same side of the ice as the shooter's stick hand (left shooter from the left side)
    hand_side = shot_data_df['shootsCatches'].map({'L': 'left', 'R': 'right'})
    shot_data_df['is_strong_side'] = (shot_data_df['shot_side'] == hand_side).astype(int)
    
    return shot_data_df
