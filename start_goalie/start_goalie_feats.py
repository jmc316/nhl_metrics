import numpy as np
import pandas as pd
import constants as cons


def _team_sorted(df):
    '''Returns a copy ordered by team then start time (stable), keeping the original index.'''
    return df.sort_values([cons.team_name_col, cons.starttime_est_col], kind='stable')


def _past_start_share(team_codes, goalie_codes, window):
    '''Share of the previous `window` team games started by the same goalie (0 for a team's first game).'''
    out = np.zeros(len(goalie_codes))
    for team in np.unique(team_codes):
        pos = np.flatnonzero(team_codes == team)
        g = pd.factorize(goalie_codes[pos])[0]
        n = len(pos)
        onehot = np.zeros((n + 1, g.max() + 1))
        onehot[np.arange(1, n + 1), g] = 1
        cum = onehot.cumsum(axis=0)
        i = np.arange(n)
        lo = np.maximum(0, i - window)
        counts = cum[i, g] - cum[lo, g]
        out[pos] = np.where(i > 0, counts / np.maximum(i - lo, 1), 0.0)
    return out


def goalie_feats(start_goalie_df):
    '''
    Adds goalie-specific features to the starting goalie DataFrame.

    Parameters:
    start_goalie_df (pd.DataFrame): The DataFrame containing the starting goalie information for each game.

    Returns:
    start_goalie_df (pd.DataFrame): The updated starting goalie DataFrame with added features.
    '''

    print('Creating Starting Goalie goalie-specific Features...')

    s = _team_sorted(start_goalie_df)
    team_col, time_col = cons.team_name_col, cons.starttime_est_col
    by_goalie = s.groupby([team_col, 'starter_id'], sort=False)
    result = pd.DataFrame(index=s.index)

    # days_since_last_start and games_since_last_start (capped at 14)
    team_pos = s.groupby(team_col, sort=False).cumcount()
    prev_time = by_goalie[time_col].shift(1)
    prev_pos = team_pos.groupby([s[team_col], s['starter_id']], sort=False).shift(1)
    result['days_since_last_start'] = ((s[time_col] - prev_time).dt.days + 1).fillna(14).clip(upper=14).astype(int)
    result['games_since_last_start'] = (team_pos - prev_pos - 1).fillna(14).clip(upper=14).astype(int)
    result['is_started_prev_game'] = (result['games_since_last_start'] == 0).astype(int)

    team_codes = pd.factorize(s[team_col])[0]
    goalie_codes = s['starter_id'].to_numpy()

    # start share over 5/10/20 game windows
    for window in [5, 10, 20]:
        result[f'start_share_last_{window}_games'] = _past_start_share(team_codes, goalie_codes, window)

    # starts in the last 7/14 days
    for window in [7, 14]:
        col = np.zeros(len(s), dtype=int)
        times = s[time_col].to_numpy()
        delta = np.timedelta64(window, 'D')
        for positions in by_goalie.indices.values():
            t = times[positions]
            col[positions] = np.searchsorted(t, t, side='left') - np.searchsorted(t, t - delta, side='left')
        result[f'starts_last_{window}_days'] = col

    # previous start's GAA and Save% (last start with complete stats)
    valid = s[['ga', 'saves', 'toi', 'sa']].notna().all(axis=1)
    gaa = (s['ga'] / (s['toi'] / 3600)).where(valid)
    save_pct = (s['saves'] / s['sa']).where(s['sa'] > 0, 1.0).where(valid)
    for name, values in [('prev_start_gaa', gaa), ('prev_start_save_pct', save_pct)]:
        result[name] = values.groupby([s[team_col], s['starter_id']], sort=False).transform(lambda x: x.shift(1).ffill())

    # whether the goalie was pulled in their previous start
    pulled = (s['toi'] < 3300).astype(float).where(s['toi'].notna())
    prev_pulled = pulled.groupby([s[team_col], s['starter_id']], sort=False).transform(lambda x: x.shift(1).ffill())
    result['prev_start_pulled'] = prev_pulled.fillna(0).astype(int)

    for col in result.columns:
        start_goalie_df[col] = result[col].reindex(start_goalie_df.index)

    return start_goalie_df


def team_feats(start_goalie_df):
    '''
    Adds team-specific features to the starting goalie DataFrame.

    Parameters:
    start_goalie_df (pd.DataFrame): The DataFrame containing the starting goalie data.

    Returns:
    start_goalie_df (pd.DataFrame): The updated DataFrame with team-specific features.
    '''

    print('Creating Starting Goalie team-specific Features...')

    s = _team_sorted(start_goalie_df)
    game_date = s[cons.starttime_est_col].dt.normalize()
    by_team = game_date.groupby(s[cons.team_name_col], sort=False)
    since_prev = (game_date - by_team.shift(1)).dt.days
    until_next = (by_team.shift(-1) - game_date).dt.days

    result = pd.DataFrame(index=s.index)
    result['back_to_back_game'] = (since_prev == 1).astype(int)
    result['game_tomorrow'] = (until_next == 1).astype(int)
    result['team_rest_days'] = since_prev.fillna(14).clip(upper=14).astype(int)
    result['season_game_number'] = s.groupby([cons.team_name_col, cons.season_name_col], sort=False).cumcount() + 1

    for col in result.columns:
        start_goalie_df[col] = result[col].reindex(start_goalie_df.index)

    return start_goalie_df


def opp_feats(start_goalie_df):
    '''
    Adds opponent-specific features to the starting goalie DataFrame.

    Parameters:
    start_goalie_df (pd.DataFrame): The DataFrame containing the starting goalie data.

    Returns:
    start_goalie_df (pd.DataFrame): The updated DataFrame with opponent-specific features.
    '''

    print('Creating Starting Goalie opponent-specific Features...')

    team_col, time_col = cons.team_name_col, cons.starttime_est_col
    s = _team_sorted(start_goalie_df)
    opp_codes = s['opp'].to_numpy()
    game_times = s[time_col].to_numpy()
    n = len(s)

    rest_days = np.full(n, 14)
    back_to_back = np.zeros(n, dtype=int)
    corsi_pct = np.full(n, np.nan)
    points_pct = np.full(n, np.nan)

    for team, team_s in s.groupby(team_col, sort=False):
        rows = np.flatnonzero(opp_codes == team)
        if len(rows) == 0:
            continue
        t_times = team_s[time_col].to_numpy()
        # number of the opponent's games strictly before each row's start time
        k = np.searchsorted(t_times, game_times[rows], side='left')
        has_prev = k > 0

        last_date = t_times[np.maximum(k - 1, 0)].astype('datetime64[D]')
        days = (game_times[rows].astype('datetime64[D]') - last_date).astype(int)
        rest_days[rows[has_prev]] = np.minimum(days[has_prev], 14)
        back_to_back[rows[has_prev & (days == 1)]] = 1

        lo = np.maximum(k - 20, 0)
        cum = lambda col: np.concatenate([[0.0], np.nan_to_num(team_s[col].to_numpy(dtype=float)).cumsum()])
        cf, ca, pf = cum('corsi_for'), cum('corsi_against'), cum('points_for')
        cf_w, ca_w, pf_w = cf[k] - cf[lo], ca[k] - ca[lo], pf[k] - pf[lo]
        with np.errstate(divide='ignore', invalid='ignore'):
            corsi_pct[rows] = np.where(has_prev, cf_w / (cf_w + ca_w), np.nan)
            points_pct[rows] = np.where(has_prev, pf_w / ((k - lo) * 2), np.nan)

    result = pd.DataFrame({
        'opp_rest_days': rest_days,
        'opp_back_to_back': back_to_back,
        'opp_corsi_20g_pct': corsi_pct,
        'opp_points_20g_pct': points_pct,
    }, index=s.index)

    for col in result.columns:
        start_goalie_df[col] = result[col].reindex(start_goalie_df.index)

    return start_goalie_df