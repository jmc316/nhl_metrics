import numpy as np
import pandas as pd
import constants as cons


def _team_sorted(df):
    '''Returns a copy ordered by team then start time (stable), keeping the original index.'''
    return df.sort_values([cons.team_name_col, cons.starttime_est_col], kind='stable')


def _game_rows(df):
    '''One row per team-game (actual starter or unplayed game), dropping the added non-starter candidate rows, sorted by team then start time.'''
    return _team_sorted(df[df[cons.start_goalie_label_col] != 0].drop_duplicates([cons.game_id_col, cons.team_name_col]))


def _assign_game_feats(df, game_result, game_rows):
    '''Copies team-game level features onto every row (including candidate rows) of the same game and team.'''
    keys = [cons.game_id_col, cons.team_name_col]
    feats = game_rows[keys].join(game_result).drop_duplicates(keys)
    merged = df[keys].merge(feats, on=keys, how='left')
    for col in game_result.columns:
        df[col] = merged[col].to_numpy()
    return df


def add_possible_starters(start_goalie_df, team_goalies_dict):
    '''
    Adds a team-goalie row for every game for the goalies who didn't start

    Parameters:
    start_goalie_df (pd.DataFrame): The DataFrame containing the starting goalie information for each game.

    Returns:
    start_goalie_df (pd.DataFrame): The updated DataFrame with a 'possible_starter' column.
    '''

    team_col, time_col = cons.team_name_col, cons.starttime_est_col
    stat_cols = ['toi', 'sa', 'saves', 'ga', 'decision']

    start_goalie_df = start_goalie_df.sort_values([team_col, time_col], kind='stable').reset_index(drop=True)
    start_goalie_df[cons.start_goalie_label_col] = start_goalie_df['starter_id'].notna().astype(float).where(start_goalie_df['starter_id'].notna())
    names = start_goalie_df.dropna(subset=['starter_id']).drop_duplicates('starter_id').set_index('starter_id')['starter_name']

    # For past games, the possible starters are the distinct goalies who started in the team's previous 20 games
    extra_rows = []
    for team, team_df in start_goalie_df.groupby(team_col, sort=False):
        starters = team_df['starter_id'].to_numpy()
        played = ~pd.isna(starters)
        for i, row_idx in enumerate(team_df.index):
            if played[i]:
                # distinct goalies who started in the team's previous 20 games, excluding the actual starter
                candidates = set(starters[max(0, i - 20):i][played[max(0, i - 20):i]]) - {starters[i]}
            else:
                candidates = set()
            for goalie_id in candidates:
                extra_rows.append((row_idx, goalie_id))

    if extra_rows:
        idx, ids = zip(*extra_rows)
        extra = start_goalie_df.loc[list(idx)].copy()
        extra['starter_id'] = list(ids)
        extra['starter_name'] = extra['starter_id'].map(names)
        extra[stat_cols] = np.nan
        extra[cons.start_goalie_label_col] = 0
        start_goalie_df = pd.concat([start_goalie_df, extra], ignore_index=True)

    # team_goalies_dict (keyed by team name) holds the current possible goalies. Use them for all unplayed games,
    # replacing the placeholder row that has no goalie. The label stays NaN since the starter is unknown.
    future_rows = []
    for team_name, goalies in team_goalies_dict.items():
        placeholder = start_goalie_df['starter_id'].isna() & (start_goalie_df[team_col] == team_name)
        if team_name is None or not goalies or not placeholder.any():
            continue
        games = start_goalie_df.loc[placeholder]
        for goalie_id in goalies:
            future = games.copy()
            future['starter_id'] = goalie_id
            future['starter_name'] = names.get(goalie_id, np.nan)
            future_rows.append(future)
        start_goalie_df = start_goalie_df.drop(index=games.index)

    if future_rows:
        start_goalie_df = pd.concat([start_goalie_df, *future_rows], ignore_index=True)
    start_goalie_df = start_goalie_df.sort_values([team_col, time_col], kind='stable').reset_index(drop=True)

    return start_goalie_df


def goalie_feats(start_goalie_df):
    '''
    Adds goalie-specific features to the starting goalie DataFrame.

    Parameters:
    start_goalie_df (pd.DataFrame): The DataFrame containing the starting goalie information for each game.

    Returns:
    start_goalie_df (pd.DataFrame): The updated starting goalie DataFrame with added features.
    '''

    print('Creating Starting Goalie goalie-specific Features...')

    team_col, time_col = cons.team_name_col, cons.starttime_est_col
    s = _team_sorted(start_goalie_df)
    n = len(s)
    windows, day_windows = [5, 10, 20], [7, 14]

    out = {name: np.full(n, np.nan) for name in [
        'days_since_last_start', 'games_since_last_start', 'prev_start_gaa', 'prev_start_save_pct', 'prev_start_pulled',
        *[f'start_share_last_{w}_games' for w in windows], *[f'starts_last_{d}_days' for d in day_windows]]}

    starter_mask = (s[cons.start_goalie_label_col] == 1).to_numpy()
    has_goalie = s['starter_id'].notna().to_numpy()
    times = s[time_col].to_numpy()
    goalies = s['starter_id'].to_numpy()
    toi, sa = s['toi'].to_numpy(dtype=float), s['sa'].to_numpy(dtype=float)
    ga, saves = s['ga'].to_numpy(dtype=float), s['saves'].to_numpy(dtype=float)
    valid = ~np.isnan(ga) & ~np.isnan(saves) & ~np.isnan(toi) & ~np.isnan(sa)
    with np.errstate(divide='ignore', invalid='ignore'):
        gaa = np.where(valid, ga / (toi / 3600), np.nan)
        save_pct = np.where(valid, np.where(sa > 0, saves / sa, 1.0), np.nan)
    pulled = np.where(~np.isnan(toi), (toi < 3300).astype(float), np.nan)

    def last_known(values, k):
        '''Last non-NaN value among the first k entries (NaN when none).'''
        idx = np.maximum.accumulate(np.where(np.isnan(values), -1, np.arange(len(values))))
        pos = idx[np.maximum(k - 1, 0)]
        return np.where((k > 0) & (pos >= 0), values[np.maximum(pos, 0)], np.nan)

    for positions in s.groupby(team_col, sort=False).indices.values():
        # a goalie's history only uses the rows where they actually started
        team_starts = positions[starter_mask[positions]]
        start_times = times[team_starts]
        for goalie in pd.unique(goalies[positions[has_goalie[positions]]]):
            rows = positions[has_goalie[positions] & (goalies[positions] == goalie)]
            g_starts = team_starts[goalies[team_starts] == goalie]
            g_times = times[g_starts]
            if len(g_starts) == 0:
                # goalie with no starts yet (e.g. newly rostered)
                out['days_since_last_start'][rows] = 14
                out['games_since_last_start'][rows] = 14
                out['prev_start_pulled'][rows] = 0.0
                for w in windows:
                    out[f'start_share_last_{w}_games'][rows] = 0.0
                for d in day_windows:
                    out[f'starts_last_{d}_days'][rows] = 0
                continue
            g_pos = np.searchsorted(start_times, g_times, side='left')  # team game number of each start
            t = times[rows]
            i = np.searchsorted(start_times, t, side='left')  # team starts played before each row
            k = np.searchsorted(g_times, t, side='left')  # this goalie's starts before each row
            last = np.maximum(k - 1, 0)
            has_prev = k > 0

            days = (t - g_times[last]) // np.timedelta64(1, 'D') + 1
            out['days_since_last_start'][rows] = np.where(has_prev, np.minimum(days, 14), 14)
            out['games_since_last_start'][rows] = np.where(has_prev, np.minimum(i - g_pos[last] - 1, 14), 14)

            for w in windows:
                counts = k - np.searchsorted(g_pos, i - w, side='left')
                out[f'start_share_last_{w}_games'][rows] = np.where(i > 0, counts / np.maximum(np.minimum(i, w), 1), 0.0)
            for d in day_windows:
                delta = np.timedelta64(d, 'D')
                out[f'starts_last_{d}_days'][rows] = k - np.searchsorted(g_times, t - delta, side='left')

            out['prev_start_gaa'][rows] = last_known(gaa[g_starts], k)
            out['prev_start_save_pct'][rows] = last_known(save_pct[g_starts], k)
            out['prev_start_pulled'][rows] = np.nan_to_num(last_known(pulled[g_starts], k), nan=0.0)

    result = pd.DataFrame(out, index=s.index)
    result['is_started_prev_game'] = (result['games_since_last_start'] == 0).astype(int)
    for col in ['days_since_last_start', 'games_since_last_start', 'prev_start_pulled']:
        result[col] = result[col].fillna(14 if col != 'prev_start_pulled' else 0).astype(int)
    for d in day_windows:
        result[f'starts_last_{d}_days'] = result[f'starts_last_{d}_days'].fillna(0).astype(int)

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

    s = _game_rows(start_goalie_df)
    game_date = s[cons.starttime_est_col].dt.normalize()
    by_team = game_date.groupby(s[cons.team_name_col], sort=False)
    since_prev = (game_date - by_team.shift(1)).dt.days
    until_next = (by_team.shift(-1) - game_date).dt.days

    result = pd.DataFrame(index=s.index)
    result['back_to_back_game'] = (since_prev == 1).astype(int)
    result['game_tomorrow'] = (until_next == 1).astype(int)
    result['team_rest_days'] = since_prev.fillna(14).clip(upper=14).astype(int)
    result['season_game_number'] = s.groupby([cons.team_name_col, cons.season_name_col], sort=False).cumcount() + 1

    return _assign_game_feats(start_goalie_df, result, s)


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
    games = _game_rows(start_goalie_df)
    opp_codes = s['opp'].to_numpy()
    game_times = s[time_col].to_numpy()
    n = len(s)

    rest_days = np.full(n, 14)
    back_to_back = np.zeros(n, dtype=int)
    corsi_pct = np.full(n, np.nan)
    points_pct = np.full(n, np.nan)

    for team, team_s in games.groupby(team_col, sort=False):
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