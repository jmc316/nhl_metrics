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
    has_backup = 'backup_id' in start_goalie_df.columns
    names = start_goalie_df.dropna(subset=['starter_id']).drop_duplicates('starter_id').set_index('starter_id')['starter_name']
    if has_backup:
        backup_names = start_goalie_df.dropna(subset=['backup_id']).drop_duplicates('backup_id').set_index('backup_id')['backup_name']
        names = pd.concat([names, backup_names[~backup_names.index.isin(names.index)]])

    # For past games, the possible starters are the distinct goalies who dressed (started or backed up) in the team's previous N games
    window = cons.start_goalie_candidate_window
    start_goalie_df[cons.start_goalie_covered_col] = np.nan
    extra_rows = []
    for team, team_df in start_goalie_df.groupby(team_col, sort=False):
        starters = team_df['starter_id'].to_numpy()
        backups = team_df['backup_id'].to_numpy() if has_backup else np.full(len(team_df), np.nan)
        played = ~pd.isna(starters)
        covered = np.full(len(team_df), np.nan)
        for i, row_idx in enumerate(team_df.index):
            if played[i]:
                lo = max(0, i - window)
                recent = set(starters[lo:i][played[lo:i]]) | set(backups[lo:i][~pd.isna(backups[lo:i])])
                # whether the rule alone would have listed the actual starter; the starter is always kept as a row,
                # so games where this is 0 must be excluded from training and validation to avoid leaking the label
                covered[i] = float(starters[i] in recent)
                candidates = recent - {starters[i]}
            else:
                candidates = set()
            for goalie_id in candidates:
                extra_rows.append((row_idx, goalie_id))
        start_goalie_df.loc[team_df.index, cons.start_goalie_covered_col] = covered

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


def add_start_xgoals(start_goalie_df, xgoal_predictions):
    '''
    Add each candidate starter's goals saved above expected (xG - goals) for the current completed game.

    Only unblocked, non-empty-net shots have an xG prediction. The value is attached only when the goalie
    on the prediction rows matches the candidate row's goalie.
    '''
    shots = xgoal_predictions.dropna(subset=[cons.xgoal_prob_col, 'goalieInNetId']).copy()
    shots['goalieInNetId'] = shots['goalieInNetId'].astype('int64')
    shots['start_gsax'] = shots[cons.xgoal_prob_col] - shots[cons.xgoal_label_col]
    goalie_game = shots.groupby([cons.game_id_col, 'goalieInNetId'], as_index=False)['start_gsax'].sum()

    candidates = start_goalie_df[[cons.game_id_col, 'starter_id']].copy()
    candidates['starter_id'] = candidates['starter_id'].astype('Int64')
    merged = candidates.merge(
        goalie_game,
        left_on=[cons.game_id_col, 'starter_id'],
        right_on=[cons.game_id_col, 'goalieInNetId'],
        how='left',
        validate='many_to_one',
    )
    start_goalie_df['start_gsax'] = merged['start_gsax'].to_numpy()
    return start_goalie_df


def goalie_feats(start_goalie_df):
    '''
    Adds goalie-specific features to the starting goalie DataFrame.

    Parameters:
    start_goalie_df (pd.DataFrame): The DataFrame containing the starting goalie information for each game.

    Returns:
    start_goalie_df (pd.DataFrame): The updated starting goalie DataFrame with added features.
    '''

    team_col, time_col = cons.team_name_col, cons.starttime_est_col
    s = _team_sorted(start_goalie_df)
    n = len(s)
    windows, day_windows, cap = cons.start_goalie_share_windows, cons.start_goalie_day_windows, cons.start_goalie_gap_cap

    out = {name: np.full(n, np.nan) for name in [
        'days_since_last_start', 'games_since_last_start', 'dressed_last_game', 'prev_start_gsax', 'gsax_last_5', 'prev_start_pulled',
        'start_streak', 'shots_last_7d', 'toi_last_7d', 'team_b2b_repeat_rate', 'team_rest_repeat_rate', 'team_repeat_rate_20',
        *[f'start_share_last_{w}_games' for w in windows], *[f'starts_last_{d}_days' for d in day_windows]]}

    starter_mask = (s[cons.start_goalie_label_col] == 1).to_numpy()
    has_goalie = s['starter_id'].notna().to_numpy()
    times = s[time_col].to_numpy()
    goalies = s['starter_id'].to_numpy()
    backups = s['backup_id'].to_numpy() if 'backup_id' in s.columns else np.full(n, np.nan)
    toi, sa = s['toi'].to_numpy(dtype=float), s['sa'].to_numpy(dtype=float)
    pulled = np.where(~np.isnan(toi), (toi < 3300).astype(float), np.nan)
    start_gsax = s['start_gsax'].to_numpy(dtype=float) if 'start_gsax' in s.columns else np.full(n, np.nan)

    def last_known(values, k):
        '''Last non-NaN value among the first k entries (NaN when none).'''
        idx = np.maximum.accumulate(np.where(np.isnan(values), -1, np.arange(len(values))))
        pos = idx[np.maximum(k - 1, 0)]
        return np.where((k > 0) & (pos >= 0), values[np.maximum(pos, 0)], np.nan)

    for positions in s.groupby(team_col, sort=False).indices.values():
        # a goalie's history only uses the rows where they actually started
        team_starts = positions[starter_mask[positions]]
        start_times = times[team_starts]

        # dressed (started or backed up) in the team's previous game
        game_rows = positions[has_goalie[positions]]
        if len(team_starts):
            prev = np.searchsorted(start_times, times[game_rows], side='left') - 1
            prev_idx = team_starts[np.maximum(prev, 0)]
            dressed = (prev >= 0) & ((goalies[game_rows] == goalies[prev_idx]) | (goalies[game_rows] == backups[prev_idx]))
            out['dressed_last_game'][game_rows] = dressed

            # whether each start repeated the team's previous starter, split by back-to-back or rested
            starter_seq = goalies[team_starts]
            repeat = np.concatenate([[np.nan], (starter_seq[1:] == starter_seq[:-1]).astype(float)])
            start_dates = start_times.astype('datetime64[D]')
            is_b2b = np.concatenate([[False], (start_dates[1:] - start_dates[:-1]).astype(int) == 1])
            known = ~np.isnan(repeat)
            cum = lambda v: np.concatenate([[0.0], np.cumsum(v)])
            b2b_n, b2b_hit = cum(known & is_b2b), cum(np.where(known & is_b2b, repeat, 0.0))
            rest_n, rest_hit = cum(known & ~is_b2b), cum(np.where(known & ~is_b2b, repeat, 0.0))
            all_n, all_hit = cum(known), cum(np.where(known, repeat, 0.0))
            run = np.ones(len(starter_seq), dtype=int)
            for j in range(1, len(run)):
                run[j] = run[j - 1] + 1 if starter_seq[j] == starter_seq[j - 1] else 1

            i = np.searchsorted(start_times, times[game_rows], side='left')
            lo = np.maximum(i - 20, 0)
            window_n = all_n[i] - all_n[lo]
            # smoothed toward 0.5 for teams with few observations
            out['team_b2b_repeat_rate'][game_rows] = (b2b_hit[i] + 1.5) / (b2b_n[i] + 3)
            out['team_rest_repeat_rate'][game_rows] = (rest_hit[i] + 1.5) / (rest_n[i] + 3)
            out['team_repeat_rate_20'][game_rows] = np.where(window_n >= 3, (all_hit[i] - all_hit[lo]) / np.maximum(window_n, 1), np.nan)
            prev_run = np.where(i > 0, run[np.maximum(i - 1, 0)], 0)
            prev_starter = starter_seq[np.maximum(i - 1, 0)]
            out['start_streak'][game_rows] = np.where((i > 0) & (goalies[game_rows] == prev_starter), prev_run, 0)

        for goalie in pd.unique(goalies[game_rows]):
            rows = positions[has_goalie[positions] & (goalies[positions] == goalie)]
            g_starts = team_starts[goalies[team_starts] == goalie]
            g_times = times[g_starts]
            if len(g_starts) == 0:
                # goalie with no starts yet (e.g. newly rostered)
                out['days_since_last_start'][rows] = cap
                out['games_since_last_start'][rows] = cap
                out['prev_start_pulled'][rows] = 0.0
                for w in windows:
                    out[f'start_share_last_{w}_games'][rows] = 0.0
                for d in day_windows:
                    out[f'starts_last_{d}_days'][rows] = 0
                out['shots_last_7d'][rows] = 0.0
                out['toi_last_7d'][rows] = 0.0
                continue
            g_pos = np.searchsorted(start_times, g_times, side='left')  # team game number of each start
            t = times[rows]
            # Left bounds exclude the current puck drop, even when the row is a known historical starter.
            i = np.searchsorted(start_times, t, side='left')  # team starts played before each row
            k = np.searchsorted(g_times, t, side='left')  # this goalie's starts before each row
            last = np.maximum(k - 1, 0)
            has_prev = k > 0

            days = (t - g_times[last]) // np.timedelta64(1, 'D') + 1
            out['days_since_last_start'][rows] = np.where(has_prev, np.minimum(days, cap), cap)
            out['games_since_last_start'][rows] = np.where(has_prev, np.minimum(i - g_pos[last] - 1, cap), cap)

            for w in windows:
                counts = k - np.searchsorted(g_pos, i - w, side='left')
                out[f'start_share_last_{w}_games'][rows] = np.where(i > 0, counts / np.maximum(np.minimum(i, w), 1), 0.0)
            for d in day_windows:
                delta = np.timedelta64(d, 'D')
                out[f'starts_last_{d}_days'][rows] = k - np.searchsorted(g_times, t - delta, side='left')

            # workload over the goalie's starts in the previous 7 days
            lo7 = np.searchsorted(g_times, t - np.timedelta64(7, 'D'), side='left')
            cum_sa = np.concatenate([[0.0], np.nan_to_num(sa[g_starts]).cumsum()])
            cum_toi = np.concatenate([[0.0], np.nan_to_num(toi[g_starts]).cumsum()])
            out['shots_last_7d'][rows] = cum_sa[k] - cum_sa[lo7]
            out['toi_last_7d'][rows] = cum_toi[k] - cum_toi[lo7]

            out['prev_start_gsax'][rows] = last_known(start_gsax[g_starts], k)
            cum_gsax = np.concatenate([[0.0], np.nan_to_num(start_gsax[g_starts]).cumsum()])
            lo5 = np.maximum(k - 5, 0)
            out['gsax_last_5'][rows] = (cum_gsax[k] - cum_gsax[lo5]) / np.maximum(np.minimum(k, 5), 1)
            out['prev_start_pulled'][rows] = np.nan_to_num(last_known(pulled[g_starts], k), nan=0.0)

    result = pd.DataFrame(out, index=s.index)
    result['is_started_prev_game'] = (result['games_since_last_start'] == 0).astype(int)
    for col in ['days_since_last_start', 'games_since_last_start', 'prev_start_pulled', 'dressed_last_game', 'start_streak']:
        result[col] = result[col].fillna(cap if col.endswith('last_start') else 0).astype(int)
    for d in day_windows:
        result[f'starts_last_{d}_days'] = result[f'starts_last_{d}_days'].fillna(0).astype(int)

    for col in result.columns:
        start_goalie_df[col] = result[col].reindex(start_goalie_df.index)

    return start_goalie_df


def pool_feats(start_goalie_df):
    '''
    Adds features comparing each candidate goalie with the other candidates of the same team-game (its pool).
    Run after goalie_feats, since these are built from its columns.

    Parameters:
    start_goalie_df (pd.DataFrame): The DataFrame containing the candidate goalie rows with the goalie features.

    Returns:
    start_goalie_df (pd.DataFrame): The updated DataFrame with pool_size, pool_share_N / lead_share_N for each start share
        window, and games_since_last_start_rel / days_since_last_start_rel (the gap above the pool's most recent starter).
    '''

    pool = start_goalie_df.groupby([cons.game_id_col, cons.team_name_col])
    result = pd.DataFrame(index=start_goalie_df.index)
    result['pool_size'] = pool['starter_id'].transform('size')

    for w in cons.start_goalie_share_windows:
        share = start_goalie_df[f'start_share_last_{w}_games']
        total = share.groupby([start_goalie_df[cons.game_id_col], start_goalie_df[cons.team_name_col]]).transform('sum')
        result[f'pool_share_{w}'] = (share / total).where(total > 0, 0.0)

        # lead over the best other candidate (the goalie's own share when alone); ties give a lead of 0
        ranked = share.groupby([start_goalie_df[cons.game_id_col], start_goalie_df[cons.team_name_col]]).rank(method='first', ascending=False)
        top = share.where(ranked == 1).groupby([start_goalie_df[cons.game_id_col], start_goalie_df[cons.team_name_col]]).transform('max')
        second = share.where(ranked == 2).groupby([start_goalie_df[cons.game_id_col], start_goalie_df[cons.team_name_col]]).transform('max')
        others_best = np.where(ranked == 1, second.fillna(0.0), top)
        result[f'lead_share_{w}'] = share - others_best

    for col in ['games_since_last_start', 'days_since_last_start']:
        result[f'{col}_rel'] = start_goalie_df[col] - pool[col].transform('min')

    for col in result.columns:
        start_goalie_df[col] = result[col]

    return start_goalie_df


def team_feats(start_goalie_df):
    '''
    Adds team-specific features to the starting goalie DataFrame.

    Parameters:
    start_goalie_df (pd.DataFrame): The DataFrame containing the starting goalie data.

    Returns:
    start_goalie_df (pd.DataFrame): The updated DataFrame with team-specific features.
    '''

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

    team_col, time_col = cons.team_name_col, cons.starttime_est_col
    opp_window = cons.start_goalie_opp_window
    s = _team_sorted(start_goalie_df)
    games = _game_rows(start_goalie_df)
    opp_codes = s['opp'].to_numpy()
    game_times = s[time_col].to_numpy()
    n = len(s)

    points_pct = np.full(n, np.nan)

    for team, team_s in games.groupby(team_col, sort=False):
        rows = np.flatnonzero(opp_codes == team)
        if len(rows) == 0:
            continue
        t_times = team_s[time_col].to_numpy()
        # number of the opponent's games strictly before each row's start time
        k = np.searchsorted(t_times, game_times[rows], side='left')
        has_prev = k > 0

        lo = np.maximum(k - opp_window, 0)
        cum = lambda col: np.concatenate([[0.0], np.nan_to_num(team_s[col].to_numpy(dtype=float)).cumsum()])
        pf = cum('points_for')
        pf_w = pf[k] - pf[lo]
        with np.errstate(divide='ignore', invalid='ignore'):
            points_pct[rows] = np.where(has_prev, pf_w / ((k - lo) * 2), np.nan)

    result = pd.DataFrame({
        f'opp_points_{opp_window}g_pct': points_pct,
    }, index=s.index)

    for col in result.columns:
        start_goalie_df[col] = result[col].reindex(start_goalie_df.index)

    return start_goalie_df