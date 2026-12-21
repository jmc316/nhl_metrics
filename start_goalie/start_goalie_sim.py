import contextlib
import io

import numpy as np
import pandas as pd
import constants as cons
import start_goalie.start_goalie_feats as sgf

_STAT_COLS = ['toi', 'sa', 'saves', 'ga', 'start_gsax']
_SIM, _ORIG_GAME, _ORIG_TEAM, _ORIG_IDX, _STEP = '_sim', '_orig_game', '_orig_team', '_orig_idx', '_step'
_GROUP_KEYS = [cons.game_id_col, cons.team_name_col]


def _universes(df, n_sims):
    '''
    Copies df once per simulation. Each copy gets its own team names, opponent names and game ids, so the feature
    functions treat every simulation as an independent league and can run on all of them in a single call.
    '''
    copies = []
    for sim in range(n_sims):
        copy = df.copy()
        copy[_SIM] = sim
        copy[_ORIG_GAME] = copy[cons.game_id_col]
        copy[_ORIG_TEAM] = copy[cons.team_name_col]
        copy[cons.game_id_col] = copy[cons.game_id_col].astype('int64') * 1000 + sim
        copy[cons.team_name_col] = copy[cons.team_name_col] + '#' + str(sim)
        copy['opp'] = copy['opp'] + '#' + str(sim)
        copies.append(copy)
    return pd.concat(copies, ignore_index=True)


def _sample_one(df, prob, rng):
    '''Index label of one row per team-game, drawn with probability prob (rows of a game need not be adjacent).'''
    codes = pd.factorize(pd.MultiIndex.from_frame(df[_GROUP_KEYS]))[0]
    prob = pd.Series(np.asarray(prob, dtype=float), index=df.index)
    total = prob.groupby(codes).transform('sum')
    cum = prob.groupby(codes).cumsum()
    draw = rng.random(codes.max() + 1)[codes]
    hit = pd.Series(cum.to_numpy() >= draw * total.to_numpy(), index=df.index) & (total > 0)
    return hit.groupby(codes).idxmax()


def _quiet(func, df):
    with contextlib.redirect_stdout(io.StringIO()):
        return func(df)


def simulate_future_probs(start_goalie_df, model, n_sims=None, history_games=None, seed=0):
    '''
    Estimates each candidate's chance of starting every unplayed game by rolling the schedule forward.

    For each team's next unplayed game the model scores the candidates and one starter (and one backup) is drawn from
    those probabilities. The draw is then treated as history when building the features of the team's following game,
    so streaks, rest and recent-start features evolve across the schedule instead of freezing at today's values.
    Every simulation is independent. A game's final probability is the average of the model's probability for the
    candidate across simulations.

    Parameters:
    start_goalie_df (pd.DataFrame): Candidate rows with features; unplayed games have a NaN label and a goalie id.
        Call before add_start_probabilities, which fills the label of unplayed games.
    model: The fitted model returned by model_train (needs predict_proba on a frame of candidate rows).
    n_sims (int, optional): Number of simulations. Defaults to cons.start_goalie_n_sims.
    history_games (int, optional): Team games of history kept before the current season's start. Defaults to
        cons.start_goalie_sim_history_games, which must cover the longest share window.
    seed (int, optional): Seed of the random draws.

    Returns:
    pd.Series: Probability of starting for each unplayed candidate row, indexed like start_goalie_df and summing to 1
        within each team-game.
    '''

    n_sims = n_sims or cons.start_goalie_n_sims
    history_games = history_games or cons.start_goalie_sim_history_games
    label, team_col, time_col = cons.start_goalie_label_col, cons.team_name_col, cons.starttime_est_col
    rng = np.random.default_rng(seed)

    df = start_goalie_df.copy()
    df[_ORIG_IDX] = start_goalie_df.index
    future = df[df[label].isna() & df['starter_id'].notna()].copy()
    if future.empty:
        return pd.Series(dtype=float)

    played = df[df[label].notna()]
    # one starter row per team-game gives each team's played games
    starts = played[played[label] == 1]
    current_season = future.sort_values(time_col)[cons.season_name_col].iloc[0]
    n_current = starts[starts[cons.season_name_col] == current_season].groupby(team_col).size()
    keep = []
    for team, team_starts in starts.groupby(team_col):
        n_keep = int(n_current.get(team, 0)) + history_games
        cutoff = team_starts[time_col].sort_values().iloc[-min(n_keep, len(team_starts))]
        keep.append(played[(played[team_col] == team) & (played[time_col] >= cutoff)])
    history = pd.concat(keep)

    # an unplayed start is assumed to be an average one, so workload and previous-start features stay realistic
    average_start = starts[_STAT_COLS].mean()

    history = _universes(history, n_sims)
    # Batch each team's nth future game together, even when teams play on different dates.
    future[_STEP] = future.groupby(team_col)[time_col].rank(method='dense').astype(int)
    future = _universes(future, n_sims)

    prob_sum = {}
    for step in sorted(future[_STEP].unique()):
        targets = future[future[_STEP] == step].copy()
        current = pd.concat([history, targets], ignore_index=True)
        for feature_func in (sgf.goalie_feats, sgf.pool_feats, sgf.team_feats, sgf.opp_feats):
            current = _quiet(feature_func, current)
        scored = current.iloc[len(history):].copy()
        prob = pd.Series(model.predict_proba(scored), index=scored.index)

        # Average model probabilities; sampled winners only advance each simulation's history.
        for orig_idx, p in zip(scored[_ORIG_IDX], prob):
            prob_sum[orig_idx] = prob_sum.get(orig_idx, 0.0) + p

        starter = _sample_one(scored, prob, rng)
        is_starter = scored.index.isin(starter.to_numpy())
        # the backup is drawn from the other candidates in proportion to their probabilities
        rest = scored[~is_starter]
        backup_of = {}
        if len(rest):
            backup = _sample_one(rest, prob[~is_starter], rng)
            picked = rest.loc[backup.to_numpy()]
            backup_of = dict(zip(zip(picked[cons.game_id_col], picked[team_col]), picked['starter_id']))

        resolved = targets.copy()
        resolved[label] = np.where(is_starter, 1.0, 0.0)
        for col, value in average_start.items():
            resolved[col] = np.where(is_starter, value, np.nan)
        resolved['backup_id'] = [backup_of.get(key, np.nan) for key in zip(resolved[cons.game_id_col], resolved[team_col])]
        history = pd.concat([history, resolved.drop(columns=[_STEP])], ignore_index=True)

    probs = pd.Series(prob_sum) / n_sims
    probs.index.name = None
    return probs.sort_index()
