import argparse
import time

import pandas as pd

import constants as cons
from nhl_client import get_goalie_data
from schedule import load_sched_df
from utils.file_utils import csvSave


GOALIE_COLUMNS = [
    cons.starttime_est_col,
    cons.home_goalie_name_col,
    cons.home_goalie_id_col,
    cons.home_starter_col,
    cons.home_toi_secs_col,
    cons.home_ev_shots_against_col,
    cons.home_ev_saves_col,
    cons.home_ev_goals_against_col,
    cons.home_sh_shots_against_col,
    cons.home_sh_saves_col,
    cons.home_sh_goals_against_col,
    cons.home_pp_shots_against_col,
    cons.home_pp_saves_col,
    cons.home_pp_goals_against_col,
    cons.home_tot_shots_against_col,
    cons.home_tot_saves_col,
    cons.home_tot_goals_against_col,
    cons.home_decision_col,
    cons.away_goalie_name_col,
    cons.away_goalie_id_col,
    cons.away_starter_col,
    cons.away_toi_secs_col,
    cons.away_ev_shots_against_col,
    cons.away_ev_saves_col,
    cons.away_ev_goals_against_col,
    cons.away_sh_shots_against_col,
    cons.away_sh_saves_col,
    cons.away_sh_goals_against_col,
    cons.away_pp_shots_against_col,
    cons.away_pp_saves_col,
    cons.away_pp_goals_against_col,
    cons.away_tot_shots_against_col,
    cons.away_tot_saves_col,
    cons.away_tot_goals_against_col,
    cons.away_decision_col,
    cons.home_backup_name_col,
    cons.home_backup_id_col,
    cons.away_backup_name_col,
    cons.away_backup_id_col,
]


REQUEST_DELAY_SECS = 0.25
BACKOFF_BASE_SECS = 5
COOLDOWN_SECS = 120
COOLDOWN_AFTER_FAILURES = 3


def _fetch_goalie_data(game_id, retries=4):
    for attempt in range(retries):
        try:
            goalie_data = get_goalie_data(game_id)
            if goalie_data is not None and not goalie_data.empty:
                return goalie_data
        except Exception as ex:
            print(f"\tError fetching game {game_id} ({attempt + 1}/{retries}): {ex}")

        # exponential backoff, since failures are most likely API rate limiting
        if attempt + 1 < retries:
            time.sleep(BACKOFF_BASE_SECS * 2 ** attempt)

    print(f"\tFailed to fetch actual goalie data for game {game_id}")
    return None


def _fetch_season_games(season, game_ids):
    '''Fetches goalie data for the games, pausing after consecutive failures and retrying the failed games once.'''
    updates = {}
    pending = list(game_ids)

    for pass_num in range(2):
        failed = []
        consecutive_failures = 0
        for idx, game_id in enumerate(pending, start=1):
            print(f"Processing {season} game {idx}/{len(pending)}: {game_id}")
            goalie_data = _fetch_goalie_data(game_id)
            if goalie_data is None:
                failed.append(game_id)
                consecutive_failures += 1
                if consecutive_failures >= COOLDOWN_AFTER_FAILURES:
                    print(f"\tLikely rate limited; cooling down for {COOLDOWN_SECS}s...")
                    time.sleep(COOLDOWN_SECS)
                    consecutive_failures = 0
                continue

            consecutive_failures = 0
            row = goalie_data.iloc[0]
            updates[game_id] = {col: row[col] for col in GOALIE_COLUMNS if col in goalie_data.columns}
            time.sleep(REQUEST_DELAY_SECS)

        pending = failed
        if not pending:
            break
        if pass_num == 0:
            print(f"Retrying {len(pending)} failed games for {season} after a cooldown...")
            time.sleep(COOLDOWN_SECS)

    return updates, pending


def _normalize_starter_backup(sched_df):
    for side in ('home', 'away'):
        starter_id_col = getattr(cons, f"{side}_goalie_id_col")
        backup_id_col = getattr(cons, f"{side}_backup_id_col")
        backup_name_col = getattr(cons, f"{side}_backup_name_col")

        same_goalie = (
            sched_df[starter_id_col].notna()
            & sched_df[backup_id_col].notna()
            & (sched_df[starter_id_col].astype('Int64') == sched_df[backup_id_col].astype('Int64'))
        )
        sched_df.loc[same_goalie, backup_id_col] = None
        sched_df.loc[same_goalie, backup_name_col] = None

    return sched_df


def _apply_updates(sched_df, updates):
    if not updates:
        return sched_df

    update_df = pd.DataFrame.from_dict(updates, orient='index')
    update_df.index.name = cons.game_id_col
    update_df = update_df.reset_index()
    update_df[cons.game_id_col] = update_df[cons.game_id_col].astype(sched_df[cons.game_id_col].dtype)

    sched_df = sched_df.merge(update_df, on=cons.game_id_col, how='left', suffixes=('', '_actual'))
    fetched = sched_df[cons.game_id_col].isin(update_df[cons.game_id_col])
    for col in update_df.columns:
        actual_col = f"{col}_actual"
        if actual_col in sched_df.columns:
            # fetched games take the actual value even when it is empty (e.g. no backup dressed)
            sched_df[col] = sched_df[col].astype(object)
            sched_df.loc[fetched, col] = sched_df.loc[fetched, actual_col].astype(object)
            sched_df.drop(columns=actual_col, inplace=True)

    return sched_df


def backfill_goalie_data(sched_df=None, seasons=None, dry_run=False):
    if sched_df is None:
        sched_df = load_sched_df()

    sched_df = sched_df.copy()
    season_names = sched_df[cons.season_name_col].dropna().unique()
    if seasons:
        season_names = [season for season in season_names if season in seasons]

    for season in season_names:
        in_season = sched_df[cons.season_name_col] == season
        game_ids = sched_df.loc[in_season & sched_df[cons.last_period_col].notna(), cons.game_id_col].dropna().unique()
        print(f"Backfilling {len(game_ids)} completed games for {season}...")

        updates, failed = _fetch_season_games(season, game_ids)

        sched_df = _apply_updates(sched_df, updates)
        sched_df = _normalize_starter_backup(sched_df)

        # write each season as soon as its games are done so a later failure does not lose the work
        if not dry_run:
            season_df = sched_df.loc[sched_df[cons.season_name_col] == season].copy()
            csvSave(season_df, cons.season_sched_folder, cons.season_sched_filename.format(season=season))
            print(f"Saved actual goalie data for {season}")

        print(f"{season}: {len(updates)}/{len(game_ids)} games fetched" + (f", failed: {failed}" if failed else ''))

    return sched_df


def main():
    parser = argparse.ArgumentParser(description='Backfill actual starting and backup goalie data in saved schedule CSVs.')
    parser.add_argument('--season', dest='seasons', nargs='+', help='Only backfill these season names, e.g. 20252026')
    parser.add_argument('--dry-run', action='store_true', help='Fetch and normalize data without saving CSVs')
    args = parser.parse_args()

    backfill_goalie_data(seasons=args.seasons, dry_run=args.dry_run)


if __name__ == '__main__':
    main()
