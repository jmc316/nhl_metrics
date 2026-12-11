import re
import math
import requests
import unicodedata

import pandas as pd
import constants as cons

from schedule import load_sched_df

ODDS_COLUMNS = [
    cons.game_id_col, cons.season_name_col, cons.game_type_col,
    cons.starttime_utc_col, cons.venue_timezone_col, cons.venue_col,
    cons.home_team_name_col, cons.away_team_name_col,
    cons.home_team_score_col, cons.away_team_score_col, cons.last_period_col,
    cons.home_odds_col, cons.away_odds_col, cons.starttime_est_col,
]


def _team_key(name):
    '''
    Normalizes a team name by removing accents, converting to lowercase, and removing non-alphanumeric characters.

    Parameters:
    name (str): The team name to normalize.

    Returns:
    str: The normalized team name.
    '''
    
    name = unicodedata.normalize('NFKD', name).encode('ascii', 'ignore').decode()
    return re.sub(r'[^a-z0-9]', '', name.lower())


def _utc_timestamp(value):
    '''
    Converts a timestamp value to a UTC timestamp.

    Parameters:
    value (str or pd.Timestamp): The timestamp value to convert.

    Returns:
    pd.Timestamp: The converted UTC timestamp.
    '''
    
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp) or timestamp.tzinfo is None:
        raise ValueError('Odds timestamps must include a timezone.')
    return timestamp.tz_convert('UTC')


def _match_key(home, away, start):
    '''
    Generates a unique key for a matchup based on the home team, away team, and start time.

    Parameters:
    home (str): The home team name.
    away (str): The away team name.
    start (pd.Timestamp): The start time of the game.

    Returns:
    tuple: A tuple containing the normalized home team name, normalized away team name, and the start date in the EST timezone.
    '''
    
    return (_team_key(home), _team_key(away), start.tz_convert(cons.est_tz).date())


def fetch_odds(api_key, bookmaker):
    '''
    Fetches odds data from the Odds API for a given bookmaker.

    Parameters:
    api_key (str): The API key for the Odds API.
    bookmaker (str): The bookmaker to fetch odds for.

    Returns:
    list: A list of events with odds data.
    '''

    try:
        response = requests.get(
            cons.odds_url,
            params={
                'apiKey': api_key,
                'bookmakers': bookmaker,
                'markets': 'h2h',
                'oddsFormat': 'american',
                'dateFormat': 'iso',
            },
            timeout=20,
            allow_redirects=False,
        )
    except requests.RequestException:
        # Requests exceptions can contain the URL, including the API key.
        raise RuntimeError('Odds API request failed; check your connection and retry.') from None
    if response.status_code != 200:
        raise RuntimeError(
            f'Odds API returned HTTP {response.status_code}; '
            'check your key, bookmaker access and remaining free credits.'
        )
    try:
        events = response.json()
    except requests.exceptions.JSONDecodeError:
        raise ValueError('Odds API returned invalid JSON.') from None
    if not isinstance(events, list):
        raise ValueError('Odds API returned an unexpected response; expected a list of events.')
    print(f"Odds API credits remaining: {response.headers.get('x-requests-remaining', 'unknown')}")
    return events


def refresh_odds(odds_df):
    '''
    Refreshes the odds data for upcoming matches in the given DataFrame.

    Parameters:
    odds_df (pd.DataFrame): The DataFrame containing upcoming matches and their odds.

    Returns:
    None: The function updates the odds_df in place with the latest odds data.
    '''

    # without a key, keep the saved odds rather than failing the schedule update
    if not cons.odds_api_key:
        print('WARNING: ODDS_API_KEY is not set; skipping odds refresh and keeping saved odds.')
        return odds_df

    # get the events from the Odds API
    events = fetch_odds(cons.odds_api_key, cons.odds_book)

    # create dictionary of upcoming matches keyed by (home, away, start)
    now = pd.Timestamp.now(tz='UTC')
    starts = pd.to_datetime(odds_df[cons.starttime_utc_col], utc=True, format='ISO8601')
    eligible = (
        (starts > now)
        & odds_df[cons.last_period_col].isna()
        & odds_df[cons.home_team_score_col].isna()
        & odds_df[cons.away_team_score_col].isna()
    )
    matches = {}
    for idx, row in odds_df.loc[eligible].iterrows():
        key = _match_key(row[cons.home_team_name_col], row[cons.away_team_name_col], starts.at[idx])
        matches.setdefault(key, []).append(idx)

    seen = set()
    count = 0

    # loop through every event returned by the Odds API
    for event in events:

        # if the time of the event is not within the eligible window, skip it
        game_start = _utc_timestamp(event['commence_time'])
        now_dt = pd.Timestamp(now.date(), tz='UTC')
        if (game_start < now_dt) or (game_start > now_dt+pd.Timedelta(days=1, hours=6)):
            continue

        # get the key based on the matchup and start time
        key = _match_key(event['home_team'], event['away_team'], game_start)
        candidates = matches.get(key, [])
        if not candidates:
            print(f"WARNING: No upcoming schedule match for odds event {event['id']}; skipped.")
            continue
        if len(candidates) != 1 or candidates[0] in seen:
            raise ValueError(f"Ambiguous or duplicate odds match for event {event['id']}.")

        # ensure there is exactly one candidate and it hasn't been seen before
        idx = candidates[0]
        seen.add(idx)
        books = [book for book in event['bookmakers'] if book['key'] == cons.odds_book]
        if len(books) > 1:
            raise ValueError(f"Duplicate bookmaker for odds event {event['id']}.")

        # filter for moneyline markets from the selected bookmaker
        markets = [] if not books else [
            market for market in books[0]['markets'] if market['key'] == 'h2h'
        ]
        if not markets:
            print(f"WARNING: No {cons.odds_book} moneyline for event {event['id']}; saved odds retained.")
            continue
        if len(markets) != 1:
            raise ValueError(f"Duplicate moneyline market for event {event['id']}.")
        
        # get the first (and only) moneyline market
        market = markets[0]

        # get the timestamp of the last quote for this market
        quote_time = _utc_timestamp(market['last_update'])
        if quote_time > now or quote_time >= min(game_start, starts.at[idx]):
            raise ValueError(f"Non-pregame quote for odds event {event['id']}.")

        # extract the outcomes and their corresponding prices for the home and away teams
        outcomes = market['outcomes']
        prices = {_team_key(outcome['name']): outcome['price'] for outcome in outcomes}
        home, away = key[:2]
        if len(outcomes) != 2 or set(prices) != {home, away}:
            print(f"WARNING: Incomplete two-way moneyline for event {event['id']}; saved odds retained.")
            continue
        pair = [prices[home], prices[away]]
        if any(
            isinstance(price, bool) or not isinstance(price, (int, float))
            or not math.isfinite(price) or abs(price) < 100
            for price in pair
        ):
            raise ValueError(f"Invalid American moneyline for odds event {event['id']}.")

        # update the odds DataFrame with the extracted moneyline prices for the home and away teams
        odds_df.loc[idx, [cons.home_odds_col, cons.away_odds_col]] = pair
        count += 1

    print(f'Updated pregame odds for {count} games from {cons.odds_book}.')
    return odds_df


def update_odds_file():
    '''
    Updates the odds file with the latest odds data for upcoming games.

    Parameters:
    sched_df (pd.DataFrame): The schedule DataFrame containing game information.

    Returns:
    pd.DataFrame: The updated odds DataFrame.
    '''

    print('Updating odds file...')

    sched_df = load_sched_df()

    # read in odds file
    path = cons.util_data_folder + cons.sched_odds_filename
    odds_df = pd.read_csv(path, dtype={cons.season_name_col: str})

    # add scores to the odds DataFrame from the schedule DataFrame
    odds_df = odds_df.merge(
        sched_df[[cons.game_id_col, cons.home_team_score_col, cons.away_team_score_col, cons.last_period_col]],
        on=cons.game_id_col,
        how='left'
    )

    # replace the score columns
    odds_df[cons.home_team_score_col] = odds_df[cons.home_team_score_col + '_y']
    odds_df[cons.away_team_score_col] = odds_df[cons.away_team_score_col + '_y']
    odds_df[cons.last_period_col] = odds_df[cons.last_period_col + '_y']
    odds_df.drop(columns=[cons.home_team_score_col + '_x', cons.home_team_score_col + '_y',
                          cons.away_team_score_col + '_x', cons.away_team_score_col + '_y',
                          cons.last_period_col + '_x', cons.last_period_col + '_y'], inplace=True)

    # reset the column order
    col_order = [cons.game_id_col, cons.season_name_col, cons.game_type_col, cons.starttime_utc_col,
                 cons.venue_timezone_col, cons.venue_col, cons.home_team_name_col, cons.away_team_name_col,
                 cons.home_team_score_col, cons.away_team_score_col, cons.last_period_col,
                 cons.home_odds_col, cons.away_odds_col, cons.starttime_est_col]
    odds_df = odds_df[col_order]

    # get the odds for the next games
    odds_df = refresh_odds(odds_df)

    # save the odds file
    odds_df.to_csv(path, index=False)
    print(f'Saved odds to {path}')

    return odds_df
