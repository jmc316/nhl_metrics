import requests

import constants as cons


def fetch_odds(api_key, bookmaker):
    '''Fetch NHL moneyline events from The Odds API.'''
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
