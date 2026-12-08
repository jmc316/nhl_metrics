import numpy as np
import pandas as pd
import pytest
import requests

import constants as cons
import odds

API_KEY = 'test-secret-key'


@pytest.fixture(autouse=True)
def configured(monkeypatch):
    monkeypatch.setattr(cons, 'odds_api_key', API_KEY)
    monkeypatch.setattr(cons, 'odds_book', 'draftkings')


def _iso(ts):
    return ts.strftime('%Y-%m-%dT%H:%M:%SZ')


def _schedule(start, home='Montreal Canadiens', away='Boston Bruins', scored=False):
    return pd.DataFrame({
        cons.game_id_col: [1],
        cons.starttime_utc_col: [_iso(start)],
        cons.home_team_name_col: [home],
        cons.away_team_name_col: [away],
        cons.home_team_score_col: [3.0 if scored else np.nan],
        cons.away_team_score_col: [2.0 if scored else np.nan],
        cons.last_period_col: ['REG' if scored else np.nan],
        cons.home_odds_col: [np.nan],
        cons.away_odds_col: [np.nan],
    })


def _event(start, quote_time, home='Montréal Canadiens', away='Boston Bruins', prices=(-150, 130), book='draftkings'):
    return {
        'id': 'evt1',
        'commence_time': _iso(start),
        'home_team': home,
        'away_team': away,
        'bookmakers': [{
            'key': book,
            'markets': [{
                'key': 'h2h',
                'last_update': _iso(quote_time),
                'outcomes': [{'name': home, 'price': prices[0]}, {'name': away, 'price': prices[1]}],
            }],
        }],
    }


@pytest.fixture
def times():
    now = pd.Timestamp.now(tz='UTC').floor('s')
    return {'start': now + pd.Timedelta(hours=2), 'quote': now - pd.Timedelta(minutes=5)}


def _patch_events(monkeypatch, events):
    monkeypatch.setattr(odds, 'fetch_odds', lambda key, book: events)


class FakeResponse:
    def __init__(self, status_code=200, payload=None, json_error=False):
        self.status_code = status_code
        self._payload = payload
        self._json_error = json_error
        self.headers = {'x-requests-remaining': '99'}

    def json(self):
        if self._json_error:
            raise requests.exceptions.JSONDecodeError('bad', '', 0)
        return self._payload


def test_team_key_strips_accents_case_and_punctuation():
    assert odds._team_key('Montréal Canadiens') == 'montrealcanadiens'
    assert odds._team_key('St. Louis Blues') == 'stlouisblues'


def test_utc_timestamp_converts_and_rejects_naive():
    assert odds._utc_timestamp('2026-01-01T12:00:00-05:00') == pd.Timestamp('2026-01-01T17:00:00Z')
    with pytest.raises(ValueError):
        odds._utc_timestamp('2026-01-01T12:00:00')


def test_match_key_uses_eastern_game_date():
    start = pd.Timestamp('2026-01-02T01:00:00Z')  # 8pm Jan 1 Eastern
    assert odds._match_key('Montréal Canadiens', 'Boston Bruins', start) == ('montrealcanadiens', 'bostonbruins', pd.Timestamp('2026-01-01').date())


def test_fetch_odds_returns_events(monkeypatch):
    seen = {}

    def fake_get(url, params, **kwargs):
        seen.update(params)
        return FakeResponse(payload=[{'id': 'a'}])

    monkeypatch.setattr(odds.requests, 'get', fake_get)
    assert odds.fetch_odds(API_KEY, 'draftkings') == [{'id': 'a'}]
    assert seen['markets'] == 'h2h' and seen['bookmakers'] == 'draftkings'


def test_fetch_odds_http_error_does_not_leak_key(monkeypatch):
    monkeypatch.setattr(odds.requests, 'get', lambda *a, **k: FakeResponse(status_code=401))
    with pytest.raises(RuntimeError) as exc:
        odds.fetch_odds(API_KEY, 'draftkings')
    assert API_KEY not in str(exc.value)


def test_fetch_odds_request_exception_does_not_leak_key(monkeypatch):
    def boom(*a, **k):
        raise requests.ConnectionError(f'https://x?apiKey={API_KEY}')

    monkeypatch.setattr(odds.requests, 'get', boom)
    with pytest.raises(RuntimeError) as exc:
        odds.fetch_odds(API_KEY, 'draftkings')
    assert API_KEY not in str(exc.value)


@pytest.mark.parametrize('response', [FakeResponse(json_error=True), FakeResponse(payload={'not': 'a list'})])
def test_fetch_odds_rejects_bad_payloads(monkeypatch, response):
    monkeypatch.setattr(odds.requests, 'get', lambda *a, **k: response)
    with pytest.raises(ValueError):
        odds.fetch_odds(API_KEY, 'draftkings')


def test_refresh_updates_future_game_despite_accent_difference(monkeypatch, times):
    _patch_events(monkeypatch, [_event(times['start'], times['quote'])])
    df = odds.refresh_odds(_schedule(times['start']))
    assert df.loc[0, cons.home_odds_col] == -150
    assert df.loc[0, cons.away_odds_col] == 130


def test_refresh_skips_without_api_key(monkeypatch, times):
    monkeypatch.setattr(cons, 'odds_api_key', None)

    def fail(*a, **k):
        raise AssertionError('fetch_odds must not be called without a key')

    monkeypatch.setattr(odds, 'fetch_odds', fail)
    df = odds.refresh_odds(_schedule(times['start']))
    assert df[cons.home_odds_col].isna().all()


def test_refresh_keeps_odds_for_completed_games(monkeypatch, times):
    _patch_events(monkeypatch, [_event(times['start'], times['quote'])])
    df = odds.refresh_odds(_schedule(times['start'], scored=True))
    assert df[cons.home_odds_col].isna().all()


def test_refresh_skips_unmatched_event(monkeypatch, times):
    _patch_events(monkeypatch, [_event(times['start'], times['quote'], home='Toronto Maple Leafs')])
    df = odds.refresh_odds(_schedule(times['start']))
    assert df[cons.home_odds_col].isna().all()


def test_refresh_retains_values_when_book_missing(monkeypatch, times):
    _patch_events(monkeypatch, [_event(times['start'], times['quote'], book='fanduel')])
    df = odds.refresh_odds(_schedule(times['start']))
    assert df[cons.home_odds_col].isna().all()


def test_refresh_retains_values_for_incomplete_moneyline(monkeypatch, times):
    event = _event(times['start'], times['quote'])
    event['bookmakers'][0]['markets'][0]['outcomes'].pop()
    _patch_events(monkeypatch, [event])
    df = odds.refresh_odds(_schedule(times['start']))
    assert df[cons.home_odds_col].isna().all()


def test_refresh_rejects_quote_at_or_after_game_start(monkeypatch, times):
    _patch_events(monkeypatch, [_event(times['start'], times['start'])])
    with pytest.raises(ValueError, match='Non-pregame'):
        odds.refresh_odds(_schedule(times['start']))


@pytest.mark.parametrize('prices', [(50, -50), (0, 130), (-150, float('nan')), (True, 130), ('-150', '130')])
def test_refresh_rejects_invalid_american_prices(monkeypatch, times, prices):
    _patch_events(monkeypatch, [_event(times['start'], times['quote'], prices=prices)])
    with pytest.raises(ValueError, match='Invalid American moneyline'):
        odds.refresh_odds(_schedule(times['start']))


def test_refresh_rejects_duplicate_events_for_one_game(monkeypatch, times):
    event = _event(times['start'], times['quote'])
    _patch_events(monkeypatch, [event, dict(event, id='evt2')])
    with pytest.raises(ValueError, match='Ambiguous or duplicate'):
        odds.refresh_odds(_schedule(times['start']))


def test_refresh_rejects_duplicate_bookmaker(monkeypatch, times):
    event = _event(times['start'], times['quote'])
    event['bookmakers'].append(event['bookmakers'][0])
    _patch_events(monkeypatch, [event])
    with pytest.raises(ValueError, match='Duplicate bookmaker'):
        odds.refresh_odds(_schedule(times['start']))
