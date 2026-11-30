import contextlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import pandas as pd
import requests

import constants as cons
import odds


class OddsTests(unittest.TestCase):
    def setUp(self):
        self.start = pd.Timestamp.now(tz='UTC').normalize() + pd.Timedelta(days=2, hours=1)
        self.quote = pd.Timestamp.now(tz='UTC') - pd.Timedelta(minutes=1)
        self.data = pd.DataFrame([{
            cons.game_id_col: 2026020001,
            cons.season_name_col: '20262027',
            cons.game_type_col: 2,
            cons.starttime_utc_col: self.start.isoformat(),
            cons.starttime_est_col: self.start.tz_convert(cons.est_tz).isoformat(),
            cons.venue_timezone_col: cons.est_tz,
            cons.venue_col: 'Bell Centre',
            cons.home_team_name_col: 'Montr\u00e9al Canadiens',
            cons.away_team_name_col: 'Boston Bruins',
            cons.home_team_score_col: float('nan'),
            cons.away_team_score_col: float('nan'),
            cons.last_period_col: None,
            cons.home_odds_col: -110.0,
            cons.away_odds_col: 100.0,
        }])
        self.event = {
            'id': 'provider-event-1',
            'commence_time': self.start.isoformat(),
            'home_team': 'Montreal Canadiens',
            'away_team': 'Boston Bruins',
            'bookmakers': [{
                'key': 'draftkings',
                'markets': [{
                    'key': 'h2h',
                    'last_update': self.quote.isoformat(),
                    'outcomes': [
                        {'name': 'Boston Bruins', 'price': 140},
                        {'name': 'Montreal Canadiens', 'price': -160},
                    ],
                }],
            }],
        }
        self.output = io.StringIO()
        self.redirect = contextlib.redirect_stdout(self.output)
        self.redirect.__enter__()
        self.addCleanup(self.redirect.__exit__, None, None, None)

    def test_bulk_request_uses_one_bookmaker_and_no_key_in_errors(self):
        response = Mock(status_code=200, headers={'x-requests-remaining': '499'})
        response.json.return_value = [self.event]
        with patch('odds.requests.get', return_value=response) as get:
            self.assertEqual(odds.fetch_odds('secret-key', 'draftkings'), [self.event])
        get.assert_called_once()
        params = get.call_args.kwargs['params']
        self.assertEqual(params, {
            'apiKey': 'secret-key', 'bookmakers': 'draftkings', 'markets': 'h2h',
            'oddsFormat': 'american', 'dateFormat': 'iso',
        })
        self.assertEqual(get.call_args.kwargs['timeout'], 20)
        self.assertFalse(get.call_args.kwargs['allow_redirects'])
        self.assertIn('499', self.output.getvalue())

        with patch('odds.requests.get', side_effect=requests.ConnectionError('url?apiKey=secret-key')):
            with self.assertRaises(RuntimeError) as error:
                odds.fetch_odds('secret-key', 'draftkings')
        self.assertNotIn('secret-key', str(error.exception))
        with patch('odds.requests.get') as get:
            with self.assertRaises(ValueError):
                odds.fetch_odds('secret-key', 'draftkings,fanduel')
            get.assert_not_called()

    def test_matches_accented_team_and_eastern_date_with_reversed_outcomes(self):
        data = self.data.copy()
        start = self.start.normalize() + pd.Timedelta(minutes=10)
        data[cons.starttime_utc_col] = start.isoformat()
        self.event['commence_time'] = (start - pd.Timedelta(minutes=20)).isoformat()
        with patch('odds.fetch_odds', return_value=[self.event]):
            updated = odds.refresh_odds(data, 'key')
        self.assertEqual(updated.loc[0, cons.home_odds_col], -160)
        self.assertEqual(updated.loc[0, cons.away_odds_col], 140)
        self.assertEqual(self.data.loc[0, cons.home_odds_col], -110)

    def test_multiple_games_refresh_in_one_request(self):
        second = self.data.copy()
        second[cons.game_id_col] = 2026020002
        second[cons.home_team_name_col] = 'Toronto Maple Leafs'
        event = {
            **self.event, 'id': 'provider-event-2', 'home_team': 'Toronto Maple Leafs',
            'bookmakers': [{
                'key': 'draftkings',
                'markets': [{
                    'key': 'h2h', 'last_update': self.quote.isoformat(),
                    'outcomes': [
                        {'name': 'Toronto Maple Leafs', 'price': -120},
                        {'name': 'Boston Bruins', 'price': 110},
                    ],
                }],
            }],
        }
        response = Mock(status_code=200, headers={})
        response.json.return_value = [self.event, event]
        with patch('odds.requests.get', return_value=response) as get:
            updated = odds.refresh_odds(pd.concat([self.data, second], ignore_index=True), 'key')
        get.assert_called_once()
        self.assertEqual(list(updated[cons.home_odds_col]), [-160, -120])
        self.assertEqual(list(updated[cons.away_odds_col]), [140, 110])

    def test_live_and_completed_games_keep_saved_prices(self):
        for state in ['live', 'final', 'scores']:
            with self.subTest(state=state):
                data = self.data.copy()
                event = self.event.copy()
                if state == 'live':
                    data[cons.starttime_utc_col] = self.quote.isoformat()
                    event['commence_time'] = self.quote.isoformat()
                elif state == 'final':
                    data[cons.last_period_col] = 'REG'
                else:
                    data[cons.home_team_score_col] = 3.0
                with patch('odds.fetch_odds', return_value=[event]):
                    updated = odds.refresh_odds(data, 'key')
                self.assertEqual(updated.loc[0, cons.home_odds_col], -110)
                self.assertEqual(updated.loc[0, cons.away_odds_col], 100)

    def test_missing_bookmaker_incomplete_market_and_empty_feed_preserve_prices(self):
        cases = [
            [],
            [{**self.event, 'bookmakers': []}],
            [{**self.event, 'bookmakers': [{'key': 'fanduel', 'markets': []}]}],
        ]
        incomplete = {
            **self.event,
            'bookmakers': [{
                'key': 'draftkings',
                'markets': [{
                    **self.event['bookmakers'][0]['markets'][0],
                    'outcomes': [{'name': 'Boston Bruins', 'price': 140}],
                }],
            }],
        }
        cases.append([incomplete])
        for events in cases:
            with self.subTest(events=events):
                with patch('odds.fetch_odds', return_value=events):
                    updated = odds.refresh_odds(self.data, 'key')
                pd.testing.assert_frame_equal(updated, self.data)

    def test_duplicate_matches_and_non_pregame_quotes_are_rejected(self):
        with patch('odds.fetch_odds', return_value=[self.event, self.event]):
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                odds.refresh_odds(self.data, 'key')
        duplicate = pd.concat([self.data, self.data], ignore_index=True)
        with patch('odds.fetch_odds', return_value=[self.event]):
            with self.assertRaisesRegex(ValueError, 'Ambiguous'):
                odds.refresh_odds(duplicate, 'key')
        self.event['bookmakers'][0]['markets'][0]['last_update'] = self.start.isoformat()
        with patch('odds.fetch_odds', return_value=[self.event]):
            with self.assertRaisesRegex(ValueError, 'Non-pregame'):
                odds.refresh_odds(self.data, 'key')

    def test_wrong_date_or_home_away_orientation_does_not_match(self):
        for change in [
            {'commence_time': (self.start + pd.Timedelta(days=1)).isoformat()},
            {'home_team': 'Boston Bruins', 'away_team': 'Montreal Canadiens'},
        ]:
            with self.subTest(change=change):
                with patch('odds.fetch_odds', return_value=[{**self.event, **change}]):
                    updated = odds.refresh_odds(self.data, 'key')
                pd.testing.assert_frame_equal(updated, self.data)
        self.assertIn('No upcoming schedule match', self.output.getvalue())

    def test_invalid_prices_are_rejected(self):
        for price in [0, -99, float('inf'), float('nan'), True, '-160']:
            with self.subTest(price=price):
                self.event['bookmakers'][0]['markets'][0]['outcomes'][0]['price'] = price
                with patch('odds.fetch_odds', return_value=[self.event]):
                    with self.assertRaisesRegex(ValueError, 'Invalid American'):
                        odds.refresh_odds(self.data, 'key')

    def test_csv_upsert_preserves_history_schema_and_is_repeatable(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'odds.csv'
            old = self.data.copy()
            old[cons.game_id_col] = 2025020001
            old[cons.starttime_utc_col] = '2025-10-07T21:00:00Z'
            old[cons.last_period_col] = 'REG'
            old.to_csv(path, index=False)
            with patch.dict(os.environ, {'ODDS_API_KEY': 'key'}, clear=True):
                with patch('odds.fetch_odds', return_value=[self.event]):
                    first = odds.update_odds_file(self.data, path)
                    second = odds.update_odds_file(self.data, path)
            pd.testing.assert_frame_equal(first, second)
            self.assertEqual(list(second.columns), odds.ODDS_COLUMNS)
            self.assertEqual(list(second[cons.game_id_col]), [2025020001, 2026020001])
            self.assertEqual(second.loc[0, cons.home_odds_col], -110)
            self.assertEqual(second.loc[1, cons.home_odds_col], -160)
            saved = pd.read_csv(path)
            self.assertEqual(list(saved.columns), odds.ODDS_COLUMNS)
            self.assertEqual(len(saved), 2)
            self.assertEqual(list(Path(folder).glob('*.tmp')), [])

    def test_missing_key_keeps_schedule_workflow_but_standalone_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'odds.csv'
            self.data.to_csv(path, index=False)
            with patch.dict(os.environ, {}, clear=True), patch('odds.fetch_odds') as fetch:
                saved = odds.update_odds_file(self.data, path)
                self.assertEqual(saved.loc[0, cons.home_odds_col], -110)
                before = path.read_bytes()
                with self.assertRaisesRegex(ValueError, 'ODDS_API_KEY'):
                    odds.update_odds_file(path=path)
                self.assertEqual(path.read_bytes(), before)
                fetch.assert_not_called()
        self.assertIn('WARNING: ODDS_API_KEY', self.output.getvalue())

    def test_schedule_can_create_odds_file_without_existing_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'new' / 'odds.csv'
            schedule = self.data.drop(columns=[cons.home_odds_col, cons.away_odds_col])
            with patch.dict(os.environ, {'ODDS_API_KEY': 'key'}, clear=True):
                with patch('odds.fetch_odds', return_value=[self.event]):
                    updated = odds.update_odds_file(schedule, path)
            self.assertTrue(path.exists())
            self.assertEqual(list(updated.columns), odds.ODDS_COLUMNS)
            self.assertEqual(updated.loc[0, cons.home_odds_col], -160)
            self.assertEqual(updated.loc[0, cons.away_odds_col], 140)

    def test_http_and_write_failures_leave_original_csv_intact(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'odds.csv'
            self.data.to_csv(path, index=False)
            before = path.read_bytes()
            with patch.dict(os.environ, {'ODDS_API_KEY': 'key'}, clear=True):
                response = Mock(status_code=429)
                with patch('odds.requests.get', return_value=response):
                    with self.assertRaisesRegex(RuntimeError, 'HTTP 429'):
                        odds.update_odds_file(path=path)
                self.assertEqual(path.read_bytes(), before)
                with patch('odds.fetch_odds', return_value=[self.event]):
                    with patch('odds.os.replace', side_effect=PermissionError('file open')):
                        with self.assertRaises(PermissionError):
                            odds.update_odds_file(path=path)
                self.assertEqual(path.read_bytes(), before)
                self.assertEqual(list(Path(folder).glob('*.tmp')), [])


if __name__ == '__main__':
    unittest.main()
