from datetime import datetime
from unittest.mock import Mock

import pandas as pd

import constants as cons
import schedule


class FrozenDateTime:
    @classmethod
    def now(cls):
        return datetime(2026, 12, 2)


def _schedule_row(game_id, start_time, last_period):
    return {
        cons.game_id_col: game_id,
        cons.season_name_col: cons.cur_season_name,
        cons.game_type_col: 2,
        cons.starttime_utc_col: start_time,
        cons.venue_timezone_col: 'US/Eastern',
        cons.venue_col: 'Test Arena',
        cons.home_team_name_col: 'Home',
        cons.away_team_name_col: 'Away',
        cons.home_team_score_col: 1 if last_period else None,
        cons.away_team_score_col: 0 if last_period else None,
        cons.last_period_col: last_period,
    }


def test_sched_update_refreshes_only_four_weeks_and_preserves_later_games(monkeypatch):
    saved = pd.DataFrame([
        _schedule_row(1, '2026-12-01T00:00:00Z', 'REG'),
        _schedule_row(2, '2026-12-10T00:00:00Z', None),
        _schedule_row(3, '2027-02-01T00:00:00Z', None),
    ])
    saved[cons.starttime_utc_col] = pd.to_datetime(saved[cons.starttime_utc_col])
    refreshed = pd.DataFrame([_schedule_row(2, '2026-12-11T01:00:00Z', None)])
    get_sched_data = Mock(side_effect=lambda week, dow, historical: refreshed.copy()
                          if week == pd.Timestamp('2026-11-29') and dow == 0 else pd.DataFrame())
    csv_save = Mock()

    monkeypatch.setattr(schedule, 'dt', FrozenDateTime)
    monkeypatch.setattr(schedule, 'load_sched_df', lambda: saved.copy())
    monkeypatch.setattr(schedule.nhlc, 'get_sched_data', get_sched_data)
    monkeypatch.setattr(schedule, 'fill_fut_sched_data', lambda frame, **kwargs: frame)
    monkeypatch.setattr(schedule, 'csvSave', csv_save)

    result = schedule.sched_update()

    requested_weeks = {call.args[0].date() for call in get_sched_data.call_args_list
                       if not call.args[2]}
    assert max(requested_weeks) <= datetime(2026, 12, 30).date()
    assert result.loc[result[cons.game_id_col] == 2, cons.starttime_utc_col].item() == pd.Timestamp('2026-12-11T01:00:00Z')
    assert result.loc[result[cons.game_id_col] == 3, cons.starttime_utc_col].item() == pd.Timestamp('2027-02-01T00:00:00Z')
    csv_save.assert_called_once()
