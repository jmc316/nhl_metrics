import numpy as np
import pandas as pd
import pytest

import constants as cons
import pred_returns as pr

KELLY_FULL = cons.kelly_per_col.format(size='full')
KELLY_HLF = cons.kelly_per_col.format(size='hlf')
KELLY_QTR = cons.kelly_per_col.format(size='qtr')


def _bets(rows):
    return pd.DataFrame(rows, columns=[cons.home_odds_col, cons.away_odds_col, cons.home_win_prob_col, cons.away_win_prob_col])


def test_home_underdog_with_edge_gets_kelly_stake():
    out = pr.add_kelly_columns(_bets([(150, -180, 0.5, 0.5)]))
    row = out.iloc[0]
    assert row[cons.home_net_odds_col] == pytest.approx(1.5)
    assert row[cons.away_net_odds_col] == pytest.approx(100 / 180)
    assert row[cons.expected_value_col] == pytest.approx(0.25)
    assert row[KELLY_FULL] == pytest.approx(0.25 / 1.5)
    assert row[KELLY_HLF] == pytest.approx(row[KELLY_FULL] / 2)
    assert row[KELLY_QTR] == pytest.approx(row[KELLY_FULL] / 4)


def test_model_favorite_with_edge_gets_kelly_stake():
    out = pr.add_kelly_columns(_bets([(-150, 130, 0.7, 0.3)]))
    row = out.iloc[0]
    assert row[cons.expected_value_col] == pytest.approx(0.7 * (100 / 150) - 0.3)
    assert row[KELLY_FULL] == pytest.approx(0.25)


def test_no_stake_when_expected_value_is_not_positive():
    out = pr.add_kelly_columns(_bets([(120, -140, 0.45, 0.55)]))
    assert out.loc[0, cons.expected_value_col] < 0
    assert pd.isna(out.loc[0, KELLY_FULL])
    assert pd.isna(out.loc[0, KELLY_QTR])


def test_no_stake_on_underdog_the_model_does_not_pick():
    # the +245 underdog has positive value at 37.6%, but the model picks the -305 favorite, which has none
    out = pr.add_kelly_columns(_bets([(-305, 245, 0.624, 0.376)]))
    assert out.loc[0, cons.expected_value_col] < 0
    assert pd.isna(out.loc[0, KELLY_FULL])


def test_equal_odds_stake_the_model_pick():
    out = pr.add_kelly_columns(_bets([(-110, -110, 0.7, 0.3)]))
    assert out.loc[0, cons.expected_value_col] == pytest.approx(0.7 * (100 / 110) - 0.3)
    assert out.loc[0, KELLY_FULL] > 0


def test_stake_fraction_is_never_above_one_for_positive_edge():
    out = pr.add_kelly_columns(_bets([(300, -400, 0.9, 0.1), (-400, 300, 0.1, 0.9)]))
    assert (out[KELLY_FULL].dropna().between(0, 1)).all()


def _days(rows):
    return pd.DataFrame(rows, columns=[cons.game_date_col, KELLY_FULL, cons.stake_multiplier_col])


def test_bankroll_compounds_day_by_day():
    day1, day2 = pd.Timestamp('2026-01-01').date(), pd.Timestamp('2026-01-02').date()
    df = _days([(day1, 0.1, 1.5), (day2, 0.2, -1.0)])

    by_date, final = pr.daily_bankrolls(df, KELLY_FULL, 100.0)

    assert by_date == {day1: 100.0, day2: pytest.approx(115.0)}
    assert final == pytest.approx(115.0 - 115.0 * 0.2)


def test_bankroll_unchanged_by_days_without_bets():
    day1, day2 = pd.Timestamp('2026-01-01').date(), pd.Timestamp('2026-01-02').date()
    df = _days([(day1, np.nan, 0.0), (day2, 0.1, 2.0)])

    by_date, final = pr.daily_bankrolls(df, KELLY_FULL, 100.0)

    assert by_date[day2] == 100.0
    assert final == pytest.approx(120.0)


def test_same_day_games_stake_from_the_same_starting_bankroll():
    day = pd.Timestamp('2026-01-01').date()
    df = _days([(day, 0.1, 1.0), (day, 0.1, -1.0)])

    _, final = pr.daily_bankrolls(df, KELLY_FULL, 100.0)

    assert final == pytest.approx(100.0)


def test_daily_probability_reports_flat_stakes_alongside_kelly(monkeypatch, capsys):
    games = _bets([
        (150, -180, 0.5, 0.5),
        (175, -200, 0.4, 0.6),
        (100, -120, 0.5, 0.5),
        (-220, 200, 0.4, 0.6),
        (np.nan, 150, 0.6, 0.4),
    ])
    games[cons.game_id_col] = range(len(games))
    games[cons.home_team_name_col] = 'Montreal Canadiens'
    games[cons.away_team_name_col] = 'Boston Bruins'
    games[cons.starttime_est_col] = pd.to_datetime(['2026-01-01'] + ['2026-01-02'] * 4)
    games[cons.home_team_score_col] = [3, 2, 3, 3, 2]
    games[cons.away_team_score_col] = [2, 3, 2, 2, 3]
    games[cons.cor_outcome_col] = [0, 1, 0, 0, 0]
    games[cons.last_period_col] = 'REG'
    schedule = pd.DataFrame({
        cons.starttime_utc_col: pd.to_datetime(['2026-01-01 20:00', '2026-01-02 20:00'], utc=True),
        cons.game_type_col: [2, 3],
    })
    odds_cols = [cons.home_odds_col, cons.away_odds_col]
    merge_cols = [cons.game_id_col, cons.home_team_name_col, cons.away_team_name_col]
    monkeypatch.setattr(pr, 'csvLoad', lambda folder, filename:
                        schedule if filename.endswith(cons.season_sched_filename.format(season='20252026'))
                        else games[merge_cols + odds_cols])
    monkeypatch.setattr(pr, 'clean_schedule_df', lambda df: df)
    monkeypatch.setattr(pr, 'prediction_analysis', lambda *_: games.drop(columns=odds_cols))
    saved = []
    plot_lines = {}
    monkeypatch.setattr(pr, 'csvSave', lambda df, *_: saved.append(df))
    monkeypatch.setattr(pr.plt, 'savefig', lambda *_, **__: plot_lines.update(
        {line.get_label(): line.get_ydata() for line in pr.plt.gca().lines}))

    bankrolls = pr.daily_probability('2026-01-04', '2026-01-01', '20252026')

    assert bankrolls == pytest.approx((90, 95.625))
    np.testing.assert_allclose(saved[0][f'{cons.winnings_col}_1u_all'], [1.5, 0.5, 1, -1, np.nan])
    assert saved[0][f'{cons.winnings_col}_1u_ev'].tolist() == [1.5, 0, 0, -1, 0]
    assert f'{cons.winnings_col}_full' not in saved[0]
    assert plot_lines['1u All Games'] == pytest.approx([1.5, 2])
    assert plot_lines['1u +EV'] == pytest.approx([1.5, 0.5])
    summary, playoffs = capsys.readouterr().out.split('Since playoffs start')
    assert '1u All Games return: 2.00' in summary
    assert '1u +EV return: 0.50' in summary
    assert '1u All Games return: 0.50' in playoffs
    assert '1u +EV return: -1.00' in playoffs


def _upcoming(odds_rows, probs):
    names = [('Boston Bruins', 'Montreal Canadiens')]
    pred = pd.DataFrame({
        cons.game_id_col: [1],
        cons.home_team_name_col: [names[0][1]],
        cons.away_team_name_col: [names[0][0]],
        cons.home_win_prob_col: [probs[0]],
        cons.away_win_prob_col: [probs[1]],
        cons.home_team_score_col: [np.nan],
    })
    odds_df = pred[[cons.game_id_col, cons.home_team_name_col, cons.away_team_name_col]].copy()
    odds_df[cons.home_odds_col] = [odds_rows[0]]
    odds_df[cons.away_odds_col] = [odds_rows[1]]
    return pred, odds_df


def test_new_pred_disp_recommends_positive_value_play(monkeypatch, capsys):
    pred, odds_df = _upcoming((150, -180), (0.55, 0.45))
    monkeypatch.setattr(pr, 'csvLoad', lambda *a, **k: odds_df)

    pr.new_pred_disp(pred, '2026-01-01', 100.0, 100.0)

    out = capsys.readouterr().out
    assert 'Recommended plays for 2026-01-01' in out
    assert 'Boston Bruins at MONTREAL CANADIENS (+150)' in out
    assert 'Half Kelly: 12.50 units; Quarter Kelly: 6.25' in out


def test_new_pred_disp_shows_the_side_the_model_picks(monkeypatch, capsys):
    pred, odds_df = _upcoming((-150, 130), (0.7, 0.3))
    monkeypatch.setattr(pr, 'csvLoad', lambda *a, **k: odds_df)

    pr.new_pred_disp(pred, '2026-01-01', 100.0, 100.0)

    out = capsys.readouterr().out
    assert 'Boston Bruins at MONTREAL CANADIENS (-150)' in out
    assert 'Model Prediction: 0.70' in out
    assert 'Half Kelly: 12.50 units' in out


def test_new_pred_disp_skips_underdog_the_model_does_not_pick(monkeypatch, capsys):
    pred, odds_df = _upcoming((-305, 245), (0.624, 0.376))
    monkeypatch.setattr(pr, 'csvLoad', lambda *a, **k: odds_df)

    pr.new_pred_disp(pred, '2026-01-01', 100.0, 100.0)

    assert 'No recommended plays for 2026-01-01' in capsys.readouterr().out


def test_new_pred_disp_shows_play_when_model_probabilities_tie(monkeypatch, capsys):
    pred, odds_df = _upcoming((150, -180), (0.5, 0.5))
    monkeypatch.setattr(pr, 'csvLoad', lambda *a, **k: odds_df)

    pr.new_pred_disp(pred, '2026-01-01', 100.0, 100.0)

    assert 'Boston Bruins at MONTREAL CANADIENS (+150)' in capsys.readouterr().out


def test_new_pred_disp_reports_no_plays_without_edge(monkeypatch, capsys):
    pred, odds_df = _upcoming((120, -140), (0.45, 0.55))
    monkeypatch.setattr(pr, 'csvLoad', lambda *a, **k: odds_df)

    pr.new_pred_disp(pred, '2026-01-01', 100.0, 100.0)

    assert 'No recommended plays for 2026-01-01' in capsys.readouterr().out
