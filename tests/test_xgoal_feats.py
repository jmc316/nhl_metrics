import pandas as pd

from xgoals.xgoal_feats import build_event_frame


def test_blocked_shots_keep_the_shooting_team_and_location_and_use_its_zone():
    def block(sort_order, reason, zone):
        return {'gameId': 1, 'sortOrder': sort_order, 'typeDescKey': 'blocked-shot',
                'periodDescriptor': {'number': 1, 'periodType': 'REG'}, 'homeTeamDefendingSide': 'left',
                'homeTeamId': 10, 'awayTeamId': 20,
                'details': {'eventOwnerTeamId': 10, 'xCoord': 60, 'yCoord': 5, 'zoneCode': zone, 'reason': reason}}

    ev = build_event_frame(pd.DataFrame([block(1, 'blocked', 'D'), block(2, 'teammate-blocked', 'O')]))

    assert ev['shotTeamId'].tolist() == [10, 10]
    assert ev[['xCoord', 'attack_dir']].values.tolist() == [[60, 1], [60, 1]]
    assert ev['zoneCode'].tolist() == ['O', 'O']
