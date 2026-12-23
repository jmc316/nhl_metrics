import requests

from nhlpy import NHLClient


nhl_client = NHLClient()
http_session = requests.Session()
REQUEST_TIMEOUT_SECS = 10


def fetch_weekly_schedule(date):
    return nhl_client.schedule.weekly_schedule(date=date)


def fetch_team_roster(team_abbr, season):
    return nhl_client.teams.team_roster(team_abbr=team_abbr, season=season)


def fetch_teams():
    return nhl_client.teams.teams()


def fetch_play_by_play(game_id):
    return nhl_client.game_center.play_by_play(game_id=game_id)


def fetch_match_up(game_id):
    return nhl_client.game_center.match_up(game_id=game_id)


def fetch_boxscore(game_id):
    url = f'https://api-web.nhle.com/v1/gamecenter/{game_id}/boxscore'
    return http_session.get(url, timeout=REQUEST_TIMEOUT_SECS).json()


def fetch_league_standings():
    return nhl_client.standings.league_standings()


def fetch_player_bio(player_id):
    return nhl_client.players.player_bio(player_id=player_id)
