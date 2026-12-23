from geopy.extra.rate_limiter import RateLimiter
from geopy.geocoders import Nominatim


_geolocator = Nominatim(user_agent='nhl_metrics_app', timeout=10)
_geocode = RateLimiter(_geolocator.geocode, min_delay_seconds=1)


def fetch_location(query):
    '''Look up a location through the configured geocoding service.'''
    return _geocode(query)
