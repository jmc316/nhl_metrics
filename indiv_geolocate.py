import pandas as pd
import constants as cons

from time import sleep
from predict import create_df_set
from utils.file_utils import csvSave
from geopy.geocoders import Nominatim
from geopy.extra.rate_limiter import RateLimiter


def geolocate_venues(feature_df, venue_col):

    geolocator = Nominatim(user_agent='nhl_metrics_app', timeout=10) 
    geocode = RateLimiter(geolocator.geocode, min_delay_seconds=1)

    geoloc_df = pd.DataFrame(columns=[venue_col, venue_col+cons.lat_suf, venue_col+cons.long_suf])

    # add a new column with the geolocation of each game venue
    for venue in feature_df[venue_col].unique():
        while True:
            try:
                location = geocode(venue)
                if location:
                    print(f'{venue}: {location.latitude}, {location.longitude}')
                    geoloc_df = pd.concat([geoloc_df,
                                           pd.DataFrame(
                                               {venue_col: [venue],
                                                venue_col+cons.lat_suf: [location.latitude],
                                                venue_col+cons.long_suf: [location.longitude]
                                                })], ignore_index=True)
                else:
                    print(f'{venue}: Geolocation not found')
                    if venue in cons.missing_geoloc:
                        print(f'\tUsing manually added geolocation for {venue}: {cons.missing_geoloc[venue][0]}, {cons.missing_geoloc[venue][1]}')
                        lat = cons.missing_geoloc[venue][0]
                        long = cons.missing_geoloc[venue][1]
                        
                    else:
                        print(f'\tNo manually added geolocation available for {venue}...')
                        lat = None
                        long = None

                    geoloc_df = pd.concat([geoloc_df,
                                           pd.DataFrame(
                                               {venue_col: [venue],
                                                venue_col+cons.lat_suf: [lat],
                                                venue_col+cons.long_suf: [long]
                                                })], ignore_index=True)
                break
            except Exception as ex:
                print(f'\t\t... {ex} ...')
                sleep(5)

    return geoloc_df


if __name__ == "__main__":
    # create the feature set
    feature_df = create_df_set()

    # geolocate the venues
    geoloc_df = geolocate_venues(feature_df, cons.venue_col)

    # save the geolocation data to a csv file
    csvSave(geoloc_df, cons.util_data_folder, cons.venue_geoloc_filename)