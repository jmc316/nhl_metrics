import pandas as pd
import constants as cons

from api import geocoding as geocoding_api
from pathlib import Path
from time import sleep
from schedule import load_sched_df
from utils.file_utils import csvSave


def geolocate_venues(feature_df, venue_col):
    geoloc_df = pd.DataFrame(columns=[venue_col, venue_col+cons.lat_suf, venue_col+cons.long_suf])

    # add a new column with the geolocation of each game venue
    for venue in feature_df[venue_col].unique():
        while True:
            try:
                location = geocoding_api.fetch_location(venue)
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


def update_venue_geolocations(sched_df=None):
    '''Add and save geocodes for venues not present in the current location cache.'''
    if sched_df is None:
        sched_df = load_sched_df()

    geoloc_path = Path(cons.util_data_folder) / cons.venue_geoloc_filename
    existing = pd.read_csv(geoloc_path) if geoloc_path.exists() else pd.DataFrame(
        columns=[cons.venue_col, cons.venue_col + cons.lat_suf, cons.venue_col + cons.long_suf]
    )
    known_venues = set(existing[cons.venue_col].dropna())
    schedule_venues = set(sched_df[cons.venue_col].dropna().unique())
    missing_venues = schedule_venues - known_venues
    if not missing_venues:
        return existing

    new_locations = geolocate_venues(
        pd.DataFrame({cons.venue_col: sorted(missing_venues)}),
        cons.venue_col,
    )
    updated = pd.concat([existing, new_locations], ignore_index=True).drop_duplicates(
        subset=[cons.venue_col],
        keep='last',
    )
    csvSave(updated, cons.util_data_folder, cons.venue_geoloc_filename)
    return updated


if __name__ == "__main__":
    from predict import create_df_set

    # create the feature set
    feature_df = create_df_set()

    # geolocate the venues
    geoloc_df = geolocate_venues(feature_df, cons.venue_col)

    # save the geolocation data to a csv file
    csvSave(geoloc_df, cons.util_data_folder, cons.venue_geoloc_filename)