"""Download hourly weather for the charging locations and save it in data/external/.

Run this once, from the thesis_code folder:

    python src/download_weather.py

It needs an internet connection and takes about a minute. It writes two files:
- data/external/weather_hourly.csv     one row per weather point and hour (UTC)
- data/external/weather_locations.csv  which weather point each charging location uses,
                                       with the coordinates and the download date (for the appendix)

Source: Open-Meteo historical weather API (https://open-meteo.com/en/docs/historical-weather-api),
model ERA5 (Hersbach et al., 2020). Licence: CC BY 4.0. All times are UTC.
- temperature_2m: air temperature 2 m above ground (degrees C) at the full hour;
- precipitation: rain and snow (mm) in the hour BEFORE the time stamp.
"""
from datetime import date
from pathlib import Path
import time

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / 'data' / 'external'

# One weather point per town, as decimal degrees (latitude, longitude).
# Source: Sørensen et al. (2024), Specifications table. The paper writes some coordinates as
# degrees.minutes: Oslo "59.54 N, 10.45 E" means 59°54' N, 10°45' E = 59.90, 10.75.
# Read as decimals, these points would fall outside the towns (Oslo would be about 40 km south).
WEATHER_POINTS = {
    'Asker':      (59.83, 10.43),   # paper: 59.83 N, 10.43 E (decimal)
    'Baerum':     (59.93, 10.50),   # paper: 59.56 N, 10.30 E = 59°56' N, 10°30' E
    'Bergen':     (60.38, 5.32),    # paper: 60.23 N, 5.19 E  = 60°23' N, 5°19' E
    'Bodo':       (67.27, 14.40),   # paper: 67.16 N, 14.24 E = 67°16' N, 14°24' E
    'Krokkleiva': (60.05, 10.32),   # see the note below
    'Oslo':       (59.90, 10.75),   # paper: 59.54 N, 10.45 E = 59°54' N, 10°45' E
    'Trondheim':  (63.44, 10.42),   # paper: 63.44 N, 10.42 E (decimal)
}
# Note on Krokkleiva (location KRO, 492 sessions): the paper gives 59.86 N, 10.78 E, which is in
# south-east Oslo. Krokkleiva itself is in Hole municipality, near Sundvollen (Store norske leksikon),
# and the paper calls KRO a rural location. We therefore use Sundvollen.

# Which weather point each charging location uses
LOCATION_TO_POINT = {
    'ASK': 'Asker', 'BAR': 'Baerum', 'BAR_2': 'Baerum', 'BER': 'Bergen', 'BOD': 'Bodo',
    'KRO': 'Krokkleiva', 'OSL_1': 'Oslo', 'OSL_2': 'Oslo', 'OSL_S': 'Oslo', 'OSL_T': 'Oslo',
    'TRO': 'Trondheim', 'TRO_R': 'Trondheim',
}

START_DATE = '2018-01-30'   # a week before the first plug-in (6 Feb 2018), so the 24-hour windows are complete
END_DATE = '2021-08-06'     # the last plug-in is on 5 Aug 2021
URL = 'https://archive-api.open-meteo.com/v1/archive'


def download_point(name, latitude, longitude):
    """Download the hourly weather of one point. Returns the hourly table and the grid information."""
    params = {
        'latitude': latitude,
        'longitude': longitude,
        'start_date': START_DATE,
        'end_date': END_DATE,
        'hourly': 'temperature_2m,precipitation',
        'models': 'era5',
        'timezone': 'GMT',   # UTC, so it matches the plug-in times converted to UTC
    }
    response = requests.get(URL, params=params, timeout=120)
    if response.status_code != 200:
        raise RuntimeError(f'Open-Meteo returned an error for {name}: {response.text[:300]}')
    data = response.json()

    hourly = pd.DataFrame(data['hourly'])
    # If the API adds the model name to the column names, remove it
    hourly.columns = [column.replace('_era5', '') for column in hourly.columns]
    hourly['time_utc'] = pd.to_datetime(hourly.pop('time'))
    hourly.insert(0, 'weather_point', name)

    grid = {'weather_point': name, 'latitude': latitude, 'longitude': longitude,
            'grid_latitude': data['latitude'], 'grid_longitude': data['longitude'],
            'elevation_m': data['elevation']}
    return hourly, grid


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tables, grids = [], []
    for name, (latitude, longitude) in WEATHER_POINTS.items():
        print(f'Downloading {name} ...')
        hourly, grid = download_point(name, latitude, longitude)
        tables.append(hourly)
        grids.append(grid)
        time.sleep(1)   # the API is free; do not send requests too fast

    weather = pd.concat(tables, ignore_index=True)
    weather = weather[['weather_point', 'time_utc', 'temperature_2m', 'precipitation']]
    weather.to_csv(OUT_DIR / 'weather_hourly.csv', index=False)

    locations = pd.DataFrame({'location': list(LOCATION_TO_POINT),
                              'weather_point': list(LOCATION_TO_POINT.values())})
    locations = locations.merge(pd.DataFrame(grids), on='weather_point', how='left')
    locations['source'] = 'Open-Meteo historical weather API, model ERA5'
    locations['downloaded_on'] = date.today().isoformat()
    locations.to_csv(OUT_DIR / 'weather_locations.csv', index=False)

    # Checks: every hour present, few missing values, plausible ranges
    expected_hours = len(pd.date_range(START_DATE, f'{END_DATE} 23:00', freq='h'))
    summary = weather.groupby('weather_point').agg(
        hours=('time_utc', 'size'),
        missing_temperature=('temperature_2m', lambda s: s.isna().sum()),
        missing_precipitation=('precipitation', lambda s: s.isna().sum()),
        min_temperature=('temperature_2m', 'min'),
        mean_temperature=('temperature_2m', 'mean'),
        max_temperature=('temperature_2m', 'max'),
        precipitation_mm_per_year=('precipitation', lambda s: s.sum() / (expected_hours / 8766)),
    ).round(1)
    print(f'\nExpected hours per point: {expected_hours}')
    print(summary.to_string())
    print(f'\nSaved {OUT_DIR / "weather_hourly.csv"} and {OUT_DIR / "weather_locations.csv"}')


if __name__ == '__main__':
    main()
