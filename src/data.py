"""Load and prepare the charging sessions (Dataset 1) and the weather data.

The preparation follows the decisions of the EDA (notebooks/01_eda.ipynb, Section 10):
1. read the European CSV format;
2. the times are local Norwegian time; durations and before/after comparisons use UTC;
3. sort by user and plug-in time;
4. keep all sessions (also the small ones, the large ones and those without a plug-out time).
"""
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = PROJECT_ROOT / 'data' / 'raw' / 'Dataset1_charging_reports.csv'
WEATHER_DIR = PROJECT_ROOT / 'data' / 'external'


def to_utc(local_times):
    """Convert local Norwegian times (CET with summer time) to UTC, without a time-zone label.

    When the clocks go back, the hour 02:00-03:00 happens twice. We cannot know which one is
    meant, so we take the second one (winter time, ambiguous=False). This affects 3 plug-ins.
    """
    local = local_times.dt.tz_localize('Europe/Oslo', ambiguous=False, nonexistent='shift_forward')
    return local.dt.tz_convert('UTC').dt.tz_localize(None)


def load_sessions(path=RAW_FILE):
    """Read Dataset 1 and return one row per charging session, sorted by user and plug-in time.

    Added columns:
    - plugin_utc, plugout_utc: the times in UTC (for durations and before/after comparisons);
    - duration_h: the real connection time in hours, computed in UTC.
      It is only known after plug-out, so it may only be used for PAST sessions.
    The local times (plugin_time, plugout_time) are kept for calendar features.
    """
    df = pd.read_csv(path, sep=';', decimal=',', na_values='NA')
    df['plugin_time'] = pd.to_datetime(df['plugin_time'])
    df['plugout_time'] = pd.to_datetime(df['plugout_time'])
    df['plugin_utc'] = to_utc(df['plugin_time'])
    df['plugout_utc'] = to_utc(df['plugout_time'])
    df['duration_h'] = (df['plugout_utc'] - df['plugin_utc']).dt.total_seconds() / 3600
    return df.sort_values(['user_id', 'plugin_utc']).reset_index(drop=True)


def load_weather(folder=WEATHER_DIR):
    """Read the hourly weather (UTC) and the table that links each location to a weather point.

    The files are made by src/download_weather.py.
    """
    weather = pd.read_csv(folder / 'weather_hourly.csv', parse_dates=['time_utc'])
    locations = pd.read_csv(folder / 'weather_locations.csv')
    return weather, locations
