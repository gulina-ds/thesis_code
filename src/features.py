"""Features for each charging session, built only from information known at the moment of plug-in.

There are five groups of features (Sub-question 2):
- time:        when the car is plugged in (local clock time), and whether that day is a day off;
- location:    the location, and what is happening there at the moment of plug-in;
- weather:     the weather at the location before the plug-in;
- user_energy: how much the user charged in earlier sessions;
- user_timing: when the user charged before.

All before/after comparisons use the UTC times made in src/data.py.
"""
import datetime

import numpy as np
import pandas as pd
from dateutil.easter import easter

FEATURE_GROUPS = {
    'time': ['hour_sin', 'hour_cos', 'weekday', 'is_day_off', 'month',
             'day_of_year_sin', 'day_of_year_cos'],
    'location': ['location', 'connected_now', 'sessions_last_24h', 'location_mean_energy_7d'],
    'weather': ['temperature_now', 'temperature_mean_24h', 'precipitation_24h'],
    'user_energy': ['past_mean_energy', 'past_median_energy', 'past_max_energy', 'past_std_energy',
                    'past_mean_energy_last5', 'last_energy'],
    'user_timing': ['n_past_sessions', 'hours_since_plugout', 'previous_plugout_unknown',
                    'days_since_plugin', 'past_mean_duration_h'],
}
# Categories without a natural order. They are one-hot encoded in the model pipeline (Sprint 3).
CATEGORICAL_FEATURES = ['location', 'weekday', 'month']
ID_COLUMNS = ['session_id', 'user_id', 'location', 'plugin_time', 'plugin_utc']
TARGET = 'energy_session'


def feature_columns(groups=None):
    """Names of the feature columns in the given groups (default: all five groups)."""
    groups = list(FEATURE_GROUPS) if groups is None else groups
    return [column for group in groups for column in FEATURE_GROUPS[group]]


def norwegian_public_holidays(years):
    """The dates of the Norwegian public holidays in the given years (a set of datetime.date).

    Fixed dates: New Year's Day (1 Jan), Labour Day (1 May), Constitution Day (17 May),
    Christmas Day and Boxing Day (25 and 26 Dec). The others move with Easter: Maundy Thursday
    (3 days before Easter Sunday), Good Friday (2 days before), Easter Sunday, Easter Monday,
    Ascension Day (39 days after), Whit Sunday and Whit Monday (49 and 50 days after).
    Christmas Eve and New Year's Eve are not public holidays in Norway, so they are not included.
    """
    days_after_easter = [-3, -2, 0, 1, 39, 49, 50]
    holidays = set()
    for year in years:
        holidays.update(datetime.date(year, month, day)
                        for month, day in [(1, 1), (5, 1), (5, 17), (12, 25), (12, 26)])
        easter_sunday = easter(year)
        holidays.update(easter_sunday + datetime.timedelta(days=d) for d in days_after_easter)
    return holidays


def time_features(df):
    """Calendar features from the local plug-in time.

    The hour and the day of the year are put on a circle with sine and cosine, so that
    23:00 is close to 00:00, and 31 December is close to 1 January.
    is_day_off is 1 on Saturdays, Sundays and Norwegian public holidays. Public holidays are
    fixed long in advance, so this is known at the moment of plug-in.
    """
    local = df['plugin_time']
    hour = local.dt.hour + local.dt.minute / 60
    day = local.dt.dayofyear
    holidays = norwegian_public_holidays(range(local.dt.year.min(), local.dt.year.max() + 1))
    out = pd.DataFrame(index=df.index)
    out['hour_sin'] = np.sin(2 * np.pi * hour / 24)
    out['hour_cos'] = np.cos(2 * np.pi * hour / 24)
    out['weekday'] = local.dt.dayofweek                 # 0 = Monday ... 6 = Sunday
    out['is_day_off'] = ((out['weekday'] >= 5) | local.dt.date.isin(holidays)).astype(int)
    out['month'] = local.dt.month
    out['day_of_year_sin'] = np.sin(2 * np.pi * day / 365.25)
    out['day_of_year_cos'] = np.cos(2 * np.pi * day / 365.25)
    return out


def location_features(df):
    """What is happening at the same location at the moment of plug-in t.

    - connected_now: other cars that were plugged in before t and not yet unplugged at t.
      Sessions with an unknown plug-out time are left out: counted as 'still connected',
      they would stay connected forever.
    - sessions_last_24h: sessions that started in the 24 hours before t.
    - location_mean_energy_7d: mean energy of the sessions that ENDED in the 7 days before t
      (missing if none ended).
    """
    plugin_all = df['plugin_utc'].to_numpy()
    plugout_all = df['plugout_utc'].to_numpy()
    energy_all = df['energy_session'].to_numpy()
    one_day = np.timedelta64(1, 'D')

    connected_now = np.zeros(len(df), dtype=int)
    sessions_last_24h = np.zeros(len(df), dtype=int)
    mean_energy_7d = np.full(len(df), np.nan)

    for location, rows in df.groupby('location').indices.items():
        plugin, plugout, energy = plugin_all[rows], plugout_all[rows], energy_all[rows]
        for k, row in enumerate(rows):
            t = plugin[k]
            connected_now[row] = ((plugin < t) & (plugout > t)).sum()      # NaT compares as False
            sessions_last_24h[row] = ((plugin < t) & (plugin >= t - one_day)).sum()
            ended_recently = (plugout < t) & (plugout >= t - 7 * one_day)
            if ended_recently.any():
                mean_energy_7d[row] = energy[ended_recently].mean()

    return pd.DataFrame({'connected_now': connected_now,
                         'sessions_last_24h': sessions_last_24h,
                         'location_mean_energy_7d': mean_energy_7d}, index=df.index)


def user_features(df):
    """Features from the same user's earlier sessions.

    Energy and duration only come from sessions that had ENDED before this plug-in (plug-out
    before plug-in). Sessions that are still running, or that have an unknown plug-out time,
    are not used: at the moment of plug-in their energy is not known. (70 sessions start before
    the user's previous session has ended, so simply using 'the previous row' would leak.)

    user_energy group:
    - past_mean_energy, past_median_energy, past_max_energy, past_std_energy: of the ended sessions;
    - past_mean_energy_last5: mean of the 5 sessions that ended most recently;
    - last_energy: energy of the session that ended last.
    user_timing group:
    - n_past_sessions: number of ended earlier sessions (0 = no history yet);
    - hours_since_plugout: hours since the last of these sessions ended. It is missing, and
      previous_plugout_unknown = 1, when the user's previous session has no plug-out time;
    - days_since_plugin: days since the user's previous plug-in (missing for a first session);
    - past_mean_duration_h: mean connection time of the ended sessions.
    The energy and duration features are missing when there is no history yet.
    """
    plugin_all = df['plugin_utc'].to_numpy()
    plugout_all = df['plugout_utc'].to_numpy()
    energy_all = df['energy_session'].to_numpy()
    duration_all = df['duration_h'].to_numpy()
    names = FEATURE_GROUPS['user_energy'] + FEATURE_GROUPS['user_timing']
    out = {name: np.full(len(df), np.nan) for name in names}
    out['n_past_sessions'] = np.zeros(len(df))
    out['previous_plugout_unknown'] = np.zeros(len(df))

    for user, rows in df.groupby('user_id').indices.items():
        rows = rows[np.argsort(plugin_all[rows], kind='stable')]     # oldest plug-in first
        plugin, plugout = plugin_all[rows], plugout_all[rows]
        energy, duration = energy_all[rows], duration_all[rows]
        for k, row in enumerate(rows):
            if k > 0:
                out['days_since_plugin'][row] = (plugin[k] - plugin[k - 1]) / np.timedelta64(1, 'D')
                out['previous_plugout_unknown'][row] = float(np.isnat(plugout[k - 1]))
            ended = plugout < plugin[k]              # an unknown plug-out time (NaT) counts as not ended
            if not ended.any():
                continue                             # no history yet
            past_energy = energy[ended][np.argsort(plugout[ended], kind='stable')]   # oldest end first
            out['n_past_sessions'][row] = len(past_energy)
            out['past_mean_energy'][row] = past_energy.mean()
            out['past_median_energy'][row] = np.median(past_energy)
            out['past_max_energy'][row] = past_energy.max()
            if len(past_energy) > 1:
                out['past_std_energy'][row] = past_energy.std(ddof=1)
            out['past_mean_energy_last5'][row] = past_energy[-5:].mean()
            out['last_energy'][row] = past_energy[-1]
            out['past_mean_duration_h'][row] = duration[ended].mean()
            if out['previous_plugout_unknown'][row] == 0:
                out['hours_since_plugout'][row] = (plugin[k] - plugout[ended].max()) / np.timedelta64(1, 'h')

    out = pd.DataFrame(out, index=df.index)[names]
    out['n_past_sessions'] = out['n_past_sessions'].astype(int)
    out['previous_plugout_unknown'] = out['previous_plugout_unknown'].astype(int)
    return out


def weather_features(df, weather, weather_locations):
    """Weather at the location, known at the moment of plug-in (all times UTC).

    For a plug-in at 17:35 the last full hour is 17:00, and:
    - temperature_now: the temperature at 17:00;
    - temperature_mean_24h: the mean of the 24 hourly temperatures from 18:00 the day before to 17:00;
    - precipitation_24h: the precipitation in the 24 hours before 17:00. (For each hour,
      Open-Meteo gives the precipitation of the hour before it, so the 24 values up to 17:00
      cover 17:00 the day before to 17:00.)
    """
    w = weather.sort_values(['weather_point', 'time_utc']).copy()
    w['time_utc'] = w['time_utc'].astype('datetime64[ns]')
    steps = w.groupby('weather_point')['time_utc'].diff().dropna()
    assert (steps == pd.Timedelta(hours=1)).all(), 'the weather table must contain every hour'

    by_point = w.groupby('weather_point')
    w['temperature_now'] = w['temperature_2m']
    w['temperature_mean_24h'] = by_point['temperature_2m'].transform(lambda s: s.rolling(24).mean())
    w['precipitation_24h'] = by_point['precipitation'].transform(lambda s: s.rolling(24).sum())

    point_of_location = dict(zip(weather_locations['location'], weather_locations['weather_point']))
    keys = pd.DataFrame({
        'weather_point': df['location'].map(point_of_location).to_numpy(),
        'time_utc': df['plugin_utc'].dt.floor('h').astype('datetime64[ns]').to_numpy(),
    })
    columns = FEATURE_GROUPS['weather']
    merged = keys.merge(w[['weather_point', 'time_utc'] + columns], on=['weather_point', 'time_utc'], how='left')
    merged.index = df.index
    return merged[columns]


def build_feature_table(df, weather=None, weather_locations=None):
    """One row per session: the ID columns, the target and all features.

    Without weather data, the weather features are left out.
    """
    parts = [df[ID_COLUMNS + [TARGET]], time_features(df), location_features(df), user_features(df)]
    if weather is not None:
        parts.append(weather_features(df, weather, weather_locations))
    return pd.concat(parts, axis=1)


def location_features_excluding_user(df):
    """The three location features WITHOUT the user's own sessions (Sub-question 2).

    Used for the context-only feature set, which must contain no information about the user
    (decision R5-B; test-set protocol, Sections 2 and 7). The definitions are the same as in
    location_features, with one change: at the plug-in time t of a session of user u, only the
    sessions of OTHER users at the same location are counted.
    - connected_now: other users' cars that were plugged in before t and not yet unplugged at t;
    - sessions_last_24h: other users' sessions that started in the 24 hours before t;
    - location_mean_energy_7d: mean energy of other users' sessions that ENDED in the 7 days
      before t (missing if none ended).
    The columns have the same names as in location_features, so that they can replace them in
    the context-only feature set. They are saved in a separate file; features.csv is not changed.
    """
    plugin_all = df['plugin_utc'].to_numpy()
    plugout_all = df['plugout_utc'].to_numpy()
    energy_all = df['energy_session'].to_numpy()
    user_all = df['user_id'].to_numpy()
    one_day = np.timedelta64(1, 'D')

    connected_now = np.zeros(len(df), dtype=int)
    sessions_last_24h = np.zeros(len(df), dtype=int)
    mean_energy_7d = np.full(len(df), np.nan)

    for location, rows in df.groupby('location').indices.items():
        plugin, plugout, energy = plugin_all[rows], plugout_all[rows], energy_all[rows]
        user = user_all[rows]
        for k, row in enumerate(rows):
            t = plugin[k]
            other = user != user[k]                          # the only change: other users only
            connected_now[row] = ((plugin < t) & (plugout > t) & other).sum()      # NaT compares as False
            sessions_last_24h[row] = ((plugin < t) & (plugin >= t - one_day) & other).sum()
            ended_recently = (plugout < t) & (plugout >= t - 7 * one_day) & other
            if ended_recently.any():
                mean_energy_7d[row] = energy[ended_recently].mean()

    return pd.DataFrame({'connected_now': connected_now,
                         'sessions_last_24h': sessions_last_24h,
                         'location_mean_energy_7d': mean_energy_7d}, index=df.index)
