"""Checks that the features only use information known at the moment of plug-in."""
import numpy as np
import pandas as pd

from src.features import location_features, time_features, user_features, weather_features
from src.features import location_features_excluding_user

FAR_FUTURE = np.datetime64('2100-01-01')


def data_known_at(df, t):
    """The sessions as they were known at time t (UTC).

    - Sessions that start after t are removed.
    - Sessions that have not ended by t (still running, or with an unknown plug-out time)
      keep their plug-in time, but their energy and duration are not known yet (set to missing).
    - Sessions that are still connected at t get a far-future plug-out time: at t we only
      know that the car is still plugged in, not when it will leave.
    """
    known = df[df['plugin_utc'] <= t].copy()
    not_ended = ~(known['plugout_utc'] < t)
    known.loc[not_ended, ['energy_session', 'duration_h']] = np.nan
    still_connected = known['plugout_utc'] > t
    known.loc[still_connected, 'plugout_utc'] = FAR_FUTURE
    return known


def check_no_future_information(df, features, sessions, weather=None, weather_locations=None):
    """For each session in `sessions`, rebuild the data as it was known at its plug-in time,
    recompute its features, and compare them with `features` (computed from the full data).

    Returns a table with one row per difference. An empty table means the check passed.
    """
    point_of_location = {} if weather_locations is None else dict(
        zip(weather_locations['location'], weather_locations['weather_point']))
    differences = []
    for i in sessions:
        t = df.at[i, 'plugin_utc']
        # Only sessions at the same location (which includes all of the user's sessions) matter
        known = data_known_at(df[df['location'] == df.at[i, 'location']], t)
        parts = [time_features(known.loc[[i]]), location_features(known), user_features(known)]
        if weather is not None:
            point = point_of_location[df.at[i, 'location']]
            weather_then = weather[(weather['weather_point'] == point) & (weather['time_utc'] <= t)]
            parts.append(weather_features(known.loc[[i]], weather_then, weather_locations))
        recomputed = pd.concat([part.loc[[i]] for part in parts], axis=1)

        for column in recomputed.columns:
            now, full = recomputed.at[i, column], features.at[i, column]
            same = (pd.isna(now) and pd.isna(full)) or (
                not pd.isna(now) and not pd.isna(full) and np.isclose(now, full))
            if not same:
                differences.append({'session': i, 'feature': column,
                                    'full_data': full, 'known_at_plugin': now})
    return pd.DataFrame(differences, columns=['session', 'feature', 'full_data', 'known_at_plugin'])


def check_location_excluding_user(df, excluded, sessions):
    """The same replay check for location_features_excluding_user (Sub-question 2).

    For each session in `sessions`, rebuild the data as it was known at its plug-in time,
    recompute the three location features without the user's own sessions, and compare them
    with `excluded` (computed from the full data).

    Returns a table with one row per difference. An empty table means the check passed.
    """
    differences = []
    for i in sessions:
        t = df.at[i, 'plugin_utc']
        known = data_known_at(df[df['location'] == df.at[i, 'location']], t)
        recomputed = location_features_excluding_user(known).loc[[i]]
        for column in recomputed.columns:
            now, full = recomputed.at[i, column], excluded.at[i, column]
            same = (pd.isna(now) and pd.isna(full)) or (
                not pd.isna(now) and not pd.isna(full) and np.isclose(now, full))
            if not same:
                differences.append({'session': i, 'feature': column,
                                    'full_data': full, 'known_at_plugin': now})
    return pd.DataFrame(differences, columns=['session', 'feature', 'full_data', 'known_at_plugin'])
