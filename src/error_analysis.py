"""Error analysis for Sub-question 3 (Sprint 5): where does the best model make its largest
errors, and are some groups of users systematically under-predicted?

The analysis uses the out-of-fold predictions of the repeated cross-validation in notebook 06:
every development session was predicted three times, once per repeat, each time by a model that
had never seen its user. Nothing is trained here, and the test sets are not used.

Three rules (research design, Section 4):
- Errors are predicted - actual, so a negative mean error means under-prediction.
- Groups only use information that is known at plug-in (the features of the session). Grouping
  by a value that contains the energy of the session itself, such as the actual energy or the
  user's mean over all sessions, makes the high groups look under-predicted by construction
  (regression to the mean).
- Confidence intervals come from a bootstrap over users. The sessions of one user are not
  independent, so whole users are drawn with replacement, from all users. (Drawing within each
  location was considered, but a location with only one or two users then adds no variation,
  which makes the intervals too narrow; independent review, R8.)
"""
import numpy as np
import pandas as pd

from src.split import SEED

UNDER_KWH = 10       # "under-predicted by a lot": more than 10 kWh below the actual energy
MIN_HISTORY = 6      # the behaviour groups need at least 6 earlier ended sessions
N_BOOT = 1000        # number of bootstrap samples
HISTORY_BINS = [-1, 0, 5, 20, np.inf]
HISTORY_LABELS = ['0', '1–5', '6–20', 'more than 20']
THIRDS = ['low', 'middle', 'high']
# behaviour value -> name of its group column
BEHAVIOUR = {'sessions_per_week': 'frequency', 'typical_energy': 'amount',
             'irregularity': 'irregularity'}
SEASONS = {12: 'winter', 1: 'winter', 2: 'winter', 3: 'spring', 4: 'spring', 5: 'spring',
           6: 'summer', 7: 'summer', 8: 'summer', 9: 'autumn', 10: 'autumn', 11: 'autumn'}
MARCH_2020 = pd.Timestamp('2020-03-01')
METRICS = {'mae': 'abs_error', 'mean_error': 'error', 'under_share': 'under_a_lot'}


# ---------------------------------------------------------------------------- errors per session

def session_errors(predictions, models):
    """One row per model and session, with the errors averaged over the three repeats.

    predictions: cv_predictions.csv of notebook 06 (one row per repeat and session).
    Averaging over the repeats gives exactly the same MAE, mean error and share per group as
    pooling the three repeats, but every session is counted once (in counts, plots and sums).
    under_a_lot is the share of the repeats in which the session was under-predicted by more
    than UNDER_KWH."""
    long = predictions.melt(id_vars=['repeat', 'session_id', 'energy_session'], value_vars=models,
                            var_name='model', value_name='predicted')
    long['error'] = long['predicted'] - long['energy_session']
    long['abs_error'] = long['error'].abs()
    long['under_a_lot'] = (long['error'] < -UNDER_KWH).astype(float)
    return (long.groupby(['model', 'session_id'], sort=False)
                .agg(actual=('energy_session', 'first'), predicted=('predicted', 'mean'),
                     error=('error', 'mean'), abs_error=('abs_error', 'mean'),
                     under_a_lot=('under_a_lot', 'mean'))
                .reset_index())


# ---------------------------------------------------------------------------- groups known at plug-in

def known_at_plugin(features):
    """The values that define the groups, for every session in `features`.

    Pass the full feature table (all sessions), so that each user's first plug-in is known."""
    first_plugin = features.groupby('user_id')['plugin_utc'].transform('min')
    weeks = (features['plugin_utc'] - first_plugin).dt.total_seconds() / (7 * 24 * 3600)
    return pd.DataFrame({
        'session_id': features['session_id'],
        'user_id': features['user_id'],
        'location': features['location'],
        'plugin_time': features['plugin_time'],
        'n_past_sessions': features['n_past_sessions'],
        'history': pd.cut(features['n_past_sessions'], HISTORY_BINS, labels=HISTORY_LABELS),
        # sessions per week so far: earlier ended sessions / weeks since the user's first plug-in
        'sessions_per_week': features['n_past_sessions'] / weeks.where(weeks > 0),
        # the user's typical amount so far (also the prediction of the user-median baseline)
        'typical_energy': features['past_median_energy'],
        # how much the user's amounts varied so far: coefficient of variation (std / mean)
        'irregularity': features['past_std_energy'] / features['past_mean_energy'],
        'season': pd.Categorical(features['plugin_time'].dt.month.map(SEASONS),
                                 categories=['winter', 'spring', 'summer', 'autumn']),
        'period': pd.Categorical(np.where(features['plugin_time'] < MARCH_2020,
                                          'before March 2020', 'from March 2020'),
                                 categories=['before March 2020', 'from March 2020']),
    })


def tertile_edges(groups):
    """The edges between the lowest, middle and highest third of each behaviour value, among
    sessions with at least MIN_HISTORY earlier sessions. Compute them on the development set and
    reuse them for the test sets."""
    enough = groups['n_past_sessions'] >= MIN_HISTORY
    return {column: groups.loc[enough, column].quantile([1 / 3, 2 / 3]).tolist()
            for column in BEHAVIOUR}


def add_behaviour_groups(groups, edges):
    """Add the thirds of frequency, amount and irregularity, and the group 'rarely but a lot'
    (lowest third of frequency and highest third of amount: a proxy for a large battery).
    Sessions with fewer than MIN_HISTORY earlier sessions get no behaviour group (missing)."""
    groups = groups.copy()
    enough = groups['n_past_sessions'] >= MIN_HISTORY
    for column, name in BEHAVIOUR.items():
        bins = [-np.inf] + list(edges[column]) + [np.inf]
        groups[name] = pd.cut(groups[column], bins, labels=THIRDS).where(enough)
    rarely_a_lot = (groups['frequency'] == 'low') & (groups['amount'] == 'high')
    groups['charging_type'] = pd.Categorical(
        pd.Series(np.where(rarely_a_lot, 'rarely but a lot', 'other'), index=groups.index).where(enough),
        categories=['rarely but a lot', 'other'])
    return groups


# ---------------------------------------------------------------------------- bootstrap over users

def bootstrap_weights(n_users, n_boot=N_BOOT, seed=SEED):
    """How often every user is drawn in every bootstrap sample (array: n_boot x n_users).

    Every sample draws n_users users with replacement from all users, so a user can be drawn
    several times or not at all."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_users, size=(n_boot, n_users))
    return np.stack([np.bincount(sample, minlength=n_users) for sample in draws]).astype(float)


def _users(errors, groups):
    """The users of the analysed sessions, sorted (so that the bootstrap samples are the same in
    every call)."""
    in_errors = groups['session_id'].isin(errors['session_id'])
    return pd.Index(np.sort(groups.loc[in_errors, 'user_id'].unique()), name='user_id')


def _bootstrap(errors, groups, by, model, n_boot, seed):
    """For every group of `by`: the per-user sums, and the point estimate and bootstrap samples of
    each metric. Sessions without a group are left out."""
    users = _users(errors, groups)
    weights = bootstrap_weights(len(users), n_boot, seed)
    data = errors[errors['model'] == model].merge(groups[['session_id', 'user_id', by]],
                                                  on='session_id').dropna(subset=[by])
    sums = data.groupby([by, 'user_id'], observed=True).agg(
        sessions=('abs_error', 'size'), abs_error=('abs_error', 'sum'), error=('error', 'sum'),
        under_a_lot=('under_a_lot', 'sum'), actual=('actual', 'sum'),
        predicted=('predicted', 'sum'))
    result = {}
    for group, table in sums.groupby(level=by, observed=True, sort=False):
        table = table.droplevel(by).reindex(users, fill_value=0)
        n = table['sessions'].to_numpy(dtype=float)
        estimates = {}
        for metric, column in METRICS.items():
            total = table[column].to_numpy(dtype=float)
            estimates[metric] = total.sum() / n.sum()
            with np.errstate(invalid='ignore', divide='ignore'):
                estimates[metric + '_boot'] = (weights @ total) / (weights @ n)
        result[group] = (table, estimates)
    return result


def group_errors(errors, groups, by, models, n_boot=N_BOOT, seed=SEED):
    """Errors per group and model, with 95% bootstrap confidence intervals (over users).

    by: the column of `groups` that defines the groups. Returns one row per model and group:
    sessions, users, mean actual and predicted energy, MAE with its interval, MAE relative to the
    mean actual energy (%), mean error with its interval, and the share of sessions
    under-predicted by more than UNDER_KWH (%) with its interval."""
    rows = []
    for model in models:
        for group, (table, est) in _bootstrap(errors, groups, by, model, n_boot, seed).items():
            sessions = table['sessions'].sum()
            row = {'model': model, by: group, 'sessions': int(sessions),
                   'users': int((table['sessions'] > 0).sum()),
                   'mean_actual': table['actual'].sum() / sessions,
                   'mean_predicted': table['predicted'].sum() / sessions}
            for metric in METRICS:
                scale = 100 if metric == 'under_share' else 1      # the share in %
                low, high = np.nanpercentile(est[metric + '_boot'], [2.5, 97.5])
                row[metric] = scale * est[metric]
                row[metric + '_low'], row[metric + '_high'] = scale * low, scale * high
            row['relative_mae'] = 100 * row['mae'] / row['mean_actual']
            rows.append(row)
    return pd.DataFrame(rows)


def _difference(est_a, est_b, labels):
    rows = []
    for metric in ['mae', 'mean_error']:
        samples = est_a[metric + '_boot'] - est_b[metric + '_boot']
        low, high = np.nanpercentile(samples, [2.5, 97.5])
        rows.append({**labels, 'metric': metric, 'difference': est_a[metric] - est_b[metric],
                     'low': low, 'high': high})
    return rows


def group_gap(errors, groups, by, model, group_a, group_b, n_boot=N_BOOT, seed=SEED):
    """Group a minus group b for one model, in MAE and in mean error, with 95% bootstrap
    intervals. Both groups are computed on the same bootstrap samples."""
    result = _bootstrap(errors, groups, by, model, n_boot, seed)
    labels = {'model': model, 'groups': f'{group_a} minus {group_b}'}
    return pd.DataFrame(_difference(result[group_a][1], result[group_b][1], labels))


def model_gap(errors, groups, by, model_a, model_b, n_boot=N_BOOT, seed=SEED):
    """Model a minus model b in every group, in MAE and in mean error, with 95% bootstrap
    intervals (the same sessions and the same bootstrap samples for both models)."""
    result_a = _bootstrap(errors, groups, by, model_a, n_boot, seed)
    result_b = _bootstrap(errors, groups, by, model_b, n_boot, seed)
    rows = []
    for group in result_a:
        rows += _difference(result_a[group][1], result_b[group][1],
                            {'models': f'{model_a} minus {model_b}', by: group})
    return pd.DataFrame(rows)


def bounded_group_loss(table, by):
    """Lecture 4, Section 4.4, per model: the worst group MAE, the gap between the worst and the
    best group, and their ratio (best / worst; 1 means equal); and the most under-predicted
    group (lowest mean error)."""
    rows = []
    for model, t in table.groupby('model', sort=False):
        worst, best = t.loc[t['mae'].idxmax()], t.loc[t['mae'].idxmin()]
        under = t.loc[t['mean_error'].idxmin()]
        rows.append({'model': model, 'worst group': worst[by], 'worst MAE': worst['mae'],
                     'best group': best[by], 'best MAE': best['mae'],
                     'gap (worst − best)': worst['mae'] - best['mae'],
                     'ratio (best / worst)': best['mae'] / worst['mae'],
                     'most under-predicted group': under[by], 'its mean error': under['mean_error']})
    return pd.DataFrame(rows)


def show(table, by, labels=None):
    """The table of group_errors in a form for reading: 'estimate [low, high]', groups in their
    order and the models of each group next to each other."""
    def with_ci(metric, digits=2):
        f = f'{{:.{digits}f}}'.format
        return (table[metric].map(f) + ' [' + table[metric + '_low'].map(f) + ', '
                + table[metric + '_high'].map(f) + ']')

    group_order = {group: i for i, group in enumerate(pd.unique(table[by]))}
    model_order = {model: i for i, model in enumerate(pd.unique(table['model']))}
    out = pd.DataFrame({
        'group': table[by].astype(str),
        'model': table['model'].map(labels) if labels else table['model'],
        'sessions': table['sessions'], 'users': table['users'],
        'mean actual (kWh)': table['mean_actual'].round(1),
        'MAE (kWh)': with_ci('mae'),
        'MAE / mean actual (%)': table['relative_mae'].round(0).astype(int),
        'mean error (kWh)': with_ci('mean_error'),
        f'under by > {UNDER_KWH} kWh (%)': with_ci('under_share', 1),
    })
    order = table[by].map(group_order) * 100 + table['model'].map(model_order)
    return out.loc[order.sort_values(kind='stable').index].reset_index(drop=True)


# ---------------------------------------------------------------------------- nightly totals

def nightly_totals(predictions, groups, models):
    """The total actual and predicted energy per location and night.

    A night runs from 12:00 to 12:00 the next day, the window in which cars that are plugged in
    in the evening are charged: a plug-in at 01:00 belongs to the night that began the day
    before. The error of a total is computed in every repeat and then averaged over the repeats,
    as for single sessions. Only development sessions are included, so the totals are smaller
    than the real totals of a building."""
    data = predictions[['repeat', 'session_id', 'energy_session'] + list(models)].merge(
        groups[['session_id', 'location', 'plugin_time']], on='session_id')
    data['night'] = (data['plugin_time'] - pd.Timedelta(hours=12)).dt.normalize()
    keys = ['repeat', 'location', 'night']
    sums = data.groupby(keys)[['energy_session'] + list(models)].sum()
    sessions = data.groupby(keys).size()
    rows = []
    for model in models:
        error = sums[model] - sums['energy_session']
        per_night = pd.DataFrame({'sessions': sessions, 'actual': sums['energy_session'],
                                  'error': error, 'abs_error': error.abs()})
        per_night = per_night.groupby(['location', 'night']).mean()    # average over the repeats
        per_night.insert(0, 'model', model)
        rows.append(per_night.reset_index())
    return pd.concat(rows, ignore_index=True)
