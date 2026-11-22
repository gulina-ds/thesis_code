"""Evaluation on the two test sets (notebooks 08 and 09; test-set protocol v0.4, Sections 1 and 5–9).

- rehearsal_sets: the fake test sets for the rehearsal (DRY_RUN = True), made from the
  development set only (protocol, Section 1, step 4).
- final_model: tune and refit one model on the whole development set (Section 5).
- user_sums, bootstrap_metrics, evaluate: the five metrics of Section 6 with intervals from a
  bootstrap over users: whole users are drawn with replacement, from all users of the test set,
  10,000 times (decision R8; T8). independent_weights: for a difference between the two test
  sets (T2).
- grouped_permutation_importance: Section 7 (T9).
- md5 and the freeze record: Section 13.

The test sets are used once (protocol, Section 0): the predictions and all tables are saved in
the same run, and later figures and tables are made from the saved files.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GridSearchCV

from src.error_analysis import bootstrap_weights
from src.models import PARAM_GRIDS, make_model
from src.split import DEVELOPMENT, SEED, TEST_NEW, TEST_RETURNING, is_last_share_of_user

N_BOOT_TEST = 10_000
METRICS = ['mae', 'rmse', 'r2', 'mae_per_user', 'mean_error']


# ---------------------------------------------------------------------------- rehearsal

def rehearsal_sets(development):
    """The set of every development session in the rehearsal (protocol, Section 1, step 4):
    - fake new-user test set: all sessions of the development users in outer fold 0 (split.csv);
    - fake returning-user test set: for every other development user, the last 20% of his or her
      development sessions in time (the same rule as the real split, src/split.py);
    - all other development sessions: the training data.
    `development` needs session_id, user_id, plugin_utc and outer_fold. Returns a Series with the
    index of `development` and the values of src/split.py (development, test_returning, test_new)."""
    sets = pd.Series(DEVELOPMENT, index=development.index)
    is_new = development['outer_fold'] == 0
    sets[is_new] = TEST_NEW
    is_last = is_last_share_of_user(development[~is_new])
    sets[is_last.index[is_last]] = TEST_RETURNING
    return sets


# ---------------------------------------------------------------------------- final models

def final_model(name, X, y, outer_fold, seed=SEED, n_jobs=-1):
    """Section 5: grid search with the Sprint 4 grid (PARAM_GRIDS) over the given folds (grouped
    by user: the outer folds of split.csv), the MAE as score, and a refit on all given sessions.
    The model gets exactly the columns of X. Returns the fitted GridSearchCV; its best_score_ is
    the best value picked from the grid, so it is optimistic and only kept as a diagnostic."""
    folds = np.asarray(outer_fold)
    splits = [(np.flatnonzero(folds != k), np.flatnonzero(folds == k)) for k in np.unique(folds)]
    search = GridSearchCV(make_model(name, seed, columns=list(X.columns)), PARAM_GRIDS[name], cv=splits,
                          scoring='neg_mean_absolute_error', refit=True, n_jobs=n_jobs,
                          error_score='raise')
    return search.fit(X, y)


def chosen_params(search):
    """The chosen hyperparameters without the 'model__' prefix, as a JSON text (for saving)."""
    return json.dumps({p.replace('model__', ''): v for p, v in search.best_params_.items()})


def at_grid_edge(name, search):
    """The chosen values that are the smallest or the largest value of their grid (Section 5: say
    so in the thesis; the grid is not widened). Grids with two values are always at an edge."""
    edges = []
    for param, values in PARAM_GRIDS[name].items():
        value = search.best_params_[param]
        if value in (min(values), max(values)):
            edges.append(f"{param.replace('model__', '')} = {value}")
    return '; '.join(edges)


# ---------------------------------------------------------------------------- bootstrap over users

def user_sums(actual, predicted, user_ids, users):
    """Per-user sums for the five metrics, in the order of `users` (users without sessions get
    zeros). The error is predicted - actual."""
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    error = predicted - actual
    table = pd.DataFrame({'user_id': np.asarray(user_ids), 'n': 1.0, 'abs_error': np.abs(error),
                          'sq_error': error ** 2, 'error': error, 'y': actual, 'y2': actual ** 2})
    sums = table.groupby('user_id').sum().reindex(users, fill_value=0.0)
    with np.errstate(invalid='ignore', divide='ignore'):
        sums['user_mae'] = (sums['abs_error'] / sums['n']).fillna(0.0)
    sums['has_sessions'] = (sums['n'] > 0).astype(float)
    return sums


def bootstrap_metrics(sums, weights):
    """The five metrics for every row of `weights` (a row says how often each user is drawn).
    With one row of ones, these are the usual metrics (the same as src/evaluation.score):
    MAE, RMSE, R² = 1 - SSE / SST, the MAE per user averaged over users, and the mean error."""
    w = np.atleast_2d(weights)
    n = w @ sums['n'].to_numpy()
    sse = w @ sums['sq_error'].to_numpy()
    total_y = w @ sums['y'].to_numpy()
    sst = w @ sums['y2'].to_numpy() - total_y ** 2 / n
    with np.errstate(invalid='ignore', divide='ignore'):
        return {'mae': (w @ sums['abs_error'].to_numpy()) / n,
                'rmse': np.sqrt(sse / n),
                'r2': 1 - sse / sst,
                'mae_per_user': (w @ sums['user_mae'].to_numpy()) / (w @ sums['has_sessions'].to_numpy()),
                'mean_error': (w @ sums['error'].to_numpy()) / n}


def interval(samples, level):
    """Percentile interval of the bootstrap samples (missing values ignored)."""
    tail = 100 * (1 - level) / 2
    return np.nanpercentile(samples, [tail, 100 - tail])


def independent_weights(n_users, n_boot=N_BOOT_TEST, seed=SEED):
    """Bootstrap weights for several test sets (n_users: the number of users of each set), drawn
    one after the other from one random generator, so that the samples of the different sets are
    independent. Used for a difference between the two test sets (Section 6, T2), where the
    users of the two sets are different people."""
    rng = np.random.default_rng(seed)
    weights = []
    for n in n_users:
        draws = rng.integers(0, n, size=(n_boot, n))
        weights.append(np.stack([np.bincount(sample, minlength=n) for sample in draws]).astype(float))
    return weights


def evaluate(data, models, pairs, n_boot=N_BOOT_TEST, seed=SEED, alpha=0.05):
    """The metrics of Section 6 on one test set, with intervals from a bootstrap over users.

    data:   one row per test session, with user_id, energy_session and one column of predictions
            per model;
    pairs:  the comparisons (a, b) of the family (Section 6: the six pairs of SQ1).
    Returns two tables:
    - metrics: one row per model, the five metrics and their 95% intervals;
    - pairs:   one row per pair: the MAE difference a - b and the relative difference
               1 - MAE_a / MAE_b, each with its 95% interval and the interval that matches the
               Bonferroni correction for the number of pairs (level 1 - alpha / len(pairs)).
    All models use the same bootstrap samples, so the differences are paired."""
    users = pd.Index(np.sort(data['user_id'].unique()), name='user_id')
    weights = bootstrap_weights(len(users), n_boot, seed)
    point, boot = {}, {}
    for model in models:
        sums = user_sums(data['energy_session'], data[model], data['user_id'], users)
        point[model] = {k: float(v[0]) for k, v in bootstrap_metrics(sums, np.ones(len(users))).items()}
        boot[model] = bootstrap_metrics(sums, weights)

    rows = []
    for model in models:
        row = {'model': model, 'sessions': len(data), 'users': len(users)}
        for metric in METRICS:
            low, high = interval(boot[model][metric], 1 - alpha)
            row.update({metric: point[model][metric], f'{metric}_low': low, f'{metric}_high': high})
        rows.append(row)

    bonferroni = 1 - alpha / max(len(pairs), 1)
    comparisons = []
    for a, b in pairs:
        difference = boot[a]['mae'] - boot[b]['mae']
        relative = 1 - boot[a]['mae'] / boot[b]['mae']
        row = {'model_a': a, 'model_b': b, 'mae_a': point[a]['mae'], 'mae_b': point[b]['mae'],
               'difference': point[a]['mae'] - point[b]['mae'],
               'relative': 1 - point[a]['mae'] / point[b]['mae'], 'bonferroni_level': bonferroni}
        for name, samples in [('difference', difference), ('relative', relative)]:
            row[f'{name}_low'], row[f'{name}_high'] = interval(samples, 1 - alpha)
            row[f'{name}_low_bonferroni'], row[f'{name}_high_bonferroni'] = interval(samples, bonferroni)
        comparisons.append(row)
    return pd.DataFrame(rows), pd.DataFrame(comparisons)


# ---------------------------------------------------------------------------- grouped permutation importance

def grouped_permutation_importance(model, X, y, groups, n_repeats=30, seed=SEED):
    """Section 7 (T9): for each group of features, shuffle all its columns together (one random
    order of the test sessions for the whole group), on the raw feature columns before the
    pipeline, so that missing values and their flags move together. The importance is the
    increase of the MAE. Repeated n_repeats times (seed fixed). Returns one row per group: the mean
    increase and the 2.5 and 97.5 percentiles of the n_repeats increases. These percentiles only
    show the randomness of the shuffling; they are not a confidence interval."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=float)
    base = mean_absolute_error(y, model.predict(X))
    rows = []
    for group, columns in groups.items():
        increases = []
        for _ in range(n_repeats):
            order = rng.permutation(len(X))
            shuffled = X.copy()
            for column in columns:                          # column by column keeps each dtype
                shuffled[column] = X[column].to_numpy()[order]
            increases.append(mean_absolute_error(y, model.predict(shuffled)) - base)
        low, high = np.percentile(increases, [2.5, 97.5])
        rows.append({'group': group, 'mae_without_shuffling': base, 'mean_increase': float(np.mean(increases)),
                     'p2_5': low, 'p97_5': high, 'repeats': n_repeats})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- freeze (Section 13)

def md5(path):
    """MD5 checksum of a file."""
    digest = hashlib.md5()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def write_freeze_record(paths, root, record_file):
    """Write 'md5  path' (paths relative to root) for every file, like the md5sum tool."""
    root = Path(root)
    lines = [f'{md5(root / p)}  {Path(p).as_posix()}' for p in sorted(paths)]
    Path(record_file).write_text('\n'.join(lines) + '\n')
    return lines


def check_freeze_record(record_file, root, skip=('notebooks/',)):
    """Compare every file in the freeze record with its MD5 now. Files whose path starts with one
    of `skip` are not checked: the notebooks change when they are run and saved; their frozen
    version is in the git commit. Returns the files that differ or are missing (empty = passed)."""
    root = Path(root)
    problems = []
    for line in Path(record_file).read_text().splitlines():
        if not line.strip():
            continue
        checksum, path = line.split('  ', 1)
        if path.startswith(skip):
            continue
        if not (root / path).exists():
            problems.append((path, 'missing'))
        elif md5(root / path) != checksum:
            problems.append((path, 'changed'))
    return problems
