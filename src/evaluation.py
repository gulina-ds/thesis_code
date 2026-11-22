"""Cross-validation on the development set: scores, the baselines and nested cross-validation.

Nested cross-validation (Lecture 1, Section 1.8; Lecture 2):
- The OUTER loop estimates how well a model works on users it has not seen. Each of the 5 outer
  folds is held out once; the model is trained on the other 4 folds.
- The INNER loop chooses the hyperparameters, using only the 4 training folds: they are split
  again into 3 folds (grouped by user, stratified by location), and every grid value is scored
  by its mean MAE over these 3 folds. The best value is then refit on all 4 training folds.
So the held-out outer fold is never used to choose anything, and its score is not optimistic.
Every outer fold may choose different hyperparameters; they are all reported.

Sprint 4 adds (at the end of this file) repeated cross-validation, in which the whole nested
cross-validation is run again with new outer folds, and the corrected paired t-test (Lecture 2)
to compare two models over the same folds and repeats.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV

from src.features import feature_columns
from src.models import BASELINES, PARAM_GRIDS, make_model
from src.split import N_OUTER_FOLDS, SEED, group_folds

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / 'results'
N_INNER_FOLDS = 3


def score(y_true, y_pred, user_ids):
    """The scores of one set of predictions.

    - mae, rmse, r2: over all sessions;
    - mae_per_user: the MAE of every user, averaged over users, so that users with many sessions
      do not dominate;
    - mean_error: mean of (predicted - actual); negative means under-prediction on average.
    """
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    abs_error = np.abs(y_pred - y_true)
    return {
        'mae': mean_absolute_error(y_true, y_pred),
        'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
        'r2': r2_score(y_true, y_pred),
        'mae_per_user': pd.Series(abs_error).groupby(np.asarray(user_ids)).mean().mean(),
        'mean_error': float(np.mean(y_pred - y_true)),
    }


def cross_validate_baseline(name, X, y, user_ids, outer_fold):
    """Fit a baseline on 4 outer folds and predict the 5th, for every fold (no tuning needed).

    Returns (scores per fold, predictions for every development session)."""
    rows, predictions = [], pd.Series(np.nan, index=X.index)
    for k in sorted(outer_fold.unique()):
        train, valid = outer_fold != k, outer_fold == k
        model = clone(BASELINES[name]).fit(X[train], y[train])
        predictions[valid] = model.predict(X[valid])
        rows.append({'model': name, 'outer_fold': k,
                     **score(y[valid], predictions[valid], user_ids[valid]),
                     'train_mae': mean_absolute_error(y[train], model.predict(X[train])),
                     'n_sessions': int(valid.sum()), 'n_users': user_ids[valid].nunique()})
    return pd.DataFrame(rows), predictions


def nested_cross_validation(name, X, y, user_ids, locations, outer_fold, seed=SEED, n_jobs=-1,
                            objective=None):
    """Nested cross-validation of one model (see the top of this file).

    The model gets exactly the columns of X (in Sprint 4: all 25 features). `objective` is passed
    to make_model (only for LightGBM; default: squared error).

    Returns four tables:
    - scores:      one row per outer fold (validation scores, training MAE, inner MAE, time);
    - best_params: the hyperparameters chosen in each outer fold;
    - inner:       the mean inner MAE of every grid value in every outer fold;
    - predictions: the out-of-fold prediction for every development session.
    """
    rows, chosen, inner_rows = [], [], []
    predictions = pd.Series(np.nan, index=X.index)
    for k in sorted(outer_fold.unique()):
        train, valid = outer_fold != k, outer_fold == k
        inner_fold = group_folds(user_ids[train], locations[train], N_INNER_FOLDS, seed).to_numpy()
        inner_splits = [(np.flatnonzero(inner_fold != j), np.flatnonzero(inner_fold == j))
                        for j in range(N_INNER_FOLDS)]
        search = GridSearchCV(make_model(name, seed, columns=list(X.columns), objective=objective),
                              PARAM_GRIDS[name], cv=inner_splits,
                              scoring='neg_mean_absolute_error', refit=True, n_jobs=n_jobs,
                              error_score='raise')       # stop at once if a fit fails
        start = time.perf_counter()
        search.fit(X[train], y[train])
        seconds = time.perf_counter() - start

        predictions[valid] = search.predict(X[valid])
        rows.append({'model': name, 'outer_fold': k,
                     **score(y[valid], predictions[valid], user_ids[valid]),
                     'train_mae': mean_absolute_error(y[train], search.predict(X[train])),
                     'inner_mae': -search.best_score_,
                     'n_sessions': int(valid.sum()), 'n_users': user_ids[valid].nunique(),
                     'seconds': round(seconds, 1)})
        params = {param.replace('model__', ''): value for param, value in search.best_params_.items()}
        chosen.append({'model': name, 'outer_fold': k, **params})
        results = pd.DataFrame(search.cv_results_)
        for _, row in results.iterrows():
            inner_rows.append({'model': name, 'outer_fold': k,
                               'params': str({p.replace('model__', ''): v for p, v in row['params'].items()}),
                               'inner_mae': -row['mean_test_score'], 'inner_mae_std': row['std_test_score'],
                               'rank': int(row['rank_test_score'])})
        print(f'{name}: outer fold {k} done in {seconds:.0f} s, validation MAE {rows[-1]["mae"]:.3f} kWh, '
              f'chosen {params}', flush=True)
    return pd.DataFrame(rows), pd.DataFrame(chosen), pd.DataFrame(inner_rows), predictions


def summarise(scores, columns=('mae', 'rmse', 'r2', 'mae_per_user', 'mean_error', 'train_mae')):
    """Mean and standard deviation over the outer folds, one row per model."""
    columns = [c for c in columns if c in scores.columns]
    table = scores.groupby('model', sort=False)[columns].agg(['mean', 'std'])
    table.columns = [f'{column}_{stat}' for column, stat in table.columns]
    return table


# ---------------------------------------------------------------------------- saving


def _replace_rows(path, new_rows, name):
    """Write new_rows to a CSV file, replacing earlier rows of the same model."""
    if path.exists():
        old = pd.read_csv(path)
        new_rows = pd.concat([old[old['model'] != name], new_rows], ignore_index=True)
    new_rows.to_csv(path, index=False)


def save_cv_results(name, scores, predictions, development, best_params=None, inner=None):
    """Save the results of one model or baseline in results/ (earlier results of it are replaced).

    - cv_scores.csv:      scores per model and outer fold;
    - cv_predictions.csv: one row per development session, one column of predictions per model;
    - cv_best_params.csv, cv_inner_results.csv: only for the tuned models.
    `development` has the IDs, the outer fold and the energy of the development sessions.
    """
    RESULTS_DIR.mkdir(exist_ok=True)
    _replace_rows(RESULTS_DIR / 'cv_scores.csv', scores, name)
    if best_params is not None:
        _replace_rows(RESULTS_DIR / 'cv_best_params.csv', best_params, name)
    if inner is not None:
        _replace_rows(RESULTS_DIR / 'cv_inner_results.csv', inner, name)

    path = RESULTS_DIR / 'cv_predictions.csv'
    if path.exists():
        table = pd.read_csv(path)
        if not table['session_id'].equals(development['session_id'].reset_index(drop=True)):
            raise ValueError('cv_predictions.csv belongs to another split; delete it and run again')
    else:
        table = development[['session_id', 'user_id', 'location', 'outer_fold', 'energy_session']].reset_index(drop=True)
    table[name] = predictions.to_numpy()
    table.to_csv(path, index=False)


# ---------------------------------------------------------------------------- Sprint 4: repeated cross-validation


def random_outer_folds(user_ids, locations, seed, n_splits=N_OUTER_FOLDS):
    """Outer folds for one repeat: grouped by user, stratified by location, and random.

    Within each location, the users are put in a random order (seed). One by one, each user goes
    to the fold that so far has the fewest sessions of that location (if several folds are equal:
    the one with the fewest sessions overall). So all sessions of a user stay in one fold, every
    fold gets about the same share of each location's sessions, and another seed gives a really
    different split.

    Why not group_folds (src/split.py) with another seed: StratifiedGroupKFold first sorts the
    users by the spread of their sessions over the locations, which here depends on their number
    of sessions, and only then uses the random order to break ties. With seed 43 instead of 42,
    94% of the development sessions stay in the same fold, so the repeats would be almost copies.
    """
    rng = np.random.RandomState(seed)
    sessions_of_user = user_ids.value_counts()
    location_of_user = locations.groupby(user_ids).first()
    fold_of_user = {}
    total = np.zeros(n_splits)
    for location in sorted(location_of_user.unique()):
        users = np.sort(location_of_user.index[location_of_user == location].to_numpy())
        rng.shuffle(users)
        here = np.zeros(n_splits)
        for user in users:
            k = min(range(n_splits), key=lambda j: (here[j], total[j]))
            fold_of_user[user] = k
            here[k] += sessions_of_user[user]
            total[k] += sessions_of_user[user]
    return user_ids.map(fold_of_user).astype(int)


def repeated_cross_validation(names, development, results_dir, n_repeats=3, first_seed=SEED,
                              outer_fold=None, n_jobs=-1, columns=None, objective=None):
    """Repeated cross-validation of baselines and models on the development set (Sprint 4).

    Repeat r runs the whole (nested) cross-validation again with the seed first_seed + r. The seed
    sets new outer folds (see random_outer_folds), the inner folds and the random parts of the
    models. All models and baselines use the same folds within a repeat, so they can be compared
    in pairs. If `outer_fold` is given, these folds are used and only one repeat is run
    (the sensitivity analysis in notebook 06 uses the folds of repeat 0).

    `development` has the feature columns and session_id, user_id, location and energy_session.
    The results are saved in results_dir after every model and repeat, in the same four files as
    in Sprint 3, each with an extra column 'repeat'. A model that is already saved for a repeat is
    skipped, so a run that was stopped can simply be started again.

    columns:   the feature columns. The default (None) is all 25 features, as in Sprint 4;
               Sub-question 2 uses smaller feature sets (models only, no baselines).
    objective: passed to LightGBM (default: squared error; 'l1' for the sensitivity analysis).
    """
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    columns = feature_columns() if columns is None else list(columns)
    X, y = development[columns], development['energy_session']
    user_ids, locations = development['user_id'], development['location']
    if outer_fold is not None:
        n_repeats = 1

    scores_path = results_dir / 'cv_scores.csv'
    done = set()
    if scores_path.exists():
        saved = pd.read_csv(scores_path)
        done = set(zip(saved['repeat'], saved['model']))

    for repeat in range(n_repeats):
        seed = first_seed + repeat
        folds = outer_fold if outer_fold is not None else random_outer_folds(user_ids, locations, seed)
        for name in names:
            if (repeat, name) in done:
                print(f'repeat {repeat}, {name}: already saved, skipped', flush=True)
                continue
            print(f'repeat {repeat} (seed {seed}), {name}:', flush=True)
            if name in BASELINES:
                scores, predictions = cross_validate_baseline(name, X, y, user_ids, folds)
                best_params, inner = None, None
            else:
                scores, best_params, inner, predictions = nested_cross_validation(
                    name, X, y, user_ids, locations, folds, seed=seed, n_jobs=n_jobs, objective=objective)
            _save_rows(scores_path, scores, repeat, name)
            if best_params is not None:
                _save_rows(results_dir / 'cv_best_params.csv', best_params, repeat, name)
                _save_rows(results_dir / 'cv_inner_results.csv', inner, repeat, name)
            _save_predictions(results_dir / 'cv_predictions.csv', development, folds, repeat, name, predictions)


def _save_rows(path, new_rows, repeat, name):
    """Add the rows of one model and repeat to a CSV file (earlier rows of the same model and
    repeat are replaced; other models and repeats are kept)."""
    new_rows = new_rows.copy()
    new_rows.insert(0, 'repeat', repeat)
    if path.exists():
        old = pd.read_csv(path)
        old = old[~((old['repeat'] == repeat) & (old['model'] == name))]
        new_rows = pd.concat([old, new_rows], ignore_index=True)
    new_rows.to_csv(path, index=False)


def _save_predictions(path, development, outer_fold, repeat, name, predictions):
    """Out-of-fold predictions: one block of rows per repeat (one row per development session),
    one column per model."""
    block = pd.DataFrame({'repeat': repeat,
                          'session_id': development['session_id'].to_numpy(),
                          'user_id': development['user_id'].to_numpy(),
                          'location': development['location'].to_numpy(),
                          'outer_fold': np.asarray(outer_fold),
                          'energy_session': development['energy_session'].to_numpy()})
    if not path.exists():
        table = block.assign(**{name: predictions.to_numpy()})
    else:
        table = pd.read_csv(path)
        rows = (table['repeat'] == repeat).to_numpy()
        if rows.any():
            same = (rows.sum() == len(block)
                    and np.array_equal(table.loc[rows, 'session_id'].astype(str).to_numpy(),
                                       block['session_id'].astype(str).to_numpy()))
            if not same:
                raise ValueError(f'{path} has other sessions for repeat {repeat}; delete it and run again')
            table.loc[rows, name] = predictions.to_numpy()
        else:
            table = pd.concat([table, block.assign(**{name: predictions.to_numpy()})], ignore_index=True)
    table.to_csv(path, index=False)


def corrected_t_test(differences, test_share):
    """Corrected resampled t-test (Nadeau and Bengio, 2003; Lecture 2) for paired differences
    from repeated cross-validation.

    differences: one difference per outer fold and repeat (for example 3 x 5 = 15 values);
    test_share:  size of a validation fold divided by the size of its training part (about 1/4
                 with 5 folds).
    The usual paired t-test treats the folds as independent. They are not: the training parts of
    different folds share most of their data, so the usual test is too optimistic. The correction
    replaces 1/J by 1/J + test_share in the variance of the mean (J = number of differences).
    Returns the mean difference, its corrected standard error, t, the degrees of freedom (J - 1),
    the two-sided p-value and the 95% confidence interval of the mean difference.
    """
    d = np.asarray(differences, dtype=float)
    n = len(d)
    mean = d.mean()
    se = np.sqrt((1 / n + test_share) * d.var(ddof=1))
    t = mean / se
    half_width = stats.t.ppf(0.975, n - 1) * se
    return {'mean_difference': mean, 'se_corrected': se, 't': t, 'df': n - 1,
            'p': 2 * stats.t.sf(abs(t), n - 1),
            'ci_low': mean - half_width, 'ci_high': mean + half_width}


def compare_models(scores, pairs, metric='mae', alpha=0.05):
    """Compare pairs of models over the same outer folds and repeats (paired), with the corrected
    t-test and a Bonferroni correction for the number of pairs.

    scores: the table saved by repeated_cross_validation (one row per repeat, outer fold and model).
    pairs:  list of (model_a, model_b). The difference is model_a minus model_b, so a negative
            difference in MAE means that model_a has the lower error.
    """
    table = scores.pivot_table(index=['repeat', 'outer_fold'], columns='model', values=metric)
    rows = []
    for a, b in pairs:
        # size of each validation fold relative to its training part, averaged over the folds
        sizes = scores[scores['model'] == a]
        n_total = sizes.groupby('repeat')['n_sessions'].transform('sum')
        test_share = float((sizes['n_sessions'] / (n_total - sizes['n_sessions'])).mean())
        difference = table[a] - table[b]
        rows.append({'model_a': a, 'model_b': b,
                     f'{metric}_a': table[a].mean(), f'{metric}_b': table[b].mean(),
                     'n_folds': len(difference), 'a_lower_in_folds': int((difference < 0).sum()),
                     'pct_lower': 100 * (1 - table[a] / table[b]).mean(),
                     **corrected_t_test(difference, test_share)})
    result = pd.DataFrame(rows)
    result['p_bonferroni'] = (result['p'] * len(pairs)).clip(upper=1.0)
    result['significant'] = result['p_bonferroni'] < alpha
    # The confidence interval that matches the Bonferroni correction (level 1 - alpha / number of
    # pairs, about 99.2% for 6 pairs): it excludes 0 exactly when the pair is significant.
    half_width = stats.t.ppf(1 - alpha / (2 * len(pairs)), result['df']) * result['se_corrected']
    result['ci_low_bonferroni'] = result['mean_difference'] - half_width
    result['ci_high_bonferroni'] = result['mean_difference'] + half_width
    return result
