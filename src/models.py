"""The four baselines and the three models of Sub-question 1, with their hyperparameter grids.

Baselines (no tuning):
- global_median:    the median energy of the training sessions;
- location_median:  the median energy of the training sessions at the same location;
- previous_session: the energy of the user's last ended session (feature last_energy);
- user_median:      the median energy of the user's ended sessions (feature past_median_energy).
The last two fall back to the location median when the user has no history yet.
All medians are computed from the training folds only.

Models (all trained with squared-error loss, so they predict the mean; tuned on MAE):
- ridge:          linear regression with an L2 penalty;
- random_forest:  scikit-learn RandomForestRegressor;
- lightgbm:       LightGBM gradient boosting (LGBMRegressor).
All three use the same preprocessing, fitted on the training data only: missing values are
filled with the median and get a 0/1 flag; location, weekday and month are one-hot encoded.
Ridge also standardises the features, because its penalty depends on their scale.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import CATEGORICAL_FEATURES, feature_columns
from src.split import SEED

# ---------------------------------------------------------------------------- baselines


class GlobalMedian(BaseEstimator, RegressorMixin):
    """Predicts the median energy of the training sessions for every session."""

    def fit(self, X, y):
        self.median_ = float(np.median(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.median_)


class LocationMedian(BaseEstimator, RegressorMixin):
    """Predicts the median energy of the training sessions at the same location
    (the global median for a location without training sessions)."""

    def fit(self, X, y):
        y = pd.Series(np.asarray(y, dtype=float), index=X.index)
        self.global_median_ = float(y.median())
        self.medians_ = y.groupby(X['location']).median()
        return self

    def predict(self, X):
        return X['location'].map(self.medians_).fillna(self.global_median_).to_numpy(dtype=float)


class UserHistory(BaseEstimator, RegressorMixin):
    """Predicts a summary of the user's own history (a feature column, e.g. past_median_energy).
    When the user has no history yet, it predicts the location median of the training data."""

    def __init__(self, column='past_median_energy'):
        self.column = column

    def fit(self, X, y):
        self.fallback_ = LocationMedian().fit(X, y)
        return self

    def predict(self, X):
        own = X[self.column].to_numpy(dtype=float)
        return np.where(np.isnan(own), self.fallback_.predict(X), own)


BASELINES = {
    'global_median': GlobalMedian(),
    'location_median': LocationMedian(),
    'previous_session': UserHistory('last_energy'),
    'user_median': UserHistory('past_median_energy'),
}

# ---------------------------------------------------------------------------- models


def make_preprocessor(scale, columns=None):
    """Fill missing values (median + a 0/1 flag per column with missing values), one-hot encode
    the categories, and optionally standardise. Fitted on the training data only (inside the
    pipeline), so nothing is learned from the validation or test sessions.

    columns: the feature columns the model gets. The default (None) is all 25 features, as in
    Sprint 4. Sub-question 2 uses smaller feature sets; categories that are not in `columns` are
    left out."""
    columns = feature_columns() if columns is None else list(columns)
    numeric = [column for column in columns if column not in CATEGORICAL_FEATURES]
    categories = [column for column in CATEGORICAL_FEATURES if column in columns]
    numeric_steps = [('fill_missing', SimpleImputer(strategy='median', add_indicator=True))]
    if scale:
        numeric_steps.append(('standardise', StandardScaler()))
    return ColumnTransformer([
        ('numeric', Pipeline(numeric_steps), numeric),
        ('categories', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categories),
    ])


def make_model(name, seed=SEED, columns=None, objective=None):
    """A fresh, untrained pipeline: preprocessing + model. n_jobs=1 inside the model, because the
    grid search runs several fits in parallel instead.

    columns:   the feature columns (see make_preprocessor; default: all 25 features).
    objective: only for LightGBM. The default (None) keeps LightGBM's squared-error loss;
               'l1' trains with the absolute error instead (sensitivity analysis, test-set
               protocol, Section 4.1)."""
    if objective is not None and name != 'lightgbm':
        raise ValueError('objective is only used for LightGBM')
    if name == 'ridge':
        model = Ridge()
    elif name == 'random_forest':
        model = RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=1)
    elif name == 'lightgbm':
        from lightgbm import LGBMRegressor          # imported here, so the rest works without LightGBM
        extra = {} if objective is None else {'objective': objective}
        model = LGBMRegressor(random_state=seed, n_jobs=1, verbose=-1, **extra)
    else:
        raise ValueError(f'unknown model: {name}')
    return Pipeline([('prepare', make_preprocessor(scale=(name == 'ridge'), columns=columns)), ('model', model)])


# Grids for Sprint 4. Each grid contains the library's default value (marked) and smaller and
# larger values. In Sprint 3 (one run of 5 outer folds, results/cv_best_params.csv), some chosen
# values lay at the edge of their grid: Random Forest min_samples_leaf = 50 in 2 folds, LightGBM
# 50 trees and 4 leaves in one fold each. Sprint 4 therefore adds min_samples_leaf = 100, 25 trees
# and 2 leaves. It also adds min_child_samples = 5 (below LightGBM's default of 20) and the
# learning rate 0.05 next to LightGBM's default of 0.1.
# Not tuned: the Random Forest keeps 200 trees. More trees do not make a random forest overfit;
# they only make the average over the trees more stable, at a higher computing cost.
# The appendix lists these grids.
PARAM_GRIDS = {
    'ridge': {
        'model__alpha': [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0],  # default 1.0
    },
    'random_forest': {
        'model__max_features': [0.33, 1.0],                         # default 1.0 (all features)
        'model__min_samples_leaf': [1, 5, 20, 50, 100],             # default 1
    },
    'lightgbm': {
        'model__n_estimators': [25, 50, 100, 300],                  # default 100
        'model__num_leaves': [2, 4, 7, 15, 31, 63],                 # default 31
        'model__min_child_samples': [5, 20, 100, 300, 1000],        # default 20
        'model__learning_rate': [0.05, 0.1],                        # default 0.1
    },
}
# The library defaults, for the table of grids in the notebooks.
DEFAULTS = {'alpha': 1.0, 'max_features': 1.0, 'min_samples_leaf': 1, 'n_estimators': 100,
            'num_leaves': 31, 'min_child_samples': 20, 'learning_rate': 0.1}
MODELS = list(PARAM_GRIDS)
