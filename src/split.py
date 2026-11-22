"""Split the sessions into a development set and two test sets (Sub-question 1).

- New-user test set: 20% of the users, drawn at random within each location (stratified by
  location), with all their sessions. The models never see these users during training.
- Returning-user test set: for every other user, the last 20% of their sessions in time.
- Development set: all other sessions. All modelling choices (tuning, model selection,
  feature sets) are made on this set only, with cross-validation grouped by user.

The test sets are used only once, after the freeze, in notebooks 08 and 09, for the baselines and
the models fixed in advance in the test-set protocol.

Features of test sessions may use the user's earlier sessions, also those in the development
set: at the moment of plug-in these are past information.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

SEED = 42
TEST_SHARE = 0.2
N_OUTER_FOLDS = 5

DEVELOPMENT = 'development'
TEST_RETURNING = 'test_returning'
TEST_NEW = 'test_new'
SETS = [DEVELOPMENT, TEST_RETURNING, TEST_NEW]


def pick_new_users(sessions, share=TEST_SHARE, seed=SEED):
    """Draw `share` of the users at random, stratified by location. Returns a sorted list of user IDs.

    Stratified means that every location gives about the same share of its users, so that small
    locations are also represented in the new-user test set.
    """
    location_of_user = sessions.groupby('user_id')['location'].first().sort_index()
    _, new_users = train_test_split(location_of_user.index.to_numpy(), test_size=share,
                                    stratify=location_of_user.to_numpy(), random_state=seed)
    return sorted(new_users)


def is_last_share_of_user(sessions, share=TEST_SHARE):
    """True for the last `share` of each user's sessions, ordered by plug-in time.

    A user with n sessions keeps the first floor((1 - share) * n) sessions; the rest is True.
    With share = 0.2 and n = 10, the last 2 sessions are True; with n = 77, the last 16.
    """
    ordered = sessions.sort_values(['user_id', 'plugin_utc', 'session_id'])
    position = ordered.groupby('user_id').cumcount()                  # 0 = the user's first session
    n_sessions = ordered.groupby('user_id')['session_id'].transform('size')
    n_keep = np.floor(n_sessions * (1 - share) + 1e-9)                # 1e-9: avoid 11.999... -> 11
    return (position >= n_keep).reindex(sessions.index)


def make_split(sessions, share=TEST_SHARE, seed=SEED):
    """One row per session, with the set it belongs to (column 'set')."""
    new_users = pick_new_users(sessions, share, seed)
    is_new = sessions['user_id'].isin(new_users)
    is_last = is_last_share_of_user(sessions[~is_new], share)

    split = sessions[['session_id', 'user_id', 'location', 'plugin_time', 'plugin_utc']].copy()
    split['set'] = DEVELOPMENT
    split.loc[is_new, 'set'] = TEST_NEW
    split.loc[is_last.index[is_last], 'set'] = TEST_RETURNING
    return split


def group_folds(user_ids, locations, n_splits, seed=SEED):
    """Fold number (0, 1, ...) for every session: grouped by user, stratified by location.

    - Grouped by user: all sessions of a user are in the same fold, so a model is never
      validated on a user whose other sessions it was trained on.
    - Stratified by location: the location is passed to StratifiedGroupKFold as the label to
      stratify on, so each fold has about the same mix of locations.

    The users are put in a random order (fixed seed) before StratifiedGroupKFold, which is used
    without its own shuffling. Reason: before scikit-learn 1.8, StratifiedGroupKFold(shuffle=True)
    lost the stratification (a bug, fixed in 1.8.0 by pull request #32540). Putting the groups in
    a random order ourselves has the same effect as the corrected shuffle, and gives the same
    folds in every version.

    user_ids and locations are Series with the same index; the result has that index too.
    """
    users = np.sort(user_ids.unique())
    random_order = pd.Series(np.random.RandomState(seed).permutation(len(users)), index=users)
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=False)
    fold = np.full(len(user_ids), -1)
    for k, (_, in_fold) in enumerate(cv.split(user_ids, y=locations, groups=user_ids.map(random_order))):
        fold[in_fold] = k
    return pd.Series(fold, index=user_ids.index)


def assign_outer_folds(split, n_splits=N_OUTER_FOLDS, seed=SEED):
    """Give every development session one of `n_splits` outer cross-validation folds (0, 1, ...),
    grouped by user and stratified by location (see group_folds). Test sessions get no fold."""
    dev = split[split['set'] == DEVELOPMENT]
    fold = pd.Series(pd.NA, index=split.index, dtype='Int64')
    fold.loc[dev.index] = group_folds(dev['user_id'], dev['location'], n_splits, seed)
    return fold
