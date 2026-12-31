"""Load the transactions and split them by day."""

import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler

TARGET = "Class"  # 1 = fraud, 0 = legitimate
ONE_DAY = 24 * 60 * 60  # the column Time is in seconds


def load_transactions(path):
    return pd.read_csv(path)


def split_by_day(transactions):
    """Return the transactions of the first day, then those of the second."""
    first_day = transactions["Time"] < ONE_DAY
    return transactions[first_day], transactions[~first_day]


def shuffle_days(transactions, seed, bursts=None):
    """Exchange the times at random, among frauds and among legitimate transactions.

    Splitting the result by day is then a random split: each side has as many
    transactions and frauds as the real day, but both mix moments of the two days.
    With `bursts`, each fraud takes the new time of the first fraud of its burst: the
    whole burst falls on the same side, and the number of frauds per side then varies.
    """
    times = transactions.groupby(TARGET)["Time"].transform(
        lambda group: group.sample(frac=1, random_state=seed).to_numpy()
    )
    if bursts is not None:
        times[bursts.index] = times[bursts.index].groupby(bursts).transform("first")
    return transactions.assign(Time=times)


def features_and_labels(transactions):
    """Separate the features from the label.

    Time is not a feature: it counts the seconds since the start of the file, so
    the second day only has values that a model trained on the first has never seen.
    """
    X = transactions.drop(columns=["Time", TARGET])
    y = transactions[TARGET].to_numpy()
    return X, y


def find_bursts(transactions):
    """Give the same number to all the frauds of a burst.

    Two frauds are near-copies when they are closer than any fraud of day 1 is to one
    of day 2. A burst is a chain of near-copies, or a single fraud that has none.
    """
    X, y = features_and_labels(transactions)
    frauds = transactions.index[y == 1]
    points = StandardScaler().fit_transform(X)[y == 1]  # every feature weighs the same
    first_day = (transactions["Time"][frauds] < ONE_DAY).to_numpy()
    distances = cdist(points, points)
    limit = distances[first_day][:, ~first_day].min()
    _, numbers = connected_components(distances < limit)
    return pd.Series(numbers, index=frauds)


def share_already_seen(bursts, train, test):
    """Share of the test frauds whose burst has other frauds in the training set."""
    learned, tested = (bursts[bursts.index.isin(side.index)] for side in (train, test))
    return tested.isin(learned).mean()
