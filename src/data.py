"""Load the transactions and split them by day."""

import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

TARGET = "Class"  # 1 = fraud, 0 = legitimate
ONE_DAY = 24 * 60 * 60  # the column Time is in seconds


def load_transactions(path):
    return pd.read_csv(path)


def split_by_day(transactions):
    """Return the transactions of the first day, then those of the second."""
    first_day = transactions["Time"] < ONE_DAY
    return transactions[first_day], transactions[~first_day]


def shuffle_days(transactions, seed):
    """Exchange the times at random, among frauds and among legitimate transactions.

    Splitting the result by day is then a random split: each side has as many
    transactions and frauds as the real day, but both mix moments of the two days.
    """
    times = transactions.groupby(TARGET)["Time"].transform(
        lambda group: group.sample(frac=1, random_state=seed).to_numpy()
    )
    return transactions.assign(Time=times)


def features_and_labels(transactions):
    """Separate the features from the label.

    Time is not a feature: it counts the seconds since the start of the file, so
    the second day only has values that a model trained on the first has never seen.
    """
    X = transactions.drop(columns=["Time", TARGET])
    y = transactions[TARGET].to_numpy()
    return X, y


def distance_to_known_frauds(train, test):
    """Distance from each fraud of the test set to the closest fraud of the training set."""
    X_train, y_train = features_and_labels(train)
    X_test, y_test = features_and_labels(test)
    scaler = StandardScaler().fit(X_train)  # so that every feature weighs the same
    known_frauds = scaler.transform(X_train[y_train == 1])
    new_frauds = scaler.transform(X_test[y_test == 1])
    distances, _ = NearestNeighbors(n_neighbors=1).fit(known_frauds).kneighbors(new_frauds)
    return distances.ravel()


def near_copies(train, test, transactions):
    """Tell which frauds of the test set nearly repeat a fraud of the training set.

    A near-copy is closer to a training fraud than any fraud of day 2 is to one of day 1.
    """
    limit = distance_to_known_frauds(*split_by_day(transactions)).min()
    return distance_to_known_frauds(train, test) < limit
