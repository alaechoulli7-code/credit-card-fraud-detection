"""Fast tests on small synthetic data: they do not need the real dataset."""

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from src.data import (
    ONE_DAY,
    features_and_labels,
    find_bursts,
    share_already_seen,
    shuffle_days,
    split_by_day,
)
from src.evaluate import frauds_in_top, interval_95, share_saved, undo_rebalancing
from src.models import CLASSIFIERS, REMEDIES, build_model, fraud_scores


@pytest.fixture
def transactions():
    """Two days of 1,000 transactions each, about 5% of them frauds."""
    X, y = make_classification(n_samples=2000, weights=[0.95], random_state=0)
    time = np.linspace(0, 2 * ONE_DAY, len(y), endpoint=False)
    return pd.DataFrame(X).add_prefix("V").assign(Time=time, Class=y)


def test_split_by_day_never_trains_on_the_future(transactions):
    day_1, day_2 = split_by_day(transactions)
    assert len(day_1) == len(day_2) == 1000
    assert day_1["Time"].max() < ONE_DAY <= day_2["Time"].min()


def test_shuffling_the_days_only_changes_which_rows_fall_on_each_side(transactions):
    day_1, day_2 = split_by_day(transactions)
    random_1, random_2 = split_by_day(shuffle_days(transactions, seed=0))
    # As many transactions and frauds on each side, but not the same ones.
    assert len(random_1) == len(day_1)
    assert random_1["Class"].sum() == day_1["Class"].sum()
    assert set(random_1.index) != set(day_1.index)
    # No transaction is lost, repeated or modified.
    together = pd.concat([random_1, random_2]).sort_index()
    pd.testing.assert_frame_equal(together.drop(columns="Time"), transactions.drop(columns="Time"))


def test_time_is_not_a_feature(transactions):
    X, y = features_and_labels(transactions)
    assert not {"Time", "Class"} & set(X.columns)
    assert y.sum() == transactions["Class"].sum()


def test_bursts_are_chains_of_near_copies():
    # Frauds at 0, 2 and 4 on day 1, at 7 and 50 on day 2, and one legitimate row at 2.
    # The two days are 3 apart at the closest, so 0 and 4 only belong together through 2.
    transactions = pd.DataFrame(
        {
            "Time": [0, 0, 0, 0, ONE_DAY, ONE_DAY],
            "V1": [0.0, 2.0, 2.0, 4.0, 7.0, 50.0],
            "Class": [1, 0, 1, 1, 1, 1],
        }
    )
    bursts = find_bursts(transactions)
    assert bursts.index.tolist() == [0, 2, 3, 4, 5]  # the legitimate row is left out
    assert bursts.tolist() == [0, 0, 0, 1, 2]


def test_a_burst_kept_whole_stays_on_one_side(transactions):
    frauds = transactions.index[transactions["Class"] == 1]
    bursts = pd.Series(np.arange(len(frauds)) // 4, index=frauds)  # four frauds in each
    cut = split_by_day(shuffle_days(transactions, seed=0))
    whole = split_by_day(shuffle_days(transactions, seed=0, bursts=bursts))
    assert share_already_seen(bursts, *cut) > 0.5
    assert share_already_seen(bursts, *whole) == 0


def test_share_already_seen_by_hand():
    bursts = pd.Series([0, 0, 1], index=[10, 11, 12])
    train, test = pd.DataFrame(index=[10, 20]), pd.DataFrame(index=[11, 12, 21])
    # Two frauds are tested, 11 and 12. The training set has 10, of the same burst as 11.
    assert share_already_seen(bursts, train, test) == 0.5


@pytest.mark.parametrize("remedy", ["Undersampling", "SMOTE"])
def test_resampling_balances_the_training_set_only(transactions, remedy):
    day_1, day_2 = split_by_day(transactions)
    X_train, y_train = features_and_labels(day_1)
    X_test, _ = features_and_labels(day_2)
    model = build_model("Logistic regression", remedy, seed=0).fit(X_train, y_train)
    _, y_resampled = model.named_steps["sampler"].fit_resample(X_train, y_train)
    assert y_resampled.mean() == 0.5
    # One score per real transaction to test: nothing was added or removed.
    assert len(fraud_scores(model, X_test)) == len(X_test)


@pytest.mark.parametrize("classifier", CLASSIFIERS)
def test_same_seed_same_scores(transactions, classifier):
    X, y = features_and_labels(transactions)
    first, second = (
        fraud_scores(build_model(classifier, "SMOTE", seed=0).fit(X, y), X) for _ in range(2)
    )
    np.testing.assert_allclose(first, second)


@pytest.mark.parametrize("remedy", REMEDIES)
def test_scores_rank_frauds_first(transactions, remedy):
    X, y = features_and_labels(transactions)
    scores = fraud_scores(build_model("Logistic regression", remedy, seed=0).fit(X, y), X)
    assert scores[y == 1].mean() > scores[y == 0].mean()


def test_frauds_in_top_counts_the_highest_scores():
    y = np.array([1, 0, 1, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.1])
    assert [frauds_in_top(y, scores, n) for n in (1, 2, 3)] == [1, 1, 2]


def test_frauds_in_top_averages_over_ties():
    y = np.array([1, 0, 0, 0, 1])
    scores = np.array([0.9, 0.5, 0.5, 0.5, 0.5])
    # One alert goes to the first row. The other picks one of the four tied rows,
    # one of which is a fraud.
    assert frauds_in_top(y, scores, 2) == 1.25


def test_share_saved_by_hand():
    y = np.array([1, 1, 0, 0])
    amounts = np.array([80.0, 20.0, 50.0, 50.0])
    alerts = np.array([True, False, True, False])
    # 80 saved out of 100 stolen, minus two checks at 5 each.
    assert share_saved(y, amounts, alerts, cost=5) == pytest.approx(0.70)


def test_undo_rebalancing_divides_the_odds():
    # Odds of 1 to 1, divided by 9, are odds of 1 to 9: a probability of 0.1.
    assert undo_rebalancing(0.5, ratio=9) == pytest.approx(0.1)
    assert undo_rebalancing(0.3, ratio=1) == pytest.approx(0.3)


def test_undoing_class_weights_restores_the_share_of_fraud(transactions):
    X, y = features_and_labels(transactions)
    model = build_model("Logistic regression", "Class weights", seed=0).fit(X, y)
    inflated = model.predict_proba(X)[:, 1]
    corrected = undo_rebalancing(inflated, ratio=(y == 0).sum() / (y == 1).sum())
    assert inflated.mean() > 2 * y.mean()
    assert corrected.mean() == pytest.approx(y.mean(), rel=0.1)


def test_interval_contains_the_measured_value():
    y = np.array([0] * 90 + [1] * 10)
    values = np.arange(100.0)
    low, high = interval_95(lambda rows: values[rows].mean(), y, n_rounds=200)
    assert low < values.mean() < high
