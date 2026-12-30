"""What a fraud team sees: alerts to check, frauds caught and money saved."""

import numpy as np


def frauds_in_top(y_true, scores, n_alerts):
    """Number of frauds caught when the `n_alerts` highest scores raise an alert.

    Transactions tied at the cut are equally likely to be checked. The result is
    then an average, not always a whole number.
    """
    cut = np.sort(scores)[-n_alerts]
    above, tied = scores > cut, scores == cut
    return y_true[above].sum() + (n_alerts - above.sum()) * y_true[tied].mean()


def share_saved(y_true, amounts, alerts, cost):
    """Share of the stolen money that the alerts save, once the checks are paid.

    An alert on a fraud saves its amount, and every alert costs one check.
    """
    fraud = y_true == 1
    saved = amounts[alerts & fraud].sum() - cost * alerts.sum()
    return saved / amounts[fraud].sum()


def undo_rebalancing(probabilities, ratio):
    """Bring the probabilities back to the real share of fraud.

    When each fraud weighs as much as `ratio` legitimate transactions, the model
    overestimates the odds of fraud by about that factor. This divides them by it.
    """
    return probabilities / (probabilities + (1 - probabilities) * ratio)


def interval_95(statistic, y_true, n_rounds=1000):
    """95% bootstrap interval of `statistic`, a function of the rows of the test set.

    Each round draws the test set again with replacement. Frauds and legitimate
    transactions are drawn separately, so their numbers do not change.
    """
    rng = np.random.default_rng(0)
    frauds, legitimate = np.flatnonzero(y_true == 1), np.flatnonzero(y_true == 0)
    values = [
        statistic(
            np.concatenate(
                [rng.choice(frauds, len(frauds)), rng.choice(legitimate, len(legitimate))]
            )
        )
        for _ in range(n_rounds)
    ]
    return np.percentile(values, [2.5, 97.5])
