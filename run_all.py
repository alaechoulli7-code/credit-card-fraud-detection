"""Reproduce every number and figure of the README: python run_all.py"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import KFold, cross_val_score

from data.download import CSV_PATH, download
from src.data import (
    features_and_labels,
    load_transactions,
    near_copies,
    shuffle_days,
    split_by_day,
)
from src.evaluate import frauds_in_top, interval_95, share_saved, undo_rebalancing
from src.models import CLASSIFIERS, PLAIN, REMEDIES, build_model, fraud_scores
from src.plots import plot_alerts, plot_splits

ROOT = Path(__file__).resolve().parent
RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
SEEDS = range(5)
N_ALERTS = 200  # what the fraud team can check in a day
COSTS = [1, 2, 5, 10, 20, 50]  # cost of checking one alert, in the unit of Amount
README_COST = 5  # the cost used in the README


def train(transactions, classifier, remedy, seed=0):
    X, y = features_and_labels(transactions)
    return build_model(classifier, remedy, seed).fit(X, y)


def cross_validate(day_1):
    """Average precision of every candidate, by 5-fold cross-validation on the first day.

    The settings and the final model are chosen here, without looking at the second day.
    Each fold is a block of consecutive hours: random folds would cut the bursts of
    near-identical frauds, as random splits do.
    """
    candidates = {(c, r): build_model(c, r, seed=0) for c in CLASSIFIERS for r in REMEDIES}
    for penalty in [0, 1, 100]:  # besides the penalty of 10 set in src/models.py
        model = build_model("Gradient boosting", PLAIN, seed=0)
        model.set_params(classifier__l2_regularization=penalty)
        candidates["Gradient boosting", f"{PLAIN}, L2 penalty of {penalty}"] = model
    X, y = features_and_labels(day_1)
    folds = KFold(n_splits=5)  # consecutive rows, and the file is sorted by time
    rows = []
    for (classifier, remedy), model in candidates.items():
        print(f"Cross-validating: {classifier}, {remedy}", flush=True)
        scores = cross_val_score(model, X, y, cv=folds, scoring="average_precision")
        rows.append((classifier, remedy, scores.mean(), scores.std(ddof=1)))
    return pd.DataFrame(rows, columns=["classifier", "remedy", "average_precision", "sd"])


def evaluate(model, transactions):
    """Measure what a trained model finds among transactions it has never seen."""
    X, y = features_and_labels(transactions)
    scores = fraud_scores(model, X)
    alerts = model.predict(X) == 1  # default threshold: a probability above 0.5
    return {
        "average_precision": average_precision_score(y, scores),
        "caught_in_top": frauds_in_top(y, scores, N_ALERTS),
        "alerts": alerts.sum(),
        "caught": y[alerts].sum(),
    }


def compare_models(transactions):
    """Test the 12 models on a new day, on the days swapped and on random splits."""
    day_1, day_2 = split_by_day(transactions)
    rows = []
    for seed in SEEDS:
        splits = {
            "Day 1 to day 2": (day_1, day_2),
            "Day 2 to day 1": (day_2, day_1),
            "Random split": split_by_day(shuffle_days(transactions, seed)),
        }
        for split, (train_set, test_set) in splits.items():
            print(f"Comparing the models, seed {seed}: {split}", flush=True)
            for classifier in CLASSIFIERS:
                for remedy in REMEDIES:
                    model = train(train_set, classifier, remedy, seed)
                    row = {"split": split, "classifier": classifier, "remedy": remedy, "seed": seed}
                    rows.append(row | evaluate(model, test_set))
    return pd.DataFrame(rows)


def catch_near_copies(transactions):
    """Does boosting catch the near-copies of random splits more often than the other frauds?"""
    rows = []
    for seed in SEEDS:
        train_set, test_set = split_by_day(shuffle_days(transactions, seed))
        copies = near_copies(train_set, test_set, transactions)
        X, y = features_and_labels(test_set)
        scores = fraud_scores(train(train_set, "Gradient boosting", PLAIN), X)
        caught = scores[y == 1] >= np.sort(scores)[-N_ALERTS]
        rows.append((copies.mean(), caught[copies].mean(), caught[~copies].mean()))
    return np.mean(rows, axis=0)


def score_regressions(train_set, test_set):
    """Labels of the test set, and the scores that three logistic regressions give to it."""
    X, y = features_and_labels(test_set)
    scores = {
        remedy: fraud_scores(train(train_set, "Logistic regression", remedy), X)
        for remedy in [PLAIN, "Class weights", "SMOTE"]
    }
    return y, scores


def measure_savings(day_1, day_2):
    """Share of the stolen money that four alert rules save on the second day."""
    X, y = features_and_labels(day_2)
    amounts = X["Amount"].to_numpy()
    p_boosting = train(day_1, "Gradient boosting", PLAIN).predict_proba(X)[:, 1]
    p_weighted = train(day_1, "Logistic regression", "Class weights").predict_proba(X)[:, 1]
    # With class weights, one fraud of day 1 counts as much as `ratio` legitimate transactions.
    ratio = (day_1["Class"] == 0).sum() / (day_1["Class"] == 1).sum()
    p_corrected = undo_rebalancing(p_weighted, ratio)
    rows = []
    for cost in COSTS:
        rules = {
            "probability > 0.5": p_boosting > 0.5,
            "probability × amount > cost": p_boosting * amounts > cost,
            "same rule, regression with class weights": p_weighted * amounts > cost,
            "same rule, that regression corrected": p_corrected * amounts > cost,
        }
        for rule, alerts in rules.items():
            saved = share_saved(y, amounts, alerts, cost)
            rows.append((cost, rule, alerts.sum(), y[alerts].sum(), saved))
    return pd.DataFrame(rows, columns=["cost", "rule", "alerts", "caught", "saved"])


def savings_table(savings):
    """README table: the four alert rules when a check costs README_COST."""
    lines = ["| Alert when | Alerts | Frauds caught | Stolen money saved |", "|---|---|---|---|"]
    for row in savings[savings.cost == README_COST].itertuples():
        lines.append(f"| {row.rule} | {row.alerts:,} | {row.caught} | {row.saved:.0%} |")
    return "\n".join(lines) + "\n"


def summarize(transactions):
    """Other numbers of the README: sizes, near-copies, 95% intervals and calibration."""
    day_1, day_2 = split_by_day(transactions)
    X, y = features_and_labels(day_2)
    amounts = X["Amount"].to_numpy()
    boosting = train(day_1, "Gradient boosting", PLAIN)
    regression = train(day_1, "Logistic regression", "Class weights")  # the best one on day 2
    a, b = fraud_scores(boosting, X), fraud_scores(regression, X)
    p = boosting.predict_proba(X)[:, 1]
    swapped = train(day_2, "Gradient boosting", PLAIN)
    p_swapped = swapped.predict_proba(features_and_labels(day_1)[0])[:, 1]
    by_probability, by_cost = p > 0.5, p * amounts > README_COST
    skipped = (y == 1) & by_probability & ~by_cost  # frauds that only the threshold catches
    gained = (y == 1) & by_cost & ~by_probability  # frauds that only the cost rule catches

    def lead(i):  # of boosting over the regression, on the rows i of the test day
        return average_precision_score(y[i], a[i]) - average_precision_score(y[i], b[i])

    def gain(i):  # of the cost rule over the threshold
        return share_saved(y[i], amounts[i], by_cost[i], README_COST) - share_saved(
            y[i], amounts[i], by_probability[i], README_COST
        )

    caught_low, caught_high = interval_95(lambda i: frauds_in_top(y[i], a[i], N_ALERTS), y)
    lead_low, lead_high = interval_95(lead, y)
    gain_low, gain_high = interval_95(gain, y)
    share_of_copies, copies_caught, others_caught = catch_near_copies(transactions)
    return {
        "transactions": len(transactions),
        "frauds": transactions["Class"].sum(),
        "day_1_transactions": len(day_1),
        "day_1_frauds": day_1["Class"].sum(),
        "day_2_transactions": len(day_2),
        "day_2_frauds": y.sum(),
        "day_2_stolen": amounts[y == 1].sum(),
        "near_copies": share_of_copies,
        "near_copies_caught": copies_caught,
        "other_frauds_caught": others_caught,
        "caught_low": caught_low,
        "caught_high": caught_high,
        "lead_low": lead_low,
        "lead_high": lead_high,
        "skipped_frauds": skipped.sum(),
        "skipped_amount": amounts[skipped].sum(),
        "gained_frauds": gained.sum(),
        "gained_amount": amounts[gained].sum(),
        "gain_low": gain_low,
        "gain_high": gain_high,
        "expected_frauds": p.sum(),
        "expected_frauds_swapped": p_swapped.sum(),
    }


def main():
    download()
    transactions = load_transactions(CSV_PATH)
    day_1, day_2 = split_by_day(transactions)
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)

    # The settings and the final model, chosen on the first day only
    cross_validate(day_1).round(4).to_csv(RESULTS / "cross_validation.csv", index=False)

    # README, part 1: a new day against random splits
    runs = compare_models(transactions)
    runs.round(4).to_csv(RESULTS / "runs.csv", index=False)
    means = runs.drop(columns="seed").groupby(["split", "classifier", "remedy"], sort=False).mean()
    means.round(4).to_csv(RESULTS / "comparison.csv")
    plot_splits(runs, FIGURES / "splits.png")

    # README, part 2: what rebalancing changes
    tests = {
        "Learn on day 1, test on day 2": score_regressions(day_1, day_2),
        "Learn on day 2, test on day 1": score_regressions(day_2, day_1),
    }
    plot_alerts(tests, FIGURES / "alerts.png")

    # README, part 3: what the alerts are worth
    savings = measure_savings(day_1, day_2)
    savings.round(4).to_csv(RESULTS / "savings.csv", index=False)
    table = savings_table(savings)
    (RESULTS / "savings.md").write_text(table, encoding="utf-8")
    print(table)

    print("Computing the last numbers", flush=True)
    summary = pd.Series(summarize(transactions))
    summary.to_csv(RESULTS / "summary.csv", header=["value"], float_format="%.6g")


if __name__ == "__main__":
    main()
