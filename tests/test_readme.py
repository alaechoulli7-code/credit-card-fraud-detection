"""The README must say what the results say.

These tests read results/, so they also check a fresh run of run_all.py.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
README = (ROOT / "README.md").read_text(encoding="utf-8")


def test_readme_shows_the_savings_table():
    assert (RESULTS / "savings.md").read_text(encoding="utf-8") in README


def test_final_model_wins_the_cross_validation():
    validation = pd.read_csv(RESULTS / "cross_validation.csv")
    best = validation.loc[validation.average_precision.idxmax()]
    assert (best.classifier, best.remedy) == ("Gradient boosting", "No rebalancing")


def test_no_remedy_improves_boosting():
    means = pd.read_csv(RESULTS / "comparison.csv").query("classifier == 'Gradient boosting'")
    best = means.loc[means.groupby("split").average_precision.idxmax()]
    assert (best.remedy == "No rebalancing").all() and len(best) == 3


def test_readme_quotes_the_results():
    summary = pd.read_csv(RESULTS / "summary.csv", index_col=0)["value"]
    means = pd.read_csv(RESULTS / "comparison.csv", index_col=["classifier", "remedy", "split"])
    means = means.sort_index()
    boosting = means.loc["Gradient boosting", "No rebalancing"]
    plain = means.loc["Logistic regression", "No rebalancing"]
    weighted = means.loc["Logistic regression", "Class weights"]
    regressions = means.loc["Logistic regression"]["average_precision"]
    lead = boosting["average_precision"] - regressions.groupby("split").max()

    new_day, swapped, random = "Day 1 to day 2", "Day 2 to day 1", "Random split"
    runs = pd.read_csv(RESULTS / "runs.csv").set_index(["classifier", "remedy", "split"])
    undersampled = runs.sort_index().loc["Logistic regression", "Undersampling", new_day]
    undersampled = undersampled["average_precision"]
    scores = means["average_precision"].unstack("split")
    flattered = scores[[new_day, swapped]].lt(scores[random], axis=0)  # random splits look better
    flattered_plain = flattered.xs("No rebalancing", level="remedy")
    draws = pd.read_csv(RESULTS / "bursts.csv")
    already_seen = draws.groupby("split")["already_seen"].mean()
    draws = draws.pivot(index="seed", columns=["split", "classifier"], values="average_precision")
    cut, whole = draws["Bursts cut"], draws["Bursts whole"]  # a row per draw, a column per model
    cut_lead, whole_lead = (d["Gradient boosting"] - d["Logistic regression"] for d in (cut, whole))
    fall = cut["Gradient boosting"] - whole["Gradient boosting"]
    fall_low, fall_high = fall.mean() - 2 * fall.sem(), fall.mean() + 2 * fall.sem()
    legitimate = summary.day_1_transactions - summary.day_1_frauds
    savings = pd.read_csv(RESULTS / "savings.csv").set_index(["cost", "rule"])
    usual, by_cost = "probability > 0.5", "probability × amount > cost"
    usual_5, by_cost_5 = savings.loc[(5, usual)], savings.loc[(5, by_cost)]
    usual_10, by_cost_10 = savings.loc[(10, usual)], savings.loc[(10, by_cost)]
    assert by_cost_10.alerts < usual_10.alerts
    quotes = [
        # The data
        f"{summary.transactions:,.0f} real payments",
        f"Only {summary.frauds:.0f} are frauds ({summary.frauds / summary.transactions:.2%})",
        f"right {1 - summary.frauds / summary.transactions:.2%} of the time",
        f"({summary.day_1_transactions:,.0f} payments, {summary.day_1_frauds:.0f} frauds)",
        f"({summary.day_2_transactions:,.0f} payments, {summary.day_2_frauds:.0f} frauds)",
        # Part 1
        f"**{boosting.caught_in_top[new_day]:.0f} of the {summary.day_2_frauds:.0f} frauds",
        f"average precision of {boosting.average_precision[random]:.2f} on random splits, "
        f"against {boosting.average_precision[new_day]:.2f} on a new day",
        f"in {flattered.sum().sum()} of the {flattered.size} comparisons above, "
        f"including the {flattered_plain.sum().sum()} without rebalancing",
        f"leads the best logistic regression by {lead[random]:.2f}",
        f"the lead is {abs(lead[new_day]):.2f} "
        f"(95% interval {summary.lead_low:+.2f} to {summary.lead_high:+.2f}), "
        f"and {lead[swapped]:.2f} when",
        f"{already_seen['Bursts cut']:.0%} of the test frauds then come from a burst",
        f"I drew {len(draws)} random splits twice",
        f"falls from {cut['Gradient boosting'].mean():.2f} "
        f"to {whole['Gradient boosting'].mean():.2f}. The fall is {fall.mean():.2f} "
        f"(95% interval over the draws {fall_low:.2f} to {fall_high:.2f}), out of a gap of "
        f"{cut['Gradient boosting'].mean() - boosting.average_precision[new_day]:.2f} with",
        f"does not shrink: {cut_lead.mean():.2f}, then {whole_lead.mean():.2f}",
        # Part 2
        f"from {plain.alerts[new_day]:,.0f} to {weighted.alerts[new_day]:,.0f} alerts",
        f"from {plain.caught[new_day] / summary.day_2_frauds:.0%} "
        f"to {weighted.caught[new_day] / summary.day_2_frauds:.0%}",
        f"only {weighted.caught[new_day] / weighted.alerts[new_day]:.0%} of its alerts",
        f"against {plain.caught[new_day] / plain.alerts[new_day]:.0%} before",
        f"from {plain.average_precision[new_day]:.2f} to {weighted.average_precision[new_day]:.2f}",
        f"from {plain.average_precision[swapped]:.2f} to {weighted.average_precision[swapped]:.2f}",
        f"keeps {summary.day_1_frauds:.0f} of the {legitimate:,.0f} legitimate",
        f"scores between {undersampled.min():.2f} and {undersampled.max():.2f} on day 2",
        # Part 3
        f"Frauds took {summary.day_2_stolen:,.0f} on day 2",
        f"exceeds 5 saves {by_cost_5.saved:.0%} of the stolen money",
        f"threshold of 0.5 saves {usual_5.saved:.0%}",
        f"skips {summary.skipped_frauds:.0f} frauds that the threshold catches, "
        f"but they are worth {summary.skipped_amount:.0f} in total",
        f"catches {summary.gained_frauds:.0f} others, worth {summary.gained_amount:,.0f}",
        f"saves {100 * (by_cost_5.saved - usual_5.saved):.0f} points more",
        f"(95% interval {100 * summary.gain_low:.0f} to {100 * summary.gain_high:.0f})",
        f"raises {by_cost_10.alerts:.0f} alerts, fewer than the threshold, "
        f"and still saves {by_cost_10.saved:.0%} against {usual_10.saved:.0%}",
        f"expects {summary.expected_frauds:.0f} frauds on day 2 for {summary.day_2_frauds:.0f} "
        f"real ones, and {summary.expected_frauds_swapped:.0f} for {summary.day_1_frauds:.0f} when",
        f"by about {legitimate / summary.day_1_frauds:.0f}",
        # Method
        f"the interval is {summary.caught_low:.0f} to {summary.caught_high:.0f}",
    ]
    assert [quote for quote in quotes if quote not in README] == []


def test_near_copies_explain_less_than_half_of_the_gap():
    draws = pd.read_csv(RESULTS / "bursts.csv").query("classifier == 'Gradient boosting'")
    draws = draws.pivot(index="seed", columns="split", values=["average_precision", "already_seen"])
    assert (draws["already_seen"]["Bursts whole"] == 0).all()  # no burst is cut any more
    cut, whole = (draws["average_precision"][split] for split in ("Bursts cut", "Bursts whole"))
    fall = cut - whole
    low, high = fall.mean() - 2 * fall.sem(), fall.mean() + 2 * fall.sem()  # 95% interval
    means = pd.read_csv(RESULTS / "comparison.csv").query("classifier == 'Gradient boosting'")
    boosting = means[means.remedy == "No rebalancing"].set_index("split")["average_precision"]
    assert low > 0  # they do explain a part of it
    for new_day in boosting["Day 1 to day 2"], boosting["Day 2 to day 1"]:
        assert high < (cut.mean() - new_day) / 2


def test_cost_rule_beats_the_threshold_for_every_cost():
    saved = pd.read_csv(RESULTS / "savings.csv").set_index(["rule", "cost"])["saved"]
    assert (saved["probability × amount > cost"] > saved["probability > 0.5"]).all()
