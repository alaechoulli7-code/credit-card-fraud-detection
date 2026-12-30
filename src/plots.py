"""The two figures of the README."""

import matplotlib
import numpy as np

matplotlib.use("Agg")  # write files without opening a window
import matplotlib.pyplot as plt

from src.models import CLASSIFIERS, REMEDIES

BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
INK, GREY, LIGHT_GREY = "#191919", "#666666", "#c4c4c4"

# Start from Matplotlib's own defaults and font, so the figures look the same everywhere.
matplotlib.rcdefaults()
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": LIGHT_GREY,
        "axes.labelcolor": GREY,
        "axes.titlecolor": INK,
        "axes.axisbelow": True,
        "grid.color": "#eeeeee",
        "xtick.color": GREY,
        "ytick.color": GREY,
        "legend.frameon": False,
    }
)


def plot_splits(runs, path):
    """Average precision of the 12 models, on random splits and on a new day."""
    fig, axes = plt.subplots(1, len(CLASSIFIERS), figsize=(10, 3.4), sharex=True, sharey=True)
    for ax, classifier in zip(axes, CLASSIFIERS):
        for row, remedy in enumerate(REMEDIES):
            model = runs[(runs.classifier == classifier) & (runs.remedy == remedy)]
            scores = model.groupby("split")["average_precision"].agg(["mean", "min", "max"])
            low, high = scores.loc["Random split", ["min", "max"]]
            ax.hlines(row, low, high, color=LIGHT_GREY, lw=9, label="Random split, 5 draws")
            day_2, day_1 = scores.loc[["Day 1 to day 2", "Day 2 to day 1"], "mean"]
            ax.plot(day_2, row, "o", color=BLUE, ms=9, label="Learn on day 1, test on day 2")
            style = {"color": BLUE, "mfc": "white", "mew": 2, "ms": 8}  # a hollow dot
            ax.plot(day_1, row, "o", **style, label="Learn on day 2, test on day 1")
        ax.set_title(classifier, fontsize=11)
        ax.set_yticks(range(len(REMEDIES)), REMEDIES)
        ax.tick_params(length=0)
        ax.grid(axis="x")
    axes[0].set_ylim(len(REMEDIES) - 0.5, -0.5)  # first remedy at the top
    axes[1].set_xlabel("Average precision")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[:3], labels[:3], loc="lower center", ncols=3)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_alerts(tests, path):
    """Frauds caught by the logistic regression against the number of alerts.

    `tests` maps the title of each panel to the labels of the test day and to the
    scores (log-odds) that each remedy gives to its transactions.
    """
    colors = {"No rebalancing": INK, "Class weights": ORANGE, "SMOTE": GREEN}
    ticks = [50, 100, 200, 500, 1000, 2000, 5000]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, (title, (y, scores)) in zip(axes, tests.items()):
        for remedy, color in colors.items():
            highest_first = np.argsort(-scores[remedy])
            caught = 100 * y[highest_first].cumsum() / y.sum()  # after each new alert
            ax.plot(range(1, len(y) + 1), caught, color=color, lw=2, label=remedy)
            # The dot is the default threshold: a probability of 0.5, so log-odds of 0.
            alerts = (scores[remedy] > 0).sum()
            ax.plot(alerts, caught[alerts - 1], "o", color=color, ms=9, mec="white", mew=1.5)
        ax.set(title=title, xscale="log", xlim=(50, 7000), ylim=(0, 100))
        ax.set_xlabel("Alerts to check during the test day")
        ax.set_xticks(ticks, [f"{tick:,}" for tick in ticks])
        ax.minorticks_off()
        ax.grid()
    axes[0].set_ylabel("Frauds caught, %")
    axes[0].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
