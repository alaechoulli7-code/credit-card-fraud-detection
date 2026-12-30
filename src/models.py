"""The models: three classifiers, each with four ways to treat the class imbalance."""

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

CLASSIFIERS = {
    "Logistic regression": LogisticRegression(max_iter=1000),
    # Each tree draws 10% of the rows, which makes the forest several times faster to train.
    "Random forest": RandomForestClassifier(n_estimators=300, max_samples=0.1, n_jobs=-1),
    # With so few frauds, boosting diverges unless its leaves are penalised (L2).
    "Gradient boosting": HistGradientBoostingClassifier(l2_regularization=10, early_stopping=False),
}

PLAIN = "No rebalancing"
REMEDIES = [PLAIN, "Class weights", "Undersampling", "SMOTE"]


def build_model(classifier, remedy, seed):
    """Chain scaling, resampling and classification.

    The pipeline of imbalanced-learn resamples only while it is fitted, so the
    transactions to score are never resampled. Scaling comes first because SMOTE
    looks for nearest neighbours: Amount would otherwise dominate the distances.
    """
    model = clone(CLASSIFIERS[classifier]).set_params(random_state=seed)
    sampler = "passthrough"
    if remedy == "Class weights":
        model.set_params(class_weight="balanced")
    elif remedy == "Undersampling":
        sampler = RandomUnderSampler(random_state=seed)
    elif remedy == "SMOTE":
        sampler = SMOTE(random_state=seed)
    return Pipeline([("scaler", StandardScaler()), ("sampler", sampler), ("classifier", model)])


def fraud_scores(model, X):
    """Score that ranks the transactions, from the least to the most suspicious.

    It is the log-odds of fraud when the model gives them. After resampling, many
    probabilities of the logistic regression round to exactly 1.0 and would be tied.
    """
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict_proba(X)[:, 1]
