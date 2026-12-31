# Credit card fraud detection

[![tests](https://github.com/alaechoulli7-code/credit-card-fraud-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/alaechoulli7-code/credit-card-fraud-detection/actions/workflows/tests.yml)

**A model learns from one day of card payments. How many of the next day's frauds does it catch, and how much money does that save?**

The data are 284,807 real payments made over two days. Only 492 are frauds (0.17%), so a model that never raises an alert is right 99.83% of the time, and useless. I compare logistic regression, a random forest and gradient boosting on what a fraud team would see instead: alerts to check, frauds caught and money saved.

Trained on the first day, gradient boosting catches **164 of the 211 frauds of the second day with 200 alerts**. Three findings matter more than that score:

1. **A random test split flatters most models.** Gradient boosting reaches an average precision of 0.86 on random splits, against 0.78 on a new day, where its lead over logistic regression disappears. Near-copies of the same fraud, on both sides of a random split, explain less than half of the gap.
2. **Rebalancing the classes always adds alerts, but only sometimes skill.** Class weights take logistic regression from 164 to 4,674 alerts. Its ranking gets better on one test day and worse on the other. Gradient boosting ranks best without any remedy.
3. **Expected loss is a better trigger than probability.** If a check costs 5, alerting when *probability × amount* exceeds 5 saves 65% of the stolen money. The usual threshold of 0.5 saves 53%.

Built with Python, scikit-learn and imbalanced-learn. This repository is a December 2026 rewrite of a personal project I started in November 2026.

## 1. A new day is harder than a random split

![Average precision of the twelve models on random splits and on a new day](figures/splits.png)

*Average precision is the area under the precision-recall curve: 1 is perfect, a random ranking scores about 0.002.*

Random splits give the better score in 20 of the 24 comparisons above, including the 6 without rebalancing. They also change the conclusion: on them, gradient boosting leads the best logistic regression by 0.10. On the second day the lead is 0.00 (95% interval -0.03 to +0.03), and 0.02 when the two days are swapped.

**Why?** Leakage is the obvious suspect. Frauds come in bursts: chains of payments in which each fraud is closer to the next one than any two frauds from different days. A random split cuts these bursts, and 36% of the test frauds then come from a burst that the model has already seen.

To test this explanation, I drew 20 random splits twice: as usual, then with every burst kept on one side. The average precision of boosting falls from 0.85 to 0.83. The fall is 0.02 (95% interval over the draws 0.01 to 0.03), out of a gap of 0.07 with the new day. The lead over logistic regression, both without rebalancing, does not shrink: 0.10, then 0.11. **Near-copies explain less than half of the gap, and none of the lead.** The rest comes with the change of day, and two days are too few to tell a lasting drift from bad luck.

## 2. Rebalancing always adds alerts, but only sometimes skill

![Frauds caught by logistic regression against the number of alerts, for both test days](figures/alerts.png)

*Each dot is the default threshold, a fraud probability of 0.5.*

The usual advice for rare events is to rebalance the training set: give frauds more weight, invent synthetic ones (SMOTE), or drop most legitimate payments (undersampling).

- **More alerts, always.** The dots move to the right. On day 2, class weights raise the recall of the regression from 57% to 89%, but only 4% of its alerts are then frauds, against 73% before.
- **A better ranking, sometimes.** For the same number of alerts, class weights and SMOTE help in the left panel and hurt in the right one. Class weights move average precision from 0.64 to 0.78 on day 2, but from 0.72 to 0.66 when the days are swapped.
- **Undersampling is a lottery.** It keeps 281 of the 144,505 legitimate payments of day 1. Depending on the draw, the regression scores between 0.43 and 0.77 on day 2.

Gradient boosting does better without any of them: in the three tests above and in the cross-validation, no remedy improves its average precision.

## 3. Expected loss is a better trigger than probability

Suppose that checking an alert costs 5 and stops the fraud if there is one. An alert then pays off when the expected loss, *probability × amount*, exceeds 5. Frauds took 26,889 on day 2, in a currency that the dataset does not name:

| Alert when | Alerts | Frauds caught | Stolen money saved |
|---|---|---|---|
| probability > 0.5 | 170 | 148 | 53% |
| probability × amount > cost | 211 | 90 | 65% |
| same rule, regression with class weights | 20,320 | 107 | -288% |
| same rule, that regression corrected | 433 | 93 | 61% |

The cost rule skips 69 frauds that the threshold catches, but they are worth 76 in total. It catches 11 others, worth 3,606. This saves 12 points more of the stolen money (95% interval 3 to 24). More alerts are not the reason: if a check costs 10, the rule raises 137 alerts, fewer than the threshold, and still saves 61% against 50%. It stays ahead for every cost I tried, from 1 to 50.

The rule needs honest probabilities. Those of boosting are close in total: it expects 208 frauds on day 2 for 211 real ones, and 257 for 281 when the days are swapped. Class weights multiply the odds of fraud by about 514, so the same rule raises thousands of useless alerts and loses almost three times the stolen amount. Dividing the odds by the same factor repairs it.

## Method

- **Split by day.** The first day (144,786 payments, 281 frauds) is for training, the second (140,021 payments, 211 frauds) for testing. Random splits have the same sizes. `Time` only serves to split.
- **The test day stays out of every choice.** Scaling and resampling only see the training set. Settings and final model come from cross-validation on the first day, over five blocks of consecutive hours: random folds would cut the bursts, as random splits do.
- **Twelve models, five seeds.** Three classifiers, without rebalancing and with each of the three remedies, are compared at 200 alerts: about as many as there are frauds in a day.
- **Intervals** come from 1,000 bootstrap resamples of the test day. For the 164 frauds caught with 200 alerts, the interval is 153 to 172.

## Run it

```bash
git clone https://github.com/alaechoulli7-code/credit-card-fraud-detection.git
cd credit-card-fraud-detection
python -m venv .venv
source .venv/bin/activate    # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py
```

With Python 3.12 or later, this downloads the data (about 150 MB) and rewrites every number and figure above in about 20 minutes on 4 CPU cores. `python -m pytest` runs the tests in a few seconds, without the data, and checks that this page matches `results/`.

`run_all.py` tells the whole analysis, `src/` holds the functions it calls, and the [notebook](notebooks/fraud_detection.ipynb) explains the reasoning step by step.

## Limits

- **Two days are not many.** Swapping them already changes the ranking of the models. A firm answer would take weeks of data.
- **The second day is no longer a blind test.** No setting was chosen on it, but its results were seen several times during the rewrite.
- **Real labels come late.** Here the model knows every fraud of the first day when the second one starts. A bank often learns of a fraud when the customer complains, so the [handbook](https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_3_GettingStarted/BaselineModeling.html) of the group that published the data leaves a week between training and test.
- **The cost model is simple.** Every check costs the same and always stops the fraud. The rule also lets small frauds through, although a small payment can be the test of a stolen card.
- **The features are anonymous.** `V1` to `V28` are principal components, so no result can be explained in business terms.

## References

- Machine Learning Group, Université Libre de Bruxelles. [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), Kaggle. See [`data/README.md`](data/README.md).
- A. Dal Pozzolo, O. Caelen, R. A. Johnson and G. Bontempi. [Calibrating Probability with Undersampling for Unbalanced Classification](https://doi.org/10.1109/SSCI.2015.33). *IEEE SSCI*, 2015. The correction of section 3.
- C. Elkan. [The Foundations of Cost-Sensitive Learning](https://ijcai.org/proceedings/2001/133). *IJCAI*, 2001. The cost rule of section 3.
- Y.-A. Le Borgne, W. Siblini, B. Lebichot and G. Bontempi. [Reproducible Machine Learning for Credit Card Fraud Detection: Practical Handbook](https://fraud-detection-handbook.github.io/fraud-detection-handbook/). Université Libre de Bruxelles, 2022. The delay mentioned in the limits.
- N. V. Chawla, K. W. Bowyer, L. O. Hall and W. P. Kegelmeyer. [SMOTE: Synthetic Minority Over-sampling Technique](https://doi.org/10.1613/jair.953). *JAIR* 16, 2002.

The code is under the [MIT license](LICENSE).
