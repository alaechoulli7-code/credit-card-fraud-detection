# Data

`creditcard.csv` (about 150 MB) is not in this repository. `run_all.py` downloads it when needed. To fetch it on its own, run this from the root of the repository:

```bash
python data/download.py
```

The script checks the SHA-256 checksum of the file, so every run starts from the same data.

**Source.** [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) on Kaggle, collected by Worldline and the Machine Learning Group of Université Libre de Bruxelles (ULB). The script downloads the copy that TensorFlow hosts for its [tutorial on imbalanced data](https://www.tensorflow.org/tutorials/structured_data/imbalanced_data), because Kaggle requires an account. The dataset keeps its own terms of use, stated on its Kaggle page.

**Content.** One row per transaction, over two days.

| Column | Meaning |
|---|---|
| `Time` | seconds since the first transaction of the file; only used to separate the two days |
| `V1` to `V28` | principal components of the original features, which are confidential |
| `Amount` | amount of the transaction, in a currency that the source does not name |
| `Class` | 1 for a fraud, 0 for a legitimate transaction |
