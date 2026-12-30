"""Download creditcard.csv (about 150 MB) and check that it is intact.

The file is the copy of the Kaggle dataset mlg-ulb/creditcardfraud that
TensorFlow hosts for its tutorials. Unlike Kaggle, it needs no account.
"""

import hashlib
import urllib.request
from pathlib import Path

URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"
CSV_PATH = Path(__file__).resolve().parent / "creditcard.csv"


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while block := file.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def download(path=CSV_PATH):
    """Download the dataset to `path`, unless a valid copy is already there."""
    if path.exists() and sha256_of(path) == SHA256:
        print(f"{path.name} is already there and valid.")
        return
    print(f"Downloading {path.name} (about 150 MB)...")
    # Download under a temporary name, so an interrupted download never looks complete.
    partial = path.with_suffix(".part")
    urllib.request.urlretrieve(URL, partial)
    if sha256_of(partial) != SHA256:
        partial.unlink()
        raise RuntimeError("The downloaded file does not have the expected checksum.")
    partial.replace(path)
    print(f"Saved to {path}")


if __name__ == "__main__":
    download()
