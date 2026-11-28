# Data

## Real data (default)
1. Download **"Credit Card Transactions Fraud Detection Dataset"** (by kartik2112) from Kaggle:
   https://www.kaggle.com/datasets/kartik2112/fraud-detection
2. Unzip and put `fraudTrain.csv` and `fraudTest.csv` in `data/raw/`.
3. `python -m fraud.train` (the config already has `data.source: kaggle`)

Both files are concatenated and re-split **by time**, so the pipeline's own
train / validation / test split is used. ~1.85M rows; training takes about 5 minutes on a laptop.

## Synthetic fallback (nothing to download)
`python -m fraud.train --data-source synthetic` generates ~200k realistic card
transactions with injected fraud bursts into `data/raw/synthetic_transactions.csv`.
Tune size and fraud rate in `configs/config.yaml` → `synthetic`. CI uses this.

Raw data is git-ignored: never commit datasets to GitHub (files > 100 MB are rejected anyway).
