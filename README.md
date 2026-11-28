# 💳 Fraud Detection: End-to-End ML System with MLOps

Real-time credit card fraud detection, from raw transactions to a monitored production API.

**Highlights**
- **Leakage-safe behavioural features**: per-customer velocity, spend deviation, new-merchant and distance features that only use information available *before* each transaction
- **Same features offline and online**: batch features for training and an online feature store for serving, with a test proving they match (no training/serving skew)
- **Imbalance-aware modelling**: logistic regression baseline vs LightGBM, evaluated with PR-AUC on a **time-based** split
- **Business-driven decisions**: the decision threshold is chosen to minimise **$ cost** (missed fraud amount + manual review cost), not to maximise accuracy
- **Explainability**: SHAP values globally and **per prediction** (each API response says *why* it was flagged)
- **MLOps**: MLflow experiment tracking, FastAPI service, Docker, GitHub Actions CI with a model quality gate, PSI drift monitoring

---

## Results on real-world-scale data

**Dataset:** Kaggle *Credit Card Transactions Fraud Detection* has **1.85M transactions** from 999 cards over two years (2019–2020), with a **0.52% fraud rate**. The data is simulated with the Sparkov transaction generator, so it has no real customer data, but it has realistic scale and imbalance.
**Split by time:** train = Jan 2019 → Jun 2020 (1.30M rows), validation = Jun → Oct 2020 (278k), **test = Oct → Dec 2020 (278k rows, 924 frauds)**, never touched during training or tuning.

| Model | PR-AUC | ROC-AUC | Precision | Recall | Fraud $ caught |
|---|---|---|---|---|---|
| Logistic regression (baseline) | 0.274 | 0.987 | 0.202 | 0.880 | 96.8% |
| **LightGBM** | **0.976** | **0.9996** | **0.635** | **0.977** | **99.3%** |

- At the **cost-optimal threshold**, the model catches **903 of 924 frauds** and **$479.8k of $483.3k** in fraud losses while flagging only **0.51%** of transactions. Estimated net savings on the test quarter: **$472.7k**.
- The business can pick a different operating point from the same model: **95% precision → 93.2% recall**, **90% precision → 95.0% recall**.
- The linear baseline scores a PR-AUC of only 0.27. Fraud here depends on **interactions** (a high amount is suspicious in `grocery_pos` but normal in `travel`), which trees capture and a linear model can't.
- Replaying 20,000 unseen transactions through the live scoring path gave **97.3% recall at 79% precision**, matching the offline numbers, with scores identical to the batch pipeline to about 1e-5.

> Why is ROC-AUC near-perfect while PR-AUC varies so much? With 99.5% legit transactions, ROC-AUC is dominated by easy negatives. PR-AUC focuses on the rare fraud class, so it is the metric that matters here.

*(No Kaggle download? `python -m fraud.train --data-source synthetic` runs everything on a built-in generator of about 200k transactions.)*

<p float="left">
  <img src="docs/images/pr_curve.png" width="48%"/>
  <img src="docs/images/shap_summary.png" width="48%"/>
</p>
<p float="left">
  <img src="docs/images/cost_vs_threshold.png" width="48%"/>
  <img src="docs/images/confusion_matrix.png" width="38%"/>
</p>

---

## Architecture

```mermaid
flowchart LR
    A[Raw transactions] --> B[Validation]
    B --> C[Feature engineering<br/>velocity, deviation, geo]
    C --> D[Time-based split]
    D --> E[Baseline LR + LightGBM]
    E --> F[Select on val PR-AUC<br/>cost-optimal threshold]
    F --> G[(Artifacts<br/>model + feature store)]
    F --> H[(MLflow)]
    G --> I[FastAPI /predict]
    J[Live transaction] --> I
    I <--> K[Online feature store]
    I --> L[Prediction log]
    L --> M[PSI drift monitor]
    M -. alert .-> N[Retrain]
```

## Project structure

```
├── configs/config.yaml        # single source of truth for data, model, threshold, serving, monitoring
├── src/fraud/
│   ├── data.py                # synthetic generator, Kaggle adapter, validation, time split
│   ├── features.py            # offline features + online FeatureStore (same definitions)
│   ├── models.py              # logistic regression baseline, LightGBM with early stopping
│   ├── evaluate.py            # PR-AUC, cost-based threshold selection, plots
│   ├── explain.py             # SHAP global plots + per-transaction reasons
│   ├── train.py               # training pipeline + MLflow logging
│   ├── predictor.py           # real-time scoring with online features
│   ├── api.py                 # FastAPI service
│   └── monitoring.py          # PSI drift report
├── scripts/
│   ├── generate_data.py
│   └── simulate_traffic.py    # replay unseen transactions as live traffic (optionally with drift)
├── tests/                     # feature parity, leakage, metrics, drift, API tests
├── Dockerfile, docker-compose.yml, Makefile
└── .github/workflows/ci.yml   # lint → tests → train + quality gate → docker build → smoke test
```

---

## Quickstart

```bash
git clone https://github.com/<your-username>/fraud-detection-mlops.git
cd fraud-detection-mlops
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e .
```

| Step | Command (works everywhere) | `make` shortcut |
|---|---|---|
| Get data | Download the Kaggle CSVs into `data/raw/` ([data/README.md](data/README.md)) | |
| Train | `python -m fraud.train` (or `--data-source synthetic`) | `make train` |
| Run tests | `pytest -q` | `make test` |
| Start API (docs at http://localhost:8000/docs) | `uvicorn fraud.api:app --reload` | `make serve` |
| Send live traffic to API | `python scripts/simulate_traffic.py --n 5000` | `make simulate` |
| Check drift | `python -m fraud.monitoring` | `make drift` |
| Drift demo (inject a shift) | `python scripts/simulate_traffic.py --n 5000 --local --drift` then `python -m fraud.monitoring` | `make drift-demo` |
| MLflow UI (http://localhost:5000) | `mlflow ui --backend-store-uri sqlite:///mlflow.db` | `make mlflow` |
| Docker | `docker compose up --build` | `make docker-build docker-run` |

### Example request

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d @examples/sample_transaction.json
```
```json
{
  "transaction_id": "demo-001",
  "fraud_probability": 0.944,
  "is_fraud": true,
  "threshold": 0.0025,
  "model_version": "20261128092026",
  "top_reasons": [
    {"feature": "amount", "value": 949.99, "contribution": 12.54},
    {"feature": "hour", "value": 3.0, "contribution": 3.19},
    {"feature": "user_txn_count_7d", "value": 0.0, "contribution": 1.88}
  ],
  "latency_ms": 35.4
}
```
Interpretation: a $950 online purchase at 3am on a card with no activity in the past week.

---

## Key design decisions

**1. Time-based split, not random.**
Fraud arrives in bursts. With a random split the model sees half of a burst in training and the other half in testing, which inflates scores. Splitting by time (train → validation → test) mimics deployment: train on the past, predict the future.

**2. Features use only the past.**
Each transaction's history features (count and sum in the last 1h/24h/7d, ratio to the customer's average spend, seconds since last transaction, new merchant/category) are computed over the window `[t − w, t)`. `tests/test_features.py::test_no_future_leakage` changes future rows and asserts that past features don't move.

**3. No training/serving skew.**
Training uses vectorised numpy, while the API uses an incremental `FeatureStore`. The two implementations are tested to produce identical values, including when the store is seeded from history. In production, the store would live in Redis or Feast.

**4. Handling 0.52% positives.**
`scale_pos_weight = sqrt(neg/pos)` for LightGBM and `class_weight="balanced"` for the baseline. Early stopping uses validation PR-AUC. No SMOTE: synthetic oversampling breaks the temporal structure of the behavioural features.

**5. The threshold is a business decision.**
`cost = Σ amount of missed fraud + review_cost × flagged transactions`. A missed $2,000 fraud costs more than a missed $3 one. The threshold minimising this on validation data is then applied unchanged to the test set (see `cost_vs_threshold.png`). Average fraud is $531 against a $5 review, so the optimum sits at a very low threshold (0.0025). Flagging is cheap and missing fraud is expensive. If the review team's capacity were limited, you'd pick a higher-precision point instead.

**6. Model selection without peeking.**
The model and threshold are chosen on validation data. The test set is used once, for reporting.

**7. Monitoring, and what it caught.**
Every prediction is logged with its features. `fraud.monitoring` computes the Population Stability Index for each feature and for the score distribution (PSI > 0.2 = alert) and exits non-zero, so it can gate a scheduled retraining job. The `--drift` demo inflates amounts and shifts to online/night activity: amount, category, hour and score PSI all alert, and the flag rate jumps from 0.9% to 10%. On *undrifted* real traffic, monitoring flagged one feature, `user_prior_txn_count` (PSI > 3). A lifetime counter only grows over time, so it is **non-stationary**. I removed it from the model; test PR-AUC was unchanged (0.977 → 0.976), and the model no longer depends on a feature that keeps moving outside its training range. A mild warning on `user_txn_count_7d` (PSI 0.18) reflects the holiday-season spending increase in the Oct–Dec test window.

**8. No label leakage through card identity.**
None of the cards with fraud in the test period had fraud during training. The model is detecting fraud *patterns*, not memorising compromised cards.

**9. CI as a safety net.**
Every push runs lint and tests, retrains on synthetic data (the real dataset isn't stored in the repo), **fails if test PR-AUC < 0.6**, builds the Docker image and smoke-tests `/predict`.

## Limitations & next steps
- **Fairness:** `gender` and `age` carry signal in SHAP. In a regulated setting, I'd drop them or audit performance by group, and check whether `city_pop` acts as a proxy.
- `distance_km` turned out almost useless on this dataset (merchant locations are simulated near home for fraud and legit alike). On real data, it is usually a top feature.
- Customer-level attributes can act as an identity fingerprint. Next step: validate on customers held out entirely (grouped split) to confirm the model generalises to new cards.
- Labels arrive late in reality (chargebacks take weeks). Add delayed-label evaluation, and monitor the flag rate in the meantime.
- Probabilities aren't calibrated because of class weighting. Add isotonic calibration if downstream systems need true probabilities.
- Replace the in-memory store with Redis, add Prometheus metrics, deploy to Cloud Run / ECS, and run a shadow deployment before switching models.

## Tech stack
Python · pandas · NumPy · scikit-learn · LightGBM · SHAP · MLflow · FastAPI · Pydantic · Docker · GitHub Actions · pytest · ruff
