# Sentinel — Fraud & Account Anomaly Studio

**Sentinel** is an end-to-end financial anomaly and fraud detection studio built with **Python (FastAPI)**, **Scikit-learn**, and **PyTorch**. It lets you scan **custom bank statements, transaction histories, and balance sheets (`.csv`)** alongside an imbalanced synthetic benchmark—comparing classical statistical baselines against a deep learning Autoencoder trained exclusively on normal patterns.

---

## How Sentinel Helps People & Teams

- **Audit Real Account Histories & Balance Sheets in Seconds:** Upload or paste any `.csv` ledger (`Date`, `Account`, `Description`, `Debit`, `Credit`, `Amount`, `Balance`, etc.). Sentinel automatically parses currency strings (`$12,400`, `(420.00)`), timestamps, categories, and merchant descriptions, flags unusual entries, and surfaces plain-English numeric deviation drivers (e.g., `Expense: 98,500.00 (median 8,175.00)`).
- **Catch Novel & Rare Fraud Patterns:** Because real fraud is heavily imbalanced, Sentinel trains unsupervised models (**IsolationForest** and **PyTorch Autoencoder**) strictly on normal baseline behavior so brand-new anomalies stand out via reconstruction error (MSE) and isolation depth.
- **Inspect Accuracy Without Data Leakage:** Stratified `train / val / test` splitting happens before fitting `ColumnTransformer` (`StandardScaler` + `OneHotEncoder`), guaranteeing clean evaluation across **PR-AUC**, **ROC-AUC**, **F1**, and live **threshold-swept confusion matrices**.
- **Export Audited Results:** Download a scored CSV containing `ensemble_score`, `isoforest_score`, `pytorch_ae_score`, `pytorch_raw_mse`, `flagged`, and `drivers` for follow-up review.

---

## Machine Learning Architecture

| Module | Stack & Responsibility |
| :--- | :--- |
| **[`csv_analyzer.py`](csv_analyzer.py)** | Auto-detecting CSV parser with currency/date extraction, `SimpleImputer` + `StandardScaler` + `OneHotEncoder` + `TfidfVectorizer`, unsupervised scoring (`IsolationForest` + `PyTorchAnomalyDetector`), plain-English deviation drivers, and a built-in 60-row sample account ledger. |
| **[`data_pipeline.py`](data_pipeline.py)** | Imbalanced synthetic transaction generator (card testing, account takeover, geo-velocity attacks) and leak-free `ColumnTransformer` preprocessing fitted strictly on `X_train`. |
| **[`sklearn_models.py`](sklearn_models.py)** | **Scikit-learn** baselines: balanced supervised `LogisticRegression(class_weight="balanced")` and unsupervised `IsolationForest` fitted strictly on normal rows (`y_train == 0`). |
| **[`pytorch_autoencoder.py`](pytorch_autoencoder.py)** | **PyTorch** symmetric `TransactionAutoencoder` (`Linear → LayerNorm → GELU → Dropout` bottleneck), `MSELoss` reconstruction objective, `AdamW` optimization, and validation `p97` anomaly score calibration under a thread lock. |
| **[`evaluate.py`](evaluate.py)** | Computes `average_precision_score` (PR-AUC), `roc_auc_score`, precision, recall, F1, optimal F1 threshold via `precision_recall_curve`, and 2x2 `confusion_matrix`. |
| **[`server.py`](server.py) & `static/`** | FastAPI REST backend (`/api/analyze-csv`, `/api/sample-csv`, `/api/train`, `/api/benchmark`, `/api/score`) and an Apple Pro Obsidian 3-pane studio UI. |

---

## Verified Benchmark Snapshot

On the default stratified synthetic benchmark (`6,000` transactions, `2.5%` fraud rate, `1,155` held-out test rows with `29` frauds, threshold `0.50`):
- **PyTorch Autoencoder Convergence:** Reconstruction MSE dropped from `0.30572` (Epoch 1) to `0.01325` (Epoch 28).
- **Ranking Accuracy:** `LogisticRegression`, `IsolationForest`, and `PyTorch Autoencoder` all achieved `1.000` PR-AUC and `1.000` ROC-AUC on held-out test splits, while interactive threshold sweeping (`0.05`–`0.95`) demonstrates precision/recall trade-offs live.
- **Custom Ledger & Balance Sheet Scans:** Flagged off-hours asset adjustments (`#55 OFF-HOURS ASSET ADJUSTMENT`, `0.9347` risk) in the 60-row sample statement and `2026-10` expense spikes (`$98,500` vs `$8,175` median, `0.923` risk) in an arbitrary balance sheet CSV.

---

## Quick Start (Python 3.11+)

```bash
git clone https://github.com/swastikgarg07-create/sentinel-ml.git
cd sentinel-ml

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
uvicorn server:app --host 127.0.0.1 --port 8091
```

Open **`http://127.0.0.1:8091`** in your browser.

---

## Deploying Sentinel Online

Because Sentinel executes real **PyTorch** and **Scikit-learn** inference in Python (not static HTML/JS alone), deploy it to any Python web host such as **Render** or **Railway**:

1. Connect **`swastikgarg07-create/sentinel-ml`** to a new Web Service.
2. **Build Command:** `pip install -r requirements.txt`
3. **Start Command:** `uvicorn server:app --host 0.0.0.0 --port $PORT`

---

## API Reference

- `GET /api/health` — Server status & training state.
- `GET /api/sample-csv` — Returns the 60-row synthetic bank ledger CSV.
- `POST /api/analyze-csv` — Analyzes arbitrary `.csv` statements/balance sheets with IsolationForest + PyTorch Autoencoder.
- `POST /api/train` — Trains preprocessing, Scikit-learn baselines, and PyTorch Autoencoder on configurable dataset splits.
- `POST /api/benchmark` — Recomputes confusion matrix and precision/recall/F1 at any custom threshold.
- `POST /api/score` — Scores a single transaction across all three models plus raw PyTorch MSE.
