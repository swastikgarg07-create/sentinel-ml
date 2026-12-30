# Sentinel — Fraud & Account Anomaly Studio

**Sentinel** is an end-to-end financial anomaly and fraud detection studio built with **Python (FastAPI)**, **Scikit-learn**, and **PyTorch**. It lets you scan **custom bank statements, transaction histories, and balance sheets (`.csv`)** alongside an imbalanced synthetic benchmark—comparing classical statistical baselines against a deep learning Autoencoder trained exclusively on normal patterns (in **₹ INR**, supporting transactions up to **₹1 Crore / ₹50 Lakhs+**).

---

## How Sentinel Helps People & Teams

- **Audit Real Account Histories & Balance Sheets in Seconds:** Upload or paste any `.csv` ledger (`Date`, `Account`, `Description`, `Debit_INR`, `Credit_INR`, `Amount`, `Balance`, etc.). Sentinel automatically parses currency strings (`₹12,400`, `(₹420.00)`, `$12,400`), timestamps, categories, and merchant descriptions, flags unusual entries, and surfaces plain-English numeric deviation drivers (e.g., `Expense: 98,500.00 (median 8,175.00)`).
- **Catch Novel & Rare Fraud Patterns:** Because real fraud is heavily imbalanced, Sentinel trains unsupervised models (**IsolationForest** and **PyTorch Autoencoder**) strictly on normal baseline behavior so brand-new anomalies stand out via reconstruction error (MSE) and isolation depth.
- **Inspect Accuracy Without Data Leakage:** Stratified `train / val / test` splitting happens before fitting `ColumnTransformer` (`StandardScaler` + `OneHotEncoder`), guaranteeing clean evaluation across **PR-AUC**, **ROC-AUC**, **F1**, and live **threshold-swept confusion matrices**.
- **Export Audited Results:** Download a scored CSV containing `ensemble_score`, `isoforest_score`, `pytorch_ae_score`, `pytorch_raw_mse`, `flagged`, and `drivers` for follow-up review.

---

## Machine Learning Architecture

| Module | Stack & Responsibility |
| :--- | :--- |
| **[`csv_analyzer.py`](csv_analyzer.py)** | Auto-detecting CSV parser with currency/date extraction, `SimpleImputer` + `StandardScaler` + `OneHotEncoder` + `TfidfVectorizer`, unsupervised scoring (`IsolationForest` + `PyTorchAnomalyDetector`), plain-English deviation drivers, and a built-in 60-row INR sample account ledger. |
| **[`data_pipeline.py`](data_pipeline.py)** | Imbalanced synthetic transaction generator (card testing, account takeover, geo-velocity attacks in INR scale) and leak-free `ColumnTransformer` preprocessing fitted strictly on `X_train`. |
| **[`sklearn_models.py`](sklearn_models.py)** | **Scikit-learn** baselines: balanced supervised `LogisticRegression(class_weight="balanced")` and unsupervised `IsolationForest` fitted strictly on normal rows (`y_train == 0`). |
| **[`pytorch_autoencoder.py`](pytorch_autoencoder.py)** | **PyTorch** symmetric `TransactionAutoencoder` (`Linear → LayerNorm → GELU → Dropout` bottleneck), `MSELoss` reconstruction objective, `AdamW` optimization, and validation `p85` anomaly score calibration under a thread lock. |
| **[`evaluate.py`](evaluate.py)** | Computes `average_precision_score` (PR-AUC), `roc_auc_score`, precision, recall, F1, optimal F1 threshold via `precision_recall_curve`, and 2x2 `confusion_matrix`. |
| **[`server.py`](server.py) & `static/`** | FastAPI REST backend (`/api/analyze-csv`, `/api/sample-csv`, `/api/train`, `/api/benchmark`, `/api/score`) and an Apple Pro Obsidian 3-pane studio UI. |

---

## Multi-Domain Benchmark Results (10 Distinct CSV Files · 373 Rows · 57 Frauds)

Evaluated across **10 independent, varied `.csv` datasets** via [`tests/run_csv_benchmark.py`](tests/run_csv_benchmark.py) covering personal UPI, ₹50L corporate treasury drains, e-commerce card testing, quarterly P&L balance sheets, crypto bridges, ghost payroll vendors, corporate travel cards, POS terminal cloning, SaaS billing abuse, and noisy currency strings (`(₹...)`):

- **At Balanced Threshold `0.70`:** **`352 / 373` correct (`94.37%` accuracy, `5.63%` overall error)** across all 10 CSVs (`TP=46, FP=10, FN=11`).
- **At High-Sensitivity Threshold `0.50`:** **`306 / 373` correct (`82.04%` accuracy, `17.96%` error)** catching **`54 / 57` frauds (`94.74%` fraud recall)** with **`0.8904` average PR-AUC** (64 of the 67 errors at `0.50` were conservative false positives that clear cleanly at `0.70`).

| Run | Dataset Domain | Rows | Threshold `0.70` Accuracy | Threshold `0.70` Error % | Threshold `0.50` PR-AUC |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 1 | Personal UPI & Checking (`test_01_personal_upi.csv`) | 40 | **97.5%** (`39/40`) | 2.5% | `0.9151` |
| 2 | Corporate Treasury ₹50L (`test_02_corp_treasury_50L.csv`) | 35 | **91.4%** (`32/35`) | 8.6% | `0.6125` |
| 3 | E-Commerce Card Testing (`test_03_ecommerce_card_testing.csv`) | 42 | **97.6%** (`41/42`) | 2.4% | `0.9762` |
| 4 | Balance Sheet P&L (`test_04_balance_sheet_pnl.csv`) | 32 | **93.8%** (`30/32`) | 6.2% | `1.0000` |
| 5 | Crypto Exchange Drains (`test_05_crypto_exchange.csv`) | 38 | **97.4%** (`37/38`) | 2.6% | `1.0000` |
| 6 | Payroll & Shell Vendors (`test_06_payroll_vendors.csv`) | 35 | **88.6%** (`31/35`) | 11.4% | `0.7544` |
| 7 | Corporate Travel Cards (`test_07_travel_cards.csv`) | 38 | **100.0%** (`38/38`) | 0.0% | `1.0000` |
| 8 | POS Terminal Cloning (`test_08_pos_terminals.csv`) | 42 | **97.6%** (`41/42`) | 2.4% | `1.0000` |
| 9 | SaaS Billing Abuse (`test_09_saas_billing.csv`) | 35 | **94.3%** (`33/35`) | 5.7% | `0.9267` |
| 10 | Noisy Formatted Ledger (`test_10_noisy_subtle_stress.csv`) | 36 | **83.3%** (`30/36`) | 16.7% | `0.7188` |

Reproduce anytime locally:
```bash
python tests/run_csv_benchmark.py
```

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

Because Sentinel executes real **PyTorch** and **Scikit-learn** inference in Python (not static HTML/JS alone, unlike Netlify Drop sites), deploy it to a Python web host such as **Render** or **Railway**:

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/swastikgarg07-create/sentinel-ml)

Or configure manually:
1. Connect **`swastikgarg07-create/sentinel-ml`** to a new Web Service.
2. **Build Command:** `pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt`
3. **Start Command:** `uvicorn server:app --host 0.0.0.0 --port $PORT`

---

## API Reference

- `GET /api/health` — Server status & training state.
- `GET /api/sample-csv` — Returns the 60-row synthetic INR bank ledger CSV.
- `POST /api/analyze-csv` — Analyzes arbitrary `.csv` statements/balance sheets with IsolationForest + PyTorch Autoencoder.
- `POST /api/train` — Trains preprocessing, Scikit-learn baselines, and PyTorch Autoencoder on configurable dataset splits.
- `POST /api/benchmark` — Recomputes confusion matrix and precision/recall/F1 at any custom threshold.
- `POST /api/score` — Scores a single transaction up to ₹1 Crore (`50,00,000+`) across all three models plus raw PyTorch MSE.
