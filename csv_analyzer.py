"""Flexible CSV ingestion & unsupervised/supervised anomaly analysis for bank histories & balance sheets."""

from __future__ import annotations

import csv
import io
import re
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from evaluate import evaluate_model
from pytorch_autoencoder import PyTorchAnomalyDetector

LABEL_COLUMN_NAMES = {
    "is_fraud",
    "fraud",
    "label",
    "target",
    "anomaly",
    "is_anomaly",
    "class",
}

DATE_FORMATS = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%d-%m-%Y",
    "%m/%d/%Y",
    "%d/%m/%Y",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S",
    "%m/%d/%Y %H:%M",
    "%d-%b-%Y",
)


def _parse_number(val: str) -> Optional[float]:
    s = (val or "").strip()
    if not s or s.lower() in {"na", "n/a", "null", "none", "nan", "-", "--"}:
        return None
    negative = False
    if s.startswith("(") and s.endswith(")"):
        negative = True
        s = s[1:-1].strip()
    s = re.sub(r"[$€£₹,\s]", "", s)
    if s.endswith("%"):
        s = s[:-1].strip()
    try:
        num = float(s)
        return -num if negative else num
    except ValueError:
        return None


def _parse_date_features(val: str) -> Optional[Tuple[float, float, float]]:
    s = (val or "").strip()
    if not s:
        return None
    for fmt in DATE_FORMATS:
        try:
            dt = datetime.strptime(s, fmt)
            return float(dt.day), float(dt.weekday()), float(dt.hour + dt.minute / 60.0)
        except ValueError:
            continue
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return float(dt.day), float(dt.weekday()), float(dt.hour + dt.minute / 60.0)
    except ValueError:
        return None


def _parse_binary_label(val: str) -> Optional[int]:
    s = (val or "").strip().lower()
    if s in {"1", "true", "yes", "fraud", "anomaly"}:
        return 1
    if s in {"0", "false", "no", "normal", "legit", "clean"}:
        return 0
    num = _parse_number(s)
    if num in (0.0, 1.0):
        return int(num)
    return None


def generate_sample_account_csv() -> str:
    """Return a realistic 60-row INR account ledger & balance-sheet sample CSV."""
    rng = np.random.default_rng(7)
    lines = ["Date,Account,Description,Category,Debit_INR,Credit_INR,Balance_INR"]
    balance = 245000.00
    merchants = [
        ("FreshMart Groceries", "groceries", (350, 1800)),
        ("Metro Transit Pass", "transport", (120, 650)),
        ("Brew & Bean Cafe", "dining", (180, 750)),
        ("City Electric Utility", "utilities", (1200, 3400)),
        ("CloudHost SaaS", "software", (799, 2400)),
        ("Neighborhood Pharmacy", "health", (220, 1450)),
    ]

    anomalies = {
        14: ("2026-11-15 03:14:00", "Checking-01", "OVERSEAS WIRE KYIV-EXCH", "wire_transfer", 185000.00, 0.0),
        29: ("2026-11-22 02:41:00", "Corp-Treasury", "UNVERIFIED CRYPTO BRIDGE", "crypto_exchange", 142000.00, 0.0),
        43: ("2026-11-28 04:08:00", "Checking-01", "DUPLICATE TERMINAL BURST x7", "electronics", 94500.00, 0.0),
        54: ("2026-12-02 23:55:00", "BalanceSheet-Ops", "OFF-HOURS ASSET ADJUSTMENT", "adjustment", 265000.00, 0.0),
    }

    for i in range(60):
        day = 1 + (i // 2)
        hour = int(rng.integers(9, 20))
        minute = int(rng.integers(0, 59))
        dt_str = f"2026-11-{min(day, 30):02d} {hour:02d}:{minute:02d}:00"
        if i in anomalies:
            dt_str, acct, desc, cat, debit, credit = anomalies[i]
            balance = round(balance - debit + credit, 2)
        elif i % 15 == 0 and i > 0:
            acct = "Checking-01"
            desc = "Acme Payroll Direct Deposit"
            cat = "payroll"
            debit = 0.0
            credit = 85000.00
            balance = round(balance + credit, 2)
        else:
            desc, cat, (lo, hi) = merchants[int(rng.integers(0, len(merchants)))]
            acct = "Checking-01" if i % 4 != 0 else "Savings-Reserve"
            debit = round(float(rng.uniform(lo, hi)), 2)
            credit = 0.0
            balance = round(balance - debit, 2)

        lines.append(f"{dt_str},{acct},{desc},{cat},{debit:.2f},{credit:.2f},{balance:.2f}")

    return "\n".join(lines) + "\n"


def analyze_csv_statement(
    csv_text: str,
    filename: str = "statement.csv",
    threshold: float = 0.50,
    contamination: float = 0.06,
    epochs: int = 28,
    seed: int = 42,
) -> Dict[str, Any]:
    """Parse an arbitrary account-history / balance-sheet CSV and score rows with Sklearn + PyTorch."""
    if not csv_text or csv_text.startswith("PK\x03\x04"):
        raise ValueError("Upload a plain-text .csv file (if using Excel/Sheets, export as CSV first).")

    cleaned_text = csv_text.lstrip("\ufeff").strip()
    if len(cleaned_text.splitlines()) < 6:
        raise ValueError("CSV must contain a header row and at least 5 transaction rows.")

    reader = csv.DictReader(io.StringIO(cleaned_text))
    if not reader.fieldnames:
        raise ValueError("Could not detect CSV column headers.")

    headers = [h.strip() for h in reader.fieldnames if h and h.strip()]
    raw_rows: List[Dict[str, str]] = []
    for raw in reader:
        cleaned_row = {k.strip(): (v or "").strip() for k, v in raw.items() if k and k.strip()}
        if any(cleaned_row.values()):
            raw_rows.append(cleaned_row)
        if len(raw_rows) >= 8000:
            break

    n_rows = len(raw_rows)
    if n_rows < 5:
        raise ValueError("Need at least 5 non-empty data rows to fit anomaly baselines.")

    label_col: Optional[str] = None
    numeric_cols: List[str] = []
    date_cols: List[str] = []
    cat_cols: List[str] = []
    text_cols: List[str] = []

    parsed_numeric: Dict[str, List[float]] = {}
    parsed_dates: Dict[str, List[Tuple[float, float, float]]] = {}

    for col in headers:
        vals = [r.get(col, "") for r in raw_rows]
        non_empty = [v for v in vals if v != ""]
        if not non_empty:
            continue

        if col.lower() in LABEL_COLUMN_NAMES and label_col is None:
            parsed_lbl = [_parse_binary_label(v) for v in non_empty]
            if all(x is not None for x in parsed_lbl) and len(set(parsed_lbl)) >= 1:
                label_col = col
                continue

        num_vals = [_parse_number(v) for v in vals]
        valid_num_ratio = sum(1 for v, x in zip(vals, num_vals) if v == "" or x is not None) / max(1, n_rows)
        if valid_num_ratio >= 0.70 and any(x is not None for x in num_vals):
            numeric_cols.append(col)
            parsed_numeric[col] = [float(x) if x is not None else np.nan for x in num_vals]
            continue

        date_vals = [_parse_date_features(v) for v in vals]
        valid_date_ratio = sum(1 for x in date_vals if x is not None) / max(1, len(non_empty))
        if valid_date_ratio >= 0.65:
            date_cols.append(col)
            parsed_dates[col] = [x if x is not None else (15.0, 2.0, 12.0) for x in date_vals]
            continue

        uniq_count = len(set(non_empty))
        if 2 <= uniq_count <= min(24, max(4, n_rows // 2)):
            cat_cols.append(col)
        else:
            text_cols.append(col)

    # Assemble feature blocks
    feature_blocks: List[np.ndarray] = []
    num_feature_names: List[str] = []

    if numeric_cols:
        num_arr = np.column_stack([parsed_numeric[c] for c in numeric_cols]).astype(np.float64)
        num_pipe = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]
        )
        num_scaled = num_pipe.fit_transform(num_arr)
        feature_blocks.append(num_scaled)
        num_feature_names.extend(numeric_cols)

    for dcol in date_cols:
        dmat = np.array(parsed_dates[dcol], dtype=np.float64)
        d_scaled = StandardScaler().fit_transform(dmat)
        feature_blocks.append(d_scaled)
        num_feature_names.extend([f"{dcol}_day", f"{dcol}_weekday", f"{dcol}_hour"])

    if cat_cols:
        cat_obj = np.array([[r.get(c, "missing") or "missing" for c in cat_cols] for r in raw_rows], dtype=object)
        cat_enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit_transform(cat_obj)
        if cat_enc.shape[1] > 0:
            feature_blocks.append(cat_enc)

    if text_cols:
        joined_texts = [" ".join(r.get(c, "") for c in text_cols).strip() for r in raw_rows]
        if any(joined_texts):
            try:
                tfidf = TfidfVectorizer(max_features=min(12, max(2, n_rows // 3)), token_pattern=r"(?u)\b\w+\b")
                tmat = tfidf.fit_transform(joined_texts).toarray()
                if tmat.shape[1] > 0:
                    feature_blocks.append(tmat)
            except ValueError:
                pass

    if not feature_blocks:
        raise ValueError("No numeric, date, category, or text columns could be modeled from this CSV.")

    X = np.nan_to_num(np.hstack(feature_blocks), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    y_labels: Optional[np.ndarray] = None
    if label_col is not None:
        y_labels = np.array([_parse_binary_label(r.get(label_col, "0")) or 0 for r in raw_rows], dtype=np.int32)

    train_y = y_labels if y_labels is not None else np.zeros(n_rows, dtype=np.int32)
    fit_X = X[train_y == 0] if int(np.sum(train_y == 0)) >= 5 else X

    t0 = time.perf_counter()
    iso = IsolationForest(
        n_estimators=140,
        contamination=float(np.clip(contamination, 0.01, 0.30)),
        random_state=seed,
    )
    iso.fit(fit_X)
    raw_iso = -iso.decision_function(X)
    iso_lo, iso_hi = float(np.percentile(raw_iso, 5)), float(np.percentile(raw_iso, 99))
    iso_scores = np.clip((raw_iso - iso_lo) / max(iso_hi - iso_lo, 1e-6), 0.0, 1.0)
    iso_ms = (time.perf_counter() - t0) * 1000.0

    ae = PyTorchAnomalyDetector(seed=seed)
    pt_meta = ae.fit(X, train_y, X, train_y, epochs=epochs, lr=3e-3)
    torch_scores = ae.predict_scores(X)
    raw_mse = ae.raw_reconstruction_mse(X)
    ensemble_scores = 0.45 * iso_scores + 0.55 * torch_scores

    # Precompute median & MAD/IQR on numeric columns for human-readable anomaly drivers
    col_stats: Dict[str, Tuple[float, float]] = {}
    for col in numeric_cols:
        arr = np.array(parsed_numeric[col], dtype=np.float64)
        valid = arr[~np.isnan(arr)]
        if len(valid) > 0:
            med = float(np.median(valid))
            std = float(np.std(valid))
            col_stats[col] = (med, max(std, 1e-6))

    thresh = float(np.clip(threshold, 0.05, 0.95))
    scored_rows: List[Dict[str, Any]] = []
    for idx, row in enumerate(raw_rows):
        ens = float(ensemble_scores[idx])
        t_sc = float(torch_scores[idx])
        i_sc = float(iso_scores[idx])
        mse_val = float(raw_mse[idx])
        flagged = bool(ens >= thresh or t_sc >= thresh)

        drivers: List[Tuple[float, str]] = []
        for col, (med, std) in col_stats.items():
            v = parsed_numeric[col][idx]
            if np.isnan(v):
                continue
            z = abs(v - med) / std
            if z >= 1.6:
                drivers.append((z, f"{col}: {v:,.2f} (median {med:,.2f})"))
        drivers.sort(key=lambda item: item[0], reverse=True)
        reasons = [msg for _, msg in drivers[:2]]
        if not reasons and flagged:
            reasons = [f"Unusual multi-column combination (PyTorch MSE {mse_val:.3f})"]

        scored_rows.append(
            {
                "row_num": idx + 1,
                "raw": row,
                "ensemble_score": round(ens, 4),
                "iso_score": round(i_sc, 4),
                "torch_score": round(t_sc, 4),
                "raw_mse": round(mse_val, 5),
                "flagged": flagged,
                "reasons": reasons,
            }
        )

    scored_rows.sort(key=lambda r: r["ensemble_score"], reverse=True)
    flagged_count = sum(1 for r in scored_rows if r["flagged"])

    labeled_eval = None
    if y_labels is not None and len(set(y_labels.tolist())) == 2:
        labeled_eval = {
            "label_column": label_col,
            "isoforest": evaluate_model(y_labels, iso_scores, threshold=thresh),
            "pytorch_ae": evaluate_model(y_labels, torch_scores, threshold=thresh),
            "ensemble": evaluate_model(y_labels, ensemble_scores, threshold=thresh),
        }

    return {
        "status": "analyzed",
        "filename": filename,
        "row_count": n_rows,
        "feature_dims": int(X.shape[1]),
        "detected_columns": {
            "headers": headers,
            "numeric": numeric_cols,
            "date": date_cols,
            "categorical": cat_cols,
            "text": text_cols,
            "label": label_col,
        },
        "pytorch_training": {
            "epochs": len(ae.loss_history),
            "initial_loss": pt_meta["initial_loss"],
            "final_loss": pt_meta["final_loss"],
            "train_ms": pt_meta["train_ms"],
            "loss_history": [round(float(x), 6) for x in ae.loss_history],
        },
        "isoforest_train_ms": round(iso_ms, 2),
        "summary": {
            "threshold": round(thresh, 4),
            "flagged_count": flagged_count,
            "normal_count": n_rows - flagged_count,
            "flagged_pct": round((flagged_count / max(1, n_rows)) * 100.0, 1),
            "max_score": round(float(np.max(ensemble_scores)), 4),
            "labeled_eval": labeled_eval,
        },
        "rows": scored_rows[:250],
    }
