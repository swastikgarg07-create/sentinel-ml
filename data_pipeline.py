"""Synthetic imbalanced transaction dataset and leak-free Scikit-learn preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM_COLS: List[str] = [
    "amount",
    "hour_of_day",
    "merchant_risk",
    "distance_from_home_km",
    "velocity_1h",
    "device_mismatch",
    "intl_flag",
]
CAT_COLS: List[str] = ["category"]
CATEGORIES: Tuple[str, ...] = ("groceries", "dining", "electronics", "travel", "crypto_exchange", "utilities")


@dataclass
class PreparedDataset:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    preprocessor: ColumnTransformer
    feature_names: List[str]
    fraud_rate: float


def generate_transactions(n_samples: int = 6000, fraud_rate: float = 0.025, seed: int = 42) -> Tuple[List[Dict], np.ndarray]:
    """Generate realistic imbalanced financial transactions with multi-feature fraud signals."""
    rng = np.random.default_rng(seed)
    n_fraud = max(20, int(n_samples * fraud_rate))
    n_normal = n_samples - n_fraud

    records: List[Dict] = []
    labels = np.concatenate([np.zeros(n_normal, dtype=np.int64), np.ones(n_fraud, dtype=np.int64)])

    # Normal transactions (INR scale)
    for _ in range(n_normal):
        cat = rng.choice(["groceries", "dining", "utilities", "electronics", "travel"], p=[0.32, 0.28, 0.22, 0.12, 0.06])
        base_amt = {"groceries": 650.0, "dining": 550.0, "utilities": 1400.0, "electronics": 4200.0, "travel": 6500.0}[cat]
        amount = float(np.clip(rng.lognormal(mean=np.log(base_amt), sigma=0.55), 50.0, 28000.0))
        hour = int(rng.choice(np.arange(7, 23)))
        merchant_risk = float(np.clip(rng.beta(1.8, 9.5), 0.01, 0.75))
        dist = float(np.clip(rng.exponential(scale=14.0), 0.2, 180.0))
        velocity = int(rng.poisson(lam=1.1))
        device_mismatch = int(rng.random() < 0.03)
        intl_flag = int(rng.random() < 0.04)
        records.append({
            "amount": round(amount, 2),
            "hour_of_day": hour,
            "merchant_risk": round(merchant_risk, 3),
            "distance_from_home_km": round(dist, 2),
            "velocity_1h": velocity,
            "device_mismatch": device_mismatch,
            "intl_flag": intl_flag,
            "category": str(cat),
        })

    # Fraudulent / anomalous transactions (clustered across realistic attack vectors)
    for _ in range(n_fraud):
        attack_type = rng.choice(["card_testing", "account_takeover", "geo_velocity"])
        if attack_type == "card_testing":
            cat = rng.choice(["electronics", "crypto_exchange"])
            amount = float(rng.uniform(18000.0, 140000.0))
            hour = int(rng.choice([0, 1, 2, 3, 4, 23]))
            merchant_risk = float(np.clip(rng.beta(5.0, 2.2), 0.35, 0.99))
            dist = float(rng.uniform(80.0, 2400.0))
            velocity = int(rng.integers(4, 14))
            device_mismatch = int(rng.random() < 0.78)
            intl_flag = int(rng.random() < 0.72)
        elif attack_type == "account_takeover":
            cat = rng.choice(["crypto_exchange", "travel", "electronics"])
            amount = float(rng.uniform(35000.0, 480000.0))
            hour = int(rng.integers(0, 24))
            merchant_risk = float(np.clip(rng.beta(4.5, 2.5), 0.30, 0.98))
            dist = float(rng.uniform(150.0, 4500.0))
            velocity = int(rng.integers(2, 9))
            device_mismatch = 1
            intl_flag = int(rng.random() < 0.85)
        else:
            cat = rng.choice(["travel", "dining", "electronics"])
            amount = float(rng.uniform(12000.0, 180000.0))
            hour = int(rng.choice([1, 2, 3, 4, 5, 22, 23]))
            merchant_risk = float(np.clip(rng.beta(3.5, 3.0), 0.25, 0.95))
            dist = float(rng.uniform(600.0, 7000.0))
            velocity = int(rng.integers(3, 10))
            device_mismatch = int(rng.random() < 0.65)
            intl_flag = 1

        records.append({
            "amount": round(amount, 2),
            "hour_of_day": hour,
            "merchant_risk": round(merchant_risk, 3),
            "distance_from_home_km": round(dist, 2),
            "velocity_1h": velocity,
            "device_mismatch": device_mismatch,
            "intl_flag": intl_flag,
            "category": str(cat),
        })

    perm = rng.permutation(len(records))
    shuffled_records = [records[i] for i in perm]
    shuffled_labels = labels[perm]
    return shuffled_records, shuffled_labels


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), list(range(len(NUM_COLS)))),
            (
                "cat",
                OneHotEncoder(categories=[list(CATEGORIES)], handle_unknown="ignore", sparse_output=False),
                [len(NUM_COLS)],
            ),
        ]
    )


def records_to_object_matrix(records: List[Dict]) -> np.ndarray:
    rows = []
    for r in records:
        rows.append([float(r[c]) for c in NUM_COLS] + [str(r["category"])])
    return np.array(rows, dtype=object)


def prepare_dataset(n_samples: int = 6000, fraud_rate: float = 0.025, seed: int = 42) -> PreparedDataset:
    records, y = generate_transactions(n_samples=n_samples, fraud_rate=fraud_rate, seed=seed)
    X_raw = records_to_object_matrix(records)

    # Leak-free stratified split BEFORE fitting scaler/encoder
    X_train_raw, X_temp_raw, y_train, y_temp = train_test_split(
        X_raw, y, test_size=0.35, stratify=y, random_state=seed
    )
    X_val_raw, X_test_raw, y_val, y_test = train_test_split(
        X_temp_raw, y_temp, test_size=0.55, stratify=y_temp, random_state=seed
    )

    preprocessor = build_preprocessor()
    X_train = np.asarray(preprocessor.fit_transform(X_train_raw), dtype=np.float32)
    X_val = np.asarray(preprocessor.transform(X_val_raw), dtype=np.float32)
    X_test = np.asarray(preprocessor.transform(X_test_raw), dtype=np.float32)

    feature_names = NUM_COLS + [f"cat_{c}" for c in CATEGORIES]
    return PreparedDataset(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        preprocessor=preprocessor,
        feature_names=feature_names,
        fraud_rate=round(float(np.mean(y)), 4),
    )
