"""FastAPI server exposing Sentinel training, threshold benchmarking, and live scoring."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Dict, List, Literal, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from csv_analyzer import analyze_csv_statement, generate_sample_account_csv
from data_pipeline import CATEGORIES, PreparedDataset, prepare_dataset, records_to_object_matrix
from evaluate import evaluate_all
from pytorch_autoencoder import PyTorchAnomalyDetector
from sklearn_models import SklearnAnomalyBaselines

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"


class TrainRequest(BaseModel):
    n_samples: int = Field(default=6000, ge=1000, le=20000)
    fraud_rate: float = Field(default=0.025, ge=0.005, le=0.20)
    epochs: int = Field(default=28, ge=5, le=80)
    lr: float = Field(default=0.003, ge=0.0001, le=0.05)
    seed: int = Field(default=42, ge=0, le=100000)
    threshold: float = Field(default=0.5, ge=0.05, le=0.95)


class BenchmarkRequest(BaseModel):
    threshold: float = Field(default=0.5, ge=0.01, le=0.99)


class CsvAnalyzeRequest(BaseModel):
    filename: str = Field(default="account_history.csv", max_length=160)
    csv_text: str = Field(..., min_length=10, max_length=4_000_000)
    threshold: float = Field(default=0.5, ge=0.05, le=0.95)
    contamination: float = Field(default=0.06, ge=0.01, le=0.30)
    epochs: int = Field(default=28, ge=5, le=80)
    seed: int = Field(default=42, ge=0, le=100000)


class TransactionInput(BaseModel):
    amount: float = Field(default=64.50, ge=0.01, le=10_000_000.0)
    hour_of_day: float = Field(default=14.0, ge=0.0, le=23.99)
    merchant_risk: float = Field(default=0.14, ge=0.0, le=1.0)
    distance_from_home_km: float = Field(default=4.2, ge=0.0, le=25000.0)
    velocity_1h: int = Field(default=1, ge=0, le=500)
    device_mismatch: int = Field(default=0, ge=0, le=1)
    intl_flag: int = Field(default=0, ge=0, le=1)
    category: Literal[
        "groceries",
        "dining",
        "electronics",
        "travel",
        "crypto_exchange",
        "utilities",
    ] = "groceries"
    threshold: float = Field(default=0.5, ge=0.01, le=0.99)


class _EngineState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.dataset: Optional[PreparedDataset] = None
        self.sklearn_baselines: Optional[SklearnAnomalyBaselines] = None
        self.torch_detector: Optional[PyTorchAnomalyDetector] = None
        self.test_scores: Dict[str, np.ndarray] = {}
        self.train_times_ms: Dict[str, float] = {}
        self.loss_history: List[float] = []
        self.last_config: Dict = {}


_state = _EngineState()

app = FastAPI(title="Sentinel — Fraud & Anomaly Detection Engine", version="1.0.0")
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _train_pipeline_locked(req: TrainRequest) -> Dict:
    """Train preprocessing, Scikit-learn baselines, and PyTorch autoencoder under lock."""
    dataset = prepare_dataset(
        n_samples=req.n_samples,
        fraud_rate=req.fraud_rate,
        seed=req.seed,
    )

    baselines = SklearnAnomalyBaselines(contamination=req.fraud_rate, seed=req.seed)
    sk_meta = baselines.fit(dataset.X_train, dataset.y_train)

    torch_detector = PyTorchAnomalyDetector(seed=req.seed)
    pt_meta = torch_detector.fit(
        dataset.X_train,
        dataset.y_train,
        dataset.X_val,
        dataset.y_val,
        epochs=req.epochs,
        lr=req.lr,
    )

    t0 = time.perf_counter()
    logreg_scores, iso_scores = baselines.predict_scores(dataset.X_test)
    sk_infer_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    torch_scores = torch_detector.predict_scores(dataset.X_test)
    pt_infer_ms = (time.perf_counter() - t1) * 1000.0

    train_times = {
        "logreg": float(sk_meta.get("logreg_train_ms", sk_meta["train_ms"] * 0.35)),
        "isoforest": float(sk_meta.get("iso_train_ms", sk_meta["train_ms"] * 0.65)),
        "pytorch_ae": float(pt_meta["train_ms"]),
    }

    _state.dataset = dataset
    _state.sklearn_baselines = baselines
    _state.torch_detector = torch_detector
    _state.test_scores = {
        "logreg": logreg_scores,
        "isoforest": iso_scores,
        "pytorch_ae": torch_scores,
    }
    _state.train_times_ms = train_times
    _state.loss_history = list(torch_detector.loss_history)
    _state.last_config = req.model_dump()

    benchmark = evaluate_all(
        y_test=dataset.y_test,
        logreg_scores=logreg_scores,
        iso_scores=iso_scores,
        torch_scores=torch_scores,
        train_times_ms=train_times,
        threshold=req.threshold,
    )

    return {
        "status": "trained",
        "config": _state.last_config,
        "dataset": {
            "total_samples": int(len(dataset.y_train) + len(dataset.y_val) + len(dataset.y_test)),
            "train_samples": int(len(dataset.y_train)),
            "val_samples": int(len(dataset.y_val)),
            "test_samples": int(len(dataset.y_test)),
            "train_normal_only": int(np.sum(dataset.y_train == 0)),
            "fraud_rate": round(float(dataset.fraud_rate), 4),
            "feature_count": int(len(dataset.feature_names)),
            "feature_names": dataset.feature_names,
            "categories": list(CATEGORIES),
        },
        "pytorch_training": {
            "epochs": int(len(torch_detector.loss_history)),
            "initial_loss": round(float(pt_meta["initial_loss"]), 6),
            "final_loss": round(float(pt_meta["final_loss"]), 6),
            "loss_history": [round(float(x), 6) for x in torch_detector.loss_history],
        },
        "inference_batch_ms": {
            "sklearn_pair": round(sk_infer_ms, 2),
            "pytorch_ae": round(pt_infer_ms, 2),
        },
        "benchmark": benchmark,
    }


def _ensure_trained_locked() -> None:
    if _state.dataset is None or _state.sklearn_baselines is None or _state.torch_detector is None:
        _train_pipeline_locked(TrainRequest())


@app.get("/")
def serve_index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_path)


@app.get("/favicon.ico")
def favicon() -> Response:
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
        '<rect width="64" height="64" rx="14" fill="#090d16"/>'
        '<path d="M32 10L50 18v14c0 12-7.8 20.6-18 24-10.2-3.4-18-12-18-24V18l18-8z" '
        'fill="none" stroke="#38bdf8" stroke-width="4"/>'
        '<circle cx="32" cy="32" r="6" fill="#22d3ee"/></svg>'
    )
    return Response(content=svg, media_type="image/svg+xml")


@app.get("/api/health")
def health() -> Dict:
    with _state.lock:
        return {
            "status": "ok",
            "trained": _state.dataset is not None,
            "categories": list(CATEGORIES),
            "config": _state.last_config if _state.last_config else None,
        }


@app.post("/api/train")
def train_models(req: TrainRequest) -> Dict:
    with _state.lock:
        return _train_pipeline_locked(req)


@app.post("/api/benchmark")
def benchmark_post(req: BenchmarkRequest) -> Dict:
    with _state.lock:
        _ensure_trained_locked()
        assert _state.dataset is not None
        return evaluate_all(
            y_test=_state.dataset.y_test,
            logreg_scores=_state.test_scores["logreg"],
            iso_scores=_state.test_scores["isoforest"],
            torch_scores=_state.test_scores["pytorch_ae"],
            train_times_ms=_state.train_times_ms,
            threshold=req.threshold,
        )


@app.get("/api/benchmark")
def benchmark_get(threshold: float = 0.5) -> Dict:
    return benchmark_post(BenchmarkRequest(threshold=threshold))


@app.post("/api/score")
def score_transaction(tx: TransactionInput) -> Dict:
    with _state.lock:
        _ensure_trained_locked()
        assert _state.dataset is not None
        assert _state.sklearn_baselines is not None
        assert _state.torch_detector is not None

        record = tx.model_dump(exclude={"threshold"})
        raw_obj = records_to_object_matrix([record])
        X_vec = np.asarray(_state.dataset.preprocessor.transform(raw_obj), dtype=np.float32)

        t0 = time.perf_counter()
        logreg_arr, iso_arr = _state.sklearn_baselines.predict_scores(X_vec)
        sk_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        torch_arr = _state.torch_detector.predict_scores(X_vec)
        raw_mse_arr = _state.torch_detector.raw_reconstruction_mse(X_vec)
        pt_ms = (time.perf_counter() - t1) * 1000.0

        logreg_score = float(logreg_arr[0])
        iso_score = float(iso_arr[0])
        torch_score = float(torch_arr[0])
        raw_mse = float(raw_mse_arr[0])
        ensemble_score = float((logreg_score + iso_score + torch_score) / 3.0)

        thresh = float(tx.threshold)
        votes = int(logreg_score >= thresh) + int(iso_score >= thresh) + int(torch_score >= thresh)
        if votes >= 2 or ensemble_score >= thresh:
            verdict = "HIGH_RISK" if ensemble_score >= max(0.75, thresh) else "ELEVATED_ANOMALY"
        else:
            verdict = "NORMAL"

        return {
            "transaction": record,
            "threshold": round(thresh, 4),
            "verdict": verdict,
            "votes_flagged": votes,
            "ensemble_score": round(ensemble_score, 4),
            "scores": {
                "logreg": {
                    "score": round(logreg_score, 4),
                    "flagged": bool(logreg_score >= thresh),
                    "latency_ms": round(sk_ms * 0.5, 3),
                },
                "isoforest": {
                    "score": round(iso_score, 4),
                    "flagged": bool(iso_score >= thresh),
                    "latency_ms": round(sk_ms * 0.5, 3),
                },
                "pytorch_ae": {
                    "score": round(torch_score, 4),
                    "flagged": bool(torch_score >= thresh),
                    "raw_mse": round(raw_mse, 6),
                    "latency_ms": round(pt_ms, 3),
                },
            },
        }


@app.get("/api/sample-csv")
def get_sample_csv() -> Dict[str, str]:
    return {
        "filename": "sample_account_history.csv",
        "csv_text": generate_sample_account_csv(),
    }


@app.post("/api/analyze-csv")
def analyze_csv_endpoint(req: CsvAnalyzeRequest) -> Dict:
    with _state.lock:
        try:
            return analyze_csv_statement(
                csv_text=req.csv_text,
                filename=req.filename,
                threshold=req.threshold,
                contamination=req.contamination,
                epochs=req.epochs,
                seed=req.seed,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
