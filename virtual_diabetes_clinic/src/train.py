from __future__ import annotations

import os
import json
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import root_mean_squared_error, precision_score, recall_score

from src.utils import ensure_dir, save_json, save_model

@dataclass(frozen=True)
class TrainConfig:
    version: str
    seed: int = 42
    test_size: float = 0.2
    out_root: str = "model/artifacts"
    risk_threshold: float = 100.0
    alpha: float = 2.0  # used for Ridge in v0.2

def _build_pipeline(cfg: TrainConfig) -> Pipeline:
    if cfg.version == "v0.1":
        return Pipeline(steps=[("scaler", StandardScaler()), ("model", LinearRegression())])
    elif cfg.version == "v0.2":
        return Pipeline(steps=[("scaler", StandardScaler()), ("model", Ridge(alpha=cfg.alpha, random_state=cfg.seed))])
    else:
        raise ValueError(f"Unknown version: {cfg.version}")

def train(cfg: TrainConfig) -> Tuple[str, Dict]:
    ds = load_diabetes(as_frame=True)
    X = ds.frame.drop(columns=["target"])
    y = ds.frame["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg.test_size, random_state=cfg.seed
    )

    pipe = _build_pipeline(cfg)
    pipe.fit(X_train, y_train)

    y_hat_test = pipe.predict(X_test)
    rmse_test = root_mean_squared_error(y_test, y_hat_test)

    metrics = {
        "version": cfg.version,
        "seed": cfg.seed,
        "rmse_test": float(rmse_test),
        "n_train": int(X_train.shape[0]),
        "n_test": int(X_test.shape[0]),
    }

    if cfg.version == "v0.2":
        thr = cfg.risk_threshold
        y_true = (y_test >= thr).astype(int)
        y_pred_cls = (y_hat_test >= thr).astype(int)
        prec = precision_score(y_true, y_pred_cls, zero_division=0)
        rec = recall_score(y_true, y_pred_cls, zero_division=0)
        metrics.update({"risk_threshold": float(thr), "precision_at_thr": float(prec), "recall_at_thr": float(rec)})

    out_dir = os.path.join(cfg.out_root, cfg.version)
    ensure_dir(out_dir)
    save_model(out_dir, pipe)

    metadata = {"version": cfg.version, "risk_threshold": cfg.risk_threshold, "features": list(X.columns)}
    save_json(os.path.join(out_dir, "metadata.json"), metadata)
    save_json(os.path.join(out_dir, "metrics.json"), metrics)

    return out_dir, metrics

if __name__ == "__main__":
    for v in ["v0.1", "v0.2"]:
        cfg = TrainConfig(version=v)
        out, m = train(cfg)
        print(f"Trained {v} -> {out}\n{json.dumps(m, indent=2)}")
