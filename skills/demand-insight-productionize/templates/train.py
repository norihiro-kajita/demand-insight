"""Production training for demand-insight.

Trains the accepted model family. Uses LightGBM when available; otherwise falls
back to a leakage-safe ridge-style linear model (numpy lstsq) so the pipeline and
tests run without heavy dependencies. Fixes the random seed and saves the model
plus the in-sample residual scale (for bootstrap intervals at predict time).
"""
from __future__ import annotations

import os
import json
import pickle
import argparse

import numpy as np
import pandas as pd

from preprocessing import preprocess
from features import build_features, feature_columns

SEED = 42


def _fit_model(X: np.ndarray, y: np.ndarray):
    try:
        import lightgbm as lgb
        model = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05,
                                  random_state=SEED, n_jobs=-1)
        model.fit(X, y)
        return ("lightgbm", model)
    except Exception:
        # leakage-safe fallback: ridge via normal equations
        Xb = np.column_stack([np.ones(len(X)), X])
        lam = 1.0
        A = Xb.T @ Xb + lam * np.eye(Xb.shape[1])
        coef = np.linalg.solve(A, Xb.T @ y)
        return ("ridge", coef)


def train(cfg: dict, out_dir: str = "models") -> dict:
    np.random.seed(SEED)
    ds = cfg["data_source"]
    date_col, target_col = ds["time_column"], ds["target_column"]
    group_cols = ds.get("id_columns") or None
    horizon = int(cfg.get("horizon", 1))

    df = pd.read_csv(ds["path"], parse_dates=[date_col])
    df = preprocess(df, date_col, target_col, group_cols)
    fp = _load_feature_plan()
    df = build_features(df, date_col, target_col, group_cols,
                        lags=fp.get("lags"), windows=fp.get("windows"), horizon=horizon)

    feats = feature_columns(df, date_col, target_col, group_cols)
    train_df = df.dropna(subset=feats + [target_col])
    X = train_df[feats].to_numpy(dtype=float)
    y = train_df[target_col].to_numpy(dtype=float)

    kind, model = _fit_model(X, y)
    resid_std = float(np.std(y - _predict_raw(kind, model, X))) if len(y) else 1.0

    os.makedirs(out_dir, exist_ok=True)
    artifact = {"kind": kind, "model": model, "features": feats,
                "resid_std": resid_std, "seed": SEED, "horizon": horizon}
    with open(os.path.join(out_dir, "model.pkl"), "wb") as f:
        pickle.dump(artifact, f)
    meta = {"kind": kind, "n_features": len(feats), "n_train": int(len(train_df)),
            "resid_std": resid_std, "seed": SEED}
    with open(os.path.join(out_dir, "model_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"trained {kind} on {len(train_df)} rows, {len(feats)} features -> {out_dir}/model.pkl")
    return artifact


def _predict_raw(kind, model, X):
    if kind == "lightgbm":
        return model.predict(X)
    Xb = np.column_stack([np.ones(len(X)), X])
    return Xb @ model


def _load_feature_plan(path="feature_plan.json") -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--out", default="models")
    a = ap.parse_args()
    with open(a.input, encoding="utf-8") as f:
        train(json.load(f), a.out)
