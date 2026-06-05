"""demand-insight Steps 5/7 — advanced model via Walk-Forward (functional).

Fits the advanced model (LightGBM if available, else leakage-safe ridge) on the
leakage-safe features with an expanding-window Walk-Forward backtest (gap=lead_time,
step=horizon), produces bootstrapped prediction intervals, compares against the
baseline (baseline_metrics.json) using the 3-stage adoption rule, and writes
backtest_iter_001.csv + state.best_model.

3-stage adoption (rules/demand-forecast.md §1.2):
  advanced < baseline*0.95          → adopt (success)
  baseline*0.95 <= advanced < base  → adopt with warning (marginal)
  advanced >= baseline              → DO NOT adopt (error → G1 switch / baseline / abort)

Usage:
    python advanced_model.py input.json [--features features_train.parquet]
"""
from __future__ import annotations

import os
import sys
import json
import argparse

import numpy as np
import pandas as pd

from importlib import import_module


def _bl():
    """Reuse metric/fold helpers from baseline.py (same directory)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    return import_module("baseline")


def fit_predict(Xtr, ytr, Xte, seed=42):
    try:
        import lightgbm as lgb
        m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, random_state=seed, n_jobs=-1, verbose=-1)
        m.fit(Xtr, ytr)
        return np.clip(m.predict(Xte), 0, None), "lightgbm"
    except Exception:
        Xb = np.column_stack([np.ones(len(Xtr)), Xtr])
        A = Xb.T @ Xb + 1.0 * np.eye(Xb.shape[1])
        coef = np.linalg.solve(A, Xb.T @ ytr)
        Xteb = np.column_stack([np.ones(len(Xte)), Xte])
        return np.clip(Xteb @ coef, 0, None), "ridge"


def main():
    ap = argparse.ArgumentParser(description="demand-insight advanced model")
    ap.add_argument("input")
    ap.add_argument("--features", default="features_train.parquet")
    ap.add_argument("--out", default="backtest_iter_001.csv")
    a = ap.parse_args()
    B = _bl()
    cfg = json.load(open(a.input, encoding="utf-8"))
    ds = cfg["data_source"]
    date_col, tgt = ds["time_column"], ds["target_column"]
    group_cols = ds.get("id_columns") or []
    horizon = int(cfg.get("horizon", 7))
    lt = cfg.get("lead_time", 0)
    gap = lt if isinstance(lt, int) else (lt or {}).get("default", 0)
    bk = cfg.get("business_kpi", {})
    sp, ep = bk.get("shortage_penalty", 5.0), bk.get("excess_penalty", 1.0)
    seed = int(cfg.get("random_seed", 42))

    df = B.read_table(a.features)
    if df is None:
        print("ERROR: features table not found; run features.py first", file=sys.stderr); sys.exit(2)
    df[date_col] = pd.to_datetime(df[date_col])
    exclude = set([date_col, tgt] + group_cols)
    feats = [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]
    folds = B.wf_folds(df[date_col], horizon, gap)
    if not folds:
        print("ERROR: not enough data for Walk-Forward", file=sys.stderr); sys.exit(2)

    rng = np.random.default_rng(seed)
    rows = []
    ys, ps = [], []
    kind = "ridge"
    for fi, (train_end, test_dates) in enumerate(folds):
        tr = df[df[date_col] <= train_end].dropna(subset=feats + [tgt])
        te = df[df[date_col].isin(test_dates)].dropna(subset=feats + [tgt])
        if len(tr) < 20 or len(te) == 0:
            continue
        pred, kind = fit_predict(tr[feats].to_numpy(float), tr[tgt].to_numpy(float),
                                 te[feats].to_numpy(float), seed)
        resid_std = float(np.std(tr[tgt].to_numpy(float) - fit_predict(
            tr[feats].to_numpy(float), tr[tgt].to_numpy(float), tr[feats].to_numpy(float), seed)[0])) or 1.0
        draws = rng.normal(0, resid_std, size=(200, len(pred)))
        samples = np.clip(pred[None, :] + draws, 0, None)
        lo, hi = np.percentile(samples, 5, axis=0), np.percentile(samples, 95, axis=0)
        y = te[tgt].to_numpy(float)
        ys.append(y); ps.append(pred)
        for j in range(len(te)):
            rows.append({"fold": fi, "date": str(te[date_col].iloc[j]),
                         "actual": float(y[j]), "forecast": float(pred[j]),
                         "lo_5": float(lo[j]), "hi_95": float(hi[j])})

    bt = pd.DataFrame(rows)
    bt.to_csv(a.out, index=False)
    y = np.concatenate(ys); p = np.concatenate(ps)
    cov = float(((bt["actual"] >= bt["lo_5"]) & (bt["actual"] <= bt["hi_95"]).astype(bool)).mean())
    adv = {"name": f"advanced_{kind}", "MAPE": round(B.mape(y, p), 3), "RMSE": round(B.rmse(y, p), 3),
           "asymmetric_cost": round(B.asym_cost(y, p, sp, ep), 3), "interval_coverage": round(cov, 3),
           "n_features": len(feats), "folds": len(folds)}

    # 3-stage adoption vs baseline
    base = {}
    if os.path.exists("baseline_metrics.json"):
        base = (json.load(open("baseline_metrics.json", encoding="utf-8")).get("best_metrics") or {})
    bmape = base.get("MAPE")
    if bmape is not None and bmape == bmape and adv["MAPE"] == adv["MAPE"]:
        if adv["MAPE"] < bmape * 0.95:
            adv["adoption"] = "adopt"
        elif adv["MAPE"] < bmape:
            adv["adoption"] = "adopt_marginal"; adv["warning"] = "improvement < 5%"
        else:
            adv["adoption"] = "reject"; adv["warning"] = "advanced >= baseline → G1 switch / baseline / abort"
    else:
        adv["adoption"] = "unknown(baseline missing)"

    try:
        state = json.load(open("state.json", encoding="utf-8")) if os.path.exists("state.json") else {"iteration": 0}
        state["best_model"] = adv
        state["step"] = "error_analysis"
        json.dump(state, open("state.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    except Exception:
        pass

    print(f"advanced model: {adv['name']} over {len(folds)} folds")
    print(f"  MAPE={adv['MAPE']} RMSE={adv['RMSE']} cost={adv['asymmetric_cost']} coverage={adv['interval_coverage']}")
    print(f"  baseline MAPE={bmape}  -> adoption: {adv['adoption']} {adv.get('warning','')}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
