"""Sales forecasting benchmarks, SHAP explainability, portable export, and holdout scoring."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

RANDOM_STATE = 42


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    return {
        "rmse": round(float(root_mean_squared_error(y_t, y_p)), 2),
        "mae": round(float(mean_absolute_error(y_t, y_p)), 2),
        "medae": round(float(median_absolute_error(y_t, y_p)), 2),
        "r2": round(float(r2_score(y_t, y_p)), 4),
    }


def _build_interaction_matrix(
    df: pd.DataFrame,
    outlet_levels: list[str],
    type_levels: list[str],
    fat_levels: list[str],
) -> tuple[np.ndarray, list[str]]:
    """Build compact design matrix with outlet-specific MRP slopes."""
    cols: list[np.ndarray] = []
    names: list[str] = []

    vis = df["ProductVisibility"].to_numpy(dtype=float)
    wt = df["Weight"].to_numpy(dtype=float)
    mrp = df["MRP"].to_numpy(dtype=float)
    cols.extend([vis, wt])
    names.extend(["ProductVisibility", "Weight"])

    oid_vals = df["OutletID"].astype(str).to_numpy()
    for oid in outlet_levels:
        ind = (oid_vals == oid).astype(float)
        cols.append(ind)
        names.append(f"OutletID={oid}")
    for oid in outlet_levels:
        ind = (oid_vals == oid).astype(float)
        cols.append(ind * mrp)
        names.append(f"MRP*{oid}")

    type_vals = df["ProductType"].astype(str).to_numpy()
    for pt in type_levels:
        cols.append((type_vals == pt).astype(float))
        names.append(f"ProductType={pt}")

    fat_vals = df["FatContent"].astype(str).to_numpy()
    for fc in fat_levels:
        cols.append((fat_vals == fc).astype(float))
        names.append(f"FatContent={fc}")

    return np.column_stack(cols), names


def run_sales_modeling(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame | None,
    models_dir: Path,
    n_splits: int = 5,
) -> tuple[dict[str, Any], dict[str, Any]]:
    models_dir.mkdir(parents=True, exist_ok=True)
    y = train_df["OutletSales"].to_numpy(dtype=float)

    num_cols = ["Weight", "ProductVisibility", "MRP", "OutletAge"]
    cat_cols = [
        "FatContent",
        "ProductType",
        "ItemCategory",
        "OutletSize",
        "LocationType",
        "OutletType",
        "OutletID",
        "MRPBand",
    ]
    X_raw = train_df[num_cols + cat_cols].copy()

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    benchmarks: list[dict[str, Any]] = []
    oof_map: dict[str, np.ndarray] = {}

    specs = [
        ("Mean Baseline", DummyRegressor(strategy="mean")),
        ("Ridge Regression", Ridge(alpha=10.0)),
        (
            "Random Forest",
            RandomForestRegressor(
                n_estimators=220,
                max_depth=7,
                min_samples_leaf=10,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
        (
            "XGBoost",
            XGBRegressor(
                n_estimators=220,
                max_depth=3,
                learning_rate=0.04,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
        (
            "LightGBM",
            LGBMRegressor(
                n_estimators=220,
                max_depth=3,
                num_leaves=8,
                learning_rate=0.04,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=RANDOM_STATE,
                verbose=-1,
            ),
        ),
    ]

    for name, est in specs:
        preds = np.zeros(len(train_df), dtype=float)
        fold_rmse = []
        for tr_idx, va_idx in kf.split(X_raw):
            pre = ColumnTransformer(
                [
                    ("num", StandardScaler(), num_cols),
                    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
                ]
            )
            pipe = Pipeline([("pre", pre), ("model", est)])
            pipe.fit(X_raw.iloc[tr_idx], y[tr_idx])
            p = np.clip(pipe.predict(X_raw.iloc[va_idx]), 0.0, None)
            preds[va_idx] = p
            fold_rmse.append(float(root_mean_squared_error(y[va_idx], p)))
        m = _metrics(y, preds)
        m["fold_rmse_std"] = round(float(np.std(fold_rmse)), 2)
        benchmarks.append({"model": name, **m})
        oof_map[name] = preds

    # Ridge with per-outlet MRP slope (best accuracy + exact portable browser inference).
    outlet_levels = sorted(train_df["OutletID"].unique().tolist())
    type_levels = sorted(train_df["ProductType"].unique().tolist())
    fat_levels = sorted(train_df["FatContent"].unique().tolist())
    X_int, int_names = _build_interaction_matrix(train_df, outlet_levels, type_levels, fat_levels)

    preds_int = np.zeros(len(train_df), dtype=float)
    fold_rmse_int = []
    for tr_idx, va_idx in kf.split(X_int):
        sc = StandardScaler()
        m_int = Ridge(alpha=5.0)
        m_int.fit(sc.fit_transform(X_int[tr_idx]), y[tr_idx])
        p = np.clip(m_int.predict(sc.transform(X_int[va_idx])), 0.0, None)
        preds_int[va_idx] = p
        fold_rmse_int.append(float(root_mean_squared_error(y[va_idx], p)))

    int_metrics = _metrics(y, preds_int)
    int_metrics["fold_rmse_std"] = round(float(np.std(fold_rmse_int)), 2)
    benchmarks.append({"model": "Ridge (Outlet x MRP)", **int_metrics})
    oof_map["Ridge (Outlet x MRP)"] = preds_int

    # Sort best -> baseline by RMSE for display.
    benchmarks.sort(key=lambda r: r["rmse"])

    # Residual spread per outlet (for calibrated 80% prediction intervals in browser).
    residuals = y - preds_int
    outlet_residual_std: dict[str, float] = {}
    outlet_mean_sales: dict[str, float] = {}
    for oid in outlet_levels:
        mask = (train_df["OutletID"] == oid).to_numpy()
        outlet_residual_std[oid] = round(float(np.std(residuals[mask])), 2)
        outlet_mean_sales[oid] = round(float(np.mean(y[mask])), 2)

    # Fit final portable Ridge (Outlet x MRP) on full training set.
    final_scaler = StandardScaler()
    final_ridge = Ridge(alpha=5.0)
    X_int_scaled = final_scaler.fit_transform(X_int)
    final_ridge.fit(X_int_scaled, y)

    # Convert standardized coefficients back into raw feature units so JS is a direct dot product!
    raw_coefs = final_ridge.coef_ / final_scaler.scale_
    raw_intercept = float(
        final_ridge.intercept_ - np.sum((final_ridge.coef_ * final_scaler.mean_) / final_scaler.scale_)
    )

    portable_model = {
        "model_name": "Ridge (Outlet x MRP)",
        "intercept": round(raw_intercept, 6),
        "outlet_levels": outlet_levels,
        "type_levels": type_levels,
        "fat_levels": fat_levels,
        "coefficients": {name: round(float(c), 6) for name, c in zip(int_names, raw_coefs)},
        "outlet_residual_std": outlet_residual_std,
        "outlet_mean_sales": outlet_mean_sales,
        "cv_metrics": int_metrics,
        "outlet_meta": {
            str(oid): {
                "outlet_type": str(g["OutletType"].iloc[0]),
                "location_type": str(g["LocationType"].iloc[0]),
                "outlet_size": str(g["OutletSize"].iloc[0]),
                "mean_visibility": round(float(g["ProductVisibility"].mean()), 5),
                "establishment_year": int(g["EstablishmentYear"].iloc[0]),
            }
            for oid, g in train_df.groupby("OutletID")
        },
    }
    (models_dir / "sales_model.json").write_text(
        json.dumps(portable_model, indent=2), encoding="utf-8"
    )
    joblib.dump(
        {"scaler": final_scaler, "model": final_ridge, "features": int_names},
        models_dir / "sales_ridge.joblib",
    )

    # Held-out SHAP drivers on XGBoost (first fold).
    tr_idx, va_idx = next(kf.split(X_raw))
    pre_s = ColumnTransformer(
        [
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )
    xgb_s = XGBRegressor(
        n_estimators=220,
        max_depth=3,
        learning_rate=0.04,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    X_tr_s = pre_s.fit_transform(X_raw.iloc[tr_idx])
    X_va_s = pre_s.transform(X_raw.iloc[va_idx])
    xgb_s.fit(X_tr_s, y[tr_idx])
    xgb_s.save_model(str(models_dir / "sales_xgb.ubj"))

    feat_names = [
        n.replace("num__", "").replace("cat__", "") for n in pre_s.get_feature_names_out()
    ]
    X_va_df = pd.DataFrame(X_va_s, columns=feat_names)
    explainer = shap.TreeExplainer(xgb_s)
    shap_values = explainer(X_va_df)
    mean_abs = np.abs(shap_values.values).mean(axis=0)
    top_idx = np.argsort(mean_abs)[::-1][:12]
    shap_top = [
        {"feature": feat_names[i], "mean_abs_shap": round(float(mean_abs[i]), 2)}
        for i in top_idx
    ]

    # Sample actual vs predicted scatter points for the web chart.
    stride_idx = np.linspace(0, len(train_df) - 1, min(360, len(train_df)), dtype=int)
    scatter_sample = [
        {
            "actual": round(float(y[i]), 1),
            "predicted": round(float(preds_int[i]), 1),
            "outlet_id": str(train_df.iloc[i]["OutletID"]),
            "outlet_type": str(train_df.iloc[i]["OutletType"]),
            "mrp": round(float(train_df.iloc[i]["MRP"]), 2),
        }
        for i in stride_idx
    ]

    # Score holdout test set if provided.
    test_preds_df = None
    if test_df is not None:
        X_te_int, _ = _build_interaction_matrix(test_df, outlet_levels, type_levels, fat_levels)
        te_preds = np.clip(final_ridge.predict(final_scaler.transform(X_te_int)), 0.0, None)
        test_preds_df = test_df[["ProductID", "OutletID", "ProductType", "MRP", "OutletType"]].copy()
        test_preds_df["PredictedSales"] = np.round(te_preds, 2)

    results = {
        "cv_strategy": f"{n_splits}-Fold Cross-Validation",
        "random_state": RANDOM_STATE,
        "best_model": benchmarks[0]["model"],
        "benchmarks": benchmarks,
        "shap_top": shap_top,
        "actual_vs_predicted": scatter_sample,
        "outlet_residual_std": outlet_residual_std,
    }
    artifacts = {
        "shap_values": shap_values,
        "shap_X_df": X_va_df,
        "oof_best": preds_int,
        "y_true": y,
        "outlet_type": train_df["OutletType"].to_numpy(),
        "portable_model": portable_model,
        "test_predictions": test_preds_df,
    }
    return results, artifacts
