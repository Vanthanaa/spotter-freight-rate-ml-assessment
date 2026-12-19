"""Temporal validation, model benchmarking, and model selection pipeline."""

from __future__ import annotations

import argparse
import json
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.cleaning import DataCleaner, RPM_MAX_CLEAN, RPM_MIN_CLEAN, filter_training_outliers, prepare_december_inputs
from src.config import DECEMBER_INPUTS_PATH, METRICS_DIR, RANDOM_STATE, TARGET_COL, TRAIN_PATH
from src.features import build_december_features, build_features


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute standard regression evaluation metrics."""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mape_pct": float(mean_absolute_percentage_error(y_true, y_pred) * 100.0),
        "r2": float(r2_score(y_true, y_pred)),
    }


def make_model_factories() -> dict[str, Callable[[], Any]]:
    """Return candidate regression model builders with sensible, well-regularized hyperparameters."""
    return {
        "Ridge": lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=25.0, random_state=RANDOM_STATE)),
            ]
        ),
        "HistGradientBoosting": lambda: HistGradientBoostingRegressor(
            max_iter=450,
            learning_rate=0.05,
            max_leaf_nodes=45,
            min_samples_leaf=30,
            l2_regularization=2.0,
            random_state=RANDOM_STATE,
        ),
        "LightGBM": lambda: LGBMRegressor(
            n_estimators=600,
            learning_rate=0.04,
            num_leaves=45,
            min_child_samples=35,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.85,
            reg_alpha=1.0,
            reg_lambda=2.0,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        ),
        "XGBoost": lambda: XGBRegressor(
            n_estimators=600,
            learning_rate=0.04,
            max_depth=6,
            min_child_weight=25,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=1.0,
            reg_lambda=3.0,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=0,
        ),
        "CatBoost": lambda: CatBoostRegressor(
            iterations=800,
            learning_rate=0.05,
            depth=6,
            l2_leaf_reg=5.0,
            random_seed=RANDOM_STATE,
            verbose=0,
            thread_count=-1,
            allow_writing_files=False,
        ),
    }


def fit_predict_fold(
    model_builder: Callable[[], Any],
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    target_mode: str = "rpm",
    include_quote_signal: bool = False,
    feature_builder: Callable[[pd.DataFrame], pd.DataFrame] = build_features,
) -> tuple[np.ndarray, Any, list[str]]:
    """Clean, engineer features, fit on clean train fold, and predict posted_rate on val_df."""
    cleaner = DataCleaner().fit(train_df)
    tr_clean_feat = cleaner.transform(filter_training_outliers(train_df))
    va_feat_df = cleaner.transform(val_df)

    X_tr = feature_builder(tr_clean_feat)
    X_va = feature_builder(va_feat_df)

    if include_quote_signal:
        X_tr["quote_signal"] = train_df.loc[tr_clean_feat.index, "quote_signal"].astype(float)
        X_va["quote_signal"] = val_df["quote_signal"].astype(float)

    if target_mode == "rpm":
        y_tr = (tr_clean_feat[TARGET_COL] / tr_clean_feat["distance"]).to_numpy()
    else:
        y_tr = tr_clean_feat[TARGET_COL].to_numpy()

    model = model_builder()
    model.fit(X_tr, y_tr)
    raw_pred = np.asarray(model.predict(X_va), dtype=float)

    if target_mode == "rpm":
        pred_rate = raw_pred * va_feat_df["distance"].to_numpy(dtype=float)
    else:
        pred_rate = raw_pred

    pred_rate = np.maximum(pred_rate, 1.0)
    return pred_rate, model, list(X_tr.columns)


def evaluate_temporal_cv() -> dict[str, Any]:
    """Run expanding-window temporal CV and 2-month holdout benchmarking."""
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(TRAIN_PATH)
    df["date_dt"] = pd.to_datetime(df["date"])
    df["month"] = df["date_dt"].dt.month

    factories = make_model_factories()
    expanding_months = [6, 7, 8, 9, 10]

    # Store per-fold OOF predictions per model for clean & unfiltered evaluation and ensemble optimization
    oof_preds: dict[str, list[np.ndarray]] = {name: [] for name in factories}
    oof_y_true: list[np.ndarray] = []
    oof_clean_mask: list[np.ndarray] = []
    oof_distances: list[np.ndarray] = []
    oof_months: list[np.ndarray] = []

    fold_records: list[dict[str, Any]] = []

    for val_month in expanding_months:
        tr_fold = df[df["month"] < val_month].copy()
        va_fold = df[df["month"] == val_month].copy()

        y_va = va_fold[TARGET_COL].to_numpy(dtype=float)
        rpm_va = y_va / va_fold["distance"].to_numpy(dtype=float)
        clean_mask = (rpm_va >= RPM_MIN_CLEAN) & (rpm_va <= RPM_MAX_CLEAN)

        oof_y_true.append(y_va)
        oof_clean_mask.append(clean_mask)
        oof_distances.append(va_fold["distance"].to_numpy(dtype=float))
        oof_months.append(va_fold["month"].to_numpy())

        fold_preds: dict[str, np.ndarray] = {}
        for name, builder in factories.items():
            pred, _, _ = fit_predict_fold(builder, tr_fold, va_fold, target_mode="rpm")
            fold_preds[name] = pred
            oof_preds[name].append(pred)

            m_clean = compute_metrics(y_va[clean_mask], pred[clean_mask])
            m_unfilt = compute_metrics(y_va, pred)
            fold_records.append(
                {
                    "model": name,
                    "val_month": f"2025-{val_month:02d}",
                    "clean_mae": m_clean["mae"],
                    "clean_rmse": m_clean["rmse"],
                    "clean_mape_pct": m_clean["mape_pct"],
                    "clean_r2": m_clean["r2"],
                    "unfiltered_mae": m_unfilt["mae"],
                    "unfiltered_rmse": m_unfilt["rmse"],
                    "unfiltered_r2": m_unfilt["r2"],
                }
            )

        # Equal-weight Top-3 GBDT Ensemble on this fold
        ens_pred = (
            fold_preds["LightGBM"] + fold_preds["XGBoost"] + fold_preds["CatBoost"]
        ) / 3.0
        m_clean = compute_metrics(y_va[clean_mask], ens_pred[clean_mask])
        m_unfilt = compute_metrics(y_va, ens_pred)
        fold_records.append(
            {
                "model": "Ensemble_LGB_XGB_CAT",
                "val_month": f"2025-{val_month:02d}",
                "clean_mae": m_clean["mae"],
                "clean_rmse": m_clean["rmse"],
                "clean_mape_pct": m_clean["mape_pct"],
                "clean_r2": m_clean["r2"],
                "unfiltered_mae": m_unfilt["mae"],
                "unfiltered_rmse": m_unfilt["rmse"],
                "unfiltered_r2": m_unfilt["r2"],
            }
        )

    # Concatenate OOF arrays
    y_oof = np.concatenate(oof_y_true)
    mask_oof = np.concatenate(oof_clean_mask)
    dist_oof = np.concatenate(oof_distances)
    months_oof = np.concatenate(oof_months)

    oof_concat: dict[str, np.ndarray] = {name: np.concatenate(preds) for name, preds in oof_preds.items()}
    oof_concat["Ensemble_LGB_XGB_CAT"] = (
        oof_concat["LightGBM"] + oof_concat["XGBoost"] + oof_concat["CatBoost"]
    ) / 3.0

    # Aggregate Expanding CV summary
    fold_df = pd.DataFrame(fold_records)
    cv_summary: list[dict[str, Any]] = []
    for model_name in list(factories.keys()) + ["Ensemble_LGB_XGB_CAT"]:
        pred_oof = oof_concat[model_name]
        m_clean_oof = compute_metrics(y_oof[mask_oof], pred_oof[mask_oof])
        m_unfilt_oof = compute_metrics(y_oof, pred_oof)
        sub_f = fold_df[fold_df["model"] == model_name]
        cv_summary.append(
            {
                "model": model_name,
                "cv_mean_clean_mae": float(sub_f["clean_mae"].mean()),
                "cv_mean_clean_rmse": float(sub_f["clean_rmse"].mean()),
                "cv_mean_clean_mape_pct": float(sub_f["clean_mape_pct"].mean()),
                "cv_mean_clean_r2": float(sub_f["clean_r2"].mean()),
                "cv_mean_unfiltered_mae": float(sub_f["unfiltered_mae"].mean()),
                "cv_mean_unfiltered_rmse": float(sub_f["unfiltered_rmse"].mean()),
                "oof_clean_mae": m_clean_oof["mae"],
                "oof_clean_rmse": m_clean_oof["rmse"],
                "oof_clean_r2": m_clean_oof["r2"],
                "oof_unfiltered_mae": m_unfilt_oof["mae"],
                "oof_unfiltered_rmse": m_unfilt_oof["rmse"],
            }
        )

    # Protocol 2: 2-Month Out-of-Time Holdout (Train Jan-Aug -> Validate Sep-Oct)
    tr_2m = df[df["month"] <= 8].copy()
    va_2m = df[df["month"] >= 9].copy()
    y_2m = va_2m[TARGET_COL].to_numpy(dtype=float)
    rpm_2m = y_2m / va_2m["distance"].to_numpy(dtype=float)
    clean_2m = (rpm_2m >= RPM_MIN_CLEAN) & (rpm_2m <= RPM_MAX_CLEAN)

    holdout_2m_preds: dict[str, np.ndarray] = {}
    holdout_2m_results: list[dict[str, Any]] = []
    feature_names: list[str] = []
    best_single_model_obj = None

    for name, builder in factories.items():
        pred_2m, model_obj, feat_cols = fit_predict_fold(builder, tr_2m, va_2m, target_mode="rpm")
        holdout_2m_preds[name] = pred_2m
        feature_names = feat_cols
        if name == "LightGBM":
            best_single_model_obj = model_obj
        m_c = compute_metrics(y_2m[clean_2m], pred_2m[clean_2m])
        m_u = compute_metrics(y_2m, pred_2m)
        holdout_2m_results.append(
            {
                "model": name,
                "holdout_clean_mae": m_c["mae"],
                "holdout_clean_rmse": m_c["rmse"],
                "holdout_clean_mape_pct": m_c["mape_pct"],
                "holdout_clean_r2": m_c["r2"],
                "holdout_unfiltered_mae": m_u["mae"],
                "holdout_unfiltered_rmse": m_u["rmse"],
            }
        )

    ens_2m = (
        holdout_2m_preds["LightGBM"] + holdout_2m_preds["XGBoost"] + holdout_2m_preds["CatBoost"]
    ) / 3.0
    m_c_ens = compute_metrics(y_2m[clean_2m], ens_2m[clean_2m])
    m_u_ens = compute_metrics(y_2m, ens_2m)
    holdout_2m_results.append(
        {
            "model": "Ensemble_LGB_XGB_CAT",
            "holdout_clean_mae": m_c_ens["mae"],
            "holdout_clean_rmse": m_c_ens["rmse"],
            "holdout_clean_mape_pct": m_c_ens["mape_pct"],
            "holdout_clean_r2": m_c_ens["r2"],
            "holdout_unfiltered_mae": m_u_ens["mae"],
            "holdout_unfiltered_rmse": m_u_ens["rmse"],
        }
    )

    # Ablations on 2-month holdout (Direct target vs RPM target, and Trap quote_signal)
    pred_direct, _, _ = fit_predict_fold(factories["LightGBM"], tr_2m, va_2m, target_mode="direct")
    pred_trap, _, _ = fit_predict_fold(
        factories["LightGBM"], tr_2m, va_2m, target_mode="rpm", include_quote_signal=True
    )
    ablation_results = {
        "lgbm_rpm_target_clean_features": compute_metrics(y_2m[clean_2m], holdout_2m_preds["LightGBM"][clean_2m]),
        "lgbm_direct_posted_rate_target": compute_metrics(y_2m[clean_2m], pred_direct[clean_2m]),
        "lgbm_with_quote_signal_trap": compute_metrics(y_2m[clean_2m], pred_trap[clean_2m]),
    }

    cv_df = pd.DataFrame(cv_summary).merge(pd.DataFrame(holdout_2m_results), on="model")
    cv_df = cv_df.sort_values("cv_mean_clean_mae", ascending=True).reset_index(drop=True)
    best_model_name = str(cv_df.iloc[0]["model"])

    # Save tables and JSON
    cv_df.to_csv(METRICS_DIR / "model_comparison.csv", index=False)
    fold_df.to_csv(METRICS_DIR / "expanding_cv_folds.csv", index=False)

    # Feature importances from LightGBM on 2-month holdout
    feat_imp = []
    if best_single_model_obj is not None and hasattr(best_single_model_obj, "feature_importances_"):
        imps = best_single_model_obj.feature_importances_
        imp_df = pd.DataFrame({"feature": feature_names, "importance": imps}).sort_values(
            "importance", ascending=False
        )
        feat_imp = imp_df.head(15).to_dict(orient="records")

        fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150)
        top_imp = imp_df.head(15).iloc[::-1]
        ax.barh(top_imp["feature"], top_imp["importance"], color="#064A56")
        ax.set_title("Top 15 Feature Importances (LightGBM Split Count)", loc="left", fontweight="bold")
        ax.set_xlabel("Importance (Splits)")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(METRICS_DIR / "feature_importance.png", bbox_inches="tight")
        plt.close(fig)

    # Plot 1: Model comparison bar chart
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=150)
    plot_df = cv_df.sort_values("cv_mean_clean_mae", ascending=True)
    colors = ["#064A56" if m == best_model_name else "#6C8E96" for m in plot_df["model"]]
    axes[0].barh(plot_df["model"], plot_df["cv_mean_clean_mae"], color=colors)
    axes[0].set_title("Expanding Temporal CV: Mean Clean MAE ($)", loc="left", fontweight="bold")
    axes[0].set_xlabel("MAE ($)")
    axes[0].invert_yaxis()
    axes[0].spines[["top", "right"]].set_visible(False)

    axes[1].barh(plot_df["model"], plot_df["cv_mean_clean_rmse"], color=colors)
    axes[1].set_title("Expanding Temporal CV: Mean Clean RMSE ($)", loc="left", fontweight="bold")
    axes[1].set_xlabel("RMSE ($)")
    axes[1].invert_yaxis()
    axes[1].spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(METRICS_DIR / "model_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Residual diagnostics for best model on OOF clean rows
    best_oof = oof_concat[best_model_name]
    res_clean = y_oof[mask_oof] - best_oof[mask_oof]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=150)
    idx_sample = np.random.default_rng(RANDOM_STATE).choice(
        len(res_clean), size=min(4000, len(res_clean)), replace=False
    )
    axes[0].scatter(best_oof[mask_oof][idx_sample], y_oof[mask_oof][idx_sample], alpha=0.2, s=8, color="#064A56")
    max_val = float(max(y_oof[mask_oof].max(), best_oof[mask_oof].max()))
    axes[0].plot([0, max_val], [0, max_val], "r--", lw=1.2)
    axes[0].set_title(f"{best_model_name}: OOF Predicted vs Actual ($)", loc="left", fontweight="bold")
    axes[0].set_xlabel("Predicted Rate ($)")
    axes[0].set_ylabel("Actual Posted Rate ($)")
    axes[0].spines[["top", "right"]].set_visible(False)

    axes[1].hist(np.clip(res_clean, -300, 300), bins=60, color="#2A9D8F", alpha=0.85)
    axes[1].axvline(0, color="black", linestyle="--", lw=1)
    axes[1].set_title(f"{best_model_name}: OOF Clean Residual Distribution ($)", loc="left", fontweight="bold")
    axes[1].set_xlabel("Actual - Predicted ($)")
    axes[1].set_ylabel("Load Count")
    axes[1].spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(METRICS_DIR / "residual_analysis.png", bbox_inches="tight")
    plt.close(fig)

    summary = {
        "best_model": best_model_name,
        "expanding_cv_folds": [f"2025-{m:02d}" for m in expanding_months],
        "model_comparison": cv_df.to_dict(orient="records"),
        "per_fold_metrics": fold_records,
        "ablation_2m_holdout_clean": ablation_results,
        "top_15_features_lgbm": feat_imp,
        "n_features": len(feature_names),
    }
    with open(METRICS_DIR / "model_comparison.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def evaluate_december_cv() -> dict[str, Any]:
    """Evaluate the December-schema CatBoost model using the same temporal CV folds.

    Uses only features legitimately derivable from december-chart-inputs.csv plus
    static training city coordinates (42 features; excludes market_index and quote_signal).
    Compares against the previously saved full-feature CatBoost benchmark (45 features).
    """
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(TRAIN_PATH)
    df["date_dt"] = pd.to_datetime(df["date"])
    df["month"] = df["date_dt"].dt.month

    catboost_builder = make_model_factories()["CatBoost"]
    expanding_months = [6, 7, 8, 9, 10]

    fold_records: list[dict[str, Any]] = []
    oof_preds: list[np.ndarray] = []
    oof_y_true: list[np.ndarray] = []
    oof_clean_mask: list[np.ndarray] = []
    feature_names: list[str] = []

    for val_month in expanding_months:
        tr_fold = df[df["month"] < val_month].copy()
        va_fold = df[df["month"] == val_month].copy()

        y_va = va_fold[TARGET_COL].to_numpy(dtype=float)
        rpm_va = y_va / va_fold["distance"].to_numpy(dtype=float)
        clean_mask = (rpm_va >= RPM_MIN_CLEAN) & (rpm_va <= RPM_MAX_CLEAN)

        pred, _, feature_names = fit_predict_fold(
            catboost_builder,
            tr_fold,
            va_fold,
            target_mode="rpm",
            feature_builder=build_december_features,
        )
        oof_preds.append(pred)
        oof_y_true.append(y_va)
        oof_clean_mask.append(clean_mask)

        m_clean = compute_metrics(y_va[clean_mask], pred[clean_mask])
        m_unfilt = compute_metrics(y_va, pred)
        fold_records.append(
            {
                "model": "CatBoost_December_Schema",
                "val_month": f"2025-{val_month:02d}",
                "clean_mae": m_clean["mae"],
                "clean_rmse": m_clean["rmse"],
                "clean_mape_pct": m_clean["mape_pct"],
                "clean_r2": m_clean["r2"],
                "unfiltered_mae": m_unfilt["mae"],
                "unfiltered_rmse": m_unfilt["rmse"],
                "unfiltered_r2": m_unfilt["r2"],
            }
        )

    y_oof = np.concatenate(oof_y_true)
    mask_oof = np.concatenate(oof_clean_mask)
    pred_oof = np.concatenate(oof_preds)
    fold_df = pd.DataFrame(fold_records)
    m_clean_oof = compute_metrics(y_oof[mask_oof], pred_oof[mask_oof])
    m_unfilt_oof = compute_metrics(y_oof, pred_oof)

    # 2-month holdout (Jan-Aug -> Sep-Oct) for December-schema CatBoost
    tr_2m = df[df["month"] <= 8].copy()
    va_2m = df[df["month"] >= 9].copy()
    y_2m = va_2m[TARGET_COL].to_numpy(dtype=float)
    rpm_2m = y_2m / va_2m["distance"].to_numpy(dtype=float)
    clean_2m = (rpm_2m >= RPM_MIN_CLEAN) & (rpm_2m <= RPM_MAX_CLEAN)

    pred_2m, _, _ = fit_predict_fold(
        catboost_builder,
        tr_2m,
        va_2m,
        target_mode="rpm",
        feature_builder=build_december_features,
    )
    m_c_2m = compute_metrics(y_2m[clean_2m], pred_2m[clean_2m])
    m_u_2m = compute_metrics(y_2m, pred_2m)

    dec_summary = {
        "model": "CatBoost_December_Schema",
        "n_features": len(feature_names),
        "feature_note": "Strictly excludes market_index, daily_market_index, mi_load_deviation, and quote_signal",
        "cv_mean_clean_mae": float(fold_df["clean_mae"].mean()),
        "cv_mean_clean_rmse": float(fold_df["clean_rmse"].mean()),
        "cv_mean_clean_mape_pct": float(fold_df["clean_mape_pct"].mean()),
        "cv_mean_clean_r2": float(fold_df["clean_r2"].mean()),
        "cv_mean_unfiltered_mae": float(fold_df["unfiltered_mae"].mean()),
        "cv_mean_unfiltered_rmse": float(fold_df["unfiltered_rmse"].mean()),
        "oof_clean_mae": m_clean_oof["mae"],
        "oof_clean_rmse": m_clean_oof["rmse"],
        "oof_clean_r2": m_clean_oof["r2"],
        "oof_unfiltered_mae": m_unfilt_oof["mae"],
        "oof_unfiltered_rmse": m_unfilt_oof["rmse"],
        "holdout_clean_mae": m_c_2m["mae"],
        "holdout_clean_rmse": m_c_2m["rmse"],
        "holdout_clean_mape_pct": m_c_2m["mape_pct"],
        "holdout_clean_r2": m_c_2m["r2"],
        "holdout_unfiltered_mae": m_u_2m["mae"],
        "holdout_unfiltered_rmse": m_u_2m["rmse"],
    }

    # Load previously saved full-feature CatBoost metrics for direct comparison
    full_catboost = None
    full_comp_path = METRICS_DIR / "model_comparison.json"
    if full_comp_path.is_file():
        with open(full_comp_path, "r", encoding="utf-8") as f:
            full_data = json.load(f)
        for row in full_data.get("model_comparison", []):
            if row.get("model") == "CatBoost":
                full_catboost = {
                    **row,
                    "n_features": full_data.get("n_features", 45),
                    "feature_note": "Full validation schema (includes market_index features; excludes quote_signal)",
                }
                break

    # Preview December 1-31 curve when fit on full train-test.csv (in memory only)
    dec_raw = pd.read_csv(DECEMBER_INPUTS_PATH)
    dec_prepped = prepare_december_inputs(dec_raw, df)
    dec_preview_pred, _, _ = fit_predict_fold(
        catboost_builder,
        df,
        dec_prepped,
        target_mode="rpm",
        feature_builder=build_december_features,
    )
    dec_preview = {
        "min_predicted_rate": float(dec_preview_pred.min()),
        "max_predicted_rate": float(dec_preview_pred.max()),
        "mean_predicted_rate": float(dec_preview_pred.mean()),
        "median_predicted_rate": float(np.median(dec_preview_pred)),
        "daily_preview": [
            {"date": str(d), "predicted_rate": round(float(r), 2)}
            for d, r in zip(dec_raw["date"], dec_preview_pred)
        ],
    }

    output = {
        "december_model": dec_summary,
        "full_feature_catboost_reference": full_catboost,
        "comparison_note": (
            "Feature sets differ: CatBoost (full schema) uses 45 features including market_index, "
            "daily_market_index, and mi_load_deviation, whereas CatBoost_December_Schema uses 42 "
            "features strictly derivable from december-chart-inputs.csv and static training city coordinates."
        ),
        "expanding_cv_folds": [f"2025-{m:02d}" for m in expanding_months],
        "per_fold_metrics": fold_records,
        "december_curve_preview": dec_preview,
    }

    fold_df.to_csv(METRICS_DIR / "december_cv_folds.csv", index=False)
    with open(METRICS_DIR / "december_model_comparison.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate freight rate models.")
    parser.add_argument(
        "--mode",
        choices=["full", "december"],
        default="full",
        help="Run full-feature 6-model benchmark ('full') or December-schema CatBoost CV ('december').",
    )
    args = parser.parse_args()

    if args.mode == "december":
        dec_res = evaluate_december_cv()
        print("=== December-Schema CatBoost Expanding Temporal CV ===")
        print(pd.DataFrame(dec_res["per_fold_metrics"]).to_string(index=False))
        print("\n=== Summary vs. Full-Feature CatBoost (Different Feature Sets) ===")
        rows = [dec_res["december_model"]]
        if dec_res["full_feature_catboost_reference"] is not None:
            rows.append(dec_res["full_feature_catboost_reference"])
        print(
            pd.DataFrame(rows)[
                [
                    "model",
                    "n_features",
                    "cv_mean_clean_mae",
                    "cv_mean_clean_rmse",
                    "cv_mean_clean_r2",
                    "holdout_clean_mae",
                    "holdout_clean_rmse",
                ]
            ].to_string(index=False)
        )
        prev = dec_res["december_curve_preview"]
        print(
            f"\nDecember 1-31 Preview Range: min=${prev['min_predicted_rate']:.2f}, "
            f"max=${prev['max_predicted_rate']:.2f}, mean=${prev['mean_predicted_rate']:.2f}"
        )
    else:
        res = evaluate_temporal_cv()
        print(f"Best model selected: {res['best_model']}")
        print(
            pd.DataFrame(res["model_comparison"])[
                ["model", "cv_mean_clean_mae", "cv_mean_clean_rmse", "cv_mean_clean_r2", "holdout_clean_mae", "holdout_clean_rmse"]
            ].to_string(index=False)
        )
        print("\n2-Month Holdout Ablations (Clean):")
        print(json.dumps(res["ablation_2m_holdout_clean"], indent=2))
