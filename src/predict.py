"""Train final CatBoost models, persist artifacts, and generate submission CSVs."""

from __future__ import annotations

import argparse
import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from src.cleaning import DataCleaner, filter_training_outliers, prepare_december_inputs
from src.config import (
    DECEMBER_INPUTS_PATH,
    DECEMBER_PREDICTIONS_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    TARGET_COL,
    TEMPLATE_PATH,
    TRAIN_PATH,
    VALIDATION_PATH,
    VALIDATION_PREDICTIONS_PATH,
)
from src.features import build_december_features, build_features


def build_catboost_model() -> CatBoostRegressor:
    """Instantiate the validated CatBoost regressor configuration."""
    return CatBoostRegressor(
        iterations=800,
        learning_rate=0.05,
        depth=6,
        l2_leaf_reg=5.0,
        random_seed=RANDOM_STATE,
        verbose=0,
        thread_count=-1,
        allow_writing_files=False,
    )


def train_and_save_models(train_df: pd.DataFrame) -> dict[str, Any]:
    """Fit full-schema and December-schema CatBoost pipelines on all clean training data."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    cleaner = DataCleaner().fit(train_df)
    train_clean = cleaner.transform(filter_training_outliers(train_df))
    y_rpm = (train_clean[TARGET_COL] / train_clean["distance"]).to_numpy(dtype=float)

    # 1. Full-feature CatBoost model (45 features, for validation.csv)
    X_full = build_features(train_clean)
    full_model = build_catboost_model()
    full_model.fit(X_full, y_rpm)
    full_model_path = MODELS_DIR / "catboost_full_model.cbm"
    full_model.save_model(str(full_model_path))

    # 2. December-schema CatBoost model (42 features, no market_index, for december-chart-inputs.csv)
    X_dec = build_december_features(train_clean)
    dec_model = build_catboost_model()
    dec_model.fit(X_dec, y_rpm)
    dec_model_path = MODELS_DIR / "catboost_december_model.cbm"
    dec_model.save_model(str(dec_model_path))

    # 3. Persist cleaner and static training city coordinates
    city_coords: dict[str, tuple[float, float]] = {}
    for city_col, lat_col, lon_col in [
        ("pickup", "pickup_lat", "pickup_lon"),
        ("delivery", "delivery_lat", "delivery_lon"),
    ]:
        grouped = train_df.groupby(city_col)[[lat_col, lon_col]].first()
        for city, row in grouped.iterrows():
            city_coords[str(city)] = (float(row[lat_col]), float(row[lon_col]))

    cleaner_path = MODELS_DIR / "data_cleaner.joblib"
    joblib.dump({"cleaner": cleaner, "city_coords": city_coords}, cleaner_path)

    metadata = {
        "training_rows_raw": int(len(train_df)),
        "training_rows_clean": int(len(train_clean)),
        "target_mode": "rate_per_mile * distance",
        "full_model_path": str(full_model_path.relative_to(MODELS_DIR.parent.parent)),
        "full_feature_count": int(X_full.shape[1]),
        "full_features": list(X_full.columns),
        "december_model_path": str(dec_model_path.relative_to(MODELS_DIR.parent.parent)),
        "december_feature_count": int(X_dec.shape[1]),
        "december_features": list(X_dec.columns),
        "cleaner_path": str(cleaner_path.relative_to(MODELS_DIR.parent.parent)),
        "hyperparameters": {
            "iterations": 800,
            "learning_rate": 0.05,
            "depth": 6,
            "l2_leaf_reg": 5.0,
            "random_seed": RANDOM_STATE,
        },
    }
    with open(MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return {
        "cleaner": cleaner,
        "full_model": full_model,
        "dec_model": dec_model,
        "metadata": metadata,
    }


def load_saved_artifacts() -> dict[str, Any]:
    """Load persisted CatBoost models and DataCleaner from outputs/models/."""
    bundle = joblib.load(MODELS_DIR / "data_cleaner.joblib")
    full_model = CatBoostRegressor()
    full_model.load_model(str(MODELS_DIR / "catboost_full_model.cbm"))
    dec_model = CatBoostRegressor()
    dec_model.load_model(str(MODELS_DIR / "catboost_december_model.cbm"))
    with open(MODELS_DIR / "model_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return {
        "cleaner": bundle["cleaner"],
        "full_model": full_model,
        "dec_model": dec_model,
        "metadata": metadata,
    }


def generate_predictions(skip_train: bool = False) -> dict[str, Any]:
    """Generate validation_predictions.csv and december_predictions.csv."""
    train_df = pd.read_csv(TRAIN_PATH)
    val_df = pd.read_csv(VALIDATION_PATH)
    template_df = pd.read_csv(TEMPLATE_PATH)
    dec_inputs_df = pd.read_csv(DECEMBER_INPUTS_PATH)

    if skip_train:
        artifacts = load_saved_artifacts()
    else:
        artifacts = train_and_save_models(train_df)

    cleaner: DataCleaner = artifacts["cleaner"]
    full_model: CatBoostRegressor = artifacts["full_model"]
    dec_model: CatBoostRegressor = artifacts["dec_model"]

    # Predict 12,000 validation rows using the full-feature CatBoost model
    val_clean = cleaner.transform(val_df)
    X_val = build_features(val_clean)
    val_pred_rpm = np.asarray(full_model.predict(X_val), dtype=float)
    val_pred_rate = np.maximum(val_pred_rpm * val_clean["distance"].to_numpy(dtype=float), 1.0)

    pred_map = pd.Series(val_pred_rate, index=val_df["load_id"].astype(str))
    val_out = template_df[["load_id"]].copy()
    val_out["predicted_rate"] = np.round(val_out["load_id"].astype(str).map(pred_map).to_numpy(dtype=float), 2)
    val_out.to_csv(VALIDATION_PREDICTIONS_PATH, index=False)

    # Predict 31 December rows using ONLY december-chart-inputs.csv + static training coords
    dec_prepped = prepare_december_inputs(dec_inputs_df, train_df)
    dec_clean = cleaner.transform(dec_prepped)
    X_dec = build_december_features(dec_clean)
    dec_pred_rpm = np.asarray(dec_model.predict(X_dec), dtype=float)
    dec_pred_rate = np.maximum(dec_pred_rpm * dec_clean["distance"].to_numpy(dtype=float), 1.0)

    dec_out = dec_inputs_df.copy()
    dec_out["predicted_rate"] = np.round(dec_pred_rate, 2)
    dec_out.to_csv(DECEMBER_PREDICTIONS_PATH, index=False)

    summary = {
        "validation_predictions_path": str(VALIDATION_PREDICTIONS_PATH),
        "validation_rows": int(len(val_out)),
        "validation_min_rate": float(val_out["predicted_rate"].min()),
        "validation_median_rate": float(val_out["predicted_rate"].median()),
        "validation_mean_rate": float(val_out["predicted_rate"].mean()),
        "validation_max_rate": float(val_out["predicted_rate"].max()),
        "december_predictions_path": str(DECEMBER_PREDICTIONS_PATH),
        "december_rows": int(len(dec_out)),
        "december_min_rate": float(dec_out["predicted_rate"].min()),
        "december_median_rate": float(dec_out["predicted_rate"].median()),
        "december_mean_rate": float(dec_out["predicted_rate"].mean()),
        "december_max_rate": float(dec_out["predicted_rate"].max()),
    }
    with open(MODELS_DIR / "prediction_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train final models and generate predictions.")
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Load persisted models from outputs/models/ instead of retraining.",
    )
    args = parser.parse_args()
    res = generate_predictions(skip_train=args.skip_train)
    print(json.dumps(res, indent=2))
