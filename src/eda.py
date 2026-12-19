"""Exploratory Data Analysis and Data Quality Audit for Spotter Freight Rate Assessment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    DECEMBER_INPUTS_PATH,
    EDA_DIR,
    TRAIN_PATH,
    VALIDATION_PATH,
)


def haversine_miles(
    lat1: pd.Series | np.ndarray,
    lon1: pd.Series | np.ndarray,
    lat2: pd.Series | np.ndarray,
    lon2: pd.Series | np.ndarray,
) -> np.ndarray:
    """Compute great-circle distance in statute miles."""
    r_miles = 3958.7613
    lat1_r, lon1_r, lat2_r, lon2_r = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * r_miles * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def summarize_dataset(df: pd.DataFrame, name: str) -> dict[str, Any]:
    """Compute structural and missingness summary for a DataFrame."""
    dates = pd.to_datetime(df["date"])
    summary: dict[str, Any] = {
        "name": name,
        "rows": int(len(df)),
        "cols": int(df.shape[1]),
        "columns": list(df.columns),
        "date_min": str(dates.min().date()),
        "date_max": str(dates.max().date()),
        "unique_dates": int(dates.nunique()),
        "null_counts": {k: int(v) for k, v in df.isna().sum().items() if v > 0},
        "duplicate_rows": int(df.duplicated().sum()),
        "equipment_counts": {str(k): int(v) for k, v in df["equipment"].value_counts(dropna=False).items()},
    }
    if "load_id" in df.columns:
        summary["unique_load_ids"] = int(df["load_id"].nunique())
    if "weight" in df.columns:
        w = df["weight"]
        summary["weight_non_positive"] = int((w <= 0).sum())
        summary["weight_negative"] = int((w < 0).sum())
        summary["weight_zero"] = int((w == 0).sum())
        summary["weight_min"] = float(w.min())
        summary["weight_max"] = float(w.max())
        summary["weight_median_positive"] = float(w[w > 0].median())
    if {"pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "distance"}.issubset(df.columns):
        hav = haversine_miles(
            df["pickup_lat"], df["pickup_lon"], df["delivery_lat"], df["delivery_lon"]
        )
        ratio = df["distance"] / np.maximum(hav, 1e-6)
        summary["haversine_min"] = float(hav.min())
        summary["haversine_max"] = float(hav.max())
        summary["dist_to_hav_ratio_p01"] = float(np.quantile(ratio, 0.01))
        summary["dist_to_hav_ratio_p50"] = float(np.quantile(ratio, 0.50))
        summary["dist_to_hav_ratio_p99"] = float(np.quantile(ratio, 0.99))
        summary["dist_to_hav_ratio_lt_0_9"] = int((ratio < 0.9).sum())
        summary["dist_to_hav_ratio_gt_2_0"] = int((ratio > 2.0).sum())

        # Check city -> coordinate consistency
        p_coords = df.groupby("pickup")[["pickup_lat", "pickup_lon"]].nunique()
        d_coords = df.groupby("delivery")[["delivery_lat", "delivery_lon"]].nunique()
        summary["pickup_cities_with_multiple_coords"] = int(((p_coords["pickup_lat"] > 1) | (p_coords["pickup_lon"] > 1)).sum())
        summary["delivery_cities_with_multiple_coords"] = int(((d_coords["delivery_lat"] > 1) | (d_coords["delivery_lon"] > 1)).sum())
    return summary


def run_eda() -> dict[str, Any]:
    EDA_DIR.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(TRAIN_PATH)
    val = pd.read_csv(VALIDATION_PATH)
    dec = pd.read_csv(DECEMBER_INPUTS_PATH)

    train["date_dt"] = pd.to_datetime(train["date"])
    val["date_dt"] = pd.to_datetime(val["date"])
    dec["date_dt"] = pd.to_datetime(dec["date"])

    train["rate_per_mile"] = train["posted_rate"] / train["distance"]
    train["hav_miles"] = haversine_miles(
        train["pickup_lat"], train["pickup_lon"], train["delivery_lat"], train["delivery_lon"]
    )
    train["dist_hav_ratio"] = train["distance"] / np.maximum(train["hav_miles"], 1e-6)

    val["hav_miles"] = haversine_miles(
        val["pickup_lat"], val["pickup_lon"], val["delivery_lat"], val["delivery_lon"]
    )
    val["dist_hav_ratio"] = val["distance"] / np.maximum(val["hav_miles"], 1e-6)

    # Overlap checks
    train_lanes = set(zip(train["pickup"], train["delivery"]))
    val_lanes = set(zip(val["pickup"], val["delivery"]))
    train_pickups = set(train["pickup"])
    val_pickups = set(val["pickup"])
    train_deliveries = set(train["delivery"])
    val_deliveries = set(val["delivery"])

    # Target & outlier analysis
    rpm = train["rate_per_mile"]
    rate = train["posted_rate"]
    percentiles = [0.0, 0.001, 0.005, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.995, 0.999, 1.0]
    rpm_quantiles = {f"p{p*100:.1f}": float(rpm.quantile(p)) for p in percentiles}
    rate_quantiles = {f"p{p*100:.1f}": float(rate.quantile(p)) for p in percentiles}

    # Check city coordinate anomalies in detail
    all_cities = pd.concat(
        [
            train[["pickup", "pickup_lat", "pickup_lon"]].rename(
                columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
            ),
            train[["delivery", "delivery_lat", "delivery_lon"]].rename(
                columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}
            ),
            val[["pickup", "pickup_lat", "pickup_lon"]].rename(
                columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
            ),
            val[["delivery", "delivery_lat", "delivery_lon"]].rename(
                columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}
            ),
        ],
        ignore_index=True,
    )
    city_coord_counts = all_cities.groupby("city")[["lat", "lon"]].nunique()
    inconsistent_cities = city_coord_counts[(city_coord_counts["lat"] > 1) | (city_coord_counts["lon"] > 1)].index.tolist()

    # Check correlation with target
    num_cols = [
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
        "distance",
        "hav_miles",
        "weight",
        "market_index",
        "quote_signal",
        "posted_rate",
        "rate_per_mile",
    ]
    corr_posted = train[num_cols].corr(numeric_only=True)["posted_rate"].to_dict()
    corr_rpm = train[num_cols].corr(numeric_only=True)["rate_per_mile"].to_dict()

    # Monthly summary across train + validation
    train["month"] = train["date_dt"].dt.to_period("M").astype(str)
    val["month"] = val["date_dt"].dt.to_period("M").astype(str)
    monthly_train = (
        train.groupby("month")
        .agg(
            rows=("load_id", "count"),
            mean_rate=("posted_rate", "mean"),
            median_rate=("posted_rate", "median"),
            mean_rpm=("rate_per_mile", "mean"),
            median_rpm=("rate_per_mile", "median"),
            mean_market_index=("market_index", "mean"),
            mean_quote_signal=("quote_signal", "mean"),
            null_market_index=("market_index", lambda s: int(s.isna().sum())),
            null_weight=("weight", lambda s: int(s.isna().sum())),
            neg_weight=("weight", lambda s: int((s < 0).sum())),
        )
        .reset_index()
        .to_dict(orient="records")
    )
    monthly_val = (
        val.groupby("month")
        .agg(
            rows=("load_id", "count"),
            mean_distance=("distance", "mean"),
            mean_market_index=("market_index", "mean"),
            mean_quote_signal=("quote_signal", "mean"),
            null_market_index=("market_index", lambda s: int(s.isna().sum())),
            null_weight=("weight", lambda s: int(s.isna().sum())),
            neg_weight=("weight", lambda s: int((s < 0).sum())),
        )
        .reset_index()
        .to_dict(orient="records")
    )

    # Lexington -> Fort Wayne analysis
    lfw_train = train[(train["pickup"] == "Lexington") & (train["delivery"] == "Fort Wayne")]
    lfw_val = val[(val["pickup"] == "Lexington") & (val["delivery"] == "Fort Wayne")]

    # Equipment summary
    equip_stats = (
        train.groupby("equipment")
        .agg(
            count=("load_id", "count"),
            mean_rate=("posted_rate", "mean"),
            median_rate=("posted_rate", "median"),
            mean_rpm=("rate_per_mile", "mean"),
            median_rpm=("rate_per_mile", "median"),
        )
        .reset_index()
        .to_dict(orient="records")
    )

    # Check extreme RPM anomalies (e.g., rpm > 6 or rpm < 0.8)
    rpm_gt_5 = int((rpm > 5.0).sum())
    rpm_gt_8 = int((rpm > 8.0).sum())
    rpm_lt_0_8 = int((rpm < 0.8).sum())

    # Check negative weights vs positive weights effect on rate_per_mile
    neg_w_rpm = float(train.loc[train["weight"] < 0, "rate_per_mile"].median())
    pos_w_rpm = float(train.loc[train["weight"] > 0, "rate_per_mile"].median())

    summary: dict[str, Any] = {
        "train_summary": summarize_dataset(train, "train-test"),
        "validation_summary": summarize_dataset(val, "validation"),
        "december_inputs_summary": summarize_dataset(dec, "december-chart-inputs"),
        "overlap": {
            "train_unique_pickups": len(train_pickups),
            "val_unique_pickups": len(val_pickups),
            "unseen_val_pickups": sorted(val_pickups - train_pickups),
            "train_unique_deliveries": len(train_deliveries),
            "val_unique_deliveries": len(val_deliveries),
            "unseen_val_deliveries": sorted(val_deliveries - train_deliveries),
            "train_unique_lanes": len(train_lanes),
            "val_unique_lanes": len(val_lanes),
            "unseen_val_lanes_count": len(val_lanes - train_lanes),
        },
        "inconsistent_coordinate_cities": inconsistent_cities,
        "target_quantiles": rate_quantiles,
        "rpm_quantiles": rpm_quantiles,
        "rpm_tail_counts": {
            "rpm_gt_5": rpm_gt_5,
            "rpm_gt_8": rpm_gt_8,
            "rpm_lt_0_8": rpm_lt_0_8,
            "neg_weight_median_rpm": neg_w_rpm,
            "pos_weight_median_rpm": pos_w_rpm,
        },
        "correlations_posted_rate": {k: float(v) for k, v in corr_posted.items()},
        "correlations_rate_per_mile": {k: float(v) for k, v in corr_rpm.items()},
        "equipment_stats": equip_stats,
        "monthly_train": monthly_train,
        "monthly_validation": monthly_val,
        "lexington_fort_wayne": {
            "train_rows": int(len(lfw_train)),
            "train_dry_van_rows": int(len(lfw_train[lfw_train["equipment"] == "Dry Van"])),
            "train_distance_unique": sorted(lfw_train["distance"].unique().tolist()),
            "train_median_rate_dry_van": float(
                lfw_train.loc[lfw_train["equipment"] == "Dry Van", "posted_rate"].median()
            )
            if len(lfw_train[lfw_train["equipment"] == "Dry Van"]) > 0
            else None,
            "val_rows": int(len(lfw_val)),
        },
    }

    with open(EDA_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # --- Plots ---
    # 1. Daily trends across Jan-Dec 2025
    daily_tr = train.groupby("date_dt").agg(
        median_rpm=("rate_per_mile", "median"),
        mean_rpm=("rate_per_mile", "mean"),
        market_index=("market_index", "mean"),
        quote_signal=("quote_signal", "mean"),
        volume=("load_id", "count"),
    )
    daily_va = val.groupby("date_dt").agg(
        market_index=("market_index", "mean"),
        quote_signal=("quote_signal", "mean"),
        volume=("load_id", "count"),
    )

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True, dpi=150)
    axes[0].plot(daily_tr.index, daily_tr["median_rpm"], label="Median Rate/Mile ($)", color="#064A56", lw=1.6)
    axes[0].plot(daily_tr.index, daily_tr["mean_rpm"], label="Mean Rate/Mile ($)", color="#E07A5F", lw=1.1, alpha=0.8)
    axes[0].set_title("Daily Freight Market Dynamics (Jan - Dec 2025)", loc="left", fontweight="bold")
    axes[0].set_ylabel("Rate / Mile ($)")
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].plot(daily_tr.index, daily_tr["market_index"], label="Train Market Index", color="#1D3557", lw=1.4)
    axes[1].plot(daily_va.index, daily_va["market_index"], label="Val Market Index", color="#457B9D", lw=1.4, linestyle="--")
    axes[1].set_ylabel("Market Index")
    axes[1].legend(frameon=False)
    axes[1].grid(axis="y", alpha=0.3)

    axes[2].plot(daily_tr.index, daily_tr["quote_signal"], label="Train Quote Signal", color="#2A9D8F", lw=1.4)
    axes[2].plot(daily_va.index, daily_va["quote_signal"], label="Val Quote Signal", color="#E9C46A", lw=1.5, linestyle="--")
    axes[2].set_ylabel("Quote Signal")
    axes[2].legend(frameon=False)
    axes[2].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(EDA_DIR / "daily_trends.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Rate distributions & distance scaling
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)
    clean_rpm = train.loc[train["rate_per_mile"] <= 5.0]
    for eq, grp in clean_rpm.groupby("equipment"):
        axes[0].hist(grp["rate_per_mile"], bins=50, alpha=0.45, density=True, label=eq)
    axes[0].set_title("Rate per Mile Distribution by Equipment (RPM <= $5)", fontweight="bold")
    axes[0].set_xlabel("Rate per Mile ($/mi)")
    axes[0].set_ylabel("Density")
    axes[0].legend(frameon=False)

    sample = train.sample(min(5000, len(train)), random_state=42)
    axes[1].scatter(sample["distance"], sample["posted_rate"], alpha=0.25, s=10, color="#064A56")
    axes[1].set_title("Posted Rate vs. Distance (5,000-row sample)", fontweight="bold")
    axes[1].set_xlabel("Distance (miles)")
    axes[1].set_ylabel("Posted Rate ($)")
    axes[1].set_ylim(0, min(10000, sample["posted_rate"].quantile(0.999) * 1.1))
    fig.tight_layout()
    fig.savefig(EDA_DIR / "rate_distributions.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Data Quality Checks
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), dpi=150)
    axes[0].hist(train["weight"].dropna(), bins=50, color="#264653", alpha=0.8)
    axes[0].set_title("Weight Distribution (Negatives Present)", fontweight="bold")
    axes[0].set_xlabel("Weight (lb)")

    axes[1].scatter(sample["hav_miles"], sample["distance"], alpha=0.25, s=10, color="#2A9D8F")
    lims = [0, max(sample["hav_miles"].max(), sample["distance"].max())]
    axes[1].plot(lims, lims, "r--", lw=1, label="1:1")
    axes[1].set_title("Reported Distance vs. Haversine Miles", fontweight="bold")
    axes[1].set_xlabel("Haversine Miles")
    axes[1].set_ylabel("Reported Distance")
    axes[1].legend(frameon=False)

    axes[2].hist(np.clip(train["rate_per_mile"], 0, 12), bins=60, color="#E76F51", alpha=0.85)
    axes[2].set_title("Rate per Mile Tail (Clipped at $12/mi)", fontweight="bold")
    axes[2].set_xlabel("Rate per Mile ($/mi)")
    fig.tight_layout()
    fig.savefig(EDA_DIR / "data_quality_checks.png", bbox_inches="tight")
    plt.close(fig)

    return summary


if __name__ == "__main__":
    result = run_eda()
    print(json.dumps(result, indent=2))
