"""Leakage-free data cleaning, outlier filtering, and imputation utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd


RPM_MIN_CLEAN = 1.3
RPM_MAX_CLEAN = 3.8


@dataclass
class DataCleaner:
    """Fits cleaning/imputation statistics on training data and transforms any split."""

    equip_weight_medians_: dict[str, float] = field(default_factory=dict)
    global_weight_median_: float = 31500.0
    global_market_median_: float = 1.0

    def fit(self, df: pd.DataFrame) -> "DataCleaner":
        """Compute training-only imputation medians after fixing negative weights."""
        w_abs = df["weight"].abs()
        valid_w = w_abs.dropna()
        self.global_weight_median_ = float(valid_w.median()) if len(valid_w) > 0 else 31500.0

        self.equip_weight_medians_ = {}
        for eq, grp in df.groupby("equipment"):
            eq_w = grp["weight"].abs().dropna()
            self.equip_weight_medians_[str(eq)] = (
                float(eq_w.median()) if len(eq_w) > 0 else self.global_weight_median_
            )

        valid_mi = df["market_index"].dropna()
        self.global_market_median_ = float(valid_mi.median()) if len(valid_mi) > 0 else 1.0
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply deterministic cleaning and missing-value imputation."""
        out = df.copy()

        # Drop quote_signal due to severe regime switching / Nov-Dec random-noise shift
        if "quote_signal" in out.columns:
            out = out.drop(columns=["quote_signal"])

        # Fix negative weights (sign-flipped measurements) and flag missing/negative rows
        if "weight" in out.columns:
            out["weight_was_negative"] = (out["weight"] < 0).astype(float)
            out["weight_was_missing"] = out["weight"].isna().astype(float)
            out["weight"] = out["weight"].abs()
            missing_w = out["weight"].isna()
            if missing_w.any():
                mapped_med = out.loc[missing_w, "equipment"].map(self.equip_weight_medians_)
                out.loc[missing_w, "weight"] = mapped_med.fillna(self.global_weight_median_)
        else:
            out["weight_was_negative"] = 0.0
            out["weight_was_missing"] = 0.0

        # Impute market_index using same-date median within the split, fallback to train median
        if "market_index" in out.columns:
            out["market_index_was_missing"] = out["market_index"].isna().astype(float)
            daily_med = out.groupby("date")["market_index"].transform("median")
            out["market_index"] = out["market_index"].fillna(daily_med).fillna(self.global_market_median_)
            out["daily_market_index"] = out.groupby("date")["market_index"].transform("median")
        else:
            out["market_index_was_missing"] = 0.0
            out["market_index"] = self.global_market_median_
            out["daily_market_index"] = self.global_market_median_

        return out


def filter_training_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Remove extreme target-corruption anomalies from training folds only.

    EDA showed ~1.41% of training rows sit in disjoint tail clusters (RPM < 1.3 or
    RPM > 3.8), while 98.59% form a tight core in [1.5, 3.5]. Filtering these from
    training folds prevents L2/tree splits from chasing corrupted labels.
    """
    rpm = df["posted_rate"] / df["distance"]
    mask = (rpm >= RPM_MIN_CLEAN) & (rpm <= RPM_MAX_CLEAN)
    return df.loc[mask].copy()


def prepare_december_inputs(
    dec_df: pd.DataFrame,
    train_df: pd.DataFrame,
) -> pd.DataFrame:
    """Enrich december-chart-inputs with static lane coordinates from training data only.

    Does not read or use validation.csv, market_index, or quote_signal. Static city
    coordinates for Lexington and Fort Wayne are deterministic properties observed in
    train-test.csv (verified to have zero within-city coordinate variation).
    """
    out = dec_df.copy()

    city_coords: dict[str, tuple[float, float]] = {}
    for p_col, lat_col, lon_col in [
        ("pickup", "pickup_lat", "pickup_lon"),
        ("delivery", "delivery_lat", "delivery_lon"),
    ]:
        grouped = train_df.groupby(p_col)[[lat_col, lon_col]].first()
        for city, row in grouped.iterrows():
            city_coords[str(city)] = (float(row[lat_col]), float(row[lon_col]))

    missing_pickups = set(out["pickup"].astype(str)) - set(city_coords)
    missing_deliveries = set(out["delivery"].astype(str)) - set(city_coords)
    if missing_pickups or missing_deliveries:
        raise ValueError(
            f"Missing static coordinates in training data: "
            f"pickups={sorted(missing_pickups)}, deliveries={sorted(missing_deliveries)}"
        )

    out["pickup_lat"] = out["pickup"].map(lambda c: city_coords[str(c)][0])
    out["pickup_lon"] = out["pickup"].map(lambda c: city_coords[str(c)][1])
    out["delivery_lat"] = out["delivery"].map(lambda c: city_coords[str(c)][0])
    out["delivery_lon"] = out["delivery"].map(lambda c: city_coords[str(c)][1])
    return out
