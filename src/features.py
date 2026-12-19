"""Deterministic, leakage-free feature engineering for freight rate prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd


EQUIPMENT_CATEGORIES = ["Dry Van", "Flatbed", "Reefer"]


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


def compute_bearing_radians(
    lat1: pd.Series | np.ndarray,
    lon1: pd.Series | np.ndarray,
    lat2: pd.Series | np.ndarray,
    lon2: pd.Series | np.ndarray,
) -> np.ndarray:
    """Compute initial forward azimuth bearing in radians."""
    lat1_r, lon1_r, lat2_r, lon2_r = map(np.radians, [lat1, lon1, lat2, lon2])
    dlon = lon2_r - lon1_r
    y = np.sin(dlon) * np.cos(lat2_r)
    x = np.cos(lat1_r) * np.sin(lat2_r) - np.sin(lat1_r) * np.cos(lat2_r) * np.cos(dlon)
    return np.arctan2(y, x)


def build_december_features(df: pd.DataFrame) -> pd.DataFrame:
    """Construct features strictly available in the December chart schema.

    Uses only distance, equipment, weight, date, and static training-derived
    city coordinates (no market_index, daily_market_index, or quote_signal).
    """
    feat = pd.DataFrame(index=df.index)

    # Distance & linehaul economics
    dist = df["distance"].astype(float)
    feat["distance"] = dist
    feat["inv_distance"] = 1.0 / np.maximum(dist, 1.0)
    feat["inv_sqrt_distance"] = 1.0 / np.sqrt(np.maximum(dist, 1.0))
    feat["log_distance"] = np.log(np.maximum(dist, 1.0))
    feat["sqrt_distance"] = np.sqrt(np.maximum(dist, 1.0))
    feat["is_min_distance_floor"] = (dist <= 70.05).astype(float)

    # Continuous geospatial route features from static city centroids
    p_lat = df["pickup_lat"].astype(float)
    p_lon = df["pickup_lon"].astype(float)
    d_lat = df["delivery_lat"].astype(float)
    d_lon = df["delivery_lon"].astype(float)

    hav = haversine_miles(p_lat, p_lon, d_lat, d_lon)
    bearing = compute_bearing_radians(p_lat, p_lon, d_lat, d_lon)

    feat["pickup_lat"] = p_lat
    feat["pickup_lon"] = p_lon
    feat["delivery_lat"] = d_lat
    feat["delivery_lon"] = d_lon
    feat["haversine_miles"] = hav
    feat["circuity"] = dist / np.maximum(hav, 1.0)
    feat["lat_diff"] = d_lat - p_lat
    feat["lon_diff"] = d_lon - p_lon
    feat["abs_lat_diff"] = np.abs(d_lat - p_lat)
    feat["abs_lon_diff"] = np.abs(d_lon - p_lon)
    feat["mid_lat"] = 0.5 * (p_lat + d_lat)
    feat["mid_lon"] = 0.5 * (p_lon + d_lon)
    feat["bearing_sin"] = np.sin(bearing)
    feat["bearing_cos"] = np.cos(bearing)

    # Equipment & weight interactions
    for eq in EQUIPMENT_CATEGORIES:
        col_eq = f"eq_{eq.lower().replace(' ', '_')}"
        is_eq = (df["equipment"] == eq).astype(float)
        feat[col_eq] = is_eq
        feat[f"{col_eq}_x_inv_dist"] = is_eq * feat["inv_distance"]
        feat[f"{col_eq}_x_log_dist"] = is_eq * feat["log_distance"]

    weight = df["weight"].astype(float)
    feat["weight_klbs"] = weight / 1000.0
    feat["weight_per_mile"] = weight / np.maximum(dist, 1.0)
    feat["is_heavy_load"] = (weight >= 40000.0).astype(float)
    feat["weight_was_negative"] = df.get("weight_was_negative", pd.Series(0.0, index=df.index)).astype(float)
    feat["weight_was_missing"] = df.get("weight_was_missing", pd.Series(0.0, index=df.index)).astype(float)

    # Calendar signals (available from date alone)
    dt = pd.to_datetime(df["date"])
    dow = dt.dt.dayofweek.astype(float)
    doy = dt.dt.dayofyear.astype(float)

    feat["dow"] = dow
    feat["is_weekend"] = (dow >= 5).astype(float)
    feat["sin_dow"] = np.sin(2.0 * np.pi * dow / 7.0)
    feat["cos_dow"] = np.cos(2.0 * np.pi * dow / 7.0)
    feat["sin_doy_1"] = np.sin(2.0 * np.pi * doy / 365.25)
    feat["cos_doy_1"] = np.cos(2.0 * np.pi * doy / 365.25)
    feat["sin_doy_2"] = np.sin(4.0 * np.pi * doy / 365.25)
    feat["cos_doy_2"] = np.cos(4.0 * np.pi * doy / 365.25)

    return feat


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Construct full-schema features (December features + market_index features)."""
    feat = build_december_features(df)

    mi = df["market_index"].astype(float)
    daily_mi = df.get("daily_market_index", mi).astype(float)
    feat["market_index"] = mi
    feat["daily_market_index"] = daily_mi
    feat["mi_load_deviation"] = mi - daily_mi

    return feat
