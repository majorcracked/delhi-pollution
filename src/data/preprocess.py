"""Chronological splitting, causal cleaning, feature engineering, and scaling."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data.constants import (
    CONTINUOUS_FEATURE_COLS,
    DAYS_PER_YEAR,
    DEFAULT_FFILL_LIMIT,
    HOURS_PER_DAY,
    ISOLATED_SPIKE_STD_THRESHOLD,
    LONG_RUNNING_STATIONS,
    PHYSICAL_CLIP_BOUNDS,
    PHYSICAL_FEATURE_COLUMNS,
    ROLLING_FEATURE_COLUMNS,
    ROLLING_POLLUTANTS,
    ROLLING_WINDOWS,
    SCALED_PHYSICAL_COLUMNS,
    TARGET_COLUMNS,
    TARGET_GLITCH_UPPER_BOUNDS,
    TEST_START_TS,
    TEST_YEARS,
    TRAIN_END_TS,
    TRAIN_YEARS,
    VAL_END_TS,
    VAL_START_TS,
    VAL_YEARS,
    VELOCITY_FEATURE_COLUMNS,
    VELOCITY_LAGS,
    VELOCITY_POLLUTANTS,
)
from src.data.loader import StationRawData
from src.data.scaler import SplitScaler

WIND_CYCLICAL_FEATURES: tuple[str, ...] = ("wd_sin", "wd_cos")
TIME_CYCLICAL_FEATURES: tuple[str, ...] = (
    "hour_sin",
    "hour_cos",
    "doy_sin",
    "doy_cos",
)
SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")
_SCALED_PHYSICAL_INDEX: dict[str, int] = {
    col: idx for idx, col in enumerate(SCALED_PHYSICAL_COLUMNS)
}


@dataclass
class StationSplitArrays:
    """Preprocessed feature, target, and mask arrays for one station and split."""

    station_idx: int
    site_id: str
    station_name: str
    split_name: str
    timestamps_ns: np.ndarray
    X: np.ndarray
    y: np.ndarray
    target_mask: np.ndarray
    row_has_obs: np.ndarray
    y_anchor: np.ndarray | None = None


@dataclass
class _UnscaledSplitComponents:
    """Intermediate unscaled arrays extracted causally within a single split."""

    timestamps_ns: np.ndarray
    raw_scaled_features: np.ndarray
    raw_targets: np.ndarray
    target_mask: np.ndarray
    wd_cyc: np.ndarray
    time_cyc: np.ndarray
    station_onehot: np.ndarray
    obs_indicators: np.ndarray | None
    row_has_obs: np.ndarray


def get_feature_names(include_missing_indicators: bool = True) -> tuple[str, ...]:
    """Return the exact deterministic ordered feature names."""
    station_features = tuple(
        f"station_{station.site_id}" for station in LONG_RUNNING_STATIONS
    )
    base_features = (
        CONTINUOUS_FEATURE_COLS
        + WIND_CYCLICAL_FEATURES
        + TIME_CYCLICAL_FEATURES
        + station_features
    )
    if not include_missing_indicators:
        return base_features
    obs_features = tuple(f"obs_{col}" for col in PHYSICAL_FEATURE_COLUMNS)
    return base_features + obs_features


def split_station_chronologically(
    station: StationRawData,
) -> dict[str, pd.DataFrame]:
    """Slice one station's 1h DataFrame strictly into train, val, and test splits."""
    df = station.df
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError(
            f"Expected DatetimeIndex for station {station.site_id}, got {type(df.index)}"
        )
    if not df.index.is_monotonic_increasing:
        raise ValueError(
            f"Station {station.site_id} index must be monotonically increasing"
        )
    if not df.index.is_unique:
        raise ValueError(f"Station {station.site_id} index must be unique")

    train_end = pd.Timestamp(TRAIN_END_TS)
    val_start = pd.Timestamp(VAL_START_TS)
    val_end = pd.Timestamp(VAL_END_TS)
    test_start = pd.Timestamp(TEST_START_TS)

    train_df = df.loc[df.index <= train_end].copy()
    val_df = df.loc[(df.index >= val_start) & (df.index <= val_end)].copy()
    test_df = df.loc[df.index >= test_start].copy()

    if len(train_df) + len(val_df) + len(test_df) != len(df):
        raise ValueError(
            f"Split partition mismatch for {station.site_id}: "
            f"{len(train_df) + len(val_df) + len(test_df)} != {len(df)}"
        )

    allowed_years = {
        "train": set(TRAIN_YEARS),
        "val": set(VAL_YEARS),
        "test": set(TEST_YEARS),
    }
    splits = {"train": train_df, "val": val_df, "test": test_df}

    for split_name, split_df in splits.items():
        if split_df.empty:
            continue
        if not split_df.index.is_monotonic_increasing or not split_df.index.is_unique:
            raise ValueError(
                f"Split {split_name!r} for {station.site_id} is not strictly ordered/unique"
            )
        years_present = set(int(y) for y in split_df.index.year.unique())
        unexpected = years_present - allowed_years[split_name]
        if unexpected:
            raise ValueError(
                f"Split {split_name!r} for {station.site_id} contains unexpected years {sorted(unexpected)}"
            )

    if not train_df.empty and not val_df.empty:
        if train_df.index.max() >= val_df.index.min():
            raise ValueError(
                f"Timestamp overlap/inversion between train and val for {station.site_id}"
            )
    if not val_df.empty and not test_df.empty:
        if val_df.index.max() >= test_df.index.min():
            raise ValueError(
                f"Timestamp overlap/inversion between val and test for {station.site_id}"
            )
    if not train_df.empty and not test_df.empty:
        if train_df.index.max() >= test_df.index.min():
            raise ValueError(
                f"Timestamp overlap/inversion between train and test for {station.site_id}"
            )

    return splits


def _extract_unscaled_split_components(
    split_df: pd.DataFrame,
    station_idx: int,
    ffill_limit: int = DEFAULT_FFILL_LIMIT,
    include_missing_indicators: bool = True,
    glitch_upper_bounds: Mapping[str, float] | None = TARGET_GLITCH_UPPER_BOUNDS,
) -> _UnscaledSplitComponents:
    """Clean, causally ffill inputs, and extract cyclical/station components for one split."""
    if ffill_limit < 0:
        raise ValueError(f"ffill_limit must be >= 0, got {ffill_limit}")
    n_stations = len(LONG_RUNNING_STATIONS)
    if not (0 <= station_idx < n_stations):
        raise ValueError(f"station_idx must be in [0, {n_stations}), got {station_idx}")
    if not isinstance(split_df.index, pd.DatetimeIndex):
        raise TypeError("split_df must have a DatetimeIndex")

    missing_cols = [
        col for col in PHYSICAL_FEATURE_COLUMNS if col not in split_df.columns
    ]
    if missing_cols:
        raise ValueError(f"split_df missing required physical columns: {missing_cols}")

    idx = split_df.index
    timestamps_ns = idx.as_unit("ns").asi8.astype(np.int64, copy=False)

    # Mask pointwise CPCB sensor glitches above physical analyzer bounds BEFORE
    # extracting target_mask or obs_indicators (purely pointwise at t, zero leakage).
    cleaned_df = split_df
    if glitch_upper_bounds:
        has_glitch = False
        for col, upper in glitch_upper_bounds.items():
            if col in cleaned_df.columns and (cleaned_df[col] > upper).any():
                if not has_glitch:
                    cleaned_df = split_df.copy()
                    has_glitch = True
                cleaned_df.loc[cleaned_df[col] > upper, col] = np.nan

    # Capture raw observed ground-truth target mask and un-imputed targets FIRST.
    target_df = cleaned_df[list(TARGET_COLUMNS)]
    target_mask = (~target_df.isna()).to_numpy(dtype=bool, copy=True)
    raw_targets = np.clip(
        target_df.to_numpy(dtype=np.float32, copy=True), 0.0, None
    ).astype(np.float32, copy=False)

    # Capture raw observation indicators BEFORE any forward-fill imputation.
    raw_phys_df = cleaned_df[list(PHYSICAL_FEATURE_COLUMNS)]
    obs_indicators_arr = (~raw_phys_df.isna()).to_numpy(dtype=np.float32)
    row_has_obs = obs_indicators_arr.any(axis=1).astype(bool)

    # Clip physical columns strictly per domain bounds (including TOT-RF [0.0, 200.0]).
    clipped_phys_df = raw_phys_df.copy()
    for col in PHYSICAL_FEATURE_COLUMNS:
        low, high = PHYSICAL_CLIP_BOUNDS[col]
        clipped_phys_df[col] = clipped_phys_df[col].clip(lower=low, upper=high)

    # Compute cyclical wind components preserving NaNs prior to causal ffill.
    wd_rad = np.deg2rad(
        clipped_phys_df["WD (deg)"].to_numpy(dtype=np.float64, copy=False)
    )
    wd_df = pd.DataFrame(
        {
            "wd_sin": np.sin(wd_rad).astype(np.float32),
            "wd_cos": np.cos(wd_rad).astype(np.float32),
        },
        index=idx,
    )

    # Strictly causal forward-fill within this split ONLY (never bfill, never targets).
    scaled_phys_df = clipped_phys_df[list(SCALED_PHYSICAL_COLUMNS)]
    if ffill_limit > 0:
        scaled_phys_df = scaled_phys_df.ffill(limit=ffill_limit)
        wd_df = wd_df.ffill(limit=ffill_limit)

    raw_scaled_features = scaled_phys_df.to_numpy(dtype=np.float32, copy=True)
    wd_cyc = wd_df.fillna(0.0).to_numpy(dtype=np.float32, copy=True)

    # Exact cyclical time encodings (period 24.0 for hour_of_day, 365.25 for day_of_year).
    hours = idx.hour.to_numpy(dtype=np.float64)
    hour_angle = (2.0 * np.pi) * (hours / HOURS_PER_DAY)
    dayofyear = idx.dayofyear.to_numpy(dtype=np.float64)
    doy_angle = (2.0 * np.pi) * ((dayofyear - 1.0) / DAYS_PER_YEAR)

    time_cyc = np.column_stack(
        (
            np.sin(hour_angle).astype(np.float32),
            np.cos(hour_angle).astype(np.float32),
            np.sin(doy_angle).astype(np.float32),
            np.cos(doy_angle).astype(np.float32),
        )
    ).astype(np.float32, copy=False)

    station_onehot = np.zeros((len(split_df), n_stations), dtype=np.float32)
    station_onehot[:, station_idx] = 1.0

    return _UnscaledSplitComponents(
        timestamps_ns=timestamps_ns,
        raw_scaled_features=raw_scaled_features,
        raw_targets=raw_targets,
        target_mask=target_mask,
        wd_cyc=wd_cyc,
        time_cyc=time_cyc,
        station_onehot=station_onehot,
        obs_indicators=obs_indicators_arr if include_missing_indicators else None,
        row_has_obs=row_has_obs,
    )


def _compute_train_base_medians(train_scaled_chunks: Sequence[np.ndarray]) -> np.ndarray:
    """Compute per-column medians in float64 strictly from training physical features."""
    if not train_scaled_chunks:
        raise ValueError("Cannot compute train medians: zero training rows across all stations")
    train_feats = np.concatenate(train_scaled_chunks, axis=0)
    n_phys = len(SCALED_PHYSICAL_COLUMNS)
    if train_feats.ndim != 2 or train_feats.shape[1] != n_phys or train_feats.shape[0] == 0:
        raise ValueError(
            f"train_scaled_features must have shape (N > 0, {n_phys}), got {train_feats.shape}"
        )
    if np.isinf(train_feats).any():
        raise ValueError("train_scaled_features contains (+/-)Inf values")

    medians = np.empty(n_phys, dtype=np.float32)
    for j, col_name in enumerate(SCALED_PHYSICAL_COLUMNS):
        col_vals = train_feats[:, j]
        valid = ~np.isnan(col_vals)
        if not valid.any():
            raise ValueError(
                f"Training feature column {col_name!r} is 100% NaN; cannot fit median"
            )
        medians[j] = np.float32(np.median(col_vals[valid].astype(np.float64)))
    return medians


def _impute_with_train_medians(
    raw_scaled_features: np.ndarray,
    train_base_medians: np.ndarray,
) -> np.ndarray:
    """Fill residual post-ffill NaNs using strictly train-fit physical column medians."""
    n_phys = len(SCALED_PHYSICAL_COLUMNS)
    arr = np.array(raw_scaled_features, dtype=np.float32, copy=True)
    med = np.asarray(train_base_medians, dtype=np.float32)

    if arr.ndim != 2 or arr.shape[1] != n_phys:
        raise ValueError(
            f"raw_scaled_features must have shape (N, {n_phys}), got {arr.shape}"
        )
    if med.shape != (n_phys,) or not np.isfinite(med).all():
        raise ValueError(
            f"train_base_medians must be finite with shape ({n_phys},), got {med.shape}"
        )
    if np.isinf(arr).any():
        raise ValueError("raw_scaled_features contains (+/-)Inf values")
    if arr.shape[0] == 0:
        return arr

    for j in range(n_phys):
        nan_mask = np.isnan(arr[:, j])
        if nan_mask.any():
            arr[nan_mask, j] = med[j]

    if not np.isfinite(arr).all():
        raise ValueError("Imputed physical features contain non-finite values")
    return arr


def compute_causal_rolling_features(imputed_scaled_features: np.ndarray) -> np.ndarray:
    """Compute strictly backward-looking rolling mean and ddof=0 std for ROLLING_POLLUTANTS."""
    n_phys = len(SCALED_PHYSICAL_COLUMNS)
    arr = np.asarray(imputed_scaled_features, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != n_phys:
        raise ValueError(
            f"imputed_scaled_features must have shape (N, {n_phys}), got {arr.shape}"
        )
    if arr.shape[0] == 0:
        return np.empty((0, len(ROLLING_FEATURE_COLUMNS)), dtype=np.float32)
    if not np.isfinite(arr).all():
        raise ValueError("imputed_scaled_features contains non-finite values")

    columns: list[np.ndarray] = []
    for col_name in ROLLING_POLLUTANTS:
        col_idx = _SCALED_PHYSICAL_INDEX[col_name]
        series = pd.Series(arr[:, col_idx].astype(np.float64, copy=False))
        for window in ROLLING_WINDOWS:
            roll = series.rolling(window=window, min_periods=1)
            roll_mean = roll.mean().to_numpy(dtype=np.float64)
            roll_var = roll.var(ddof=0).to_numpy(dtype=np.float64)
            roll_var = np.where(np.isfinite(roll_var), np.maximum(roll_var, 0.0), 0.0)
            roll_min = roll.min().to_numpy(dtype=np.float64)
            roll_max = roll.max().to_numpy(dtype=np.float64)
            # Constant windows (including t=0 and fallback segments) emit exact 0.0 std.
            roll_std = np.where(roll_max == roll_min, 0.0, np.sqrt(roll_var))
            columns.append(roll_mean.astype(np.float32))
            columns.append(roll_std.astype(np.float32))

    out = np.column_stack(columns).astype(np.float32, copy=False)
    if out.shape != (arr.shape[0], len(ROLLING_FEATURE_COLUMNS)):
        raise RuntimeError(
            f"Rolling feature shape mismatch: got {out.shape}, "
            f"expected {(arr.shape[0], len(ROLLING_FEATURE_COLUMNS))}"
        )
    if not np.isfinite(out).all():
        raise ValueError("Causal rolling features contain non-finite values")
    return out


def compute_causal_velocity_features(imputed_scaled_features: np.ndarray) -> np.ndarray:
    """Compute strictly backward-looking 1h/3h differences with 0.0 prefix padding."""
    n_phys = len(SCALED_PHYSICAL_COLUMNS)
    arr = np.asarray(imputed_scaled_features, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != n_phys:
        raise ValueError(
            f"imputed_scaled_features must have shape (N, {n_phys}), got {arr.shape}"
        )
    n_rows = arr.shape[0]
    if n_rows == 0:
        return np.empty((0, len(VELOCITY_FEATURE_COLUMNS)), dtype=np.float32)
    if not np.isfinite(arr).all():
        raise ValueError("imputed_scaled_features contains non-finite values")

    columns: list[np.ndarray] = []
    for col_name in VELOCITY_POLLUTANTS:
        col_idx = _SCALED_PHYSICAL_INDEX[col_name]
        vals_f64 = arr[:, col_idx].astype(np.float64, copy=False)
        for lag in VELOCITY_LAGS:
            if lag <= 0:
                raise ValueError(f"Velocity lag must be positive, got {lag}")
            vel = np.zeros(n_rows, dtype=np.float64)
            if n_rows > lag:
                vel[lag:] = vals_f64[lag:] - vals_f64[:-lag]
            columns.append(vel.astype(np.float32))

    out = np.column_stack(columns).astype(np.float32, copy=False)
    if out.shape != (n_rows, len(VELOCITY_FEATURE_COLUMNS)):
        raise RuntimeError(
            f"Velocity feature shape mismatch: got {out.shape}, "
            f"expected {(n_rows, len(VELOCITY_FEATURE_COLUMNS))}"
        )
    if not np.isfinite(out).all():
        raise ValueError("Causal velocity features contain non-finite values")
    return out


def preprocess_all_stations(
    stations: Sequence[StationRawData],
    ffill_limit: int = DEFAULT_FFILL_LIMIT,
    include_missing_indicators: bool = True,
    glitch_upper_bounds: Mapping[str, float] | None = TARGET_GLITCH_UPPER_BOUNDS,
    spike_std_threshold: float | None = ISOLATED_SPIKE_STD_THRESHOLD,
) -> tuple[dict[str, list[StationSplitArrays]], SplitScaler, tuple[str, ...]]:
    """Split all stations chronologically, fit train-only scaler, and assemble tensors."""
    if not stations:
        raise ValueError("stations must be non-empty")

    seen_ids: set[str] = set()
    seen_indices: set[int] = set()
    for station in stations:
        if station.site_id in seen_ids:
            raise ValueError(f"Duplicate station site_id: {station.site_id}")
        if station.station_idx in seen_indices:
            raise ValueError(f"Duplicate station_idx: {station.station_idx}")
        seen_ids.add(station.site_id)
        seen_indices.add(station.station_idx)

    feature_names = get_feature_names(
        include_missing_indicators=include_missing_indicators
    )
    unscaled_by_station: list[
        tuple[StationRawData, dict[str, _UnscaledSplitComponents]]
    ] = []

    train_scaled_chunks: list[np.ndarray] = []
    train_target_chunks: list[np.ndarray] = []
    train_mask_chunks: list[np.ndarray] = []

    # Pass 1: chronological split, clipping, and causal ffill per station & split.
    for station in stations:
        split_dfs = split_station_chronologically(station)
        station_components: dict[str, _UnscaledSplitComponents] = {}
        for split_name in SPLIT_NAMES:
            comp = _extract_unscaled_split_components(
                split_dfs[split_name],
                station_idx=station.station_idx,
                ffill_limit=ffill_limit,
                include_missing_indicators=include_missing_indicators,
                glitch_upper_bounds=glitch_upper_bounds,
            )
            station_components[split_name] = comp
            if split_name == "train" and comp.raw_scaled_features.shape[0] > 0:
                train_scaled_chunks.append(comp.raw_scaled_features)
                train_target_chunks.append(comp.raw_targets)
                train_mask_chunks.append(comp.target_mask)
        unscaled_by_station.append((station, station_components))

    if not train_scaled_chunks:
        raise ValueError("Cannot fit SplitScaler: zero training rows across all stations")

    # Mask isolated 1-hour sensor spikes in target_mask ONLY (never touching X)
    # using train-only target stds so features remain 100% causal.
    if spike_std_threshold is not None and spike_std_threshold > 0.0:
        train_tgt_all = np.concatenate(train_target_chunks, axis=0)
        train_msk_all = np.concatenate(train_mask_chunks, axis=0)
        train_target_stds = np.ones(len(TARGET_COLUMNS), dtype=np.float64)
        for j in range(len(TARGET_COLUMNS)):
            valid_vals = train_tgt_all[train_msk_all[:, j], j]
            if valid_vals.size > 1:
                train_target_stds[j] = max(float(np.std(valid_vals.astype(np.float64))), 1e-6)

        for _, station_components in unscaled_by_station:
            for split_name in SPLIT_NAMES:
                comp = station_components[split_name]
                if comp.raw_targets.shape[0] < 3:
                    continue
                m = comp.target_mask
                y = comp.raw_targets
                for j in range(len(TARGET_COLUMNS)):
                    thresh = float(spike_std_threshold) * train_target_stds[j]
                    both_nbrs = m[1:-1, j] & m[:-2, j] & m[2:, j]
                    up_spike = (y[1:-1, j] - y[:-2, j] > thresh) & (y[1:-1, j] - y[2:, j] > thresh)
                    dn_spike = (y[:-2, j] - y[1:-1, j] > thresh) & (y[2:, j] - y[1:-1, j] > thresh)
                    spike_idx = np.flatnonzero(both_nbrs & (up_spike | dn_spike)) + 1
                    if spike_idx.size > 0:
                        m[spike_idx, j] = False

    train_base_medians = _compute_train_base_medians(train_scaled_chunks)

    # Pass 2: train-median fallback and strictly causal rolling/velocity engineering
    # computed independently within each (station, split).
    raw_continuous_by_station: list[dict[str, np.ndarray]] = []
    train_continuous_chunks: list[np.ndarray] = []
    for _, station_components in unscaled_by_station:
        station_raw_cont: dict[str, np.ndarray] = {}
        for split_name in SPLIT_NAMES:
            comp = station_components[split_name]
            imputed_phys = _impute_with_train_medians(
                comp.raw_scaled_features, train_base_medians
            )
            rolling_feats = compute_causal_rolling_features(imputed_phys)
            velocity_feats = compute_causal_velocity_features(imputed_phys)
            raw_cont = np.concatenate(
                [imputed_phys, rolling_feats, velocity_feats], axis=1
            ).astype(np.float32, copy=False)
            station_raw_cont[split_name] = raw_cont
            if split_name == "train" and raw_cont.shape[0] > 0:
                train_continuous_chunks.append(raw_cont)
        raw_continuous_by_station.append(station_raw_cont)

    scaler = SplitScaler.fit(
        train_scaled_features=np.concatenate(train_continuous_chunks, axis=0),
        train_raw_targets=np.concatenate(train_target_chunks, axis=0),
        train_target_mask=np.concatenate(train_mask_chunks, axis=0),
        scaled_feature_columns=CONTINUOUS_FEATURE_COLS,
        target_columns=TARGET_COLUMNS,
    )

    n_targets = len(TARGET_COLUMNS)
    if CONTINUOUS_FEATURE_COLS[:n_targets] != TARGET_COLUMNS:
        raise RuntimeError(
            "CONTINUOUS_FEATURE_COLS must begin with TARGET_COLUMNS in exact order"
        )

    splits_by_name: dict[str, list[StationSplitArrays]] = {
        split_name: [] for split_name in SPLIT_NAMES
    }

    for (station, station_components), station_raw_cont in zip(
        unscaled_by_station, raw_continuous_by_station, strict=True
    ):
        for split_name in SPLIT_NAMES:
            comp = station_components[split_name]
            raw_cont_split = station_raw_cont[split_name]
            scaled_continuous = scaler.transform_features(raw_cont_split)
            y_scaled = scaler.transform_targets(comp.raw_targets, comp.target_mask)

            # Causally imputed t-timestep target columns transformed into exact
            # target-standardized space so y_anchor + delta_y reconstructs y_{t+1}.
            imputed_target_phys = raw_cont_split[:, :n_targets]
            y_anchor = np.ascontiguousarray(
                scaler.transform_targets(
                    imputed_target_phys,
                    np.ones_like(imputed_target_phys, dtype=bool),
                ),
                dtype=np.float32,
            )

            parts: list[np.ndarray] = [
                scaled_continuous,
                comp.wd_cyc,
                comp.time_cyc,
                comp.station_onehot,
            ]
            if comp.obs_indicators is not None:
                parts.append(comp.obs_indicators)

            X = np.ascontiguousarray(np.concatenate(parts, axis=1), dtype=np.float32)
            y = np.ascontiguousarray(y_scaled, dtype=np.float32)

            if X.shape[1] != len(feature_names):
                raise RuntimeError(
                    f"Feature count mismatch: got {X.shape[1]}, expected {len(feature_names)}"
                )
            if not np.isfinite(X).all():
                raise ValueError(
                    f"Non-finite features produced for {station.site_id} split {split_name!r}"
                )
            if not np.isfinite(y).all():
                raise ValueError(
                    f"Non-finite targets produced for {station.site_id} split {split_name!r}"
                )
            if not np.isfinite(y_anchor).all():
                raise ValueError(
                    f"Non-finite y_anchor produced for {station.site_id} split {split_name!r}"
                )

            splits_by_name[split_name].append(
                StationSplitArrays(
                    station_idx=station.station_idx,
                    site_id=station.site_id,
                    station_name=station.station_name,
                    split_name=split_name,
                    timestamps_ns=comp.timestamps_ns,
                    X=X,
                    y=y,
                    target_mask=comp.target_mask,
                    row_has_obs=comp.row_has_obs,
                    y_anchor=y_anchor,
                )
            )

    return splits_by_name, scaler, feature_names
