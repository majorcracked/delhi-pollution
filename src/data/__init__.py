"""Data ingestion, cleaning, splitting, caching, and PyTorch windowing modules."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.data.constants import (
    ALL_CSV_COLUMNS,
    CONTINUOUS_FEATURE_COLS,
    DATASET_YEARS,
    DAYS_PER_YEAR,
    DEFAULT_FFILL_LIMIT,
    DROPPED_COLUMNS,
    HOURS_PER_DAY,
    LONG_RUNNING_STATIONS,
    MEASUREMENT_COLUMNS,
    PHYSICAL_CLIP_BOUNDS,
    PHYSICAL_FEATURE_COLUMNS,
    ROLLING_FEATURE_COLUMNS,
    ROLLING_POLLUTANTS,
    ROLLING_WINDOWS,
    SCALED_PHYSICAL_COLUMNS,
    STATION_BY_SITE_ID,
    TARGET_COLUMNS,
    TEST_START_TS,
    TEST_YEARS,
    TRAIN_END_TS,
    TRAIN_END_YEAR,
    TRAIN_START_YEAR,
    TRAIN_YEARS,
    VAL_END_TS,
    VAL_START_TS,
    VAL_YEARS,
    VELOCITY_FEATURE_COLUMNS,
    VELOCITY_LAGS,
    VELOCITY_POLLUTANTS,
    StationSpec,
)
from src.data.dataset import AirQualityWindowDataset, reconstruct_residual_targets
from src.data.loader import (
    StationRawData,
    discover_long_running_stations,
    load_all_stations,
    load_station_coverage,
    load_station_raw,
)
from src.data.preprocess import (
    SPLIT_NAMES,
    TIME_CYCLICAL_FEATURES,
    WIND_CYCLICAL_FEATURES,
    StationSplitArrays,
    get_feature_names,
    preprocess_all_stations,
    split_station_chronologically,
)
from src.data.scaler import SplitScaler

if TYPE_CHECKING:
    from src.data.pipeline import (
        PreparedData,
        create_dataloaders,
        load_prepared_data,
        prepare_or_load_data,
        save_prepared_data,
    )

_PIPELINE_EXPORTS: frozenset[str] = frozenset(
    {
        "PreparedData",
        "create_dataloaders",
        "load_prepared_data",
        "prepare_or_load_data",
        "save_prepared_data",
    }
)


def __getattr__(name: str) -> Any:
    # Lazily import pipeline symbols to avoid runpy RuntimeWarning on `python -m src.data.pipeline`.
    if name in _PIPELINE_EXPORTS:
        from src.data import pipeline

        return getattr(pipeline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ALL_CSV_COLUMNS",
    "AirQualityWindowDataset",
    "CONTINUOUS_FEATURE_COLS",
    "DATASET_YEARS",
    "DAYS_PER_YEAR",
    "DEFAULT_FFILL_LIMIT",
    "DROPPED_COLUMNS",
    "HOURS_PER_DAY",
    "LONG_RUNNING_STATIONS",
    "MEASUREMENT_COLUMNS",
    "PHYSICAL_CLIP_BOUNDS",
    "PHYSICAL_FEATURE_COLUMNS",
    "PreparedData",
    "ROLLING_FEATURE_COLUMNS",
    "ROLLING_POLLUTANTS",
    "ROLLING_WINDOWS",
    "SCALED_PHYSICAL_COLUMNS",
    "SPLIT_NAMES",
    "STATION_BY_SITE_ID",
    "SplitScaler",
    "StationRawData",
    "StationSpec",
    "StationSplitArrays",
    "TARGET_COLUMNS",
    "TEST_START_TS",
    "TEST_YEARS",
    "TIME_CYCLICAL_FEATURES",
    "TRAIN_END_TS",
    "TRAIN_END_YEAR",
    "TRAIN_START_YEAR",
    "TRAIN_YEARS",
    "VAL_END_TS",
    "VAL_START_TS",
    "VAL_YEARS",
    "VELOCITY_FEATURE_COLUMNS",
    "VELOCITY_LAGS",
    "VELOCITY_POLLUTANTS",
    "WIND_CYCLICAL_FEATURES",
    "create_dataloaders",
    "discover_long_running_stations",
    "get_feature_names",
    "load_all_stations",
    "load_prepared_data",
    "load_station_coverage",
    "load_station_raw",
    "prepare_or_load_data",
    "preprocess_all_stations",
    "reconstruct_residual_targets",
    "save_prepared_data",
    "split_station_chronologically",
]
