"""CPCB dataset coverage validation, raw CSV ingestion, and 1-hour reindexing."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.constants import (
    ALL_CSV_COLUMNS,
    DATASET_YEARS,
    LONG_RUNNING_STATIONS,
    MEASUREMENT_COLUMNS,
    TRAIN_START_YEAR,
    StationSpec,
)

_STATION_FILENAME_RE = re.compile(r"^(site_(\d+))_(.+)_Delhi_([A-Z]+)_1Hr\.csv$")


@dataclass
class StationRawData:
    """Loaded and 1-hour aligned raw observation table for a single station."""

    station_idx: int
    site_id: str
    station_name: str
    agency: str
    df: pd.DataFrame
    raw_rows: int
    reindexed_rows: int
    missing_hours_inserted: int
    empty_years: tuple[int, ...]


def load_station_coverage(dataset_dir: str | Path) -> pd.DataFrame:
    """Load and validate dataset/STATION_COVERAGE.csv across 2010-2026."""
    dataset_path = Path(dataset_dir)
    coverage_path = dataset_path / "STATION_COVERAGE.csv"
    if not coverage_path.is_file():
        raise FileNotFoundError(f"Missing station coverage file: {coverage_path}")

    coverage_df = pd.read_csv(coverage_path, encoding="utf-8")
    required_cols = {"year", "station_file_count"}
    if not required_cols.issubset(coverage_df.columns):
        missing = sorted(required_cols - set(coverage_df.columns))
        raise ValueError(f"STATION_COVERAGE.csv missing required columns: {missing}")

    years_present = set(coverage_df["year"].astype(int).tolist())
    expected_years = set(DATASET_YEARS)
    if not expected_years.issubset(years_present):
        missing_years = sorted(expected_years - years_present)
        raise ValueError(f"STATION_COVERAGE.csv missing expected years: {missing_years}")

    year_2010_rows = coverage_df[coverage_df["year"].astype(int) == TRAIN_START_YEAR]
    count_2010 = int(year_2010_rows["station_file_count"].iloc[0])
    if count_2010 != len(LONG_RUNNING_STATIONS):
        raise ValueError(
            f"Expected {len(LONG_RUNNING_STATIONS)} stations in {TRAIN_START_YEAR}, "
            f"got {count_2010}"
        )

    return coverage_df


def discover_long_running_stations(
    dataset_dir: str | Path,
    years: Sequence[int] = DATASET_YEARS,
) -> list[StationSpec]:
    """Discover the 10 long-running stations from 2010 and verify 2010-2026 coverage."""
    dataset_path = Path(dataset_dir)
    base_year_dir = dataset_path / str(TRAIN_START_YEAR)
    if not base_year_dir.is_dir():
        raise FileNotFoundError(f"Missing base year directory: {base_year_dir}")

    parsed: list[tuple[int, str, str, str, str]] = []
    for csv_path in sorted(base_year_dir.glob("*.csv")):
        match = _STATION_FILENAME_RE.match(csv_path.name)
        if match is None:
            raise ValueError(f"Unexpected station CSV filename format: {csv_path.name}")
        site_id, site_num_str, station_name, agency = match.groups()
        parsed.append((int(site_num_str), site_id, station_name, agency, csv_path.name))

    parsed.sort(key=lambda item: item[0])
    discovered = [
        StationSpec(
            station_idx=idx,
            site_id=site_id,
            station_name=station_name,
            agency=agency,
            filename=filename,
        )
        for idx, (_, site_id, station_name, agency, filename) in enumerate(parsed)
    ]

    if tuple(discovered) != LONG_RUNNING_STATIONS:
        raise ValueError(
            f"Discovered 2010 stations {discovered} do not match canonical "
            f"LONG_RUNNING_STATIONS {LONG_RUNNING_STATIONS}"
        )

    for year in years:
        year_dir = dataset_path / str(int(year))
        if not year_dir.is_dir():
            raise FileNotFoundError(f"Missing year directory: {year_dir}")
        for station in discovered:
            station_file = year_dir / station.filename
            if not station_file.is_file():
                raise FileNotFoundError(
                    f"Missing station file for {station.site_id} in {year}: {station_file}"
                )

    return discovered


def load_station_raw(
    dataset_dir: str | Path,
    station: StationSpec,
    years: Sequence[int] = DATASET_YEARS,
) -> StationRawData:
    """Load one station across years in ascending order and align to a 1h DatetimeIndex."""
    dataset_path = Path(dataset_dir)
    ordered_years = sorted(int(year) for year in years)

    frames: list[pd.DataFrame] = []
    empty_years: list[int] = []
    raw_rows = 0

    for year in ordered_years:
        csv_path = dataset_path / str(year) / station.filename
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing station CSV: {csv_path}")

        year_df = pd.read_csv(
            csv_path,
            encoding="utf-8",
            na_values=["NA", ""],
            keep_default_na=True,
            low_memory=False,
        )
        if tuple(year_df.columns) != ALL_CSV_COLUMNS:
            raise ValueError(
                f"Schema mismatch in {csv_path}: expected {ALL_CSV_COLUMNS}, "
                f"got {tuple(year_df.columns)}"
            )

        if year_df.empty:
            empty_years.append(year)
            continue

        year_df["Timestamp"] = pd.to_datetime(
            year_df["Timestamp"],
            format="%Y-%m-%d %H:%M:%S",
            errors="raise",
        )
        for col in MEASUREMENT_COLUMNS:
            year_df[col] = pd.to_numeric(year_df[col], errors="coerce").astype(np.float32)

        raw_rows += len(year_df)
        frames.append(year_df)

    if not frames:
        raise ValueError(f"No non-empty observations found for station {station.site_id}")

    combined = pd.concat(frames, axis=0, ignore_index=True)
    combined = combined.sort_values("Timestamp", kind="mergesort")
    combined = combined.drop_duplicates(subset=["Timestamp"], keep="first")
    combined = combined.set_index("Timestamp")[list(MEASUREMENT_COLUMNS)]

    if not ((combined.index.minute == 0).all() and (combined.index.second == 0).all()):
        raise ValueError(f"Non-hourly timestamps found in raw data for {station.site_id}")

    full_idx = pd.date_range(
        start=combined.index.min(),
        end=combined.index.max(),
        freq="1h",
        name="Timestamp",
    )
    reindexed = combined.reindex(full_idx).astype(np.float32)

    if not reindexed.index.is_monotonic_increasing:
        raise ValueError(f"Reindexed timestamps are not monotonic for {station.site_id}")
    if not reindexed.index.is_unique:
        raise ValueError(f"Reindexed timestamps are not unique for {station.site_id}")
    if not ((reindexed.index.minute == 0).all() and (reindexed.index.second == 0).all()):
        raise ValueError(f"Non-hourly timestamps remain after reindex for {station.site_id}")

    return StationRawData(
        station_idx=station.station_idx,
        site_id=station.site_id,
        station_name=station.station_name,
        agency=station.agency,
        df=reindexed,
        raw_rows=raw_rows,
        reindexed_rows=len(reindexed),
        missing_hours_inserted=len(reindexed) - len(combined),
        empty_years=tuple(empty_years),
    )


def load_all_stations(dataset_dir: str | Path = "dataset") -> list[StationRawData]:
    """Validate dataset coverage and load all 10 long-running stations (2010-2026)."""
    dataset_path = Path(dataset_dir)
    load_station_coverage(dataset_path)
    stations = discover_long_running_stations(dataset_path)
    return [load_station_raw(dataset_path, station) for station in stations]
