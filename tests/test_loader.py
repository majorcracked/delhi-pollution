"""Unit and integration tests for CPCB station discovery, CSV loading, and 1h alignment."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.constants import (
    ALL_CSV_COLUMNS,
    DATASET_YEARS,
    LONG_RUNNING_STATIONS,
    MEASUREMENT_COLUMNS,
)
from src.data.loader import (
    discover_long_running_stations,
    load_all_stations,
    load_station_coverage,
    load_station_raw,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REAL_DATASET_DIR = PROJECT_ROOT / "dataset"


def _write_station_csv(
    csv_path: Path,
    rows: list[list[str]],
    columns: tuple[str, ...] = ALL_CSV_COLUMNS,
) -> None:
    """Write a UTF-8 CSV file with explicit header and row values."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)


def _make_measurement_row(
    timestamp: str,
    overrides: dict[str, str] | None = None,
    default_val: str = "10.0",
) -> list[str]:
    """Create a 25-column synthetic observation row matching ALL_CSV_COLUMNS."""
    overrides = overrides or {}
    row = [timestamp]
    for col in MEASUREMENT_COLUMNS:
        row.append(overrides.get(col, default_val))
    return row


def _write_coverage_csv(dataset_dir: Path, count_2010: int = 10) -> None:
    """Write a minimal STATION_COVERAGE.csv covering 2010-2026."""
    rows = []
    for year in DATASET_YEARS:
        count = count_2010 if year == 2010 else 10
        rows.append([str(year), str(count), "synthetic coverage"])
    _write_station_csv(
        dataset_dir / "STATION_COVERAGE.csv",
        rows=rows,
        columns=("year", "station_file_count", "coverage_note"),
    )


def _build_synthetic_dataset(
    root: Path,
    include_extra_2018: bool = False,
    omit_station_in_year: tuple[str, int] | None = None,
) -> None:
    """Populate a complete 10-station x 17-year synthetic dataset tree."""
    _write_coverage_csv(root)
    for year in DATASET_YEARS:
        year_dir = root / str(year)
        for station in LONG_RUNNING_STATIONS:
            if omit_station_in_year == (station.site_id, year):
                continue
            rows = [_make_measurement_row(f"{year}-01-01 00:00:00")]
            _write_station_csv(year_dir / station.filename, rows=rows)

        if include_extra_2018 and year == 2018:
            _write_station_csv(
                year_dir / "site_999_Extra_Station_Delhi_CPCB_1Hr.csv",
                rows=[_make_measurement_row("2018-01-01 00:00:00")],
            )


class TestLoaderSynthetic(unittest.TestCase):
    """Edge-case and negative tests for src.data.loader on synthetic temporary CSVs."""

    def test_empty_header_only_2010_starts_at_first_valid_2011_timestamp(self) -> None:
        station = LONG_RUNNING_STATIONS[6]  # site_122 Mandir_Marg
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_station_csv(root / "2010" / station.filename, rows=[])
            _write_station_csv(
                root / "2011" / station.filename,
                rows=[
                    _make_measurement_row("2011-05-01 00:00:00"),
                    _make_measurement_row("2011-05-01 01:00:00"),
                ],
            )
            loaded = load_station_raw(root, station, years=(2010, 2011))

        self.assertEqual(loaded.empty_years, (2010,))
        self.assertEqual(loaded.raw_rows, 2)
        self.assertEqual(loaded.reindexed_rows, 2)
        self.assertEqual(loaded.missing_hours_inserted, 0)
        self.assertEqual(loaded.df.index.min(), pd.Timestamp("2011-05-01 00:00:00"))
        self.assertEqual(loaded.df.index.max(), pd.Timestamp("2011-05-01 01:00:00"))

    def test_na_and_blank_placeholders_parse_to_nan_float32(self) -> None:
        station = LONG_RUNNING_STATIONS[0]
        pm25_col = ALL_CSV_COLUMNS[1]
        pm10_col = ALL_CSV_COLUMNS[2]
        co_col = ALL_CSV_COLUMNS[8]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_station_csv(
                root / "2010" / station.filename,
                rows=[
                    _make_measurement_row(
                        "2010-01-01 00:00:00",
                        overrides={pm25_col: "NA", pm10_col: "", co_col: "1.25"},
                        default_val="42.5",
                    )
                ],
            )
            loaded = load_station_raw(root, station, years=(2010,))

        row = loaded.df.iloc[0]
        self.assertTrue(all(dtype == np.float32 for dtype in loaded.df.dtypes))
        self.assertTrue(np.isnan(row[pm25_col]))
        self.assertTrue(np.isnan(row[pm10_col]))
        self.assertAlmostEqual(float(row[co_col]), 1.25, places=5)
        self.assertAlmostEqual(float(row[ALL_CSV_COLUMNS[4]]), 42.5, places=5)

    def test_multiday_gap_exposed_as_explicit_nan_rows(self) -> None:
        station = LONG_RUNNING_STATIONS[3]  # site_117 ITO
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_station_csv(
                root / "2013" / station.filename,
                rows=[_make_measurement_row("2013-12-31 23:00:00", default_val="25.0")],
            )
            _write_station_csv(
                root / "2014" / station.filename,
                rows=[_make_measurement_row("2014-01-03 00:00:00", default_val="30.0")],
            )
            loaded = load_station_raw(root, station, years=(2013, 2014))

        self.assertEqual(loaded.raw_rows, 2)
        self.assertEqual(loaded.missing_hours_inserted, 48)
        self.assertEqual(loaded.reindexed_rows, 50)
        diffs = loaded.df.index.to_series().diff().dropna()
        self.assertTrue((diffs == pd.Timedelta(hours=1)).all())
        gap_slice = loaded.df.loc["2014-01-01 00:00:00":"2014-01-02 23:00:00"]
        self.assertEqual(len(gap_slice), 48)
        self.assertTrue(gap_slice.isna().all().all())

    def test_extra_post_2017_files_ignored_and_missing_core_file_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_synthetic_dataset(root, include_extra_2018=True)
            discovered = discover_long_running_stations(root)
            self.assertEqual(tuple(discovered), LONG_RUNNING_STATIONS)
            loaded = load_all_stations(root)
            self.assertEqual(len(loaded), 10)
            self.assertEqual({s.site_id for s in loaded}, {s.site_id for s in LONG_RUNNING_STATIONS})

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_synthetic_dataset(root, omit_station_in_year=("site_117", 2018))
            with self.assertRaises(FileNotFoundError):
                discover_long_running_stations(root)

    def test_wrong_or_missing_column_header_raises_value_error(self) -> None:
        station = LONG_RUNNING_STATIONS[0]
        bad_cols = list(ALL_CSV_COLUMNS)
        bad_cols[1] = "PM2.5 (ug/m3)"  # ASCII 'u' instead of UTF-8 'µ'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_station_csv(
                root / "2010" / station.filename,
                rows=[_make_measurement_row("2010-01-01 00:00:00")],
                columns=tuple(bad_cols),
            )
            with self.assertRaises(ValueError):
                load_station_raw(root, station, years=(2010,))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_station_csv(
                root / "2010" / station.filename,
                rows=[_make_measurement_row("2010-01-01 00:00:00")[:-1]],
                columns=ALL_CSV_COLUMNS[:-1],
            )
            with self.assertRaises(ValueError):
                load_station_raw(root, station, years=(2010,))

    def test_invalid_coverage_count_raises_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_coverage_csv(root, count_2010=9)
            with self.assertRaises(ValueError):
                load_station_coverage(root)


class TestLoaderRealDataset(unittest.TestCase):
    """Integration verification against the real ./dataset/ directory."""

    stations = []

    @classmethod
    def setUpClass(cls) -> None:
        if not REAL_DATASET_DIR.is_dir():
            raise FileNotFoundError(f"Expected real dataset directory at {REAL_DATASET_DIR}")
        cls.stations = load_all_stations(REAL_DATASET_DIR)

    def test_ten_long_running_stations_and_exact_row_counts(self) -> None:
        self.assertEqual(len(self.stations), 10)
        self.assertEqual(
            [s.site_id for s in self.stations],
            [s.site_id for s in LONG_RUNNING_STATIONS],
        )
        total_raw = sum(s.raw_rows for s in self.stations)
        total_reindexed = sum(s.reindexed_rows for s in self.stations)
        self.assertEqual(total_raw, 1_408_368)
        self.assertEqual(total_reindexed, 1_409_784)

    def test_site_117_gap_and_empty_years_match_audit(self) -> None:
        by_id = {s.site_id: s for s in self.stations}

        s117 = by_id["site_117"]
        self.assertEqual(s117.raw_rows, 145_392)
        self.assertEqual(s117.reindexed_rows, 146_808)
        self.assertEqual(s117.missing_hours_inserted, 1_416)
        gap_block = s117.df.loc["2014-01-01 00:00:00":"2014-02-28 23:00:00"]
        self.assertEqual(len(gap_block), 1_416)
        self.assertTrue(gap_block.isna().all().all())

        for site_id, station in by_id.items():
            if site_id != "site_117":
                self.assertEqual(station.missing_hours_inserted, 0, site_id)

        self.assertEqual(by_id["site_122"].empty_years, (2010,))
        self.assertEqual(by_id["site_124"].empty_years, (2010,))
        self.assertEqual(by_id["site_125"].empty_years, (2010,))
        self.assertEqual(by_id["site_301"].empty_years, (2010, 2011))
        for site_id in ("site_113", "site_114", "site_115", "site_117", "site_118", "site_119"):
            self.assertEqual(by_id[site_id].empty_years, (), site_id)

    def test_continuous_1h_alignment_end_timestamp_and_dtypes(self) -> None:
        expected_end = pd.Timestamp("2026-09-30 23:00:00")
        for station in self.stations:
            idx = station.df.index
            self.assertEqual(idx.name, "Timestamp", station.site_id)
            self.assertEqual(idx.max(), expected_end, station.site_id)
            self.assertTrue(idx.is_monotonic_increasing, station.site_id)
            self.assertTrue(idx.is_unique, station.site_id)
            self.assertEqual(int(idx.duplicated().sum()), 0, station.site_id)
            self.assertTrue(((idx.minute == 0) & (idx.second == 0)).all(), station.site_id)
            diffs = idx.to_series().diff().dropna()
            self.assertTrue((diffs == pd.Timedelta(hours=1)).all(), station.site_id)
            self.assertEqual(tuple(station.df.columns), MEASUREMENT_COLUMNS, station.site_id)
            self.assertTrue(
                all(dtype == np.float32 for dtype in station.df.dtypes),
                station.site_id,
            )


if __name__ == "__main__":
    unittest.main()
