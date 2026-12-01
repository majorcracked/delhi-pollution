"""Canonical CPCB dataset schema, station registry, and split constants."""

from __future__ import annotations

from dataclasses import dataclass

# Exact 25 UTF-8 CSV headers verified against dataset/DATA_DICTIONARY.md
# and dataset/2010/site_113_Shadipur_Delhi_CPCB_1Hr.csv:
#   µ = U+00B5, ³ = U+00B3, ° = U+00B0
ALL_CSV_COLUMNS: tuple[str, ...] = (
    "Timestamp",
    "PM2.5 (\u00b5g/m\u00b3)",
    "PM10 (\u00b5g/m\u00b3)",
    "NO (\u00b5g/m\u00b3)",
    "NO2 (\u00b5g/m\u00b3)",
    "NOx (ppb)",
    "NH3 (\u00b5g/m\u00b3)",
    "SO2 (\u00b5g/m\u00b3)",
    "CO (mg/m\u00b3)",
    "Ozone (\u00b5g/m\u00b3)",
    "Benzene (\u00b5g/m\u00b3)",
    "Toluene (\u00b5g/m\u00b3)",
    "Xylene (\u00b5g/m\u00b3)",
    "O Xylene (\u00b5g/m\u00b3)",
    "Eth-Benzene (\u00b5g/m\u00b3)",
    "MP-Xylene (\u00b5g/m\u00b3)",
    "AT (\u00b0C)",
    "RH (%)",
    "WS (m/s)",
    "WD (deg)",
    "RF (mm)",
    "TOT-RF (mm)",
    "SR (W/mt2)",
    "BP (mmHg)",
    "VWS (m/s)",
)

MEASUREMENT_COLUMNS: tuple[str, ...] = ALL_CSV_COLUMNS[1:]

# 6 criteria pollutant targets predicted at t+1
TARGET_COLUMNS: tuple[str, ...] = (
    "PM2.5 (\u00b5g/m\u00b3)",
    "PM10 (\u00b5g/m\u00b3)",
    "NO2 (\u00b5g/m\u00b3)",
    "SO2 (\u00b5g/m\u00b3)",
    "CO (mg/m\u00b3)",
    "Ozone (\u00b5g/m\u00b3)",
)

# 14 retained physical columns (6 criteria pollutants + 3 co-pollutants + 5 meteorology)
PHYSICAL_FEATURE_COLUMNS: tuple[str, ...] = TARGET_COLUMNS + (
    "NO (\u00b5g/m\u00b3)",
    "NOx (ppb)",
    "NH3 (\u00b5g/m\u00b3)",
    "RH (%)",
    "WS (m/s)",
    "WD (deg)",
    "TOT-RF (mm)",
    "SR (W/mt2)",
)

# 13 continuous physical columns passed through StandardScaler; WD (deg) becomes wd_sin/wd_cos
SCALED_PHYSICAL_COLUMNS: tuple[str, ...] = tuple(
    col for col in PHYSICAL_FEATURE_COLUMNS if col != "WD (deg)"
)

# Exact cyclical encoding periods (hours per day, Julian-year days per year)
HOURS_PER_DAY: float = 24.0
DAYS_PER_YEAR: float = 365.25

# Causal backward-looking rolling feature configuration (3 pollutants x 2 windows x 2 stats = 12)
ROLLING_POLLUTANTS: tuple[str, ...] = (
    "PM2.5 (\u00b5g/m\u00b3)",
    "PM10 (\u00b5g/m\u00b3)",
    "NO2 (\u00b5g/m\u00b3)",
)
ROLLING_WINDOWS: tuple[int, ...] = (6, 24)
ROLLING_FEATURE_COLUMNS: tuple[str, ...] = tuple(
    f"{col}_roll{window}_{stat}"
    for col in ROLLING_POLLUTANTS
    for window in ROLLING_WINDOWS
    for stat in ("mean", "std")
)

# All 6 criteria target pollutants receive 1h/3h velocity features so every
# residual target (delta_y = y_{t+1} - y_t) has explicit momentum inputs (6 x 2 = 12).
VELOCITY_POLLUTANTS: tuple[str, ...] = TARGET_COLUMNS
VELOCITY_LAGS: tuple[int, ...] = (1, 3)
VELOCITY_FEATURE_COLUMNS: tuple[str, ...] = tuple(
    f"{col}_vel{lag}"
    for col in VELOCITY_POLLUTANTS
    for lag in VELOCITY_LAGS
)

# All 37 continuous features standardized by SplitScaler (13 physical + 12 rolling + 12 velocity).
# Keeping SCALED_PHYSICAL_COLUMNS first preserves TARGET_COLUMNS at feature indices 0..5.
CONTINUOUS_FEATURE_COLS: tuple[str, ...] = (
    SCALED_PHYSICAL_COLUMNS + ROLLING_FEATURE_COLUMNS + VELOCITY_FEATURE_COLUMNS
)

# 10 dropped columns (sparse BTEX/meteorology columns excluded per Phase 1 missingness audit)
DROPPED_COLUMNS: tuple[str, ...] = tuple(
    col for col in MEASUREMENT_COLUMNS if col not in PHYSICAL_FEATURE_COLUMNS
)


@dataclass(frozen=True)
class StationSpec:
    """Metadata specification for one long-running CPCB/DPCC monitoring station."""

    station_idx: int
    site_id: str
    station_name: str
    agency: str
    filename: str


# All 10 long-running stations present across 2010-2026 in ascending numeric site_id order
LONG_RUNNING_STATIONS: tuple[StationSpec, ...] = (
    StationSpec(0, "site_113", "Shadipur", "CPCB", "site_113_Shadipur_Delhi_CPCB_1Hr.csv"),
    StationSpec(
        1,
        "site_114",
        "IHBAS_Dilshad_Garden",
        "CPCB",
        "site_114_IHBAS_Dilshad_Garden_Delhi_CPCB_1Hr.csv",
    ),
    StationSpec(2, "site_115", "NSIT_Dwarka", "CPCB", "site_115_NSIT_Dwarka_Delhi_CPCB_1Hr.csv"),
    StationSpec(3, "site_117", "ITO", "CPCB", "site_117_ITO_Delhi_CPCB_1Hr.csv"),
    StationSpec(4, "site_118", "DTU", "CPCB", "site_118_DTU_Delhi_CPCB_1Hr.csv"),
    StationSpec(5, "site_119", "Sirifort", "CPCB", "site_119_Sirifort_Delhi_CPCB_1Hr.csv"),
    StationSpec(6, "site_122", "Mandir_Marg", "DPCC", "site_122_Mandir_Marg_Delhi_DPCC_1Hr.csv"),
    StationSpec(7, "site_124", "R_K_Puram", "DPCC", "site_124_R_K_Puram_Delhi_DPCC_1Hr.csv"),
    StationSpec(8, "site_125", "Punjabi_Bagh", "DPCC", "site_125_Punjabi_Bagh_Delhi_DPCC_1Hr.csv"),
    StationSpec(9, "site_301", "Anand_Vihar", "DPCC", "site_301_Anand_Vihar_Delhi_DPCC_1Hr.csv"),
)

STATION_BY_SITE_ID: dict[str, StationSpec] = {
    station.site_id: station for station in LONG_RUNNING_STATIONS
}

# Chronological split bounds (2010-2022 train, 2023-2024 val, 2025-2026 test)
TRAIN_START_YEAR: int = 2010
TRAIN_END_YEAR: int = 2022
TRAIN_YEARS: tuple[int, ...] = tuple(range(TRAIN_START_YEAR, TRAIN_END_YEAR + 1))
VAL_YEARS: tuple[int, ...] = (2023, 2024)
TEST_YEARS: tuple[int, ...] = (2025, 2026)
DATASET_YEARS: tuple[int, ...] = tuple(range(TRAIN_START_YEAR, TEST_YEARS[-1] + 1))

TRAIN_END_TS: str = "2022-12-31 23:00:00"
VAL_START_TS: str = "2023-01-01 00:00:00"
VAL_END_TS: str = "2024-12-31 23:00:00"
TEST_START_TS: str = "2025-01-01 00:00:00"

# Bounded short-gap forward-fill horizon (hours)
DEFAULT_FFILL_LIMIT: int = 6

# Physical domain clipping bounds applied before scaling (min, max; None = unbounded)
PHYSICAL_CLIP_BOUNDS: dict[str, tuple[float | None, float | None]] = {
    col: ((0.0, 200.0) if col == "TOT-RF (mm)" else (0.0, None))
    for col in PHYSICAL_FEATURE_COLUMNS
}

# Pointwise CPCB sensor-glitch upper bounds (readings above these are masked as NaN)
TARGET_GLITCH_UPPER_BOUNDS: dict[str, float] = {
    "PM2.5 (\u00b5g/m\u00b3)": 600.0,
    "PM10 (\u00b5g/m\u00b3)": 800.0,
    "NO2 (\u00b5g/m\u00b3)": 300.0,
    "SO2 (\u00b5g/m\u00b3)": 120.0,
    "CO (mg/m\u00b3)": 15.0,
    "Ozone (\u00b5g/m\u00b3)": 300.0,
}

# Isolated single-hour target spike threshold (in train-fit target std units)
ISOLATED_SPIKE_STD_THRESHOLD: float = 1.5
