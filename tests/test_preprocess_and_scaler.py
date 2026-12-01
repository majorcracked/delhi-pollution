"""Unit tests for leakage-free preprocessing, causal cleaning, and SplitScaler."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.constants import (
    CONTINUOUS_FEATURE_COLS,
    DAYS_PER_YEAR,
    HOURS_PER_DAY,
    LONG_RUNNING_STATIONS,
    MEASUREMENT_COLUMNS,
    PHYSICAL_FEATURE_COLUMNS,
    ROLLING_FEATURE_COLUMNS,
    ROLLING_POLLUTANTS,
    ROLLING_WINDOWS,
    SCALED_PHYSICAL_COLUMNS,
    TARGET_COLUMNS,
    VELOCITY_FEATURE_COLUMNS,
    VELOCITY_LAGS,
    VELOCITY_POLLUTANTS,
)
from src.data.loader import StationRawData
from src.data.preprocess import get_feature_names, preprocess_all_stations
from src.data.scaler import SplitScaler


def _make_station_raw(
    station_idx: int,
    timestamps: pd.DatetimeIndex,
    base_value: float = 20.0,
    seed: int = 0,
) -> StationRawData:
    """Construct a synthetic 1h-aligned StationRawData panel for unit testing."""
    rng = np.random.default_rng(seed + station_idx)
    n_rows = len(timestamps)
    data = {}
    for col_idx, col in enumerate(MEASUREMENT_COLUMNS):
        if col == "WD (deg)":
            vals = np.mod(np.arange(n_rows, dtype=np.float32) * 30.0, 360.0)
        elif col == "TOT-RF (mm)":
            vals = rng.uniform(0.0, 5.0, size=n_rows).astype(np.float32)
        else:
            vals = (
                base_value
                + col_idx
                + rng.uniform(0.5, 10.0, size=n_rows)
            ).astype(np.float32)
        data[col] = vals

    df = pd.DataFrame(data, index=timestamps).astype(np.float32)
    df.index.name = "Timestamp"
    spec = LONG_RUNNING_STATIONS[station_idx]
    return StationRawData(
        station_idx=spec.station_idx,
        site_id=spec.site_id,
        station_name=spec.station_name,
        agency=spec.agency,
        df=df,
        raw_rows=n_rows,
        reindexed_rows=n_rows,
        missing_hours_inserted=0,
        empty_years=(),
    )


class TestSplitScaler(unittest.TestCase):
    """Tests for train-only SplitScaler fitting, masking, inverse transform, and JSON."""

    def test_observed_only_target_stats_and_zero_mask_propagation(self) -> None:
        """Target mean/scale must ignore unobserved entries and never emit NaNs."""
        x = np.array(
            [[1.0, np.nan], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]],
            dtype=np.float32,
        )
        y = np.array(
            [[10.0, np.nan], [20.0, 40.0], [30.0, 60.0], [np.nan, 80.0]],
            dtype=np.float32,
        )
        mask = ~np.isnan(y)

        scaler = SplitScaler.fit(
            x,
            y,
            mask,
            scaled_feature_columns=("f1", "f2"),
            target_columns=("t1", "t2"),
        )

        np.testing.assert_allclose(scaler.feature_medians, [4.0, 6.0], atol=1e-5)
        np.testing.assert_allclose(scaler.target_mean, [20.0, 60.0], atol=1e-5)
        expected_std_t1 = np.std([10.0, 20.0, 30.0])
        expected_std_t2 = np.std([40.0, 60.0, 80.0])
        np.testing.assert_allclose(
            scaler.target_scale, [expected_std_t1, expected_std_t2], atol=1e-5
        )

        xt = scaler.transform_features(x)
        yt = scaler.transform_targets(y, mask)
        self.assertTrue(np.isfinite(xt).all())
        self.assertTrue(np.isfinite(yt).all())
        self.assertEqual(yt[0, 1], 0.0)
        self.assertEqual(yt[3, 0], 0.0)

        inv_np = scaler.inverse_transform_targets(yt)
        inv_pt = scaler.inverse_transform_targets(torch.from_numpy(yt))
        np.testing.assert_allclose(inv_np[mask], y[mask], atol=1e-5)
        np.testing.assert_allclose(inv_pt.numpy()[mask], y[mask], atol=1e-5)

        if torch.cuda.is_available():
            yt_cuda = torch.from_numpy(yt).cuda()
            inv_cuda = scaler.inverse_transform_targets(yt_cuda)
            self.assertEqual(inv_cuda.device.type, "cuda")
            np.testing.assert_allclose(inv_cuda.cpu().numpy()[mask], y[mask], atol=1e-5)

        with tempfile.TemporaryDirectory() as tmp_dir:
            json_path = Path(tmp_dir) / "scaler.json"
            scaler.save(json_path)
            loaded = SplitScaler.load(json_path)
            self.assertEqual(loaded.scaled_feature_columns, scaler.scaled_feature_columns)
            self.assertEqual(loaded.target_columns, scaler.target_columns)
            np.testing.assert_array_equal(loaded.feature_medians, scaler.feature_medians)
            np.testing.assert_array_equal(loaded.feature_mean, scaler.feature_mean)
            np.testing.assert_array_equal(loaded.feature_scale, scaler.feature_scale)
            np.testing.assert_array_equal(loaded.target_mean, scaler.target_mean)
            np.testing.assert_array_equal(loaded.target_scale, scaler.target_scale)

    def test_constant_column_std_guard_and_all_nan_rejection(self) -> None:
        """Constant columns guard scale=1.0; 100% NaN feature column raises ValueError."""
        x = np.array([[5.0, 1.0], [5.0, 2.0]], dtype=np.float32)
        y = np.array([[10.0], [10.0]], dtype=np.float32)
        m = np.ones_like(y, dtype=bool)
        scaler = SplitScaler.fit(
            x, y, m, scaled_feature_columns=("const", "var"), target_columns=("t1",)
        )
        self.assertEqual(scaler.feature_scale[0], 1.0)
        self.assertEqual(scaler.target_scale[0], 1.0)

        x_bad = np.array([[np.nan, 1.0], [np.nan, 2.0]], dtype=np.float32)
        with self.assertRaises(ValueError):
            SplitScaler.fit(
                x_bad,
                y,
                m,
                scaled_feature_columns=("all_nan", "var"),
                target_columns=("t1",),
            )


class TestPreprocessLeakageAndFeatures(unittest.TestCase):
    """Tests for split isolation, causal imputation, clipping, and encodings."""

    def test_zero_val_and_test_leakage_to_scaler_and_train(self) -> None:
        """Mutating val/test to 1e5 must not change SplitScaler or train arrays."""
        ts = pd.date_range("2022-12-31 00:00:00", "2023-01-01 23:00:00", freq="1h")
        ts_test = pd.date_range("2025-01-01 00:00:00", "2025-01-01 23:00:00", freq="1h")
        full_ts = ts.append(ts_test)

        s0_clean = _make_station_raw(0, full_ts, base_value=15.0, seed=10)
        s1_clean = _make_station_raw(1, full_ts, base_value=25.0, seed=20)
        s0_clean.df.iloc[2, 0] = np.nan
        s1_clean.df.iloc[5, 3] = np.nan

        s0_perturbed = StationRawData(
            station_idx=s0_clean.station_idx,
            site_id=s0_clean.site_id,
            station_name=s0_clean.station_name,
            agency=s0_clean.agency,
            df=s0_clean.df.copy(),
            raw_rows=s0_clean.raw_rows,
            reindexed_rows=s0_clean.reindexed_rows,
            missing_hours_inserted=0,
            empty_years=(),
        )
        s1_perturbed = StationRawData(
            station_idx=s1_clean.station_idx,
            site_id=s1_clean.site_id,
            station_name=s1_clean.station_name,
            agency=s1_clean.agency,
            df=s1_clean.df.copy(),
            raw_rows=s1_clean.raw_rows,
            reindexed_rows=s1_clean.reindexed_rows,
            missing_hours_inserted=0,
            empty_years=(),
        )

        # Inject extreme values strictly inside val (2023) and test (2025).
        val_or_test_mask_0 = s0_perturbed.df.index >= pd.Timestamp("2023-01-01 00:00:00")
        val_or_test_mask_1 = s1_perturbed.df.index >= pd.Timestamp("2023-01-01 00:00:00")
        for col in PHYSICAL_FEATURE_COLUMNS:
            if col != "WD (deg)":
                s0_perturbed.df.loc[val_or_test_mask_0, col] = np.float32(1e5)
                s1_perturbed.df.loc[val_or_test_mask_1, col] = np.float32(1e5)

        splits_a, scaler_a, fnames_a = preprocess_all_stations(
            [s0_clean, s1_clean],
            glitch_upper_bounds=None,
            spike_std_threshold=None,
        )
        splits_b, scaler_b, fnames_b = preprocess_all_stations(
            [s0_perturbed, s1_perturbed],
            glitch_upper_bounds=None,
            spike_std_threshold=None,
        )

        self.assertEqual(fnames_a, fnames_b)
        self.assertEqual(len(fnames_a), 67)
        self.assertEqual(scaler_a.scaled_feature_columns, CONTINUOUS_FEATURE_COLS)
        self.assertEqual(len(scaler_a.feature_mean), 37)
        np.testing.assert_array_equal(scaler_a.feature_medians, scaler_b.feature_medians)
        np.testing.assert_array_equal(scaler_a.feature_mean, scaler_b.feature_mean)
        np.testing.assert_array_equal(scaler_a.feature_scale, scaler_b.feature_scale)
        np.testing.assert_array_equal(scaler_a.target_mean, scaler_b.target_mean)
        np.testing.assert_array_equal(scaler_a.target_scale, scaler_b.target_scale)

        for arr_a, arr_b in zip(splits_a["train"], splits_b["train"], strict=True):
            np.testing.assert_array_equal(arr_a.X, arr_b.X)
            np.testing.assert_array_equal(arr_a.y, arr_b.y)
            np.testing.assert_array_equal(arr_a.target_mask, arr_b.target_mask)

    def test_no_split_boundary_ffill_and_no_causal_lookahead(self) -> None:
        """2022-12-31 23:00 must not ffill into 2023-01-01 00:00, and t+1 never leaks to t."""
        train_ts = pd.date_range("2022-12-31 12:00:00", "2022-12-31 23:00:00", freq="1h")
        val_ts = pd.date_range("2023-01-01 00:00:00", "2023-01-01 11:00:00", freq="1h")
        test_ts = pd.date_range("2025-01-01 00:00:00", "2025-01-01 05:00:00", freq="1h")
        full_ts = train_ts.append(val_ts).append(test_ts)

        station = _make_station_raw(0, full_ts, base_value=20.0, seed=5)
        pm25_col = TARGET_COLUMNS[0]

        # Known extreme boundary value at last train timestamp and NaN at first val timestamp.
        station.df.loc[pd.Timestamp("2022-12-31 23:00:00"), pm25_col] = np.float32(420.0)
        station.df.loc[pd.Timestamp("2023-01-01 00:00:00"), pm25_col] = np.nan

        # Inside val: hour t is NaN, hour t+1 is 999.0; hour t-1 is also NaN (after split start).
        station.df.loc[pd.Timestamp("2023-01-01 01:00:00"), pm25_col] = np.nan
        station.df.loc[pd.Timestamp("2023-01-01 02:00:00"), pm25_col] = np.float32(999.0)

        # Also test mutation invariance at t+1 (changing 999.0 -> 5555.0 must not alter t).
        station_mut = StationRawData(
            station_idx=station.station_idx,
            site_id=station.site_id,
            station_name=station.station_name,
            agency=station.agency,
            df=station.df.copy(),
            raw_rows=station.raw_rows,
            reindexed_rows=station.reindexed_rows,
            missing_hours_inserted=0,
            empty_years=(),
        )
        station_mut.df.loc[pd.Timestamp("2023-01-01 02:00:00"), pm25_col] = np.float32(5555.0)

        splits, scaler, fnames = preprocess_all_stations(
            [station],
            glitch_upper_bounds=None,
            spike_std_threshold=None,
        )
        splits_mut, _, _ = preprocess_all_stations(
            [station_mut],
            glitch_upper_bounds=None,
            spike_std_threshold=None,
        )

        pm25_feat_idx = fnames.index(pm25_col)
        pm25_obs_idx = fnames.index(f"obs_{pm25_col}")
        pm25_scaled_idx = SCALED_PHYSICAL_COLUMNS.index(pm25_col)
        expected_median_scaled = (
            scaler.feature_medians[pm25_scaled_idx] - scaler.feature_mean[pm25_scaled_idx]
        ) / scaler.feature_scale[pm25_scaled_idx]

        val_arr = splits["val"][0]
        val_arr_mut = splits_mut["val"][0]

        # 2023-01-01 00:00 (idx 0) and 2023-01-01 01:00 (idx 1) must fall back to train median.
        self.assertAlmostEqual(
            float(val_arr.X[0, pm25_feat_idx]), float(expected_median_scaled), places=5
        )
        self.assertEqual(float(val_arr.X[0, pm25_obs_idx]), 0.0)
        self.assertAlmostEqual(
            float(val_arr.X[1, pm25_feat_idx]), float(expected_median_scaled), places=5
        )
        self.assertEqual(float(val_arr.X[1, pm25_obs_idx]), 0.0)

        # Mutating t+1 (idx 2) leaves t (idx 1) bit-for-bit identical.
        np.testing.assert_array_equal(val_arr.X[1], val_arr_mut.X[1])

    def test_short_gap_ffill_vs_long_gap_fallback_and_unfilled_targets(self) -> None:
        """4h gap ffills causally (obs=0), hour 7+ falls back to median, targets stay masked."""
        train_ts = pd.date_range("2022-12-31 00:00:00", "2022-12-31 23:00:00", freq="1h")
        val_ts = pd.date_range("2023-01-01 00:00:00", "2023-01-01 23:00:00", freq="1h")
        test_ts = pd.date_range("2025-01-01 00:00:00", "2025-01-01 05:00:00", freq="1h")
        full_ts = train_ts.append(val_ts).append(test_ts)

        station = _make_station_raw(0, full_ts, base_value=10.0, seed=7)
        pm25_col = TARGET_COLUMNS[0]

        # Short 4h gap in val: anchor at idx 1 (value=250.0), NaN at idx 2..5.
        station.df.loc[val_ts[1], pm25_col] = np.float32(250.0)
        station.df.loc[val_ts[2:6], pm25_col] = np.nan

        # Long 8h gap in val: anchor at idx 10 (value=310.0), NaN at idx 11..18 (all cols missing at 17).
        station.df.loc[val_ts[10], pm25_col] = np.float32(310.0)
        station.df.loc[val_ts[11:19], pm25_col] = np.nan
        station.df.loc[val_ts[17], list(PHYSICAL_FEATURE_COLUMNS)] = np.nan

        splits, scaler, fnames = preprocess_all_stations(
            [station],
            ffill_limit=6,
            glitch_upper_bounds=None,
            spike_std_threshold=None,
        )
        val_arr = splits["val"][0]

        pm25_feat_idx = fnames.index(pm25_col)
        pm25_obs_idx = fnames.index(f"obs_{pm25_col}")
        pm25_scaled_idx = SCALED_PHYSICAL_COLUMNS.index(pm25_col)
        mean_v = float(scaler.feature_mean[pm25_scaled_idx])
        scale_v = float(scaler.feature_scale[pm25_scaled_idx])
        med_scaled = (float(scaler.feature_medians[pm25_scaled_idx]) - mean_v) / scale_v

        # 4h gap (idx 2..5): causally filled with 250.0, obs=0.0, target_mask=False, y=0.0.
        expected_250 = (250.0 - mean_v) / scale_v
        for i in range(2, 6):
            self.assertAlmostEqual(float(val_arr.X[i, pm25_feat_idx]), expected_250, places=5)
            self.assertEqual(float(val_arr.X[i, pm25_obs_idx]), 0.0)
            self.assertFalse(bool(val_arr.target_mask[i, 0]))
            self.assertEqual(float(val_arr.y[i, 0]), 0.0)

        # Long 8h gap: idx 11..16 (1..6 hours after anchor) filled with 310.0; idx 17..18 fall back.
        expected_310 = (310.0 - mean_v) / scale_v
        for i in range(11, 17):
            self.assertAlmostEqual(float(val_arr.X[i, pm25_feat_idx]), expected_310, places=5)
            self.assertEqual(float(val_arr.X[i, pm25_obs_idx]), 0.0)
        for i in (17, 18):
            self.assertAlmostEqual(float(val_arr.X[i, pm25_feat_idx]), med_scaled, places=5)
            self.assertEqual(float(val_arr.X[i, pm25_obs_idx]), 0.0)
            self.assertFalse(bool(val_arr.target_mask[i, 0]))
            self.assertEqual(float(val_arr.y[i, 0]), 0.0)

        # Row 17 had all physical columns NaN -> row_has_obs must be False.
        self.assertFalse(bool(val_arr.row_has_obs[17]))
        self.assertTrue(bool(val_arr.row_has_obs[10]))

    def test_clipping_cyclical_encodings_leap_year_and_station_onehot(self) -> None:
        """Verify TOT-RF clipping, WD 0/360 continuity, exact 24/365.25 cycles, and 53/67 features."""
        train_ts = pd.date_range("2022-12-31 00:00:00", "2022-12-31 23:00:00", freq="1h")
        val_ts = pd.date_range("2024-02-29 00:00:00", "2024-02-29 23:00:00", freq="1h").append(
            pd.date_range("2024-12-31 00:00:00", "2024-12-31 23:00:00", freq="1h")
        )
        test_ts = pd.date_range("2025-01-01 00:00:00", "2025-01-01 05:00:00", freq="1h")
        full_ts = train_ts.append(val_ts).append(test_ts)

        station = _make_station_raw(3, full_ts, base_value=12.0, seed=11)
        tot_rf_col = "TOT-RF (mm)"
        wd_col = "WD (deg)"

        # Extreme TOT-RF sensor artifacts in train and val.
        station.df.loc[train_ts[0], tot_rf_col] = np.float32(-0.60)
        station.df.loc[train_ts[1], tot_rf_col] = np.float32(0.0)
        station.df.loc[val_ts[0], tot_rf_col] = np.float32(18019.90)
        station.df.loc[val_ts[1], tot_rf_col] = np.float32(200.0)
        station.df.loc[val_ts[2], tot_rf_col] = np.float32(-0.60)
        station.df.loc[val_ts[3], tot_rf_col] = np.float32(0.0)

        # Wind direction 0 deg and 360 deg equivalence.
        station.df.loc[val_ts[0], wd_col] = np.float32(0.0)
        station.df.loc[val_ts[1], wd_col] = np.float32(360.0)

        splits_67, scaler, fnames_67 = preprocess_all_stations(
            [station],
            include_missing_indicators=True,
            glitch_upper_bounds=None,
            spike_std_threshold=None,
        )
        splits_53, _, fnames_53 = preprocess_all_stations(
            [station],
            include_missing_indicators=False,
            glitch_upper_bounds=None,
            spike_std_threshold=None,
        )
        self.assertEqual(len(fnames_67), 67)
        self.assertEqual(len(fnames_53), 53)
        self.assertEqual(fnames_53, get_feature_names(include_missing_indicators=False))
        self.assertEqual(scaler.scaled_feature_columns, CONTINUOUS_FEATURE_COLS)
        self.assertEqual(len(scaler.feature_mean), 37)

        val_arr = splits_67["val"][0]
        self.assertEqual(splits_53["val"][0].X.shape[1], 53)

        # Clipping equivalence: -0.60 == 0.0 and 18019.90 == 200.0 after scaling.
        tot_rf_idx = fnames_67.index(tot_rf_col)
        self.assertAlmostEqual(
            float(val_arr.X[0, tot_rf_idx]), float(val_arr.X[1, tot_rf_idx]), places=5
        )
        self.assertAlmostEqual(
            float(val_arr.X[2, tot_rf_idx]), float(val_arr.X[3, tot_rf_idx]), places=5
        )
        # Also verify train scaler was not distorted by 18019.90 or -0.60.
        tot_rf_scaled_idx = SCALED_PHYSICAL_COLUMNS.index(tot_rf_col)
        self.assertLess(float(scaler.feature_scale[tot_rf_scaled_idx]), 5.0)

        # Wind cyclical: 0.0 and 360.0 both give (0.0, 1.0).
        wd_sin_idx = fnames_67.index("wd_sin")
        wd_cos_idx = fnames_67.index("wd_cos")
        self.assertAlmostEqual(float(val_arr.X[0, wd_sin_idx]), 0.0, places=5)
        self.assertAlmostEqual(float(val_arr.X[0, wd_cos_idx]), 1.0, places=5)
        self.assertAlmostEqual(float(val_arr.X[1, wd_sin_idx]), 0.0, places=5)
        self.assertAlmostEqual(float(val_arr.X[1, wd_cos_idx]), 1.0, places=5)

        # Exact period 365.25 for day_of_year on leap-year 2024-02-29 (doy=60) and 2024-12-31 (doy=366).
        doy_sin = val_arr.X[:, fnames_67.index("doy_sin")]
        doy_cos = val_arr.X[:, fnames_67.index("doy_cos")]
        self.assertTrue(np.all((doy_sin >= -1.0) & (doy_sin <= 1.0)))
        self.assertTrue(np.all((doy_cos >= -1.0) & (doy_cos <= 1.0)))
        np.testing.assert_allclose(doy_sin**2 + doy_cos**2, 1.0, atol=1e-5)

        self.assertEqual(DAYS_PER_YEAR, 365.25)
        self.assertEqual(HOURS_PER_DAY, 24.0)
        angle_doy_60 = 2.0 * np.pi * ((60.0 - 1.0) / DAYS_PER_YEAR)
        angle_doy_366 = 2.0 * np.pi * ((366.0 - 1.0) / DAYS_PER_YEAR)
        np.testing.assert_allclose(doy_sin[:24], np.sin(angle_doy_60), atol=1e-6)
        np.testing.assert_allclose(doy_cos[:24], np.cos(angle_doy_60), atol=1e-6)
        np.testing.assert_allclose(doy_sin[24:], np.sin(angle_doy_366), atol=1e-6)
        np.testing.assert_allclose(doy_cos[24:], np.cos(angle_doy_366), atol=1e-6)

        # Exact period 24.0 for hour_of_day across all 24 hours.
        hour_sin = val_arr.X[:, fnames_67.index("hour_sin")]
        hour_cos = val_arr.X[:, fnames_67.index("hour_cos")]
        expected_hour_angles = 2.0 * np.pi * (np.arange(24, dtype=np.float64) / HOURS_PER_DAY)
        np.testing.assert_allclose(hour_sin[:24], np.sin(expected_hour_angles), atol=1e-6)
        np.testing.assert_allclose(hour_cos[:24], np.cos(expected_hour_angles), atol=1e-6)

        # Station one-hot sums to 1.0 and activates station_idx=3 (site_117).
        station_cols = [
            fnames_67.index(f"station_{spec.site_id}") for spec in LONG_RUNNING_STATIONS
        ]
        onehot_block = val_arr.X[:, station_cols]
        np.testing.assert_allclose(onehot_block.sum(axis=1), 1.0, atol=1e-6)
        self.assertTrue(np.all(onehot_block[:, 3] == 1.0))

    def test_causal_rolling_and_velocity_exact_math_and_zero_padding(self) -> None:
        """Verify exact 6h/24h rolling mean & ddof=0 std and 1h/3h velocity with 0.0 padding."""
        train_ts = pd.date_range("2022-12-30 00:00:00", periods=25, freq="1h")
        val_ts = pd.date_range("2023-01-01 00:00:00", periods=40, freq="1h")
        test_ts = pd.date_range("2025-01-01 00:00:00", periods=6, freq="1h")
        full_ts = train_ts.append(val_ts).append(test_ts)

        station = _make_station_raw(0, full_ts, base_value=15.0, seed=3)

        # Construct deterministic train columns with exact known medians (t_idx=12 -> 32 + 2*k).
        for k, col in enumerate(TARGET_COLUMNS):
            station.df.loc[train_ts, col] = (
                20.0 + 2.0 * k + np.arange(len(train_ts), dtype=np.float32)
            )

        val_head = np.array(
            [10, 12, 16, 16, 20, 26, 30, 22, 18, 14, 14, 28, 34, 40, 25, 19],
            dtype=np.float64,
        )
        val_tail = np.array([15, 25, 35, 35, 30, 20, 10, 50], dtype=np.float64)

        for k, col in enumerate(TARGET_COLUMNS):
            offset = 3.0 * k
            series_vals = np.full(40, np.nan, dtype=np.float32)
            series_vals[:16] = (val_head + offset).astype(np.float32)
            # Hours 16..31 stay NaN (16h blackout > ffill_limit=6).
            series_vals[32:] = (val_tail + offset).astype(np.float32)
            station.df.loc[val_ts, col] = series_vals

        splits, scaler, fnames = preprocess_all_stations(
            [station],
            ffill_limit=6,
            glitch_upper_bounds=None,
            spike_std_threshold=None,
        )
        val_arr = splits["val"][0]
        self.assertTrue(np.isfinite(val_arr.X).all())
        self.assertEqual(len(ROLLING_FEATURE_COLUMNS), 12)
        self.assertEqual(len(VELOCITY_FEATURE_COLUMNS), 12)

        # Recover unscaled continuous features via SplitScaler parameters.
        unscaled_cont = (
            val_arr.X[:, : len(CONTINUOUS_FEATURE_COLS)] * scaler.feature_scale
            + scaler.feature_mean
        )

        for k, col in enumerate(TARGET_COLUMNS):
            offset = 3.0 * k
            expected_train_median = 32.0 + 2.0 * k
            phys_idx = SCALED_PHYSICAL_COLUMNS.index(col)
            self.assertAlmostEqual(
                float(scaler.feature_medians[phys_idx]), expected_train_median, places=5
            )

            # Independently build expected causally imputed trajectory.
            expected_x = np.empty(40, dtype=np.float64)
            expected_x[:16] = val_head + offset
            expected_x[16:22] = val_head[15] + offset  # 6h causal ffill
            expected_x[22:32] = expected_train_median  # post-limit median fallback
            expected_x[32:] = val_tail + offset

            if col in ROLLING_POLLUTANTS:
                for window in ROLLING_WINDOWS:
                    exp_mean = np.array(
                        [
                            np.mean(expected_x[max(0, t - window + 1) : t + 1])
                            for t in range(40)
                        ],
                        dtype=np.float64,
                    )
                    exp_std = np.array(
                        [
                            np.std(expected_x[max(0, t - window + 1) : t + 1], ddof=0)
                            for t in range(40)
                        ],
                        dtype=np.float64,
                    )
                    mean_idx = fnames.index(f"{col}_roll{window}_mean")
                    std_idx = fnames.index(f"{col}_roll{window}_std")

                    np.testing.assert_allclose(
                        unscaled_cont[:, mean_idx], exp_mean, atol=1e-4, rtol=1e-5
                    )
                    np.testing.assert_allclose(
                        unscaled_cont[:, std_idx], exp_std, atol=1e-4, rtol=1e-5
                    )

                    # Explicit t=0 check: mean == x_0 and std == 0.0.
                    expected_t0_mean_scaled = (
                        expected_x[0] - float(scaler.feature_mean[mean_idx])
                    ) / float(scaler.feature_scale[mean_idx])
                    expected_zero_std_scaled = (
                        0.0 - float(scaler.feature_mean[std_idx])
                    ) / float(scaler.feature_scale[std_idx])
                    self.assertAlmostEqual(
                        float(val_arr.X[0, mean_idx]), expected_t0_mean_scaled, places=5
                    )
                    self.assertAlmostEqual(
                        float(val_arr.X[0, std_idx]), expected_zero_std_scaled, places=5
                    )

                    if window == 6:
                        # Explicit partial windows (t=1..5) and sliding drop (t=6).
                        for t in range(1, 6):
                            self.assertAlmostEqual(
                                float(unscaled_cont[t, mean_idx]),
                                float(np.mean(expected_x[: t + 1])),
                                places=4,
                            )
                            self.assertAlmostEqual(
                                float(unscaled_cont[t, std_idx]),
                                float(np.std(expected_x[: t + 1], ddof=0)),
                                places=4,
                            )
                        self.assertAlmostEqual(
                            float(unscaled_cont[6, mean_idx]),
                            float(np.mean(expected_x[1:7])),
                            places=4,
                        )
                        self.assertAlmostEqual(
                            float(unscaled_cont[6, std_idx]),
                            float(np.std(expected_x[1:7], ddof=0)),
                            places=4,
                        )
                        # Constant median-fallback segment (t=27..31) has exact 0.0 6h std.
                        for t in range(27, 32):
                            self.assertAlmostEqual(
                                float(val_arr.X[t, std_idx]),
                                expected_zero_std_scaled,
                                places=5,
                            )

            if col in VELOCITY_POLLUTANTS:
                for lag in VELOCITY_LAGS:
                    exp_vel = np.zeros(40, dtype=np.float64)
                    exp_vel[lag:] = expected_x[lag:] - expected_x[:-lag]
                    vel_idx = fnames.index(f"{col}_vel{lag}")
                    np.testing.assert_allclose(
                        unscaled_cont[:, vel_idx], exp_vel, atol=1e-4, rtol=1e-5
                    )
                    expected_zero_vel_scaled = (
                        0.0 - float(scaler.feature_mean[vel_idx])
                    ) / float(scaler.feature_scale[vel_idx])
                    np.testing.assert_allclose(
                        val_arr.X[:lag, vel_idx],
                        expected_zero_vel_scaled,
                        atol=1e-5,
                    )

    def test_rolling_and_velocity_zero_cross_split_and_cross_station_leakage(self) -> None:
        """Verify 1e5 boundary spikes, t+1 mutations, and station-0 spikes never leak."""
        train_ts = pd.date_range("2022-12-31 00:00:00", "2022-12-31 23:00:00", freq="1h")
        val_ts = pd.date_range("2023-01-01 00:00:00", "2023-01-01 23:00:00", freq="1h").append(
            pd.date_range("2024-12-31 00:00:00", "2024-12-31 23:00:00", freq="1h")
        )
        test_ts = pd.date_range("2025-01-01 00:00:00", "2025-01-01 23:00:00", freq="1h")
        full_ts = train_ts.append(val_ts).append(test_ts)

        s0_base = _make_station_raw(0, full_ts, base_value=15.0, seed=101)
        s1_base = _make_station_raw(1, full_ts, base_value=30.0, seed=202)

        # Keep train medians invariant when replacing train_ts[-1] (500.0 -> 1e5):
        # all earlier train rows stay < 100.0 while both stations' last train row is 500.0.
        for col in SCALED_PHYSICAL_COLUMNS:
            s0_base.df.loc[train_ts[:-1], col] = (
                10.0 + np.arange(len(train_ts) - 1, dtype=np.float32)
            )
            s1_base.df.loc[train_ts[:-1], col] = (
                20.0 + np.arange(len(train_ts) - 1, dtype=np.float32)
            )
            s0_base.df.loc[train_ts[-1], col] = np.float32(500.0)
            s1_base.df.loc[train_ts[-1], col] = np.float32(500.0)

        def _clone(st: StationRawData) -> StationRawData:
            return StationRawData(
                station_idx=st.station_idx,
                site_id=st.site_id,
                station_name=st.station_name,
                agency=st.agency,
                df=st.df.copy(),
                raw_rows=st.raw_rows,
                reindexed_rows=st.reindexed_rows,
                missing_hours_inserted=0,
                empty_years=(),
            )

        splits_base, scaler_base, fnames = preprocess_all_stations([s0_base, s1_base])

        # 1) Extreme spike (1e5) at final train timestamp (2022-12-31 23:00).
        s0_train_spike = _clone(s0_base)
        s1_train_spike = _clone(s1_base)
        for col in SCALED_PHYSICAL_COLUMNS:
            s0_train_spike.df.loc[pd.Timestamp("2022-12-31 23:00:00"), col] = np.float32(1e5)

        splits_tr_spike, scaler_tr_spike, _ = preprocess_all_stations(
            [s0_train_spike, s1_train_spike]
        )
        # Train median was preserved -> train_base_medians identical.
        np.testing.assert_array_equal(
            scaler_base.feature_medians[:13], scaler_tr_spike.feature_medians[:13]
        )
        n_cont = len(CONTINUOUS_FEATURE_COLS)
        val_unscaled_base = (
            splits_base["val"][0].X[:, :n_cont] * scaler_base.feature_scale
            + scaler_base.feature_mean
        )
        val_unscaled_tr_spike = (
            splits_tr_spike["val"][0].X[:, :n_cont] * scaler_tr_spike.feature_scale
            + scaler_tr_spike.feature_mean
        )
        np.testing.assert_allclose(
            val_unscaled_tr_spike[:24], val_unscaled_base[:24], atol=1e-2, rtol=1e-4
        )
        # First val row rolling std & velocities remain exact 0.0 (never leaked from train spike).
        for col in ROLLING_FEATURE_COLUMNS + VELOCITY_FEATURE_COLUMNS:
            if col.endswith("_std") or "_vel" in col:
                c_idx = fnames.index(col)
                expected_zero_scaled = (
                    0.0 - float(scaler_tr_spike.feature_mean[c_idx])
                ) / float(scaler_tr_spike.feature_scale[c_idx])
                self.assertAlmostEqual(
                    float(splits_tr_spike["val"][0].X[0, c_idx]),
                    expected_zero_scaled,
                    places=5,
                )
        # Station 1's unscaled train rolling/velocity features are unaffected by Station 0's spike.
        s1_tr_base = (
            splits_base["train"][1].X[:, :n_cont] * scaler_base.feature_scale
            + scaler_base.feature_mean
        )
        s1_tr_spike = (
            splits_tr_spike["train"][1].X[:, :n_cont] * scaler_tr_spike.feature_scale
            + scaler_tr_spike.feature_mean
        )
        np.testing.assert_allclose(s1_tr_spike, s1_tr_base, atol=1e-2, rtol=1e-4)

        # 2) Extreme spike (1e5) at final val timestamp (2024-12-31 23:00) -> test identical.
        s0_val_spike = _clone(s0_base)
        s1_val_spike = _clone(s1_base)
        for col in SCALED_PHYSICAL_COLUMNS:
            s0_val_spike.df.loc[pd.Timestamp("2024-12-31 23:00:00"), col] = np.float32(1e5)
        splits_val_spike, _, _ = preprocess_all_stations([s0_val_spike, s1_val_spike])
        np.testing.assert_array_equal(
            splits_val_spike["test"][0].X, splits_base["test"][0].X
        )

        # 3) Mutating future timestep t+1 (2023-01-01 06:00) never alters rows 0..5.
        s0_future = _clone(s0_base)
        s1_future = _clone(s1_base)
        for col in SCALED_PHYSICAL_COLUMNS:
            s0_future.df.loc[pd.Timestamp("2023-01-01 06:00:00"), col] = np.float32(1e5)
        splits_future, _, _ = preprocess_all_stations([s0_future, s1_future])
        np.testing.assert_array_equal(
            splits_future["val"][0].X[:6], splits_base["val"][0].X[:6]
        )

        # 4) Mutating all val/test rows of Station 0 never alters Station 1 in any split.
        s0_st_spike = _clone(s0_base)
        s1_st_spike = _clone(s1_base)
        s0_vt_mask = s0_st_spike.df.index >= pd.Timestamp("2023-01-01 00:00:00")
        for col in SCALED_PHYSICAL_COLUMNS:
            s0_st_spike.df.loc[s0_vt_mask, col] = np.float32(1e5)
        splits_st_spike, _, _ = preprocess_all_stations([s0_st_spike, s1_st_spike])
        for split_name in ("train", "val", "test"):
            np.testing.assert_array_equal(
                splits_st_spike[split_name][1].X, splits_base[split_name][1].X
            )


if __name__ == "__main__":
    unittest.main()
