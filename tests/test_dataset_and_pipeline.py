"""Unit and end-to-end integration tests for dataset windows and caching pipeline."""

from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from src.data import (
    ALL_CSV_COLUMNS,
    LONG_RUNNING_STATIONS,
    PHYSICAL_FEATURE_COLUMNS,
    SCALED_PHYSICAL_COLUMNS,
    TARGET_COLUMNS,
    AirQualityWindowDataset,
    PreparedData,
    SplitScaler,
    StationSplitArrays,
    create_dataloaders,
    get_feature_names,
    load_all_stations,
    load_prepared_data,
    prepare_or_load_data,
    preprocess_all_stations,
    reconstruct_residual_targets,
    save_prepared_data,
)
from src.data.loader import StationRawData

_HOUR_NS = 3_600_000_000_000


def _make_synthetic_station(
    station_idx: int,
    site_id: str,
    station_name: str,
    split_name: str,
    n_rows: int,
    fill_value: float,
    start_ts: str = "2020-01-01 00:00:00",
    blackout_slice: slice | None = None,
    n_features: int = 67,
    y_anchor: np.ndarray | None = None,
) -> StationSplitArrays:
    """Create a deterministic synthetic StationSplitArrays instance."""
    idx = pd.date_range(start=start_ts, periods=n_rows, freq="1h")
    timestamps_ns = idx.as_unit("ns").asi8.astype(np.int64)
    x_arr = np.full((n_rows, n_features), fill_value, dtype=np.float32)
    y_arr = np.full((n_rows, len(TARGET_COLUMNS)), fill_value, dtype=np.float32)
    target_mask = np.ones((n_rows, len(TARGET_COLUMNS)), dtype=bool)
    row_has_obs = np.ones(n_rows, dtype=bool)

    if blackout_slice is not None:
        target_mask[blackout_slice, :] = False
        row_has_obs[blackout_slice] = False
        y_arr[blackout_slice, :] = 0.0

    return StationSplitArrays(
        station_idx=station_idx,
        site_id=site_id,
        station_name=station_name,
        split_name=split_name,
        timestamps_ns=timestamps_ns,
        X=x_arr,
        y=y_arr,
        target_mask=target_mask,
        row_has_obs=row_has_obs,
        y_anchor=y_anchor,
    )


class TestAirQualityWindowDataset(unittest.TestCase):
    """Tests for per-station isolation, blackout exclusion, and invariant checks."""

    def test_cross_station_isolation_and_100h_blackout_exclusion(self) -> None:
        n_rows = 240
        seq_len = 24
        blackout = slice(40, 140)  # 100-hour total blackout

        s0 = _make_synthetic_station(
            station_idx=0,
            site_id="site_113",
            station_name="Shadipur",
            split_name="train",
            n_rows=n_rows,
            fill_value=1.0,
        )
        s1 = _make_synthetic_station(
            station_idx=1,
            site_id="site_117",
            station_name="ITO",
            split_name="train",
            n_rows=n_rows,
            fill_value=2.0,
            blackout_slice=blackout,
        )

        ds = AirQualityWindowDataset(
            [s0, s1], seq_len=seq_len, min_input_obs_ratio=0.25
        )
        inv = ds.verify_invariants()
        self.assertTrue(inv["ok"], msg=f"Invariants failed: {inv}")

        # Expected samples:
        # s0: 240 - 24 = 216
        # s1: t in [24..39] (16 samples, all pre-blackout obs=24 >= 6)
        #   + blackout [40..139] excluded because target_mask is False
        #   + post-blackout: min_obs = ceil(0.25 * 24) = 6 -> first valid t is 140 + 6 = 146
        #     t in [146..239] -> 240 - 146 = 94 samples
        expected_s0 = n_rows - seq_len
        expected_s1 = 16 + (n_rows - (140 + 6))
        self.assertEqual(len(ds), expected_s0 + expected_s1)

        expected_features = len(get_feature_names(include_missing_indicators=True))
        self.assertEqual(expected_features, 67)

        # Every yielded window must belong strictly to one station (never mixes 1.0 and 2.0)
        for idx in range(len(ds)):
            x_win, y_tgt, mask_tgt = ds[idx]
            self.assertEqual(tuple(x_win.shape), (seq_len, expected_features))
            self.assertEqual(tuple(y_tgt.shape), (6,))
            self.assertEqual(tuple(mask_tgt.shape), (6,))
            self.assertEqual(x_win.dtype, torch.float32)
            self.assertEqual(y_tgt.dtype, torch.float32)
            self.assertEqual(mask_tgt.dtype, torch.float32)
            self.assertGreaterEqual(float(mask_tgt.sum().item()), 1.0)

            expected_val = 1.0 if idx < expected_s0 else 2.0
            self.assertTrue(
                torch.all(x_win == expected_val).item(),
                msg=f"Sample {idx} crossed station boundary or mixed values",
            )
            self.assertTrue(torch.all(y_tgt == expected_val).item())

            if idx >= expected_s0:
                t_idx = int(ds.sample_target_idx[idx])
                self.assertFalse(40 <= t_idx < 140)

        meta = ds.get_sample_metadata()
        self.assertEqual(
            list(meta.columns),
            ["sample_idx", "station_idx", "site_id", "station_name", "target_timestamp"],
        )
        self.assertEqual(len(meta), len(ds))
        self.assertEqual(meta.iloc[0]["site_id"], "site_113")
        self.assertEqual(meta.iloc[expected_s0]["site_id"], "site_117")

    def test_timestamp_jump_guard_and_eval_start_offset_alignment(self) -> None:
        s_jump = _make_synthetic_station(
            station_idx=0,
            site_id="site_113",
            station_name="Shadipur",
            split_name="train",
            n_rows=100,
            fill_value=1.0,
        )
        # Inject an artificial 2-hour jump at index 50 (missing 1 hour without reindexing).
        s_jump.timestamps_ns[50:] += _HOUR_NS
        ds_jump = AirQualityWindowDataset([s_jump], seq_len=24, min_input_obs_ratio=0.25)
        inv_jump = ds_jump.verify_invariants()
        self.assertFalse(inv_jump["ok"])
        self.assertFalse(inv_jump["window_continuity_ok"])

        # Out-of-bounds split timestamp guard for val split.
        s_bad_val = _make_synthetic_station(
            station_idx=0,
            site_id="site_113",
            station_name="Shadipur",
            split_name="val",
            n_rows=80,
            fill_value=1.0,
            start_ts="2022-12-30 00:00:00",  # Overlaps train years inside val split
        )
        ds_bad_val = AirQualityWindowDataset([s_bad_val], seq_len=12)
        inv_bad_val = ds_bad_val.verify_invariants()
        self.assertFalse(inv_bad_val["ok"])
        self.assertFalse(inv_bad_val["split_bounds_ok"])

        # Verify eval_start_offset aligns target timestamps cleanly across seq_len=12 vs 24.
        s_clean = _make_synthetic_station(
            station_idx=0,
            site_id="site_113",
            station_name="Shadipur",
            split_name="val",
            n_rows=120,
            fill_value=1.0,
            start_ts="2023-01-01 00:00:00",
        )
        ds_12 = AirQualityWindowDataset([s_clean], seq_len=12, eval_start_offset=24)
        ds_24 = AirQualityWindowDataset([s_clean], seq_len=24, eval_start_offset=24)

        self.assertEqual(len(ds_12), len(ds_24))
        self.assertTrue(
            np.array_equal(
                ds_12.sample_target_timestamps_ns,
                ds_24.sample_target_timestamps_ns,
            )
        )
        self.assertTrue(ds_12.verify_invariants()["ok"])
        self.assertTrue(ds_24.verify_invariants()["ok"])
        self.assertEqual(ds_12[0][0].shape, (12, 67))
        self.assertEqual(ds_24[0][0].shape, (24, 67))

    def test_residual_target_dataset_dropout_anchor_and_reconstruction(self) -> None:
        seq_len = 8
        n_rows = 30
        n_features = len(get_feature_names(include_missing_indicators=True))
        n_targets = len(TARGET_COLUMNS)

        s0 = _make_synthetic_station(
            station_idx=0,
            site_id="site_113",
            station_name="Shadipur",
            split_name="val",
            n_rows=n_rows,
            fill_value=1.0,
            start_ts="2023-01-01 00:00:00",
            n_features=n_features,
        )
        t_vals = np.arange(n_rows, dtype=np.float32)[:, None]
        k_vals = np.arange(n_targets, dtype=np.float32)[None, :]
        s0.y = (0.5 + 0.1 * t_vals + 0.2 * k_vals).astype(np.float32)
        s0.y_anchor = s0.y.copy()

        # Dropout at timestep t=12 for target 0 (causal anchor retains previous value 1.6, NOT 0.0)
        # followed by recovery at t+1=13, plus an unobserved target 2 slot at t+1=13.
        s0.target_mask[12, 0] = False
        s0.y[12, 0] = 0.0
        s0.y_anchor[12, 0] = float(s0.y[11, 0])
        s0.target_mask[13, 2] = False
        s0.y[13, 2] = 0.0

        s1 = _make_synthetic_station(
            station_idx=1,
            site_id="site_117",
            station_name="ITO",
            split_name="val",
            n_rows=n_rows,
            fill_value=2.0,
            start_ts="2023-01-01 00:00:00",
            n_features=n_features,
        )
        s1.y = (-1.0 + 0.05 * t_vals - 0.1 * k_vals).astype(np.float32)
        s1.y_anchor = s1.y.copy()
        s1.target_mask[20, :] = False  # Entire row unobserved -> excluded as a target
        s1.y[20, :] = 0.0
        s1.target_mask[21, 1] = False
        s1.y[21, 1] = 0.0

        ds_abs = AirQualityWindowDataset(
            [s0, s1], seq_len=seq_len, min_input_obs_ratio=0.25, residual_target=False
        )
        ds_res = AirQualityWindowDataset(
            [s0, s1], seq_len=seq_len, min_input_obs_ratio=0.25, residual_target=True
        )
        self.assertEqual(len(ds_abs), len(ds_res))

        inv_res = ds_res.verify_invariants()
        self.assertTrue(inv_res["ok"], msg=f"Residual invariants failed: {inv_res}")
        self.assertTrue(inv_res["y_anchor_ok"])

        anchor_obs_masks = ds_res.get_anchor_obs_masks()
        self.assertEqual(anchor_obs_masks.shape, (len(ds_res), n_targets))
        self.assertEqual(anchor_obs_masks.dtype, torch.float32)

        stations_by_pos = [s0, s1]
        recovery_sample_idx: int | None = None
        for idx in range(len(ds_res)):
            x_abs, y_abs, m_abs = ds_abs[idx]
            sample_res = ds_res[idx]
            self.assertEqual(len(sample_res), 4)
            x_res, dy_res, m_res, anc_res = sample_res

            self.assertTrue(torch.equal(x_abs, x_res))
            self.assertTrue(torch.equal(m_abs, m_res))

            s_pos = int(ds_res.sample_station_pos[idx])
            t_target = int(ds_res.sample_target_idx[idx])
            st = stations_by_pos[s_pos]

            expected_anchor_mask = torch.from_numpy(
                st.target_mask[t_target - 1].astype(np.float32)
            )
            self.assertTrue(torch.equal(anchor_obs_masks[idx], expected_anchor_mask))
            assert st.y_anchor is not None
            self.assertTrue(torch.equal(anc_res, torch.from_numpy(st.y_anchor[t_target - 1])))

            obs = m_res > 0.5
            self.assertTrue(
                torch.allclose(dy_res[obs], (y_abs - anc_res)[obs], atol=1e-6)
            )
            if (~obs).any():
                self.assertTrue(torch.all(dy_res[~obs] == 0.0).item())

            recon_t = reconstruct_residual_targets(dy_res, anc_res)
            recon_np = reconstruct_residual_targets(dy_res.numpy(), anc_res.numpy())
            self.assertIsInstance(recon_t, torch.Tensor)
            self.assertIsInstance(recon_np, np.ndarray)
            self.assertTrue(torch.allclose(recon_t[obs], y_abs[obs], atol=1e-6))
            self.assertTrue(
                np.allclose(recon_np[obs.numpy()], y_abs.numpy()[obs.numpy()], atol=1e-6)
            )

            if s_pos == 0 and t_target == 13:
                recovery_sample_idx = idx

        self.assertIsNotNone(recovery_sample_idx)
        assert recovery_sample_idx is not None
        _, dy_rec, m_rec, anc_rec = ds_res[recovery_sample_idx]
        _, y_rec, _ = ds_abs[recovery_sample_idx]
        self.assertEqual(float(anchor_obs_masks[recovery_sample_idx, 0].item()), 0.0)
        self.assertEqual(float(m_rec[0].item()), 1.0)
        self.assertAlmostEqual(float(anc_rec[0].item()), float(s0.y[11, 0]), places=5)
        self.assertNotAlmostEqual(float(anc_rec[0].item()), 0.0, places=3)
        self.assertAlmostEqual(
            float(dy_rec[0].item()), float(y_rec[0].item() - anc_rec[0].item()), places=5
        )
        self.assertEqual(float(m_rec[2].item()), 0.0)
        self.assertEqual(float(dy_rec[2].item()), 0.0)
        self.assertAlmostEqual(
            float(reconstruct_residual_targets(dy_rec, anc_rec)[0].item()),
            float(y_rec[0].item()),
            places=5,
        )


class TestCachingAndPipelineIntegration(unittest.TestCase):
    """Tests for caching invalidation, public exports, and real dataset DataLoaders."""

    def test_public_exports_and_cache_config_rebuild(self) -> None:
        self.assertEqual(len(ALL_CSV_COLUMNS), 25)
        self.assertEqual(len(TARGET_COLUMNS), 6)
        self.assertEqual(len(PHYSICAL_FEATURE_COLUMNS), 14)
        self.assertEqual(len(SCALED_PHYSICAL_COLUMNS), 13)
        self.assertEqual(len(LONG_RUNNING_STATIONS), 10)
        self.assertTrue(callable(load_all_stations))
        self.assertTrue(callable(preprocess_all_stations))
        self.assertIsNotNone(SplitScaler)
        self.assertIsNotNone(PreparedData)

        # Build a small synthetic StationRawData pair to verify cache hit vs config-mismatch rebuild.
        idx = pd.date_range("2022-12-30 00:00:00", periods=120, freq="1h")
        idx = idx.union(pd.date_range("2023-01-01 00:00:00", periods=72, freq="1h"))
        idx = idx.union(pd.date_range("2025-01-01 00:00:00", periods=72, freq="1h"))

        rng = np.random.default_rng(123)
        df_cols = {
            col: rng.uniform(1.0, 50.0, size=len(idx)).astype(np.float32)
            for col in PHYSICAL_FEATURE_COLUMNS
        }
        # Ensure all 24 measurement columns exist as StationRawData provides them
        for col in ALL_CSV_COLUMNS[1:]:
            if col not in df_cols:
                df_cols[col] = np.full(len(idx), np.nan, dtype=np.float32)

        raw_station = StationRawData(
            station_idx=0,
            site_id="site_113",
            station_name="Shadipur",
            agency="CPCB",
            df=pd.DataFrame(df_cols, index=idx),
            raw_rows=len(idx),
            reindexed_rows=len(idx),
            missing_hours_inserted=0,
            empty_years=(),
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = Path(tmpdir) / "prep_cache"
            with patch(
                "src.data.pipeline.load_all_stations", return_value=[raw_station]
            ) as mock_load:
                prep_1 = prepare_or_load_data(
                    dataset_dir="unused",
                    cache_dir=cache_dir,
                    ffill_limit=6,
                    include_missing_indicators=True,
                )
                self.assertEqual(mock_load.call_count, 1)
                self.assertTrue((cache_dir / "scalers.json").is_file())
                self.assertTrue((cache_dir / "manifest.json").is_file())
                self.assertTrue((cache_dir / "prepared_splits.npz").is_file())

                # Second call with identical config hits disk cache (load_all_stations not called)
                prep_2 = prepare_or_load_data(
                    dataset_dir="unused",
                    cache_dir=cache_dir,
                    ffill_limit=6,
                    include_missing_indicators=True,
                )
                self.assertEqual(mock_load.call_count, 1)
                self.assertEqual(prep_2.feature_names, prep_1.feature_names)
                self.assertTrue(
                    np.allclose(
                        prep_2.splits["train"][0].X, prep_1.splits["train"][0].X
                    )
                )

                # Config mismatch triggers clean rebuild
                prep_3 = prepare_or_load_data(
                    dataset_dir="unused",
                    cache_dir=cache_dir,
                    ffill_limit=3,
                    include_missing_indicators=False,
                )
                self.assertEqual(mock_load.call_count, 2)
                self.assertEqual(
                    len(prep_3.feature_names),
                    len(get_feature_names(include_missing_indicators=False)),
                )
                self.assertEqual(len(prep_3.feature_names), 53)
                self.assertEqual(prep_3.config["ffill_limit"], 3)

                # Direct save/load round-trip verification (including y_anchor)
                roundtrip_dir = Path(tmpdir) / "roundtrip"
                save_prepared_data(prep_3, roundtrip_dir)
                loaded = load_prepared_data(roundtrip_dir)
                self.assertEqual(loaded.feature_names, prep_3.feature_names)
                for split_name in ("train", "val", "test"):
                    orig_anc = prep_3.splits[split_name][0].y_anchor
                    load_anc = loaded.splits[split_name][0].y_anchor
                    self.assertIsNotNone(orig_anc)
                    self.assertIsNotNone(load_anc)
                    assert orig_anc is not None and load_anc is not None
                    self.assertTrue(np.array_equal(load_anc, orig_anc))
                manifest = json.loads(
                    (roundtrip_dir / "manifest.json").read_text(encoding="utf-8")
                )
                self.assertEqual(manifest["config"]["ffill_limit"], 3)
                self.assertTrue(manifest["config"]["has_y_anchor"])

    def test_real_dataset_cache_variable_seq_len_and_dataloaders(self) -> None:
        dataset_dir = Path("dataset")
        cache_dir = Path("checkpoints/preprocessing")
        if not dataset_dir.is_dir():
            self.skipTest("Real ./dataset directory not present")

        # Ensure cache load from checkpoints/preprocessing/ is fast and exact.
        t0 = time.perf_counter()
        prepared = prepare_or_load_data(
            dataset_dir=dataset_dir,
            cache_dir=cache_dir,
        )
        load_elapsed = time.perf_counter() - t0
        self.assertLess(load_elapsed, 5.0, f"Cached load took too long: {load_elapsed:.2f}s")
        expected_n_features = len(get_feature_names(include_missing_indicators=True))
        self.assertEqual(expected_n_features, 67)
        self.assertEqual(len(prepared.feature_names), 67)
        self.assertEqual(len(prepared.scaler.target_columns), 6)
        for split_name in ("train", "val", "test"):
            self.assertEqual(len(prepared.splits[split_name]), 10)
            for st in prepared.splits[split_name]:
                self.assertIsNotNone(st.y_anchor)
                assert st.y_anchor is not None
                self.assertEqual(st.y_anchor.shape, st.y.shape)
                self.assertTrue(np.isfinite(st.y_anchor).all())

        # Build loaders for two different GA sequence lengths (24 and 48) plus residual mode.
        t1 = time.perf_counter()
        loaders_24 = create_dataloaders(
            prepared=prepared,
            seq_len=24,
            batch_size=256,
            val_batch_size=512,
            seed=42,
        )
        loaders_48 = create_dataloaders(
            prepared=prepared,
            seq_len=48,
            batch_size=256,
            val_batch_size=512,
            seed=42,
        )
        loaders_24_res = create_dataloaders(
            prepared=prepared,
            seq_len=24,
            batch_size=256,
            val_batch_size=512,
            seed=42,
            residual_target=True,
        )
        build_elapsed = time.perf_counter() - t1
        self.assertLess(
            build_elapsed,
            5.0,
            f"Building variable seq_len DataLoaders took too long: {build_elapsed:.2f}s",
        )

        # Verify invariants and batch tensors across both sequence lengths and all 3 splits.
        for seq_len, loaders in ((24, loaders_24), (48, loaders_48)):
            metas = {}
            for split_name in ("train", "val", "test"):
                loader = loaders[split_name]
                ds = loader.dataset
                assert isinstance(ds, AirQualityWindowDataset)
                inv = ds.verify_invariants()
                self.assertTrue(
                    inv["ok"], msg=f"seq_len={seq_len} {split_name} failed: {inv}"
                )
                self.assertGreater(len(ds), 0)

                meta = ds.get_sample_metadata()
                metas[split_name] = meta

                # Inspect first 3 batches from each split
                for b_idx, (xb, yb, mb) in enumerate(loader):
                    self.assertEqual(xb.ndim, 3)
                    self.assertEqual(xb.shape[1:], (seq_len, 67))
                    self.assertEqual(yb.shape, (xb.shape[0], 6))
                    self.assertEqual(mb.shape, (xb.shape[0], 6))
                    self.assertEqual(xb.dtype, torch.float32)
                    self.assertEqual(yb.dtype, torch.float32)
                    self.assertEqual(mb.dtype, torch.float32)

                    self.assertTrue(torch.isfinite(xb).all().item())
                    self.assertTrue(torch.isfinite(yb).all().item())
                    self.assertTrue(torch.isfinite(mb).all().item())

                    # Valid binary mask and at least 1 observed target pollutant per sample
                    self.assertTrue(((mb == 0.0) | (mb == 1.0)).all().item())
                    self.assertTrue((mb.sum(dim=1) >= 1.0).all().item())

                    # Exact inverse transform on both PyTorch tensors and NumPy arrays
                    yb_phys_torch = prepared.scaler.inverse_transform_targets(yb)
                    yb_phys_np = prepared.scaler.inverse_transform_targets(yb.numpy())
                    self.assertTrue(torch.isfinite(yb_phys_torch).all().item())
                    self.assertTrue(np.isfinite(yb_phys_np).all())
                    self.assertTrue(
                        np.allclose(yb_phys_torch.numpy(), yb_phys_np, atol=1e-4)
                    )

                    if b_idx == 0 and torch.cuda.is_available():
                        xb_gpu = xb.to("cuda", non_blocking=True)
                        yb_gpu = yb.to("cuda", non_blocking=True)
                        mb_gpu = mb.to("cuda", non_blocking=True)
                        yb_phys_gpu = prepared.scaler.inverse_transform_targets(yb_gpu)
                        self.assertTrue(torch.isfinite(xb_gpu).all().item())
                        self.assertTrue(torch.isfinite(yb_phys_gpu).all().item())
                        self.assertTrue(torch.isfinite(mb_gpu).all().item())

                    if b_idx >= 2:
                        break

            # Strict chronological disjointness across train / val / test target timestamps
            max_train_ts = metas["train"]["target_timestamp"].max()
            min_val_ts = metas["val"]["target_timestamp"].min()
            max_val_ts = metas["val"]["target_timestamp"].max()
            min_test_ts = metas["test"]["target_timestamp"].min()
            self.assertLess(max_train_ts, min_val_ts)
            self.assertLess(max_val_ts, min_test_ts)

            # Verify site_117's 59-day blackout (Jan-Feb 2014) yields 0 target windows
            train_meta = metas["train"]
            site_117_blackout = train_meta[
                (train_meta["site_id"] == "site_117")
                & (train_meta["target_timestamp"] >= pd.Timestamp("2014-01-01 00:00:00"))
                & (train_meta["target_timestamp"] <= pd.Timestamp("2014-02-28 23:00:00"))
            ]
            self.assertEqual(len(site_117_blackout), 0)

        # Verify residual_target=True batches reconstruct exact physical targets on observed entries.
        loaders_24_abs = create_dataloaders(
            prepared=prepared,
            seq_len=24,
            batch_size=256,
            val_batch_size=512,
            seed=42,
            residual_target=False,
        )
        for split_name in ("train", "val", "test"):
            loader_abs = loaders_24_abs[split_name]
            loader_res = loaders_24_res[split_name]
            ds_res = loader_res.dataset
            assert isinstance(ds_res, AirQualityWindowDataset)
            self.assertTrue(ds_res.verify_invariants()["ok"])
            for b_idx, ((xb_a, yb_a, mb_a), (xb_r, dy_r, mb_r, anc_r)) in enumerate(
                zip(loader_abs, loader_res)
            ):
                self.assertTrue(torch.equal(xb_a, xb_r))
                self.assertTrue(torch.equal(mb_a, mb_r))
                self.assertTrue(torch.isfinite(dy_r).all().item())
                self.assertTrue(torch.isfinite(anc_r).all().item())

                obs = mb_r > 0.5
                if (~obs).any():
                    self.assertTrue(torch.all(dy_r[~obs] == 0.0).item())

                recon_std = reconstruct_residual_targets(dy_r, anc_r)
                abs_phys = prepared.scaler.inverse_transform_targets(yb_a)
                recon_phys = prepared.scaler.inverse_transform_targets(recon_std)
                self.assertTrue(
                    torch.allclose(recon_phys[obs], abs_phys[obs], atol=1e-4)
                )
                if b_idx >= 2:
                    break


if __name__ == "__main__":
    unittest.main()
