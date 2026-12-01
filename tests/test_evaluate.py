"""Unit and integration tests for src/evaluate.py metrics, alignment, plotting, and reports."""

from __future__ import annotations

import csv
import json
import math
import tempfile
import unittest
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data import (
    DEFAULT_FFILL_LIMIT,
    SCALED_PHYSICAL_COLUMNS,
    TARGET_COLUMNS,
    AirQualityWindowDataset,
    PreparedData,
    SplitScaler,
    StationSplitArrays,
    get_feature_names,
    reconstruct_residual_targets,
    save_prepared_data,
)
from src.data.pipeline import _build_cache_config
from src.evaluate import (
    COMPARISON_COLUMNS,
    DEFAULT_EVAL_SPECS,
    ModelEvalSpec,
    ModelEvaluationResult,
    compute_regression_metrics,
    compute_target_metrics,
    evaluate_checkpoint,
    evaluate_models,
    export_evaluation_summary_json,
    predict_on_loader,
    select_representative_timeseries_window,
)
from src.ga import GA_HISTORY_COLUMNS
from src.models import build_model
from src.train import load_checkpoint, save_checkpoint

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_EXPECTED_PLOT_KEYS = (
    "timeseries_predictions",
    "model_comparison_metrics",
    "per_pollutant_comparison",
    "residual_diagnostics",
    "ga_convergence",
)


def _reject_nonfinite_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant encountered: {token!r}")


def _make_test_station(
    station_idx: int,
    site_id: str,
    station_name: str,
    split_name: str,
    n_rows: int,
    n_features: int,
    phys_targets: np.ndarray,
    target_mask: np.ndarray,
    scaler: SplitScaler | None = None,
    start_ts: str = "2025-01-01T00:00:00",
    feature_offset: float = 0.0,
    y_anchor: np.ndarray | None = None,
) -> StationSplitArrays:
    """Create deterministic StationSplitArrays with optional SplitScaler target scaling."""
    start_ns = np.datetime64(start_ts, "ns").astype(np.int64)
    hour_ns = np.int64(3_600_000_000_000)
    timestamps_ns = start_ns + np.arange(n_rows, dtype=np.int64) * hour_ns

    t_grid = np.arange(n_rows, dtype=np.float32)[:, None]
    f_grid = np.arange(n_features, dtype=np.float32)[None, :]
    x = np.sin(0.15 * t_grid + 0.1 * f_grid + feature_offset).astype(np.float32)

    if scaler is not None:
        y = scaler.transform_targets(phys_targets, target_mask)
    else:
        y = np.where(target_mask, phys_targets, 0.0).astype(np.float32)

    return StationSplitArrays(
        station_idx=station_idx,
        site_id=site_id,
        station_name=station_name,
        split_name=split_name,
        timestamps_ns=timestamps_ns,
        X=x,
        y=y,
        target_mask=target_mask.astype(bool, copy=False),
        row_has_obs=np.ones(n_rows, dtype=bool),
        y_anchor=y_anchor,
    )


class _DeterministicLinearHead(nn.Module):
    """Tiny deterministic model returning a reproducible linear readout of the last step."""

    def __init__(self, output_dim: int, scale: float = 0.25, bias: float = 0.1) -> None:
        super().__init__()
        self.output_dim = output_dim
        self.scale = scale
        self.bias = bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        last_step = x[:, -1, : self.output_dim]
        return last_step * self.scale + self.bias


class EvaluateUnitTests(unittest.TestCase):
    """Unit tests for masked physical-unit metrics, edge cases, scaling, and alignment."""

    def test_compute_target_metrics_and_masked_outlier_exclusion(self) -> None:
        y_true = np.array([10.0, -9999.0, 20.0, 0.05, 1e6, 30.0], dtype=np.float64)
        y_pred = np.array([12.0, 50000.0, 17.0, 0.15, -1e6, 33.0], dtype=np.float64)
        mask = np.array([True, False, True, True, False, True], dtype=bool)

        # Observed y_true = [10, 20, 0.05, 30], y_pred = [12, 17, 0.15, 33]
        # Errors = [2, -3, 0.1, 3]
        obs_yt = np.array([10.0, 20.0, 0.05, 30.0])
        obs_err = np.array([2.0, -3.0, 0.1, 3.0])
        expected_rmse = math.sqrt(np.mean(obs_err**2))
        expected_mae = float(np.mean(np.abs(obs_err)))
        expected_r2 = float(
            1.0 - np.sum(obs_err**2) / np.sum((obs_yt - np.mean(obs_yt)) ** 2)
        )
        # Only |y_true| >= 0.1 enter MAPE: [10, 20, 30] -> |err/yt| = [0.2, 0.15, 0.1]
        expected_mape = float(np.mean([0.2, 0.15, 0.1]) * 100.0)

        res = compute_target_metrics(y_true, y_pred, mask, mape_threshold=0.1)
        self.assertEqual(res["n_obs"], 4)
        self.assertEqual(res["n_mape_valid"], 3)
        self.assertAlmostEqual(float(res["rmse"]), expected_rmse, places=12)
        self.assertAlmostEqual(float(res["mae"]), expected_mae, places=12)
        self.assertAlmostEqual(float(res["r2"]), expected_r2, places=12)
        self.assertAlmostEqual(float(res["mape"]), expected_mape, places=12)

        # Verify masked NaN/Inf outliers also never contaminate metrics.
        y_true_nan = y_true.copy()
        y_pred_nan = y_pred.copy()
        y_true_nan[~mask] = np.nan
        y_pred_nan[~mask] = np.inf
        res_nan = compute_target_metrics(y_true_nan, y_pred_nan, mask, mape_threshold=0.1)
        self.assertAlmostEqual(float(res_nan["rmse"]), expected_rmse, places=12)
        self.assertAlmostEqual(float(res_nan["mae"]), expected_mae, places=12)
        self.assertAlmostEqual(float(res_nan["r2"]), expected_r2, places=12)
        self.assertAlmostEqual(float(res_nan["mape"]), expected_mape, places=12)

        # Verify macro-averaging across two targets.
        yt2 = np.column_stack([y_true, np.array([2.0, 0.0, 4.0, 6.0, 0.0, 8.0])])
        yp2 = np.column_stack([y_pred, np.array([2.0, 100.0, 5.0, 5.0, -50.0, 8.0])])
        mk2 = np.column_stack([mask, mask])
        t2 = compute_target_metrics(yt2[:, 1], yp2[:, 1], mk2[:, 1], mape_threshold=0.1)
        reg = compute_regression_metrics(
            yt2, yp2, mk2, target_columns=("A", "B"), mape_threshold=0.1
        )
        self.assertAlmostEqual(
            float(reg["overall"]["rmse"]),
            0.5 * (float(res["rmse"]) + float(t2["rmse"])),
            places=12,
        )
        self.assertAlmostEqual(
            float(reg["overall"]["mae"]),
            0.5 * (float(res["mae"]) + float(t2["mae"])),
            places=12,
        )
        self.assertAlmostEqual(
            float(reg["overall"]["r2"]),
            0.5 * (float(res["r2"]) + float(t2["r2"])),
            places=12,
        )
        self.assertAlmostEqual(
            float(reg["overall"]["mape"]),
            0.5 * (float(res["mape"]) + float(t2["mape"])),
            places=12,
        )
        self.assertEqual(reg["overall"]["total_observed_entries"], 8)
        self.assertEqual(reg["overall"]["total_mape_valid_entries"], 7)

    def test_compute_target_metrics_near_zero_empty_constant_and_json_null_sanitization(
        self,
    ) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")

            # 1. All observed entries below mape_threshold -> NaN MAPE, finite RMSE/MAE/R2.
            near_zero = compute_target_metrics(
                np.array([0.01, -0.05, 0.09]),
                np.array([0.02, -0.02, 0.05]),
                np.array([True, True, True]),
                mape_threshold=0.1,
            )
            self.assertEqual(near_zero["n_obs"], 3)
            self.assertEqual(near_zero["n_mape_valid"], 0)
            self.assertTrue(math.isfinite(float(near_zero["rmse"])))
            self.assertTrue(math.isfinite(float(near_zero["mae"])))
            self.assertTrue(math.isfinite(float(near_zero["r2"])))
            self.assertTrue(math.isnan(float(near_zero["mape"])))

            # 2. Empty mask (n_obs == 0) -> all metrics NaN without warnings.
            empty_res = compute_target_metrics(
                np.array([1.0, 2.0]),
                np.array([1.5, 2.5]),
                np.array([False, False]),
            )
            self.assertEqual(empty_res["n_obs"], 0)
            self.assertEqual(empty_res["n_mape_valid"], 0)
            for key in ("rmse", "mae", "r2", "mape"):
                self.assertTrue(math.isnan(float(empty_res[key])))

            # 3. Single observed entry -> R2 is NaN cleanly.
            single_res = compute_target_metrics(
                np.array([5.0, 10.0]),
                np.array([4.0, 10.0]),
                np.array([True, False]),
            )
            self.assertEqual(single_res["n_obs"], 1)
            self.assertAlmostEqual(float(single_res["rmse"]), 1.0, places=12)
            self.assertTrue(math.isnan(float(single_res["r2"])))

            # 4. Constant-target R2 (ss_tot == 0): 1.0 if exact, 0.0 otherwise.
            const_exact = compute_target_metrics(
                np.array([7.0, 7.0, 7.0]),
                np.array([7.0, 7.0, 7.0]),
                np.array([True, True, True]),
            )
            self.assertEqual(const_exact["r2"], 1.0)
            const_off = compute_target_metrics(
                np.array([7.0, 7.0, 7.0]),
                np.array([7.5, 6.5, 7.0]),
                np.array([True, True, True]),
            )
            self.assertEqual(const_off["r2"], 0.0)

            # 5. Macro regression with one completely unobserved target column -> JSON null.
            reg = compute_regression_metrics(
                np.array([[10.0, 0.0], [20.0, 0.0]]),
                np.array([[12.0, 1.0], [18.0, 1.0]]),
                np.array([[True, False], [True, False]]),
                target_columns=("T1", "T2"),
            )
            self.assertTrue(math.isnan(float(reg["per_pollutant"]["T2"]["rmse"])))
            self.assertAlmostEqual(float(reg["overall"]["rmse"]), 2.0, places=12)

        runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        self.assertEqual(
            runtime_warnings,
            [],
            f"Expected zero RuntimeWarnings, got: {[str(w.message) for w in runtime_warnings]}",
        )

        # Confirm NaN metrics sanitize to strict RFC 8259 JSON `null` (not `NaN`).
        fake_res = ModelEvaluationResult(
            model_key="edge",
            model_name="Edge Model",
            model_type="lstm",
            checkpoint_path=Path("edge.pt"),
            seq_len=4,
            min_input_obs_ratio=0.25,
            model_config={"hidden_size": 16, "num_layers": 1, "dropout": 0.0},
            train_config={"lr": 0.001},
            best_epoch=1,
            best_val_loss=0.1,
            standardized_mse=0.1,
            overall_metrics={
                "rmse": float("nan"),
                "mae": 1.0,
                "r2": float("nan"),
                "mape": float("nan"),
                "total_observed_entries": 0,
                "total_mape_valid_entries": 0,
            },
            per_pollutant_metrics={
                "T1": near_zero,
                "T2": empty_res,
            },
            num_test_windows=2,
            inference_time_s=0.01,
            device="cpu",
            amp_enabled=False,
            y_true_phys=np.zeros((2, 2), dtype=np.float32),
            y_pred_phys=np.zeros((2, 2), dtype=np.float32),
            mask=np.zeros((2, 2), dtype=bool),
            sample_metadata=pd.DataFrame(
                {
                    "site_id": ["s0", "s0"],
                    "station_name": ["S0", "S0"],
                    "target_timestamp": pd.date_range("2025-01-01", periods=2, freq="1h"),
                }
            ),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = export_evaluation_summary_json(
                [fake_res],
                Path(tmpdir) / "edge_summary.json",
                target_columns=("T1", "T2"),
            )
            raw_text = json_path.read_text(encoding="utf-8")
            parsed = json.loads(raw_text, parse_constant=_reject_nonfinite_json_constant)
            self.assertIsNone(parsed["models"]["edge"]["overall_metrics"]["rmse"])
            self.assertIsNone(parsed["models"]["edge"]["per_pollutant_metrics"]["T1"]["mape"])
            self.assertIsNone(parsed["models"]["edge"]["per_pollutant_metrics"]["T2"]["rmse"])

    def test_predict_on_loader_inverse_transform_and_unobserved_nan_masking(self) -> None:
        n_feat_scale = len(SCALED_PHYSICAL_COLUMNS)
        n_targets = len(TARGET_COLUMNS)
        rng = np.random.default_rng(7)

        # Fit SplitScaler with clearly non-zero target means so target_mean leakage is obvious.
        train_feats = rng.normal(loc=40.0, scale=12.0, size=(64, n_feat_scale)).astype(
            np.float32
        )
        target_offsets = np.array([65.0, 140.0, 45.0, 18.0, 2.5, 38.0], dtype=np.float32)
        train_tgts = (
            target_offsets[None, :]
            + rng.uniform(5.0, 35.0, size=(64, n_targets)).astype(np.float32)
        )
        train_mask = np.ones((64, n_targets), dtype=bool)
        scaler = SplitScaler.fit(
            train_scaled_features=train_feats,
            train_raw_targets=train_tgts,
            train_target_mask=train_mask,
        )
        self.assertTrue((np.abs(scaler.target_mean) > 1.0).all())

        n_rows = 24
        seq_len = 4
        n_features = len(get_feature_names(include_missing_indicators=True))
        phys_targets = (
            target_offsets[None, :]
            + np.arange(n_rows * n_targets, dtype=np.float32).reshape(n_rows, n_targets)
            * 0.5
        )
        test_mask = np.ones((n_rows, n_targets), dtype=bool)
        # Mark several target cells unobserved (SplitScaler.transform_targets pads these to 0.0).
        test_mask[6, 0] = False
        test_mask[9, :] = False
        test_mask[15, 2] = False
        test_mask[18, 4] = False

        station = _make_test_station(
            station_idx=0,
            site_id="site_test",
            station_name="Test Station",
            split_name="test",
            n_rows=n_rows,
            n_features=n_features,
            phys_targets=phys_targets,
            target_mask=test_mask,
            scaler=scaler,
        )
        dataset = AirQualityWindowDataset(
            station_arrays=[station],
            seq_len=seq_len,
            min_input_obs_ratio=0.0,
        )
        # Row 9 has all 6 targets unobserved, so AirQualityWindowDataset excludes it.
        self.assertEqual(len(dataset), n_rows - seq_len - 1)
        self.assertNotIn(9, dataset.sample_target_idx.tolist())

        loader = DataLoader(dataset, batch_size=6, shuffle=False, num_workers=0)
        model = _DeterministicLinearHead(output_dim=n_targets)
        out = predict_on_loader(
            model=model,
            loader=loader,
            scaler=scaler,
            device="cpu",
            use_amp=False,
        )

        y_true_phys = out["y_true_phys"]
        y_pred_phys = out["y_pred_phys"]
        mask_out = out["mask"]
        kept_rows = dataset.sample_target_idx
        expected_phys = phys_targets[kept_rows]
        expected_mask = test_mask[kept_rows]

        self.assertTrue(np.array_equal(mask_out, expected_mask))
        # Unobserved entries must be NaN, NEVER target_mean!
        self.assertTrue(np.isnan(y_true_phys[~mask_out]).all())
        for col_idx in range(n_targets):
            unobs_col = ~mask_out[:, col_idx]
            if unobs_col.any():
                self.assertFalse(
                    np.isclose(
                        np.nan_to_num(y_true_phys[unobs_col, col_idx], nan=-1.0),
                        scaler.target_mean[col_idx],
                    ).any()
                )
        # Observed entries recover exact physical ground-truth values.
        self.assertTrue(
            np.allclose(y_true_phys[mask_out], expected_phys[mask_out], atol=1e-4)
        )
        self.assertTrue(np.isfinite(y_pred_phys).all())

        # Verify model predictions in physical space match manual inverse transform.
        with torch.no_grad():
            x_seq = torch.stack([dataset[i][0] for i in range(len(dataset))], dim=0)
            y_std_expected = model(x_seq).numpy()
            y_phys_expected = scaler.inverse_transform_targets(y_std_expected)
        self.assertTrue(np.allclose(y_pred_phys, y_phys_expected, atol=1e-4))

    def test_select_representative_timeseries_window_aligns_multiple_seq_lens(self) -> None:
        n_feat_scale = len(SCALED_PHYSICAL_COLUMNS)
        n_targets = len(TARGET_COLUMNS)
        rng = np.random.default_rng(13)

        scaler = SplitScaler.fit(
            train_scaled_features=rng.normal(20.0, 5.0, size=(40, n_feat_scale)).astype(
                np.float32
            ),
            train_raw_targets=rng.uniform(10.0, 100.0, size=(40, n_targets)).astype(
                np.float32
            ),
            train_target_mask=np.ones((40, n_targets), dtype=bool),
        )

        n_rows = 48
        n_features = len(get_feature_names(include_missing_indicators=True))
        stations: list[StationSplitArrays] = []
        raw_truth_by_site: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

        for st_idx, (site_id, base_val) in enumerate(
            [("site_a", 25.0), ("site_b", 80.0)]
        ):
            phys_t = (
                base_val
                + np.arange(n_rows * n_targets, dtype=np.float32).reshape(n_rows, n_targets)
                * 0.75
            )
            mask_t = np.ones((n_rows, n_targets), dtype=bool)
            if site_id == "site_a":
                mask_t[15, 1] = False
            st = _make_test_station(
                station_idx=st_idx,
                site_id=site_id,
                station_name=f"Station {site_id}",
                split_name="test",
                n_rows=n_rows,
                n_features=n_features,
                phys_targets=phys_t,
                target_mask=mask_t,
                scaler=scaler,
                feature_offset=float(st_idx) * 0.9,
            )
            stations.append(st)
            raw_truth_by_site[site_id] = (st.timestamps_ns, phys_t, mask_t)

        eval_results: list[ModelEvaluationResult] = []
        for idx, (m_key, seq_len, scale) in enumerate(
            [("m_seq4", 4, 0.25), ("m_seq8", 8, 0.50)]
        ):
            ds = AirQualityWindowDataset(
                station_arrays=stations,
                seq_len=seq_len,
                min_input_obs_ratio=0.0,
            )
            loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)
            model = _DeterministicLinearHead(output_dim=n_targets, scale=scale)
            pred_out = predict_on_loader(
                model=model,
                loader=loader,
                scaler=scaler,
                device="cpu",
                use_amp=False,
            )
            meta = ds.get_sample_metadata()
            metrics = compute_regression_metrics(
                pred_out["y_true_phys"],
                pred_out["y_pred_phys"],
                pred_out["mask"],
            )
            eval_results.append(
                ModelEvaluationResult(
                    model_key=m_key,
                    model_name=m_key.upper(),
                    model_type="lstm",
                    checkpoint_path=Path(f"{m_key}.pt"),
                    seq_len=seq_len,
                    min_input_obs_ratio=0.0,
                    model_config={"hidden_size": 16, "num_layers": 1, "dropout": 0.0},
                    train_config={"lr": 0.001, "seq_len": seq_len},
                    best_epoch=1,
                    best_val_loss=0.1,
                    standardized_mse=float(pred_out["standardized_mse"]),
                    overall_metrics=metrics["overall"],
                    per_pollutant_metrics=metrics["per_pollutant"],
                    num_test_windows=int(pred_out["num_samples"]),
                    inference_time_s=float(pred_out["inference_time_s"]),
                    device="cpu",
                    amp_enabled=False,
                    y_true_phys=pred_out["y_true_phys"],
                    y_pred_phys=pred_out["y_pred_phys"],
                    mask=pred_out["mask"],
                    sample_metadata=meta,
                )
            )

        res_4, res_8 = eval_results
        self.assertGreater(res_4.num_test_windows, res_8.num_test_windows)
        self.assertEqual(res_4.num_test_windows - res_8.num_test_windows, 8)

        aligned = select_representative_timeseries_window(
            eval_results, window_hours=24, site_id="site_b"
        )
        self.assertEqual(aligned["site_id"], "site_b")
        timestamps = aligned["timestamps"]
        self.assertEqual(len(timestamps), 24)
        self.assertTrue((timestamps.diff().dropna() == pd.Timedelta(hours=1)).all())

        # Verify aligned ground truth and both models' predictions match exact timestamps.
        ts_ns_b, phys_b, _ = raw_truth_by_site["site_b"]
        ts_to_row = {int(ts): i for i, ts in enumerate(ts_ns_b)}
        expected_rows = [ts_to_row[int(ts.value)] for ts in timestamps]
        self.assertTrue(
            np.allclose(aligned["y_true_window"], phys_b[expected_rows], atol=1e-4)
        )

        for res in eval_results:
            meta = res.sample_metadata
            lookup = {
                (str(row["site_id"]), pd.Timestamp(row["target_timestamp"])): i
                for i, row in meta.iterrows()
            }
            expected_model_rows = [lookup[("site_b", ts)] for ts in timestamps]
            self.assertTrue(
                np.allclose(
                    aligned["preds_by_model"][res.model_key],
                    res.y_pred_phys[expected_model_rows],
                    atol=1e-6,
                )
            )

    def test_predict_on_loader_residual_reconstruction_and_unobserved_nan_masking(self) -> None:
        n_feat_scale = len(SCALED_PHYSICAL_COLUMNS)
        n_targets = len(TARGET_COLUMNS)
        rng = np.random.default_rng(17)

        train_feats = rng.normal(loc=40.0, scale=12.0, size=(64, n_feat_scale)).astype(
            np.float32
        )
        target_offsets = np.array([65.0, 140.0, 45.0, 18.0, 2.5, 38.0], dtype=np.float32)
        train_tgts = (
            target_offsets[None, :]
            + rng.uniform(5.0, 35.0, size=(64, n_targets)).astype(np.float32)
        )
        scaler = SplitScaler.fit(
            train_scaled_features=train_feats,
            train_raw_targets=train_tgts,
            train_target_mask=np.ones((64, n_targets), dtype=bool),
        )
        self.assertTrue((np.abs(scaler.target_mean) > 1.0).all())

        n_rows = 24
        seq_len = 4
        n_features = len(get_feature_names(include_missing_indicators=True))
        phys_targets = (
            target_offsets[None, :]
            + np.arange(n_rows * n_targets, dtype=np.float32).reshape(n_rows, n_targets)
            * 0.5
        )
        test_mask = np.ones((n_rows, n_targets), dtype=bool)
        test_mask[6, 0] = False
        test_mask[9, :] = False
        test_mask[15, 2] = False
        test_mask[18, 4] = False

        # Distinct non-zero y_anchor so failing to reconstruct y_{t+1} = y_anchor + delta_y fails immediately.
        y_anchor = (0.6 * scaler.transform_targets(phys_targets, test_mask) + 0.35).astype(
            np.float32
        )
        station = _make_test_station(
            station_idx=0,
            site_id="site_res",
            station_name="Residual Station",
            split_name="test",
            n_rows=n_rows,
            n_features=n_features,
            phys_targets=phys_targets,
            target_mask=test_mask,
            scaler=scaler,
            y_anchor=y_anchor,
        )
        residual_ds = AirQualityWindowDataset(
            station_arrays=[station],
            seq_len=seq_len,
            min_input_obs_ratio=0.0,
            residual_target=True,
        )
        self.assertEqual(len(residual_ds), n_rows - seq_len - 1)
        self.assertNotIn(9, residual_ds.sample_target_idx.tolist())

        residual_loader = DataLoader(residual_ds, batch_size=6, shuffle=False, num_workers=0)
        model = _DeterministicLinearHead(output_dim=n_targets)
        out = predict_on_loader(
            model=model,
            loader=residual_loader,
            scaler=scaler,
            device="cpu",
            use_amp=False,
            target_mode="residual",
        )
        self.assertEqual(out["target_mode"], "residual")

        y_true_phys = out["y_true_phys"]
        y_pred_phys = out["y_pred_phys"]
        mask_out = out["mask"]
        kept_rows = residual_ds.sample_target_idx
        expected_phys = phys_targets[kept_rows]
        expected_mask = test_mask[kept_rows]

        self.assertTrue(np.array_equal(mask_out, expected_mask))
        self.assertTrue(np.isnan(y_true_phys[~mask_out]).all())
        self.assertTrue(
            np.allclose(y_true_phys[mask_out], expected_phys[mask_out], atol=1e-4)
        )

        with torch.no_grad():
            x_seq = torch.stack([residual_ds[i][0] for i in range(len(residual_ds))], dim=0)
            y_anchor_kept = torch.stack(
                [residual_ds[i][3] for i in range(len(residual_ds))], dim=0
            ).numpy()
            delta_y_hat = model(x_seq).numpy()
        y_hat_std = reconstruct_residual_targets(delta_y_hat, y_anchor_kept)
        expected_pred_phys = scaler.inverse_transform_targets(y_hat_std)
        unreconstructed_phys = scaler.inverse_transform_targets(delta_y_hat)

        self.assertTrue(np.allclose(y_pred_phys, expected_pred_phys, atol=1e-4))
        self.assertFalse(np.allclose(y_pred_phys, unreconstructed_phys, atol=1e-2))

        y_true_std_expected = station.y[kept_rows]
        mask_f64 = expected_mask.astype(np.float64)
        expected_std_mse = float(
            np.sum(
                (y_hat_std.astype(np.float64) - y_true_std_expected.astype(np.float64)) ** 2
                * mask_f64
            )
            / np.sum(mask_f64)
        )
        self.assertAlmostEqual(out["standardized_mse"], expected_std_mse, places=6)

        with self.assertRaises(ValueError):
            predict_on_loader(
                model=model,
                loader=residual_loader,
                scaler=scaler,
                device="cpu",
                use_amp=False,
                target_mode="absolute",
            )

        abs_ds = AirQualityWindowDataset(
            station_arrays=[station],
            seq_len=seq_len,
            min_input_obs_ratio=0.0,
            residual_target=False,
        )
        abs_loader = DataLoader(abs_ds, batch_size=6, shuffle=False, num_workers=0)
        with self.assertRaises(ValueError):
            predict_on_loader(
                model=model,
                loader=abs_loader,
                scaler=scaler,
                device="cpu",
                use_amp=False,
                target_mode="residual",
            )

    def test_evaluate_checkpoint_residual_mode_and_loader_cache_isolation(self) -> None:
        feature_names = get_feature_names(include_missing_indicators=True)
        n_features = len(feature_names)
        n_feat_scale = len(SCALED_PHYSICAL_COLUMNS)
        n_targets = len(TARGET_COLUMNS)
        rng = np.random.default_rng(23)

        scaler = SplitScaler.fit(
            train_scaled_features=rng.normal(35.0, 10.0, size=(64, n_feat_scale)).astype(
                np.float32
            ),
            train_raw_targets=rng.uniform(10.0, 120.0, size=(64, n_targets)).astype(
                np.float32
            ),
            train_target_mask=np.ones((64, n_targets), dtype=bool),
        )

        splits: dict[str, list[StationSplitArrays]] = {"train": [], "val": [], "test": []}
        test_phys_targets: np.ndarray | None = None
        for split_name, n_rows, start_ts in (
            ("train", 16, "2022-01-01T00:00:00"),
            ("val", 16, "2024-01-01T00:00:00"),
            ("test", 20, "2025-01-01T00:00:00"),
        ):
            phys_t = (
                25.0
                + np.arange(n_rows * n_targets, dtype=np.float32).reshape(n_rows, n_targets)
                * 0.75
            )
            mask_t = np.ones((n_rows, n_targets), dtype=bool)
            if split_name == "test":
                mask_t[8, 1] = False
                test_phys_targets = phys_t
            y_anchor = (0.6 * scaler.transform_targets(phys_t, mask_t) + 0.2).astype(
                np.float32
            )
            splits[split_name].append(
                _make_test_station(
                    station_idx=0,
                    site_id="site_cache",
                    station_name="Cache Station",
                    split_name=split_name,
                    n_rows=n_rows,
                    n_features=n_features,
                    phys_targets=phys_t,
                    target_mask=mask_t,
                    scaler=scaler,
                    start_ts=start_ts,
                    y_anchor=y_anchor,
                )
            )

        prepared = PreparedData(
            splits=splits,
            scaler=scaler,
            feature_names=feature_names,
            config=_build_cache_config(
                ffill_limit=DEFAULT_FFILL_LIMIT,
                include_missing_indicators=True,
            ),
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            abs_ckpt = root / "abs_lstm.pt"
            res_ckpt = root / "res_lstm.pt"

            torch.manual_seed(7)
            model = build_model(
                "lstm",
                input_dim=n_features,
                output_dim=n_targets,
                hidden_size=12,
                num_layers=1,
                dropout=0.0,
            )
            save_checkpoint(
                abs_ckpt,
                model,
                train_config={"seq_len": 4, "lr": 0.001, "min_input_obs_ratio": 0.25},
                best_epoch=2,
                best_val_loss=0.20,
                target_mode="absolute",
                loss_type="mse",
                feature_names=feature_names,
                target_columns=TARGET_COLUMNS,
            )
            save_checkpoint(
                res_ckpt,
                model,
                train_config={
                    "seq_len": 4,
                    "lr": 0.001,
                    "min_input_obs_ratio": 0.25,
                    "target_mode": "residual",
                    "loss_type": "huber",
                    "huber_beta": 0.5,
                },
                best_epoch=3,
                best_val_loss=0.055,
                best_val_mse=0.111,
                target_mode="residual",
                loss_type="huber",
                huber_beta=0.5,
                feature_names=feature_names,
                target_columns=TARGET_COLUMNS,
            )

            shared_cache: dict[tuple[Any, ...], DataLoader[Any]] = {}
            abs_result = evaluate_checkpoint(
                checkpoint_path=abs_ckpt,
                prepared=prepared,
                model_key="abs_lstm",
                model_name="Absolute LSTM",
                eval_batch_size=16,
                device="cpu",
                use_amp=False,
                test_loader_cache=shared_cache,
            )
            res_result = evaluate_checkpoint(
                checkpoint_path=res_ckpt,
                prepared=prepared,
                model_key="res_lstm",
                model_name="Residual LSTM",
                eval_batch_size=16,
                device="cpu",
                use_amp=False,
                test_loader_cache=shared_cache,
            )

            self.assertEqual(
                set(shared_cache.keys()),
                {(4, 0.25, None, False), (4, 0.25, None, True)},
            )
            self.assertEqual(abs_result.target_mode, "absolute")
            self.assertEqual(res_result.target_mode, "residual")
            self.assertEqual(res_result.loss_type, "huber")
            self.assertAlmostEqual(float(res_result.best_val_mse), 0.111, places=6)

            assert test_phys_targets is not None
            expected_phys = test_phys_targets[4:]
            self.assertTrue(
                np.allclose(
                    res_result.y_true_phys[res_result.mask],
                    expected_phys[res_result.mask],
                    atol=1e-4,
                )
            )

            abs_loader = shared_cache[(4, 0.25, None, False)]
            with self.assertRaises(ValueError):
                evaluate_checkpoint(
                    checkpoint_path=res_ckpt,
                    prepared=prepared,
                    test_loader=abs_loader,
                    device="cpu",
                    use_amp=False,
                )


class EvaluateEndToEndTests(unittest.TestCase):
    """End-to-end synthetic pipeline tests for evaluate_models CSV/MD/JSON/PNG outputs."""

    def test_synthetic_evaluate_models_end_to_end_csv_md_json_and_plots(self) -> None:
        feature_names = get_feature_names(include_missing_indicators=True)
        n_features = len(feature_names)
        n_feat_scale = len(SCALED_PHYSICAL_COLUMNS)
        n_targets = len(TARGET_COLUMNS)
        rng = np.random.default_rng(99)

        scaler = SplitScaler.fit(
            train_scaled_features=rng.normal(35.0, 10.0, size=(96, n_feat_scale)).astype(
                np.float32
            ),
            train_raw_targets=rng.uniform(5.0, 150.0, size=(96, n_targets)).astype(
                np.float32
            ),
            train_target_mask=np.ones((96, n_targets), dtype=bool),
        )

        stations_meta = [
            (0, "site_113", "Shadipur"),
            (1, "site_117", "ITO"),
        ]
        splits: dict[str, list[StationSplitArrays]] = {"train": [], "val": [], "test": []}
        split_specs = (
            ("train", 24, "2022-01-01T00:00:00"),
            ("val", 24, "2024-01-01T00:00:00"),
            ("test", 96, "2025-01-01T00:00:00"),
        )
        for split_name, n_rows, start_ts in split_specs:
            for st_idx, site_id, st_name in stations_meta:
                phys_t = (
                    20.0
                    + st_idx * 15.0
                    + rng.uniform(5.0, 80.0, size=(n_rows, n_targets)).astype(np.float32)
                )
                mask_t = np.ones((n_rows, n_targets), dtype=bool)
                if split_name == "test":
                    mask_t[12, 0] = False
                    mask_t[30, 4] = False
                splits[split_name].append(
                    _make_test_station(
                        station_idx=st_idx,
                        site_id=site_id,
                        station_name=st_name,
                        split_name=split_name,
                        n_rows=n_rows,
                        n_features=n_features,
                        phys_targets=phys_t,
                        target_mask=mask_t,
                        scaler=scaler,
                        start_ts=start_ts,
                        feature_offset=float(st_idx) * 0.5,
                    )
                )

        prepared = PreparedData(
            splits=splits,
            scaler=scaler,
            feature_names=feature_names,
            config=_build_cache_config(
                ffill_limit=DEFAULT_FFILL_LIMIT,
                include_missing_indicators=True,
            ),
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            cache_dir = root / "cache"
            ckpt_dir = root / "checkpoints"
            out_dir = root / "results"
            save_prepared_data(prepared, cache_dir)

            # Build and persist synthetic LSTM (seq_len=4) and LSTM-CNN (seq_len=6) checkpoints.
            torch.manual_seed(42)
            lstm_model = build_model(
                "lstm",
                input_dim=n_features,
                output_dim=n_targets,
                hidden_size=16,
                num_layers=1,
                dropout=0.1,
            )
            save_checkpoint(
                ckpt_dir / "synth_lstm.pt",
                lstm_model,
                train_config={"seq_len": 4, "lr": 0.001, "min_input_obs_ratio": 0.25},
                best_epoch=2,
                best_val_loss=0.25,
                feature_names=feature_names,
                target_columns=TARGET_COLUMNS,
            )

            cnn_model = build_model(
                "lstm_cnn",
                input_dim=n_features,
                output_dim=n_targets,
                hidden_size=16,
                num_layers=1,
                conv_filters=8,
                kernel_size=3,
                dropout=0.0,
            )
            save_checkpoint(
                ckpt_dir / "synth_cnn.pt",
                cnn_model,
                train_config={"seq_len": 6, "lr": 0.003, "min_input_obs_ratio": 0.25},
                best_epoch=3,
                best_val_loss=0.22,
                feature_names=feature_names,
                target_columns=TARGET_COLUMNS,
            )

            # Write synthetic ga_history.csv including a failed/NaN row to verify warning-free plotting.
            ga_csv_path = root / "ga_history.csv"
            with ga_csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(GA_HISTORY_COLUMNS))
                writer.writeheader()
                for model_type in ("lstm", "lstm_cnn"):
                    eval_idx = 0
                    bsf = float("inf")
                    for gen in (1, 2, 3):
                        for ind in (0, 1):
                            eval_idx += 1
                            failed = model_type == "lstm_cnn" and gen == 2 and ind == 1
                            val_loss = float("nan") if failed else 0.45 - 0.05 * gen - 0.01 * ind
                            if math.isfinite(val_loss):
                                bsf = min(bsf, val_loss)
                            writer.writerow(
                                {
                                    "model_type": model_type,
                                    "generation": gen,
                                    "individual_idx": ind,
                                    "eval_idx": eval_idx,
                                    "seq_len": 4 if model_type == "lstm" else 6,
                                    "hidden_size": 16,
                                    "num_layers": 1,
                                    "conv_filters": "" if model_type == "lstm" else 8,
                                    "kernel_size": "" if model_type == "lstm" else 3,
                                    "dropout": 0.1 if model_type == "lstm" else 0.0,
                                    "lr": 0.001 if model_type == "lstm" else 0.003,
                                    "val_loss": val_loss,
                                    "best_epoch": 0 if failed else gen,
                                    "eval_time_s": 0.1,
                                    "cache_hit": False,
                                    "is_best_in_gen": ind == 0,
                                    "best_so_far_val_loss": bsf,
                                    "status": "failed" if failed else "ok",
                                }
                            )

            specs = (
                ModelEvalSpec("synth_lstm", "Synthetic LSTM", "synth_lstm.pt"),
                ModelEvalSpec("synth_cnn", "Synthetic LSTM-CNN", "synth_cnn.pt"),
            )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                summary_out = evaluate_models(
                    specs=specs,
                    dataset_dir=root / "unused_dataset",
                    cache_dir=cache_dir,
                    checkpoint_dir=ckpt_dir,
                    output_dir=out_dir,
                    eval_batch_size=32,
                    device="cpu",
                    use_amp=False,
                    mape_threshold=0.1,
                    verbose=False,
                    generate_plots=True,
                    ga_history_csv=ga_csv_path,
                    window_hours=48,
                    scatter_max_points=200,
                    seed=42,
                )

            runtime_warnings = [
                w for w in caught if issubclass(w.category, RuntimeWarning)
            ]
            self.assertEqual(
                runtime_warnings,
                [],
                f"Unexpected RuntimeWarnings: {[str(w.message) for w in runtime_warnings]}",
            )

            # Verify CSV (2 * 7 = 14 rows).
            csv_df = pd.read_csv(summary_out["csv_path"])
            self.assertEqual(tuple(csv_df.columns), COMPARISON_COLUMNS)
            self.assertEqual(len(csv_df), 14)
            self.assertEqual(set(csv_df["model_key"]), {"synth_lstm", "synth_cnn"})
            lstm_rows = csv_df[csv_df["model_key"] == "synth_lstm"]
            cnn_rows = csv_df[csv_df["model_key"] == "synth_cnn"]
            self.assertTrue(lstm_rows["conv_filters"].isna().all())
            self.assertTrue(lstm_rows["kernel_size"].isna().all())
            self.assertTrue((cnn_rows["conv_filters"] == 8).all())
            self.assertTrue((cnn_rows["kernel_size"] == 3).all())

            # Verify Markdown report.
            md_text = Path(summary_out["markdown_path"]).read_text(encoding="utf-8")
            self.assertIn("Synthetic LSTM", md_text)
            self.assertIn("Synthetic LSTM-CNN", md_text)
            for col in TARGET_COLUMNS:
                self.assertIn(col, md_text)

            # Verify strict JSON report.
            json_text = Path(summary_out["summary_path"]).read_text(encoding="utf-8")
            parsed = json.loads(json_text, parse_constant=_reject_nonfinite_json_constant)
            self.assertEqual(parsed["models"]["synth_lstm"]["seq_len"], 4)
            self.assertEqual(parsed["models"]["synth_cnn"]["seq_len"], 6)
            self.assertEqual(set(parsed["plot_paths"].keys()), set(_EXPECTED_PLOT_KEYS))

            # Verify all 5 PNG plots exist, have PNG signatures, and exceed 1 KB.
            for plot_key in _EXPECTED_PLOT_KEYS:
                plot_file = Path(parsed["plot_paths"][plot_key])
                self.assertTrue(plot_file.is_file(), f"Missing plot: {plot_file}")
                raw_bytes = plot_file.read_bytes()
                self.assertGreater(len(raw_bytes), 1024)
                self.assertTrue(raw_bytes.startswith(_PNG_SIGNATURE))

    def test_synthetic_evaluate_models_residual_v2_end_to_end(self) -> None:
        feature_names = get_feature_names(include_missing_indicators=True)
        n_features = len(feature_names)
        self.assertEqual(n_features, 67)
        n_feat_scale = len(SCALED_PHYSICAL_COLUMNS)
        n_targets = len(TARGET_COLUMNS)
        rng = np.random.default_rng(109)

        scaler = SplitScaler.fit(
            train_scaled_features=rng.normal(35.0, 10.0, size=(96, n_feat_scale)).astype(
                np.float32
            ),
            train_raw_targets=rng.uniform(5.0, 150.0, size=(96, n_targets)).astype(
                np.float32
            ),
            train_target_mask=np.ones((96, n_targets), dtype=bool),
        )

        stations_meta = [
            (0, "site_113", "Shadipur"),
            (1, "site_117", "ITO"),
        ]
        splits: dict[str, list[StationSplitArrays]] = {"train": [], "val": [], "test": []}
        split_specs = (
            ("train", 24, "2022-01-01T00:00:00"),
            ("val", 24, "2024-01-01T00:00:00"),
            ("test", 96, "2025-01-01T00:00:00"),
        )
        for split_name, n_rows, start_ts in split_specs:
            for st_idx, site_id, st_name in stations_meta:
                phys_t = (
                    20.0
                    + st_idx * 15.0
                    + rng.uniform(5.0, 80.0, size=(n_rows, n_targets)).astype(np.float32)
                )
                mask_t = np.ones((n_rows, n_targets), dtype=bool)
                if split_name == "test":
                    mask_t[12, 0] = False
                    mask_t[30, 4] = False
                y_anchor = (0.6 * scaler.transform_targets(phys_t, mask_t) + 0.15).astype(
                    np.float32
                )
                splits[split_name].append(
                    _make_test_station(
                        station_idx=st_idx,
                        site_id=site_id,
                        station_name=st_name,
                        split_name=split_name,
                        n_rows=n_rows,
                        n_features=n_features,
                        phys_targets=phys_t,
                        target_mask=mask_t,
                        scaler=scaler,
                        start_ts=start_ts,
                        feature_offset=float(st_idx) * 0.5,
                        y_anchor=y_anchor,
                    )
                )

        prepared = PreparedData(
            splits=splits,
            scaler=scaler,
            feature_names=feature_names,
            config=_build_cache_config(
                ffill_limit=DEFAULT_FFILL_LIMIT,
                include_missing_indicators=True,
            ),
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            cache_dir = root / "cache"
            ckpt_dir = root / "checkpoints"
            out_dir = root / "results"
            save_prepared_data(prepared, cache_dir)

            torch.manual_seed(42)
            lstm_model = build_model(
                "lstm",
                input_dim=n_features,
                output_dim=n_targets,
                hidden_size=16,
                num_layers=1,
                dropout=0.15,
            )
            save_checkpoint(
                ckpt_dir / "v2_lstm.pt",
                lstm_model,
                train_config={
                    "seq_len": 4,
                    "lr": 0.001,
                    "weight_decay": 0.001,
                    "scheduler": "CosineAnnealingLR",
                    "eta_min": 1e-5,
                    "loss_type": "huber",
                    "huber_beta": 0.5,
                    "target_mode": "residual",
                    "min_input_obs_ratio": 0.25,
                },
                best_epoch=2,
                best_val_loss=0.055,
                best_val_mse=0.125,
                target_mode="residual",
                loss_type="huber",
                huber_beta=0.5,
                feature_names=feature_names,
                target_columns=TARGET_COLUMNS,
            )

            cnn_model = build_model(
                "lstm_cnn",
                input_dim=n_features,
                output_dim=n_targets,
                hidden_size=16,
                num_layers=1,
                conv_filters=8,
                kernel_size=3,
                dropout=0.15,
                skip_connection=True,
            )
            save_checkpoint(
                ckpt_dir / "v2_cnn.pt",
                cnn_model,
                train_config={
                    "seq_len": 6,
                    "lr": 0.0015,
                    "weight_decay": 0.001,
                    "scheduler": "CosineAnnealingLR",
                    "eta_min": 1e-5,
                    "loss_type": "huber",
                    "huber_beta": 0.5,
                    "target_mode": "residual",
                    "min_input_obs_ratio": 0.25,
                },
                best_epoch=3,
                best_val_loss=0.052,
                best_val_mse=0.125,
                target_mode="residual",
                loss_type="huber",
                huber_beta=0.5,
                feature_names=feature_names,
                target_columns=TARGET_COLUMNS,
            )

            ga_csv_path = root / "ga_history.csv"
            with ga_csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(GA_HISTORY_COLUMNS))
                writer.writeheader()
                for model_type in ("lstm", "lstm_cnn"):
                    eval_idx = 0
                    bsf = float("inf")
                    for gen in (1, 2, 3):
                        for ind in (0, 1):
                            eval_idx += 1
                            val_loss = 0.09 - 0.01 * gen - 0.002 * ind
                            bsf = min(bsf, val_loss)
                            writer.writerow(
                                {
                                    "model_type": model_type,
                                    "generation": gen,
                                    "individual_idx": ind,
                                    "eval_idx": eval_idx,
                                    "seq_len": 4 if model_type == "lstm" else 6,
                                    "hidden_size": 16,
                                    "num_layers": 1,
                                    "conv_filters": "" if model_type == "lstm" else 8,
                                    "kernel_size": "" if model_type == "lstm" else 3,
                                    "dropout": 0.15,
                                    "lr": 0.001 if model_type == "lstm" else 0.0015,
                                    "val_loss": val_loss,
                                    "best_epoch": gen,
                                    "eval_time_s": 0.1,
                                    "cache_hit": False,
                                    "is_best_in_gen": ind == 0,
                                    "best_so_far_val_loss": bsf,
                                    "status": "ok",
                                }
                            )

            specs = (
                ModelEvalSpec("v2_lstm", "Residual LSTM", "v2_lstm.pt"),
                ModelEvalSpec("v2_cnn", "Residual LSTM-CNN", "v2_cnn.pt"),
            )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                summary_out = evaluate_models(
                    specs=specs,
                    dataset_dir=root / "unused_dataset",
                    cache_dir=cache_dir,
                    checkpoint_dir=ckpt_dir,
                    output_dir=out_dir,
                    eval_batch_size=32,
                    device="cpu",
                    use_amp=False,
                    mape_threshold=0.1,
                    verbose=False,
                    generate_plots=True,
                    ga_history_csv=ga_csv_path,
                    window_hours=48,
                    scatter_max_points=200,
                    seed=42,
                )

            runtime_warnings = [
                w for w in caught if issubclass(w.category, RuntimeWarning)
            ]
            self.assertEqual(
                runtime_warnings,
                [],
                f"Unexpected RuntimeWarnings: {[str(w.message) for w in runtime_warnings]}",
            )

            csv_df = pd.read_csv(summary_out["csv_path"])
            self.assertEqual(tuple(csv_df.columns), COMPARISON_COLUMNS)
            self.assertEqual(len(csv_df), 14)

            md_text = Path(summary_out["markdown_path"]).read_text(encoding="utf-8")
            self.assertIn("Val Loss (Std)", md_text)
            self.assertNotIn("Val MSE (Std)", md_text)
            self.assertIn("target_mode='residual'", md_text)
            self.assertIn("y_hat_{t+1} = y_t + Δy_hat", md_text)

            json_text = Path(summary_out["summary_path"]).read_text(encoding="utf-8")
            parsed = json.loads(json_text, parse_constant=_reject_nonfinite_json_constant)
            for key in ("v2_lstm", "v2_cnn"):
                entry = parsed["models"][key]
                self.assertEqual(entry["target_mode"], "residual")
                self.assertEqual(entry["loss_type"], "huber")
                self.assertAlmostEqual(float(entry["best_val_mse"]), 0.125, places=6)
                self.assertEqual(entry["model_config"]["input_dim"], 67)
            self.assertIs(parsed["models"]["v2_cnn"]["model_config"]["skip_connection"], True)

            self.assertEqual(set(parsed["plot_paths"].keys()), set(_EXPECTED_PLOT_KEYS))
            for plot_key in _EXPECTED_PLOT_KEYS:
                plot_file = Path(parsed["plot_paths"][plot_key])
                self.assertTrue(plot_file.is_file(), f"Missing plot: {plot_file}")
                raw_bytes = plot_file.read_bytes()
                self.assertGreater(len(raw_bytes), 1024)
                self.assertTrue(raw_bytes.startswith(_PNG_SIGNATURE))


class RealEvaluationArtifactsTests(unittest.TestCase):
    """Cross-validate persisted real results/ artifacts against trained checkpoints."""

    _CHECKPOINT_DIR = Path("checkpoints")
    _RESULTS_DIR = Path("results")

    def _require_real_artifacts(self) -> tuple[dict[str, Path], Path, Path, Path]:
        ckpt_paths = {
            spec.model_key: self._CHECKPOINT_DIR / spec.checkpoint_filename
            for spec in DEFAULT_EVAL_SPECS
        }
        summary_json = self._RESULTS_DIR / "evaluation_summary.json"
        comp_csv = self._RESULTS_DIR / "model_comparison.csv"
        comp_md = self._RESULTS_DIR / "model_comparison.md"
        ga_csv = self._RESULTS_DIR / "ga_history.csv"

        required = [*ckpt_paths.values(), summary_json, comp_csv, comp_md, ga_csv]
        missing = [str(p) for p in required if not p.is_file()]
        if missing:
            self.skipTest(
                "Persisted evaluation or checkpoint artifacts not present (gitignored): "
                + ", ".join(missing)
            )
        return ckpt_paths, summary_json, comp_csv, comp_md

    def test_real_evaluation_artifacts_match_checkpoints_and_plots(self) -> None:
        ckpt_paths, summary_json_path, comp_csv_path, comp_md_path = (
            self._require_real_artifacts()
        )

        summary = json.loads(
            summary_json_path.read_text(encoding="utf-8"),
            parse_constant=_reject_nonfinite_json_constant,
        )
        self.assertEqual(summary["split"]["name"], "test")
        self.assertEqual(summary["split"]["years"], [2025, 2026])
        self.assertAlmostEqual(float(summary["metrics_config"]["mape_threshold"]), 0.1)
        self.assertTrue(summary["metrics_config"]["masked_only"])
        self.assertEqual(summary["target_columns"], list(TARGET_COLUMNS))

        expected_keys = {spec.model_key for spec in DEFAULT_EVAL_SPECS}
        self.assertEqual(set(summary["models"].keys()), expected_keys)
        expected_seq_lens = {
            "baseline_lstm": 24,
            "baseline_lstm_cnn": 24,
            "ga_lstm": 24,
            "ga_lstm_cnn": 48,
        }

        for model_key, ckpt_path in ckpt_paths.items():
            entry = summary["models"][model_key]
            _model, ckpt = load_checkpoint(ckpt_path, map_location="cpu")
            self.assertEqual(entry["seq_len"], expected_seq_lens[model_key])
            self.assertEqual(entry["seq_len"], int(ckpt["train_config"]["seq_len"]))
            self.assertEqual(entry["model_type"], ckpt["model_type"])
            self.assertEqual(entry["model_config"], ckpt["model_config"])
            self.assertEqual(entry["target_mode"], "residual")
            self.assertEqual(entry["loss_type"], "huber")
            self.assertEqual(int(entry["model_config"]["input_dim"]), 67)
            if entry["model_type"] == "lstm_cnn":
                self.assertTrue(bool(entry["model_config"].get("skip_connection")))
            self.assertEqual(entry["best_epoch"], int(ckpt["best_epoch"]))
            self.assertAlmostEqual(
                float(entry["best_val_loss"]),
                float(ckpt["best_val_loss"]),
                places=7,
            )
            self.assertAlmostEqual(
                float(entry["best_val_mse"]),
                float(ckpt["best_val_mse"]),
                places=7,
            )
            self.assertGreater(int(entry["num_test_windows"]), 140_000)
            self.assertTrue(math.isfinite(float(entry["standardized_test_mse"])))
            self.assertGreater(float(entry["standardized_test_mse"]), 0.0)
            self.assertLess(float(entry["standardized_test_mse"]), 0.085)
            if torch.cuda.is_available():
                self.assertTrue(entry["amp_enabled"])

            overall = entry["overall_metrics"]
            for metric_name in ("rmse", "mae", "r2", "mape"):
                self.assertTrue(
                    math.isfinite(float(overall[metric_name])),
                    f"Non-finite {metric_name} for {model_key}",
                )
            self.assertGreater(float(overall["r2"]), 0.875)
            self.assertLess(float(overall["rmse"]), 15.2)
            self.assertLess(float(overall["mae"]), 8.7)
            self.assertLess(float(overall["mape"]), 25.0)

            per_poll = entry["per_pollutant_metrics"]
            self.assertGreater(float(per_poll["PM2.5 (µg/m³)"]["r2"]), 0.91)
            self.assertEqual(list(per_poll.keys()), list(TARGET_COLUMNS))
            for col, metrics in per_poll.items():
                for metric_name in ("rmse", "mae", "r2", "mape"):
                    self.assertTrue(
                        math.isfinite(float(metrics[metric_name])),
                        f"Non-finite {metric_name} for {model_key}/{col}",
                    )
                self.assertGreater(int(metrics["n_obs"]), 130_000)
                self.assertGreater(int(metrics["n_mape_valid"]), 120_000)
                self.assertLessEqual(int(metrics["n_mape_valid"]), int(metrics["n_obs"]))

        # Cross-validate CSV table (4 models * 7 rows = 28 rows).
        df = pd.read_csv(comp_csv_path)
        self.assertEqual(tuple(df.columns), COMPARISON_COLUMNS)
        self.assertEqual(len(df), 28)
        self.assertEqual(set(df["model_key"]), expected_keys)
        expected_targets = {"OVERALL_MACRO", *TARGET_COLUMNS}
        for model_key in expected_keys:
            sub = df[df["model_key"] == model_key]
            self.assertEqual(len(sub), 7)
            self.assertEqual(set(sub["target"]), expected_targets)
            macro_row = sub[sub["target"] == "OVERALL_MACRO"].iloc[0]
            overall = summary["models"][model_key]["overall_metrics"]
            self.assertAlmostEqual(float(macro_row["rmse"]), float(overall["rmse"]), places=5)
            self.assertAlmostEqual(float(macro_row["mae"]), float(overall["mae"]), places=5)
            self.assertAlmostEqual(float(macro_row["r2"]), float(overall["r2"]), places=5)
            self.assertAlmostEqual(float(macro_row["mape_pct"]), float(overall["mape"]), places=5)

        # Cross-validate Markdown report.
        md_text = comp_md_path.read_text(encoding="utf-8")
        self.assertIn("Val Loss (Std)", md_text)
        self.assertIn("Target Reconstruction & Validation Loss", md_text)
        for spec in DEFAULT_EVAL_SPECS:
            self.assertIn(spec.model_name, md_text)
        for col in TARGET_COLUMNS:
            self.assertIn(col, md_text)

        # Cross-validate all 5 PNG plots.
        self.assertEqual(set(summary["plot_paths"].keys()), set(_EXPECTED_PLOT_KEYS))
        for plot_key in _EXPECTED_PLOT_KEYS:
            plot_path = Path(summary["plot_paths"][plot_key])
            self.assertTrue(plot_path.is_file(), f"Missing PNG plot {plot_key}: {plot_path}")
            self.assertEqual(plot_path.parent, self._RESULTS_DIR)
            raw = plot_path.read_bytes()
            self.assertGreater(len(raw), 10_240)
            self.assertTrue(raw.startswith(_PNG_SIGNATURE))


if __name__ == "__main__":
    unittest.main()
