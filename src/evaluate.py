"""Evaluation engine, masked physical-unit metrics, and CUDA AMP test inference."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg", force=False)
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data import (
    AirQualityWindowDataset,
    PreparedData,
    SplitScaler,
    TARGET_COLUMNS,
    TEST_START_TS,
    TEST_YEARS,
    create_dataloaders,
    prepare_or_load_data,
    reconstruct_residual_targets,
)
from src.train import (
    _atomic_write,
    _infer_loader_target_mode,
    _iter_batches,
    _maybe_build_batch_cache,
    _validate_target_mode,
    load_checkpoint,
    resolve_device,
)

DEFAULT_MAPE_THRESHOLD: float = 0.1


@dataclass(frozen=True)
class ModelEvalSpec:
    """Canonical model specification mapping an evaluation key to a checkpoint file."""

    model_key: str
    model_name: str
    checkpoint_filename: str


DEFAULT_EVAL_SPECS: tuple[ModelEvalSpec, ...] = (
    ModelEvalSpec("baseline_lstm", "Baseline LSTM", "baseline_lstm_best.pt"),
    ModelEvalSpec(
        "baseline_lstm_cnn", "Baseline LSTM-CNN", "baseline_lstm_cnn_best.pt"
    ),
    ModelEvalSpec("ga_lstm", "GA-LSTM", "ga_lstm_best.pt"),
    ModelEvalSpec("ga_lstm_cnn", "GA-LSTM-CNN", "ga_lstm_cnn_best.pt"),
)


@dataclass
class ModelEvaluationResult:
    """Physical-unit predictions, masked metrics, and metadata for one evaluated checkpoint."""

    model_key: str
    model_name: str
    model_type: str
    checkpoint_path: Path
    seq_len: int
    min_input_obs_ratio: float
    model_config: dict[str, Any]
    train_config: dict[str, Any]
    best_epoch: int | None
    best_val_loss: float | None
    standardized_mse: float
    overall_metrics: dict[str, Any]
    per_pollutant_metrics: dict[str, dict[str, Any]]
    num_test_windows: int
    inference_time_s: float
    device: str
    amp_enabled: bool
    y_true_phys: np.ndarray
    y_pred_phys: np.ndarray
    mask: np.ndarray
    sample_metadata: pd.DataFrame
    target_mode: str = "absolute"
    best_val_mse: float | None = None
    loss_type: str | None = None


def _validate_mape_threshold(mape_threshold: float) -> float:
    """Validate that mape_threshold is a strictly positive finite float."""
    if isinstance(mape_threshold, bool):
        raise ValueError("mape_threshold must be a positive finite float, not bool.")
    threshold = float(mape_threshold)
    if not math.isfinite(threshold) or threshold <= 0.0:
        raise ValueError(
            f"mape_threshold must be finite and > 0.0, got {mape_threshold!r}."
        )
    return threshold


def _to_bool_mask(mask: np.ndarray, expected_ndim: int | None = None) -> np.ndarray:
    """Convert boolean or float mask array into a validated boolean mask."""
    mask_arr = np.asarray(mask)
    if expected_ndim is not None and mask_arr.ndim != expected_ndim:
        raise ValueError(
            f"mask must be {expected_ndim}D, got shape {mask_arr.shape}."
        )
    if np.issubdtype(mask_arr.dtype, np.bool_):
        return mask_arr
    mask_f = mask_arr.astype(np.float64, copy=False)
    if not np.isfinite(mask_f).all():
        raise ValueError("mask contains non-finite values.")
    return mask_f > 0.5


def compute_target_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mask: np.ndarray,
    mape_threshold: float = DEFAULT_MAPE_THRESHOLD,
) -> dict[str, float | int]:
    """Compute float64 masked RMSE, MAE, R2, and near-zero-safe MAPE for 1D arrays."""
    threshold = _validate_mape_threshold(mape_threshold)
    yt_arr = np.asarray(y_true)
    yp_arr = np.asarray(y_pred)
    obs = _to_bool_mask(mask, expected_ndim=1)

    if yt_arr.ndim != 1 or yp_arr.ndim != 1:
        raise ValueError(
            f"y_true and y_pred must be 1D arrays, got {yt_arr.shape} and {yp_arr.shape}."
        )
    if yt_arr.shape != yp_arr.shape or yt_arr.shape != obs.shape:
        raise ValueError(
            "y_true, y_pred, and mask must have identical shapes; got "
            f"{yt_arr.shape}, {yp_arr.shape}, {obs.shape}."
        )

    n_obs = int(np.count_nonzero(obs))
    if n_obs == 0:
        return {
            "rmse": float("nan"),
            "mae": float("nan"),
            "r2": float("nan"),
            "mape": float("nan"),
            "n_obs": 0,
            "n_mape_valid": 0,
        }

    yt = yt_arr[obs].astype(np.float64)
    yp = yp_arr[obs].astype(np.float64)
    if not np.isfinite(yt).all():
        raise ValueError("Observed y_true entries contain non-finite values.")
    if not np.isfinite(yp).all():
        raise ValueError("Observed y_pred entries contain non-finite values.")

    err = yp - yt
    sq_err = err**2
    rmse = float(np.sqrt(np.mean(sq_err)))
    mae = float(np.mean(np.abs(err)))

    ss_res = float(np.sum(sq_err))
    yt_mean = float(np.mean(yt))
    ss_tot = float(np.sum((yt - yt_mean) ** 2))
    if n_obs < 2:
        r2 = float("nan")
    elif ss_tot <= 1e-12:
        r2 = 1.0 if ss_res <= 1e-12 else 0.0
    else:
        r2 = float(1.0 - ss_res / ss_tot)

    mape_valid = np.abs(yt) >= threshold
    n_mape_valid = int(np.count_nonzero(mape_valid))
    if n_mape_valid == 0:
        mape = float("nan")
    else:
        mape = float(
            np.mean(np.abs(err[mape_valid]) / np.abs(yt[mape_valid])) * 100.0
        )

    return {
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "mape": mape,
        "n_obs": n_obs,
        "n_mape_valid": n_mape_valid,
    }


def _safe_macro_mean(values: Sequence[float]) -> float:
    """Compute arithmetic mean over finite values without emitting empty-slice warnings."""
    finite = [float(v) for v in values if math.isfinite(float(v))]
    if not finite:
        return float("nan")
    return float(np.mean(np.asarray(finite, dtype=np.float64)))


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mask: np.ndarray,
    target_columns: Sequence[str] = TARGET_COLUMNS,
    mape_threshold: float = DEFAULT_MAPE_THRESHOLD,
) -> dict[str, Any]:
    """Compute macro-averaged and per-pollutant masked physical-unit metrics."""
    threshold = _validate_mape_threshold(mape_threshold)
    cols = tuple(str(c) for c in target_columns)
    if not cols:
        raise ValueError("target_columns must be non-empty.")
    if len(set(cols)) != len(cols):
        raise ValueError(f"target_columns contains duplicates: {cols}")

    yt_arr = np.asarray(y_true)
    yp_arr = np.asarray(y_pred)
    obs_mask = _to_bool_mask(mask, expected_ndim=2)

    if yt_arr.ndim != 2 or yp_arr.ndim != 2:
        raise ValueError(
            f"y_true and y_pred must be 2D arrays, got {yt_arr.shape} and {yp_arr.shape}."
        )
    if yt_arr.shape != yp_arr.shape or yt_arr.shape != obs_mask.shape:
        raise ValueError(
            "y_true, y_pred, and mask must have identical (N, C) shapes; got "
            f"{yt_arr.shape}, {yp_arr.shape}, {obs_mask.shape}."
        )
    if yt_arr.shape[1] != len(cols):
        raise ValueError(
            f"Target column count mismatch: array has {yt_arr.shape[1]} columns, "
            f"expected {len(cols)} ({cols})."
        )

    per_pollutant: dict[str, dict[str, float | int]] = {}
    for idx, col_name in enumerate(cols):
        per_pollutant[col_name] = compute_target_metrics(
            yt_arr[:, idx],
            yp_arr[:, idx],
            obs_mask[:, idx],
            mape_threshold=threshold,
        )

    overall: dict[str, float | int] = {
        "rmse": _safe_macro_mean([m["rmse"] for m in per_pollutant.values()]),
        "mae": _safe_macro_mean([m["mae"] for m in per_pollutant.values()]),
        "r2": _safe_macro_mean([m["r2"] for m in per_pollutant.values()]),
        "mape": _safe_macro_mean([m["mape"] for m in per_pollutant.values()]),
        "total_observed_entries": int(
            sum(int(m["n_obs"]) for m in per_pollutant.values())
        ),
        "total_mape_valid_entries": int(
            sum(int(m["n_mape_valid"]) for m in per_pollutant.values())
        ),
    }

    return {
        "overall": overall,
        "per_pollutant": per_pollutant,
        "mape_threshold": threshold,
    }


def _build_synthetic_metadata(num_samples: int) -> pd.DataFrame:
    """Build synthetic aligned metadata when evaluating non-AirQualityWindowDataset loaders."""
    return pd.DataFrame(
        {
            "sample_idx": np.arange(num_samples, dtype=np.int64),
            "station_idx": np.zeros(num_samples, dtype=np.int32),
            "site_id": np.full(num_samples, "synthetic", dtype=object),
            "station_name": np.full(num_samples, "Synthetic", dtype=object),
            "target_timestamp": pd.date_range(
                "2025-01-01", periods=num_samples, freq="1h"
            ),
        }
    )


@torch.no_grad()
def predict_on_loader(
    model: nn.Module,
    loader: DataLoader[Any],
    scaler: SplitScaler,
    device: str | torch.device | None = None,
    use_amp: bool = True,
    max_batches: int | None = None,
    target_mode: str | None = None,
) -> dict[str, Any]:
    """Run CUDA AMP inference on a DataLoader and invert targets to physical units."""
    if max_batches is not None and max_batches < 1:
        raise ValueError(f"max_batches must be >= 1 when provided, got {max_batches}.")

    expected_mode: str | None = None
    if target_mode is not None:
        expected_mode = _validate_target_mode(target_mode)
        inferred_mode = _infer_loader_target_mode(loader)
        if inferred_mode is not None and inferred_mode != expected_mode:
            raise ValueError(
                f"Explicit target_mode={expected_mode!r} does not match "
                f"DataLoader mode={inferred_mode!r}."
            )

    resolved_device = resolve_device(device)
    amp_enabled = bool(use_amp and resolved_device.type == "cuda")

    model.to(resolved_device)
    model.eval()

    cache = _maybe_build_batch_cache(loader)
    total_sq_err = torch.zeros((), device=resolved_device, dtype=torch.float64)
    total_mask_sum = torch.zeros((), device=resolved_device, dtype=torch.float64)

    pred_chunks: list[np.ndarray] = []
    target_chunks: list[np.ndarray] = []
    mask_chunks: list[np.ndarray] = []

    expected_targets = len(scaler.target_columns)
    batch_count = 0
    seen_tuple_len: int | None = None

    if resolved_device.type == "cuda":
        torch.cuda.synchronize(resolved_device)
    t0 = time.perf_counter()

    for batch in _iter_batches(
        loader,
        resolved_device,
        max_batches=max_batches,
        cache=cache,
    ):
        batch_count += 1
        if not isinstance(batch, (tuple, list)) or len(batch) not in (3, 4):
            got_desc = (
                f"len={len(batch)}"
                if isinstance(batch, (tuple, list))
                else type(batch).__name__
            )
            raise ValueError(
                "Expected 3-tuple (xb, yb, mb) or 4-tuple (xb, delta_y, mb, y_anchor) batch, "
                f"got {got_desc}."
            )
        if seen_tuple_len is None:
            seen_tuple_len = len(batch)
        elif len(batch) != seen_tuple_len:
            raise ValueError(
                f"Inconsistent batch tuple length in DataLoader: {len(batch)} != {seen_tuple_len}."
            )

        if len(batch) == 3:
            xb, yb, mb = batch
            y_anchor = None
            batch_mode = "absolute"
        else:
            xb, yb, mb, y_anchor = batch
            batch_mode = "residual"

        if expected_mode is not None and batch_mode != expected_mode:
            raise ValueError(
                f"Batch tuple mode={batch_mode!r} does not match expected "
                f"target_mode={expected_mode!r}."
            )

        with torch.amp.autocast(device_type=resolved_device.type, enabled=amp_enabled):
            preds = model(xb)

        preds_f32 = preds.float()
        targets_f32 = yb.float()
        mask_f32 = mb.float()

        if preds_f32.shape != targets_f32.shape or preds_f32.shape != mask_f32.shape:
            raise ValueError(
                "Model output, target, and mask shapes mismatch: "
                f"preds={tuple(preds_f32.shape)}, targets={tuple(targets_f32.shape)}, "
                f"mask={tuple(mask_f32.shape)}."
            )
        if preds_f32.ndim != 2 or preds_f32.shape[1] != expected_targets:
            raise ValueError(
                f"Expected prediction shape (B, {expected_targets}), "
                f"got {tuple(preds_f32.shape)}."
            )

        if y_anchor is not None:
            y_anchor_f32 = y_anchor.float()
            if y_anchor_f32.shape != preds_f32.shape:
                raise ValueError(
                    "y_anchor shape must match preds/targets/mask; got "
                    f"y_anchor={tuple(y_anchor_f32.shape)}, preds={tuple(preds_f32.shape)}."
                )
            if not torch.isfinite(y_anchor_f32).all():
                raise RuntimeError(
                    "Non-finite y_anchor encountered during residual target reconstruction."
                )
            preds_std = reconstruct_residual_targets(preds_f32, y_anchor_f32)
            targets_std = reconstruct_residual_targets(targets_f32, y_anchor_f32)
        else:
            preds_std = preds_f32
            targets_std = targets_f32

        preds_f64 = preds_std.to(dtype=torch.float64)
        targets_f64 = targets_std.to(dtype=torch.float64)
        mask_f64 = mask_f32.to(dtype=torch.float64)
        total_sq_err += ((preds_f64 - targets_f64) ** 2 * mask_f64).sum()
        total_mask_sum += mask_f64.sum()

        pred_chunks.append(preds_std.cpu().numpy())
        target_chunks.append(targets_std.cpu().numpy())
        mask_chunks.append((mask_f32 > 0.5).cpu().numpy())

    if resolved_device.type == "cuda":
        torch.cuda.synchronize(resolved_device)
    inference_time_s = float(time.perf_counter() - t0)

    if batch_count == 0:
        raise ValueError("Evaluation DataLoader yielded 0 batches.")

    sq_err_val = float(total_sq_err.item())
    mask_val = float(total_mask_sum.item())
    if not math.isfinite(sq_err_val) or not math.isfinite(mask_val):
        raise RuntimeError(
            f"Non-finite standardized MSE totals: sq_err={sq_err_val}, mask_sum={mask_val}."
        )
    standardized_mse = float(sq_err_val / mask_val) if mask_val > 0.0 else 0.0

    y_pred_std = np.concatenate(pred_chunks, axis=0).astype(np.float32, copy=False)
    y_true_std = np.concatenate(target_chunks, axis=0).astype(np.float32, copy=False)
    mask_bool = np.concatenate(mask_chunks, axis=0).astype(bool, copy=False)

    if not np.isfinite(y_pred_std).all():
        raise RuntimeError("Non-finite standardized predictions produced during inference.")
    if mask_bool.any() and not np.isfinite(y_true_std[mask_bool]).all():
        raise RuntimeError("Observed standardized targets contain non-finite values.")

    y_pred_phys = np.asarray(
        scaler.inverse_transform_targets(y_pred_std), dtype=np.float32
    )
    y_true_phys_raw = np.asarray(
        scaler.inverse_transform_targets(y_true_std), dtype=np.float32
    )
    # Mask unobserved targets to NaN so 0.0-padded slots never appear as target_mean.
    y_true_phys = np.where(mask_bool, y_true_phys_raw, np.nan).astype(
        np.float32, copy=False
    )

    if not np.isfinite(y_pred_phys).all():
        raise RuntimeError("Non-finite physical-unit predictions after inverse scaling.")
    if mask_bool.any() and not np.isfinite(y_true_phys[mask_bool]).all():
        raise RuntimeError(
            "Observed physical-unit ground truth contains non-finite values."
        )

    return {
        "y_true_phys": y_true_phys,
        "y_pred_phys": y_pred_phys,
        "mask": mask_bool,
        "standardized_mse": standardized_mse,
        "num_samples": int(y_pred_phys.shape[0]),
        "inference_time_s": inference_time_s,
        "device": str(resolved_device),
        "amp_enabled": bool(amp_enabled),
        "target_mode": "residual" if seen_tuple_len == 4 else "absolute",
    }


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    prepared: PreparedData | None = None,
    model_key: str | None = None,
    model_name: str | None = None,
    dataset_dir: str | Path = "dataset",
    cache_dir: str | Path = "checkpoints/preprocessing",
    test_loader: DataLoader[Any] | None = None,
    eval_batch_size: int = 512,
    num_workers: int = 0,
    eval_start_offset: int | None = None,
    device: str | torch.device | None = None,
    use_amp: bool = True,
    mape_threshold: float = DEFAULT_MAPE_THRESHOLD,
    max_batches: int | None = None,
    verify_dataset_invariants: bool = True,
    test_loader_cache: dict[tuple[Any, ...], DataLoader[Any]] | None = None,
) -> ModelEvaluationResult:
    """Load a checkpoint, align its seq_len-specific 2025-2026 test loader, and evaluate."""
    ckpt_path = Path(checkpoint_path)
    resolved_device = resolve_device(device)
    model, ckpt = load_checkpoint(ckpt_path, map_location=resolved_device)

    model_config = dict(ckpt["model_config"])
    train_config = dict(ckpt.get("train_config") or {})
    if "seq_len" not in train_config or train_config["seq_len"] is None:
        raise KeyError(
            f"Checkpoint {ckpt_path} is missing train_config['seq_len']."
        )

    seq_len = int(train_config["seq_len"])
    if seq_len < 1:
        raise ValueError(f"Checkpoint {ckpt_path} has invalid seq_len={seq_len}.")

    min_input_obs_ratio = float(train_config.get("min_input_obs_ratio", 0.25))
    model_type = str(
        ckpt.get("model_type")
        or model_config.get("model_type")
        or type(model).__name__.lower()
    )

    ckpt_target_mode = (
        _validate_target_mode(ckpt["target_mode"])
        if ckpt.get("target_mode") is not None
        else None
    )
    cfg_target_mode = (
        _validate_target_mode(train_config["target_mode"])
        if train_config.get("target_mode") is not None
        else None
    )
    if (
        ckpt_target_mode is not None
        and cfg_target_mode is not None
        and ckpt_target_mode != cfg_target_mode
    ):
        raise ValueError(
            f"Checkpoint {ckpt_path} has conflicting target_mode values: "
            f"ckpt={ckpt_target_mode!r}, train_config={cfg_target_mode!r}."
        )
    target_mode = ckpt_target_mode or cfg_target_mode or "absolute"
    residual_target = target_mode == "residual"

    if prepared is None:
        prepared = prepare_or_load_data(dataset_dir=dataset_dir, cache_dir=cache_dir)

    if ckpt.get("feature_names") is not None:
        ckpt_features = tuple(str(col) for col in ckpt["feature_names"])
        if ckpt_features != tuple(prepared.feature_names):
            raise ValueError(
                f"Feature mismatch between checkpoint {ckpt_path} and prepared data: "
                f"{len(ckpt_features)} vs {len(prepared.feature_names)}."
            )
    if ckpt.get("target_columns") is not None:
        ckpt_targets = tuple(str(col) for col in ckpt["target_columns"])
        if ckpt_targets != tuple(prepared.scaler.target_columns):
            raise ValueError(
                f"Target mismatch between checkpoint {ckpt_path} and prepared scaler: "
                f"{ckpt_targets} vs {prepared.scaler.target_columns}."
            )
    if (
        "input_dim" in model_config
        and int(model_config["input_dim"]) != len(prepared.feature_names)
    ):
        raise ValueError(
            f"Checkpoint input_dim={model_config['input_dim']} != "
            f"prepared feature count {len(prepared.feature_names)}."
        )
    if (
        "output_dim" in model_config
        and int(model_config["output_dim"]) != len(prepared.scaler.target_columns)
    ):
        raise ValueError(
            f"Checkpoint output_dim={model_config['output_dim']} != "
            f"prepared target count {len(prepared.scaler.target_columns)}."
        )

    loader_key = (seq_len, min_input_obs_ratio, eval_start_offset, residual_target)
    if test_loader is not None:
        active_test_loader = test_loader
        if isinstance(active_test_loader.dataset, AirQualityWindowDataset):
            ds_seq_len = active_test_loader.dataset.seq_len
            if ds_seq_len != seq_len:
                raise ValueError(
                    f"Provided test_loader seq_len={ds_seq_len} does not match "
                    f"checkpoint {ckpt_path} seq_len={seq_len}."
                )
            if bool(active_test_loader.dataset.residual_target) != residual_target:
                raise ValueError(
                    "Provided test_loader residual_target="
                    f"{bool(active_test_loader.dataset.residual_target)} does not match "
                    f"checkpoint {ckpt_path} target_mode={target_mode!r}."
                )
    elif test_loader_cache is not None and loader_key in test_loader_cache:
        active_test_loader = test_loader_cache[loader_key]
    else:
        loaders = create_dataloaders(
            prepared=prepared,
            seq_len=seq_len,
            batch_size=eval_batch_size,
            val_batch_size=eval_batch_size,
            min_input_obs_ratio=min_input_obs_ratio,
            num_workers=num_workers,
            eval_start_offset=eval_start_offset,
            residual_target=residual_target,
        )
        active_test_loader = loaders["test"]
        if test_loader_cache is not None:
            test_loader_cache[loader_key] = active_test_loader

    if isinstance(active_test_loader.dataset, AirQualityWindowDataset):
        ds = active_test_loader.dataset
        if ds.split_name != "test":
            raise ValueError(
                f"Expected split_name='test' for evaluation dataset, got {ds.split_name!r}."
            )
        if verify_dataset_invariants:
            invariants = ds.verify_invariants()
            if not invariants["ok"]:
                raise RuntimeError(
                    f"Test dataset invariant check failed for {ckpt_path}: {invariants}"
                )

    pred_out = predict_on_loader(
        model=model,
        loader=active_test_loader,
        scaler=prepared.scaler,
        device=resolved_device,
        use_amp=use_amp,
        max_batches=max_batches,
        target_mode=target_mode,
    )

    metrics = compute_regression_metrics(
        y_true=pred_out["y_true_phys"],
        y_pred=pred_out["y_pred_phys"],
        mask=pred_out["mask"],
        target_columns=prepared.scaler.target_columns,
        mape_threshold=mape_threshold,
    )

    num_samples = int(pred_out["num_samples"])
    if isinstance(active_test_loader.dataset, AirQualityWindowDataset):
        sample_metadata = active_test_loader.dataset.get_sample_metadata()
        if len(sample_metadata) != num_samples:
            sample_metadata = sample_metadata.iloc[:num_samples].reset_index(drop=True)
    else:
        sample_metadata = _build_synthetic_metadata(num_samples)

    resolved_key = model_key or ckpt_path.stem
    resolved_name = model_name or resolved_key
    best_epoch = (
        int(ckpt["best_epoch"]) if ckpt.get("best_epoch") is not None else None
    )
    best_val_loss = (
        float(ckpt["best_val_loss"]) if ckpt.get("best_val_loss") is not None else None
    )
    best_val_mse = (
        float(ckpt["best_val_mse"]) if ckpt.get("best_val_mse") is not None else None
    )
    raw_loss_type = ckpt.get("loss_type") or train_config.get("loss_type")
    loss_type = str(raw_loss_type) if raw_loss_type is not None else None

    return ModelEvaluationResult(
        model_key=resolved_key,
        model_name=resolved_name,
        model_type=model_type,
        checkpoint_path=ckpt_path,
        seq_len=seq_len,
        min_input_obs_ratio=min_input_obs_ratio,
        model_config=model_config,
        train_config=train_config,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        standardized_mse=float(pred_out["standardized_mse"]),
        overall_metrics=dict(metrics["overall"]),
        per_pollutant_metrics=dict(metrics["per_pollutant"]),
        num_test_windows=num_samples,
        inference_time_s=float(pred_out["inference_time_s"]),
        device=str(pred_out["device"]),
        amp_enabled=bool(pred_out["amp_enabled"]),
        y_true_phys=pred_out["y_true_phys"],
        y_pred_phys=pred_out["y_pred_phys"],
        mask=pred_out["mask"],
        sample_metadata=sample_metadata,
        target_mode=target_mode,
        best_val_mse=best_val_mse,
        loss_type=loss_type,
    )


COMPARISON_COLUMNS: tuple[str, ...] = (
    "model_key",
    "model_name",
    "model_type",
    "seq_len",
    "hidden_size",
    "num_layers",
    "conv_filters",
    "kernel_size",
    "dropout",
    "lr",
    "best_epoch",
    "best_val_loss",
    "standardized_test_mse",
    "target",
    "rmse",
    "mae",
    "r2",
    "mape_pct",
    "n_obs",
    "n_mape_valid",
)

_INT64_COMPARISON_COLS: tuple[str, ...] = (
    "seq_len",
    "hidden_size",
    "num_layers",
    "conv_filters",
    "kernel_size",
    "best_epoch",
    "n_obs",
    "n_mape_valid",
)


def _sanitize_json_value(obj: Any) -> Any:
    """Recursively convert NumPy/Path/non-finite values for strict RFC 8259 JSON."""
    if obj is None:
        return None
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return [_sanitize_json_value(item) for item in obj.tolist()]
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(item) for item in obj]
    if hasattr(obj, "item") and callable(obj.item):
        return _sanitize_json_value(obj.item())
    if hasattr(obj, "isoformat") and callable(obj.isoformat):
        return obj.isoformat()
    return str(obj)


def _optional_int(value: Any) -> int | None:
    """Parse an optional integer config field cleanly."""
    if value is None:
        return None
    if isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
        return None
    return int(value)


def _optional_float(value: Any) -> float:
    """Parse an optional float config field, returning NaN when absent."""
    if value is None:
        return float("nan")
    return float(value)


def build_comparison_dataframe(
    results: Sequence[ModelEvaluationResult],
) -> pd.DataFrame:
    """Build tidy comparison DataFrame with 7 rows per model (OVERALL_MACRO + 6 targets)."""
    if not results:
        raise ValueError("results must contain at least one ModelEvaluationResult.")

    rows: list[dict[str, Any]] = []
    for res in results:
        model_cfg = res.model_config or {}
        train_cfg = res.train_config or {}
        is_lstm_only = res.model_type == "lstm"

        hidden_size = _optional_int(model_cfg.get("hidden_size"))
        num_layers = _optional_int(model_cfg.get("num_layers"))
        conv_filters = (
            None if is_lstm_only else _optional_int(model_cfg.get("conv_filters"))
        )
        kernel_size = (
            None if is_lstm_only else _optional_int(model_cfg.get("kernel_size"))
        )
        dropout = _optional_float(model_cfg.get("dropout"))
        lr = _optional_float(train_cfg.get("lr"))
        best_epoch = _optional_int(res.best_epoch)
        best_val_loss = _optional_float(res.best_val_loss)
        std_test_mse = float(res.standardized_mse)

        base_meta: dict[str, Any] = {
            "model_key": str(res.model_key),
            "model_name": str(res.model_name),
            "model_type": str(res.model_type),
            "seq_len": int(res.seq_len),
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "conv_filters": conv_filters,
            "kernel_size": kernel_size,
            "dropout": dropout,
            "lr": lr,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "standardized_test_mse": std_test_mse,
        }

        overall = res.overall_metrics
        rows.append(
            {
                **base_meta,
                "target": "OVERALL_MACRO",
                "rmse": _optional_float(overall.get("rmse")),
                "mae": _optional_float(overall.get("mae")),
                "r2": _optional_float(overall.get("r2")),
                "mape_pct": _optional_float(overall.get("mape")),
                "n_obs": int(overall.get("total_observed_entries", 0)),
                "n_mape_valid": int(overall.get("total_mape_valid_entries", 0)),
            }
        )

        for target_col, target_metrics in res.per_pollutant_metrics.items():
            rows.append(
                {
                    **base_meta,
                    "target": str(target_col),
                    "rmse": _optional_float(target_metrics.get("rmse")),
                    "mae": _optional_float(target_metrics.get("mae")),
                    "r2": _optional_float(target_metrics.get("r2")),
                    "mape_pct": _optional_float(target_metrics.get("mape")),
                    "n_obs": int(target_metrics.get("n_obs", 0)),
                    "n_mape_valid": int(target_metrics.get("n_mape_valid", 0)),
                }
            )

    df = pd.DataFrame(rows, columns=list(COMPARISON_COLUMNS))
    for col in _INT64_COMPARISON_COLS:
        df[col] = pd.array(df[col].tolist(), dtype="Int64")
    return df


def export_comparison_csv(
    results: Sequence[ModelEvaluationResult],
    csv_path: str | Path,
) -> Path:
    """Atomically export the tidy model comparison table as UTF-8 CSV."""
    out_path = Path(csv_path)
    df = build_comparison_dataframe(results)
    return _atomic_write(
        out_path,
        lambda tmp: df.to_csv(
            tmp, index=False, encoding="utf-8", float_format="%.6f"
        ),
    )


def _fmt_float(value: Any, precision: int = 4) -> str:
    """Format an optional float for Markdown tables."""
    if value is None:
        return "-"
    val = float(value)
    if not math.isfinite(val):
        return "-"
    return f"{val:.{precision}f}"


def _fmt_lr(value: Any) -> str:
    """Format learning rate compactly for Markdown tables."""
    if value is None:
        return "-"
    val = float(value)
    if not math.isfinite(val):
        return "-"
    return f"{val:.6g}"


def _fmt_arch_summary(res: ModelEvaluationResult) -> str:
    """Format Hidden / Layers / Conv / Kernel architecture summary cell."""
    cfg = res.model_config or {}
    hidden = _optional_int(cfg.get("hidden_size"))
    layers = _optional_int(cfg.get("num_layers"))
    is_lstm_only = res.model_type == "lstm"
    conv = None if is_lstm_only else _optional_int(cfg.get("conv_filters"))
    kernel = None if is_lstm_only else _optional_int(cfg.get("kernel_size"))

    h_str = str(hidden) if hidden is not None else "-"
    l_str = str(layers) if layers is not None else "-"
    c_str = str(conv) if conv is not None else "-"
    k_str = str(kernel) if kernel is not None else "-"
    return f"{h_str} / {l_str} / {c_str} / {k_str}"


def export_comparison_markdown(
    results: Sequence[ModelEvaluationResult],
    md_path: str | Path,
    mape_threshold: float = DEFAULT_MAPE_THRESHOLD,
) -> Path:
    """Atomically export human-readable Markdown model comparison tables and notes."""
    if not results:
        raise ValueError("results must contain at least one ModelEvaluationResult.")
    threshold = _validate_mape_threshold(mape_threshold)
    out_path = Path(md_path)

    lines: list[str] = [
        "# Delhi Air Quality Model Evaluation Report (2025–2026 Test Split)",
        "",
        "## Overall Model Comparison (2025–2026 Test Split, Macro-Averaged)",
        "",
        "| Model | Type | Seq Len | Hidden / Layers / Conv / Kernel | Dropout | LR | "
        "Best Epoch | Val Loss (Std) | Test MSE (Std) | Macro RMSE | Macro MAE | "
        "Macro R² | Macro MAPE (%) | Test Windows |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: | ---: |",
    ]

    for res in results:
        cfg = res.model_config or {}
        tcfg = res.train_config or {}
        overall = res.overall_metrics
        best_ep = str(res.best_epoch) if res.best_epoch is not None else "-"
        lines.append(
            "| "
            + " | ".join(
                [
                    res.model_name,
                    res.model_type,
                    str(res.seq_len),
                    _fmt_arch_summary(res),
                    _fmt_float(cfg.get("dropout"), 2),
                    _fmt_lr(tcfg.get("lr")),
                    best_ep,
                    _fmt_float(res.best_val_loss, 6),
                    _fmt_float(res.standardized_mse, 6),
                    _fmt_float(overall.get("rmse"), 4),
                    _fmt_float(overall.get("mae"), 4),
                    _fmt_float(overall.get("r2"), 4),
                    _fmt_float(overall.get("mape"), 2),
                    f"{res.num_test_windows:,}",
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Per-Pollutant Test Performance (Physical Units)",
            "",
            "| Pollutant | Model | RMSE | MAE | R² | MAPE (%) | Observed N | MAPE Valid N |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    ordered_pollutants: list[str] = []
    seen_pollutants: set[str] = set()
    for res in results:
        for col in res.per_pollutant_metrics:
            if col not in seen_pollutants:
                seen_pollutants.add(col)
                ordered_pollutants.append(col)

    for pollutant in ordered_pollutants:
        for res in results:
            metrics = res.per_pollutant_metrics.get(pollutant)
            if metrics is None:
                continue
            lines.append(
                "| "
                + " | ".join(
                    [
                        pollutant,
                        res.model_name,
                        _fmt_float(metrics.get("rmse"), 4),
                        _fmt_float(metrics.get("mae"), 4),
                        _fmt_float(metrics.get("r2"), 4),
                        _fmt_float(metrics.get("mape"), 2),
                        f"{int(metrics.get('n_obs', 0)):,}",
                        f"{int(metrics.get('n_mape_valid', 0)):,}",
                    ]
                )
                + " |"
            )

    residual_models = [res.model_name for res in results if res.target_mode == "residual"]
    if len(residual_models) == len(results):
        target_mode_note = (
            "All evaluated checkpoints use `target_mode='residual'` "
            "(reconstructing `y_hat_{t+1} = y_t + Δy_hat` in standardized space "
            "prior to `Test MSE (Std)` and `SplitScaler.inverse_transform_targets`)."
        )
    elif residual_models:
        joined_residual = ", ".join(residual_models)
        target_mode_note = (
            f"Residual forecasting (`target_mode='residual'`, reconstructing "
            f"`y_hat_{{t+1}} = y_t + Δy_hat` in standardized space prior to "
            f"`Test MSE (Std)` and `SplitScaler.inverse_transform_targets`) is active "
            f"for: {joined_residual}; remaining checkpoints use `target_mode='absolute'`."
        )
    else:
        target_mode_note = (
            "All evaluated checkpoints use `target_mode='absolute'` (direct `y_{t+1}` "
            "forecasting without residual `y_t` reconstruction)."
        )

    lines.extend(
        [
            "",
            "## Evaluation Methodology & Metric Notes",
            "",
            f"- **Chronological Test Split**: Strict out-of-time evaluation on `{TEST_YEARS[0]}–{TEST_YEARS[-1]}` "
            f"(`>= {TEST_START_TS}`) using train-only (`2010–2022`) `SplitScaler` parameters "
            "(validation split `2023–2024`).",
            "- **Station Isolation & Variable Lookback**: Per-station sliding windows never cross station "
            "or chronological split boundaries, dynamically honoring each checkpoint's `seq_len` "
            "and `min_input_obs_ratio`.",
            "- **Target Reconstruction & Validation Loss**: "
            f"{target_mode_note} `Val Loss (Std)` reports each checkpoint's validation "
            "selection objective (e.g., masked Huber loss `beta=0.5` for v2.0 models, "
            "with reconstructed `best_val_mse` persisted in `evaluation_summary.json`), "
            "whereas `Test MSE (Std)` reports standardized target MSE.",
            "- **Masked Targets & Inverse Scaling**: Standardized MSE and physical-unit `RMSE`, `MAE`, `R²`, "
            "and `MAPE` are accumulated in `float64` strictly over observed ground truths (`mask == 1`). "
            "Unobserved `0.0`-padded targets are masked to `NaN` after `SplitScaler.inverse_transform_targets`.",
            "- **Heterogeneous Units**: `PM2.5`, `PM10`, `NO2`, `SO2`, and `Ozone` are evaluated in `µg/m³`, "
            "while `CO` is evaluated in `mg/m³`. Macro-averaged RMSE and MAE average across these mixed units; "
            "consult the per-pollutant table alongside macro summaries.",
            f"- **Near-Zero MAPE Masking**: `MAPE (%)` excludes near-zero ground truths with "
            f"`|y_true| < {threshold:g}` (in original physical units) to prevent division-by-zero distortion.",
            "",
        ]
    )

    markdown_text = "\n".join(lines)
    return _atomic_write(
        out_path,
        lambda tmp: tmp.write_text(markdown_text, encoding="utf-8"),
    )


def export_evaluation_summary_json(
    results: Sequence[ModelEvaluationResult],
    json_path: str | Path,
    mape_threshold: float = DEFAULT_MAPE_THRESHOLD,
    target_columns: Sequence[str] = TARGET_COLUMNS,
    plot_paths: Mapping[str, Any] | Sequence[Any] | None = None,
) -> Path:
    """Atomically export strictly RFC 8259 compliant evaluation summary JSON."""
    if not results:
        raise ValueError("results must contain at least one ModelEvaluationResult.")
    threshold = _validate_mape_threshold(mape_threshold)
    out_path = Path(json_path)

    payload: dict[str, Any] = {
        "split": {
            "name": "test",
            "years": [int(y) for y in TEST_YEARS],
            "start_ts": TEST_START_TS,
        },
        "metrics_config": {
            "mape_threshold": threshold,
            "mape_unit": "percent",
            "masked_only": True,
        },
        "target_columns": [str(col) for col in target_columns],
        "models": {
            res.model_key: {
                "model_key": res.model_key,
                "model_name": res.model_name,
                "model_type": res.model_type,
                "checkpoint_path": str(res.checkpoint_path),
                "seq_len": int(res.seq_len),
                "min_input_obs_ratio": float(res.min_input_obs_ratio),
                "model_config": dict(res.model_config),
                "train_config": dict(res.train_config),
                "best_epoch": res.best_epoch,
                "best_val_loss": res.best_val_loss,
                "best_val_mse": res.best_val_mse,
                "target_mode": res.target_mode,
                "loss_type": res.loss_type,
                "standardized_test_mse": float(res.standardized_mse),
                "overall_metrics": dict(res.overall_metrics),
                "per_pollutant_metrics": dict(res.per_pollutant_metrics),
                "num_test_windows": int(res.num_test_windows),
                "inference_time_s": float(res.inference_time_s),
                "device": res.device,
                "amp_enabled": bool(res.amp_enabled),
            }
            for res in results
        },
        "plot_paths": plot_paths if plot_paths is not None else {},
    }
    sanitized = _sanitize_json_value(payload)

    def _write_json(tmp: Path) -> None:
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(
                sanitized,
                handle,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )

    return _atomic_write(out_path, _write_json)


_MODEL_STYLE_MAP: dict[str, dict[str, Any]] = {
    "baseline_lstm": {
        "color": "#0072B2",
        "linestyle": "--",
        "marker": "o",
    },
    "baseline_lstm_cnn": {
        "color": "#E69F00",
        "linestyle": "-.",
        "marker": "s",
    },
    "ga_lstm": {
        "color": "#009E73",
        "linestyle": ":",
        "marker": "^",
    },
    "ga_lstm_cnn": {
        "color": "#CC3311",
        "linestyle": "-",
        "marker": "D",
    },
}

_FALLBACK_COLORS: tuple[str, ...] = (
    "#56B4E9",
    "#CC79A7",
    "#332288",
    "#882255",
    "#44AA99",
    "#999933",
)
_FALLBACK_LINESTYLES: tuple[str, ...] = ("-", "--", "-.", ":")
_FALLBACK_MARKERS: tuple[str, ...] = ("o", "s", "^", "D", "v", "P")

_PUBLICATION_RC: dict[str, Any] = {
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "semibold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#D1D5DB",
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
}


def _get_model_style(model_key: str, idx: int) -> dict[str, Any]:
    """Return colorblind-safe color, linestyle, and marker for a model key."""
    if model_key in _MODEL_STYLE_MAP:
        return dict(_MODEL_STYLE_MAP[model_key])
    return {
        "color": _FALLBACK_COLORS[idx % len(_FALLBACK_COLORS)],
        "linestyle": _FALLBACK_LINESTYLES[idx % len(_FALLBACK_LINESTYLES)],
        "marker": _FALLBACK_MARKERS[idx % len(_FALLBACK_MARKERS)],
    }


def _save_figure_atomic(
    fig: plt.Figure,
    output_path: str | Path,
    dpi: int = 180,
) -> Path:
    """Save a matplotlib Figure atomically as PNG and guarantee figure cleanup."""
    out_path = Path(output_path)
    try:
        return _atomic_write(
            out_path,
            lambda tmp: fig.savefig(
                tmp,
                format="png",
                dpi=dpi,
                bbox_inches="tight",
                facecolor="white",
            ),
        )
    finally:
        plt.close(fig)


def _split_target_unit(target_name: str) -> tuple[str, str]:
    """Split 'PM2.5 (µg/m³)' into ('PM2.5', 'µg/m³') for clean axis labels."""
    text = str(target_name).strip()
    if text.endswith(")") and " (" in text:
        name, unit = text.rsplit(" (", 1)
        return name.strip(), unit[:-1].strip()
    return text, ""


def _resolve_target_columns(
    results: Sequence[ModelEvaluationResult],
    target_columns: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """Resolve target column labels matching the evaluated prediction width."""
    n_targets = int(results[0].y_true_phys.shape[1])
    if target_columns is not None:
        cols = tuple(str(c) for c in target_columns)
    elif results[0].per_pollutant_metrics and len(results[0].per_pollutant_metrics) == n_targets:
        cols = tuple(str(c) for c in results[0].per_pollutant_metrics.keys())
    elif len(TARGET_COLUMNS) == n_targets:
        cols = TARGET_COLUMNS
    else:
        cols = tuple(f"Target {i}" for i in range(n_targets))
    if len(cols) != n_targets:
        raise ValueError(
            f"target_columns length ({len(cols)}) must match prediction width ({n_targets})."
        )
    return cols


def _score_contiguous_block(
    block_y_true: np.ndarray,
    block_mask: np.ndarray,
    target_len: int,
) -> tuple[int, float]:
    """Vectorized scoring of all target_len slices inside one aligned station block."""
    n_rows, n_cols = block_mask.shape
    n_win = n_rows - target_len + 1
    if n_win <= 0:
        raise ValueError("Block length must be >= target_len.")

    obs_int = block_mask.astype(np.int64, copy=False)
    obs_pref = np.zeros((n_rows + 1, n_cols), dtype=np.int64)
    np.cumsum(obs_int, axis=0, out=obs_pref[1:])
    win_obs = obs_pref[target_len:] - obs_pref[:-target_len]

    joint_cov = win_obs.sum(axis=1) / float(target_len * n_cols)
    min_col_cov = win_obs.min(axis=1) / float(target_len)

    pm25_mask = block_mask[:, 0] & np.isfinite(block_y_true[:, 0])
    pm25_clean = np.where(pm25_mask, block_y_true[:, 0], 0.0).astype(
        np.float64, copy=False
    )
    cnt_pref = np.zeros(n_rows + 1, dtype=np.int64)
    s1_pref = np.zeros(n_rows + 1, dtype=np.float64)
    s2_pref = np.zeros(n_rows + 1, dtype=np.float64)
    np.cumsum(pm25_mask.astype(np.int64), out=cnt_pref[1:])
    np.cumsum(pm25_clean, out=s1_pref[1:])
    np.cumsum(pm25_clean**2, out=s2_pref[1:])

    cnt = cnt_pref[target_len:] - cnt_pref[:-target_len]
    s1 = s1_pref[target_len:] - s1_pref[:-target_len]
    s2 = s2_pref[target_len:] - s2_pref[:-target_len]
    denom = np.maximum(cnt, 1)
    mean = s1 / denom
    var = np.maximum(0.0, s2 / denom - mean**2)
    pm25_std = np.where(cnt >= 2, np.sqrt(var), 0.0)

    scores = 3.0 * joint_cov + 2.0 * min_col_cov + 0.5 * np.tanh(pm25_std / 40.0)
    best_pos = int(np.argmax(scores))
    return best_pos, float(scores[best_pos])


def select_representative_timeseries_window(
    results: Sequence[ModelEvaluationResult],
    window_hours: int = 168,
    site_id: str | None = None,
) -> dict[str, Any]:
    """Align multi-seq_len predictions by (site_id, target_timestamp) and pick a high-coverage episode."""
    if not results:
        raise ValueError("results must contain at least one ModelEvaluationResult.")
    if isinstance(window_hours, bool) or int(window_hours) < 1:
        raise ValueError(f"window_hours must be an integer >= 1, got {window_hours!r}.")
    win_len = int(window_hours)

    n_targets: int | None = None
    merged: pd.DataFrame | None = None
    site_filter = str(site_id) if site_id is not None else None
    required_cols = ("site_id", "station_name", "target_timestamp")

    for idx, res in enumerate(results):
        yt = np.asarray(res.y_true_phys)
        yp = np.asarray(res.y_pred_phys)
        mk = np.asarray(res.mask)
        meta = res.sample_metadata
        if yt.ndim != 2 or yp.shape != yt.shape or mk.shape != yt.shape:
            raise ValueError(
                f"Result arrays for {res.model_key!r} must have matching 2D shapes; "
                f"got y_true={yt.shape}, y_pred={yp.shape}, mask={mk.shape}."
            )
        if n_targets is None:
            n_targets = yt.shape[1]
        elif yt.shape[1] != n_targets:
            raise ValueError(
                f"Target dimension mismatch for {res.model_key!r}: "
                f"{yt.shape[1]} != {n_targets}."
            )
        if not isinstance(meta, pd.DataFrame) or len(meta) != yt.shape[0]:
            raise ValueError(
                f"sample_metadata for {res.model_key!r} must be a DataFrame of length {yt.shape[0]}."
            )
        missing = [col for col in required_cols if col not in meta.columns]
        if missing:
            raise ValueError(
                f"sample_metadata for {res.model_key!r} is missing columns: {missing}."
            )

        sub = pd.DataFrame(
            {
                "site_id": meta["site_id"].astype(str).to_numpy(),
                "station_name": meta["station_name"].astype(str).to_numpy(),
                "target_timestamp": pd.to_datetime(meta["target_timestamp"]).to_numpy(),
                f"_row_idx_{idx}": np.arange(len(meta), dtype=np.int64),
            }
        )
        if site_filter is not None:
            sub = sub[sub["site_id"] == site_filter]
        sub = sub.drop_duplicates(
            subset=["site_id", "station_name", "target_timestamp"],
            keep="first",
        )
        if merged is None:
            merged = sub
        else:
            merged = merged.merge(
                sub,
                on=["site_id", "station_name", "target_timestamp"],
                how="inner",
                sort=False,
            )

    if merged is None or merged.empty:
        if site_filter is not None:
            raise ValueError(
                f"No aligned evaluation samples found for site_id={site_filter!r}."
            )
        raise ValueError(
            "No common (site_id, station_name, target_timestamp) samples across evaluated models."
        )

    merged = merged.sort_values(
        ["site_id", "target_timestamp"], kind="mergesort"
    ).reset_index(drop=True)

    station_blocks: list[tuple[str, str, pd.DataFrame]] = []
    max_block_len = 0
    for (st_site_id, st_name), grp in merged.groupby(
        ["site_id", "station_name"], sort=False
    ):
        grp_sorted = grp.reset_index(drop=True)
        ts_diff = grp_sorted["target_timestamp"].diff()
        is_break = ts_diff.ne(pd.Timedelta(hours=1)).to_numpy(dtype=bool, copy=True)
        is_break[0] = True
        break_starts = np.flatnonzero(is_break)
        break_ends = np.append(break_starts[1:], len(grp_sorted))
        for start_pos, end_pos in zip(break_starts, break_ends):
            block_df = grp_sorted.iloc[int(start_pos) : int(end_pos)].reset_index(
                drop=True
            )
            station_blocks.append((str(st_site_id), str(st_name), block_df))
            if len(block_df) > max_block_len:
                max_block_len = len(block_df)

    # Fallback when synthetic/sparse timestamps are not 1h-contiguous.
    if max_block_len <= 1 and len(merged) > 1:
        station_blocks = []
        max_block_len = 0
        for (st_site_id, st_name), grp in merged.groupby(
            ["site_id", "station_name"], sort=False
        ):
            grp_sorted = grp.reset_index(drop=True)
            station_blocks.append((str(st_site_id), str(st_name), grp_sorted))
            max_block_len = max(max_block_len, len(grp_sorted))

    target_len = min(win_len, max_block_len)
    ref_res = results[0]

    best_score = -float("inf")
    best_payload: tuple[str, str, pd.DataFrame] | None = None

    for st_site_id, st_name, block_df in station_blocks:
        if len(block_df) < target_len:
            continue
        idx0 = block_df["_row_idx_0"].to_numpy(dtype=np.int64)
        block_mask = _to_bool_mask(ref_res.mask[idx0], expected_ndim=2)
        block_y_true = np.where(
            block_mask,
            np.asarray(ref_res.y_true_phys[idx0], dtype=np.float64),
            np.nan,
        )
        start_pos, score = _score_contiguous_block(
            block_y_true=block_y_true,
            block_mask=block_mask,
            target_len=target_len,
        )
        if score > best_score:
            best_score = score
            best_slice = block_df.iloc[start_pos : start_pos + target_len].reset_index(
                drop=True
            )
            best_payload = (st_site_id, st_name, best_slice)

    if best_payload is None:
        raise RuntimeError("Failed to select a representative aligned time-series window.")

    chosen_site_id, chosen_station_name, chosen_df = best_payload
    chosen_idx0 = chosen_df["_row_idx_0"].to_numpy(dtype=np.int64)
    mask_window = _to_bool_mask(ref_res.mask[chosen_idx0], expected_ndim=2)
    y_true_raw = np.asarray(ref_res.y_true_phys[chosen_idx0], dtype=np.float64)
    y_true_window = np.where(mask_window, y_true_raw, np.nan)

    preds_by_model: dict[str, np.ndarray] = {}
    for idx, res in enumerate(results):
        row_idx = chosen_df[f"_row_idx_{idx}"].to_numpy(dtype=np.int64)
        preds_by_model[res.model_key] = np.asarray(
            res.y_pred_phys[row_idx], dtype=np.float64
        )

    return {
        "timestamps": pd.DatetimeIndex(chosen_df["target_timestamp"]),
        "site_id": chosen_site_id,
        "station_name": chosen_station_name,
        "y_true_window": y_true_window,
        "mask_window": mask_window,
        "preds_by_model": preds_by_model,
    }


def plot_timeseries_overlays(
    results: Sequence[ModelEvaluationResult],
    output_path: str | Path,
    window_hours: int = 168,
    site_id: str | None = None,
    target_columns: Sequence[str] | None = None,
) -> Path:
    """Plot timestamp-aligned multi-model prediction overlays vs ground truth across all targets."""
    if not results:
        raise ValueError("results must contain at least one ModelEvaluationResult.")
    cols = _resolve_target_columns(results, target_columns)
    window = select_representative_timeseries_window(
        results, window_hours=window_hours, site_id=site_id
    )
    timestamps: pd.DatetimeIndex = window["timestamps"]
    x_dates = timestamps.to_pydatetime()
    y_true = window["y_true_window"]
    preds_by_model: dict[str, np.ndarray] = window["preds_by_model"]
    n_targets = len(cols)
    ncols = 2 if n_targets > 1 else 1
    nrows = math.ceil(n_targets / ncols)

    with plt.rc_context(_PUBLICATION_RC):
        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=(15.5, max(4.2, 3.55 * nrows)),
            sharex=True,
            squeeze=False,
        )
        axes_flat = axes.ravel()
        single_point = len(x_dates) <= 2

        legend_handles: list[Any] = []
        legend_labels: list[str] = []

        for col_idx, col_name in enumerate(cols):
            ax = axes_flat[col_idx]
            short_name, unit = _split_target_unit(col_name)
            gt_line = ax.plot(
                x_dates,
                y_true[:, col_idx],
                color="#1F2937",
                linewidth=1.9,
                linestyle="-",
                marker="o" if single_point else None,
                markersize=4.5,
                alpha=0.92,
                label="Observed (Ground Truth)",
                zorder=3,
            )[0]
            if col_idx == 0:
                legend_handles.append(gt_line)
                legend_labels.append("Observed (Ground Truth)")

            for m_idx, res in enumerate(results):
                style = _get_model_style(res.model_key, m_idx)
                pred_line = ax.plot(
                    x_dates,
                    preds_by_model[res.model_key][:, col_idx],
                    color=style["color"],
                    linestyle=style["linestyle"],
                    linewidth=1.45,
                    marker=style["marker"] if single_point else None,
                    markersize=4.0,
                    alpha=0.92,
                    label=res.model_name,
                    zorder=4 + m_idx,
                )[0]
                if col_idx == 0:
                    legend_handles.append(pred_line)
                    legend_labels.append(res.model_name)

            ax.set_title(col_name, pad=6)
            ax.set_ylabel(unit if unit else short_name)
            ax.tick_params(axis="x", labelbottom=True)
            locator = mdates.AutoDateLocator(minticks=4, maxticks=7)
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%H:%M"))

        for unused_idx in range(n_targets, len(axes_flat)):
            axes_flat[unused_idx].set_visible(False)

        start_str = timestamps[0].strftime("%Y-%m-%d %H:%M")
        end_str = timestamps[-1].strftime("%Y-%m-%d %H:%M")
        fig.suptitle(
            "Next-Hour (t+1) Pollutant Forecast Overlays on Test Split (2025–2026)",
            fontsize=13.5,
            fontweight="bold",
            y=0.99,
        )
        fig.text(
            0.5,
            0.953,
            f"Station: {window['station_name']} ({window['site_id']})  |  "
            f"Aligned Window: {start_str} to {end_str} ({len(timestamps)}h)",
            ha="center",
            va="top",
            fontsize=10.5,
            color="#374151",
        )
        fig.legend(
            legend_handles,
            legend_labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.927),
            ncol=min(5, len(legend_labels)),
            fontsize=9.5,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.89))
        return _save_figure_atomic(fig, output_path)


def plot_model_comparison_bars(
    results: Sequence[ModelEvaluationResult],
    output_path: str | Path,
) -> Path:
    """Plot 2x2 macro-averaged RMSE, MAE, R², and MAPE (%) comparison bars."""
    if not results:
        raise ValueError("results must contain at least one ModelEvaluationResult.")

    metric_specs = (
        ("rmse", "Macro-Averaged RMSE", "Lower is better", True, "{:.4f}"),
        ("mae", "Macro-Averaged MAE", "Lower is better", True, "{:.4f}"),
        ("r2", "Macro-Averaged R²", "Higher is better", False, "{:.4f}"),
        ("mape", "Macro-Averaged MAPE (%)", "Lower is better", True, "{:.2f}%"),
    )

    model_labels = [res.model_name.replace(" ", "\n", 1) for res in results]
    bar_colors = [
        _get_model_style(res.model_key, i)["color"] for i, res in enumerate(results)
    ]
    x_pos = np.arange(len(results), dtype=np.float64)

    with plt.rc_context(_PUBLICATION_RC):
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
        axes_flat = axes.ravel()

        for ax, (metric_key, title, cue, lower_better, fmt) in zip(
            axes_flat, metric_specs
        ):
            raw_vals = [
                float(res.overall_metrics.get(metric_key, float("nan")))
                for res in results
            ]
            finite_pairs = [
                (i, v) for i, v in enumerate(raw_vals) if math.isfinite(v)
            ]
            best_idx: int | None = None
            if finite_pairs:
                best_idx = (
                    min(finite_pairs, key=lambda pair: pair[1])[0]
                    if lower_better
                    else max(finite_pairs, key=lambda pair: pair[1])[0]
                )

            heights = [v if math.isfinite(v) else 0.0 for v in raw_vals]
            bars = ax.bar(x_pos, heights, width=0.58, color=bar_colors, alpha=0.88, zorder=3)
            for idx, bar in enumerate(bars):
                if idx == best_idx:
                    bar.set_edgecolor("#111827")
                    bar.set_linewidth(2.0)
                    bar.set_alpha(1.0)
                else:
                    bar.set_edgecolor("#4B5563")
                    bar.set_linewidth(0.6)

            finite_vals = [v for _, v in finite_pairs]
            min_v = min(finite_vals) if finite_vals else 0.0
            max_v = max(finite_vals) if finite_vals else 1.0
            y_lo = min(0.0, min_v * 1.18) if min_v < 0.0 else 0.0
            span = max(max_v - y_lo, 1e-6)
            y_hi = max_v + span * 0.22 if max_v >= 0.0 else max(0.05, max_v + span * 0.22)
            ax.set_ylim(y_lo, y_hi)
            if y_lo < 0.0:
                ax.axhline(0.0, color="#6B7280", linewidth=0.9, zorder=2)

            offset = span * 0.03
            for idx, (bar, val) in enumerate(zip(bars, raw_vals)):
                is_best = idx == best_idx
                if not math.isfinite(val):
                    label_txt = "N/A"
                    y_txt = offset
                    va = "bottom"
                elif val >= 0.0:
                    label_txt = fmt.format(val) + (" ★" if is_best else "")
                    y_txt = val + offset
                    va = "bottom"
                else:
                    label_txt = fmt.format(val) + (" ★" if is_best else "")
                    y_txt = val - offset
                    va = "top"
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    y_txt,
                    label_txt,
                    ha="center",
                    va=va,
                    fontsize=9,
                    fontweight="bold" if is_best else "normal",
                    color="#111827" if is_best else "#374151",
                )

            ax.set_title(f"{title} ({cue})", pad=8)
            ax.set_xticks(x_pos)
            ax.set_xticklabels(model_labels)
            ax.set_ylabel(title.replace("Macro-Averaged ", ""))
            ax.grid(axis="x", visible=False)

        fig.suptitle(
            "Overall Model Comparison on 2025–2026 Test Split (Macro-Averaged Across 6 Pollutants)",
            fontsize=13.5,
            fontweight="bold",
            y=0.985,
        )
        fig.text(
            0.5,
            0.012,
            "Note: Macro RMSE/MAE average across heterogeneous units (µg/m³ for PM2.5, PM10, NO2, SO2, Ozone; mg/m³ for CO). ★ marks best model per metric.",
            ha="center",
            va="bottom",
            fontsize=9,
            color="#4B5563",
        )
        fig.tight_layout(rect=(0.0, 0.035, 1.0, 0.945))
        return _save_figure_atomic(fig, output_path)


def plot_per_pollutant_comparison(
    results: Sequence[ModelEvaluationResult],
    output_path: str | Path,
    target_columns: Sequence[str] | None = None,
) -> Path:
    """Plot per-pollutant grouped RMSE bars with independent unit scales and R² annotations."""
    if not results:
        raise ValueError("results must contain at least one ModelEvaluationResult.")
    cols = _resolve_target_columns(results, target_columns)
    n_targets = len(cols)
    ncols = 3 if n_targets >= 3 else max(1, n_targets)
    nrows = math.ceil(n_targets / ncols)

    x_pos = np.arange(len(results), dtype=np.float64)
    short_models = [res.model_name.replace(" ", "\n", 1) for res in results]
    bar_colors = [
        _get_model_style(res.model_key, i)["color"] for i, res in enumerate(results)
    ]

    with plt.rc_context(_PUBLICATION_RC):
        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=(5.3 * ncols, max(4.6, 4.6 * nrows)),
            squeeze=False,
        )
        axes_flat = axes.ravel()
        legend_handles: list[Any] = []
        legend_labels: list[str] = []

        for col_idx, col_name in enumerate(cols):
            ax = axes_flat[col_idx]
            _, unit = _split_target_unit(col_name)
            rmses: list[float] = []
            r2s: list[float] = []
            for res in results:
                m = res.per_pollutant_metrics.get(col_name, {})
                rmses.append(float(m.get("rmse", float("nan"))))
                r2s.append(float(m.get("r2", float("nan"))))

            finite_rmse = [(i, v) for i, v in enumerate(rmses) if math.isfinite(v)]
            best_idx = (
                min(finite_rmse, key=lambda pair: pair[1])[0] if finite_rmse else None
            )
            heights = [v if math.isfinite(v) else 0.0 for v in rmses]
            bars = ax.bar(x_pos, heights, width=0.60, color=bar_colors, alpha=0.88, zorder=3)

            if col_idx == 0:
                legend_handles = list(bars)
                legend_labels = [res.model_name for res in results]

            for idx, bar in enumerate(bars):
                if idx == best_idx:
                    bar.set_edgecolor("#111827")
                    bar.set_linewidth(2.0)
                    bar.set_alpha(1.0)
                else:
                    bar.set_edgecolor("#4B5563")
                    bar.set_linewidth(0.6)

            max_h = max([v for _, v in finite_rmse], default=1.0)
            max_h = max(max_h, 1e-6)
            ax.set_ylim(0.0, max_h * 1.30)

            for idx, (bar, rmse_val, r2_val) in enumerate(zip(bars, rmses, r2s)):
                is_best = idx == best_idx
                rmse_txt = (
                    (f"{rmse_val:.3f}" if rmse_val < 10.0 else f"{rmse_val:.2f}")
                    if math.isfinite(rmse_val)
                    else "N/A"
                )
                r2_txt = f"R²={r2_val:.3f}" if math.isfinite(r2_val) else "R²=N/A"
                star = " ★" if is_best else ""
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    (rmse_val if math.isfinite(rmse_val) else 0.0) + max_h * 0.025,
                    f"{rmse_txt}{star}\n({r2_txt})",
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                    fontweight="bold" if is_best else "normal",
                    color="#111827" if is_best else "#374151",
                )

            ax.set_title(col_name, pad=8)
            ax.set_ylabel(f"RMSE ({unit})" if unit else "RMSE")
            ax.set_xticks(x_pos)
            ax.set_xticklabels(short_models, fontsize=8.5)
            ax.grid(axis="x", visible=False)

        for unused_idx in range(n_targets, len(axes_flat)):
            axes_flat[unused_idx].set_visible(False)

        fig.suptitle(
            "Per-Pollutant Test Error (RMSE) & Fit (R²) Across Models (2025–2026)",
            fontsize=13.5,
            fontweight="bold",
            y=0.985,
        )
        fig.legend(
            legend_handles,
            legend_labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.945),
            ncol=min(4, len(legend_labels)),
            fontsize=9.5,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.905))
        return _save_figure_atomic(fig, output_path)


def plot_ga_convergence(
    ga_history_csv: str | Path,
    output_path: str | Path,
) -> Path:
    """Plot per-generation GA convergence curves from results/ga_history.csv."""
    csv_path = Path(ga_history_csv)
    if not csv_path.is_file():
        raise FileNotFoundError(f"GA history CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    required_cols = (
        "model_type",
        "generation",
        "val_loss",
        "best_so_far_val_loss",
        "status",
    )
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(
            f"GA history CSV {csv_path} is missing required columns: {missing}."
        )
    if df.empty:
        raise ValueError(f"GA history CSV {csv_path} is empty.")

    df = df.copy()
    df["model_type"] = df["model_type"].astype(str).str.strip().str.lower()
    df["generation"] = pd.to_numeric(df["generation"], errors="coerce")
    df["val_loss"] = pd.to_numeric(df["val_loss"], errors="coerce")
    df["best_so_far_val_loss"] = pd.to_numeric(
        df["best_so_far_val_loss"], errors="coerce"
    )
    df["status_norm"] = df["status"].astype(str).str.strip().str.lower()

    present_types = list(dict.fromkeys(df["model_type"].dropna().tolist()))
    ordered_types = [mt for mt in ("lstm", "lstm_cnn") if mt in present_types]
    ordered_types.extend(mt for mt in present_types if mt not in ordered_types)
    if not ordered_types:
        raise ValueError(f"No model_type entries found in {csv_path}.")

    title_map = {
        "lstm": "GA-LSTM Proxy Convergence",
        "lstm_cnn": "GA-LSTM-CNN Proxy Convergence",
    }
    color_map = {
        "lstm": "#009E73",
        "lstm_cnn": "#CC3311",
    }

    with plt.rc_context(_PUBLICATION_RC):
        fig, axes = plt.subplots(
            1,
            len(ordered_types),
            figsize=(7.2 * len(ordered_types), 5.8),
            squeeze=False,
        )
        axes_row = axes[0]
        legend_handles: list[Any] = []
        legend_labels: list[str] = []

        for ax_idx, mt in enumerate(ordered_types):
            ax = axes_row[ax_idx]
            sub = df[df["model_type"] == mt].dropna(subset=["generation"]).copy()
            sub["generation"] = sub["generation"].astype(int)
            ok_sub = sub[
                (sub["status_norm"] == "ok") & np.isfinite(sub["val_loss"])
            ].copy()

            accent = color_map.get(mt, "#0072B2")
            gens_all = sorted(sub["generation"].unique().tolist())

            if not ok_sub.empty:
                gen_stats = ok_sub.groupby("generation")["val_loss"].agg(
                    gen_best="min",
                    gen_mean="mean",
                    gen_std=lambda s: float(np.std(s.to_numpy(dtype=np.float64), ddof=0)),
                )
                gens_ok = gen_stats.index.to_numpy(dtype=np.int64)
                gen_best = gen_stats["gen_best"].to_numpy(dtype=np.float64)
                gen_mean = gen_stats["gen_mean"].to_numpy(dtype=np.float64)
                gen_std = gen_stats["gen_std"].to_numpy(dtype=np.float64)

                # Prefer logged finite best_so_far_val_loss; fall back to cummin of ok gen_best.
                bsf_series = (
                    sub[np.isfinite(sub["best_so_far_val_loss"])]
                    .groupby("generation")["best_so_far_val_loss"]
                    .min()
                )
                if not bsf_series.empty:
                    bsf_gens = bsf_series.index.to_numpy(dtype=np.int64)
                    bsf_vals = bsf_series.to_numpy(dtype=np.float64)
                else:
                    bsf_gens = gens_ok
                    bsf_vals = np.minimum.accumulate(gen_best)

                lower_env = np.maximum(0.0, gen_mean - gen_std)
                upper_env = gen_mean + gen_std
                h_env = ax.fill_between(
                    gens_ok,
                    lower_env,
                    upper_env,
                    color="#6B7280",
                    alpha=0.16,
                    label="Mean ± 1 SD (status=='ok')",
                    zorder=2,
                )
                h_mean = ax.plot(
                    gens_ok,
                    gen_mean,
                    color="#4B5563",
                    linestyle="--",
                    linewidth=1.5,
                    marker="s",
                    markersize=4.0,
                    label="Per-Gen Mean Val Loss (ok)",
                    zorder=3,
                )[0]
                h_gen_best = ax.plot(
                    gens_ok,
                    gen_best,
                    color="#0072B2",
                    linestyle=":",
                    linewidth=1.7,
                    marker="^",
                    markersize=4.5,
                    label="Per-Gen Best Val Loss (ok)",
                    zorder=4,
                )[0]
                h_bsf = ax.plot(
                    bsf_gens,
                    bsf_vals,
                    color=accent,
                    linestyle="-",
                    linewidth=2.3,
                    marker="o",
                    markersize=5.0,
                    label="Best-So-Far Proxy Val Loss",
                    zorder=5,
                )[0]

                if ax_idx == 0:
                    legend_handles = [h_bsf, h_gen_best, h_mean, h_env]
                    legend_labels = [
                        "Best-So-Far Proxy Val Loss",
                        "Per-Gen Best Val Loss (ok)",
                        "Per-Gen Mean Val Loss (ok)",
                        "Mean ± 1 SD (ok)",
                    ]

                win_row = ok_sub.loc[ok_sub["val_loss"].idxmin()]
                parts = [
                    f"Best Proxy Loss: {float(win_row['val_loss']):.6f}",
                    f"seq_len={int(win_row['seq_len'])}, hidden={int(win_row['hidden_size'])}, layers={int(win_row['num_layers'])}",
                ]
                if (
                    mt != "lstm"
                    and "conv_filters" in win_row
                    and "kernel_size" in win_row
                    and pd.notna(win_row["conv_filters"])
                    and pd.notna(win_row["kernel_size"])
                ):
                    parts.append(
                        f"conv={int(win_row['conv_filters'])}, kernel={int(win_row['kernel_size'])}"
                    )
                if "dropout" in win_row and "lr" in win_row:
                    parts.append(
                        f"dropout={float(win_row['dropout']):g}, lr={float(win_row['lr']):g}"
                    )
                ax.text(
                    0.97,
                    0.96,
                    "\n".join(parts),
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=8.5,
                    bbox={
                        "boxstyle": "round,pad=0.4",
                        "facecolor": "#F9FAFB",
                        "edgecolor": "#D1D5DB",
                        "alpha": 0.94,
                    },
                    zorder=6,
                )

                y_min = min(float(np.min(bsf_vals)), float(np.min(lower_env)))
                y_max = float(np.max(upper_env))
                pad = max((y_max - y_min) * 0.18, 0.01)
                ax.set_ylim(max(0.0, y_min - pad * 0.35), y_max + pad * 1.15)
            else:
                ax.text(
                    0.5,
                    0.5,
                    "No valid status=='ok' rows",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=10,
                    color="#6B7280",
                )

            ax.set_title(title_map.get(mt, f"GA-{mt.upper()} Convergence"), pad=8)
            ax.set_xlabel("Generation")
            ax.set_ylabel("Proxy Validation Loss (Standardized)")
            if gens_all:
                ax.set_xticks(gens_all)

        fig.suptitle(
            "Genetic Algorithm Search Convergence Across Generations (15 × 15 Budget)",
            fontsize=13.5,
            fontweight="bold",
            y=0.99,
        )
        if legend_handles:
            fig.legend(
                legend_handles,
                legend_labels,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.93),
                ncol=min(4, len(legend_labels)),
                fontsize=9.2,
            )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.875))
        return _save_figure_atomic(fig, output_path)


def plot_residual_diagnostics(
    results: Sequence[ModelEvaluationResult],
    output_path: str | Path,
    max_points: int = 4000,
    seed: int = 42,
    target_columns: Sequence[str] | None = None,
) -> Path:
    """Plot 6x2 predicted-vs-actual scatter and residual density distributions per pollutant."""
    if not results:
        raise ValueError("results must contain at least one ModelEvaluationResult.")
    if isinstance(max_points, bool) or int(max_points) < 1:
        raise ValueError(f"max_points must be >= 1, got {max_points!r}.")
    cap = int(max_points)
    cols = _resolve_target_columns(results, target_columns)
    n_targets = len(cols)

    # Identify baseline/first model vs best macro-RMSE model for scatter contrast.
    base_res = next(
        (res for res in results if res.model_key == "baseline_lstm"),
        results[0],
    )
    finite_rmse_models = [
        res
        for res in results
        if math.isfinite(float(res.overall_metrics.get("rmse", float("nan"))))
    ]
    best_res = (
        min(
            finite_rmse_models,
            key=lambda res: float(res.overall_metrics["rmse"]),
        )
        if finite_rmse_models
        else results[-1]
    )
    scatter_models = (
        [base_res]
        if base_res.model_key == best_res.model_key
        else [base_res, best_res]
    )
    style_index_by_key = {res.model_key: idx for idx, res in enumerate(results)}
    rng = np.random.default_rng(int(seed))

    with plt.rc_context(_PUBLICATION_RC):
        fig, axes = plt.subplots(
            n_targets,
            2,
            figsize=(14.0, max(4.0, 3.25 * n_targets)),
            squeeze=False,
        )

        for row_idx, col_name in enumerate(cols):
            ax_scat = axes[row_idx, 0]
            ax_hist = axes[row_idx, 1]
            _, unit = _split_target_unit(col_name)
            unit_suffix = f" ({unit})" if unit else ""

            scatter_all_vals: list[np.ndarray] = []
            inset_lines: list[str] = []
            for s_idx, res in enumerate(scatter_models):
                obs = _to_bool_mask(res.mask[:, row_idx], expected_ndim=1)
                obs_indices = np.flatnonzero(obs)
                if obs_indices.size == 0:
                    continue
                if obs_indices.size > cap:
                    chosen = rng.choice(obs_indices, size=cap, replace=False)
                else:
                    chosen = obs_indices

                yt_sub = np.asarray(
                    res.y_true_phys[chosen, row_idx], dtype=np.float64
                )
                yp_sub = np.asarray(
                    res.y_pred_phys[chosen, row_idx], dtype=np.float64
                )
                scatter_all_vals.extend([yt_sub, yp_sub])

                style = _get_model_style(
                    res.model_key, style_index_by_key[res.model_key]
                )
                tag = (
                    f"{res.model_name} (Best)"
                    if res.model_key == best_res.model_key and len(scatter_models) == 1
                    else res.model_name
                )
                ax_scat.scatter(
                    yt_sub,
                    yp_sub,
                    s=11,
                    alpha=0.28 if len(scatter_models) > 1 else 0.35,
                    color=style["color"],
                    edgecolors="none",
                    rasterized=True,
                    label=tag,
                    zorder=3 + s_idx,
                )
                m = res.per_pollutant_metrics.get(col_name, {})
                r2_v = float(m.get("r2", float("nan")))
                rmse_v = float(m.get("rmse", float("nan")))
                rmse_fmt = f"{rmse_v:.3f}" if math.isfinite(rmse_v) and rmse_v < 10.0 else _fmt_float(rmse_v, 2)
                inset_lines.append(
                    f"{res.model_name}: R²={_fmt_float(r2_v, 3)}, RMSE={rmse_fmt}"
                )

            if scatter_all_vals:
                pooled = np.concatenate(scatter_all_vals)
                pooled = pooled[np.isfinite(pooled)]
                if pooled.size > 0:
                    p05 = float(np.percentile(pooled, 0.5))
                    p995 = float(np.percentile(pooled, 99.5))
                    lo = 0.0 if p05 >= 0.0 else p05
                    hi = p995 * 1.04 if p995 > lo else lo + 1.0
                    ax_scat.plot(
                        [lo, hi],
                        [lo, hi],
                        color="#111827",
                        linestyle="--",
                        linewidth=1.25,
                        label="Ideal (y = x)",
                        zorder=5,
                    )
                    ax_scat.set_xlim(lo, hi)
                    ax_scat.set_ylim(lo, hi)
                ax_scat.legend(loc="lower right", fontsize=8.0, markerscale=1.6)
                if inset_lines:
                    ax_scat.text(
                        0.03,
                        0.96,
                        "\n".join(inset_lines),
                        transform=ax_scat.transAxes,
                        ha="left",
                        va="top",
                        fontsize=8.0,
                        bbox={
                            "boxstyle": "round,pad=0.35",
                            "facecolor": "#F9FAFB",
                            "edgecolor": "#D1D5DB",
                            "alpha": 0.92,
                        },
                        zorder=6,
                    )
            else:
                ax_scat.text(
                    0.5,
                    0.5,
                    "No observed samples",
                    transform=ax_scat.transAxes,
                    ha="center",
                    va="center",
                    color="#6B7280",
                )

            ax_scat.set_title(f"{col_name} — Predicted vs Actual", pad=6)
            ax_scat.set_xlabel(f"Actual{unit_suffix}")
            ax_scat.set_ylabel(f"Predicted{unit_suffix}")

            # Right panel: step density residual histograms across all models.
            residuals_list: list[tuple[ModelEvaluationResult, np.ndarray]] = []
            for res in results:
                obs = _to_bool_mask(res.mask[:, row_idx], expected_ndim=1)
                if not np.any(obs):
                    continue
                resid = (
                    res.y_pred_phys[obs, row_idx].astype(np.float64)
                    - res.y_true_phys[obs, row_idx].astype(np.float64)
                )
                resid = resid[np.isfinite(resid)]
                if resid.size > 0:
                    residuals_list.append((res, resid))

            if residuals_list:
                q_low = min(float(np.percentile(r, 1.0)) for _, r in residuals_list)
                q_high = max(float(np.percentile(r, 99.0)) for _, r in residuals_list)
                if not math.isfinite(q_low) or not math.isfinite(q_high) or q_high <= q_low:
                    center = q_low if math.isfinite(q_low) else 0.0
                    q_low, q_high = center - 1.0, center + 1.0
                for m_idx, (res, resid) in enumerate(residuals_list):
                    style = _get_model_style(
                        res.model_key, style_index_by_key[res.model_key]
                    )
                    mae_v = float(
                        res.per_pollutant_metrics.get(col_name, {}).get(
                            "mae", float("nan")
                        )
                    )
                    mae_fmt = (
                        f"{mae_v:.3f}"
                        if math.isfinite(mae_v) and mae_v < 10.0
                        else _fmt_float(mae_v, 2)
                    )
                    ax_hist.hist(
                        resid,
                        bins=60,
                        range=(q_low, q_high),
                        density=True,
                        histtype="step",
                        linewidth=1.6,
                        linestyle=style["linestyle"],
                        color=style["color"],
                        label=f"{res.model_name} (MAE={mae_fmt})",
                        zorder=3 + m_idx,
                    )
                ax_hist.axvline(
                    0.0,
                    color="#111827",
                    linestyle="--",
                    linewidth=1.15,
                    alpha=0.85,
                    zorder=2,
                )
                ax_hist.set_xlim(q_low, q_high)
                ax_hist.legend(loc="upper right", fontsize=7.8)
            else:
                ax_hist.text(
                    0.5,
                    0.5,
                    "No observed residuals",
                    transform=ax_hist.transAxes,
                    ha="center",
                    va="center",
                    color="#6B7280",
                )

            ax_hist.set_title(
                f"{col_name} — Residual Distribution (Pred − True)", pad=6
            )
            ax_hist.set_xlabel(f"Residual (Predicted − Actual){unit_suffix}")
            ax_hist.set_ylabel("Density")

        fig.suptitle(
            "Test-Split Residual & Scatter Diagnostics Across Pollutants (2025–2026)",
            fontsize=14,
            fontweight="bold",
            y=0.995,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.985))
        return _save_figure_atomic(fig, output_path)


def evaluate_models(
    specs: Sequence[ModelEvalSpec] = DEFAULT_EVAL_SPECS,
    dataset_dir: str | Path = "dataset",
    cache_dir: str | Path = "checkpoints/preprocessing",
    checkpoint_dir: str | Path = "checkpoints",
    output_dir: str | Path = "results",
    eval_batch_size: int = 512,
    num_workers: int = 0,
    eval_start_offset: int | None = None,
    device: str | torch.device | None = None,
    use_amp: bool = True,
    mape_threshold: float = DEFAULT_MAPE_THRESHOLD,
    max_batches: int | None = None,
    model_keys: Sequence[str] | None = None,
    verbose: bool = True,
    generate_plots: bool = True,
    ga_history_csv: str | Path | None = "results/ga_history.csv",
    window_hours: int = 168,
    station_site_id: str | None = None,
    scatter_max_points: int = 4000,
    seed: int = 42,
    checkpoint_overrides: Mapping[str, str | Path] | None = None,
) -> dict[str, Any]:
    """Evaluate all requested checkpoints on 2025-2026 test data and export reports & plots."""
    if not specs:
        raise ValueError("specs must contain at least one ModelEvalSpec.")
    threshold = _validate_mape_threshold(mape_threshold)

    ga_csv_path: Path | None = None
    if generate_plots and ga_history_csv is not None:
        ga_csv_path = Path(ga_history_csv)
        if not ga_csv_path.is_file():
            raise FileNotFoundError(f"GA history CSV not found: {ga_csv_path}")

    if model_keys is not None:
        spec_by_key = {spec.model_key: spec for spec in specs}
        unknown = [key for key in model_keys if key not in spec_by_key]
        if unknown:
            raise ValueError(
                f"Unknown model_keys requested: {unknown}. "
                f"Available: {list(spec_by_key.keys())}."
            )
        selected_specs = [spec_by_key[key] for key in dict.fromkeys(model_keys)]
        if not selected_specs:
            raise ValueError("model_keys must contain at least one model key.")
    else:
        selected_specs = list(specs)

    overrides = {
        str(k): Path(v) for k, v in (checkpoint_overrides or {}).items()
    }
    unknown_overrides = [
        k for k in overrides if k not in {spec.model_key for spec in specs}
    ]
    if unknown_overrides:
        raise ValueError(
            f"Unknown checkpoint_overrides keys: {unknown_overrides}."
        )

    prepared = prepare_or_load_data(dataset_dir=dataset_dir, cache_dir=cache_dir)
    ckpt_root = Path(checkpoint_dir)
    out_root = Path(output_dir)
    test_loader_cache: dict[tuple[Any, ...], DataLoader[Any]] = {}

    results: list[ModelEvaluationResult] = []
    for spec in selected_specs:
        if spec.model_key in overrides:
            ckpt_path = overrides[spec.model_key]
        else:
            candidate = Path(spec.checkpoint_filename)
            ckpt_path = candidate if candidate.is_absolute() else ckpt_root / candidate
        res = evaluate_checkpoint(
            checkpoint_path=ckpt_path,
            prepared=prepared,
            model_key=spec.model_key,
            model_name=spec.model_name,
            eval_batch_size=eval_batch_size,
            num_workers=num_workers,
            eval_start_offset=eval_start_offset,
            device=device,
            use_amp=use_amp,
            mape_threshold=threshold,
            max_batches=max_batches,
            verify_dataset_invariants=True,
            test_loader_cache=test_loader_cache,
        )
        results.append(res)
        if verbose:
            ov = res.overall_metrics
            print(
                f"[eval] {res.model_name} (seq_len={res.seq_len}, mode={res.target_mode}) | "
                f"test_mse={res.standardized_mse:.6f} | "
                f"macro_rmse={ov['rmse']:.4f} | macro_mae={ov['mae']:.4f} | "
                f"macro_r2={ov['r2']:.4f} | macro_mape={ov['mape']:.2f}% | "
                f"windows={res.num_test_windows:,} | time={res.inference_time_s:.2f}s"
            )

    csv_path = export_comparison_csv(results, out_root / "model_comparison.csv")
    md_path = export_comparison_markdown(
        results, out_root / "model_comparison.md", mape_threshold=threshold
    )

    plot_paths: dict[str, str] = {}
    if generate_plots:
        plot_paths["timeseries_predictions"] = str(
            plot_timeseries_overlays(
                results,
                out_root / "timeseries_predictions.png",
                window_hours=window_hours,
                site_id=station_site_id,
                target_columns=prepared.scaler.target_columns,
            )
        )
        plot_paths["model_comparison_metrics"] = str(
            plot_model_comparison_bars(
                results,
                out_root / "model_comparison_metrics.png",
            )
        )
        plot_paths["per_pollutant_comparison"] = str(
            plot_per_pollutant_comparison(
                results,
                out_root / "per_pollutant_comparison.png",
                target_columns=prepared.scaler.target_columns,
            )
        )
        plot_paths["residual_diagnostics"] = str(
            plot_residual_diagnostics(
                results,
                out_root / "residual_diagnostics.png",
                max_points=scatter_max_points,
                seed=seed,
                target_columns=prepared.scaler.target_columns,
            )
        )
        if ga_csv_path is not None:
            plot_paths["ga_convergence"] = str(
                plot_ga_convergence(
                    ga_csv_path,
                    out_root / "ga_convergence.png",
                )
            )

    json_path = export_evaluation_summary_json(
        results,
        out_root / "evaluation_summary.json",
        mape_threshold=threshold,
        target_columns=prepared.scaler.target_columns,
        plot_paths=plot_paths,
    )

    return {
        "results": results,
        "results_by_key": {res.model_key: res for res in results},
        "comparison_df": build_comparison_dataframe(results),
        "csv_path": csv_path,
        "markdown_path": md_path,
        "md_path": md_path,
        "summary_path": json_path,
        "json_path": json_path,
        "plot_paths": plot_paths,
    }


def _print_overall_summary_table(results: Sequence[ModelEvaluationResult]) -> None:
    """Print a concise fixed-width overall evaluation summary table to stdout."""
    header = (
        f"{'Model':<20} {'SeqLen':>6} {'StdMSE':>10} {'RMSE':>10} "
        f"{'MAE':>10} {'R2':>8} {'MAPE(%)':>9} {'Windows':>10}"
    )
    print("")
    print(header)
    print("-" * len(header))
    for res in results:
        ov = res.overall_metrics
        print(
            f"{res.model_name:<20} "
            f"{res.seq_len:>6d} "
            f"{res.standardized_mse:>10.6f} "
            f"{_fmt_float(ov.get('rmse'), 4):>10} "
            f"{_fmt_float(ov.get('mae'), 4):>10} "
            f"{_fmt_float(ov.get('r2'), 4):>8} "
            f"{_fmt_float(ov.get('mape'), 2):>9} "
            f"{res.num_test_windows:>10,}"
        )
    print("")


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate trained air-quality checkpoints on the 2025-2026 test split."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=[spec.model_key for spec in DEFAULT_EVAL_SPECS],
        default=None,
        help="Optional subset of model keys to evaluate (default: all 4 models)",
    )
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default="dataset",
        help="Raw CPCB dataset directory used if cache rebuild is needed",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default="checkpoints/preprocessing",
        help="Directory containing cached splits and scalers.json",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="checkpoints",
        help="Directory containing trained model checkpoints",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Directory where comparison CSV, Markdown, JSON reports, and plots are written",
    )
    parser.add_argument(
        "--ga-history-csv",
        type=str,
        default="results/ga_history.csv",
        help="Path to GA evaluation history CSV for ga_convergence.png (default: results/ga_history.csv)",
    )
    parser.add_argument(
        "--eval-batch-size",
        "--batch-size",
        dest="eval_batch_size",
        type=int,
        default=512,
        help="Evaluation DataLoader batch size (default: 512)",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader worker count (default: 0)",
    )
    parser.add_argument(
        "--eval-start-offset",
        type=int,
        default=None,
        help="Optional shared window start offset across checkpoints",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Target device ('cuda', 'cpu', or 'auto')",
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable CUDA automatic mixed precision during inference",
    )
    parser.add_argument(
        "--mape-threshold",
        type=float,
        default=DEFAULT_MAPE_THRESHOLD,
        help=f"Minimum |y_true| included in MAPE (default: {DEFAULT_MAPE_THRESHOLD})",
    )
    parser.add_argument(
        "--window-hours",
        type=int,
        default=168,
        help="Aligned representative time-series overlay window length in hours (default: 168)",
    )
    parser.add_argument(
        "--station-site-id",
        type=str,
        default=None,
        help="Optional station site_id override (e.g., site_113) for time-series overlay",
    )
    parser.add_argument(
        "--scatter-max-points",
        type=int,
        default=4000,
        help="Maximum subsampled points per pollutant in residual scatter plot (default: 4000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic scatter subsampling (default: 42)",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Optional cap on batches per model for smoke testing",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Skip matplotlib PNG plot generation (exports CSV, Markdown, and JSON only)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress and summary table stdout output",
    )
    parser.add_argument(
        "--baseline-lstm-ckpt",
        type=str,
        default=None,
        help="Optional checkpoint path override for baseline_lstm",
    )
    parser.add_argument(
        "--baseline-lstm-cnn-ckpt",
        type=str,
        default=None,
        help="Optional checkpoint path override for baseline_lstm_cnn",
    )
    parser.add_argument(
        "--ga-lstm-ckpt",
        type=str,
        default=None,
        help="Optional checkpoint path override for ga_lstm",
    )
    parser.add_argument(
        "--ga-lstm-cnn-ckpt",
        type=str,
        default=None,
        help="Optional checkpoint path override for ga_lstm_cnn",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for evaluating trained checkpoints and exporting reports and plots."""
    args = _build_arg_parser().parse_args(argv)
    overrides: dict[str, str] = {}
    if args.baseline_lstm_ckpt is not None:
        overrides["baseline_lstm"] = args.baseline_lstm_ckpt
    if args.baseline_lstm_cnn_ckpt is not None:
        overrides["baseline_lstm_cnn"] = args.baseline_lstm_cnn_ckpt
    if args.ga_lstm_ckpt is not None:
        overrides["ga_lstm"] = args.ga_lstm_ckpt
    if args.ga_lstm_cnn_ckpt is not None:
        overrides["ga_lstm_cnn"] = args.ga_lstm_cnn_ckpt

    verbose = not args.quiet
    out = evaluate_models(
        dataset_dir=args.dataset_dir,
        cache_dir=args.cache_dir,
        checkpoint_dir=args.checkpoint_dir,
        output_dir=args.output_dir,
        eval_batch_size=args.eval_batch_size,
        num_workers=args.num_workers,
        eval_start_offset=args.eval_start_offset,
        device=args.device,
        use_amp=not args.no_amp,
        mape_threshold=args.mape_threshold,
        max_batches=args.max_batches,
        model_keys=args.models,
        verbose=verbose,
        generate_plots=not args.skip_plots,
        ga_history_csv=args.ga_history_csv,
        window_hours=args.window_hours,
        station_site_id=args.station_site_id,
        scatter_max_points=args.scatter_max_points,
        seed=args.seed,
        checkpoint_overrides=overrides or None,
    )
    if verbose:
        _print_overall_summary_table(out["results"])
        print(
            "Exported evaluation reports: "
            f"csv={out['csv_path']} md={out['markdown_path']} "
            f"json={out['summary_path']} plots={len(out['plot_paths'])}"
        )


if __name__ == "__main__":
    main()
