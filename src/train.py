"""CUDA AMP training engine, masked Huber loss, CosineAnnealingLR, and checkpointing."""

from __future__ import annotations

import argparse
import copy
import json
import math
import numbers
import os
import random
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.data import (
    AirQualityWindowDataset,
    create_dataloaders,
    prepare_or_load_data,
    reconstruct_residual_targets,
)
from src.models import (
    build_model,
    load_model_from_config,
    normalize_model_type,
)

BASELINE_DEFAULT_CONFIG: dict[str, Any] = {
    "seq_len": 24,
    "batch_size": 256,
    "val_batch_size": 512,
    "min_input_obs_ratio": 0.25,
    "hidden_size": 128,
    "num_layers": 2,
    "dropout": 0.2,
    "conv_filters": 64,
    "kernel_size": 3,
    "lr": 1e-3,
    "weight_decay": 1e-3,
    "epochs": 20,
    "patience": 5,
    "lr_patience": 2,
    "eta_min": 1e-5,
    "huber_beta": 0.5,
    "target_mode": "residual",
    "min_delta": 1e-5,
    "max_grad_norm": 1.0,
    "use_amp": True,
    "seed": 42,
}

BASELINE_CHECKPOINT_FILENAMES: dict[str, str] = {
    "lstm": "baseline_lstm_best.pt",
    "lstm_cnn": "baseline_lstm_cnn_best.pt",
}


@dataclass
class TrainResult:
    """Summary and restored model produced by :func:`train_model`."""

    model: nn.Module
    history: list[dict[str, Any]]
    best_epoch: int
    best_val_loss: float
    checkpoint_path: Path | None
    stopped_early: bool
    total_time_s: float
    device: str
    amp_enabled: bool
    best_val_mse: float = float("nan")
    target_mode: str = "absolute"


def _validate_huber_beta(beta: Any) -> float:
    if isinstance(beta, bool) or not isinstance(beta, numbers.Real):
        raise ValueError(f"huber_beta must be a finite real > 0, got {beta!r}.")
    beta_f = float(beta)
    if not math.isfinite(beta_f) or beta_f <= 0.0:
        raise ValueError(f"huber_beta must be finite and > 0, got {beta!r}.")
    return beta_f


def _validate_eta_min(eta_min: Any) -> float:
    if isinstance(eta_min, bool) or not isinstance(eta_min, numbers.Real):
        raise ValueError(f"eta_min must be a finite real >= 0, got {eta_min!r}.")
    eta_f = float(eta_min)
    if not math.isfinite(eta_f) or eta_f < 0.0:
        raise ValueError(f"eta_min must be finite and >= 0, got {eta_min!r}.")
    return eta_f


def _validate_target_mode(target_mode: Any) -> str:
    if not isinstance(target_mode, str):
        raise ValueError(
            f"target_mode must be 'absolute' or 'residual', got {target_mode!r}."
        )
    normalized = target_mode.strip().lower()
    if normalized not in {"absolute", "residual"}:
        raise ValueError(
            f"target_mode must be 'absolute' or 'residual', got {target_mode!r}."
        )
    return normalized


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch (CPU and CUDA) random number generators."""
    seed_int = int(seed)
    random.seed(seed_int)
    np.random.seed(seed_int)
    torch.manual_seed(seed_int)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_int)


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    """Resolve target device, defaulting to CUDA when available."""
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if isinstance(device, torch.device):
        return device
    if isinstance(device, str):
        if device.strip().lower() == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)
    raise TypeError(f"Expected str, torch.device, or None, got {type(device).__name__}.")


def masked_mse_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Compute float32 masked MSE over observed entries only.

    Unobserved targets (``mask == 0``) are excluded from both numerator and
    denominator. When ``mask`` is all zeros, returns finite ``0.0``.
    """
    if preds.shape != targets.shape or preds.shape != mask.shape:
        raise ValueError(
            "preds, targets, and mask must have identical shapes; got "
            f"preds={tuple(preds.shape)}, targets={tuple(targets.shape)}, "
            f"mask={tuple(mask.shape)}."
        )
    preds_f = preds.float()
    targets_f = targets.float()
    mask_f = mask.float()
    sq_err = (preds_f - targets_f) ** 2 * mask_f
    return sq_err.sum() / mask_f.sum().clamp_min(1.0)


def masked_huber_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    beta: float = 0.5,
) -> torch.Tensor:
    """Compute float32 masked Huber loss (SmoothL1Loss) over observed entries only.

    Unobserved targets (``mask == 0``) are excluded from both numerator and
    denominator. When ``mask`` is all zeros, returns finite ``0.0``.
    """
    if preds.shape != targets.shape or preds.shape != mask.shape:
        raise ValueError(
            "preds, targets, and mask must have identical shapes; got "
            f"preds={tuple(preds.shape)}, targets={tuple(targets.shape)}, "
            f"mask={tuple(mask.shape)}."
        )
    beta_f = _validate_huber_beta(beta)
    preds_f = preds.float()
    targets_f = targets.float()
    mask_f = mask.float()
    elem_loss = nn.SmoothL1Loss(beta=beta_f, reduction="none")(preds_f, targets_f)
    return (elem_loss * mask_f).sum() / mask_f.sum().clamp_min(1.0)


def _accumulate_masked_sq_error(
    preds: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    sq_err_acc: torch.Tensor,
    mask_sum_acc: torch.Tensor,
) -> None:
    """Accumulate exact float64 squared error and observed mask count."""
    if preds.shape != targets.shape or preds.shape != mask.shape:
        raise ValueError(
            "preds, targets, and mask must have identical shapes; got "
            f"preds={tuple(preds.shape)}, targets={tuple(targets.shape)}, "
            f"mask={tuple(mask.shape)}."
        )
    with torch.no_grad():
        preds_f = preds.detach().float()
        targets_f = targets.float()
        mask_f = mask.float()
        sq_err_acc += ((preds_f - targets_f) ** 2 * mask_f).sum(dtype=torch.float64)
        mask_sum_acc += mask_f.sum(dtype=torch.float64)


def _accumulate_masked_huber_and_sq_error(
    preds: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    huber_acc: torch.Tensor,
    sq_err_acc: torch.Tensor,
    mask_sum_acc: torch.Tensor,
    beta: float = 0.5,
    y_anchor: torch.Tensor | None = None,
) -> None:
    """Accumulate float64 masked Huber sum and reconstructed squared error sum."""
    if preds.shape != targets.shape or preds.shape != mask.shape:
        raise ValueError(
            "preds, targets, and mask must have identical shapes; got "
            f"preds={tuple(preds.shape)}, targets={tuple(targets.shape)}, "
            f"mask={tuple(mask.shape)}."
        )
    if y_anchor is not None and y_anchor.shape != preds.shape:
        raise ValueError(
            "y_anchor shape must match preds/targets/mask; got "
            f"y_anchor={tuple(y_anchor.shape)}, preds={tuple(preds.shape)}."
        )
    beta_f = _validate_huber_beta(beta)
    with torch.no_grad():
        preds_f = preds.detach().float()
        targets_f = targets.float()
        mask_f = mask.float()
        elem_huber = nn.SmoothL1Loss(beta=beta_f, reduction="none")(preds_f, targets_f)
        huber_acc += (elem_huber * mask_f).sum(dtype=torch.float64)

        if y_anchor is not None:
            y_anchor_f = y_anchor.float()
            y_hat = reconstruct_residual_targets(preds_f, y_anchor_f)
            y_true = reconstruct_residual_targets(targets_f, y_anchor_f)
        else:
            y_hat = preds_f
            y_true = targets_f
        sq_err_acc += ((y_hat - y_true) ** 2 * mask_f).sum(dtype=torch.float64)
        mask_sum_acc += mask_f.sum(dtype=torch.float64)


class _WindowBatchCache:
    """Vectorized window gatherer eliminating Python __getitem__ overhead."""

    def __init__(self, dataset: AirQualityWindowDataset) -> None:
        if not dataset.station_X:
            raise ValueError("AirQualityWindowDataset contains zero stations.")

        self.seq_len: int = int(dataset.seq_len)
        self.residual_target: bool = bool(dataset.residual_target)
        self.seq_offsets: torch.Tensor = torch.arange(
            -self.seq_len, 0, dtype=torch.long
        )
        self.flat_X: torch.Tensor = torch.cat(dataset.station_X, dim=0).contiguous()
        self.flat_y: torch.Tensor = torch.cat(dataset.station_y, dim=0).contiguous()
        self.flat_mask: torch.Tensor = torch.cat(
            dataset.station_target_mask, dim=0
        ).contiguous()
        if self.residual_target:
            self.flat_y_anchor: torch.Tensor | None = torch.cat(
                dataset.station_y_anchor, dim=0
            ).contiguous()
        else:
            self.flat_y_anchor = None

        offsets: list[int] = []
        running = 0
        for station_x in dataset.station_X:
            offsets.append(running)
            running += int(station_x.shape[0])
        station_offsets = np.asarray(offsets, dtype=np.int64)

        if len(dataset) > 0:
            if (dataset.sample_target_idx < self.seq_len).any():
                raise ValueError(
                    "sample_target_idx < seq_len detected; window would cross station boundary."
                )
            if self.residual_target and (dataset.sample_target_idx < 1).any():
                raise ValueError(
                    "sample_target_idx < 1 detected; residual anchor y_t = t - 1 is invalid."
                )
            global_t = (
                station_offsets[dataset.sample_station_pos.astype(np.int64)]
                + dataset.sample_target_idx.astype(np.int64)
            )
            self.sample_global_t: torch.Tensor = torch.from_numpy(global_t).to(
                dtype=torch.long
            )
        else:
            self.sample_global_t = torch.empty(0, dtype=torch.long)

    def gather_batch(
        self,
        batch_indices: Sequence[int] | np.ndarray | torch.Tensor,
        device: torch.device,
    ) -> tuple[torch.Tensor, ...]:
        idx_t = torch.as_tensor(batch_indices, dtype=torch.long)
        global_t = self.sample_global_t[idx_t]
        window_idx = global_t[:, None] + self.seq_offsets[None, :]
        xb = self.flat_X[window_idx]
        yb = self.flat_y[global_t]
        mb = self.flat_mask[global_t]
        non_blocking = device.type == "cuda"

        if not self.residual_target:
            if device != xb.device:
                xb = xb.to(device, non_blocking=non_blocking)
                yb = yb.to(device, non_blocking=non_blocking)
                mb = mb.to(device, non_blocking=non_blocking)
            return xb, yb, mb

        assert self.flat_y_anchor is not None
        y_anchor = self.flat_y_anchor[global_t - 1]
        delta_y = (yb - y_anchor) * mb
        if device != xb.device:
            xb = xb.to(device, non_blocking=non_blocking)
            delta_y = delta_y.to(device, non_blocking=non_blocking)
            mb = mb.to(device, non_blocking=non_blocking)
            y_anchor = y_anchor.to(device, non_blocking=non_blocking)
        return xb, delta_y, mb, y_anchor


def _can_use_window_cache(loader: DataLoader[Any]) -> bool:
    return (
        isinstance(loader.dataset, AirQualityWindowDataset)
        and int(getattr(loader, "num_workers", 0)) == 0
        and getattr(loader, "batch_sampler", None) is not None
    )


def _maybe_build_batch_cache(loader: DataLoader[Any]) -> _WindowBatchCache | None:
    if _can_use_window_cache(loader):
        assert isinstance(loader.dataset, AirQualityWindowDataset)
        return _WindowBatchCache(loader.dataset)
    return None


def _iter_batches(
    loader: DataLoader[Any],
    device: torch.device,
    max_batches: int | None = None,
    cache: _WindowBatchCache | None = None,
) -> Iterator[tuple[torch.Tensor, ...]]:
    """Yield 3-tuple ``(xb, yb, mb)`` or 4-tuple ``(xb, delta_y, mb, y_anchor)`` batches."""
    if max_batches is not None and max_batches < 1:
        raise ValueError(f"max_batches must be >= 1 when provided, got {max_batches}.")

    active_cache = cache
    if active_cache is None and _can_use_window_cache(loader):
        assert isinstance(loader.dataset, AirQualityWindowDataset)
        active_cache = _WindowBatchCache(loader.dataset)

    if active_cache is not None and _can_use_window_cache(loader):
        assert loader.batch_sampler is not None
        # Mirror _BaseDataLoaderIter.__init__, which consumes one int64 from
        # loader.generator for _base_seed after iter(batch_sampler) is created.
        sampler_iter = iter(loader.batch_sampler)
        loader_gen = getattr(loader, "generator", None)
        if loader_gen is not None:
            torch.empty((), dtype=torch.int64).random_(generator=loader_gen)
        for batch_idx, batch_indices in enumerate(sampler_iter):
            if max_batches is not None and batch_idx >= max_batches:
                break
            yield active_cache.gather_batch(batch_indices, device)
        return

    non_blocking = device.type == "cuda"
    for batch_idx, batch in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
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
        yield tuple(
            tensor.to(device, non_blocking=non_blocking)
            if tensor.device != device
            else tensor
            for tensor in batch
        )


def _to_cpu_recursive(obj: Any) -> Any:
    """Recursively detach and clone tensors onto CPU for device-agnostic checkpoints."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _to_cpu_recursive(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu_recursive(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu_recursive(v) for v in obj)
    return copy.deepcopy(obj)


def _atomic_write(target_path: Path, writer: Callable[[Path], None]) -> Path:
    """Atomically write a file via a sibling temporary file and os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.name}.",
        suffix=".tmp",
        dir=str(target_path.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        writer(tmp_path)
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target_path


def _atomic_torch_save(payload: Mapping[str, Any], target_path: Path) -> Path:
    """Atomically write a PyTorch checkpoint via sibling temporary file."""
    return _atomic_write(target_path, lambda tmp: torch.save(dict(payload), tmp))


def _atomic_json_dump(payload: Mapping[str, Any], target_path: Path) -> Path:
    """Atomically write a UTF-8 JSON file via sibling temporary file."""

    def _write_json(tmp: Path) -> None:
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(dict(payload), handle, indent=2, ensure_ascii=False)

    return _atomic_write(target_path, _write_json)


def save_checkpoint(
    checkpoint_path: str | Path,
    model: nn.Module,
    train_config: Mapping[str, Any] | None = None,
    optimizer_state_dict: Mapping[str, Any] | None = None,
    history: Sequence[Mapping[str, Any]] | None = None,
    best_epoch: int | None = None,
    best_val_loss: float | None = None,
    feature_names: Sequence[str] | None = None,
    target_columns: Sequence[str] | None = None,
    model_config: Mapping[str, Any] | None = None,
    model_state_dict: Mapping[str, Any] | None = None,
    target_mode: str = "absolute",
    best_val_mse: float | None = None,
    loss_type: str = "huber",
    huber_beta: float | None = None,
) -> Path:
    """Persist model weights, architecture/training configs, and training history."""
    resolved_target_mode = _validate_target_mode(target_mode)
    resolved_huber_beta = (
        _validate_huber_beta(huber_beta) if huber_beta is not None else None
    )
    resolved_best_val_mse = (
        float(best_val_mse) if best_val_mse is not None else None
    )

    if model_config is None:
        if not hasattr(model, "get_config"):
            raise AttributeError(
                f"Model {type(model).__name__} does not implement get_config()."
            )
        resolved_model_config = dict(model.get_config())  # type: ignore[operator]
    else:
        resolved_model_config = dict(model_config)

    raw_state = (
        model_state_dict if model_state_dict is not None else model.state_dict()
    )
    cpu_state_dict = {
        k: v.detach().cpu().clone() for k, v in raw_state.items()
    }
    cpu_optim_state = (
        _to_cpu_recursive(dict(optimizer_state_dict))
        if optimizer_state_dict is not None
        else None
    )

    payload: dict[str, Any] = {
        "model_type": str(
            resolved_model_config.get("model_type", type(model).__name__.lower())
        ),
        "model_name": type(model).__name__,
        "model_config": resolved_model_config,
        "train_config": dict(train_config) if train_config is not None else {},
        "model_state_dict": cpu_state_dict,
        "optimizer_state_dict": cpu_optim_state,
        "history": [dict(entry) for entry in history] if history is not None else [],
        "best_epoch": int(best_epoch) if best_epoch is not None else None,
        "best_val_loss": float(best_val_loss) if best_val_loss is not None else None,
        "best_val_mse": resolved_best_val_mse,
        "target_mode": resolved_target_mode,
        "loss_type": str(loss_type),
        "huber_beta": resolved_huber_beta,
        "feature_names": list(feature_names) if feature_names is not None else None,
        "target_columns": list(target_columns) if target_columns is not None else None,
    }
    return _atomic_torch_save(payload, Path(checkpoint_path))


def load_checkpoint(
    checkpoint_path: str | Path,
    map_location: str | torch.device = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """Load checkpoint and reconstruct model in eval mode on ``map_location``."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")

    target_device = resolve_device(map_location)
    ckpt = torch.load(path, map_location=target_device, weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Expected checkpoint dict in {path}, got {type(ckpt).__name__}.")
    if "model_config" not in ckpt or "model_state_dict" not in ckpt:
        raise KeyError(
            f"Checkpoint {path} missing required 'model_config' or 'model_state_dict'."
        )

    model_config = dict(ckpt["model_config"])
    raw_model_type = model_config.get("model_type")
    is_lstm_cnn = (
        isinstance(raw_model_type, str)
        and normalize_model_type(raw_model_type) == "lstm_cnn"
    )
    if (
        is_lstm_cnn
        and "skip_connection" not in model_config
        and not any(str(k).startswith("skip_proj.") for k in ckpt["model_state_dict"])
    ):
        model_config["skip_connection"] = False

    model = load_model_from_config(model_config)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(target_device)
    model.eval()
    return model, ckpt


def _infer_loader_target_mode(loader: DataLoader[Any]) -> str | None:
    """Infer 'residual' vs 'absolute' from a DataLoader without consuming RNG state."""
    dataset = getattr(loader, "dataset", None)
    if dataset is None:
        return None
    if isinstance(dataset, AirQualityWindowDataset):
        return "residual" if dataset.residual_target else "absolute"
    if isinstance(getattr(dataset, "residual_target", None), bool):
        return "residual" if dataset.residual_target else "absolute"
    if isinstance(dataset, TensorDataset) or hasattr(dataset, "tensors"):
        tensors = getattr(dataset, "tensors", None)
        if isinstance(tensors, (tuple, list)):
            if len(tensors) == 4:
                return "residual"
            if len(tensors) == 3:
                return "absolute"
            raise ValueError(
                f"Expected 3-tuple or 4-tuple dataset tensors, got len={len(tensors)}."
            )
    try:
        n_items = len(dataset)
    except TypeError:
        n_items = 0
    if n_items > 0:
        sample = dataset[0]
        if isinstance(sample, (tuple, list)):
            if len(sample) == 4:
                return "residual"
            if len(sample) == 3:
                return "absolute"
            raise ValueError(
                f"Expected 3-tuple or 4-tuple dataset sample, got len={len(sample)}."
            )
    return None


def _resolve_target_mode(
    train_loader: DataLoader[Any],
    val_loader: DataLoader[Any],
    target_mode: str | None,
) -> str:
    explicit_mode = (
        _validate_target_mode(target_mode) if target_mode is not None else None
    )
    train_mode = _infer_loader_target_mode(train_loader)
    val_mode = _infer_loader_target_mode(val_loader)
    if train_mode is not None and val_mode is not None and train_mode != val_mode:
        raise ValueError(
            "Mismatched target modes between train_loader and val_loader: "
            f"train_loader={train_mode!r}, val_loader={val_mode!r}."
        )
    inferred_mode = train_mode or val_mode
    if explicit_mode is not None:
        if inferred_mode is not None and inferred_mode != explicit_mode:
            raise ValueError(
                f"Explicit target_mode={explicit_mode!r} does not match "
                f"DataLoader mode={inferred_mode!r}."
            )
        return explicit_mode
    return inferred_mode if inferred_mode is not None else "absolute"


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader[Any],
    device: str | torch.device | None = None,
    use_amp: bool = True,
    max_batches: int | None = None,
    cache: _WindowBatchCache | None = None,
    huber_beta: float = 0.5,
    return_metrics: bool = False,
) -> float | dict[str, float]:
    """Compute exact float64 masked Huber loss (and reconstructed MSE) over a DataLoader."""
    beta_f = _validate_huber_beta(huber_beta)
    resolved_device = resolve_device(device)
    amp_enabled = bool(use_amp and resolved_device.type == "cuda")

    model.eval()
    total_huber_err = torch.zeros((), device=resolved_device, dtype=torch.float64)
    total_sq_err = torch.zeros((), device=resolved_device, dtype=torch.float64)
    total_mask_sum = torch.zeros((), device=resolved_device, dtype=torch.float64)
    batch_count = 0
    seen_tuple_len: int | None = None

    for batch in _iter_batches(
        loader,
        resolved_device,
        max_batches=max_batches,
        cache=cache,
    ):
        batch_count += 1
        if seen_tuple_len is None:
            seen_tuple_len = len(batch)
        elif len(batch) != seen_tuple_len:
            raise ValueError(
                f"Inconsistent batch tuple length in DataLoader: {len(batch)} != {seen_tuple_len}."
            )

        if len(batch) == 3:
            xb, targets, mb = batch
            y_anchor = None
        else:
            xb, targets, mb, y_anchor = batch

        with torch.amp.autocast(device_type=resolved_device.type, enabled=amp_enabled):
            preds = model(xb)
        _accumulate_masked_huber_and_sq_error(
            preds,
            targets,
            mb,
            total_huber_err,
            total_sq_err,
            total_mask_sum,
            beta=beta_f,
            y_anchor=y_anchor,
        )

    if batch_count == 0:
        raise ValueError("Evaluation DataLoader yielded 0 batches.")

    huber_val = float(total_huber_err.item())
    sq_err_val = float(total_sq_err.item())
    mask_val = float(total_mask_sum.item())
    if (
        not math.isfinite(huber_val)
        or not math.isfinite(sq_err_val)
        or not math.isfinite(mask_val)
    ):
        raise RuntimeError(
            f"Non-finite evaluation metrics: huber={huber_val}, "
            f"sq_err={sq_err_val}, mask_sum={mask_val}."
        )
    huber_loss = float(huber_val / mask_val) if mask_val > 0.0 else 0.0
    mse = float(sq_err_val / mask_val) if mask_val > 0.0 else 0.0
    if return_metrics:
        return {"loss": huber_loss, "huber_loss": huber_loss, "mse": mse}
    return huber_loss


def train_model(
    model: nn.Module,
    train_loader: DataLoader[Any],
    val_loader: DataLoader[Any],
    epochs: int = 20,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    patience: int = 5,
    lr_patience: int | None = None,
    min_delta: float = 1e-5,
    max_grad_norm: float | None = 1.0,
    use_amp: bool = True,
    device: str | torch.device | None = None,
    checkpoint_path: str | Path | None = None,
    train_config: Mapping[str, Any] | None = None,
    feature_names: Sequence[str] | None = None,
    target_columns: Sequence[str] | None = None,
    max_train_batches: int | None = None,
    max_val_batches: int | None = None,
    seed: int | None = None,
    verbose: bool = True,
    eta_min: float = 1e-5,
    huber_beta: float = 0.5,
    target_mode: str | None = None,
) -> TrainResult:
    """Train a model with CUDA AMP, masked Huber loss, CosineAnnealingLR, and early stopping."""
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}.")
    if isinstance(lr, bool) or not isinstance(lr, numbers.Real) or not math.isfinite(float(lr)) or float(lr) <= 0.0:
        raise ValueError(f"lr must be finite and > 0, got {lr}.")
    if isinstance(weight_decay, bool) or not isinstance(weight_decay, numbers.Real) or not math.isfinite(float(weight_decay)) or float(weight_decay) < 0.0:
        raise ValueError(f"weight_decay must be finite and >= 0, got {weight_decay}.")
    if patience < 1:
        raise ValueError(f"patience must be >= 1, got {patience}.")
    if lr_patience is not None and (
        isinstance(lr_patience, bool) or not isinstance(lr_patience, numbers.Integral) or int(lr_patience) < 1
    ):
        raise ValueError(f"lr_patience must be >= 1 when provided, got {lr_patience}.")
    if min_delta < 0.0:
        raise ValueError(f"min_delta must be >= 0, got {min_delta}.")
    if max_grad_norm is not None and max_grad_norm <= 0.0:
        raise ValueError(f"max_grad_norm must be > 0 when provided, got {max_grad_norm}.")

    eta_min_f = _validate_eta_min(eta_min)
    huber_beta_f = _validate_huber_beta(huber_beta)
    effective_eta_min = min(eta_min_f, float(lr))
    resolved_target_mode = _resolve_target_mode(train_loader, val_loader, target_mode)

    if seed is not None:
        set_seed(seed)

    resolved_device = resolve_device(device)
    amp_enabled = bool(use_amp and resolved_device.type == "cuda")
    model.to(resolved_device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(lr), weight_decay=float(weight_decay)
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(epochs),
        eta_min=effective_eta_min,
    )
    scaler = torch.amp.GradScaler(resolved_device.type, enabled=amp_enabled)

    train_cache = _maybe_build_batch_cache(train_loader)
    val_cache = _maybe_build_batch_cache(val_loader)
    resolved_ckpt_path = Path(checkpoint_path) if checkpoint_path is not None else None

    effective_train_config: dict[str, Any] = {
        "epochs": int(epochs),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "patience": int(patience),
        "lr_patience": int(lr_patience) if lr_patience is not None else None,
        "min_delta": float(min_delta),
        "max_grad_norm": float(max_grad_norm) if max_grad_norm is not None else None,
        "use_amp": bool(use_amp),
        "seed": int(seed) if seed is not None else None,
        "max_train_batches": max_train_batches,
        "max_val_batches": max_val_batches,
        "scheduler": "CosineAnnealingLR",
        "eta_min": float(effective_eta_min),
        "loss_type": "huber",
        "huber_beta": float(huber_beta_f),
        "target_mode": resolved_target_mode,
    }
    if train_config is not None:
        effective_train_config.update(dict(train_config))

    history: list[dict[str, Any]] = []
    best_val_loss = float("inf")
    best_val_mse = float("nan")
    best_epoch = 0
    best_state_dict: dict[str, torch.Tensor] | None = None
    best_optimizer_state: dict[str, Any] | None = None
    epochs_without_improvement = 0
    stopped_early = False

    start_time = time.perf_counter()

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        model.train()

        train_huber_err = torch.zeros((), device=resolved_device, dtype=torch.float64)
        train_sq_err = torch.zeros((), device=resolved_device, dtype=torch.float64)
        train_mask_sum = torch.zeros((), device=resolved_device, dtype=torch.float64)
        train_batches = 0

        for batch in _iter_batches(
            train_loader,
            resolved_device,
            max_batches=max_train_batches,
            cache=train_cache,
        ):
            train_batches += 1
            if len(batch) == 3:
                xb, targets, mb = batch
                y_anchor = None
                batch_mode = "absolute"
            else:
                xb, targets, mb, y_anchor = batch
                batch_mode = "residual"
            if batch_mode != resolved_target_mode:
                raise ValueError(
                    f"Batch target mode {batch_mode!r} does not match resolved "
                    f"target_mode={resolved_target_mode!r}."
                )

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type=resolved_device.type, enabled=amp_enabled
            ):
                preds = model(xb)
                loss = masked_huber_loss(preds, targets, mb, beta=huber_beta_f)

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite training loss encountered at epoch {epoch}, "
                    f"batch {train_batches}."
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()

            _accumulate_masked_huber_and_sq_error(
                preds,
                targets,
                mb,
                train_huber_err,
                train_sq_err,
                train_mask_sum,
                beta=huber_beta_f,
                y_anchor=y_anchor,
            )

        if train_batches == 0:
            raise ValueError("Training DataLoader yielded 0 batches.")

        train_huber_val = float(train_huber_err.item())
        train_sq_val = float(train_sq_err.item())
        train_mask_val = float(train_mask_sum.item())
        if (
            not math.isfinite(train_huber_val)
            or not math.isfinite(train_sq_val)
            or not math.isfinite(train_mask_val)
        ):
            raise RuntimeError(
                f"Non-finite accumulated training loss at epoch {epoch}."
            )
        train_loss = (
            float(train_huber_val / train_mask_val) if train_mask_val > 0.0 else 0.0
        )
        train_mse = (
            float(train_sq_val / train_mask_val) if train_mask_val > 0.0 else 0.0
        )

        raw_val = evaluate_epoch(
            model,
            val_loader,
            device=resolved_device,
            use_amp=use_amp,
            max_batches=max_val_batches,
            cache=val_cache,
            huber_beta=huber_beta_f,
            return_metrics=True,
        )
        if isinstance(raw_val, Mapping):
            val_loss = float(raw_val["loss"])
            val_mse = float(raw_val["mse"])
            if not math.isfinite(val_mse):
                raise RuntimeError(
                    f"Non-finite validation MSE at epoch {epoch}: {val_mse}."
                )
        else:
            val_loss = float(raw_val)
            val_mse = float("nan")

        if not math.isfinite(val_loss):
            raise RuntimeError(f"Non-finite validation loss at epoch {epoch}: {val_loss}.")

        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()

        improved = val_loss < (best_val_loss - min_delta)
        if improved:
            best_val_loss = val_loss
            best_val_mse = val_mse
            best_epoch = epoch
            best_state_dict = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            best_optimizer_state = _to_cpu_recursive(optimizer.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        epoch_time_s = time.perf_counter() - epoch_start
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_mse": train_mse,
                "val_mse": val_mse,
                "lr": current_lr,
                "improved": improved,
                "epoch_time_s": round(epoch_time_s, 4),
            }
        )

        if improved and resolved_ckpt_path is not None:
            save_checkpoint(
                resolved_ckpt_path,
                model,
                train_config=effective_train_config,
                optimizer_state_dict=best_optimizer_state,
                history=history,
                best_epoch=best_epoch,
                best_val_loss=best_val_loss,
                feature_names=feature_names,
                target_columns=target_columns,
                model_state_dict=best_state_dict,
                target_mode=resolved_target_mode,
                best_val_mse=best_val_mse if math.isfinite(best_val_mse) else None,
                loss_type="huber",
                huber_beta=huber_beta_f,
            )

        if verbose:
            marker = "*" if improved else " "
            print(
                f"[{type(model).__name__}] epoch {epoch:02d}/{epochs:02d} {marker} "
                f"train_loss={train_loss:.6f} val_loss={val_loss:.6f} "
                f"train_mse={train_mse:.6f} val_mse={val_mse:.6f} "
                f"lr={current_lr:.2e} ({epoch_time_s:.2f}s)"
            )

        if epochs_without_improvement >= patience:
            stopped_early = True
            break

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
    model.to(resolved_device)
    model.eval()

    if resolved_ckpt_path is not None:
        save_checkpoint(
            resolved_ckpt_path,
            model,
            train_config=effective_train_config,
            optimizer_state_dict=best_optimizer_state,
            history=history,
            best_epoch=best_epoch,
            best_val_loss=best_val_loss,
            feature_names=feature_names,
            target_columns=target_columns,
            model_state_dict=best_state_dict,
            target_mode=resolved_target_mode,
            best_val_mse=best_val_mse if math.isfinite(best_val_mse) else None,
            loss_type="huber",
            huber_beta=huber_beta_f,
        )

    total_time_s = time.perf_counter() - start_time
    return TrainResult(
        model=model,
        history=history,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        checkpoint_path=resolved_ckpt_path,
        stopped_early=stopped_early,
        total_time_s=round(total_time_s, 4),
        device=str(resolved_device),
        amp_enabled=amp_enabled,
        best_val_mse=best_val_mse,
        target_mode=resolved_target_mode,
    )


def _normalize_unique_models(models: Sequence[str]) -> list[str]:
    """Normalize model aliases and preserve insertion order without duplicates."""
    if not models:
        raise ValueError("models must contain at least one model name.")
    seen: set[str] = set()
    ordered: list[str] = []
    for raw_name in models:
        canonical = normalize_model_type(raw_name)
        if canonical not in seen:
            seen.add(canonical)
            ordered.append(canonical)
    return ordered


def train_baselines(
    models: Sequence[str] = ("lstm", "lstm_cnn"),
    dataset_dir: str | Path = "dataset",
    cache_dir: str | Path = "checkpoints/preprocessing",
    checkpoint_dir: str | Path = "checkpoints",
    summary_filename: str = "baseline_training_summary.json",
    seq_len: int = BASELINE_DEFAULT_CONFIG["seq_len"],
    batch_size: int = BASELINE_DEFAULT_CONFIG["batch_size"],
    val_batch_size: int = BASELINE_DEFAULT_CONFIG["val_batch_size"],
    min_input_obs_ratio: float = BASELINE_DEFAULT_CONFIG["min_input_obs_ratio"],
    num_workers: int = 0,
    hidden_size: int = BASELINE_DEFAULT_CONFIG["hidden_size"],
    num_layers: int = BASELINE_DEFAULT_CONFIG["num_layers"],
    dropout: float = BASELINE_DEFAULT_CONFIG["dropout"],
    conv_filters: int = BASELINE_DEFAULT_CONFIG["conv_filters"],
    kernel_size: int = BASELINE_DEFAULT_CONFIG["kernel_size"],
    lr: float = BASELINE_DEFAULT_CONFIG["lr"],
    weight_decay: float = BASELINE_DEFAULT_CONFIG["weight_decay"],
    epochs: int = BASELINE_DEFAULT_CONFIG["epochs"],
    patience: int = BASELINE_DEFAULT_CONFIG["patience"],
    lr_patience: int | None = None,
    min_delta: float = BASELINE_DEFAULT_CONFIG["min_delta"],
    max_grad_norm: float | None = BASELINE_DEFAULT_CONFIG["max_grad_norm"],
    use_amp: bool = BASELINE_DEFAULT_CONFIG["use_amp"],
    device: str | torch.device | None = None,
    seed: int = BASELINE_DEFAULT_CONFIG["seed"],
    max_train_batches: int | None = None,
    max_val_batches: int | None = None,
    verbose: bool = True,
    eta_min: float = BASELINE_DEFAULT_CONFIG["eta_min"],
    huber_beta: float = BASELINE_DEFAULT_CONFIG["huber_beta"],
    residual_target: bool = True,
) -> dict[str, TrainResult]:
    """Train requested baseline models on cached CPCB splits and save checkpoints."""
    if not isinstance(residual_target, bool):
        raise ValueError(
            f"residual_target must be a bool, got {residual_target!r}."
        )
    eta_min_f = _validate_eta_min(eta_min)
    huber_beta_f = _validate_huber_beta(huber_beta)
    effective_eta_min = min(eta_min_f, float(lr))
    target_mode = "residual" if residual_target else "absolute"

    canonical_models = _normalize_unique_models(models)
    prepared = prepare_or_load_data(dataset_dir=dataset_dir, cache_dir=cache_dir)
    input_dim = len(prepared.feature_names)
    output_dim = len(prepared.scaler.target_columns)

    loaders = create_dataloaders(
        prepared,
        seq_len=seq_len,
        batch_size=batch_size,
        val_batch_size=val_batch_size,
        min_input_obs_ratio=min_input_obs_ratio,
        num_workers=num_workers,
        seed=seed,
        residual_target=residual_target,
    )

    train_config: dict[str, Any] = {
        "seq_len": int(seq_len),
        "batch_size": int(batch_size),
        "val_batch_size": int(val_batch_size),
        "min_input_obs_ratio": float(min_input_obs_ratio),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "epochs": int(epochs),
        "patience": int(patience),
        "lr_patience": int(lr_patience) if lr_patience is not None else None,
        "min_delta": float(min_delta),
        "max_grad_norm": float(max_grad_norm) if max_grad_norm is not None else None,
        "use_amp": bool(use_amp),
        "seed": int(seed),
        "max_train_batches": max_train_batches,
        "max_val_batches": max_val_batches,
        "scheduler": "CosineAnnealingLR",
        "eta_min": float(effective_eta_min),
        "loss_type": "huber",
        "huber_beta": float(huber_beta_f),
        "target_mode": target_mode,
    }

    ckpt_root = Path(checkpoint_dir)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    results: dict[str, TrainResult] = {}

    for model_key in canonical_models:
        set_seed(seed)
        model_kwargs: dict[str, Any] = {
            "input_dim": input_dim,
            "output_dim": output_dim,
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "dropout": dropout,
        }
        if model_key == "lstm_cnn":
            model_kwargs["conv_filters"] = conv_filters
            model_kwargs["kernel_size"] = kernel_size

        model = build_model(model_key, **model_kwargs)
        ckpt_path = ckpt_root / BASELINE_CHECKPOINT_FILENAMES[model_key]
        res = train_model(
            model,
            loaders["train"],
            loaders["val"],
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            patience=patience,
            lr_patience=lr_patience,
            min_delta=min_delta,
            max_grad_norm=max_grad_norm,
            use_amp=use_amp,
            device=device,
            checkpoint_path=ckpt_path,
            train_config=train_config,
            feature_names=prepared.feature_names,
            target_columns=prepared.scaler.target_columns,
            max_train_batches=max_train_batches,
            max_val_batches=max_val_batches,
            seed=seed,
            verbose=verbose,
            eta_min=eta_min_f,
            huber_beta=huber_beta_f,
            target_mode=target_mode,
        )
        results[model_key] = res

    summary: dict[str, Any] = {
        "seq_len": int(seq_len),
        "input_dim": int(input_dim),
        "output_dim": int(output_dim),
        "target_mode": target_mode,
        "loss_type": "huber",
        "huber_beta": float(huber_beta_f),
        "scheduler": "CosineAnnealingLR",
        "eta_min": float(effective_eta_min),
        "models": {
            model_key: {
                "checkpoint_path": str(res.checkpoint_path),
                "best_epoch": int(res.best_epoch),
                "best_val_loss": float(res.best_val_loss),
                "best_val_mse": (
                    float(res.best_val_mse) if math.isfinite(res.best_val_mse) else None
                ),
                "target_mode": str(res.target_mode),
                "stopped_early": bool(res.stopped_early),
                "total_time_s": float(res.total_time_s),
                "device": str(res.device),
                "amp_enabled": bool(res.amp_enabled),
                "model_config": res.model.get_config(),  # type: ignore[operator]
                "train_config": dict(train_config),
                "history": list(res.history),
            }
            for model_key, res in results.items()
        },
    }
    _atomic_json_dump(summary, ckpt_root / summary_filename)
    return results


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train BaselineLSTM and/or LSTMCNNHybrid with CUDA AMP."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["lstm", "lstm_cnn"],
        default=["lstm", "lstm_cnn"],
        help="Baseline model(s) to train (default: lstm lstm_cnn)",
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
        help="Preprocessing cache directory (default: checkpoints/preprocessing)",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="checkpoints",
        help="Directory for model checkpoints and training summary",
    )
    parser.add_argument(
        "--summary-filename",
        type=str,
        default="baseline_training_summary.json",
        help="Summary JSON filename under checkpoint-dir",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=BASELINE_DEFAULT_CONFIG["seq_len"],
        help=f"Lookback window length (default: {BASELINE_DEFAULT_CONFIG['seq_len']})",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BASELINE_DEFAULT_CONFIG["batch_size"],
        help=f"Training batch size (default: {BASELINE_DEFAULT_CONFIG['batch_size']})",
    )
    parser.add_argument(
        "--val-batch-size",
        type=int,
        default=BASELINE_DEFAULT_CONFIG["val_batch_size"],
        help=f"Validation batch size (default: {BASELINE_DEFAULT_CONFIG['val_batch_size']})",
    )
    parser.add_argument(
        "--min-input-obs-ratio",
        type=float,
        default=BASELINE_DEFAULT_CONFIG["min_input_obs_ratio"],
        help="Minimum observed fraction in lookback window",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="PyTorch DataLoader worker count (default: 0)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=BASELINE_DEFAULT_CONFIG["epochs"],
        help=f"Maximum training epochs (default: {BASELINE_DEFAULT_CONFIG['epochs']})",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=BASELINE_DEFAULT_CONFIG["lr"],
        help=f"AdamW learning rate (default: {BASELINE_DEFAULT_CONFIG['lr']})",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=BASELINE_DEFAULT_CONFIG["weight_decay"],
        help=f"AdamW weight decay (default: {BASELINE_DEFAULT_CONFIG['weight_decay']})",
    )
    parser.add_argument(
        "--eta-min",
        type=float,
        default=BASELINE_DEFAULT_CONFIG["eta_min"],
        help=f"CosineAnnealingLR minimum learning rate (default: {BASELINE_DEFAULT_CONFIG['eta_min']})",
    )
    parser.add_argument(
        "--huber-beta",
        type=float,
        default=BASELINE_DEFAULT_CONFIG["huber_beta"],
        help=f"SmoothL1Loss (Huber) beta threshold (default: {BASELINE_DEFAULT_CONFIG['huber_beta']})",
    )
    parser.add_argument(
        "--target-mode",
        type=str,
        choices=["residual", "absolute"],
        default=BASELINE_DEFAULT_CONFIG["target_mode"],
        help=f"Target formulation: residual or absolute (default: {BASELINE_DEFAULT_CONFIG['target_mode']})",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=BASELINE_DEFAULT_CONFIG["patience"],
        help=f"Early stopping patience (default: {BASELINE_DEFAULT_CONFIG['patience']})",
    )
    parser.add_argument(
        "--lr-patience",
        type=int,
        default=None,
        help="Deprecated compatibility option (unused with CosineAnnealingLR)",
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        default=BASELINE_DEFAULT_CONFIG["min_delta"],
        help="Minimum validation loss improvement for early stopping",
    )
    parser.add_argument(
        "--hidden-size",
        type=int,
        default=BASELINE_DEFAULT_CONFIG["hidden_size"],
        help=f"LSTM hidden size (default: {BASELINE_DEFAULT_CONFIG['hidden_size']})",
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        default=BASELINE_DEFAULT_CONFIG["num_layers"],
        help=f"LSTM layer count (default: {BASELINE_DEFAULT_CONFIG['num_layers']})",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=BASELINE_DEFAULT_CONFIG["dropout"],
        help=f"Dropout rate (default: {BASELINE_DEFAULT_CONFIG['dropout']})",
    )
    parser.add_argument(
        "--conv-filters",
        type=int,
        default=BASELINE_DEFAULT_CONFIG["conv_filters"],
        help=f"LSTM-CNN Conv1D filter count (default: {BASELINE_DEFAULT_CONFIG['conv_filters']})",
    )
    parser.add_argument(
        "--kernel-size",
        type=int,
        default=BASELINE_DEFAULT_CONFIG["kernel_size"],
        help=f"LSTM-CNN Conv1D kernel size (default: {BASELINE_DEFAULT_CONFIG['kernel_size']})",
    )
    parser.add_argument(
        "--max-grad-norm",
        type=float,
        default=BASELINE_DEFAULT_CONFIG["max_grad_norm"],
        help=f"Gradient clipping max norm (default: {BASELINE_DEFAULT_CONFIG['max_grad_norm']})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=BASELINE_DEFAULT_CONFIG["seed"],
        help=f"Random seed (default: {BASELINE_DEFAULT_CONFIG['seed']})",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device override (e.g., 'cuda', 'cpu'; default auto)",
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable CUDA automatic mixed precision",
    )
    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=None,
        help="Optional cap on training batches per epoch (smoke testing)",
    )
    parser.add_argument(
        "--max-val-batches",
        type=int,
        default=None,
        help="Optional cap on validation batches per epoch (smoke testing)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-epoch progress logging",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for baseline model training."""
    args = _build_arg_parser().parse_args(argv)
    results = train_baselines(
        models=args.models,
        dataset_dir=args.dataset_dir,
        cache_dir=args.cache_dir,
        checkpoint_dir=args.checkpoint_dir,
        summary_filename=args.summary_filename,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        val_batch_size=args.val_batch_size,
        min_input_obs_ratio=args.min_input_obs_ratio,
        num_workers=args.num_workers,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        conv_filters=args.conv_filters,
        kernel_size=args.kernel_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        patience=args.patience,
        lr_patience=args.lr_patience,
        min_delta=args.min_delta,
        max_grad_norm=args.max_grad_norm,
        use_amp=not args.no_amp,
        device=args.device,
        seed=args.seed,
        max_train_batches=args.max_train_batches,
        max_val_batches=args.max_val_batches,
        verbose=not args.quiet,
        eta_min=args.eta_min,
        huber_beta=args.huber_beta,
        residual_target=(args.target_mode == "residual"),
    )
    if not args.quiet:
        for model_key, res in results.items():
            print(
                f"Saved {model_key}: best_epoch={res.best_epoch} "
                f"best_val_loss={res.best_val_loss:.6f} "
                f"best_val_mse={res.best_val_mse:.6f} "
                f"target_mode={res.target_mode} "
                f"checkpoint={res.checkpoint_path}"
            )


if __name__ == "__main__":
    main()
