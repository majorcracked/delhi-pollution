"""GPU-resident flat tensor cache and deterministic CUDA AMP proxy evaluator."""

from __future__ import annotations

import gc
import math
import numbers
import time
import traceback
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from src.data import AirQualityWindowDataset, PreparedData, StationSplitArrays
from src.ga.search_space import Chromosome
from src.models import build_model
from src.train import (
    _validate_target_mode,
    masked_huber_loss,
    resolve_device,
    set_seed,
)


def _coerce_int(name: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}.")
    int_val = int(value)
    if int_val < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}.")
    return int_val


def _coerce_real(
    name: str,
    value: Any,
    minimum: float,
    maximum: float | None = None,
    strict_min: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite real number, got {value!r}.")
    float_val = float(value)
    if not math.isfinite(float_val):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    if strict_min:
        if float_val <= minimum:
            raise ValueError(f"{name} must be > {minimum}, got {value!r}.")
    else:
        if float_val < minimum:
            raise ValueError(f"{name} must be >= {minimum}, got {value!r}.")
    if maximum is not None and float_val > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value!r}.")
    return float_val


@dataclass(frozen=True)
class ProxyConfig:
    """Empirically benchmarked fast proxy training & validation configuration."""

    epochs: int = 6
    batch_size: int = 512
    val_batch_size: int = 1024
    train_steps_per_epoch: int | None = 80
    val_stride: int = 6
    val_eval_start_offset: int | None = 48
    min_input_obs_ratio: float = 0.25
    weight_decay: float = 1e-3
    lr_patience: int = 1
    max_grad_norm: float | None = 1.0
    use_amp: bool = True
    seed: int = 42
    penalty_val_loss: float = 1e9
    eta_min: float = 1e-5
    huber_beta: float = 0.5
    target_mode: str = "residual"

    def __post_init__(self) -> None:
        epochs_i = _coerce_int("epochs", self.epochs, 1)
        batch_size_i = _coerce_int("batch_size", self.batch_size, 1)
        val_batch_size_i = _coerce_int("val_batch_size", self.val_batch_size, 1)
        val_stride_i = _coerce_int("val_stride", self.val_stride, 1)
        lr_patience_i = _coerce_int("lr_patience", self.lr_patience, 1)
        seed_i = (
            int(self.seed)
            if (not isinstance(self.seed, bool) and isinstance(self.seed, numbers.Integral))
            else None
        )
        if seed_i is None:
            raise ValueError(f"seed must be an integer, got {self.seed!r}.")

        steps_i = (
            _coerce_int("train_steps_per_epoch", self.train_steps_per_epoch, 1)
            if self.train_steps_per_epoch is not None
            else None
        )
        offset_i = (
            _coerce_int("val_eval_start_offset", self.val_eval_start_offset, 0)
            if self.val_eval_start_offset is not None
            else None
        )
        obs_ratio_f = _coerce_real(
            "min_input_obs_ratio", self.min_input_obs_ratio, 0.0, 1.0
        )
        weight_decay_f = _coerce_real("weight_decay", self.weight_decay, 0.0)
        grad_norm_f = (
            _coerce_real("max_grad_norm", self.max_grad_norm, 0.0, strict_min=True)
            if self.max_grad_norm is not None
            else None
        )
        penalty_f = _coerce_real(
            "penalty_val_loss", self.penalty_val_loss, 0.0, strict_min=True
        )
        eta_min_f = _coerce_real("eta_min", self.eta_min, 0.0)
        huber_beta_f = _coerce_real("huber_beta", self.huber_beta, 0.0, strict_min=True)
        target_mode_s = _validate_target_mode(self.target_mode)

        object.__setattr__(self, "epochs", epochs_i)
        object.__setattr__(self, "batch_size", batch_size_i)
        object.__setattr__(self, "val_batch_size", val_batch_size_i)
        object.__setattr__(self, "train_steps_per_epoch", steps_i)
        object.__setattr__(self, "val_stride", val_stride_i)
        object.__setattr__(self, "val_eval_start_offset", offset_i)
        object.__setattr__(self, "min_input_obs_ratio", obs_ratio_f)
        object.__setattr__(self, "weight_decay", weight_decay_f)
        object.__setattr__(self, "lr_patience", lr_patience_i)
        object.__setattr__(self, "max_grad_norm", grad_norm_f)
        object.__setattr__(self, "use_amp", bool(self.use_amp))
        object.__setattr__(self, "seed", seed_i)
        object.__setattr__(self, "penalty_val_loss", penalty_f)
        object.__setattr__(self, "eta_min", eta_min_f)
        object.__setattr__(self, "huber_beta", huber_beta_f)
        object.__setattr__(self, "target_mode", target_mode_s)


@dataclass(frozen=True)
class ProxyEvalResult:
    """Outcome of a single proxy chromosome evaluation."""

    val_loss: float
    best_epoch: int
    eval_time_s: float
    status: str
    error: str | None = None


class GPUSplitCache:
    """Once-per-run device-resident flat train/val tensor cache with seq_len index memoization."""

    _CACHED_SPLITS: tuple[str, str] = ("train", "val")

    def __init__(
        self,
        prepared: PreparedData,
        device: str | torch.device | None = None,
        min_input_obs_ratio: float = 0.25,
        val_eval_start_offset: int | None = 48,
        residual_target: bool = False,
    ) -> None:
        if not isinstance(prepared, PreparedData):
            raise TypeError(f"Expected PreparedData, got {type(prepared).__name__}.")
        if not isinstance(residual_target, bool):
            raise ValueError(f"residual_target must be a bool, got {residual_target!r}.")
        self.min_input_obs_ratio: float = _coerce_real(
            "min_input_obs_ratio", min_input_obs_ratio, 0.0, 1.0
        )
        self.val_eval_start_offset: int | None = (
            _coerce_int("val_eval_start_offset", val_eval_start_offset, 0)
            if val_eval_start_offset is not None
            else None
        )
        self.residual_target: bool = residual_target

        self.prepared: PreparedData = prepared
        self.device: torch.device = resolve_device(device)
        self.input_dim: int = len(prepared.feature_names)
        self.output_dim: int = len(prepared.scaler.target_columns)
        if self.input_dim < 1 or self.output_dim < 1:
            raise ValueError(
                f"PreparedData must have positive feature/target dims, got ({self.input_dim}, {self.output_dim})."
            )

        self._flat_X: dict[str, torch.Tensor] = {}
        self._flat_y: dict[str, torch.Tensor] = {}
        self._flat_mask: dict[str, torch.Tensor] = {}
        self._flat_y_anchor: dict[str, torch.Tensor] = {}
        self._station_offsets: dict[str, np.ndarray] = {}
        self._index_cache: dict[tuple[str, int], torch.Tensor] = {}
        self._seq_offsets_cache: dict[int, torch.Tensor] = {}
        self._released: bool = False

        for split_name in self._CACHED_SPLITS:
            if split_name not in prepared.splits or not prepared.splits[split_name]:
                raise ValueError(f"PreparedData missing or empty required split {split_name!r}.")
            self._upload_split(split_name, prepared.splits[split_name])

    def _upload_split(
        self,
        split_name: str,
        stations: list[StationSplitArrays],
    ) -> None:
        x_chunks: list[torch.Tensor] = []
        y_chunks: list[torch.Tensor] = []
        mask_chunks: list[torch.Tensor] = []
        y_anchor_chunks: list[torch.Tensor] = []
        offsets: list[int] = []
        running = 0

        for station in stations:
            x_np = np.ascontiguousarray(station.X, dtype=np.float32)
            y_np = np.ascontiguousarray(station.y, dtype=np.float32)
            mask_np = np.ascontiguousarray(station.target_mask, dtype=np.float32)

            if x_np.ndim != 2 or x_np.shape[1] != self.input_dim:
                raise ValueError(
                    f"Station {station.site_id} X shape {x_np.shape} incompatible with input_dim={self.input_dim}."
                )
            if y_np.ndim != 2 or y_np.shape != (x_np.shape[0], self.output_dim):
                raise ValueError(
                    f"Station {station.site_id} y shape {y_np.shape} incompatible with expected ({x_np.shape[0]}, {self.output_dim})."
                )
            if mask_np.shape != y_np.shape:
                raise ValueError(
                    f"Station {station.site_id} target_mask shape {mask_np.shape} must match y {y_np.shape}."
                )
            if not np.isfinite(x_np).all() or not np.isfinite(y_np).all():
                raise ValueError(f"Station {station.site_id} contains non-finite X or y values.")

            if station.y_anchor is not None:
                y_anchor_np = np.ascontiguousarray(station.y_anchor, dtype=np.float32)
                if y_anchor_np.shape != y_np.shape:
                    raise ValueError(
                        f"Station {station.site_id} y_anchor shape {y_anchor_np.shape} "
                        f"must match y {y_np.shape}."
                    )
                if not np.isfinite(y_anchor_np).all():
                    raise ValueError(
                        f"Station {station.site_id} contains non-finite y_anchor values."
                    )
            else:
                y_anchor_np = y_np

            offsets.append(running)
            running += int(x_np.shape[0])
            x_chunks.append(torch.from_numpy(x_np))
            y_chunks.append(torch.from_numpy(y_np))
            mask_chunks.append(torch.from_numpy(mask_np))
            y_anchor_chunks.append(torch.from_numpy(y_anchor_np))

        self._station_offsets[split_name] = np.asarray(offsets, dtype=np.int64)
        self._flat_X[split_name] = torch.cat(x_chunks, dim=0).contiguous().to(self.device)
        self._flat_y[split_name] = torch.cat(y_chunks, dim=0).contiguous().to(self.device)
        self._flat_mask[split_name] = torch.cat(mask_chunks, dim=0).contiguous().to(self.device)
        self._flat_y_anchor[split_name] = (
            torch.cat(y_anchor_chunks, dim=0).contiguous().to(self.device)
        )

    def _ensure_active(self, split_name: str, seq_len: int) -> int:
        if self._released:
            raise RuntimeError("GPUSplitCache has been released.")
        if split_name not in self._CACHED_SPLITS:
            raise ValueError(
                f"split_name must be one of {self._CACHED_SPLITS}, got {split_name!r}."
            )
        return _coerce_int("seq_len", seq_len, 1)

    def get_split_indices(self, split_name: str, seq_len: int) -> torch.Tensor:
        """Return cached device-resident global target row indices matching AirQualityWindowDataset."""
        seq_len_i = self._ensure_active(split_name, seq_len)
        cache_key = (split_name, seq_len_i)
        cached = self._index_cache.get(cache_key)
        if cached is not None:
            return cached

        eval_offset = self.val_eval_start_offset if split_name == "val" else None
        dataset = AirQualityWindowDataset(
            station_arrays=self.prepared.splits[split_name],
            seq_len=seq_len_i,
            min_input_obs_ratio=self.min_input_obs_ratio,
            eval_start_offset=eval_offset,
            residual_target=self.residual_target,
        )

        if len(dataset) > 0:
            if (dataset.sample_target_idx < seq_len_i).any():
                raise ValueError(
                    "sample_target_idx < seq_len detected; window would cross station boundary."
                )
            if (dataset.sample_target_idx < 1).any():
                raise ValueError(
                    "sample_target_idx < 1 detected; residual anchor y_t = t - 1 is invalid."
                )
            offsets = self._station_offsets[split_name]
            global_t_np = (
                offsets[dataset.sample_station_pos.astype(np.int64)]
                + dataset.sample_target_idx.astype(np.int64)
            )
            global_t = torch.from_numpy(global_t_np).to(
                device=self.device, dtype=torch.long
            )
        else:
            global_t = torch.empty(0, device=self.device, dtype=torch.long)

        self._index_cache[cache_key] = global_t
        return global_t

    def gather_batch(
        self,
        split_name: str,
        global_t_batch: torch.Tensor,
        seq_len: int,
        *,
        residual_target: bool | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Gather ``(xb, yb, mb)`` or ``(xb, delta_y, mb, y_anchor)`` on ``self.device``."""
        if residual_target is not None and not isinstance(residual_target, bool):
            raise ValueError(
                f"residual_target must be a bool or None, got {residual_target!r}."
            )
        use_residual = self.residual_target if residual_target is None else residual_target
        seq_len_i = self._ensure_active(split_name, seq_len)
        seq_offsets = self._seq_offsets_cache.get(seq_len_i)
        if seq_offsets is None:
            seq_offsets = torch.arange(-seq_len_i, 0, device=self.device, dtype=torch.long)
            self._seq_offsets_cache[seq_len_i] = seq_offsets

        global_t = global_t_batch.to(device=self.device, dtype=torch.long)
        window_idx = global_t[:, None] + seq_offsets[None, :]
        xb = self._flat_X[split_name][window_idx]
        yb = self._flat_y[split_name][global_t]
        mb = self._flat_mask[split_name][global_t]
        if not use_residual:
            return xb, yb, mb
        if global_t.numel() > 0 and bool((global_t < 1).any().item()):
            raise ValueError(
                "global_t < 1 detected in gather_batch; residual anchor y_t = t - 1 is invalid."
            )
        y_anchor = self._flat_y_anchor[split_name][global_t - 1]
        delta_y = (yb - y_anchor) * mb
        return xb, delta_y, mb, y_anchor

    def release(self) -> None:
        """Release cached device tensors and clear CUDA memory if active."""
        self._flat_X.clear()
        self._flat_y.clear()
        self._flat_mask.clear()
        self._flat_y_anchor.clear()
        self._station_offsets.clear()
        self._index_cache.clear()
        self._seq_offsets_cache.clear()
        self._released = True
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


class ProxyEvaluator:
    """Deterministic multi-epoch CUDA AMP proxy fitness evaluator on GPUSplitCache."""

    def __init__(
        self,
        cache: GPUSplitCache | PreparedData | None = None,
        config: ProxyConfig = ProxyConfig(),
        *,
        prepared: PreparedData | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        if not isinstance(config, ProxyConfig):
            raise TypeError(f"config must be ProxyConfig, got {type(config).__name__}.")
        if isinstance(cache, PreparedData):
            if prepared is not None:
                raise ValueError("Pass either cache or prepared, not both.")
            prepared = cache
            cache = None

        if cache is not None and prepared is not None:
            raise ValueError("Pass either cache or prepared, not both.")
        if cache is None and prepared is None:
            raise ValueError("Either cache or prepared must be provided.")

        if cache is not None:
            if not isinstance(cache, GPUSplitCache):
                raise TypeError(f"Expected GPUSplitCache, got {type(cache).__name__}.")
            self.cache: GPUSplitCache = cache
            self._owns_cache: bool = False
        else:
            assert prepared is not None
            self.cache = GPUSplitCache(
                prepared=prepared,
                device=device,
                min_input_obs_ratio=config.min_input_obs_ratio,
                val_eval_start_offset=config.val_eval_start_offset,
                residual_target=(config.target_mode == "residual"),
            )
            self._owns_cache = True

        self.config: ProxyConfig = config

    def release(self) -> None:
        """Release internally owned GPUSplitCache if constructed from PreparedData."""
        if self._owns_cache:
            self.cache.release()

    @torch.no_grad()
    def _evaluate_val(
        self,
        model: nn.Module,
        val_gt: torch.Tensor,
        seq_len: int,
        device: torch.device,
        amp_enabled: bool,
    ) -> float:
        model.eval()
        use_residual = self.config.target_mode == "residual"
        huber_fn = nn.SmoothL1Loss(beta=self.config.huber_beta, reduction="none")
        total_huber_err = torch.zeros((), device=device, dtype=torch.float64)
        total_mask_sum = torch.zeros((), device=device, dtype=torch.float64)

        for val_batch_gt in val_gt.split(self.config.val_batch_size):
            batch = self.cache.gather_batch(
                "val", val_batch_gt, seq_len, residual_target=use_residual
            )
            xb, targets, mb = batch[0], batch[1], batch[2]
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                preds = model(xb)
            preds_f = preds.detach().float()
            targets_f = targets.float()
            mask_f = mb.float()
            elem_huber = huber_fn(preds_f, targets_f)
            total_huber_err += (elem_huber * mask_f).sum(dtype=torch.float64)
            total_mask_sum += mask_f.sum(dtype=torch.float64)

        huber_val = float(total_huber_err.item())
        mask_val = float(total_mask_sum.item())
        if not math.isfinite(huber_val) or not math.isfinite(mask_val):
            raise RuntimeError(
                f"Non-finite proxy validation metrics: huber={huber_val}, mask_sum={mask_val}."
            )
        val_loss = float(huber_val / mask_val) if mask_val > 0.0 else 0.0
        if not math.isfinite(val_loss):
            raise RuntimeError(f"Non-finite proxy val_loss: {val_loss}.")
        return val_loss

    def _evaluate_inner(self, chromosome: Chromosome) -> tuple[float, int]:
        if not isinstance(chromosome, Chromosome):
            raise ValueError(f"Expected Chromosome, got {type(chromosome).__name__}.")

        device = self.cache.device
        amp_enabled = bool(self.config.use_amp and device.type == "cuda")
        use_residual = self.config.target_mode == "residual"

        train_gt = self.cache.get_split_indices("train", chromosome.seq_len)
        val_gt_full = self.cache.get_split_indices("val", chromosome.seq_len)
        val_gt = val_gt_full[:: self.config.val_stride]

        n_train = int(train_gt.numel())
        n_val = int(val_gt.numel())
        if n_train == 0:
            raise ValueError(
                f"No valid train windows found for seq_len={chromosome.seq_len}."
            )
        if n_val == 0:
            raise ValueError(
                f"No valid strided val windows found for seq_len={chromosome.seq_len}, "
                f"val_stride={self.config.val_stride}."
            )

        set_seed(self.config.seed)
        model_kwargs = chromosome.to_model_kwargs(
            input_dim=self.cache.input_dim,
            output_dim=self.cache.output_dim,
        )
        model = build_model(chromosome.model_type, **model_kwargs)
        model.to(device)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=chromosome.lr,
            weight_decay=self.config.weight_decay,
        )
        effective_eta_min = min(self.config.eta_min, float(chromosome.lr))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.config.epochs,
            eta_min=effective_eta_min,
        )
        scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled)

        batch_gen = torch.Generator(device=device)
        batch_gen.manual_seed(self.config.seed)

        best_val_loss = float("inf")
        best_epoch = 0

        try:
            for epoch in range(1, self.config.epochs + 1):
                model.train()
                perm = torch.randperm(n_train, generator=batch_gen, device=device)
                if self.config.train_steps_per_epoch is not None:
                    max_samples = self.config.train_steps_per_epoch * self.config.batch_size
                    if n_train > max_samples:
                        perm = perm[:max_samples]
                epoch_train_gt = train_gt[perm]

                for train_batch_gt in epoch_train_gt.split(self.config.batch_size):
                    batch = self.cache.gather_batch(
                        "train",
                        train_batch_gt,
                        chromosome.seq_len,
                        residual_target=use_residual,
                    )
                    xb, targets, mb = batch[0], batch[1], batch[2]
                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast(
                        device_type=device.type, enabled=amp_enabled
                    ):
                        preds = model(xb)
                        loss = masked_huber_loss(
                            preds, targets, mb, beta=self.config.huber_beta
                        )

                    if not torch.isfinite(loss):
                        raise RuntimeError(
                            f"Non-finite proxy training loss at epoch {epoch}."
                        )

                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    if self.config.max_grad_norm is not None:
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(), self.config.max_grad_norm
                        )
                    scaler.step(optimizer)
                    scaler.update()

                val_loss = self._evaluate_val(
                    model=model,
                    val_gt=val_gt,
                    seq_len=chromosome.seq_len,
                    device=device,
                    amp_enabled=amp_enabled,
                )
                scheduler.step()

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_epoch = epoch
        finally:
            del scaler, scheduler, optimizer, model

        return float(best_val_loss), int(best_epoch)

    def evaluate(self, chromosome: Chromosome) -> ProxyEvalResult:
        """Train and evaluate ``chromosome`` for ``config.epochs`` and return ProxyEvalResult."""
        start = time.perf_counter()
        try:
            best_val_loss, best_epoch = self._evaluate_inner(chromosome)
            elapsed = time.perf_counter() - start
            return ProxyEvalResult(
                val_loss=best_val_loss,
                best_epoch=best_epoch,
                eval_time_s=round(elapsed, 4),
                status="ok",
                error=None,
            )
        except (RuntimeError, ValueError) as exc:
            traceback.clear_frames(exc.__traceback__)
            elapsed = time.perf_counter() - start
            gc.collect()
            if self.cache.device.type == "cuda":
                torch.cuda.empty_cache()
            return ProxyEvalResult(
                val_loss=float(self.config.penalty_val_loss),
                best_epoch=0,
                eval_time_s=round(elapsed, 4),
                status="failed",
                error=str(exc),
            )


__all__ = [
    "GPUSplitCache",
    "ProxyConfig",
    "ProxyEvalResult",
    "ProxyEvaluator",
]
