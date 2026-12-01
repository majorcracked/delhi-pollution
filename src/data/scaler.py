"""Train-only feature/target standardization and JSON persistence."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, overload

import numpy as np
import torch

from src.data.constants import SCALED_PHYSICAL_COLUMNS, TARGET_COLUMNS

_MIN_STD_GUARD: float = 1e-6


def _validate_1d_stat(name: str, values: np.ndarray, expected_len: int) -> np.ndarray:
    """Validate and cast a 1D float32 scaler statistic array."""
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim != 1 or arr.shape[0] != expected_len:
        raise ValueError(
            f"{name} must have shape ({expected_len},), got {arr.shape}"
        )
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite values")
    return arr


@dataclass(frozen=True)
class SplitScaler:
    """Train-only feature median imputer, StandardScaler, and target scaler.

    All statistics are fit strictly on training-split arrays. Target statistics
    are computed exclusively from originally observed (``target_mask == True``)
    training targets and never from imputed placeholders.
    """

    scaled_feature_columns: tuple[str, ...]
    target_columns: tuple[str, ...]
    feature_medians: np.ndarray
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    target_mean: np.ndarray
    target_scale: np.ndarray

    def __post_init__(self) -> None:
        scaled_cols = tuple(self.scaled_feature_columns)
        target_cols = tuple(self.target_columns)
        if not scaled_cols:
            raise ValueError("scaled_feature_columns must be non-empty")
        if not target_cols:
            raise ValueError("target_columns must be non-empty")

        n_feat = len(scaled_cols)
        n_tgt = len(target_cols)

        medians = _validate_1d_stat("feature_medians", self.feature_medians, n_feat)
        f_mean = _validate_1d_stat("feature_mean", self.feature_mean, n_feat)
        f_scale = _validate_1d_stat("feature_scale", self.feature_scale, n_feat)
        t_mean = _validate_1d_stat("target_mean", self.target_mean, n_tgt)
        t_scale = _validate_1d_stat("target_scale", self.target_scale, n_tgt)

        if (f_scale <= 0).any():
            raise ValueError("feature_scale entries must be strictly positive")
        if (t_scale <= 0).any():
            raise ValueError("target_scale entries must be strictly positive")

        object.__setattr__(self, "scaled_feature_columns", scaled_cols)
        object.__setattr__(self, "target_columns", target_cols)
        object.__setattr__(self, "feature_medians", medians)
        object.__setattr__(self, "feature_mean", f_mean)
        object.__setattr__(self, "feature_scale", f_scale)
        object.__setattr__(self, "target_mean", t_mean)
        object.__setattr__(self, "target_scale", t_scale)

    @classmethod
    def fit(
        cls,
        train_scaled_features: np.ndarray,
        train_raw_targets: np.ndarray,
        train_target_mask: np.ndarray,
        scaled_feature_columns: tuple[str, ...] = SCALED_PHYSICAL_COLUMNS,
        target_columns: tuple[str, ...] = TARGET_COLUMNS,
    ) -> SplitScaler:
        """Fit medians, feature scaler, and observed-only target scaler on train."""
        feats = np.asarray(train_scaled_features, dtype=np.float32)
        targets = np.asarray(train_raw_targets, dtype=np.float32)
        mask = np.asarray(train_target_mask, dtype=bool)

        n_feat = len(scaled_feature_columns)
        n_tgt = len(target_columns)

        if feats.ndim != 2 or feats.shape[1] != n_feat or feats.shape[0] == 0:
            raise ValueError(
                f"train_scaled_features must have shape (N > 0, {n_feat}), got {feats.shape}"
            )
        if targets.ndim != 2 or targets.shape[1] != n_tgt or targets.shape[0] == 0:
            raise ValueError(
                f"train_raw_targets must have shape (N > 0, {n_tgt}), got {targets.shape}"
            )
        if mask.shape != targets.shape:
            raise ValueError(
                f"train_target_mask shape {mask.shape} must match train_raw_targets {targets.shape}"
            )
        if np.isinf(feats).any():
            raise ValueError("train_scaled_features contains (+/-)Inf values")

        feature_medians = np.empty(n_feat, dtype=np.float32)
        filled_feats = feats.astype(np.float32, copy=True)

        for j, col_name in enumerate(scaled_feature_columns):
            col_vals = feats[:, j]
            valid = ~np.isnan(col_vals)
            if not valid.any():
                raise ValueError(
                    f"Training feature column {col_name!r} is 100% NaN; cannot fit median"
                )
            median_val = np.float32(np.median(col_vals[valid].astype(np.float64)))
            feature_medians[j] = median_val
            if (~valid).any():
                filled_feats[~valid, j] = median_val

        feature_mean_f64 = filled_feats.mean(axis=0, dtype=np.float64)
        feature_std_f64 = filled_feats.std(axis=0, dtype=np.float64)
        feature_scale_f64 = np.where(
            feature_std_f64 < _MIN_STD_GUARD, 1.0, feature_std_f64
        )

        target_mean = np.empty(n_tgt, dtype=np.float32)
        target_scale = np.empty(n_tgt, dtype=np.float32)

        for k, col_name in enumerate(target_columns):
            col_mask = mask[:, k]
            if not col_mask.any():
                raise ValueError(
                    f"Training target column {col_name!r} has zero observed entries"
                )
            observed = targets[col_mask, k]
            if not np.isfinite(observed).all():
                raise ValueError(
                    f"Observed training target column {col_name!r} contains NaN or Inf"
                )
            obs_f64 = observed.astype(np.float64)
            t_mean = float(np.mean(obs_f64))
            t_std = float(np.std(obs_f64))
            if t_std < _MIN_STD_GUARD:
                t_std = 1.0
            target_mean[k] = np.float32(t_mean)
            target_scale[k] = np.float32(t_std)

        return cls(
            scaled_feature_columns=tuple(scaled_feature_columns),
            target_columns=tuple(target_columns),
            feature_medians=feature_medians,
            feature_mean=feature_mean_f64.astype(np.float32),
            feature_scale=feature_scale_f64.astype(np.float32),
            target_mean=target_mean,
            target_scale=target_scale,
        )

    def transform_features(self, raw_scaled_features: np.ndarray) -> np.ndarray:
        """Impute remaining NaNs with train medians and apply train StandardScaler."""
        arr = np.array(raw_scaled_features, dtype=np.float32, copy=True)
        n_feat = len(self.scaled_feature_columns)
        if arr.ndim != 2 or arr.shape[1] != n_feat:
            raise ValueError(
                f"raw_scaled_features must have shape (N, {n_feat}), got {arr.shape}"
            )
        if np.isinf(arr).any():
            raise ValueError("raw_scaled_features contains (+/-)Inf values")
        if arr.shape[0] == 0:
            return arr

        for j in range(n_feat):
            nan_mask = np.isnan(arr[:, j])
            if nan_mask.any():
                arr[nan_mask, j] = self.feature_medians[j]

        arr -= self.feature_mean
        arr /= self.feature_scale
        if not np.isfinite(arr).all():
            raise ValueError("Scaled features contain non-finite values")
        return arr.astype(np.float32, copy=False)

    def transform_targets(
        self,
        raw_targets: np.ndarray,
        target_mask: np.ndarray,
    ) -> np.ndarray:
        """Standardize observed targets and set unobserved entries strictly to 0.0."""
        targets = np.asarray(raw_targets, dtype=np.float32)
        mask = np.asarray(target_mask, dtype=bool)
        n_tgt = len(self.target_columns)

        if targets.ndim != 2 or targets.shape[1] != n_tgt:
            raise ValueError(
                f"raw_targets must have shape (N, {n_tgt}), got {targets.shape}"
            )
        if mask.shape != targets.shape:
            raise ValueError(
                f"target_mask shape {mask.shape} must match raw_targets {targets.shape}"
            )

        out = np.zeros(targets.shape, dtype=np.float32)
        if targets.shape[0] == 0:
            return out

        for k, col_name in enumerate(self.target_columns):
            col_mask = mask[:, k]
            if not col_mask.any():
                continue
            observed = targets[col_mask, k]
            if not np.isfinite(observed).all():
                raise ValueError(
                    f"Observed target entries in {col_name!r} contain NaN or Inf"
                )
            out[col_mask, k] = (observed - self.target_mean[k]) / self.target_scale[k]

        return out

    @overload
    def inverse_transform_targets(self, y_scaled: np.ndarray) -> np.ndarray: ...

    @overload
    def inverse_transform_targets(self, y_scaled: torch.Tensor) -> torch.Tensor: ...

    def inverse_transform_targets(
        self,
        y_scaled: np.ndarray | torch.Tensor,
    ) -> np.ndarray | torch.Tensor:
        """Invert standardized target predictions back to original physical units."""
        n_tgt = len(self.target_columns)

        if isinstance(y_scaled, torch.Tensor):
            if y_scaled.ndim < 1 or y_scaled.shape[-1] != n_tgt:
                raise ValueError(
                    f"y_scaled last dim must be {n_tgt}, got shape {tuple(y_scaled.shape)}"
                )
            scale = torch.as_tensor(
                self.target_scale, dtype=y_scaled.dtype, device=y_scaled.device
            )
            mean = torch.as_tensor(
                self.target_mean, dtype=y_scaled.dtype, device=y_scaled.device
            )
            return y_scaled * scale + mean

        arr = np.asarray(y_scaled)
        if arr.ndim < 1 or arr.shape[-1] != n_tgt:
            raise ValueError(
                f"y_scaled last dim must be {n_tgt}, got shape {arr.shape}"
            )
        dtype = arr.dtype if np.issubdtype(arr.dtype, np.floating) else np.float32
        arr_f = arr.astype(dtype, copy=False)
        scale_np = self.target_scale.astype(dtype, copy=False)
        mean_np = self.target_mean.astype(dtype, copy=False)
        return arr_f * scale_np + mean_np

    def to_dict(self) -> dict[str, Any]:
        """Serialize scaler parameters into a JSON-compatible dictionary."""
        return {
            "version": 1,
            "scaled_feature_columns": list(self.scaled_feature_columns),
            "target_columns": list(self.target_columns),
            "feature_medians": [float(v) for v in self.feature_medians],
            "feature_mean": [float(v) for v in self.feature_mean],
            "feature_scale": [float(v) for v in self.feature_scale],
            "target_mean": [float(v) for v in self.target_mean],
            "target_scale": [float(v) for v in self.target_scale],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> SplitScaler:
        """Reconstruct a SplitScaler instance from a parsed JSON dictionary."""
        required_keys = (
            "scaled_feature_columns",
            "target_columns",
            "feature_medians",
            "feature_mean",
            "feature_scale",
            "target_mean",
            "target_scale",
        )
        missing = [key for key in required_keys if key not in payload]
        if missing:
            raise ValueError(f"Scaler dictionary missing required keys: {missing}")

        return cls(
            scaled_feature_columns=tuple(str(c) for c in payload["scaled_feature_columns"]),
            target_columns=tuple(str(c) for c in payload["target_columns"]),
            feature_medians=np.asarray(payload["feature_medians"], dtype=np.float32),
            feature_mean=np.asarray(payload["feature_mean"], dtype=np.float32),
            feature_scale=np.asarray(payload["feature_scale"], dtype=np.float32),
            target_mean=np.asarray(payload["target_mean"], dtype=np.float32),
            target_scale=np.asarray(payload["target_scale"], dtype=np.float32),
        )

    def save(self, path: str | Path) -> Path:
        """Persist scaler parameters as UTF-8 JSON."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2, ensure_ascii=False)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> SplitScaler:
        """Load a persisted UTF-8 JSON scaler file."""
        in_path = Path(path)
        if not in_path.is_file():
            raise FileNotFoundError(f"Missing scaler JSON file: {in_path}")
        with in_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, Mapping):
            raise ValueError(f"Expected JSON object in {in_path}")
        return cls.from_dict(payload)
