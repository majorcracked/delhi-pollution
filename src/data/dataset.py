"""Memory-efficient per-station sliding-window PyTorch Dataset."""

from __future__ import annotations

from collections.abc import Sequence
from typing import overload

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.data.constants import TEST_START_TS, TRAIN_END_TS, VAL_END_TS, VAL_START_TS
from src.data.preprocess import StationSplitArrays

_HOUR_NS: int = 3_600_000_000_000
_TRAIN_END_NS: int = int(pd.Timestamp(TRAIN_END_TS).as_unit("ns").value)
_VAL_START_NS: int = int(pd.Timestamp(VAL_START_TS).as_unit("ns").value)
_VAL_END_NS: int = int(pd.Timestamp(VAL_END_TS).as_unit("ns").value)
_TEST_START_NS: int = int(pd.Timestamp(TEST_START_TS).as_unit("ns").value)


@overload
def reconstruct_residual_targets(
    delta_y: np.ndarray, y_anchor: np.ndarray
) -> np.ndarray: ...


@overload
def reconstruct_residual_targets(
    delta_y: torch.Tensor, y_anchor: torch.Tensor
) -> torch.Tensor: ...


def reconstruct_residual_targets(
    delta_y: np.ndarray | torch.Tensor,
    y_anchor: np.ndarray | torch.Tensor,
) -> np.ndarray | torch.Tensor:
    """Reconstruct target-standardized values ``y_{t+1} = y_anchor + delta_y``."""
    if isinstance(delta_y, torch.Tensor) or isinstance(y_anchor, torch.Tensor):
        if not (
            isinstance(delta_y, torch.Tensor) and isinstance(y_anchor, torch.Tensor)
        ):
            raise TypeError(
                "delta_y and y_anchor must both be torch.Tensor or both be np.ndarray"
            )
        if delta_y.shape != y_anchor.shape:
            raise ValueError(
                f"Shape mismatch: delta_y {tuple(delta_y.shape)} != y_anchor {tuple(y_anchor.shape)}"
            )
        return y_anchor + delta_y

    dy_arr = np.asarray(delta_y)
    anc_arr = np.asarray(y_anchor)
    if dy_arr.shape != anc_arr.shape:
        raise ValueError(
            f"Shape mismatch: delta_y {dy_arr.shape} != y_anchor {anc_arr.shape}"
        )
    return anc_arr + dy_arr


class AirQualityWindowDataset(Dataset[tuple[torch.Tensor, ...]]):
    """O(1) sliding-window Dataset indexed strictly within station and split boundaries.

    Instead of materializing dense ``(N_windows, seq_len, F)`` arrays in RAM,
    this dataset stores each station's contiguous ``(T_s, F)`` feature tensor,
    ``(T_s, 6)`` target tensor, ``(T_s, 6)`` float32 mask tensor, and causal
    ``(T_s, 6)`` ``y_anchor`` tensor once, sampling lookback windows
    ``X[t - seq_len : t] -> (y[t], mask[t])`` or residual targets
    ``(delta_y, mask[t], y_anchor[t - 1])`` via compact parallel index arrays.
    """

    def __init__(
        self,
        station_arrays: Sequence[StationSplitArrays],
        seq_len: int,
        min_input_obs_ratio: float = 0.25,
        eval_start_offset: int | None = None,
        residual_target: bool = False,
    ) -> None:
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {seq_len}")
        if not (0.0 <= min_input_obs_ratio <= 1.0):
            raise ValueError(
                f"min_input_obs_ratio must be in [0.0, 1.0], got {min_input_obs_ratio}"
            )
        if eval_start_offset is not None and eval_start_offset < 0:
            raise ValueError(
                f"eval_start_offset must be >= 0 when provided, got {eval_start_offset}"
            )
        if not station_arrays:
            raise ValueError("station_arrays must be non-empty")

        self.seq_len: int = int(seq_len)
        self.min_input_obs_ratio: float = float(min_input_obs_ratio)
        self.eval_start_offset: int | None = (
            int(eval_start_offset) if eval_start_offset is not None else None
        )
        self.residual_target: bool = bool(residual_target)
        self.min_input_obs_count: int = (
            max(1, int(np.ceil(self.min_input_obs_ratio * self.seq_len)))
            if self.min_input_obs_ratio > 0.0
            else 0
        )

        self.station_X: list[torch.Tensor] = []
        self.station_y: list[torch.Tensor] = []
        self.station_target_mask: list[torch.Tensor] = []
        self.station_y_anchor: list[torch.Tensor] = []
        self._station_timestamps_ns: list[np.ndarray] = []
        self._station_row_has_obs: list[np.ndarray] = []
        self._station_indices: list[int] = []
        self._station_site_ids: list[str] = []
        self._station_names: list[str] = []
        self._station_split_names: list[str] = []

        expected_num_features: int | None = None
        expected_num_targets: int | None = None

        sample_pos_chunks: list[np.ndarray] = []
        sample_target_chunks: list[np.ndarray] = []
        sample_station_idx_chunks: list[np.ndarray] = []
        sample_site_id_chunks: list[np.ndarray] = []
        sample_ts_chunks: list[np.ndarray] = []

        start_t = max(
            self.seq_len,
            self.eval_start_offset if self.eval_start_offset is not None else self.seq_len,
        )

        for s_pos, station in enumerate(station_arrays):
            x_np = np.ascontiguousarray(station.X, dtype=np.float32)
            y_np = np.ascontiguousarray(station.y, dtype=np.float32)
            mask_bool = np.asarray(station.target_mask, dtype=bool)
            mask_f32 = np.ascontiguousarray(mask_bool, dtype=np.float32)
            row_has_obs = np.asarray(station.row_has_obs, dtype=bool)
            ts_ns = np.asarray(station.timestamps_ns, dtype=np.int64)

            if x_np.ndim != 2:
                raise ValueError(
                    f"Station {station.site_id} X must be 2D, got {x_np.shape}"
                )
            if y_np.ndim != 2 or y_np.shape[0] != x_np.shape[0]:
                raise ValueError(
                    f"Station {station.site_id} y shape {y_np.shape} incompatible with X {x_np.shape}"
                )
            if mask_bool.shape != y_np.shape:
                raise ValueError(
                    f"Station {station.site_id} target_mask shape {mask_bool.shape} "
                    f"must match y {y_np.shape}"
                )
            if ts_ns.ndim != 1 or ts_ns.shape[0] != x_np.shape[0]:
                raise ValueError(
                    f"Station {station.site_id} timestamps_ns shape {ts_ns.shape} "
                    f"must match length {x_np.shape[0]}"
                )
            if row_has_obs.ndim != 1 or row_has_obs.shape[0] != x_np.shape[0]:
                raise ValueError(
                    f"Station {station.site_id} row_has_obs shape {row_has_obs.shape} "
                    f"must match length {x_np.shape[0]}"
                )
            if not np.isfinite(x_np).all() or not np.isfinite(y_np).all():
                raise ValueError(
                    f"Station {station.site_id} contains non-finite X or y values"
                )

            if station.y_anchor is not None:
                y_anchor_np = np.ascontiguousarray(station.y_anchor, dtype=np.float32)
                if y_anchor_np.shape != y_np.shape:
                    raise ValueError(
                        f"Station {station.site_id} y_anchor shape {y_anchor_np.shape} "
                        f"must match y {y_np.shape}"
                    )
                if not np.isfinite(y_anchor_np).all():
                    raise ValueError(
                        f"Station {station.site_id} contains non-finite y_anchor values"
                    )
            else:
                y_anchor_np = y_np

            if expected_num_features is None:
                expected_num_features = x_np.shape[1]
                expected_num_targets = y_np.shape[1]
            else:
                if x_np.shape[1] != expected_num_features:
                    raise ValueError(
                        f"Feature dimension mismatch for {station.site_id}: "
                        f"{x_np.shape[1]} != {expected_num_features}"
                    )
                if y_np.shape[1] != expected_num_targets:
                    raise ValueError(
                        f"Target dimension mismatch for {station.site_id}: "
                        f"{y_np.shape[1]} != {expected_num_targets}"
                    )

            self.station_X.append(torch.from_numpy(x_np))
            self.station_y.append(torch.from_numpy(y_np))
            self.station_target_mask.append(torch.from_numpy(mask_f32))
            self.station_y_anchor.append(torch.from_numpy(y_anchor_np))
            self._station_timestamps_ns.append(ts_ns)
            self._station_row_has_obs.append(row_has_obs)
            self._station_indices.append(int(station.station_idx))
            self._station_site_ids.append(str(station.site_id))
            self._station_names.append(str(station.station_name))
            self._station_split_names.append(str(station.split_name))

            n_rows = x_np.shape[0]
            if n_rows <= start_t:
                continue

            candidate_t = np.arange(start_t, n_rows, dtype=np.int32)
            valid_mask = mask_bool[candidate_t].any(axis=1)

            if self.min_input_obs_count > 0:
                obs_prefix = np.empty(n_rows + 1, dtype=np.int32)
                obs_prefix[0] = 0
                np.cumsum(row_has_obs.astype(np.int32), out=obs_prefix[1:])
                window_obs_counts = (
                    obs_prefix[candidate_t] - obs_prefix[candidate_t - self.seq_len]
                )
                valid_mask &= window_obs_counts >= self.min_input_obs_count

            valid_t = candidate_t[valid_mask]
            if valid_t.size == 0:
                continue

            n_valid = valid_t.size
            sample_pos_chunks.append(np.full(n_valid, s_pos, dtype=np.int32))
            sample_target_chunks.append(valid_t)
            sample_station_idx_chunks.append(
                np.full(n_valid, int(station.station_idx), dtype=np.int32)
            )
            sample_site_id_chunks.append(
                np.full(n_valid, str(station.site_id), dtype=object)
            )
            sample_ts_chunks.append(ts_ns[valid_t])

        self.num_stations: int = len(self.station_X)
        self.num_features: int = int(expected_num_features or 0)
        self.num_targets: int = int(expected_num_targets or 0)

        unique_splits = set(self._station_split_names)
        self.split_name: str | None = (
            next(iter(unique_splits)) if len(unique_splits) == 1 else None
        )

        if sample_target_chunks:
            self.sample_station_pos = np.concatenate(sample_pos_chunks).astype(
                np.int32, copy=False
            )
            self.sample_target_idx = np.concatenate(sample_target_chunks).astype(
                np.int32, copy=False
            )
            self.sample_station_idx = np.concatenate(sample_station_idx_chunks).astype(
                np.int32, copy=False
            )
            self.sample_site_ids = np.concatenate(sample_site_id_chunks)
            self.sample_target_timestamps_ns = np.concatenate(sample_ts_chunks).astype(
                np.int64, copy=False
            )
        else:
            self.sample_station_pos = np.empty(0, dtype=np.int32)
            self.sample_target_idx = np.empty(0, dtype=np.int32)
            self.sample_station_idx = np.empty(0, dtype=np.int32)
            self.sample_site_ids = np.empty(0, dtype=object)
            self.sample_target_timestamps_ns = np.empty(0, dtype=np.int64)

    def __len__(self) -> int:
        return int(self.sample_target_idx.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
        s_pos = int(self.sample_station_pos[idx])
        t_target = int(self.sample_target_idx[idx])
        x_win = self.station_X[s_pos][t_target - self.seq_len : t_target]
        y_tgt = self.station_y[s_pos][t_target]
        mask_tgt = self.station_target_mask[s_pos][t_target]
        if not self.residual_target:
            return x_win, y_tgt, mask_tgt
        y_anchor = self.station_y_anchor[s_pos][t_target - 1]
        delta_y = (y_tgt - y_anchor) * mask_tgt
        return x_win, delta_y, mask_tgt, y_anchor

    def get_anchor_obs_masks(self) -> torch.Tensor:
        """Return ``(N_samples, C)`` float32 mask of target observations at anchor timestep ``t``."""
        n_samples = len(self)
        if n_samples == 0:
            return torch.empty((0, self.num_targets), dtype=torch.float32)

        out = torch.empty((n_samples, self.num_targets), dtype=torch.float32)
        for s_pos in range(self.num_stations):
            sel = self.sample_station_pos == s_pos
            if not sel.any():
                continue
            t_anchor = torch.as_tensor(
                self.sample_target_idx[sel] - 1, dtype=torch.long
            )
            sel_idx = torch.as_tensor(np.flatnonzero(sel), dtype=torch.long)
            out[sel_idx] = self.station_target_mask[s_pos][t_anchor]
        return out

    def get_sample_metadata(self) -> pd.DataFrame:
        """Return sample-aligned station and target timestamp metadata for evaluation."""
        n_samples = len(self)
        station_names_lookup = np.asarray(self._station_names, dtype=object)
        station_names = (
            station_names_lookup[self.sample_station_pos]
            if n_samples > 0
            else np.empty(0, dtype=object)
        )
        return pd.DataFrame(
            {
                "sample_idx": np.arange(n_samples, dtype=np.int64),
                "station_idx": self.sample_station_idx,
                "site_id": self.sample_site_ids,
                "station_name": station_names,
                "target_timestamp": pd.to_datetime(
                    self.sample_target_timestamps_ns, unit="ns"
                ),
            }
        )

    def verify_invariants(self) -> dict[str, int | bool]:
        """Verify sliding-window station isolation, hourly continuity, and split bounds."""
        n_samples = len(self)
        split_consistent = self.split_name is not None
        y_anchor_ok = len(self.station_y_anchor) == len(self.station_y) and all(
            anc.shape == y_arr.shape and bool(torch.isfinite(anc).all().item())
            for anc, y_arr in zip(self.station_y_anchor, self.station_y)
        )

        if n_samples == 0:
            return {
                "ok": bool(split_consistent and y_anchor_ok),
                "num_samples": 0,
                "num_stations": self.num_stations,
                "seq_len": self.seq_len,
                "station_bounds_ok": True,
                "target_idx_ok": True,
                "window_continuity_ok": True,
                "split_consistent": bool(split_consistent),
                "split_bounds_ok": True,
                "target_obs_ok": True,
                "input_obs_ok": True,
                "y_anchor_ok": bool(y_anchor_ok),
            }

        station_bounds_ok = bool(
            (self.sample_station_pos >= 0).all()
            and (self.sample_station_pos < self.num_stations).all()
        )

        station_lengths = np.asarray(
            [len(ts) for ts in self._station_timestamps_ns], dtype=np.int64
        )
        min_start_t = max(
            self.seq_len,
            self.eval_start_offset if self.eval_start_offset is not None else self.seq_len,
        )
        target_idx_ok = bool(
            (self.sample_target_idx >= min_start_t).all()
            and (
                not station_bounds_ok
                or (
                    self.sample_target_idx
                    < station_lengths[self.sample_station_pos]
                ).all()
            )
        )

        window_continuity_ok = station_bounds_ok and target_idx_ok
        split_bounds_ok = True
        target_obs_ok = station_bounds_ok and target_idx_ok
        input_obs_ok = station_bounds_ok and target_idx_ok
        expected_span_ns = np.int64(self.seq_len) * np.int64(_HOUR_NS)

        if station_bounds_ok and target_idx_ok:
            for s_pos in range(self.num_stations):
                sel = self.sample_station_pos == s_pos
                if not sel.any():
                    continue

                t_idx = self.sample_target_idx[sel]
                ts_arr = self._station_timestamps_ns[s_pos]

                # Check exact seq_len-hour span AND that every internal hourly step is +1h.
                span_ok = bool(
                    ((ts_arr[t_idx] - ts_arr[t_idx - self.seq_len]) == expected_span_ns).all()
                    and (ts_arr[t_idx] == self.sample_target_timestamps_ns[sel]).all()
                )
                step_ok = True
                if ts_arr.shape[0] > 1:
                    bad_diffs = (np.diff(ts_arr) != _HOUR_NS).astype(np.int32)
                    bad_prefix = np.empty(ts_arr.shape[0], dtype=np.int32)
                    bad_prefix[0] = 0
                    np.cumsum(bad_diffs, out=bad_prefix[1:])
                    step_ok = bool(
                        ((bad_prefix[t_idx] - bad_prefix[t_idx - self.seq_len]) == 0).all()
                    )
                if not (span_ok and step_ok):
                    window_continuity_ok = False

                mask_arr = self.station_target_mask[s_pos].numpy()
                if not bool((mask_arr[t_idx] > 0.0).any(axis=1).all()):
                    target_obs_ok = False

                if self.min_input_obs_count > 0:
                    obs_arr = self._station_row_has_obs[s_pos]
                    obs_prefix = np.empty(obs_arr.shape[0] + 1, dtype=np.int32)
                    obs_prefix[0] = 0
                    np.cumsum(obs_arr.astype(np.int32), out=obs_prefix[1:])
                    obs_counts = obs_prefix[t_idx] - obs_prefix[t_idx - self.seq_len]
                    if not bool((obs_counts >= self.min_input_obs_count).all()):
                        input_obs_ok = False

                if split_consistent and self.split_name in {"train", "val", "test"}:
                    start_ts = ts_arr[t_idx - self.seq_len]
                    end_ts = ts_arr[t_idx]
                    if self.split_name == "train":
                        if not bool(
                            (start_ts <= _TRAIN_END_NS).all()
                            and (end_ts <= _TRAIN_END_NS).all()
                        ):
                            split_bounds_ok = False
                    elif self.split_name == "val":
                        if not bool(
                            (start_ts >= _VAL_START_NS).all()
                            and (end_ts <= _VAL_END_NS).all()
                        ):
                            split_bounds_ok = False
                    elif self.split_name == "test":
                        if not bool(
                            (start_ts >= _TEST_START_NS).all()
                            and (end_ts >= _TEST_START_NS).all()
                        ):
                            split_bounds_ok = False

        ok = bool(
            station_bounds_ok
            and target_idx_ok
            and window_continuity_ok
            and split_consistent
            and split_bounds_ok
            and target_obs_ok
            and input_obs_ok
            and y_anchor_ok
        )

        return {
            "ok": ok,
            "num_samples": int(n_samples),
            "num_stations": int(self.num_stations),
            "seq_len": int(self.seq_len),
            "station_bounds_ok": bool(station_bounds_ok),
            "target_idx_ok": bool(target_idx_ok),
            "window_continuity_ok": bool(window_continuity_ok),
            "split_consistent": bool(split_consistent),
            "split_bounds_ok": bool(split_bounds_ok),
            "target_obs_ok": bool(target_obs_ok),
            "input_obs_ok": bool(input_obs_ok),
            "y_anchor_ok": bool(y_anchor_ok),
        }
