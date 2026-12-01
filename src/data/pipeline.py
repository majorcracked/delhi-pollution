"""End-to-end preprocessing, fast disk caching, DataLoader factory, and CLI."""

from __future__ import annotations

import argparse
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.constants import (
    CONTINUOUS_FEATURE_COLS,
    DAYS_PER_YEAR,
    DEFAULT_FFILL_LIMIT,
    HOURS_PER_DAY,
    ISOLATED_SPIKE_STD_THRESHOLD,
    ROLLING_POLLUTANTS,
    ROLLING_WINDOWS,
    SCALED_PHYSICAL_COLUMNS,
    TARGET_COLUMNS,
    TARGET_GLITCH_UPPER_BOUNDS,
    TEST_START_TS,
    TRAIN_END_TS,
    VAL_END_TS,
    VAL_START_TS,
    VELOCITY_LAGS,
    VELOCITY_POLLUTANTS,
)
from src.data.dataset import AirQualityWindowDataset
from src.data.loader import load_all_stations
from src.data.preprocess import (
    SPLIT_NAMES,
    StationSplitArrays,
    get_feature_names,
    preprocess_all_stations,
)
from src.data.scaler import SplitScaler

_ARRAY_FIELDS: tuple[str, ...] = (
    "X",
    "y",
    "target_mask",
    "row_has_obs",
    "timestamps_ns",
)


@dataclass
class PreparedData:
    """Complete preprocessed split tensors, train-only scaler, and metadata."""

    splits: dict[str, list[StationSplitArrays]]
    scaler: SplitScaler
    feature_names: tuple[str, ...]
    config: dict[str, Any]


def _build_cache_config(
    ffill_limit: int,
    include_missing_indicators: bool,
) -> dict[str, Any]:
    """Construct the canonical configuration dictionary stored in manifest.json."""
    return {
        "ffill_limit": int(ffill_limit),
        "include_missing_indicators": bool(include_missing_indicators),
        "scaled_physical_columns": list(SCALED_PHYSICAL_COLUMNS),
        "continuous_feature_cols": list(CONTINUOUS_FEATURE_COLS),
        "rolling_pollutants": list(ROLLING_POLLUTANTS),
        "rolling_windows": list(ROLLING_WINDOWS),
        "velocity_pollutants": list(VELOCITY_POLLUTANTS),
        "velocity_lags": list(VELOCITY_LAGS),
        "hour_period": HOURS_PER_DAY,
        "doy_period": DAYS_PER_YEAR,
        "has_y_anchor": True,
        "target_columns": list(TARGET_COLUMNS),
        "target_glitch_upper_bounds": dict(TARGET_GLITCH_UPPER_BOUNDS),
        "isolated_spike_std_threshold": float(ISOLATED_SPIKE_STD_THRESHOLD),
        "train_end_ts": TRAIN_END_TS,
        "val_start_ts": VAL_START_TS,
        "val_end_ts": VAL_END_TS,
        "test_start_ts": TEST_START_TS,
    }


def save_prepared_data(prepared: PreparedData, cache_dir: str | Path) -> Path:
    """Persist scalers.json, manifest.json, and uncompressed prepared_splits.npz."""
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    for split_name in SPLIT_NAMES:
        if split_name not in prepared.splits:
            raise ValueError(f"PreparedData missing required split {split_name!r}")

    ref_stations = prepared.splits[SPLIT_NAMES[0]]
    if not ref_stations:
        raise ValueError("PreparedData contains zero stations")

    station_order = [
        {
            "station_idx": int(station.station_idx),
            "site_id": str(station.site_id),
            "station_name": str(station.station_name),
        }
        for station in ref_stations
    ]
    expected_ids = [(s["station_idx"], s["site_id"], s["station_name"]) for s in station_order]

    arrays_to_save: dict[str, np.ndarray] = {}
    for split_name in SPLIT_NAMES:
        split_stations = prepared.splits[split_name]
        actual_ids = [
            (int(s.station_idx), str(s.site_id), str(s.station_name))
            for s in split_stations
        ]
        if actual_ids != expected_ids:
            raise ValueError(
                f"Station order mismatch in split {split_name!r}: "
                f"{actual_ids} != {expected_ids}"
            )
        for station in split_stations:
            prefix = f"{split_name}__{station.site_id}__"
            arrays_to_save[f"{prefix}X"] = np.ascontiguousarray(
                station.X, dtype=np.float32
            )
            arrays_to_save[f"{prefix}y"] = np.ascontiguousarray(
                station.y, dtype=np.float32
            )
            arrays_to_save[f"{prefix}target_mask"] = np.ascontiguousarray(
                station.target_mask, dtype=bool
            )
            arrays_to_save[f"{prefix}row_has_obs"] = np.ascontiguousarray(
                station.row_has_obs, dtype=bool
            )
            arrays_to_save[f"{prefix}timestamps_ns"] = np.ascontiguousarray(
                station.timestamps_ns, dtype=np.int64
            )
            if station.y_anchor is not None:
                y_anchor_arr = np.ascontiguousarray(station.y_anchor, dtype=np.float32)
                if y_anchor_arr.shape != station.y.shape:
                    raise ValueError(
                        f"Station {station.site_id} split {split_name!r} y_anchor shape "
                        f"{y_anchor_arr.shape} must match y {station.y.shape}"
                    )
                if not np.isfinite(y_anchor_arr).all():
                    raise ValueError(
                        f"Station {station.site_id} split {split_name!r} y_anchor contains non-finite values"
                    )
                arrays_to_save[f"{prefix}y_anchor"] = y_anchor_arr

    prepared.scaler.save(cache_path / "scalers.json")
    np.savez(cache_path / "prepared_splits.npz", **arrays_to_save)

    manifest = {
        "version": 1,
        "feature_names": list(prepared.feature_names),
        "config": dict(prepared.config),
        "station_order": station_order,
    }
    manifest_path = cache_path / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)

    return cache_path


def load_prepared_data(cache_dir: str | Path) -> PreparedData:
    """Load persisted scalers.json, manifest.json, and prepared_splits.npz."""
    cache_path = Path(cache_dir)
    manifest_path = cache_path / "manifest.json"
    scaler_path = cache_path / "scalers.json"
    npz_path = cache_path / "prepared_splits.npz"

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing cache manifest: {manifest_path}")
    if not scaler_path.is_file():
        raise FileNotFoundError(f"Missing cached scaler: {scaler_path}")
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing cached arrays: {npz_path}")

    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)

    if not isinstance(manifest, dict) or manifest.get("version") != 1:
        raise ValueError(f"Invalid or unsupported manifest in {manifest_path}")

    for key in ("feature_names", "config", "station_order"):
        if key not in manifest:
            raise ValueError(f"Manifest {manifest_path} missing required key {key!r}")

    feature_names = tuple(str(name) for name in manifest["feature_names"])
    config = dict(manifest["config"])
    station_order = manifest["station_order"]
    if not isinstance(station_order, list) or not station_order:
        raise ValueError(f"Invalid station_order in {manifest_path}")

    scaler = SplitScaler.load(scaler_path)
    splits: dict[str, list[StationSplitArrays]] = {
        split_name: [] for split_name in SPLIT_NAMES
    }

    with np.load(npz_path, allow_pickle=False) as npz:
        npz_keys = set(npz.files)
        for split_name in SPLIT_NAMES:
            for meta in station_order:
                station_idx = int(meta["station_idx"])
                site_id = str(meta["site_id"])
                station_name = str(meta["station_name"])
                prefix = f"{split_name}__{site_id}__"
                missing = [
                    f"{prefix}{field}"
                    for field in _ARRAY_FIELDS
                    if f"{prefix}{field}" not in npz_keys
                ]
                if missing:
                    raise KeyError(
                        f"Cached archive {npz_path} missing keys: {missing}"
                    )

                x_arr = np.ascontiguousarray(npz[f"{prefix}X"], dtype=np.float32)
                y_arr = np.ascontiguousarray(npz[f"{prefix}y"], dtype=np.float32)
                target_mask = np.ascontiguousarray(
                    npz[f"{prefix}target_mask"], dtype=bool
                )
                row_has_obs = np.ascontiguousarray(
                    npz[f"{prefix}row_has_obs"], dtype=bool
                )
                timestamps_ns = np.ascontiguousarray(
                    npz[f"{prefix}timestamps_ns"], dtype=np.int64
                )

                if x_arr.ndim != 2 or x_arr.shape[1] != len(feature_names):
                    raise ValueError(
                        f"Cached X shape {x_arr.shape} incompatible with {len(feature_names)} features"
                    )
                if y_arr.ndim != 2 or y_arr.shape[1] != len(scaler.target_columns):
                    raise ValueError(
                        f"Cached y shape {y_arr.shape} incompatible with {len(scaler.target_columns)} targets"
                    )

                y_anchor_key = f"{prefix}y_anchor"
                if y_anchor_key in npz_keys:
                    y_anchor: np.ndarray | None = np.ascontiguousarray(
                        npz[y_anchor_key], dtype=np.float32
                    )
                    if y_anchor.shape != y_arr.shape:
                        raise ValueError(
                            f"Cached y_anchor shape {y_anchor.shape} incompatible with y {y_arr.shape}"
                        )
                    if not np.isfinite(y_anchor).all():
                        raise ValueError(
                            f"Cached y_anchor for {site_id} split {split_name!r} contains non-finite values"
                        )
                else:
                    y_anchor = None

                splits[split_name].append(
                    StationSplitArrays(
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
                )

    return PreparedData(
        splits=splits,
        scaler=scaler,
        feature_names=feature_names,
        config=config,
    )


def prepare_or_load_data(
    dataset_dir: str | Path = "dataset",
    cache_dir: str | Path = "checkpoints/preprocessing",
    ffill_limit: int = DEFAULT_FFILL_LIMIT,
    include_missing_indicators: bool = True,
    force_rebuild: bool = False,
) -> PreparedData:
    """Load cached preprocessed splits if config matches, otherwise build & cache."""
    cache_path = Path(cache_dir)
    expected_config = _build_cache_config(
        ffill_limit=ffill_limit,
        include_missing_indicators=include_missing_indicators,
    )
    expected_features = get_feature_names(
        include_missing_indicators=include_missing_indicators
    )

    if not force_rebuild:
        try:
            loaded = load_prepared_data(cache_path)
            if (
                loaded.config == expected_config
                and loaded.feature_names == expected_features
            ):
                return loaded
        except (
            FileNotFoundError,
            KeyError,
            ValueError,
            OSError,
            json.JSONDecodeError,
            zipfile.BadZipFile,
        ):
            pass

    stations = load_all_stations(dataset_dir)
    splits, scaler, feature_names = preprocess_all_stations(
        stations=stations,
        ffill_limit=ffill_limit,
        include_missing_indicators=include_missing_indicators,
    )
    prepared = PreparedData(
        splits=splits,
        scaler=scaler,
        feature_names=feature_names,
        config=expected_config,
    )
    save_prepared_data(prepared, cache_path)
    return prepared


def create_dataloaders(
    prepared: PreparedData,
    seq_len: int = 24,
    batch_size: int = 256,
    val_batch_size: int | None = None,
    min_input_obs_ratio: float = 0.25,
    num_workers: int = 0,
    pin_memory: bool | None = None,
    seed: int = 42,
    eval_start_offset: int | None = None,
    residual_target: bool = False,
) -> dict[str, DataLoader[tuple[torch.Tensor, ...]]]:
    """Construct train/val/test PyTorch DataLoaders for any GA sequence length."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    eval_bs = batch_size if val_batch_size is None else int(val_batch_size)
    if eval_bs < 1:
        raise ValueError(f"val_batch_size must be >= 1, got {eval_bs}")
    if num_workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {num_workers}")

    use_pin_memory = (
        torch.cuda.is_available() if pin_memory is None else bool(pin_memory)
    )

    dataloaders: dict[str, DataLoader[tuple[torch.Tensor, ...]]] = {}
    for split_name in SPLIT_NAMES:
        if split_name not in prepared.splits:
            raise ValueError(f"PreparedData missing split {split_name!r}")

        dataset = AirQualityWindowDataset(
            station_arrays=prepared.splits[split_name],
            seq_len=seq_len,
            min_input_obs_ratio=min_input_obs_ratio,
            eval_start_offset=eval_start_offset,
            residual_target=residual_target,
        )

        is_train = split_name == "train"
        if is_train and len(dataset) > 0:
            generator = torch.Generator()
            generator.manual_seed(int(seed))
            dataloaders[split_name] = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=True,
                generator=generator,
                num_workers=num_workers,
                pin_memory=use_pin_memory,
                drop_last=False,
            )
        else:
            dataloaders[split_name] = DataLoader(
                dataset,
                batch_size=eval_bs,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=use_pin_memory,
                drop_last=False,
            )

    return dataloaders


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare, cache, and verify the CPCB hourly air quality splits."
    )
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default="dataset",
        help="Path to raw CPCB dataset directory (default: dataset)",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default="checkpoints/preprocessing",
        help="Directory for cached splits and scalers.json",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=24,
        help="Lookback window length in hours (default: 24)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Batch size for DataLoaders (default: 256)",
    )
    parser.add_argument(
        "--min-input-obs-ratio",
        type=float,
        default=0.25,
        help="Minimum fraction of observed hours in input window (default: 0.25)",
    )
    parser.add_argument(
        "--ffill-limit",
        type=int,
        default=DEFAULT_FFILL_LIMIT,
        help=f"Causal forward-fill gap limit in hours (default: {DEFAULT_FFILL_LIMIT})",
    )
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Force rebuilding preprocessing cache from raw CSVs",
    )
    parser.add_argument(
        "--residual-target",
        action="store_true",
        help="Return residual targets (delta_y, mask, y_anchor) from DataLoaders",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for data preparation, caching, and invariant verification."""
    args = _build_arg_parser().parse_args(argv)
    prepared = prepare_or_load_data(
        dataset_dir=args.dataset_dir,
        cache_dir=args.cache_dir,
        ffill_limit=args.ffill_limit,
        include_missing_indicators=True,
        force_rebuild=args.force_rebuild,
    )
    dataloaders = create_dataloaders(
        prepared=prepared,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        min_input_obs_ratio=args.min_input_obs_ratio,
        residual_target=args.residual_target,
    )

    print(
        f"Prepared features={len(prepared.feature_names)} "
        f"targets={len(prepared.scaler.target_columns)} "
        f"residual_target={args.residual_target} "
        f"cache_dir={args.cache_dir}"
    )

    for split_name in SPLIT_NAMES:
        loader = dataloaders[split_name]
        dataset = loader.dataset
        assert isinstance(dataset, AirQualityWindowDataset)
        invariants = dataset.verify_invariants()
        if not invariants["ok"]:
            raise RuntimeError(
                f"Invariant verification failed for split {split_name!r}: {invariants}"
            )
        raw_rows = sum(len(s.X) for s in prepared.splits[split_name])
        batch = next(iter(loader))
        if not all(torch.isfinite(tensor).all() for tensor in batch):
            raise RuntimeError(f"Non-finite values in sample batch for {split_name!r}")
        if args.residual_target:
            xb, dyb, mb, anc_b = batch
            batch_desc = (
                f"batch_shapes=(X={tuple(xb.shape)}, "
                f"delta_y={tuple(dyb.shape)}, mask={tuple(mb.shape)}, y_anchor={tuple(anc_b.shape)})"
            )
        else:
            xb, yb, mb = batch
            batch_desc = (
                f"batch_shapes=(X={tuple(xb.shape)}, "
                f"y={tuple(yb.shape)}, mask={tuple(mb.shape)})"
            )
        print(
            f"[{split_name}] raw_rows={raw_rows:,} windows={len(dataset):,} "
            f"batches={len(loader):,} {batch_desc} invariants={invariants}"
        )


if __name__ == "__main__":
    main()
