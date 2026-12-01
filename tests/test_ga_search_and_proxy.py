"""Unit and CUDA integration tests for GA search space, operators, and proxy evaluator."""

from __future__ import annotations

import math
import random
import unittest
from unittest import mock

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.data import (
    TARGET_COLUMNS,
    AirQualityWindowDataset,
    PreparedData,
    SplitScaler,
    StationSplitArrays,
)
from src.ga.proxy import GPUSplitCache, ProxyConfig, ProxyEvalResult, ProxyEvaluator
from src.ga.search_space import (
    DEFAULT_DROPOUT_CHOICES,
    DEFAULT_LR_CHOICES,
    Chromosome,
    SearchSpace,
    get_default_search_space,
    mutate_chromosome,
    sample_initial_population,
    sample_random_chromosome,
    tournament_selection,
    uniform_crossover,
)
from src.models import BaselineLSTM, LSTMCNNHybrid, build_model


def _make_station_split(
    station_idx: int,
    site_id: str,
    split_name: str,
    n_rows: int,
    n_features: int,
    start_ts: str,
    value_offset: float,
    blackout_slice: slice | None = None,
    learnable: bool = False,
    populate_y_anchor: bool = False,
) -> StationSplitArrays:
    """Create deterministic multi-station arrays with distinct station value offsets."""
    idx = pd.date_range(start=start_ts, periods=n_rows, freq="1h")
    timestamps_ns = idx.as_unit("ns").asi8.astype(np.int64)

    if learnable:
        rng = np.random.default_rng(1000 + station_idx + (0 if split_name == "train" else 100))
        x = rng.normal(loc=0.0, scale=1.0, size=(n_rows, n_features)).astype(np.float32)
        y = np.zeros((n_rows, len(TARGET_COLUMNS)), dtype=np.float32)
        for t in range(2, n_rows):
            y[t] = 0.7 * x[t - 1, : len(TARGET_COLUMNS)] + 0.3 * x[t - 2, : len(TARGET_COLUMNS)]
    else:
        t_grid = np.arange(n_rows, dtype=np.float32)[:, None]
        f_grid = np.arange(n_features, dtype=np.float32)[None, :]
        x = (value_offset + 0.01 * t_grid + 0.001 * f_grid).astype(np.float32)
        y = (value_offset + 0.1 * t_grid + 0.01 * np.arange(len(TARGET_COLUMNS), dtype=np.float32)[None, :]).astype(np.float32)

    target_mask = np.ones((n_rows, len(TARGET_COLUMNS)), dtype=bool)
    row_has_obs = np.ones(n_rows, dtype=bool)

    if blackout_slice is not None:
        target_mask[blackout_slice, :] = False
        row_has_obs[blackout_slice] = False
        y[blackout_slice, :] = 0.0

    y_anchor = (
        np.ascontiguousarray(0.5 * x[:, : len(TARGET_COLUMNS)], dtype=np.float32)
        if populate_y_anchor
        else None
    )

    return StationSplitArrays(
        station_idx=station_idx,
        site_id=site_id,
        station_name=f"Station {station_idx}",
        split_name=split_name,
        timestamps_ns=timestamps_ns,
        X=x,
        y=y,
        target_mask=target_mask,
        row_has_obs=row_has_obs,
        y_anchor=y_anchor,
    )


def _make_prepared_data(
    n_stations: int = 4,
    n_train: int = 160,
    n_val: int = 120,
    n_test: int = 72,
    n_features: int = 16,
    blackout_slice: slice | None = slice(40, 56),
    learnable: bool = False,
    populate_y_anchor: bool = False,
) -> PreparedData:
    train_stations: list[StationSplitArrays] = []
    val_stations: list[StationSplitArrays] = []
    test_stations: list[StationSplitArrays] = []

    for s_idx in range(n_stations):
        offset = float((s_idx + 1) * 100.0)
        site_id = f"site_{113 + s_idx}"
        train_stations.append(
            _make_station_split(
                s_idx,
                site_id,
                "train",
                n_train,
                n_features,
                "2020-01-01 00:00:00",
                offset,
                blackout_slice=blackout_slice,
                learnable=learnable,
                populate_y_anchor=populate_y_anchor,
            )
        )
        val_stations.append(
            _make_station_split(
                s_idx,
                site_id,
                "val",
                n_val,
                n_features,
                "2023-01-01 00:00:00",
                offset,
                blackout_slice=blackout_slice,
                learnable=learnable,
                populate_y_anchor=populate_y_anchor,
            )
        )
        test_stations.append(
            _make_station_split(
                s_idx,
                site_id,
                "test",
                n_test,
                n_features,
                "2025-01-01 00:00:00",
                offset,
                blackout_slice=None,
                learnable=learnable,
                populate_y_anchor=populate_y_anchor,
            )
        )

    scaler = SplitScaler(
        scaled_feature_columns=("f0",),
        target_columns=TARGET_COLUMNS,
        feature_medians=np.zeros(1, dtype=np.float32),
        feature_mean=np.zeros(1, dtype=np.float32),
        feature_scale=np.ones(1, dtype=np.float32),
        target_mean=np.zeros(len(TARGET_COLUMNS), dtype=np.float32),
        target_scale=np.ones(len(TARGET_COLUMNS), dtype=np.float32),
    )
    return PreparedData(
        splits={"train": train_stations, "val": val_stations, "test": test_stations},
        scaler=scaler,
        feature_names=tuple(f"f{i}" for i in range(n_features)),
        config={"synthetic": True},
    )


class TestGASearchSpaceAndOperators(unittest.TestCase):
    """Tests for Chromosome schema, SearchSpace bounds, and genetic operators."""

    def test_chromosome_validation_neutral_gene_exclusion_and_memo_keys(self) -> None:
        lstm_chrom = Chromosome(
            model_type="Baseline-LSTM",
            seq_len=24,
            hidden_size=128,
            num_layers=2,
            dropout=0.2,
            lr=1e-3,
        )
        self.assertEqual(lstm_chrom.model_type, "lstm")
        self.assertIsNone(lstm_chrom.conv_filters)
        self.assertIsNone(lstm_chrom.kernel_size)

        lstm_default_kwargs = lstm_chrom.to_model_kwargs()
        self.assertEqual(lstm_default_kwargs["input_dim"], 67)
        self.assertEqual(
            set(lstm_default_kwargs.keys()),
            {"input_dim", "output_dim", "hidden_size", "num_layers", "dropout"},
        )
        self.assertNotIn("skip_connection", lstm_default_kwargs)
        lstm_kwargs = lstm_chrom.to_model_kwargs(input_dim=43, output_dim=6)
        self.assertEqual(
            set(lstm_kwargs.keys()),
            {"input_dim", "output_dim", "hidden_size", "num_layers", "dropout"},
        )
        lstm_model = build_model(lstm_chrom.model_type, **lstm_kwargs)
        self.assertIsInstance(lstm_model, BaselineLSTM)
        self.assertEqual(tuple(lstm_model(torch.zeros(2, lstm_chrom.seq_len, 43)).shape), (2, 6))
        self.assertEqual(lstm_chrom.to_train_kwargs(), {"seq_len": 24, "lr": 1e-3})
        self.assertEqual(
            lstm_chrom.to_dict(),
            {
                "model_type": "lstm",
                "seq_len": 24,
                "hidden_size": 128,
                "num_layers": 2,
                "conv_filters": None,
                "kernel_size": None,
                "dropout": 0.2,
                "lr": 1e-3,
            },
        )

        cnn_chrom = Chromosome(
            model_type="LSTM-CNN",
            seq_len=12,
            hidden_size=96,
            num_layers=1,
            conv_filters=64,
            kernel_size=5,
            dropout=0.1,
            lr=3e-4,
        )
        self.assertEqual(cnn_chrom.model_type, "lstm_cnn")
        cnn_default_kwargs = cnn_chrom.to_model_kwargs()
        self.assertEqual(cnn_default_kwargs["input_dim"], 67)
        self.assertIs(cnn_default_kwargs["skip_connection"], True)
        cnn_default_model = build_model(cnn_chrom.model_type, **cnn_default_kwargs)
        self.assertIsInstance(cnn_default_model, LSTMCNNHybrid)
        self.assertTrue(cnn_default_model.skip_connection)
        self.assertEqual(
            tuple(cnn_default_model(torch.zeros(2, cnn_chrom.seq_len, 67)).shape),
            (2, 6),
        )
        cnn_noskip_kwargs = cnn_chrom.to_model_kwargs(skip_connection=False)
        self.assertIs(cnn_noskip_kwargs["skip_connection"], False)
        with self.assertRaises(ValueError):
            cnn_chrom.to_model_kwargs(skip_connection="yes")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            lstm_chrom.to_model_kwargs(skip_connection="yes")  # type: ignore[arg-type]

        cnn_kwargs = cnn_chrom.to_model_kwargs(input_dim=43, output_dim=6)
        cnn_model = build_model(cnn_chrom.model_type, **cnn_kwargs)
        self.assertIsInstance(cnn_model, LSTMCNNHybrid)
        self.assertEqual(tuple(cnn_model(torch.zeros(2, cnn_chrom.seq_len, 43)).shape), (2, 6))

        sp_lstm_default = get_default_search_space("lstm")
        sp_cnn_default = get_default_search_space("lstm_cnn")
        self.assertFalse(
            sp_cnn_default.contains(
                Chromosome(
                    model_type="lstm_cnn",
                    seq_len=12,
                    hidden_size=96,
                    num_layers=1,
                    conv_filters=64,
                    kernel_size=5,
                    dropout=0.0,
                    lr=1e-4,
                )
            )
        )
        self.assertTrue(
            sp_cnn_default.contains(
                Chromosome(
                    model_type="lstm_cnn",
                    seq_len=12,
                    hidden_size=96,
                    num_layers=1,
                    conv_filters=64,
                    kernel_size=5,
                    dropout=0.15,
                    lr=3e-4,
                )
            )
        )
        self.assertFalse(
            sp_lstm_default.contains(
                Chromosome(
                    model_type="lstm",
                    seq_len=24,
                    hidden_size=128,
                    num_layers=2,
                    dropout=0.1,
                    lr=5e-3,
                )
            )
        )

        # Neutral Conv1D genes must be rejected for LSTM chromosomes and SearchSpace.
        with self.assertRaises(ValueError):
            Chromosome("lstm", seq_len=24, hidden_size=128, num_layers=2, conv_filters=64)
        with self.assertRaises(ValueError):
            Chromosome("lstm", seq_len=24, hidden_size=128, num_layers=2, kernel_size=3)
        with self.assertRaises(ValueError):
            SearchSpace(model_type="lstm", conv_filters_choices=(32, 64))
        with self.assertRaises(ValueError):
            SearchSpace(model_type="lstm", kernel_size_choices=(3, 5))

        # LSTM-CNN requires valid positive integer Conv1D genes.
        for bad_conv in (None, 0, -4, True, 32.5):
            with self.assertRaises(ValueError):
                Chromosome(
                    "lstm_cnn",
                    seq_len=24,
                    hidden_size=128,
                    num_layers=2,
                    conv_filters=bad_conv,  # type: ignore[arg-type]
                    kernel_size=3,
                )
        for bad_kernel in (None, 0, -1, False, 3.0):
            with self.assertRaises(ValueError):
                Chromosome(
                    "lstm_cnn",
                    seq_len=24,
                    hidden_size=128,
                    num_layers=2,
                    conv_filters=32,
                    kernel_size=bad_kernel,  # type: ignore[arg-type]
                )

        # Invalid core hyperparameters and bool coercion traps must raise ValueError.
        invalid_cases = [
            {"seq_len": 0},
            {"seq_len": True},
            {"hidden_size": 0},
            {"hidden_size": 64.5},
            {"num_layers": 0},
            {"dropout": -0.1},
            {"dropout": 1.0},
            {"dropout": float("nan")},
            {"dropout": False},
            {"lr": 0.0},
            {"lr": -1e-3},
            {"lr": float("inf")},
            {"lr": True},
        ]
        for overrides in invalid_cases:
            base = {
                "model_type": "lstm",
                "seq_len": 24,
                "hidden_size": 128,
                "num_layers": 2,
                "dropout": 0.2,
                "lr": 1e-3,
            }
            base.update(overrides)
            with self.assertRaises(ValueError):
                Chromosome(**base)

        # Identical LSTM genes produce identical hashable memo_key() tuples.
        lstm_alias = Chromosome(
            model_type="lstm",
            seq_len=24,
            hidden_size=128,
            num_layers=2,
            dropout=0.2,
            lr=1e-3,
        )
        self.assertEqual(lstm_chrom.memo_key(), lstm_alias.memo_key())
        self.assertEqual(len({lstm_chrom.memo_key(), lstm_alias.memo_key()}), 1)

    def test_genetic_operators_validity_and_selection_pressure(self) -> None:
        rng = random.Random(123)
        self.assertEqual(DEFAULT_DROPOUT_CHOICES, (0.15, 0.2, 0.3, 0.4))
        self.assertEqual(DEFAULT_LR_CHOICES, (0.0003, 0.0005, 0.001, 0.0015))
        sp_lstm = get_default_search_space("lstm")
        sp_cnn = get_default_search_space("lstm_cnn")
        self.assertEqual(sp_lstm.domain_size(), 1200)
        self.assertEqual(sp_cnn.domain_size(), 14400)

        self.assertEqual(sp_lstm.active_genes(), ("seq_len", "hidden_size", "num_layers", "dropout", "lr"))
        self.assertEqual(
            sp_cnn.active_genes(),
            ("seq_len", "hidden_size", "num_layers", "conv_filters", "kernel_size", "dropout", "lr"),
        )

        pop_lstm = sample_initial_population(sp_lstm, 15, rng=rng, unique=True)
        self.assertEqual(len(pop_lstm), 15)
        self.assertEqual(len({c.memo_key() for c in pop_lstm}), 15)
        self.assertTrue(all(sp_lstm.contains(c) for c in pop_lstm))

        # Tiny domain fallback when requested N > domain_size (2 * 2 = 4).
        tiny_space = SearchSpace(
            model_type="lstm",
            seq_len_choices=(12, 24),
            hidden_size_choices=(64, 128),
            num_layers_choices=(1,),
            dropout_choices=(0.1,),
            lr_choices=(1e-3,),
        )
        self.assertEqual(tiny_space.domain_size(), 4)
        oversized_pop = sample_initial_population(tiny_space, 9, rng=rng, unique=True)
        self.assertEqual(len(oversized_pop), 9)
        self.assertTrue(all(tiny_space.contains(c) for c in oversized_pop))
        self.assertLessEqual(len({c.memo_key() for c in oversized_pop}), 4)

        # Tournament selection pressure + k > len(pop) + NaN immunity.
        pop_small = sample_initial_population(sp_cnn, 4, rng=rng, unique=True)
        fitnesses = [0.50, 0.10, 0.90, float("nan")]
        wins = [tournament_selection(pop_small, fitnesses, k=8, rng=rng) for _ in range(40)]
        self.assertFalse(any(w.memo_key() == pop_small[3].memo_key() for w in wins))
        best_count = sum(1 for w in wins if w.memo_key() == pop_small[1].memo_key())
        self.assertGreater(best_count, 25)

        # Uniform crossover preserves parent genes and raises on mismatched model_type.
        pa = Chromosome("lstm_cnn", seq_len=12, hidden_size=64, num_layers=1, conv_filters=32, kernel_size=3, dropout=0.15, lr=3e-4)
        pb = Chromosome("lstm_cnn", seq_len=48, hidden_size=256, num_layers=3, conv_filters=128, kernel_size=7, dropout=0.4, lr=1.5e-3)
        child = uniform_crossover(pa, pb, rng=rng, crossover_rate=1.0)
        self.assertTrue(sp_cnn.contains(child))
        for gene in sp_cnn.active_genes():
            self.assertIn(getattr(child, gene), (getattr(pa, gene), getattr(pb, gene)))
        self.assertEqual(uniform_crossover(pa, pb, rng=rng, crossover_rate=0.0), pa)

        with self.assertRaises(ValueError):
            uniform_crossover(pop_lstm[0], pa, rng=rng)

        # Mutation stays in bounds and strictly modifies every >1-choice gene at rate=1.0.
        mutated_all = mutate_chromosome(pa, sp_cnn, rng=rng, mutation_rate=1.0)
        self.assertTrue(sp_cnn.contains(mutated_all))
        for gene in sp_cnn.active_genes():
            self.assertNotEqual(getattr(mutated_all, gene), getattr(pa, gene))

        self.assertEqual(mutate_chromosome(pa, sp_cnn, rng=rng, mutation_rate=0.0), pa)
        with self.assertRaises(ValueError):
            mutate_chromosome(pop_lstm[0], sp_cnn, rng=rng)

        # Determinism under explicit rng seeding.
        c_a = sample_random_chromosome(sp_cnn, random.Random(99))
        c_b = sample_random_chromosome(sp_cnn, random.Random(99))
        self.assertEqual(c_a, c_b)


class TestGPUSplitCacheAndProxyEvaluator(unittest.TestCase):
    """Tests for GPUSplitCache window parity, strided validation, determinism, and recovery."""

    def test_proxy_config_calibrated_defaults_and_validation(self) -> None:
        cfg = ProxyConfig()
        self.assertEqual(cfg.epochs, 6)
        self.assertEqual(cfg.train_steps_per_epoch, 80)
        self.assertAlmostEqual(cfg.weight_decay, 1e-3, places=12)
        self.assertEqual(cfg.lr_patience, 1)
        self.assertAlmostEqual(cfg.eta_min, 1e-5, places=12)
        self.assertAlmostEqual(cfg.huber_beta, 0.5, places=12)
        self.assertEqual(cfg.target_mode, "residual")

        cfg_abs = ProxyConfig(target_mode=" ABSOLUTE ")
        self.assertEqual(cfg_abs.target_mode, "absolute")

        with self.assertRaises(ValueError):
            ProxyConfig(eta_min=-1e-6)
        with self.assertRaises(ValueError):
            ProxyConfig(huber_beta=0.0)
        with self.assertRaises(ValueError):
            ProxyConfig(huber_beta=-0.5)
        with self.assertRaises(ValueError):
            ProxyConfig(target_mode="unknown")

    def test_gpu_split_cache_matches_dataset_windows_and_aligned_val(self) -> None:
        prepared = _make_prepared_data(
            n_stations=4,
            n_train=160,
            n_val=120,
            n_test=72,
            n_features=16,
            blackout_slice=slice(40, 56),
            learnable=False,
        )
        cache = GPUSplitCache(
            prepared,
            device="cpu",
            min_input_obs_ratio=0.25,
            val_eval_start_offset=24,
        )

        # Test split must not be cached inside GPUSplitCache.
        with self.assertRaises(ValueError):
            cache.get_split_indices("test", 12)

        for seq_len in (12, 24):
            for split_name in ("train", "val"):
                eval_offset = 24 if split_name == "val" else None
                ds = AirQualityWindowDataset(
                    prepared.splits[split_name],
                    seq_len=seq_len,
                    min_input_obs_ratio=0.25,
                    eval_start_offset=eval_offset,
                )
                cached_gt = cache.get_split_indices(split_name, seq_len)
                self.assertEqual(int(cached_gt.numel()), len(ds))
                # Repeated calls return identical cached tensor object.
                self.assertIs(cached_gt, cache.get_split_indices(split_name, seq_len))

                xb_c, yb_c, mb_c = cache.gather_batch(split_name, cached_gt, seq_len)
                ref_x = torch.stack([ds[i][0] for i in range(len(ds))], dim=0)
                ref_y = torch.stack([ds[i][1] for i in range(len(ds))], dim=0)
                ref_m = torch.stack([ds[i][2] for i in range(len(ds))], dim=0)

                self.assertTrue(torch.equal(xb_c, ref_x))
                self.assertTrue(torch.equal(yb_c, ref_y))
                self.assertTrue(torch.equal(mb_c, ref_m))

                # Ensure every window stays within a single station regime (no cross-station smear).
                row_station_min = xb_c[:, :, 0].min(dim=1).values
                row_station_max = xb_c[:, :, 0].max(dim=1).values
                self.assertTrue(torch.all((row_station_max - row_station_min) < 5.0))

        # Verify blackout rows [40..56) were excluded from target indices.
        val_ds_blackout = AirQualityWindowDataset(
            prepared.splits["val"], seq_len=12, min_input_obs_ratio=0.25, eval_start_offset=24
        )
        self.assertFalse(
            np.isin(val_ds_blackout.sample_target_idx, np.arange(40, 56)).any()
        )
        cache.release()
        with self.assertRaises(RuntimeError):
            cache.get_split_indices("train", 12)

        # Residual 4-tuple parity against AirQualityWindowDataset(..., residual_target=True)
        # for BOTH y_anchor=None fallback and explicit distinct y_anchor.
        for populate_anchor in (False, True):
            res_prepared = _make_prepared_data(
                n_stations=4,
                n_train=160,
                n_val=120,
                n_test=72,
                n_features=16,
                blackout_slice=slice(40, 56),
                learnable=False,
                populate_y_anchor=populate_anchor,
            )
            res_cache = GPUSplitCache(
                res_prepared,
                device="cpu",
                min_input_obs_ratio=0.25,
                val_eval_start_offset=24,
                residual_target=True,
            )
            for seq_len in (12, 24):
                for split_name in ("train", "val"):
                    eval_offset = 24 if split_name == "val" else None
                    ds_res = AirQualityWindowDataset(
                        res_prepared.splits[split_name],
                        seq_len=seq_len,
                        min_input_obs_ratio=0.25,
                        eval_start_offset=eval_offset,
                        residual_target=True,
                    )
                    gt_res = res_cache.get_split_indices(split_name, seq_len)
                    xb_r, dy_r, mb_r, anc_r = res_cache.gather_batch(
                        split_name, gt_res, seq_len
                    )
                    ref_xr = torch.stack([ds_res[i][0] for i in range(len(ds_res))], dim=0)
                    ref_dy = torch.stack([ds_res[i][1] for i in range(len(ds_res))], dim=0)
                    ref_mr = torch.stack([ds_res[i][2] for i in range(len(ds_res))], dim=0)
                    ref_anc = torch.stack([ds_res[i][3] for i in range(len(ds_res))], dim=0)

                    self.assertTrue(torch.equal(xb_r, ref_xr))
                    self.assertTrue(torch.equal(dy_r, ref_dy))
                    self.assertTrue(torch.equal(mb_r, ref_mr))
                    self.assertTrue(torch.equal(anc_r, ref_anc))

            # Explicit residual_target kwarg override and invalid index/flag guards.
            gt_val = res_cache.get_split_indices("val", 12)
            self.assertEqual(len(res_cache.gather_batch("val", gt_val, 12, residual_target=False)), 3)
            with self.assertRaises(ValueError):
                res_cache.gather_batch("val", gt_val, 12, residual_target="yes")  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                res_cache.gather_batch("val", torch.tensor([0], dtype=torch.long), 12)
            res_cache.release()

        # Aligned val_eval_start_offset=24 on continuous val yields identical target timestamps/targets across seq_len=12 and 24.
        aligned_prepared = _make_prepared_data(
            n_stations=4,
            n_train=160,
            n_val=120,
            n_test=72,
            n_features=16,
            blackout_slice=None,
            learnable=False,
        )
        aligned_cache = GPUSplitCache(
            aligned_prepared,
            device="cpu",
            min_input_obs_ratio=0.25,
            val_eval_start_offset=24,
        )
        val_ds_12 = AirQualityWindowDataset(
            aligned_prepared.splits["val"], seq_len=12, min_input_obs_ratio=0.25, eval_start_offset=24
        )
        val_ds_24 = AirQualityWindowDataset(
            aligned_prepared.splits["val"], seq_len=24, min_input_obs_ratio=0.25, eval_start_offset=24
        )
        self.assertTrue(
            np.array_equal(
                val_ds_12.sample_target_timestamps_ns,
                val_ds_24.sample_target_timestamps_ns,
            )
        )
        gt_12 = aligned_cache.get_split_indices("val", 12)
        gt_24 = aligned_cache.get_split_indices("val", 24)
        _, y12, m12 = aligned_cache.gather_batch("val", gt_12, 12)
        _, y24, m24 = aligned_cache.gather_batch("val", gt_24, 24)
        self.assertTrue(torch.equal(y12, y24))
        self.assertTrue(torch.equal(m12, m24))

        # Stratified strided validation covers ALL 4 stations evenly.
        val_stride = 6
        strided_gt = gt_24[::val_stride]
        _, y_strided, _ = aligned_cache.gather_batch("val", strided_gt, 24)
        covered_station_buckets = {int(round(val / 100.0)) for val in y_strided[:, 0].tolist()}
        self.assertEqual(covered_station_buckets, {1, 2, 3, 4})

        aligned_cache.release()

    def test_proxy_evaluator_huber_parity_and_cosine_scheduler(self) -> None:
        prepared = _make_prepared_data(
            n_stations=3,
            n_train=160,
            n_val=120,
            n_test=64,
            n_features=12,
            blackout_slice=slice(40, 48),
            learnable=True,
            populate_y_anchor=True,
        )
        cfg = ProxyConfig(
            epochs=4,
            batch_size=32,
            val_batch_size=48,
            train_steps_per_epoch=4,
            val_stride=3,
            val_eval_start_offset=24,
            weight_decay=1e-3,
            eta_min=1e-5,
            huber_beta=0.5,
            target_mode="residual",
            use_amp=False,
            seed=42,
        )
        evaluator = ProxyEvaluator(prepared=prepared, config=cfg, device="cpu")
        chrom = Chromosome(
            model_type="lstm_cnn",
            seq_len=12,
            hidden_size=32,
            num_layers=1,
            conv_filters=16,
            kernel_size=3,
            dropout=0.15,
            lr=1e-3,
        )

        # Exact float64 _evaluate_val parity against manual SmoothL1Loss(beta=0.5) on delta_y.
        model = build_model(
            chrom.model_type,
            **chrom.to_model_kwargs(input_dim=12, output_dim=len(TARGET_COLUMNS)),
        )
        val_gt = evaluator.cache.get_split_indices("val", chrom.seq_len)[:: cfg.val_stride]
        got_val_loss = evaluator._evaluate_val(
            model=model,
            val_gt=val_gt,
            seq_len=chrom.seq_len,
            device=torch.device("cpu"),
            amp_enabled=False,
        )
        xb_v, dy_v, mb_v, _ = evaluator.cache.gather_batch(
            "val", val_gt, chrom.seq_len, residual_target=True
        )
        model.eval()
        with torch.no_grad():
            preds_v = model(xb_v).float()
        elem_huber = nn.SmoothL1Loss(beta=cfg.huber_beta, reduction="none")(
            preds_v, dy_v.float()
        )
        expected_val_loss = float(
            (elem_huber * mb_v.float()).sum(dtype=torch.float64).item()
            / mb_v.float().sum(dtype=torch.float64).item()
        )
        self.assertAlmostEqual(got_val_loss, expected_val_loss, places=12)

        # Verify CosineAnnealingLR steps once per epoch down to min(eta_min, chrom.lr).
        step_lrs: list[float] = []
        scheduler_kwargs: list[dict[str, float | int]] = []
        orig_cosine = torch.optim.lr_scheduler.CosineAnnealingLR

        def _tracked_cosine(
            opt: torch.optim.Optimizer, T_max: int, eta_min: float = 0.0
        ) -> torch.optim.lr_scheduler.CosineAnnealingLR:
            scheduler_kwargs.append({"T_max": T_max, "eta_min": eta_min})
            sched = orig_cosine(opt, T_max=T_max, eta_min=eta_min)
            orig_step = sched.step

            def _step(*args: object, **kwargs: object) -> None:
                self.assertEqual(args, ())
                self.assertEqual(kwargs, {})
                orig_step()
                step_lrs.append(float(opt.param_groups[0]["lr"]))

            sched.step = _step  # type: ignore[method-assign]
            return sched

        with mock.patch("torch.optim.lr_scheduler.CosineAnnealingLR", side_effect=_tracked_cosine):
            res = evaluator.evaluate(chrom)

        self.assertEqual(res.status, "ok")
        self.assertEqual(scheduler_kwargs, [{"T_max": cfg.epochs, "eta_min": cfg.eta_min}])
        self.assertEqual(len(step_lrs), cfg.epochs)
        self.assertGreater(step_lrs[0], step_lrs[-1])
        self.assertAlmostEqual(step_lrs[-1], cfg.eta_min, places=12)

        # When lr < cfg.eta_min, effective_eta_min clamps to chromosome.lr.
        step_lrs.clear()
        scheduler_kwargs.clear()
        low_lr_cfg = ProxyConfig(
            epochs=2,
            batch_size=32,
            val_batch_size=48,
            train_steps_per_epoch=2,
            val_stride=3,
            val_eval_start_offset=24,
            eta_min=5e-4,
            use_amp=False,
            seed=42,
        )
        low_lr_eval = ProxyEvaluator(cache=evaluator.cache, config=low_lr_cfg)
        low_lr_chrom = Chromosome(
            model_type="lstm",
            seq_len=12,
            hidden_size=32,
            num_layers=1,
            dropout=0.2,
            lr=3e-4,
        )
        with mock.patch("torch.optim.lr_scheduler.CosineAnnealingLR", side_effect=_tracked_cosine):
            low_res = low_lr_eval.evaluate(low_lr_chrom)
        self.assertEqual(low_res.status, "ok")
        self.assertEqual(scheduler_kwargs, [{"T_max": 2, "eta_min": 3e-4}])
        self.assertAlmostEqual(step_lrs[-1], 3e-4, places=12)

        # target_mode="absolute" evaluates Huber loss against raw yb rather than delta_y,
        # and an external cache with residual_target=False still respects ProxyConfig(target_mode="residual").
        abs_cfg = ProxyConfig(
            epochs=2,
            batch_size=32,
            val_batch_size=48,
            train_steps_per_epoch=2,
            val_stride=3,
            val_eval_start_offset=24,
            target_mode="absolute",
            use_amp=False,
            seed=42,
        )
        abs_eval = ProxyEvaluator(cache=evaluator.cache, config=abs_cfg)
        got_abs_val = abs_eval._evaluate_val(
            model=model,
            val_gt=val_gt,
            seq_len=chrom.seq_len,
            device=torch.device("cpu"),
            amp_enabled=False,
        )
        xb_a, yb_a, mb_a = evaluator.cache.gather_batch(
            "val", val_gt, chrom.seq_len, residual_target=False
        )
        with torch.no_grad():
            preds_a = model(xb_a).float()
        expected_abs_val = float(
            (nn.SmoothL1Loss(beta=abs_cfg.huber_beta, reduction="none")(preds_a, yb_a.float()) * mb_a.float())
            .sum(dtype=torch.float64)
            .item()
            / mb_a.float().sum(dtype=torch.float64).item()
        )
        self.assertAlmostEqual(got_abs_val, expected_abs_val, places=12)
        self.assertNotAlmostEqual(got_abs_val, got_val_loss, places=4)

        ext_cache_abs_default = GPUSplitCache(
            prepared,
            device="cpu",
            min_input_obs_ratio=cfg.min_input_obs_ratio,
            val_eval_start_offset=cfg.val_eval_start_offset,
            residual_target=False,
        )
        ext_res_eval = ProxyEvaluator(cache=ext_cache_abs_default, config=cfg)
        ext_res_out = ext_res_eval.evaluate(chrom)
        self.assertEqual(ext_res_out.status, "ok")
        self.assertAlmostEqual(ext_res_out.val_loss, res.val_loss, places=12)
        ext_cache_abs_default.release()

        evaluator.release()

    def test_proxy_evaluator_determinism_cuda_amp_and_nan_oom_recovery(self) -> None:
        prepared = _make_prepared_data(
            n_stations=3,
            n_train=220,
            n_val=140,
            n_test=64,
            n_features=12,
            blackout_slice=slice(60, 68),
            learnable=True,
            populate_y_anchor=True,
        )

        # CPU determinism check.
        cpu_cfg = ProxyConfig(
            epochs=2,
            batch_size=32,
            val_batch_size=64,
            train_steps_per_epoch=6,
            val_stride=3,
            val_eval_start_offset=24,
            use_amp=False,
            seed=42,
        )
        cpu_eval = ProxyEvaluator(prepared=prepared, config=cpu_cfg, device="cpu")
        chrom_cnn = Chromosome(
            model_type="lstm_cnn",
            seq_len=12,
            hidden_size=32,
            num_layers=1,
            conv_filters=16,
            kernel_size=3,
            dropout=0.15,
            lr=1.5e-3,
        )
        res_1 = cpu_eval.evaluate(chrom_cnn)
        res_2 = cpu_eval.evaluate(chrom_cnn)
        self.assertEqual(res_1.status, "ok")
        self.assertIsNone(res_1.error)
        self.assertEqual((res_1.val_loss, res_1.best_epoch, res_1.status), (res_2.val_loss, res_2.best_epoch, res_2.status))
        self.assertTrue(math.isfinite(res_1.val_loss))

        # Simulated NaN loss returns finite penalty fitness without crashing.
        with mock.patch("src.ga.proxy.masked_huber_loss", return_value=torch.tensor(float("nan"))):
            nan_res = cpu_eval.evaluate(chrom_cnn)
        self.assertEqual(nan_res.status, "failed")
        self.assertEqual(nan_res.best_epoch, 0)
        self.assertEqual(nan_res.val_loss, cpu_cfg.penalty_val_loss)
        self.assertIsNotNone(nan_res.error)

        # Simulated CUDA OutOfMemoryError returns finite penalty fitness and keeps evaluator healthy.
        chrom_lstm = Chromosome(
            model_type="lstm",
            seq_len=12,
            hidden_size=32,
            num_layers=1,
            dropout=0.15,
            lr=1e-3,
        )

        class _OOMModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.dummy = nn.Parameter(torch.zeros(1))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory (simulated)")

        with mock.patch("src.ga.proxy.build_model", return_value=_OOMModel()):
            oom_res = cpu_eval.evaluate(chrom_lstm)
        self.assertEqual(oom_res.status, "failed")
        self.assertEqual(oom_res.best_epoch, 0)
        self.assertEqual(oom_res.val_loss, cpu_cfg.penalty_val_loss)
        self.assertIn("out of memory", (oom_res.error or "").lower())

        # Evaluator recovers cleanly on subsequent valid chromosome evaluation.
        post_oom_res = cpu_eval.evaluate(chrom_lstm)
        self.assertEqual(post_oom_res.status, "ok")
        self.assertTrue(math.isfinite(post_oom_res.val_loss))
        cpu_eval.release()

        # CUDA AMP determinism and actual loss reduction on learnable temporal target.
        if torch.cuda.is_available():
            cuda_cfg = ProxyConfig(
                epochs=4,
                batch_size=64,
                val_batch_size=128,
                train_steps_per_epoch=12,
                val_stride=2,
                val_eval_start_offset=24,
                use_amp=True,
                seed=42,
            )
            cuda_cache = GPUSplitCache(
                prepared,
                device="cuda",
                min_input_obs_ratio=0.25,
                val_eval_start_offset=24,
                residual_target=True,
            )
            cuda_eval = ProxyEvaluator(cuda_cache, config=cuda_cfg)

            # Measure untrained initial model loss on identical strided validation set.
            from src.train import set_seed

            set_seed(cuda_cfg.seed)
            init_model = build_model(
                chrom_cnn.model_type,
                **chrom_cnn.to_model_kwargs(input_dim=cuda_cache.input_dim, output_dim=cuda_cache.output_dim),
            ).to(cuda_cache.device)
            val_gt_strided = cuda_cache.get_split_indices("val", chrom_cnn.seq_len)[:: cuda_cfg.val_stride]
            init_val_loss = cuda_eval._evaluate_val(
                init_model,
                val_gt_strided,
                seq_len=chrom_cnn.seq_len,
                device=cuda_cache.device,
                amp_enabled=True,
            )
            del init_model

            cuda_r1 = cuda_eval.evaluate(chrom_cnn)
            cuda_r2 = cuda_eval.evaluate(chrom_cnn)
            self.assertIsInstance(cuda_r1, ProxyEvalResult)
            self.assertEqual(cuda_r1.status, "ok")
            self.assertEqual(
                (cuda_r1.val_loss, cuda_r1.best_epoch, cuda_r1.status),
                (cuda_r2.val_loss, cuda_r2.best_epoch, cuda_r2.status),
            )
            self.assertLess(cuda_r1.val_loss, init_val_loss)
            cuda_cache.release()


if __name__ == "__main__":
    unittest.main()
