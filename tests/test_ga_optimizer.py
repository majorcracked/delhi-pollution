"""Unit and integration tests for src.ga.optimizer and src.ga CLI."""

from __future__ import annotations

import csv
import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from src.data.constants import TARGET_COLUMNS
from src.data.pipeline import PreparedData, create_dataloaders
from src.data.preprocess import StationSplitArrays
from src.data.scaler import SplitScaler
from src.ga import (
    GA_CHECKPOINT_FILENAMES,
    GA_HISTORY_COLUMNS,
    Chromosome,
    GAConfig,
    GPUSplitCache,
    ProxyConfig,
    ProxyEvalResult,
    SearchSpace,
    retrain_best_chromosome,
    run_ga,
    run_ga_and_retrain,
    write_ga_history_csv,
)
from src.ga.__main__ import _build_arg_parser, main as ga_cli_main
from src.train import load_checkpoint


def _build_synthetic_prepared_data(
    *,
    n_stations: int = 3,
    n_rows_per_split: int = 120,
    n_features: int = 12,
    seed: int = 123,
) -> PreparedData:
    rng = np.random.default_rng(seed)
    feature_names = tuple(f"feat_{idx}" for idx in range(n_features))
    scaled_cols = feature_names[: len(TARGET_COLUMNS)]
    n_targets = len(TARGET_COLUMNS)

    scaler = SplitScaler(
        scaled_feature_columns=scaled_cols,
        target_columns=TARGET_COLUMNS,
        feature_medians=np.zeros(len(scaled_cols), dtype=np.float32),
        feature_mean=np.zeros(len(scaled_cols), dtype=np.float32),
        feature_scale=np.ones(len(scaled_cols), dtype=np.float32),
        target_mean=np.zeros(n_targets, dtype=np.float32),
        target_scale=np.ones(n_targets, dtype=np.float32),
    )

    base_ns = np.datetime64("2020-01-01T00:00:00", "ns").astype(np.int64)
    hour_ns = np.int64(3_600_000_000_000)

    splits: dict[str, list[StationSplitArrays]] = {}
    for split_offset, split_name in enumerate(("train", "val", "test")):
        station_list: list[StationSplitArrays] = []
        split_base = base_ns + np.int64(split_offset * n_rows_per_split) * hour_ns
        for st_idx in range(n_stations):
            X = rng.normal(0.0, 1.0, size=(n_rows_per_split, n_features)).astype(np.float32)
            y = (0.3 * X[:, :n_targets] + 0.05 * rng.normal(size=(n_rows_per_split, n_targets))).astype(
                np.float32
            )
            y_anchor = (0.25 * X[:, :n_targets]).astype(np.float32)
            target_mask = np.ones((n_rows_per_split, n_targets), dtype=bool)
            row_has_obs = np.ones(n_rows_per_split, dtype=bool)
            timestamps_ns = split_base + np.arange(n_rows_per_split, dtype=np.int64) * hour_ns
            station_list.append(
                StationSplitArrays(
                    station_idx=st_idx,
                    site_id=f"site_{100 + st_idx}",
                    station_name=f"Station {st_idx}",
                    split_name=split_name,
                    timestamps_ns=timestamps_ns,
                    X=X,
                    y=y,
                    y_anchor=y_anchor,
                    target_mask=target_mask,
                    row_has_obs=row_has_obs,
                )
            )
        splits[split_name] = station_list

    return PreparedData(
        splits=splits,
        scaler=scaler,
        feature_names=feature_names,
        config={"synthetic": True},
    )


class _DeterministicTrackingEvaluator:
    """Synthetic objective with a unique global optimum per model family."""

    def __init__(self, fail_keys: set[tuple[object, ...]] | None = None) -> None:
        self.call_count: int = 0
        self.called_keys: list[tuple[object, ...]] = []
        self.fail_keys: set[tuple[object, ...]] = fail_keys or set()

    def evaluate(self, chromosome: Chromosome) -> ProxyEvalResult:
        self.call_count += 1
        key = chromosome.memo_key()
        self.called_keys.append(key)
        if key in self.fail_keys:
            return ProxyEvalResult(
                val_loss=1e9,
                best_epoch=0,
                eval_time_s=0.015,
                status="failed",
                error="synthetic evaluation failure",
            )

        score = (
            0.10
            + ((chromosome.seq_len - 36) / 12.0) ** 2 * 0.02
            + ((chromosome.hidden_size - 192) / 64.0) ** 2 * 0.015
            + (chromosome.num_layers - 2) ** 2 * 0.01
            + (chromosome.dropout - 0.2) ** 2 * 0.15
            + (np.log10(chromosome.lr) - np.log10(1e-3)) ** 2 * 0.03
        )
        if chromosome.model_type == "lstm_cnn":
            assert chromosome.conv_filters is not None
            assert chromosome.kernel_size is not None
            score += ((chromosome.conv_filters - 96) / 32.0) ** 2 * 0.012
            score += ((chromosome.kernel_size - 5) / 2.0) ** 2 * 0.008

        return ProxyEvalResult(
            val_loss=float(round(score, 8)),
            best_epoch=2,
            eval_time_s=0.025,
            status="ok",
        )


def _row_chrom_key(row: dict[str, str]) -> tuple[object, ...]:
    conv = None if row["conv_filters"] == "" else int(row["conv_filters"])
    kernel = None if row["kernel_size"] == "" else int(row["kernel_size"])
    return (
        row["model_type"],
        int(row["seq_len"]),
        int(row["hidden_size"]),
        int(row["num_layers"]),
        conv,
        kernel,
        round(float(row["dropout"]), 8),
        round(float(row["lr"]), 10),
    )


class TestGAOptimizer(unittest.TestCase):
    def test_ga_config_and_csv_validation(self) -> None:
        with self.assertRaises(ValueError):
            GAConfig(population_size=0)
        with self.assertRaises(ValueError):
            GAConfig(iterations=0)
        with self.assertRaises(ValueError):
            GAConfig(population_size=4, elitism_count=5)
        with self.assertRaises(ValueError):
            GAConfig(elitism_count=-1)
        with self.assertRaises(ValueError):
            GAConfig(tournament_size=0)
        with self.assertRaises(ValueError):
            GAConfig(crossover_rate=1.2)
        with self.assertRaises(ValueError):
            GAConfig(mutation_rate=-0.1)

        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / "nested" / "history.csv"
            bad_row = {"model_type": "lstm"}
            with self.assertRaises(KeyError):
                write_ga_history_csv([bad_row], csv_path)

            valid_row = {
                "model_type": "lstm",
                "generation": 1,
                "individual_idx": 0,
                "eval_idx": 1,
                "seq_len": 24,
                "hidden_size": 128,
                "num_layers": 2,
                "conv_filters": None,
                "kernel_size": None,
                "dropout": 0.2,
                "lr": 1e-3,
                "val_loss": 0.15,
                "best_epoch": 2,
                "eval_time_s": 0.0,
                "cache_hit": "False",
                "is_best_in_gen": "True",
                "best_so_far_val_loss": 0.15,
                "status": "ok",
            }
            write_ga_history_csv([valid_row], csv_path)
            with csv_path.open("r", encoding="utf-8", newline="") as handle:
                parsed = list(csv.DictReader(handle))
            self.assertEqual(len(parsed), 1)
            self.assertEqual(parsed[0]["conv_filters"], "")
            self.assertEqual(parsed[0]["kernel_size"], "")
            self.assertEqual(parsed[0]["cache_hit"], "False")
            self.assertEqual(parsed[0]["is_best_in_gen"], "True")

    def test_ga_deterministic_convergence_memoization_elitism_and_csv_schema(self) -> None:
        ga_cfg = GAConfig(
            population_size=6,
            iterations=5,
            elitism_count=2,
            tournament_size=3,
            crossover_rate=0.8,
            mutation_rate=0.2,
            seed=17,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            for model_type in ("lstm", "lstm_cnn"):
                csv_a = tmp_root / f"{model_type}_a.csv"
                csv_b = tmp_root / f"{model_type}_b.csv"
                eval_a = _DeterministicTrackingEvaluator()
                eval_b = _DeterministicTrackingEvaluator()

                res_a = run_ga(
                    model_type=model_type,
                    evaluator=eval_a,
                    ga_config=ga_cfg,
                    history_csv_path=csv_a,
                    verbose=False,
                )
                res_b = run_ga(
                    model_type=model_type,
                    evaluator=eval_b,
                    ga_config=ga_cfg,
                    history_csv_path=csv_b,
                    verbose=False,
                )

                self.assertEqual(res_a.history_rows, res_b.history_rows)
                self.assertEqual(res_a.best_chromosome, res_b.best_chromosome)
                self.assertAlmostEqual(res_a.best_val_loss, res_b.best_val_loss, places=12)
                self.assertEqual(eval_a.call_count, res_a.unique_evals)
                self.assertEqual(eval_b.call_count, res_b.unique_evals)
                self.assertGreater(res_a.cache_hits, 0)
                self.assertEqual(res_a.unique_evals + res_a.cache_hits, 30)

                raw_lines = csv_a.read_text(encoding="utf-8").strip().splitlines()
                self.assertEqual(len(raw_lines), 31)
                self.assertEqual(tuple(raw_lines[0].split(",")), GA_HISTORY_COLUMNS)

                with csv_a.open("r", encoding="utf-8", newline="") as handle:
                    rows = list(csv.DictReader(handle))
                self.assertEqual(len(rows), 30)

                expected_pairs = [
                    (gen, ind) for gen in range(1, 6) for ind in range(6)
                ]
                actual_pairs = [
                    (int(r["generation"]), int(r["individual_idx"])) for r in rows
                ]
                self.assertEqual(actual_pairs, expected_pairs)
                self.assertEqual([int(r["eval_idx"]) for r in rows], list(range(1, 31)))

                for row in rows:
                    self.assertEqual(row["model_type"], model_type)
                    self.assertEqual(row["status"], "ok")
                    if model_type == "lstm":
                        self.assertEqual(row["conv_filters"], "")
                        self.assertEqual(row["kernel_size"], "")
                    else:
                        self.assertGreater(int(row["conv_filters"]), 0)
                        self.assertGreater(int(row["kernel_size"]), 0)
                    if row["cache_hit"] == "True":
                        self.assertEqual(float(row["eval_time_s"]), 0.0)
                    else:
                        self.assertGreater(float(row["eval_time_s"]), 0.0)

                best_so_far_seq = [float(r["best_so_far_val_loss"]) for r in rows]
                for prev, curr in zip(best_so_far_seq, best_so_far_seq[1:]):
                    self.assertLessEqual(curr, prev)
                self.assertAlmostEqual(best_so_far_seq[-1], res_a.best_val_loss, places=12)

                rows_by_gen = {
                    gen: [r for r in rows if int(r["generation"]) == gen]
                    for gen in range(1, 6)
                }
                for gen in range(1, 6):
                    gen_rows = rows_by_gen[gen]
                    winners = [r for r in gen_rows if r["is_best_in_gen"] == "True"]
                    self.assertEqual(len(winners), 1)
                    expected_winner = min(
                        gen_rows,
                        key=lambda r: (float(r["val_loss"]), int(r["individual_idx"])),
                    )
                    self.assertEqual(winners[0]["individual_idx"], expected_winner["individual_idx"])

                for gen in range(1, 5):
                    sorted_gen = sorted(
                        rows_by_gen[gen],
                        key=lambda r: (float(r["val_loss"]), int(r["individual_idx"])),
                    )
                    elite_keys = [_row_chrom_key(r) for r in sorted_gen[:2]]
                    next_gen_rows = rows_by_gen[gen + 1]
                    self.assertEqual(
                        [_row_chrom_key(next_gen_rows[0]), _row_chrom_key(next_gen_rows[1])],
                        elite_keys,
                    )
                    self.assertEqual(next_gen_rows[0]["cache_hit"], "True")
                    self.assertEqual(next_gen_rows[1]["cache_hit"], "True")
                    self.assertEqual(float(next_gen_rows[0]["eval_time_s"]), 0.0)
                    self.assertEqual(float(next_gen_rows[1]["eval_time_s"]), 0.0)

                gen1_best = min(float(r["val_loss"]) for r in rows_by_gen[1])
                self.assertLessEqual(res_a.best_val_loss, gen1_best)

    def test_ga_handles_occasional_failed_evaluations_and_all_failed_error(self) -> None:
        ga_cfg = GAConfig(
            population_size=4,
            iterations=3,
            elitism_count=1,
            tournament_size=2,
            seed=5,
        )

        class _PartialFailEvaluator:
            def __init__(self) -> None:
                self.calls = 0
                self.failed_keys: set[tuple[object, ...]] = set()

            def evaluate(self, chromosome: Chromosome) -> ProxyEvalResult:
                self.calls += 1
                if self.calls in {1, 3}:
                    self.failed_keys.add(chromosome.memo_key())
                    return ProxyEvalResult(
                        val_loss=1e9,
                        best_epoch=0,
                        eval_time_s=0.01,
                        status="failed",
                        error="simulated CUDA OOM",
                    )
                return ProxyEvalResult(
                    val_loss=0.12 + 0.001 * chromosome.seq_len,
                    best_epoch=2,
                    eval_time_s=0.02,
                    status="ok",
                )

        class _AllFailEvaluator:
            def evaluate(self, chromosome: Chromosome) -> ProxyEvalResult:
                return ProxyEvalResult(
                    val_loss=1e9,
                    best_epoch=0,
                    eval_time_s=0.01,
                    status="failed",
                    error="always failed",
                )

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            partial_csv = tmp_root / "partial_fail.csv"
            partial_eval = _PartialFailEvaluator()
            res = run_ga(
                "lstm",
                partial_eval,
                ga_cfg,
                history_csv_path=partial_csv,
                verbose=False,
            )

            with partial_csv.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))

            failed_rows = [r for r in rows if r["status"] == "failed"]
            ok_rows = [r for r in rows if r["status"] == "ok"]
            self.assertGreaterEqual(len(failed_rows), 2)
            self.assertGreater(len(ok_rows), 0)
            for row in failed_rows:
                self.assertEqual(float(row["val_loss"]), 1e9)
            self.assertNotIn(res.best_chromosome.memo_key(), partial_eval.failed_keys)
            self.assertLess(res.best_val_loss, 1.0)

            for gen in range(1, 4):
                gen_rows = [r for r in rows if int(r["generation"]) == gen]
                winners = [r for r in gen_rows if r["is_best_in_gen"] == "True"]
                self.assertEqual(len(winners), 1)
                self.assertEqual(winners[0]["status"], "ok")

            # Elite survivor entering generation 2 must be the best "ok" individual, never "failed".
            gen2_elite = [r for r in rows if int(r["generation"]) == 2 and int(r["individual_idx"]) == 0][0]
            self.assertEqual(gen2_elite["status"], "ok")

            all_fail_csv = tmp_root / "all_fail.csv"
            with self.assertRaises(RuntimeError):
                run_ga(
                    "lstm",
                    _AllFailEvaluator(),
                    ga_cfg,
                    history_csv_path=all_fail_csv,
                    verbose=False,
                )
            with all_fail_csv.open("r", encoding="utf-8", newline="") as handle:
                all_fail_rows = list(csv.DictReader(handle))
            self.assertEqual(len(all_fail_rows), 12)
            self.assertTrue(all(r["status"] == "failed" for r in all_fail_rows))

    def test_end_to_end_ga_and_full_retrain_respects_evolved_seq_len(self) -> None:
        synthetic_prepared = _build_synthetic_prepared_data(
            n_stations=3,
            n_rows_per_split=120,
            n_features=12,
            seed=99,
        )
        n_features = len(synthetic_prepared.feature_names)
        n_targets = len(synthetic_prepared.scaler.target_columns)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            ckpt_dir = tmp_root / "checkpoints"
            history_csv = tmp_root / "results" / "ga_history.csv"

            ga_cfg = GAConfig(
                population_size=3,
                iterations=2,
                elitism_count=1,
                tournament_size=2,
                seed=11,
            )
            proxy_cfg = ProxyConfig(
                epochs=1,
                batch_size=16,
                val_batch_size=16,
                train_steps_per_epoch=2,
                val_stride=1,
                val_eval_start_offset=48,
                use_amp=False,
                seed=11,
            )

            with mock.patch(
                "src.ga.optimizer.prepare_or_load_data",
                return_value=synthetic_prepared,
            ) as mock_prep:
                summary = run_ga_and_retrain(
                    models=("lstm", "lstm_cnn"),
                    checkpoint_dir=ckpt_dir,
                    history_csv_path=history_csv,
                    ga_config=ga_cfg,
                    proxy_config=proxy_cfg,
                    retrain_epochs=1,
                    retrain_patience=1,
                    retrain_lr_patience=1,
                    retrain_batch_size=16,
                    retrain_val_batch_size=16,
                    max_train_batches=2,
                    max_val_batches=1,
                    use_amp=False,
                    device="cpu",
                    verbose=False,
                )
                mock_prep.assert_called_once()

            self.assertTrue(history_csv.is_file())
            with history_csv.open("r", encoding="utf-8", newline="") as handle:
                csv_rows = list(csv.DictReader(handle))
            self.assertEqual(len(csv_rows), 12)
            self.assertEqual(tuple(csv_rows[0].keys()), GA_HISTORY_COLUMNS)
            self.assertEqual(
                sum(1 for r in csv_rows if r["model_type"] == "lstm"), 6
            )
            self.assertEqual(
                sum(1 for r in csv_rows if r["model_type"] == "lstm_cnn"), 6
            )

            summary_path = ckpt_dir / "ga_training_summary.json"
            self.assertTrue(summary_path.is_file())
            disk_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(disk_summary["input_dim"], n_features)
            self.assertEqual(disk_summary["output_dim"], n_targets)
            self.assertEqual(disk_summary["target_mode"], "residual")
            self.assertEqual(disk_summary["loss_type"], "huber")
            self.assertAlmostEqual(disk_summary["huber_beta"], 0.5)
            self.assertEqual(disk_summary["scheduler"], "CosineAnnealingLR")
            self.assertAlmostEqual(disk_summary["eta_min"], 1e-5)
            self.assertEqual(disk_summary["proxy_config"]["target_mode"], "residual")
            self.assertEqual(set(disk_summary["models"].keys()), {"lstm", "lstm_cnn"})
            self.assertEqual(summary, disk_summary)

            for model_key in ("lstm", "lstm_cnn"):
                ckpt_path = ckpt_dir / GA_CHECKPOINT_FILENAMES[model_key]
                self.assertTrue(ckpt_path.is_file())

                model_info = disk_summary["models"][model_key]
                best_chrom = Chromosome(**model_info["chromosome"])
                self.assertEqual(model_info["seq_len"], best_chrom.seq_len)
                self.assertEqual(model_info["target_mode"], "residual")
                self.assertIsInstance(model_info["best_val_mse"], float)
                self.assertTrue(math.isfinite(model_info["best_val_mse"]))

                reloaded, ckpt = load_checkpoint(ckpt_path, map_location="cpu")
                self.assertEqual(ckpt["target_mode"], "residual")
                self.assertEqual(ckpt["loss_type"], "huber")
                self.assertAlmostEqual(ckpt["huber_beta"], 0.5)
                self.assertIsInstance(ckpt["best_val_mse"], float)
                self.assertTrue(math.isfinite(ckpt["best_val_mse"]))
                self.assertEqual(ckpt["train_config"]["seq_len"], best_chrom.seq_len)
                self.assertAlmostEqual(ckpt["train_config"]["weight_decay"], 1e-3)
                self.assertEqual(ckpt["train_config"]["scheduler"], "CosineAnnealingLR")
                self.assertAlmostEqual(
                    ckpt["train_config"]["eta_min"], min(1e-5, best_chrom.lr)
                )
                self.assertEqual(ckpt["train_config"]["loss_type"], "huber")
                self.assertAlmostEqual(ckpt["train_config"]["huber_beta"], 0.5)
                self.assertEqual(ckpt["train_config"]["target_mode"], "residual")
                self.assertEqual(ckpt["train_config"]["lr_patience"], 1)
                self.assertEqual(
                    ckpt["train_config"]["ga_chromosome"], best_chrom.to_dict()
                )
                self.assertGreaterEqual(len(ckpt["history"]), 1)
                self.assertIn("train_mse", ckpt["history"][0])
                self.assertIn("val_mse", ckpt["history"][0])
                expected_model_kwargs = best_chrom.to_model_kwargs(
                    input_dim=n_features, output_dim=n_targets
                )
                self.assertEqual(ckpt["model_config"]["model_type"], best_chrom.model_type)
                for k, v in expected_model_kwargs.items():
                    self.assertEqual(ckpt["model_config"][k], v)
                if model_key == "lstm_cnn":
                    self.assertIs(ckpt["model_config"]["skip_connection"], True)

                with torch.no_grad():
                    out = reloaded(torch.randn(2, best_chrom.seq_len, n_features))
                self.assertEqual(tuple(out.shape), (2, n_targets))

            # Explicitly verify non-default seq_len=36/48 propagation via retrain_best_chromosome
            non_default_space_ckpt = ckpt_dir / "explicit_seq48_lstm.pt"
            chrom_48 = Chromosome(
                model_type="lstm",
                seq_len=48,
                hidden_size=64,
                num_layers=1,
                dropout=0.2,
                lr=1e-3,
            )
            retrain_res = retrain_best_chromosome(
                chromosome=chrom_48,
                prepared=synthetic_prepared,
                checkpoint_path=non_default_space_ckpt,
                epochs=1,
                patience=1,
                batch_size=16,
                val_batch_size=16,
                max_train_batches=2,
                max_val_batches=1,
                use_amp=False,
                proxy_val_loss=0.42,
                device="cpu",
                verbose=False,
            )
            self.assertEqual(retrain_res.checkpoint_path, non_default_space_ckpt)
            self.assertEqual(retrain_res.target_mode, "residual")
            self.assertIsInstance(retrain_res.best_val_mse, float)
            self.assertTrue(math.isfinite(retrain_res.best_val_mse))
            reloaded_48, ckpt_48 = load_checkpoint(non_default_space_ckpt, map_location="cpu")
            self.assertEqual(ckpt_48["target_mode"], "residual")
            self.assertEqual(ckpt_48["loss_type"], "huber")
            self.assertAlmostEqual(ckpt_48["huber_beta"], 0.5)
            self.assertIsInstance(ckpt_48["best_val_mse"], float)
            self.assertTrue(math.isfinite(ckpt_48["best_val_mse"]))
            self.assertEqual(ckpt_48["train_config"]["seq_len"], 48)
            self.assertIsNone(ckpt_48["train_config"]["lr_patience"])
            self.assertEqual(ckpt_48["train_config"]["scheduler"], "CosineAnnealingLR")
            self.assertAlmostEqual(ckpt_48["train_config"]["eta_min"], min(1e-5, chrom_48.lr))
            self.assertEqual(ckpt_48["train_config"]["target_mode"], "residual")
            self.assertAlmostEqual(ckpt_48["train_config"]["ga_proxy_val_loss"], 0.42)
            self.assertIn("train_mse", ckpt_48["history"][0])
            self.assertIn("val_mse", ckpt_48["history"][0])
            with torch.no_grad():
                self.assertEqual(
                    tuple(reloaded_48(torch.randn(2, 48, n_features)).shape),
                    (2, n_targets),
                )

            # Verify CLI parser defaults match Phase 3 calibrated values
            default_args = _build_arg_parser().parse_args([])
            self.assertEqual(default_args.population_size, 15)
            self.assertEqual(default_args.iterations, 15)
            self.assertEqual(default_args.proxy_epochs, 6)
            self.assertEqual(default_args.proxy_train_steps, 80)
            self.assertAlmostEqual(default_args.weight_decay, 1e-3)
            self.assertAlmostEqual(default_args.eta_min, 1e-5)
            self.assertAlmostEqual(default_args.huber_beta, 0.5)
            self.assertEqual(default_args.target_mode, "residual")
            self.assertIsNone(default_args.retrain_lr_patience)

            # Verify CLI runner invocation with --skip-retrain and v2.0 flags
            cli_ckpt_dir = tmp_root / "cli_ckpts"
            cli_csv = tmp_root / "cli_results" / "ga_history.csv"
            with mock.patch(
                "src.ga.optimizer.prepare_or_load_data",
                return_value=synthetic_prepared,
            ):
                stdout_buf = io.StringIO()
                with redirect_stdout(stdout_buf):
                    ga_cli_main(
                        [
                            "--models",
                            "lstm",
                            "--checkpoint-dir",
                            str(cli_ckpt_dir),
                            "--history-csv",
                            str(cli_csv),
                            "--population-size",
                            "2",
                            "--iterations",
                            "2",
                            "--elitism-count",
                            "1",
                            "--tournament-size",
                            "2",
                            "--proxy-epochs",
                            "1",
                            "--proxy-batch-size",
                            "16",
                            "--proxy-val-batch-size",
                            "16",
                            "--proxy-train-steps",
                            "2",
                            "--proxy-val-stride",
                            "1",
                            "--proxy-val-start-offset",
                            "48",
                            "--eta-min",
                            "0.00001",
                            "--huber-beta",
                            "0.5",
                            "--target-mode",
                            "residual",
                            "--skip-retrain",
                            "--device",
                            "cpu",
                            "--no-amp",
                        ]
                    )
            cli_output = stdout_buf.getvalue()
            self.assertIn("best_val_mse=None", cli_output)
            self.assertIn("target_mode=residual", cli_output)
            self.assertTrue(cli_csv.is_file())
            cli_summary = json.loads(
                (cli_ckpt_dir / "ga_training_summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(cli_summary["target_mode"], "residual")
            self.assertEqual(cli_summary["loss_type"], "huber")
            self.assertAlmostEqual(cli_summary["huber_beta"], 0.5)
            self.assertEqual(cli_summary["scheduler"], "CosineAnnealingLR")
            self.assertAlmostEqual(cli_summary["eta_min"], 1e-5)
            self.assertEqual(cli_summary["proxy_config"]["target_mode"], "residual")
            self.assertIsNone(cli_summary["models"]["lstm"]["checkpoint_path"])
            self.assertIsNone(cli_summary["models"]["lstm"]["best_val_mse"])
            self.assertEqual(cli_summary["models"]["lstm"]["target_mode"], "residual")
            self.assertIn("seq_len", cli_summary["models"]["lstm"])

    def test_y_anchor_and_residual_target_propagation_in_ga_and_retrain(self) -> None:
        base_prepared = _build_synthetic_prepared_data(
            n_stations=2,
            n_rows_per_split=96,
            n_features=12,
            seed=202,
        )
        shifted_splits = {
            split_name: [
                StationSplitArrays(
                    station_idx=st.station_idx,
                    site_id=st.site_id,
                    station_name=st.station_name,
                    split_name=st.split_name,
                    timestamps_ns=st.timestamps_ns,
                    X=st.X,
                    y=st.y,
                    y_anchor=(st.y_anchor + 2.5).astype(np.float32),
                    target_mask=st.target_mask,
                    row_has_obs=st.row_has_obs,
                )
                for st in stations
            ]
            for split_name, stations in base_prepared.splits.items()
        }
        shifted_prepared = PreparedData(
            splits=shifted_splits,
            scaler=base_prepared.scaler,
            feature_names=base_prepared.feature_names,
            config=base_prepared.config,
        )
        chrom = Chromosome(
            model_type="lstm_cnn",
            seq_len=24,
            hidden_size=64,
            num_layers=1,
            conv_filters=32,
            kernel_size=3,
            dropout=0.2,
            lr=3e-4,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            with mock.patch(
                "src.ga.optimizer.create_dataloaders", wraps=create_dataloaders
            ) as spy_loaders:
                res_base = retrain_best_chromosome(
                    chromosome=chrom,
                    prepared=base_prepared,
                    checkpoint_path=tmp_root / "base.pt",
                    epochs=1,
                    patience=1,
                    batch_size=16,
                    val_batch_size=16,
                    max_train_batches=2,
                    max_val_batches=1,
                    use_amp=False,
                    device="cpu",
                    verbose=False,
                    eta_min=1e-3,  # > chrom.lr (3e-4) to test clamping
                )
                self.assertTrue(spy_loaders.call_args.kwargs["residual_target"])

            res_shifted = retrain_best_chromosome(
                chromosome=chrom,
                prepared=shifted_prepared,
                checkpoint_path=tmp_root / "shifted.pt",
                epochs=1,
                patience=1,
                batch_size=16,
                val_batch_size=16,
                max_train_batches=2,
                max_val_batches=1,
                use_amp=False,
                device="cpu",
                verbose=False,
                eta_min=1e-3,
            )
            self.assertNotAlmostEqual(res_base.best_val_loss, res_shifted.best_val_loss, places=4)
            self.assertNotAlmostEqual(res_base.best_val_mse, res_shifted.best_val_mse, places=4)

            _, ckpt_base = load_checkpoint(tmp_root / "base.pt", map_location="cpu")
            self.assertAlmostEqual(ckpt_base["train_config"]["eta_min"], 3e-4)

            # Verify GPUSplitCache receives residual_target matching proxy_config.target_mode
            with (
                mock.patch(
                    "src.ga.optimizer.prepare_or_load_data",
                    return_value=base_prepared,
                ),
                mock.patch(
                    "src.ga.optimizer.GPUSplitCache", wraps=GPUSplitCache
                ) as spy_cache,
            ):
                run_ga_and_retrain(
                    models=("lstm",),
                    checkpoint_dir=tmp_root / "ga_ckpts",
                    history_csv_path=tmp_root / "ga_history.csv",
                    ga_config=GAConfig(
                        population_size=2,
                        iterations=1,
                        elitism_count=1,
                        tournament_size=2,
                        seed=7,
                    ),
                    proxy_config=ProxyConfig(
                        epochs=1,
                        batch_size=16,
                        val_batch_size=16,
                        train_steps_per_epoch=2,
                        val_stride=1,
                        val_eval_start_offset=24,
                        use_amp=False,
                        seed=7,
                        target_mode="residual",
                    ),
                    skip_retrain=True,
                    use_amp=False,
                    device="cpu",
                    verbose=False,
                )
                self.assertIs(spy_cache.call_args.kwargs["residual_target"], True)


if __name__ == "__main__":
    unittest.main()
