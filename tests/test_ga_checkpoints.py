"""Integration tests verifying persisted GA history, checkpoints, and validation inference."""

from __future__ import annotations

import csv
import json
import math
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data import (
    TARGET_COLUMNS,
    create_dataloaders,
    get_feature_names,
    prepare_or_load_data,
    reconstruct_residual_targets,
)
from src.ga import (
    DEFAULT_DROPOUT_CHOICES,
    DEFAULT_LR_CHOICES,
    GA_CHECKPOINT_FILENAMES,
    GA_HISTORY_COLUMNS,
    Chromosome,
    get_default_search_space,
)
from src.models import BaselineLSTM, LSTMCNNHybrid
from src.train import evaluate_epoch, load_checkpoint

_RESULTS_DIR = Path("results")
_HISTORY_CSV_PATH = _RESULTS_DIR / "ga_history.csv"
_CHECKPOINT_DIR = Path("checkpoints")
_SUMMARY_PATH = _CHECKPOINT_DIR / "ga_training_summary.json"
_DATASET_DIR = Path("dataset")
_PREPROC_CACHE_DIR = _CHECKPOINT_DIR / "preprocessing"

_MODEL_CLASSES: dict[str, type[torch.nn.Module]] = {
    "lstm": BaselineLSTM,
    "lstm_cnn": LSTMCNNHybrid,
}


class GACheckpointVerificationTests(unittest.TestCase):
    """Verify GA history CSV, retrained GA checkpoints, summary JSON, and val inference."""

    def _require_ga_artifacts(self) -> dict[str, Path]:
        ckpt_paths = {
            model_key: _CHECKPOINT_DIR / filename
            for model_key, filename in GA_CHECKPOINT_FILENAMES.items()
        }
        required = [_HISTORY_CSV_PATH, _SUMMARY_PATH, *ckpt_paths.values()]
        missing = [str(p) for p in required if not p.is_file()]
        if missing:
            self.skipTest(
                "Trained GA artifacts not present (gitignored locally until GA runs): "
                + ", ".join(missing)
            )
        return ckpt_paths

    def _require_val_data(self) -> None:
        has_dataset = _DATASET_DIR.is_dir()
        has_cache = (_PREPROC_CACHE_DIR / "manifest.json").is_file()
        if not has_dataset and not has_cache:
            self.skipTest(
                "Neither ./dataset nor checkpoints/preprocessing/manifest.json is present."
            )

    @staticmethod
    def _row_to_chromosome(row: pd.Series[Any]) -> Chromosome:
        model_type = str(row["model_type"])
        conv_raw = row["conv_filters"]
        kernel_raw = row["kernel_size"]
        conv_val = None if pd.isna(conv_raw) else int(conv_raw)
        kernel_val = None if pd.isna(kernel_raw) else int(kernel_raw)
        return Chromosome(
            model_type=model_type,
            seq_len=int(row["seq_len"]),
            hidden_size=int(row["hidden_size"]),
            num_layers=int(row["num_layers"]),
            conv_filters=conv_val,
            kernel_size=kernel_val,
            dropout=float(row["dropout"]),
            lr=float(row["lr"]),
        )

    def _winning_chromosome_from_df(
        self, model_df: pd.DataFrame, model_key: str
    ) -> tuple[Chromosome, float, int]:
        ok_df = model_df[
            (model_df["status"] == "ok") & np.isfinite(model_df["val_loss"].astype(float))
        ]
        self.assertGreater(
            len(ok_df),
            0,
            f"Expected at least one finite 'ok' evaluation for {model_key}.",
        )
        min_loss = float(ok_df["val_loss"].astype(float).min())
        best_row = ok_df[ok_df["val_loss"].astype(float) == min_loss].sort_values(
            "eval_idx"
        ).iloc[0]
        return (
            self._row_to_chromosome(best_row),
            float(best_row["val_loss"]),
            int(best_row["best_epoch"]),
        )

    def test_ga_history_csv_schema_completeness_and_invariants(self) -> None:
        self._require_ga_artifacts()

        with _HISTORY_CSV_PATH.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            self.assertEqual(tuple(reader.fieldnames or ()), GA_HISTORY_COLUMNS)
            raw_rows = list(reader)
        self.assertEqual(len(raw_rows), 450)
        for raw in raw_rows:
            if raw["model_type"] == "lstm":
                self.assertEqual(raw["conv_filters"], "")
                self.assertEqual(raw["kernel_size"], "")

        df = pd.read_csv(_HISTORY_CSV_PATH)
        self.assertEqual(tuple(df.columns), GA_HISTORY_COLUMNS)
        self.assertEqual(len(df), 450)
        self.assertEqual(set(df["model_type"].unique()), {"lstm", "lstm_cnn"})

        for model_key in ("lstm", "lstm_cnn"):
            sub = df[df["model_type"] == model_key].reset_index(drop=True)
            self.assertEqual(len(sub), 225)
            self.assertEqual(sub["eval_idx"].tolist(), list(range(1, 226)))

            space = get_default_search_space(model_key)
            self.assertEqual(space.dropout_choices, DEFAULT_DROPOUT_CHOICES)
            self.assertEqual(space.lr_choices, DEFAULT_LR_CHOICES)
            if model_key == "lstm":
                self.assertTrue(sub["conv_filters"].isna().all())
                self.assertTrue(sub["kernel_size"].isna().all())
            else:
                self.assertTrue(sub["conv_filters"].notna().all())
                self.assertTrue(sub["kernel_size"].notna().all())
                self.assertTrue(
                    sub["conv_filters"].map(lambda v: float(v).is_integer()).all()
                )
                self.assertTrue(
                    sub["kernel_size"].map(lambda v: float(v).is_integer()).all()
                )

            for _, row in sub.iterrows():
                chrom = self._row_to_chromosome(row)
                self.assertTrue(
                    space.contains(chrom),
                    f"Out-of-domain chromosome in ga_history.csv: {chrom}",
                )
                self.assertIn(row["status"], {"ok", "failed"})
                if bool(row["cache_hit"]):
                    self.assertEqual(float(row["eval_time_s"]), 0.0)
                if row["status"] == "ok":
                    self.assertTrue(math.isfinite(float(row["val_loss"])))
                    self.assertGreater(float(row["val_loss"]), 0.0)
                    self.assertGreaterEqual(int(row["best_epoch"]), 1)

            best_so_far = sub["best_so_far_val_loss"].astype(float).tolist()
            self.assertTrue(all(math.isfinite(val) for val in best_so_far))
            for prev, curr in zip(best_so_far, best_so_far[1:]):
                self.assertLessEqual(curr, prev + 1e-15)

            self.assertEqual(
                sorted(sub["generation"].unique().tolist()), list(range(1, 16))
            )
            for gen, gen_df in sub.groupby("generation", sort=True):
                self.assertEqual(
                    gen_df["individual_idx"].tolist(),
                    list(range(15)),
                    f"Incomplete individuals in {model_key} gen {gen}",
                )
                best_flags = gen_df["is_best_in_gen"].astype(bool)
                self.assertEqual(int(best_flags.sum()), 1)
                gen_best_row = gen_df[best_flags].iloc[0]
                if (gen_df["status"] == "ok").any():
                    ok_min = float(
                        gen_df[gen_df["status"] == "ok"]["val_loss"].astype(float).min()
                    )
                    self.assertEqual(gen_best_row["status"], "ok")
                    self.assertAlmostEqual(
                        float(gen_best_row["val_loss"]), ok_min, places=12
                    )

    def test_ga_checkpoints_match_history_winners_and_summary(self) -> None:
        ckpt_paths = self._require_ga_artifacts()
        df = pd.read_csv(_HISTORY_CSV_PATH)
        summary = json.loads(_SUMMARY_PATH.read_text(encoding="utf-8"))
        expected_input_dim = len(get_feature_names(include_missing_indicators=True))
        self.assertEqual(expected_input_dim, 67)

        self.assertEqual(summary.get("input_dim"), expected_input_dim)
        self.assertEqual(summary.get("output_dim"), 6)
        self.assertEqual(summary.get("target_mode"), "residual")
        self.assertEqual(summary.get("loss_type"), "huber")
        self.assertEqual(summary.get("huber_beta"), 0.5)
        self.assertEqual(summary.get("scheduler"), "CosineAnnealingLR")
        self.assertEqual(summary.get("eta_min"), 1e-5)
        self.assertEqual(set(summary.get("models", {}).keys()), {"lstm", "lstm_cnn"})
        self.assertEqual(summary["ga_config"]["population_size"], 15)
        self.assertEqual(summary["ga_config"]["iterations"], 15)
        self.assertEqual(summary["proxy_config"]["epochs"], 6)
        self.assertEqual(summary["proxy_config"]["train_steps_per_epoch"], 80)
        self.assertEqual(summary["proxy_config"]["weight_decay"], 1e-3)
        self.assertEqual(summary["proxy_config"]["eta_min"], 1e-5)
        self.assertEqual(summary["proxy_config"]["huber_beta"], 0.5)
        self.assertEqual(summary["proxy_config"]["target_mode"], "residual")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        for model_key, ckpt_path in ckpt_paths.items():
            sub = df[df["model_type"] == model_key]
            best_chrom, proxy_val_loss, proxy_best_epoch = (
                self._winning_chromosome_from_df(sub, model_key)
            )

            model, ckpt = load_checkpoint(ckpt_path, map_location=device)
            self.assertIs(type(model), _MODEL_CLASSES[model_key])
            self.assertFalse(model.training)

            expected_model_config = {
                "model_type": model_key,
                **best_chrom.to_model_kwargs(expected_input_dim, 6),
            }
            self.assertEqual(ckpt["model_config"], expected_model_config)
            if model_key == "lstm_cnn":
                self.assertIs(ckpt["model_config"].get("skip_connection"), True)
                self.assertIs(getattr(model, "skip_connection", False), True)

            train_cfg = ckpt["train_config"]
            self.assertEqual(int(train_cfg["seq_len"]), best_chrom.seq_len)
            self.assertAlmostEqual(float(train_cfg["lr"]), best_chrom.lr, places=12)
            self.assertEqual(train_cfg.get("weight_decay"), 1e-3)
            self.assertEqual(train_cfg.get("scheduler"), "CosineAnnealingLR")
            self.assertAlmostEqual(
                float(train_cfg.get("eta_min")),
                min(1e-5, best_chrom.lr),
                places=12,
            )
            self.assertEqual(train_cfg["ga_chromosome"], best_chrom.to_dict())
            self.assertEqual(len(ckpt["feature_names"]), expected_input_dim)
            self.assertEqual(ckpt["target_columns"], list(TARGET_COLUMNS))
            self.assertEqual(ckpt.get("target_mode"), "residual")
            self.assertEqual(ckpt.get("loss_type"), "huber")
            self.assertEqual(ckpt.get("huber_beta"), 0.5)

            history = ckpt["history"]
            self.assertIsInstance(history, list)
            self.assertGreaterEqual(len(history), 1)
            best_epoch = ckpt["best_epoch"]
            self.assertIsInstance(best_epoch, int)
            self.assertGreaterEqual(best_epoch, 1)
            self.assertLessEqual(best_epoch, len(history))

            max_lr = float(train_cfg["lr"])
            for entry in history:
                for metric_key in ("train_loss", "val_loss", "train_mse", "val_mse"):
                    self.assertTrue(
                        isinstance(entry[metric_key], float)
                        and math.isfinite(entry[metric_key])
                        and entry[metric_key] > 0.0,
                        f"Invalid {metric_key}={entry.get(metric_key)!r} in {model_key}",
                    )
                self.assertTrue(
                    isinstance(entry["lr"], float)
                    and math.isfinite(entry["lr"])
                    and 0.0 < entry["lr"] <= max_lr
                )

            best_val_loss = ckpt["best_val_loss"]
            self.assertIsInstance(best_val_loss, float)
            self.assertTrue(math.isfinite(best_val_loss) and best_val_loss > 0.0)
            self.assertLess(best_val_loss, 1.0)
            self.assertAlmostEqual(
                best_val_loss, history[best_epoch - 1]["val_loss"], places=7
            )

            best_val_mse = ckpt["best_val_mse"]
            self.assertIsInstance(best_val_mse, float)
            self.assertTrue(math.isfinite(best_val_mse) and best_val_mse > 0.0)
            self.assertLess(best_val_mse, 1.0)
            self.assertEqual(best_val_mse, history[best_epoch - 1]["val_mse"])

            model_summary = summary["models"][model_key]
            self.assertEqual(Path(model_summary["checkpoint_path"]), ckpt_path)
            self.assertEqual(model_summary["seq_len"], best_chrom.seq_len)
            self.assertEqual(model_summary["target_mode"], "residual")
            self.assertEqual(model_summary["chromosome"], best_chrom.to_dict())
            self.assertEqual(model_summary["model_config"], expected_model_config)
            self.assertEqual(model_summary["best_epoch"], best_epoch)
            self.assertAlmostEqual(
                model_summary["best_val_loss"], best_val_loss, places=7
            )
            self.assertAlmostEqual(
                model_summary["best_val_mse"], best_val_mse, places=7
            )
            self.assertAlmostEqual(
                model_summary["proxy_best_val_loss"], proxy_val_loss, places=7
            )
            self.assertEqual(model_summary["ga_stats"]["best_epoch"], proxy_best_epoch)
            self.assertEqual(len(model_summary["history"]), len(history))

    def test_reloaded_ga_models_infer_at_evolved_seq_len_on_real_validation(self) -> None:
        ckpt_paths = self._require_ga_artifacts()
        self._require_val_data()

        prepared = prepare_or_load_data(
            dataset_dir=_DATASET_DIR,
            cache_dir=_PREPROC_CACHE_DIR,
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp_enabled = device.type == "cuda"
        non_blocking = device.type == "cuda"

        loaders_by_seq_len: dict[
            int, dict[str, DataLoader[tuple[torch.Tensor, ...]]]
        ] = {}

        for model_key, ckpt_path in ckpt_paths.items():
            model, ckpt = load_checkpoint(ckpt_path, map_location=device)
            self.assertEqual(len(ckpt["feature_names"]), len(prepared.feature_names))
            self.assertEqual(
                tuple(ckpt["feature_names"]), tuple(prepared.feature_names)
            )
            seq_len = int(ckpt["train_config"]["seq_len"])
            if seq_len not in loaders_by_seq_len:
                loaders_by_seq_len[seq_len] = create_dataloaders(
                    prepared,
                    seq_len=seq_len,
                    batch_size=256,
                    val_batch_size=512,
                    residual_target=True,
                )
            val_loader = loaders_by_seq_len[seq_len]["val"]

            eval_metrics = evaluate_epoch(
                model,
                val_loader,
                device=device,
                use_amp=amp_enabled,
                max_batches=5,
                huber_beta=float(ckpt["huber_beta"]),
                return_metrics=True,
            )
            self.assertIsInstance(eval_metrics, dict)
            assert isinstance(eval_metrics, dict)
            for metric_key in ("huber_loss", "mse"):
                val = eval_metrics[metric_key]
                self.assertTrue(
                    math.isfinite(val) and 0.0 < val < 1.0,
                    f"Unexpected {metric_key}={val!r} for {model_key}",
                )

            model.eval()
            batches_checked = 0
            with torch.no_grad():
                for xb, dyb, mb, anc_b in val_loader:
                    self.assertEqual(xb.shape[1], seq_len)
                    self.assertEqual(xb.shape[2], len(prepared.feature_names))
                    xb_dev = xb.to(device, non_blocking=non_blocking)
                    anc_dev = anc_b.to(device, non_blocking=non_blocking)
                    with torch.amp.autocast(
                        device_type=device.type, enabled=amp_enabled
                    ):
                        delta_y_hat = model(xb_dev)

                    self.assertEqual(delta_y_hat.shape, (xb.shape[0], 6))
                    self.assertEqual(dyb.shape, (xb.shape[0], 6))
                    self.assertEqual(mb.shape, (xb.shape[0], 6))
                    self.assertEqual(anc_b.shape, (xb.shape[0], 6))
                    self.assertTrue(torch.isfinite(delta_y_hat).all().item())

                    y_hat_std = reconstruct_residual_targets(
                        delta_y_hat.float(), anc_dev.float()
                    )
                    self.assertTrue(torch.isfinite(y_hat_std).all().item())

                    phys_torch = prepared.scaler.inverse_transform_targets(y_hat_std)
                    phys_np = prepared.scaler.inverse_transform_targets(
                        y_hat_std.detach().cpu().numpy()
                    )

                    self.assertEqual(phys_torch.shape, (xb.shape[0], 6))
                    self.assertEqual(phys_np.shape, (xb.shape[0], 6))
                    self.assertTrue(torch.isfinite(phys_torch).all().item())
                    self.assertTrue(np.isfinite(phys_np).all())
                    self.assertTrue(
                        np.allclose(
                            phys_torch.detach().cpu().numpy(), phys_np, atol=1e-4
                        )
                    )

                    batches_checked += 1
                    if batches_checked >= 5:
                        break

            self.assertEqual(batches_checked, 5)


if __name__ == "__main__":
    unittest.main()
