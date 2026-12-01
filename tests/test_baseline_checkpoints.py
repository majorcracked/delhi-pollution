"""Integration tests verifying persisted baseline checkpoints and validation inference."""

from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data import (
    TARGET_COLUMNS,
    create_dataloaders,
    get_feature_names,
    prepare_or_load_data,
    reconstruct_residual_targets,
)
from src.models import BaselineLSTM, LSTMCNNHybrid
from src.train import BASELINE_CHECKPOINT_FILENAMES, evaluate_epoch, load_checkpoint

_CHECKPOINT_DIR = Path("checkpoints")
_SUMMARY_PATH = _CHECKPOINT_DIR / "baseline_training_summary.json"
_DATASET_DIR = Path("dataset")
_PREPROC_CACHE_DIR = _CHECKPOINT_DIR / "preprocessing"


class BaselineCheckpointVerificationTests(unittest.TestCase):
    """Verify saved baseline checkpoints reload and infer cleanly on real val data."""

    def _require_trained_artifacts(self) -> dict[str, Path]:
        paths = {
            model_key: _CHECKPOINT_DIR / filename
            for model_key, filename in BASELINE_CHECKPOINT_FILENAMES.items()
        }
        missing = [
            str(p) for p in (*paths.values(), _SUMMARY_PATH) if not p.is_file()
        ]
        if missing:
            self.skipTest(
                "Trained baseline artifacts not present (gitignored locally until trained): "
                + ", ".join(missing)
            )
        return paths

    def _require_val_data(self) -> None:
        has_dataset = _DATASET_DIR.is_dir()
        has_cache = (_PREPROC_CACHE_DIR / "manifest.json").is_file()
        if not has_dataset and not has_cache:
            self.skipTest(
                "Neither ./dataset nor checkpoints/preprocessing/manifest.json is present."
            )

    def test_baseline_checkpoints_and_summary_metadata(self) -> None:
        ckpt_paths = self._require_trained_artifacts()
        expected_input_dim = len(get_feature_names(include_missing_indicators=True))
        self.assertEqual(expected_input_dim, 67)

        summary = json.loads(_SUMMARY_PATH.read_text(encoding="utf-8"))
        self.assertEqual(summary.get("input_dim"), expected_input_dim)
        self.assertEqual(summary.get("output_dim"), 6)
        self.assertEqual(summary.get("target_mode"), "residual")
        self.assertEqual(summary.get("loss_type"), "huber")
        self.assertEqual(summary.get("huber_beta"), 0.5)
        self.assertEqual(summary.get("eta_min"), 1e-5)
        self.assertEqual(set(summary.get("models", {}).keys()), {"lstm", "lstm_cnn"})

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        expected_classes = {"lstm": BaselineLSTM, "lstm_cnn": LSTMCNNHybrid}

        for model_key, ckpt_path in ckpt_paths.items():
            model, ckpt = load_checkpoint(ckpt_path, map_location=device)
            self.assertIs(type(model), expected_classes[model_key])
            self.assertFalse(model.training)

            model_cfg = ckpt["model_config"]
            self.assertEqual(model_cfg["model_type"], model_key)
            self.assertEqual(model_cfg["input_dim"], expected_input_dim)
            self.assertEqual(model_cfg["output_dim"], 6)
            if model_key == "lstm_cnn":
                self.assertIs(model_cfg.get("skip_connection"), True)
                self.assertIs(getattr(model, "skip_connection", False), True)

            self.assertEqual(len(ckpt["feature_names"]), expected_input_dim)
            self.assertEqual(ckpt["target_columns"], list(TARGET_COLUMNS))
            self.assertEqual(ckpt.get("target_mode"), "residual")
            self.assertEqual(ckpt.get("loss_type"), "huber")
            self.assertEqual(ckpt.get("huber_beta"), 0.5)

            train_cfg = ckpt["train_config"]
            self.assertEqual(train_cfg.get("weight_decay"), 1e-3)
            self.assertEqual(train_cfg.get("eta_min"), 1e-5)
            self.assertEqual(train_cfg.get("scheduler"), "CosineAnnealingLR")
            max_lr = float(train_cfg["lr"])

            history = ckpt["history"]
            self.assertIsInstance(history, list)
            self.assertGreaterEqual(len(history), 1)
            best_epoch = ckpt["best_epoch"]
            self.assertIsInstance(best_epoch, int)
            self.assertGreaterEqual(best_epoch, 1)
            self.assertLessEqual(best_epoch, len(history))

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
            self.assertEqual(best_val_loss, history[best_epoch - 1]["val_loss"])

            best_val_mse = ckpt["best_val_mse"]
            self.assertIsInstance(best_val_mse, float)
            self.assertTrue(math.isfinite(best_val_mse) and best_val_mse > 0.0)
            self.assertLess(best_val_mse, 1.0)
            self.assertEqual(best_val_mse, history[best_epoch - 1]["val_mse"])

            model_summary = summary["models"][model_key]
            self.assertEqual(model_summary["best_epoch"], best_epoch)
            self.assertAlmostEqual(
                model_summary["best_val_loss"], best_val_loss, places=7
            )
            self.assertEqual(model_summary["best_val_mse"], best_val_mse)
            self.assertEqual(len(model_summary["history"]), len(history))

    def test_reloaded_baseline_models_infer_on_real_validation_batches(self) -> None:
        ckpt_paths = self._require_trained_artifacts()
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
