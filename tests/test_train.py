"""Unit and integration tests for src/train.py CUDA AMP training pipeline."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.data import (
    AirQualityWindowDataset,
    StationSplitArrays,
    get_feature_names,
    reconstruct_residual_targets,
)
from src.models import BaselineLSTM, LSTMCNNHybrid, build_model
from src.train import (
    BASELINE_DEFAULT_CONFIG,
    _iter_batches,
    evaluate_epoch,
    load_checkpoint,
    masked_huber_loss,
    masked_mse_loss,
    save_checkpoint,
    train_baselines,
    train_model,
)


def _make_synthetic_station(
    station_idx: int,
    site_id: str,
    n_rows: int,
    n_features: int,
    n_targets: int,
    value_offset: float,
    unobserved_target_rows: tuple[int, ...] = (),
    missing_obs_rows: tuple[int, ...] = (),
    anchor_offset: float = 0.0,
) -> StationSplitArrays:
    """Create deterministic synthetic StationSplitArrays for testing."""
    start_ts = np.datetime64("2020-01-01T00:00:00", "ns").astype(np.int64)
    hour_ns = np.int64(3_600_000_000_000)
    timestamps_ns = start_ts + np.arange(n_rows, dtype=np.int64) * hour_ns

    x = (
        value_offset
        + np.arange(n_rows * n_features, dtype=np.float32).reshape(n_rows, n_features)
        * 0.01
    )
    y = (
        value_offset
        + np.arange(n_rows * n_targets, dtype=np.float32).reshape(n_rows, n_targets)
        * 0.1
    )
    y_anchor = (y + np.float32(anchor_offset)).astype(np.float32, copy=False)
    target_mask = np.ones((n_rows, n_targets), dtype=bool)
    for row in unobserved_target_rows:
        target_mask[row, :] = False
        y[row, :] = 0.0

    row_has_obs = np.ones(n_rows, dtype=bool)
    for row in missing_obs_rows:
        row_has_obs[row] = False

    return StationSplitArrays(
        station_idx=station_idx,
        site_id=site_id,
        station_name=f"Station {site_id}",
        split_name="train",
        timestamps_ns=timestamps_ns,
        X=x,
        y=y,
        target_mask=target_mask,
        row_has_obs=row_has_obs,
        y_anchor=y_anchor,
    )


class TrainingPipelineUnitTests(unittest.TestCase):
    """Unit tests for masked MSE, vectorized loader, checkpoints, and early stopping."""

    def test_masked_mse_loss_ignores_unobserved_entries_and_zero_mask(self) -> None:
        preds = torch.tensor([[2.0, 100.0, -4.0], [5.0, 8.0, -500.0]], requires_grad=True)
        targets = torch.tensor([[1.0, -9999.0, -2.0], [3.0, 8.0, 9999.0]])
        mask = torch.tensor([[1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])

        loss = masked_mse_loss(preds, targets, mask)
        expected = ((2.0 - 1.0) ** 2 + (-4.0 + 2.0) ** 2 + (5.0 - 3.0) ** 2 + 0.0) / 4.0
        self.assertTrue(torch.isclose(loss, torch.tensor(expected), atol=1e-6))

        loss.backward()
        assert preds.grad is not None
        self.assertEqual(preds.grad[0, 1].item(), 0.0)
        self.assertEqual(preds.grad[1, 2].item(), 0.0)
        self.assertNotEqual(preds.grad[0, 0].item(), 0.0)

        zero_mask = torch.zeros_like(mask)
        zero_loss = masked_mse_loss(preds.detach(), targets, zero_mask)
        self.assertTrue(torch.isfinite(zero_loss).item())
        self.assertEqual(zero_loss.item(), 0.0)

        with self.assertRaises(ValueError):
            masked_mse_loss(preds[:, :2], targets, mask)

    def test_masked_huber_loss_beta_half_ignores_unobserved_entries_and_zero_mask(self) -> None:
        # Errors: [0.25 (|e|<0.5 quadratic), unobserved, 2.0 (|e|>=0.5 linear)]
        #         [-0.4 (|e|<0.5 quadratic), 0.5 (|e|==0.5 boundary), unobserved]
        preds = torch.tensor([[1.25, 100.0, 0.0], [2.6, 8.5, -500.0]], requires_grad=True)
        targets = torch.tensor([[1.0, -9999.0, -2.0], [3.0, 8.0, 9999.0]])
        mask = torch.tensor([[1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])

        loss = masked_huber_loss(preds, targets, mask, beta=0.5)
        smooth_l1_ref = nn.SmoothL1Loss(beta=0.5, reduction="none")(preds.detach(), targets)
        expected = (smooth_l1_ref * mask).sum() / mask.sum()
        # Analytical values:
        # |e|=0.25 -> 0.5 * 0.25^2 / 0.5 = 0.0625
        # |e|=2.0  -> 2.0 - 0.5 * 0.5 = 1.75
        # |e|=0.4  -> 0.5 * 0.4^2 / 0.5 = 0.16
        # |e|=0.5  -> 0.5 - 0.25 = 0.25
        analytical = (0.0625 + 1.75 + 0.16 + 0.25) / 4.0
        self.assertTrue(torch.isclose(loss, expected, atol=1e-6))
        self.assertAlmostEqual(loss.item(), analytical, places=6)

        loss.backward()
        assert preds.grad is not None
        self.assertEqual(preds.grad[0, 1].item(), 0.0)
        self.assertEqual(preds.grad[1, 2].item(), 0.0)
        self.assertNotEqual(preds.grad[0, 0].item(), 0.0)
        self.assertNotEqual(preds.grad[0, 2].item(), 0.0)

        zero_mask = torch.zeros_like(mask)
        zero_loss = masked_huber_loss(preds.detach(), targets, zero_mask, beta=0.5)
        self.assertTrue(torch.isfinite(zero_loss).item())
        self.assertEqual(zero_loss.item(), 0.0)

        with self.assertRaises(ValueError):
            masked_huber_loss(preds[:, :2], targets, mask, beta=0.5)
        for bad_beta in (0.0, -0.5, float("nan"), True):
            with self.assertRaises(ValueError):
                masked_huber_loss(preds.detach(), targets, mask, beta=bad_beta)  # type: ignore[arg-type]

    def test_vectorized_batch_iter_matches_standard_dataloader(self) -> None:
        s0 = _make_synthetic_station(
            station_idx=0,
            site_id="site_a",
            n_rows=30,
            n_features=5,
            n_targets=3,
            value_offset=10.0,
            unobserved_target_rows=(12, 18),
            missing_obs_rows=(5, 6, 7, 8, 9),
            anchor_offset=0.35,
        )
        s1 = _make_synthetic_station(
            station_idx=1,
            site_id="site_b",
            n_rows=28,
            n_features=5,
            n_targets=3,
            value_offset=10000.0,
            unobserved_target_rows=(15,),
            missing_obs_rows=(20, 21, 22, 23),
            anchor_offset=0.35,
        )

        # Verify both residual_target=False (3-tuple) and residual_target=True (4-tuple).
        for residual_flag in (False, True):
            dataset = AirQualityWindowDataset(
                station_arrays=[s0, s1],
                seq_len=6,
                min_input_obs_ratio=0.5,
                residual_target=residual_flag,
            )
            self.assertGreater(len(dataset), 20)

            loader_ref = DataLoader(
                dataset,
                batch_size=7,
                shuffle=True,
                generator=torch.Generator().manual_seed(7),
                num_workers=0,
                drop_last=False,
            )
            loader_vec = DataLoader(
                dataset,
                batch_size=7,
                shuffle=True,
                generator=torch.Generator().manual_seed(7),
                num_workers=0,
                drop_last=False,
            )

            expected_len = 4 if residual_flag else 3
            for _epoch in range(2):
                ref_batches = list(loader_ref)
                vec_batches = list(_iter_batches(loader_vec, torch.device("cpu")))

                self.assertEqual(len(vec_batches), len(ref_batches))
                for ref_batch, vec_batch in zip(ref_batches, vec_batches):
                    self.assertEqual(len(ref_batch), expected_len)
                    self.assertEqual(len(vec_batch), expected_len)
                    for t_ref, t_vec in zip(ref_batch, vec_batch):
                        self.assertTrue(torch.equal(t_ref, t_vec))
                    xb_vec = vec_batch[0]
                    # Verify no window crosses between station value regimes (10s vs 10000s).
                    is_s0 = (xb_vec < 1000.0).all(dim=(1, 2))
                    is_s1 = (xb_vec >= 10000.0).all(dim=(1, 2))
                    self.assertTrue((is_s0 ^ is_s1).all().item())

        # Also check fallback path for standard 3-tuple and 4-tuple TensorDataset.
        td_x = torch.randn(15, 6, 5)
        td_y = torch.randn(15, 3)
        td_m = torch.ones(15, 3)
        td_anc = torch.randn(15, 3)
        for tensors in ((td_x, td_y, td_m), (td_x, td_y, td_m, td_anc)):
            td_loader = DataLoader(TensorDataset(*tensors), batch_size=4, shuffle=False)
            td_ref = list(td_loader)
            td_vec = list(_iter_batches(td_loader, torch.device("cpu")))
            self.assertEqual(len(td_vec), len(td_ref))
            for ref_batch, vec_batch in zip(td_ref, td_vec):
                self.assertEqual(len(vec_batch), len(tensors))
                for t_ref, t_vec in zip(ref_batch, vec_batch):
                    self.assertTrue(torch.equal(t_ref, t_vec))

    def test_checkpoint_save_and_load_roundtrip(self) -> None:
        torch.manual_seed(11)
        xb = torch.randn(32, 10, 12)
        yb = torch.randn(32, 4)
        mb = torch.ones(32, 4)
        train_loader = DataLoader(TensorDataset(xb, yb, mb), batch_size=8, shuffle=True)
        val_loader = DataLoader(TensorDataset(xb, yb, mb), batch_size=8, shuffle=False)

        feature_names = [f"f_{i}" for i in range(12)]
        target_columns = [f"t_{i}" for i in range(4)]

        with tempfile.TemporaryDirectory() as tmpdir:
            for model_type, expected_cls in (
                ("lstm", BaselineLSTM),
                ("lstm_cnn", LSTMCNNHybrid),
            ):
                kwargs = {
                    "input_dim": 12,
                    "output_dim": 4,
                    "hidden_size": 24,
                    "num_layers": 1,
                    "dropout": 0.1,
                }
                if model_type == "lstm_cnn":
                    kwargs["conv_filters"] = 16
                    kwargs["kernel_size"] = 3

                model = build_model(model_type, **kwargs)
                ckpt_path = Path(tmpdir) / f"{model_type}.pt"
                res = train_model(
                    model,
                    train_loader,
                    val_loader,
                    epochs=2,
                    patience=5,
                    device="cpu",
                    use_amp=False,
                    checkpoint_path=ckpt_path,
                    train_config={"custom_tag": "roundtrip"},
                    feature_names=feature_names,
                    target_columns=target_columns,
                    seed=11,
                    verbose=False,
                )

                reloaded, ckpt = load_checkpoint(ckpt_path, map_location="cpu")
                self.assertIs(type(reloaded), expected_cls)
                self.assertFalse(reloaded.training)
                self.assertEqual(ckpt["model_type"], model_type)
                self.assertEqual(ckpt["model_name"], expected_cls.__name__)
                self.assertEqual(ckpt["model_config"], model.get_config())
                self.assertEqual(ckpt["train_config"]["custom_tag"], "roundtrip")
                self.assertEqual(ckpt["best_epoch"], res.best_epoch)
                self.assertEqual(ckpt["best_val_loss"], res.best_val_loss)
                self.assertEqual(len(ckpt["history"]), 2)
                self.assertEqual(ckpt["feature_names"], feature_names)
                self.assertEqual(ckpt["target_columns"], target_columns)
                self.assertIsNotNone(ckpt["optimizer_state_dict"])

                with torch.no_grad():
                    out_orig = res.model.cpu()(xb)
                    out_reloaded = reloaded(xb)
                self.assertTrue(torch.allclose(out_orig, out_reloaded, atol=1e-6))

    def test_early_stopping_stops_early_and_restores_best_weights(self) -> None:
        torch.manual_seed(21)
        xb = torch.randn(24, 8, 6)
        yb = torch.randn(24, 2)
        mb = torch.ones(24, 2)
        train_loader = DataLoader(TensorDataset(xb, yb, mb), batch_size=6, shuffle=True)
        val_loader = DataLoader(TensorDataset(xb, yb, mb), batch_size=6, shuffle=False)

        model = BaselineLSTM(
            input_dim=6,
            output_dim=2,
            hidden_size=16,
            num_layers=1,
            dropout=0.0,
        )
        val_sequence = [0.5, 0.2, 0.3, 0.4, 0.6]
        epoch_snapshots: list[dict[str, torch.Tensor]] = []

        def fake_evaluate_epoch(
            eval_model: torch.nn.Module,
            loader: DataLoader[tuple[torch.Tensor, ...]],
            **kwargs: object,
        ) -> float:
            idx = len(epoch_snapshots)
            epoch_snapshots.append(
                {k: v.detach().cpu().clone() for k, v in eval_model.state_dict().items()}
            )
            return val_sequence[idx]

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "early_stop.pt"
            with mock.patch("src.train.evaluate_epoch", side_effect=fake_evaluate_epoch):
                res = train_model(
                    model,
                    train_loader,
                    val_loader,
                    epochs=10,
                    patience=2,
                    min_delta=1e-5,
                    lr=1e-2,
                    device="cpu",
                    use_amp=False,
                    checkpoint_path=ckpt_path,
                    seed=21,
                    verbose=False,
                )

            self.assertTrue(res.stopped_early)
            self.assertEqual(len(res.history), 4)
            self.assertEqual(res.best_epoch, 2)
            self.assertAlmostEqual(res.best_val_loss, 0.2, places=7)
            self.assertFalse(res.model.training)

            best_snapshot = epoch_snapshots[1]  # Epoch 2
            last_snapshot = epoch_snapshots[3]  # Epoch 4
            restored_state = res.model.state_dict()

            any_diff_from_last = False
            for name, tensor in restored_state.items():
                self.assertTrue(
                    torch.equal(tensor.cpu(), best_snapshot[name]),
                    f"Restored weight {name} did not match epoch-2 best snapshot.",
                )
                if not torch.equal(tensor.cpu(), last_snapshot[name]):
                    any_diff_from_last = True
            self.assertTrue(any_diff_from_last)

            reloaded, ckpt = load_checkpoint(ckpt_path, map_location="cpu")
            self.assertEqual(ckpt["best_epoch"], 2)
            self.assertEqual(len(ckpt["history"]), 4)
            for name, tensor in reloaded.state_dict().items():
                self.assertTrue(torch.equal(tensor, best_snapshot[name]))

    def test_cosine_annealing_weight_decay_and_residual_reconstruction_metadata(self) -> None:
        self.assertEqual(BASELINE_DEFAULT_CONFIG["weight_decay"], 1e-3)
        self.assertEqual(BASELINE_DEFAULT_CONFIG["eta_min"], 1e-5)
        self.assertEqual(BASELINE_DEFAULT_CONFIG["huber_beta"], 0.5)
        self.assertEqual(BASELINE_DEFAULT_CONFIG["target_mode"], "residual")

        torch.manual_seed(37)
        n_train, n_val = 24, 12
        seq_len, n_features, n_targets = 8, 10, 3

        def make_residual_tensors(
            n: int,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            x = torch.randn(n, seq_len, n_features)
            y_anchor = 2.5 + 0.5 * torch.randn(n, n_targets)
            delta_y = torch.stack(
                [
                    0.8 * x[:, -1, 0] - 0.3 * x[:, -2, 1],
                    -0.6 * x[:, -1, 2] + 0.4 * x[:, -1, 3],
                    0.5 * x[:, -2, 4] - 0.2 * x[:, -1, 5],
                ],
                dim=1,
            )
            mb = (torch.rand(n, n_targets) > 0.2).float()
            mb[:, 0] = 1.0
            delta_y = delta_y * mb
            return x, delta_y, mb, y_anchor

        x_tr, dy_tr, m_tr, anc_tr = make_residual_tensors(n_train)
        x_va, dy_va, m_va, anc_va = make_residual_tensors(n_val)
        train_loader = DataLoader(
            TensorDataset(x_tr, dy_tr, m_tr, anc_tr), batch_size=8, shuffle=True
        )
        val_loader = DataLoader(
            TensorDataset(x_va, dy_va, m_va, anc_va), batch_size=6, shuffle=False
        )
        abs_loader = DataLoader(
            TensorDataset(x_va, dy_va, m_va), batch_size=6, shuffle=False
        )

        # Mismatched target modes across loaders or explicit target_mode must fail cleanly.
        with self.assertRaises(ValueError):
            train_model(
                BaselineLSTM(n_features, n_targets, 16, 1, 0.0),
                train_loader,
                abs_loader,
                epochs=1,
                device="cpu",
                use_amp=False,
                verbose=False,
            )
        with self.assertRaises(ValueError):
            train_model(
                BaselineLSTM(n_features, n_targets, 16, 1, 0.0),
                train_loader,
                val_loader,
                epochs=1,
                device="cpu",
                use_amp=False,
                target_mode="absolute",
                verbose=False,
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "residual_huber.pt"
            model = LSTMCNNHybrid(
                input_dim=n_features,
                output_dim=n_targets,
                hidden_size=16,
                num_layers=1,
                dropout=0.1,
                conv_filters=8,
                kernel_size=3,
            )
            epochs = 4
            lr_init = 1e-3
            eta_min = 1e-5
            res = train_model(
                model,
                train_loader,
                val_loader,
                epochs=epochs,
                patience=10,
                lr=lr_init,
                weight_decay=1e-3,
                eta_min=eta_min,
                huber_beta=0.5,
                device="cpu",
                use_amp=False,
                checkpoint_path=ckpt_path,
                seed=37,
                verbose=False,
            )

            self.assertEqual(res.target_mode, "residual")
            self.assertEqual(len(res.history), epochs)
            lrs = [float(entry["lr"]) for entry in res.history]
            self.assertAlmostEqual(lrs[0], lr_init, places=12)
            for idx in range(epochs - 1):
                self.assertGreater(lrs[idx], lrs[idx + 1])
            for idx, observed_lr in enumerate(lrs):
                expected_lr = eta_min + 0.5 * (lr_init - eta_min) * (
                    1.0 + math.cos(math.pi * idx / epochs)
                )
                self.assertAlmostEqual(observed_lr, expected_lr, places=12)

            for entry in res.history:
                self.assertTrue(math.isfinite(entry["train_loss"]))
                self.assertTrue(math.isfinite(entry["val_loss"]))
                self.assertTrue(math.isfinite(entry["train_mse"]))
                self.assertTrue(math.isfinite(entry["val_mse"]))

            reloaded, ckpt = load_checkpoint(ckpt_path, map_location="cpu")
            self.assertEqual(ckpt["target_mode"], "residual")
            self.assertEqual(ckpt["loss_type"], "huber")
            self.assertEqual(ckpt["huber_beta"], 0.5)
            self.assertAlmostEqual(ckpt["best_val_mse"], res.best_val_mse, places=10)
            self.assertEqual(ckpt["train_config"]["scheduler"], "CosineAnnealingLR")
            self.assertEqual(ckpt["train_config"]["eta_min"], eta_min)
            self.assertEqual(ckpt["train_config"]["weight_decay"], 1e-3)
            self.assertEqual(ckpt["train_config"]["target_mode"], "residual")
            self.assertEqual(ckpt["train_config"]["loss_type"], "huber")
            self.assertEqual(ckpt["train_config"]["huber_beta"], 0.5)
            self.assertEqual(
                ckpt["optimizer_state_dict"]["param_groups"][0]["weight_decay"], 1e-3
            )
            expected_post_step_lr = eta_min + 0.5 * (lr_init - eta_min) * (
                1.0 + math.cos(math.pi * res.best_epoch / epochs)
            )
            self.assertAlmostEqual(
                float(ckpt["optimizer_state_dict"]["param_groups"][0]["lr"]),
                expected_post_step_lr,
                places=12,
            )

            # Verify evaluate_epoch(return_metrics=True) matches manual residual reconstruction MSE.
            eval_metrics = evaluate_epoch(
                res.model,
                val_loader,
                device="cpu",
                use_amp=False,
                huber_beta=0.5,
                return_metrics=True,
            )
            assert isinstance(eval_metrics, dict)
            self.assertAlmostEqual(eval_metrics["loss"], res.best_val_loss, places=7)
            self.assertAlmostEqual(eval_metrics["mse"], res.best_val_mse, places=7)

            reloaded.eval()
            with torch.no_grad():
                delta_y_hat = reloaded(x_va)
            y_hat = reconstruct_residual_targets(delta_y_hat, anc_va)
            y_true = reconstruct_residual_targets(dy_va, anc_va)
            manual_mse = masked_mse_loss(y_hat, y_true, m_va).item()
            manual_huber = masked_huber_loss(delta_y_hat, dy_va, m_va, beta=0.5).item()
            self.assertAlmostEqual(eval_metrics["mse"], manual_mse, places=6)
            self.assertAlmostEqual(eval_metrics["loss"], manual_huber, places=6)
            self.assertAlmostEqual(
                res.history[res.best_epoch - 1]["val_mse"], res.best_val_mse, places=10
            )

            # Verify load_checkpoint remains backward-compatible with legacy v1.0 LSTMCNNHybrid checkpoints.
            legacy_model = LSTMCNNHybrid(
                input_dim=n_features,
                output_dim=n_targets,
                hidden_size=16,
                num_layers=1,
                dropout=0.1,
                conv_filters=8,
                kernel_size=3,
                skip_connection=False,
            )
            legacy_cfg = dict(legacy_model.get_config())
            legacy_cfg.pop("skip_connection")
            legacy_ckpt_path = Path(tmpdir) / "legacy_v1_lstm_cnn.pt"
            save_checkpoint(
                legacy_ckpt_path,
                legacy_model,
                model_config=legacy_cfg,
                train_config={"seq_len": seq_len},
            )
            reloaded_legacy, reloaded_legacy_ckpt = load_checkpoint(
                legacy_ckpt_path, map_location="cpu"
            )
            self.assertIsInstance(reloaded_legacy, LSTMCNNHybrid)
            assert isinstance(reloaded_legacy, LSTMCNNHybrid)
            self.assertFalse(reloaded_legacy.skip_connection)
            self.assertIsNone(reloaded_legacy.skip_proj)
            self.assertNotIn("skip_connection", reloaded_legacy_ckpt["model_config"])
            legacy_model.eval()
            with torch.no_grad():
                self.assertTrue(
                    torch.allclose(legacy_model(x_va), reloaded_legacy(x_va), atol=1e-6)
                )


class TrainingPipelineCudaAndIntegrationTests(unittest.TestCase):
    """CUDA AMP convergence tests and real cached dataset mini-training test."""

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device required for AMP test")
    def test_cuda_amp_training_decreases_loss_for_both_models(self) -> None:
        torch.manual_seed(99)
        n_train, n_val = 256, 64
        seq_len, n_features, n_targets = 12, 16, 6

        def make_split(n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            x = torch.randn(n, seq_len, n_features)
            y = torch.stack(
                [
                    1.5 * x[:, -1, 0] - 0.8 * x[:, -2, 1],
                    -1.2 * x[:, -1, 2] + 0.5 * x[:, -3, 3],
                    0.9 * x[:, -1, 4] + 0.7 * x[:, -2, 5],
                    1.1 * x[:, -1, 6] - 0.4 * x[:, -1, 7],
                    -0.7 * x[:, -2, 8] + 1.0 * x[:, -1, 9],
                    0.8 * x[:, -1, 10] + 0.6 * x[:, -2, 11],
                ],
                dim=1,
            )
            mask = (torch.rand(n, n_targets) > 0.15).float()
            mask[:, 0] = 1.0
            y_masked = y * mask
            return x, y_masked, mask

        x_tr, y_tr, m_tr = make_split(n_train)
        x_va, y_va, m_va = make_split(n_val)
        train_loader = DataLoader(TensorDataset(x_tr, y_tr, m_tr), batch_size=32, shuffle=True)
        val_loader = DataLoader(TensorDataset(x_va, y_va, m_va), batch_size=32, shuffle=False)

        for model_type in ("lstm", "lstm_cnn"):
            kwargs = {
                "input_dim": n_features,
                "output_dim": n_targets,
                "hidden_size": 48,
                "num_layers": 1,
                "dropout": 0.0,
            }
            if model_type == "lstm_cnn":
                kwargs["conv_filters"] = 24
                kwargs["kernel_size"] = 3

            model = build_model(model_type, **kwargs)
            res = train_model(
                model,
                train_loader,
                val_loader,
                epochs=8,
                patience=8,
                lr=5e-3,
                use_amp=True,
                device="cuda",
                seed=99,
                verbose=False,
            )
            self.assertTrue(res.amp_enabled)
            self.assertTrue(res.device.startswith("cuda"))
            self.assertEqual(len(res.history), 8)
            for row in res.history:
                self.assertTrue(math.isfinite(row["train_loss"]))
                self.assertTrue(math.isfinite(row["val_loss"]))
            self.assertLess(res.history[-1]["val_loss"], res.history[0]["val_loss"])
            self.assertLess(res.best_val_loss, res.history[0]["val_loss"])

    def test_real_cached_dataset_mini_training_run(self) -> None:
        cache_dir = Path("checkpoints/preprocessing")
        if not (cache_dir / "manifest.json").is_file():
            self.skipTest("Preprocessing cache checkpoints/preprocessing/manifest.json not found.")

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_dir = Path(tmpdir)
            results = train_baselines(
                models=("lstm", "lstm_cnn"),
                cache_dir=cache_dir,
                checkpoint_dir=ckpt_dir,
                batch_size=64,
                val_batch_size=64,
                hidden_size=32,
                num_layers=1,
                conv_filters=16,
                kernel_size=3,
                epochs=2,
                patience=5,
                max_train_batches=10,
                max_val_batches=5,
                verbose=False,
            )

            self.assertEqual(set(results.keys()), {"lstm", "lstm_cnn"})
            summary_path = ckpt_dir / "baseline_training_summary.json"
            self.assertTrue(summary_path.is_file())
            with summary_path.open("r", encoding="utf-8") as handle:
                summary = json.load(handle)

            expected_input_dim = len(get_feature_names(include_missing_indicators=True))
            self.assertEqual(summary["seq_len"], 24)
            self.assertEqual(summary["input_dim"], expected_input_dim)
            self.assertEqual(summary["output_dim"], 6)
            self.assertEqual(summary["target_mode"], "residual")
            self.assertEqual(summary["loss_type"], "huber")
            self.assertEqual(summary["huber_beta"], 0.5)
            self.assertEqual(summary["eta_min"], 1e-5)
            self.assertEqual(summary["scheduler"], "CosineAnnealingLR")
            self.assertEqual(set(summary["models"].keys()), {"lstm", "lstm_cnn"})

            sample_x = torch.randn(2, 24, expected_input_dim)
            for model_key, filename in (
                ("lstm", "baseline_lstm_best.pt"),
                ("lstm_cnn", "baseline_lstm_cnn_best.pt"),
            ):
                ckpt_file = ckpt_dir / filename
                self.assertTrue(ckpt_file.is_file())
                model_summary = summary["models"][model_key]
                self.assertEqual(len(model_summary["history"]), 2)
                self.assertEqual(model_summary["model_config"]["input_dim"], expected_input_dim)
                self.assertEqual(model_summary["model_config"]["output_dim"], 6)
                self.assertEqual(model_summary["target_mode"], "residual")
                self.assertTrue(math.isfinite(model_summary["best_val_loss"]))
                self.assertTrue(math.isfinite(model_summary["best_val_mse"]))
                for entry in model_summary["history"]:
                    self.assertTrue(math.isfinite(entry["train_mse"]))
                    self.assertTrue(math.isfinite(entry["val_mse"]))

                reloaded, ckpt = load_checkpoint(ckpt_file, map_location="cpu")
                self.assertEqual(ckpt["target_mode"], "residual")
                self.assertEqual(ckpt["loss_type"], "huber")
                self.assertEqual(ckpt["huber_beta"], 0.5)
                self.assertEqual(ckpt["train_config"]["weight_decay"], 1e-3)
                self.assertEqual(ckpt["train_config"]["eta_min"], 1e-5)
                self.assertEqual(ckpt["train_config"]["scheduler"], "CosineAnnealingLR")
                if model_key == "lstm_cnn":
                    self.assertIs(ckpt["model_config"]["skip_connection"], True)
                for entry in ckpt["history"]:
                    self.assertTrue(math.isfinite(entry["train_mse"]))
                    self.assertTrue(math.isfinite(entry["val_mse"]))
                self.assertEqual(len(ckpt["feature_names"]), expected_input_dim)
                self.assertEqual(len(ckpt["target_columns"]), 6)
                with torch.no_grad():
                    out = reloaded(sample_x)
                self.assertEqual(out.shape, (2, 6))
                self.assertTrue(torch.isfinite(out).all().item())


if __name__ == "__main__":
    unittest.main()
