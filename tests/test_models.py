"""Unit and CUDA AMP tests for BaselineLSTM, LSTMCNNHybrid, and model factory."""

from __future__ import annotations

import copy
import unittest
import warnings

import torch
from torch import nn

from src.models import (
    MODEL_REGISTRY,
    MODEL_TYPES,
    BaselineLSTM,
    LSTMCNNHybrid,
    build_model,
    load_model_from_config,
    normalize_model_type,
)


class ModelArchitectureTests(unittest.TestCase):
    """Tests covering output shapes, causal Conv1D padding, warnings, and validation."""

    def test_forward_shapes_across_hyperparams_and_seq_lens(self) -> None:
        torch.manual_seed(42)
        seq_lens = (1, 6, 12, 24, 48)
        num_layers_grid = (1, 2, 3)
        hidden_sizes = (32, 128)
        kernel_sizes = (1, 3, 5, 7)

        for num_layers in num_layers_grid:
            for hidden_size in hidden_sizes:
                lstm = BaselineLSTM(
                    input_dim=67,
                    output_dim=6,
                    hidden_size=hidden_size,
                    num_layers=num_layers,
                    dropout=0.2,
                )
                lstm.eval()
                for seq_len in seq_lens:
                    x = torch.randn(2, seq_len, 67)
                    with torch.no_grad():
                        out = lstm(x)
                    self.assertEqual(out.shape, (2, 6))
                    self.assertTrue(torch.isfinite(out).all())

                for kernel_size in kernel_sizes:
                    hybrid = LSTMCNNHybrid(
                        input_dim=67,
                        output_dim=6,
                        hidden_size=hidden_size,
                        num_layers=num_layers,
                        dropout=0.2,
                        conv_filters=32,
                        kernel_size=kernel_size,
                    )
                    hybrid.eval()
                    for seq_len in seq_lens:
                        x = torch.randn(2, seq_len, 67)
                        with torch.no_grad():
                            out = hybrid(x)
                        self.assertEqual(out.shape, (2, 6))
                        self.assertTrue(torch.isfinite(out).all())

        # Variable input_dim compatibility across both model families.
        for var_dim in (43, 67, 72, 16):
            x_var = torch.randn(2, 12, var_dim)
            for model in (
                BaselineLSTM(input_dim=var_dim, hidden_size=32, num_layers=1),
                LSTMCNNHybrid(input_dim=var_dim, hidden_size=32, num_layers=1, conv_filters=16),
            ):
                model.eval()
                with torch.no_grad():
                    out_var = model(x_var)
                self.assertEqual(out_var.shape, (2, 6))
                self.assertTrue(torch.isfinite(out_var).all())

        # Explicit short-sequence + larger-kernel case (seq_len=3, kernel_size=7)
        short_hybrid = LSTMCNNHybrid(kernel_size=7)
        out_short = short_hybrid(torch.randn(2, 3, 67))
        self.assertEqual(out_short.shape, (2, 6))
        self.assertTrue(torch.isfinite(out_short).all())

    def test_single_layer_with_nonzero_dropout_emits_no_warnings(self) -> None:
        x = torch.randn(4, 24, 67)
        for model_fn in (
            lambda: BaselineLSTM(num_layers=1, dropout=0.3),
            lambda: LSTMCNNHybrid(num_layers=1, dropout=0.3),
        ):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model = model_fn()
                out = model(x)
                loss = out.sum()
                loss.backward()
            user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
            self.assertEqual(
                user_warnings,
                [],
                f"Unexpected UserWarnings emitted: {[str(w.message) for w in user_warnings]}",
            )

    def test_batch_size_one_train_and_eval_modes(self) -> None:
        x = torch.randn(1, 24, 67)
        for model in (BaselineLSTM(), LSTMCNNHybrid()):
            model.train()
            out_train = model(x)
            self.assertEqual(out_train.shape, (1, 6))
            self.assertTrue(torch.isfinite(out_train).all())
            out_train.sum().backward()
            model.zero_grad(set_to_none=True)

            model.eval()
            with torch.no_grad():
                out_eval = model(x)
            self.assertEqual(out_eval.shape, (1, 6))
            self.assertTrue(torch.isfinite(out_eval).all())

    def test_invalid_hyperparameters_and_inputs_raise_value_error(self) -> None:
        invalid_common = [
            {"input_dim": 0},
            {"output_dim": 0},
            {"hidden_size": 0},
            {"num_layers": 0},
            {"hidden_size": True},
            {"dropout": -0.1},
            {"dropout": 1.0},
            {"dropout": float("nan")},
        ]
        for bad_kwargs in invalid_common:
            with self.assertRaises(ValueError):
                BaselineLSTM(**bad_kwargs)
            with self.assertRaises(ValueError):
                LSTMCNNHybrid(**bad_kwargs)

        for bad_cnn_kwargs in (
            {"conv_filters": 0},
            {"kernel_size": 0},
            {"skip_connection": "yes"},
            {"skip_connection": 1},
        ):
            with self.assertRaises(ValueError):
                LSTMCNNHybrid(**bad_cnn_kwargs)

        for model in (BaselineLSTM(), LSTMCNNHybrid()):
            for bad_x in (
                torch.randn(4, 67),       # 2D
                torch.randn(1, 2, 3, 67), # 4D
                torch.randn(4, 0, 67),    # seq_len == 0
                torch.randn(4, 24, 66),   # wrong input_dim
            ):
                with self.assertRaises(ValueError):
                    model(bad_x)

    def test_lstm_cnn_direct_xt_skip_connection_path(self) -> None:
        torch.manual_seed(7)
        with_skip = LSTMCNNHybrid(input_dim=16, hidden_size=32, num_layers=1, conv_filters=16, kernel_size=3)
        without_skip = LSTMCNNHybrid(
            input_dim=16,
            hidden_size=32,
            num_layers=1,
            conv_filters=16,
            kernel_size=3,
            skip_connection=False,
        )
        self.assertIsNotNone(with_skip.skip_proj)
        self.assertEqual(with_skip.head.in_features, 64)
        self.assertIsNone(without_skip.skip_proj)
        self.assertEqual(without_skip.head.in_features, 32)

        # Verify direct x_t transmission with Conv1D + LSTM zeroed out.
        hybrid = LSTMCNNHybrid(
            input_dim=16,
            output_dim=6,
            hidden_size=32,
            num_layers=1,
            dropout=0.0,
            conv_filters=16,
            kernel_size=3,
        )
        hybrid.eval()
        with torch.no_grad():
            hybrid.conv1d.weight.zero_()
            if hybrid.conv1d.bias is not None:
                hybrid.conv1d.bias.zero_()
            for param in hybrid.lstm.parameters():
                param.zero_()

        x_base = torch.randn(2, 8, 16)
        x_diff_last = x_base.clone()
        x_diff_last[:, -1, :] += 1.5
        x_diff_past = x_base.clone()
        x_diff_past[:, :-1, :] += 1.5

        with torch.no_grad():
            out_base = hybrid(x_base)
            out_diff_last = hybrid(x_diff_last)
            out_diff_past = hybrid(x_diff_past)

        self.assertFalse(torch.allclose(out_base, out_diff_last))
        self.assertTrue(torch.allclose(out_base, out_diff_past, atol=1e-6))

        # Verify unmodified LSTMCNNHybrid also uses sequential Conv1D+LSTM history.
        unmodified = LSTMCNNHybrid(
            input_dim=16,
            output_dim=6,
            hidden_size=32,
            num_layers=1,
            dropout=0.0,
            conv_filters=16,
            kernel_size=3,
        )
        unmodified.eval()
        with torch.no_grad():
            self.assertFalse(torch.allclose(unmodified(x_base), unmodified(x_diff_past)))

    def test_factory_registry_aliases_and_config_round_trip(self) -> None:
        self.assertEqual(MODEL_TYPES, ("lstm", "lstm_cnn"))
        self.assertEqual(set(MODEL_REGISTRY.keys()), {"lstm", "lstm_cnn"})

        for alias, expected in (
            ("lstm", "lstm"),
            ("Baseline_LSTM", "lstm"),
            ("baseline-lstm", "lstm"),
            ("lstm_cnn", "lstm_cnn"),
            ("lstmcnn", "lstm_cnn"),
            ("lstm-cnn", "lstm_cnn"),
            ("baseline_lstm_cnn", "lstm_cnn"),
            ("lstm_cnn_hybrid", "lstm_cnn"),
        ):
            self.assertEqual(normalize_model_type(alias), expected)

        with self.assertRaises(ValueError):
            normalize_model_type("transformer")

        # Strict kwargs checking by default; Conv1D-only keys ignored only when requested.
        with self.assertRaises(TypeError):
            build_model("lstm", conv_filters=64, kernel_size=3)
        with self.assertRaises(TypeError):
            build_model("lstm", ignore_unused=True, unknown_typo=123)

        lstm_ignored = build_model(
            "lstm",
            ignore_unused=True,
            hidden_size=64,
            num_layers=1,
            conv_filters=32,
            kernel_size=5,
            skip_connection=True,
        )
        self.assertIsInstance(lstm_ignored, BaselineLSTM)
        self.assertEqual(lstm_ignored.hidden_size, 64)
        self.assertEqual(lstm_ignored.num_layers, 1)

        m_lstm = build_model("baseline_lstm", hidden_size=96, num_layers=1, dropout=0.15)
        m_hybrid_skip = build_model(
            "lstm-cnn",
            hidden_size=64,
            num_layers=2,
            dropout=0.25,
            conv_filters=48,
            kernel_size=5,
            skip_connection=True,
        )
        m_hybrid_legacy = build_model(
            "lstm-cnn",
            hidden_size=64,
            num_layers=2,
            dropout=0.25,
            conv_filters=48,
            kernel_size=5,
            skip_connection=False,
        )

        for original, expected_cls in (
            (m_lstm, BaselineLSTM),
            (m_hybrid_skip, LSTMCNNHybrid),
            (m_hybrid_legacy, LSTMCNNHybrid),
        ):
            cfg = original.get_config()
            cfg_snapshot = copy.deepcopy(cfg)
            reconstructed = load_model_from_config(cfg)
            self.assertEqual(cfg, cfg_snapshot)
            self.assertIs(type(reconstructed), expected_cls)
            self.assertEqual(reconstructed.get_config(), cfg)


class ModelCudaAmpTests(unittest.TestCase):
    """Mixed-precision forward/backward/step checks on the CUDA device."""

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device required for AMP test")
    def test_cuda_amp_forward_masked_backward_and_optimizer_step(self) -> None:
        torch.manual_seed(123)
        device = torch.device("cuda")

        models: list[nn.Module] = [
            BaselineLSTM(input_dim=67, output_dim=6, hidden_size=64, num_layers=2, dropout=0.1),
            LSTMCNNHybrid(
                input_dim=67,
                output_dim=6,
                hidden_size=64,
                num_layers=2,
                dropout=0.1,
                conv_filters=32,
                kernel_size=5,
                skip_connection=True,
            ),
        ]

        x = torch.randn(16, 24, 67, device=device, dtype=torch.float32)
        y = torch.randn(16, 6, device=device, dtype=torch.float32)
        mask = torch.rand(16, 6, device=device) > 0.2
        mask[0, :] = True

        for model in models:
            model = model.to(device)
            model.train()
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
            scaler = torch.amp.GradScaler("cuda")

            before_params = {
                name: param.detach().clone()
                for name, param in model.named_parameters()
            }

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                preds = model(x)
                self.assertEqual(preds.shape, (16, 6))
                sq_err = (preds.float() - y) ** 2 * mask.float()
                loss = sq_err.sum() / mask.float().sum().clamp(min=1.0)

            self.assertTrue(torch.isfinite(loss).item())

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            for name, param in model.named_parameters():
                self.assertIsNotNone(param.grad, f"Missing gradient for {name}")
                self.assertTrue(
                    torch.isfinite(param.grad).all().item(),
                    f"Non-finite gradient for {name}",
                )

            scaler.step(optimizer)
            scaler.update()

            changed_count = 0
            for name, param in model.named_parameters():
                if not torch.equal(param.detach(), before_params[name]):
                    changed_count += 1
            self.assertEqual(
                changed_count,
                len(before_params),
                f"Expected all {len(before_params)} parameter tensors to update, only {changed_count} did.",
            )


if __name__ == "__main__":
    unittest.main()
