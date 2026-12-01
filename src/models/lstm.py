"""Baseline multi-layer LSTM architecture for multi-target air quality forecasting."""

from __future__ import annotations

import math
import numbers
from typing import Any

import torch
from torch import nn


def validate_positive_int(name: str, value: Any) -> int:
    """Validate that a hyperparameter is an integer >= 1 and return Python int."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}.")
    int_value = int(value)
    if int_value < 1:
        raise ValueError(f"{name} must be >= 1, got {value!r}.")
    return int_value


def validate_bool(name: str, value: Any) -> bool:
    """Validate that a hyperparameter is a strict Python bool."""
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {value!r}.")
    return value


def validate_dropout(dropout: Any) -> float:
    """Validate that dropout lies in [0.0, 1.0) and return Python float."""
    if isinstance(dropout, bool) or not isinstance(dropout, numbers.Real):
        raise ValueError(f"dropout must be a real number in [0.0, 1.0), got {dropout!r}.")
    float_dropout = float(dropout)
    if not math.isfinite(float_dropout) or not (0.0 <= float_dropout < 1.0):
        raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout!r}.")
    return float_dropout


def validate_sequence_input(x: torch.Tensor, expected_input_dim: int) -> None:
    """Validate 3D sequence batch tensor shape (B, seq_len, input_dim)."""
    if not isinstance(x, torch.Tensor):
        raise ValueError(f"Expected torch.Tensor input, got {type(x).__name__}.")
    if x.ndim != 3:
        raise ValueError(
            f"Expected 3D input tensor (B, seq_len, {expected_input_dim}), got shape {tuple(x.shape)}."
        )
    if x.shape[1] < 1:
        raise ValueError(f"Sequence length must be >= 1, got shape {tuple(x.shape)}.")
    if x.shape[2] != expected_input_dim:
        raise ValueError(
            f"Expected input feature dim {expected_input_dim}, got {x.shape[2]} (shape {tuple(x.shape)})."
        )


class BaselineLSTM(nn.Module):
    """Multi-layer LSTM regressor predicting next-hour (t+1) targets or residuals (delta_y_hat).

    Compatible with arbitrary positive ``input_dim`` (default 67 in v2.0).

    Args:
        input_dim: Number of input features per timestep (default 67).
        output_dim: Number of target pollutants predicted at t+1 (default 6).
        hidden_size: Hidden dimensionality of each LSTM layer.
        num_layers: Number of stacked LSTM layers.
        dropout: Dropout rate in [0.0, 1.0) applied between LSTM layers (when
            ``num_layers > 1``) and before the linear projection head.
    """

    def __init__(
        self,
        input_dim: int = 67,
        output_dim: int = 6,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.input_dim: int = validate_positive_int("input_dim", input_dim)
        self.output_dim: int = validate_positive_int("output_dim", output_dim)
        self.hidden_size: int = validate_positive_int("hidden_size", hidden_size)
        self.num_layers: int = validate_positive_int("num_layers", num_layers)
        self.dropout: float = validate_dropout(dropout)

        # Avoid PyTorch UserWarning when num_layers == 1 and dropout > 0.
        lstm_dropout = self.dropout if self.num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=self.input_dim,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )
        self.head_dropout = nn.Dropout(p=self.dropout)
        self.head = nn.Linear(self.hidden_size, self.output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict next-hour targets from a (B, seq_len, input_dim) input batch."""
        validate_sequence_input(x, self.input_dim)
        lstm_out, _ = self.lstm(x)
        last_hidden = lstm_out[:, -1, :]
        return self.head(self.head_dropout(last_hidden))

    def get_config(self) -> dict[str, Any]:
        """Return JSON-serializable architecture configuration."""
        return {
            "model_type": "lstm",
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
        }
