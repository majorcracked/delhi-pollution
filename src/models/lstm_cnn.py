"""Causal 1D CNN + LSTM hybrid architecture for multi-target air quality forecasting."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from src.models.lstm import (
    validate_bool,
    validate_dropout,
    validate_positive_int,
    validate_sequence_input,
)


class LSTMCNNHybrid(nn.Module):
    """Causal Conv1D + LSTM hybrid with an optional direct x_t skip connection.

    Causal left-padding ``(kernel_size - 1, 0)`` preserves exact sequence length
    ``T`` for any ``seq_len >= 1`` and ``kernel_size >= 1`` without leaking future
    timesteps inside the input window. When ``skip_connection=True``, the current
    timestep ``x_t = x[:, -1, :]`` is projected via ``Linear -> LayerNorm -> GELU``
    and concatenated with the LSTM final hidden state before the output head so
    Conv1D smoothing does not blur sharp hour-to-hour transitions.

    Args:
        input_dim: Number of input features per timestep (default 67).
        output_dim: Number of target pollutants or residuals predicted at t+1 (default 6).
        hidden_size: Hidden dimensionality of each LSTM layer (and skip projection).
        num_layers: Number of stacked LSTM layers.
        dropout: Dropout rate in [0.0, 1.0) applied after Conv1D block, between
            LSTM layers (when ``num_layers > 1``), and before the output head.
        conv_filters: Number of output channels produced by the causal Conv1D layer.
        kernel_size: Temporal receptive field width of the causal Conv1D layer.
        skip_connection: Whether to concatenate projected current-timestep ``x_t``
            features with the LSTM representation before the output head (default True).
    """

    def __init__(
        self,
        input_dim: int = 67,
        output_dim: int = 6,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        conv_filters: int = 64,
        kernel_size: int = 3,
        skip_connection: bool = True,
    ) -> None:
        super().__init__()
        self.input_dim: int = validate_positive_int("input_dim", input_dim)
        self.output_dim: int = validate_positive_int("output_dim", output_dim)
        self.hidden_size: int = validate_positive_int("hidden_size", hidden_size)
        self.num_layers: int = validate_positive_int("num_layers", num_layers)
        self.dropout: float = validate_dropout(dropout)
        self.conv_filters: int = validate_positive_int("conv_filters", conv_filters)
        self.kernel_size: int = validate_positive_int("kernel_size", kernel_size)
        self.skip_connection: bool = validate_bool("skip_connection", skip_connection)

        self.conv1d = nn.Conv1d(
            in_channels=self.input_dim,
            out_channels=self.conv_filters,
            kernel_size=self.kernel_size,
            padding=0,
        )
        self.conv_norm = nn.LayerNorm(self.conv_filters)
        self.conv_act = nn.GELU()
        self.conv_dropout = nn.Dropout(p=self.dropout)

        # Avoid PyTorch UserWarning when num_layers == 1 and dropout > 0.
        lstm_dropout = self.dropout if self.num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=self.conv_filters,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )
        if self.skip_connection:
            self.skip_proj: nn.Module | None = nn.Sequential(
                nn.Linear(self.input_dim, self.hidden_size),
                nn.LayerNorm(self.hidden_size),
                nn.GELU(),
            )
            head_in_dim = self.hidden_size * 2
        else:
            self.skip_proj = None
            head_in_dim = self.hidden_size

        self.head_dropout = nn.Dropout(p=self.dropout)
        self.head = nn.Linear(head_in_dim, self.output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict next-hour targets or residuals from a (B, seq_len, input_dim) input batch."""
        validate_sequence_input(x, self.input_dim)

        x_conv = x.transpose(1, 2)
        if self.kernel_size > 1:
            x_conv = F.pad(x_conv, (self.kernel_size - 1, 0))
        conv_out = self.conv1d(x_conv).transpose(1, 2)
        conv_out = self.conv_dropout(self.conv_act(self.conv_norm(conv_out)))

        lstm_out, _ = self.lstm(conv_out)
        last_hidden = lstm_out[:, -1, :]
        if self.skip_proj is not None:
            x_t = x[:, -1, :]
            skip_features = self.skip_proj(x_t)
            head_in = torch.cat((last_hidden, skip_features), dim=-1)
        else:
            head_in = last_hidden
        return self.head(self.head_dropout(head_in))

    def get_config(self) -> dict[str, Any]:
        """Return JSON-serializable architecture configuration."""
        return {
            "model_type": "lstm_cnn",
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
            "conv_filters": self.conv_filters,
            "kernel_size": self.kernel_size,
            "skip_connection": self.skip_connection,
        }
