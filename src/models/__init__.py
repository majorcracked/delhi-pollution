"""Model architectures, registry, and config-driven factory helpers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from src.models.lstm import BaselineLSTM
from src.models.lstm_cnn import LSTMCNNHybrid

MODEL_TYPES: tuple[str, ...] = ("lstm", "lstm_cnn")

MODEL_REGISTRY: dict[str, type[BaselineLSTM | LSTMCNNHybrid]] = {
    "lstm": BaselineLSTM,
    "lstm_cnn": LSTMCNNHybrid,
}

_MODEL_TYPE_ALIASES: dict[str, str] = {
    "lstm": "lstm",
    "baseline_lstm": "lstm",
    "lstm_cnn": "lstm_cnn",
    "lstmcnn": "lstm_cnn",
    "baseline_lstm_cnn": "lstm_cnn",
    "lstm_cnn_hybrid": "lstm_cnn",
}

_CONV_ONLY_KWARGS: frozenset[str] = frozenset(
    {"conv_filters", "kernel_size", "skip_connection"}
)


def normalize_model_type(model_type: str) -> str:
    """Resolve canonical model type name or supported alias to 'lstm' or 'lstm_cnn'."""
    if not isinstance(model_type, str):
        raise ValueError(
            f"model_type must be a string, got {type(model_type).__name__}."
        )
    key = model_type.strip().lower().replace("-", "_").replace(" ", "_")
    canonical = _MODEL_TYPE_ALIASES.get(key)
    if canonical is None:
        raise ValueError(
            f"Unknown model_type {model_type!r}. Expected one of {MODEL_TYPES} or supported aliases."
        )
    return canonical


def build_model(
    model_type: str,
    ignore_unused: bool = False,
    **kwargs: Any,
) -> BaselineLSTM | LSTMCNNHybrid:
    """Instantiate a registered model by type, optionally dropping Conv1D-only keys for LSTM."""
    canonical = normalize_model_type(model_type)
    model_cls = MODEL_REGISTRY[canonical]
    if ignore_unused and canonical == "lstm":
        kwargs = {k: v for k, v in kwargs.items() if k not in _CONV_ONLY_KWARGS}
    return model_cls(**kwargs)


def load_model_from_config(config: Mapping[str, Any]) -> BaselineLSTM | LSTMCNNHybrid:
    """Reconstruct a model from a serialized get_config() mapping without mutating it."""
    if not isinstance(config, Mapping):
        raise TypeError(f"Expected Mapping config, got {type(config).__name__}.")
    if "model_type" not in config:
        raise KeyError("Model config missing required 'model_type' key.")
    model_type = config["model_type"]
    model_kwargs = {k: v for k, v in config.items() if k != "model_type"}
    return build_model(model_type, **model_kwargs)


__all__ = [
    "BaselineLSTM",
    "LSTMCNNHybrid",
    "MODEL_REGISTRY",
    "MODEL_TYPES",
    "build_model",
    "load_model_from_config",
    "normalize_model_type",
]
