"""Discrete GA chromosome schema, search spaces, and evolutionary operators."""

from __future__ import annotations

import math
import numbers
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from src.models import normalize_model_type

DEFAULT_SEQ_LEN_CHOICES: tuple[int, ...] = (6, 12, 24, 36, 48)
DEFAULT_HIDDEN_SIZE_CHOICES: tuple[int, ...] = (64, 96, 128, 192, 256)
DEFAULT_NUM_LAYERS_CHOICES: tuple[int, ...] = (1, 2, 3)
DEFAULT_CONV_FILTERS_CHOICES: tuple[int, ...] = (32, 64, 96, 128)
DEFAULT_KERNEL_SIZE_CHOICES: tuple[int, ...] = (3, 5, 7)
DEFAULT_DROPOUT_CHOICES: tuple[float, ...] = (0.15, 0.2, 0.3, 0.4)
DEFAULT_LR_CHOICES: tuple[float, ...] = (0.0003, 0.0005, 0.001, 0.0015)

_LSTM_ACTIVE_GENES: tuple[str, ...] = (
    "seq_len",
    "hidden_size",
    "num_layers",
    "dropout",
    "lr",
)
_LSTM_CNN_ACTIVE_GENES: tuple[str, ...] = (
    "seq_len",
    "hidden_size",
    "num_layers",
    "conv_filters",
    "kernel_size",
    "dropout",
    "lr",
)


def _coerce_positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}.")
    int_value = int(value)
    if int_value < 1:
        raise ValueError(f"{name} must be >= 1, got {value!r}.")
    return int_value


def _coerce_dropout(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"dropout must be a finite real number in [0.0, 1.0), got {value!r}.")
    float_value = float(value)
    if not math.isfinite(float_value) or not (0.0 <= float_value < 1.0):
        raise ValueError(f"dropout must be finite and in [0.0, 1.0), got {value!r}.")
    return float_value


def _coerce_positive_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite real number > 0, got {value!r}.")
    float_value = float(value)
    if not math.isfinite(float_value) or float_value <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}.")
    return float_value


def _coerce_probability(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite real number in [0.0, 1.0], got {value!r}.")
    float_value = float(value)
    if not math.isfinite(float_value) or not (0.0 <= float_value <= 1.0):
        raise ValueError(f"{name} must be finite and in [0.0, 1.0], got {value!r}.")
    return float_value


def _resolve_rng(rng: random.Random | None) -> random.Random:
    if rng is None:
        return random.Random()
    if not isinstance(rng, random.Random):
        raise TypeError(f"rng must be an instance of random.Random, got {type(rng).__name__}.")
    return rng


def _canonical_gene_key(gene: str, value: Any) -> Any:
    if gene == "dropout":
        return round(float(value), 8)
    if gene == "lr":
        return round(float(value), 10)
    return int(value)


def _validate_int_choices(name: str, choices: Sequence[Any], allow_empty: bool = False) -> tuple[int, ...]:
    if isinstance(choices, (str, bytes)) or not isinstance(choices, Sequence):
        raise ValueError(f"{name} must be a sequence of integers, got {type(choices).__name__}.")
    coerced = tuple(_coerce_positive_int(name, item) for item in choices)
    if not allow_empty and not coerced:
        raise ValueError(f"{name} must contain at least one choice.")
    return tuple(dict.fromkeys(coerced))


def _validate_dropout_choices(choices: Sequence[Any]) -> tuple[float, ...]:
    if isinstance(choices, (str, bytes)) or not isinstance(choices, Sequence):
        raise ValueError(f"dropout_choices must be a sequence of floats, got {type(choices).__name__}.")
    coerced = [_coerce_dropout(item) for item in choices]
    if not coerced:
        raise ValueError("dropout_choices must contain at least one choice.")
    deduped: dict[float, float] = {}
    for val in coerced:
        deduped.setdefault(round(val, 8), val)
    return tuple(deduped.values())


def _validate_lr_choices(choices: Sequence[Any]) -> tuple[float, ...]:
    if isinstance(choices, (str, bytes)) or not isinstance(choices, Sequence):
        raise ValueError(f"lr_choices must be a sequence of floats, got {type(choices).__name__}.")
    coerced = [_coerce_positive_float("lr_choices", item) for item in choices]
    if not coerced:
        raise ValueError("lr_choices must contain at least one choice.")
    deduped: dict[float, float] = {}
    for val in coerced:
        deduped.setdefault(round(val, 10), val)
    return tuple(deduped.values())


@dataclass(frozen=True)
class Chromosome:
    """Validated discrete architecture and training hyperparameter genome."""

    model_type: str
    seq_len: int
    hidden_size: int
    num_layers: int
    conv_filters: int | None = None
    kernel_size: int | None = None
    dropout: float = 0.2
    lr: float = 1e-3

    def __post_init__(self) -> None:
        canonical_type = normalize_model_type(self.model_type)
        seq_len_i = _coerce_positive_int("seq_len", self.seq_len)
        hidden_size_i = _coerce_positive_int("hidden_size", self.hidden_size)
        num_layers_i = _coerce_positive_int("num_layers", self.num_layers)
        dropout_f = _coerce_dropout(self.dropout)
        lr_f = _coerce_positive_float("lr", self.lr)

        if canonical_type == "lstm":
            if self.conv_filters is not None or self.kernel_size is not None:
                raise ValueError(
                    "model_type='lstm' forbids Conv1D genes; conv_filters and kernel_size must be None, "
                    f"got conv_filters={self.conv_filters!r}, kernel_size={self.kernel_size!r}."
                )
            conv_filters_v: int | None = None
            kernel_size_v: int | None = None
        else:
            if self.conv_filters is None:
                raise ValueError("model_type='lstm_cnn' requires conv_filters >= 1, got None.")
            if self.kernel_size is None:
                raise ValueError("model_type='lstm_cnn' requires kernel_size >= 1, got None.")
            conv_filters_v = _coerce_positive_int("conv_filters", self.conv_filters)
            kernel_size_v = _coerce_positive_int("kernel_size", self.kernel_size)

        object.__setattr__(self, "model_type", canonical_type)
        object.__setattr__(self, "seq_len", seq_len_i)
        object.__setattr__(self, "hidden_size", hidden_size_i)
        object.__setattr__(self, "num_layers", num_layers_i)
        object.__setattr__(self, "conv_filters", conv_filters_v)
        object.__setattr__(self, "kernel_size", kernel_size_v)
        object.__setattr__(self, "dropout", dropout_f)
        object.__setattr__(self, "lr", lr_f)

    def memo_key(self) -> tuple[Any, ...]:
        """Return canonical hashable key omitting unused Conv1D variation for LSTM."""
        return (
            self.model_type,
            self.seq_len,
            self.hidden_size,
            self.num_layers,
            self.conv_filters,
            self.kernel_size,
            round(self.dropout, 8),
            round(self.lr, 10),
        )

    def to_model_kwargs(
        self,
        input_dim: int = 67,
        output_dim: int = 6,
        skip_connection: bool = True,
    ) -> dict[str, Any]:
        """Return kwargs directly accepted by ``build_model(self.model_type, ...)``."""
        in_dim = _coerce_positive_int("input_dim", input_dim)
        out_dim = _coerce_positive_int("output_dim", output_dim)
        if not isinstance(skip_connection, bool):
            raise ValueError(f"skip_connection must be a bool, got {skip_connection!r}.")
        kwargs: dict[str, Any] = {
            "input_dim": in_dim,
            "output_dim": out_dim,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
        }
        if self.model_type == "lstm_cnn":
            kwargs["conv_filters"] = self.conv_filters
            kwargs["kernel_size"] = self.kernel_size
            kwargs["skip_connection"] = skip_connection
        return kwargs

    def to_train_kwargs(self) -> dict[str, Any]:
        """Return sequence-length and optimizer learning-rate kwargs for training."""
        return {
            "seq_len": self.seq_len,
            "lr": self.lr,
        }

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON/CSV-friendly dictionary representation of all chromosome fields."""
        return {
            "model_type": self.model_type,
            "seq_len": self.seq_len,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "conv_filters": self.conv_filters,
            "kernel_size": self.kernel_size,
            "dropout": self.dropout,
            "lr": self.lr,
        }


@dataclass(frozen=True)
class SearchSpace:
    """Discrete hyperparameter search space for GA-LSTM or GA-LSTM-CNN."""

    model_type: str
    seq_len_choices: tuple[int, ...] = DEFAULT_SEQ_LEN_CHOICES
    hidden_size_choices: tuple[int, ...] = DEFAULT_HIDDEN_SIZE_CHOICES
    num_layers_choices: tuple[int, ...] = DEFAULT_NUM_LAYERS_CHOICES
    conv_filters_choices: tuple[int, ...] = ()
    kernel_size_choices: tuple[int, ...] = ()
    dropout_choices: tuple[float, ...] = DEFAULT_DROPOUT_CHOICES
    lr_choices: tuple[float, ...] = DEFAULT_LR_CHOICES

    def __post_init__(self) -> None:
        canonical_type = normalize_model_type(self.model_type)
        seq_choices = _validate_int_choices("seq_len_choices", self.seq_len_choices)
        hidden_choices = _validate_int_choices("hidden_size_choices", self.hidden_size_choices)
        layer_choices = _validate_int_choices("num_layers_choices", self.num_layers_choices)
        dropout_choices = _validate_dropout_choices(self.dropout_choices)
        lr_choices = _validate_lr_choices(self.lr_choices)

        if canonical_type == "lstm":
            conv_choices = _validate_int_choices(
                "conv_filters_choices", self.conv_filters_choices, allow_empty=True
            )
            kernel_choices = _validate_int_choices(
                "kernel_size_choices", self.kernel_size_choices, allow_empty=True
            )
            if conv_choices or kernel_choices:
                raise ValueError(
                    "SearchSpace for 'lstm' must keep conv_filters_choices=() and "
                    "kernel_size_choices=() to prevent neutral Conv1D genes."
                )
        else:
            conv_choices = _validate_int_choices(
                "conv_filters_choices", self.conv_filters_choices, allow_empty=False
            )
            kernel_choices = _validate_int_choices(
                "kernel_size_choices", self.kernel_size_choices, allow_empty=False
            )

        object.__setattr__(self, "model_type", canonical_type)
        object.__setattr__(self, "seq_len_choices", seq_choices)
        object.__setattr__(self, "hidden_size_choices", hidden_choices)
        object.__setattr__(self, "num_layers_choices", layer_choices)
        object.__setattr__(self, "conv_filters_choices", conv_choices)
        object.__setattr__(self, "kernel_size_choices", kernel_choices)
        object.__setattr__(self, "dropout_choices", dropout_choices)
        object.__setattr__(self, "lr_choices", lr_choices)

    def active_genes(self) -> tuple[str, ...]:
        """Return ordered tuple of active evolvable gene names for this model type."""
        if self.model_type == "lstm":
            return _LSTM_ACTIVE_GENES
        return _LSTM_CNN_ACTIVE_GENES

    def gene_choices(self, gene: str) -> tuple[Any, ...]:
        """Return discrete domain tuple for an active gene."""
        if gene not in self.active_genes():
            raise ValueError(f"Gene {gene!r} is not active for model_type={self.model_type!r}.")
        return tuple(getattr(self, f"{gene}_choices"))

    def domain_size(self) -> int:
        """Return total Cartesian product cardinality of the active search space."""
        total = 1
        for gene in self.active_genes():
            total *= len(self.gene_choices(gene))
        return total

    def contains(self, chromosome: Chromosome) -> bool:
        """Return True iff ``chromosome`` matches ``model_type`` and discrete gene bounds."""
        if not isinstance(chromosome, Chromosome):
            return False
        if chromosome.model_type != self.model_type:
            return False
        if self.model_type == "lstm" and (
            chromosome.conv_filters is not None or chromosome.kernel_size is not None
        ):
            return False
        for gene in self.active_genes():
            val_key = _canonical_gene_key(gene, getattr(chromosome, gene))
            choice_keys = {_canonical_gene_key(gene, c) for c in self.gene_choices(gene)}
            if val_key not in choice_keys:
                return False
        return True


def get_default_search_space(model_type: str) -> SearchSpace:
    """Return the canonical Phase 3 discrete SearchSpace for 'lstm' or 'lstm_cnn'."""
    canonical_type = normalize_model_type(model_type)
    if canonical_type == "lstm":
        return SearchSpace(model_type="lstm")
    return SearchSpace(
        model_type="lstm_cnn",
        conv_filters_choices=DEFAULT_CONV_FILTERS_CHOICES,
        kernel_size_choices=DEFAULT_KERNEL_SIZE_CHOICES,
    )


def sample_random_chromosome(
    search_space: SearchSpace,
    rng: random.Random | None = None,
) -> Chromosome:
    """Sample a single valid Chromosome uniformly from ``search_space``."""
    local_rng = _resolve_rng(rng)
    genes = {
        gene: local_rng.choice(search_space.gene_choices(gene))
        for gene in search_space.active_genes()
    }
    return Chromosome(model_type=search_space.model_type, **genes)


def sample_initial_population(
    search_space: SearchSpace,
    population_size: int,
    rng: random.Random | None = None,
    unique: bool = True,
) -> list[Chromosome]:
    """Sample an initial population of ``population_size`` valid chromosomes."""
    pop_size = _coerce_positive_int("population_size", population_size)
    local_rng = _resolve_rng(rng)

    if not unique:
        return [sample_random_chromosome(search_space, local_rng) for _ in range(pop_size)]

    population: list[Chromosome] = []
    seen: set[tuple[Any, ...]] = set()
    max_attempts = pop_size * 20

    for _ in range(max_attempts):
        if len(population) >= pop_size:
            break
        candidate = sample_random_chromosome(search_space, local_rng)
        key = candidate.memo_key()
        if key not in seen:
            seen.add(key)
            population.append(candidate)

    while len(population) < pop_size:
        population.append(sample_random_chromosome(search_space, local_rng))

    return population


def tournament_selection(
    population: Sequence[Chromosome],
    fitnesses: Sequence[float],
    k: int = 3,
    rng: random.Random | None = None,
) -> Chromosome:
    """Select one individual via k-way minimizing tournament selection with replacement."""
    if not population:
        raise ValueError("population must be non-empty.")
    if len(population) != len(fitnesses):
        raise ValueError(
            f"population length ({len(population)}) must equal fitnesses length ({len(fitnesses)})."
        )
    tourney_k = _coerce_positive_int("k", k)
    local_rng = _resolve_rng(rng)

    participant_indices = local_rng.choices(range(len(population)), k=tourney_k)
    winner_idx = min(
        participant_indices,
        key=lambda idx: (
            math.inf if math.isnan(float(fitnesses[idx])) else float(fitnesses[idx])
        ),
    )
    return population[winner_idx]


def uniform_crossover(
    parent_a: Chromosome,
    parent_b: Chromosome,
    rng: random.Random | None = None,
    crossover_rate: float = 0.8,
) -> Chromosome:
    """Perform uniform per-gene crossover between two same-model chromosomes."""
    if parent_a.model_type != parent_b.model_type:
        raise ValueError(
            "uniform_crossover requires matching model_type; got "
            f"{parent_a.model_type!r} vs {parent_b.model_type!r}."
        )
    rate = _coerce_probability("crossover_rate", crossover_rate)
    local_rng = _resolve_rng(rng)

    if local_rng.random() >= rate:
        return parent_a

    active_genes = _LSTM_ACTIVE_GENES if parent_a.model_type == "lstm" else _LSTM_CNN_ACTIVE_GENES
    child_genes = {
        gene: getattr(parent_a, gene) if local_rng.random() < 0.5 else getattr(parent_b, gene)
        for gene in active_genes
    }
    return Chromosome(model_type=parent_a.model_type, **child_genes)


def mutate_chromosome(
    chromosome: Chromosome,
    search_space: SearchSpace,
    rng: random.Random | None = None,
    mutation_rate: float = 0.2,
) -> Chromosome:
    """Independently mutate active genes within ``search_space`` (non-trivial when >1 choice)."""
    if chromosome.model_type != search_space.model_type:
        raise ValueError(
            "mutate_chromosome requires matching model_type; got "
            f"{chromosome.model_type!r} vs {search_space.model_type!r}."
        )
    rate = _coerce_probability("mutation_rate", mutation_rate)
    local_rng = _resolve_rng(rng)

    mutated_genes: dict[str, Any] = {}
    for gene in search_space.active_genes():
        current = getattr(chromosome, gene)
        choices = search_space.gene_choices(gene)
        if local_rng.random() < rate:
            cur_key = _canonical_gene_key(gene, current)
            alternatives = [c for c in choices if _canonical_gene_key(gene, c) != cur_key]
            mutated_genes[gene] = local_rng.choice(alternatives) if alternatives else current
        else:
            mutated_genes[gene] = current

    return Chromosome(model_type=chromosome.model_type, **mutated_genes)


__all__ = [
    "Chromosome",
    "DEFAULT_CONV_FILTERS_CHOICES",
    "DEFAULT_DROPOUT_CHOICES",
    "DEFAULT_HIDDEN_SIZE_CHOICES",
    "DEFAULT_KERNEL_SIZE_CHOICES",
    "DEFAULT_LR_CHOICES",
    "DEFAULT_NUM_LAYERS_CHOICES",
    "DEFAULT_SEQ_LEN_CHOICES",
    "SearchSpace",
    "get_default_search_space",
    "mutate_chromosome",
    "sample_initial_population",
    "sample_random_chromosome",
    "tournament_selection",
    "uniform_crossover",
]
