"""Genetic Algorithm architecture & hyperparameter search package."""

from __future__ import annotations

from src.ga.optimizer import (
    GA_CHECKPOINT_FILENAMES,
    GA_HISTORY_COLUMNS,
    GAConfig,
    GARunResult,
    retrain_best_chromosome,
    run_ga,
    run_ga_and_retrain,
    write_ga_history_csv,
)
from src.ga.proxy import (
    GPUSplitCache,
    ProxyConfig,
    ProxyEvalResult,
    ProxyEvaluator,
)
from src.ga.search_space import (
    DEFAULT_CONV_FILTERS_CHOICES,
    DEFAULT_DROPOUT_CHOICES,
    DEFAULT_HIDDEN_SIZE_CHOICES,
    DEFAULT_KERNEL_SIZE_CHOICES,
    DEFAULT_LR_CHOICES,
    DEFAULT_NUM_LAYERS_CHOICES,
    DEFAULT_SEQ_LEN_CHOICES,
    Chromosome,
    SearchSpace,
    get_default_search_space,
    mutate_chromosome,
    sample_initial_population,
    sample_random_chromosome,
    tournament_selection,
    uniform_crossover,
)

__all__ = [
    "Chromosome",
    "DEFAULT_CONV_FILTERS_CHOICES",
    "DEFAULT_DROPOUT_CHOICES",
    "DEFAULT_HIDDEN_SIZE_CHOICES",
    "DEFAULT_KERNEL_SIZE_CHOICES",
    "DEFAULT_LR_CHOICES",
    "DEFAULT_NUM_LAYERS_CHOICES",
    "DEFAULT_SEQ_LEN_CHOICES",
    "GAConfig",
    "GARunResult",
    "GA_CHECKPOINT_FILENAMES",
    "GA_HISTORY_COLUMNS",
    "GPUSplitCache",
    "ProxyConfig",
    "ProxyEvalResult",
    "ProxyEvaluator",
    "SearchSpace",
    "get_default_search_space",
    "mutate_chromosome",
    "retrain_best_chromosome",
    "run_ga",
    "run_ga_and_retrain",
    "sample_initial_population",
    "sample_random_chromosome",
    "tournament_selection",
    "uniform_crossover",
    "write_ga_history_csv",
]
