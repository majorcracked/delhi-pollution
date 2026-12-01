"""Genetic Algorithm optimization engine, atomic CSV logging, and full-split retraining."""

from __future__ import annotations

import csv
import math
import numbers
import time
import random
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from src.data import PreparedData, create_dataloaders, prepare_or_load_data
from src.ga.proxy import GPUSplitCache, ProxyConfig, ProxyEvalResult, ProxyEvaluator
from src.ga.search_space import (
    Chromosome,
    SearchSpace,
    get_default_search_space,
    mutate_chromosome,
    sample_initial_population,
    tournament_selection,
    uniform_crossover,
)
from src.models import build_model, normalize_model_type
from src.train import (
    BASELINE_DEFAULT_CONFIG,
    TrainResult,
    _atomic_json_dump,
    _atomic_write,
    _normalize_unique_models,
    _validate_eta_min,
    _validate_huber_beta,
    _validate_target_mode,
    resolve_device,
    set_seed,
    train_model,
)

GA_HISTORY_COLUMNS: tuple[str, ...] = (
    "model_type",
    "generation",
    "individual_idx",
    "eval_idx",
    "seq_len",
    "hidden_size",
    "num_layers",
    "conv_filters",
    "kernel_size",
    "dropout",
    "lr",
    "val_loss",
    "best_epoch",
    "eval_time_s",
    "cache_hit",
    "is_best_in_gen",
    "best_so_far_val_loss",
    "status",
)

GA_CHECKPOINT_FILENAMES: dict[str, str] = {
    "lstm": "ga_lstm_best.pt",
    "lstm_cnn": "ga_lstm_cnn_best.pt",
}


def _coerce_int_bound(
    name: str,
    value: Any,
    minimum: int,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    int_val = int(value)
    if int_val < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}.")
    if maximum is not None and int_val > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value!r}.")
    return int_val


def _coerce_rate(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite real number in [0.0, 1.0], got {value!r}.")
    float_val = float(value)
    if not math.isfinite(float_val) or not (0.0 <= float_val <= 1.0):
        raise ValueError(f"{name} must be finite and in [0.0, 1.0], got {value!r}.")
    return float_val


def _coerce_csv_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, numbers.Integral):
        return bool(int(value))
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes"}:
            return True
        if normalized in {"false", "0", "no"}:
            return False
    raise ValueError(f"Expected boolean value for CSV field, got {value!r}.")


def _format_optional_int(value: Any) -> int | str:
    if value is None or value == "":
        return ""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        if isinstance(value, str):
            return int(value.strip())
        raise ValueError(f"Expected int or empty/None, got {value!r}.")
    return int(value)


@dataclass(frozen=True)
class GAConfig:
    """Validated configuration for deterministic Genetic Algorithm search."""

    population_size: int = 15
    iterations: int = 15
    elitism_count: int = 2
    tournament_size: int = 3
    crossover_rate: float = 0.8
    mutation_rate: float = 0.2
    seed: int = 42

    def __post_init__(self) -> None:
        pop_i = _coerce_int_bound("population_size", self.population_size, 1)
        iter_i = _coerce_int_bound("iterations", self.iterations, 1)
        elite_i = _coerce_int_bound("elitism_count", self.elitism_count, 0, pop_i)
        tourney_i = _coerce_int_bound("tournament_size", self.tournament_size, 1)
        cx_f = _coerce_rate("crossover_rate", self.crossover_rate)
        mut_f = _coerce_rate("mutation_rate", self.mutation_rate)
        if isinstance(self.seed, bool) or not isinstance(self.seed, numbers.Integral):
            raise ValueError(f"seed must be an integer, got {self.seed!r}.")
        seed_i = int(self.seed)

        object.__setattr__(self, "population_size", pop_i)
        object.__setattr__(self, "iterations", iter_i)
        object.__setattr__(self, "elitism_count", elite_i)
        object.__setattr__(self, "tournament_size", tourney_i)
        object.__setattr__(self, "crossover_rate", cx_f)
        object.__setattr__(self, "mutation_rate", mut_f)
        object.__setattr__(self, "seed", seed_i)


@dataclass
class GARunResult:
    """Summary of a completed GA search for a single model family."""

    model_type: str
    best_chromosome: Chromosome
    best_val_loss: float
    best_epoch: int
    history_rows: list[dict[str, Any]]
    unique_evals: int
    cache_hits: int
    total_time_s: float


def _normalize_history_row(row: Mapping[str, Any]) -> dict[str, Any]:
    missing = [col for col in GA_HISTORY_COLUMNS if col not in row]
    if missing:
        raise KeyError(f"GA history row missing required columns: {missing}")

    return {
        "model_type": str(row["model_type"]),
        "generation": int(row["generation"]),
        "individual_idx": int(row["individual_idx"]),
        "eval_idx": int(row["eval_idx"]),
        "seq_len": int(row["seq_len"]),
        "hidden_size": int(row["hidden_size"]),
        "num_layers": int(row["num_layers"]),
        "conv_filters": _format_optional_int(row["conv_filters"]),
        "kernel_size": _format_optional_int(row["kernel_size"]),
        "dropout": float(row["dropout"]),
        "lr": float(row["lr"]),
        "val_loss": float(row["val_loss"]),
        "best_epoch": int(row["best_epoch"]),
        "eval_time_s": float(row["eval_time_s"]),
        "cache_hit": _coerce_csv_bool(row["cache_hit"]),
        "is_best_in_gen": _coerce_csv_bool(row["is_best_in_gen"]),
        "best_so_far_val_loss": float(row["best_so_far_val_loss"]),
        "status": str(row["status"]),
    }


def write_ga_history_csv(
    rows: Sequence[Mapping[str, Any]],
    csv_path: str | Path,
) -> Path:
    """Atomically write GA evaluation history rows to UTF-8 CSV with exact 18-column schema."""
    normalized_rows = [_normalize_history_row(row) for row in rows]
    target = Path(csv_path)

    def _write_csv(tmp_path: Path) -> None:
        with tmp_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=GA_HISTORY_COLUMNS,
                extrasaction="raise",
            )
            writer.writeheader()
            writer.writerows(normalized_rows)

    return _atomic_write(target, _write_csv)


def _coerce_eval_result(raw_result: Any) -> ProxyEvalResult:
    if isinstance(raw_result, ProxyEvalResult):
        return raw_result
    return ProxyEvalResult(
        val_loss=float(raw_result.val_loss),
        best_epoch=int(raw_result.best_epoch),
        eval_time_s=float(raw_result.eval_time_s),
        status=str(raw_result.status),
        error=getattr(raw_result, "error", None),
    )


def _rank_key(result: ProxyEvalResult, idx: int) -> tuple[bool, float, int]:
    val = float(result.val_loss)
    is_failed = (result.status != "ok") or (not math.isfinite(val))
    safe_val = math.inf if not math.isfinite(val) else val
    return (is_failed, safe_val, idx)


def _selection_fitness(result: ProxyEvalResult) -> float:
    val = float(result.val_loss)
    if result.status != "ok" or not math.isfinite(val):
        return math.inf
    return val


def _select_parent_pair(
    population: Sequence[Chromosome],
    selection_fitnesses: Sequence[float],
    tournament_size: int,
    rng: random.Random,
) -> tuple[Chromosome, Chromosome]:
    parent_a = tournament_selection(
        population, selection_fitnesses, k=tournament_size, rng=rng
    )
    parent_b = tournament_selection(
        population, selection_fitnesses, k=tournament_size, rng=rng
    )
    unique_keys = {chrom.memo_key() for chrom in population}
    if len(unique_keys) >= 2 and parent_b.memo_key() == parent_a.memo_key():
        for _ in range(5):
            candidate = tournament_selection(
                population, selection_fitnesses, k=tournament_size, rng=rng
            )
            if candidate.memo_key() != parent_a.memo_key():
                parent_b = candidate
                break
        if parent_b.memo_key() == parent_a.memo_key():
            distinct_ok = [
                chrom
                for chrom, fit in zip(population, selection_fitnesses)
                if math.isfinite(fit) and chrom.memo_key() != parent_a.memo_key()
            ]
            fallback_pool = distinct_ok or [
                chrom
                for chrom in population
                if chrom.memo_key() != parent_a.memo_key()
            ]
            if fallback_pool:
                parent_b = rng.choice(fallback_pool)
    return parent_a, parent_b


def _build_next_population(
    population: Sequence[Chromosome],
    gen_results: Sequence[ProxyEvalResult],
    ga_config: GAConfig,
    search_space: SearchSpace,
    rng: random.Random,
) -> list[Chromosome]:
    sorted_indices = sorted(
        range(len(population)),
        key=lambda idx: _rank_key(gen_results[idx], idx),
    )
    next_population: list[Chromosome] = [
        population[idx] for idx in sorted_indices[: ga_config.elitism_count]
    ]
    selection_fitnesses = [_selection_fitness(res) for res in gen_results]

    while len(next_population) < ga_config.population_size:
        parent_a, parent_b = _select_parent_pair(
            population=population,
            selection_fitnesses=selection_fitnesses,
            tournament_size=ga_config.tournament_size,
            rng=rng,
        )
        child = uniform_crossover(
            parent_a,
            parent_b,
            rng=rng,
            crossover_rate=ga_config.crossover_rate,
        )
        child = mutate_chromosome(
            child,
            search_space,
            rng=rng,
            mutation_rate=ga_config.mutation_rate,
        )
        next_population.append(child)

    return next_population


def _build_history_row(
    *,
    model_type: str,
    generation: int,
    individual_idx: int,
    eval_idx: int,
    chromosome: Chromosome,
    result: ProxyEvalResult,
    eval_time_s: float,
    cache_hit: bool,
    is_best_in_gen: bool,
    best_so_far_val_loss: float,
) -> dict[str, Any]:
    return {
        "model_type": model_type,
        "generation": generation,
        "individual_idx": individual_idx,
        "eval_idx": eval_idx,
        "seq_len": chromosome.seq_len,
        "hidden_size": chromosome.hidden_size,
        "num_layers": chromosome.num_layers,
        "conv_filters": "" if chromosome.conv_filters is None else int(chromosome.conv_filters),
        "kernel_size": "" if chromosome.kernel_size is None else int(chromosome.kernel_size),
        "dropout": float(chromosome.dropout),
        "lr": float(chromosome.lr),
        "val_loss": float(result.val_loss),
        "best_epoch": int(result.best_epoch),
        "eval_time_s": float(eval_time_s),
        "cache_hit": bool(cache_hit),
        "is_best_in_gen": bool(is_best_in_gen),
        "best_so_far_val_loss": float(best_so_far_val_loss),
        "status": str(result.status),
    }


def run_ga(
    model_type: str,
    evaluator: Any,
    ga_config: GAConfig = GAConfig(),
    search_space: SearchSpace | None = None,
    history_csv_path: str | Path | None = None,
    prior_history_rows: Sequence[Mapping[str, Any]] = (),
    verbose: bool = True,
) -> GARunResult:
    """Run deterministic Genetic Algorithm search with memoization, elitism, and atomic CSV logging."""
    if not isinstance(ga_config, GAConfig):
        raise TypeError(f"ga_config must be GAConfig, got {type(ga_config).__name__}.")

    canonical_type = normalize_model_type(model_type)
    if search_space is None:
        resolved_space = get_default_search_space(canonical_type)
    else:
        if not isinstance(search_space, SearchSpace):
            raise TypeError(
                f"search_space must be SearchSpace, got {type(search_space).__name__}."
            )
        if search_space.model_type != canonical_type:
            raise ValueError(
                f"search_space.model_type ({search_space.model_type!r}) does not match "
                f"model_type ({canonical_type!r})."
            )
        resolved_space = search_space

    seed_offset = 0 if canonical_type == "lstm" else 1000
    rng = random.Random(ga_config.seed + seed_offset)
    population = sample_initial_population(
        resolved_space,
        ga_config.population_size,
        rng=rng,
        unique=True,
    )

    memo_cache: dict[tuple[Any, ...], ProxyEvalResult] = {}
    best_so_far_val_loss = float("inf")
    best_rank_score: tuple[bool, float] = (False, -math.inf)
    best_chromosome: Chromosome | None = None
    best_result: ProxyEvalResult | None = None

    history_rows: list[dict[str, Any]] = []
    eval_idx = 0
    unique_evals = 0
    cache_hits = 0
    ok_count = 0

    start_time = time.perf_counter()

    for generation in range(1, ga_config.iterations + 1):
        gen_start = time.perf_counter()
        gen_results: list[ProxyEvalResult] = []
        gen_records: list[tuple[Chromosome, ProxyEvalResult, float, bool, int, float]] = []

        for ind_idx, chrom in enumerate(population):
            key = chrom.memo_key()
            cached = memo_cache.get(key)
            if cached is not None:
                res = cached
                cache_hit = True
                eval_time_s = 0.0
                cache_hits += 1
            else:
                res = _coerce_eval_result(evaluator.evaluate(chrom))
                memo_cache[key] = res
                cache_hit = False
                eval_time_s = float(res.eval_time_s)
                unique_evals += 1

            eval_idx += 1
            val_loss_f = float(res.val_loss)
            is_ok = res.status == "ok" and math.isfinite(val_loss_f)
            if is_ok:
                ok_count += 1

            # Prefer any finite "ok" result over "failed"; break ties by lower val_loss.
            cand_score = (is_ok, -val_loss_f if math.isfinite(val_loss_f) else -math.inf)
            if cand_score > best_rank_score:
                best_rank_score = cand_score
                best_so_far_val_loss = val_loss_f
                best_chromosome = chrom
                best_result = res

            gen_results.append(res)
            gen_records.append(
                (chrom, res, eval_time_s, cache_hit, eval_idx, best_so_far_val_loss)
            )

        best_gen_idx = min(
            range(len(gen_results)),
            key=lambda idx: _rank_key(gen_results[idx], idx),
        )

        for ind_idx, (
            chrom,
            res,
            eval_time_s,
            cache_hit,
            row_eval_idx,
            row_best_so_far,
        ) in enumerate(gen_records):
            history_rows.append(
                _build_history_row(
                    model_type=canonical_type,
                    generation=generation,
                    individual_idx=ind_idx,
                    eval_idx=row_eval_idx,
                    chromosome=chrom,
                    result=res,
                    eval_time_s=eval_time_s,
                    cache_hit=cache_hit,
                    is_best_in_gen=(ind_idx == best_gen_idx),
                    best_so_far_val_loss=row_best_so_far,
                )
            )

        if history_csv_path is not None:
            write_ga_history_csv([*prior_history_rows, *history_rows], history_csv_path)

        if verbose:
            gen_best_res = gen_results[best_gen_idx]
            gen_elapsed = time.perf_counter() - gen_start
            print(
                f"[GA-{canonical_type}] gen {generation:02d}/{ga_config.iterations:02d} | "
                f"gen_best={gen_best_res.val_loss:.6f} ({gen_best_res.status}) | "
                f"best_so_far={best_so_far_val_loss:.6f} | "
                f"unique={unique_evals} hits={cache_hits} ({gen_elapsed:.2f}s)"
            )

        if generation < ga_config.iterations:
            population = _build_next_population(
                population=population,
                gen_results=gen_results,
                ga_config=ga_config,
                search_space=resolved_space,
                rng=rng,
            )

    if ok_count == 0 or best_chromosome is None or best_result is None:
        raise RuntimeError(
            f"All {eval_idx} GA evaluations failed for model_type={canonical_type!r}."
        )

    total_time_s = round(time.perf_counter() - start_time, 4)
    return GARunResult(
        model_type=canonical_type,
        best_chromosome=best_chromosome,
        best_val_loss=float(best_result.val_loss),
        best_epoch=int(best_result.best_epoch),
        history_rows=history_rows,
        unique_evals=unique_evals,
        cache_hits=cache_hits,
        total_time_s=total_time_s,
    )


def _build_retrain_config(
    chromosome: Chromosome,
    *,
    batch_size: int,
    val_batch_size: int,
    min_input_obs_ratio: float,
    num_workers: int,
    weight_decay: float,
    epochs: int,
    patience: int,
    lr_patience: int | None,
    min_delta: float,
    max_grad_norm: float | None,
    use_amp: bool,
    seed: int,
    max_train_batches: int | None,
    max_val_batches: int | None,
    proxy_val_loss: float | None = None,
    eta_min: float = BASELINE_DEFAULT_CONFIG["eta_min"],
    huber_beta: float = BASELINE_DEFAULT_CONFIG["huber_beta"],
    target_mode: str = BASELINE_DEFAULT_CONFIG["target_mode"],
) -> dict[str, Any]:
    eta_min_f = _validate_eta_min(eta_min)
    huber_beta_f = _validate_huber_beta(huber_beta)
    target_mode_s = _validate_target_mode(target_mode)
    effective_eta_min = min(eta_min_f, float(chromosome.lr))
    return {
        "seq_len": int(chromosome.seq_len),
        "batch_size": int(batch_size),
        "val_batch_size": int(val_batch_size),
        "min_input_obs_ratio": float(min_input_obs_ratio),
        "num_workers": int(num_workers),
        "lr": float(chromosome.lr),
        "weight_decay": float(weight_decay),
        "epochs": int(epochs),
        "patience": int(patience),
        "lr_patience": int(lr_patience) if lr_patience is not None else None,
        "min_delta": float(min_delta),
        "max_grad_norm": float(max_grad_norm) if max_grad_norm is not None else None,
        "use_amp": bool(use_amp),
        "seed": int(seed),
        "max_train_batches": max_train_batches,
        "max_val_batches": max_val_batches,
        "scheduler": "CosineAnnealingLR",
        "eta_min": float(effective_eta_min),
        "loss_type": "huber",
        "huber_beta": float(huber_beta_f),
        "target_mode": target_mode_s,
        "ga_chromosome": chromosome.to_dict(),
        "ga_proxy_val_loss": float(proxy_val_loss) if proxy_val_loss is not None else None,
    }


def retrain_best_chromosome(
    chromosome: Chromosome,
    prepared: PreparedData,
    checkpoint_path: str | Path,
    epochs: int = BASELINE_DEFAULT_CONFIG["epochs"],
    patience: int = BASELINE_DEFAULT_CONFIG["patience"],
    lr_patience: int | None = None,
    min_delta: float = BASELINE_DEFAULT_CONFIG["min_delta"],
    batch_size: int = BASELINE_DEFAULT_CONFIG["batch_size"],
    val_batch_size: int = BASELINE_DEFAULT_CONFIG["val_batch_size"],
    min_input_obs_ratio: float = BASELINE_DEFAULT_CONFIG["min_input_obs_ratio"],
    num_workers: int = 0,
    weight_decay: float = BASELINE_DEFAULT_CONFIG["weight_decay"],
    max_grad_norm: float | None = BASELINE_DEFAULT_CONFIG["max_grad_norm"],
    use_amp: bool = BASELINE_DEFAULT_CONFIG["use_amp"],
    seed: int = BASELINE_DEFAULT_CONFIG["seed"],
    max_train_batches: int | None = None,
    max_val_batches: int | None = None,
    proxy_val_loss: float | None = None,
    device: str | torch.device | None = None,
    verbose: bool = True,
    eta_min: float = BASELINE_DEFAULT_CONFIG["eta_min"],
    huber_beta: float = BASELINE_DEFAULT_CONFIG["huber_beta"],
    residual_target: bool = True,
) -> TrainResult:
    """Retrain a winning GA chromosome on the full train/val splits using its evolved seq_len."""
    if not isinstance(chromosome, Chromosome):
        raise TypeError(f"Expected Chromosome, got {type(chromosome).__name__}.")
    if not isinstance(prepared, PreparedData):
        raise TypeError(f"Expected PreparedData, got {type(prepared).__name__}.")
    if not isinstance(residual_target, bool):
        raise ValueError(f"residual_target must be a bool, got {residual_target!r}.")

    eta_min_f = _validate_eta_min(eta_min)
    huber_beta_f = _validate_huber_beta(huber_beta)
    target_mode = "residual" if residual_target else "absolute"

    set_seed(seed)
    loaders = create_dataloaders(
        prepared,
        seq_len=chromosome.seq_len,
        batch_size=batch_size,
        val_batch_size=val_batch_size,
        min_input_obs_ratio=min_input_obs_ratio,
        num_workers=num_workers,
        seed=seed,
        residual_target=residual_target,
    )

    input_dim = len(prepared.feature_names)
    output_dim = len(prepared.scaler.target_columns)
    model = build_model(
        chromosome.model_type,
        **chromosome.to_model_kwargs(input_dim=input_dim, output_dim=output_dim),
    )
    train_config = _build_retrain_config(
        chromosome,
        batch_size=batch_size,
        val_batch_size=val_batch_size,
        min_input_obs_ratio=min_input_obs_ratio,
        num_workers=num_workers,
        weight_decay=weight_decay,
        epochs=epochs,
        patience=patience,
        lr_patience=lr_patience,
        min_delta=min_delta,
        max_grad_norm=max_grad_norm,
        use_amp=use_amp,
        seed=seed,
        max_train_batches=max_train_batches,
        max_val_batches=max_val_batches,
        proxy_val_loss=proxy_val_loss,
        eta_min=eta_min_f,
        huber_beta=huber_beta_f,
        target_mode=target_mode,
    )

    return train_model(
        model,
        loaders["train"],
        loaders["val"],
        epochs=epochs,
        lr=chromosome.lr,
        weight_decay=weight_decay,
        patience=patience,
        lr_patience=lr_patience,
        min_delta=min_delta,
        max_grad_norm=max_grad_norm,
        use_amp=use_amp,
        device=device,
        checkpoint_path=checkpoint_path,
        train_config=train_config,
        feature_names=prepared.feature_names,
        target_columns=prepared.scaler.target_columns,
        max_train_batches=max_train_batches,
        max_val_batches=max_val_batches,
        seed=seed,
        verbose=verbose,
        eta_min=eta_min_f,
        huber_beta=huber_beta_f,
        target_mode=target_mode,
    )


def _resolve_search_spaces(
    search_spaces: Mapping[str, SearchSpace] | None,
) -> dict[str, SearchSpace]:
    if search_spaces is None:
        return {}
    resolved: dict[str, SearchSpace] = {}
    for raw_key, space in search_spaces.items():
        canonical_key = normalize_model_type(raw_key)
        if not isinstance(space, SearchSpace):
            raise TypeError(
                f"search_spaces[{raw_key!r}] must be SearchSpace, got {type(space).__name__}."
            )
        if space.model_type != canonical_key:
            raise ValueError(
                f"search_spaces[{raw_key!r}] has mismatched model_type={space.model_type!r}."
            )
        resolved[canonical_key] = space
    return resolved


def run_ga_and_retrain(
    models: Sequence[str] = ("lstm", "lstm_cnn"),
    dataset_dir: str | Path = "dataset",
    cache_dir: str | Path = "checkpoints/preprocessing",
    checkpoint_dir: str | Path = "checkpoints",
    history_csv_path: str | Path = "results/ga_history.csv",
    summary_filename: str = "ga_training_summary.json",
    ga_config: GAConfig = GAConfig(),
    proxy_config: ProxyConfig = ProxyConfig(),
    search_spaces: Mapping[str, SearchSpace] | None = None,
    prepared: PreparedData | None = None,
    retrain_epochs: int = BASELINE_DEFAULT_CONFIG["epochs"],
    retrain_patience: int = BASELINE_DEFAULT_CONFIG["patience"],
    retrain_lr_patience: int | None = None,
    retrain_min_delta: float = BASELINE_DEFAULT_CONFIG["min_delta"],
    retrain_batch_size: int = BASELINE_DEFAULT_CONFIG["batch_size"],
    retrain_val_batch_size: int = BASELINE_DEFAULT_CONFIG["val_batch_size"],
    min_input_obs_ratio: float = BASELINE_DEFAULT_CONFIG["min_input_obs_ratio"],
    num_workers: int = 0,
    weight_decay: float = BASELINE_DEFAULT_CONFIG["weight_decay"],
    max_grad_norm: float | None = BASELINE_DEFAULT_CONFIG["max_grad_norm"],
    use_amp: bool = BASELINE_DEFAULT_CONFIG["use_amp"],
    retrain_seed: int | None = None,
    max_train_batches: int | None = None,
    max_val_batches: int | None = None,
    skip_retrain: bool = False,
    device: str | torch.device | None = None,
    verbose: bool = True,
    eta_min: float = BASELINE_DEFAULT_CONFIG["eta_min"],
    huber_beta: float = BASELINE_DEFAULT_CONFIG["huber_beta"],
    residual_target: bool | None = None,
) -> dict[str, Any]:
    """Run GA search across requested models, log CSV history, release VRAM, and retrain winners."""
    canonical_models = _normalize_unique_models(models)
    resolved_spaces = _resolve_search_spaces(search_spaces)
    if not isinstance(ga_config, GAConfig):
        raise TypeError(f"ga_config must be GAConfig, got {type(ga_config).__name__}.")
    if not isinstance(proxy_config, ProxyConfig):
        raise TypeError(f"proxy_config must be ProxyConfig, got {type(proxy_config).__name__}.")

    eta_min_f = _validate_eta_min(eta_min)
    huber_beta_f = _validate_huber_beta(huber_beta)
    resolved_residual_target = (
        (proxy_config.target_mode == "residual")
        if residual_target is None
        else residual_target
    )
    if not isinstance(resolved_residual_target, bool):
        raise ValueError(
            f"residual_target must be a bool or None, got {residual_target!r}."
        )
    resolved_target_mode = "residual" if resolved_residual_target else "absolute"

    if prepared is None:
        resolved_prepared = prepare_or_load_data(
            dataset_dir=dataset_dir,
            cache_dir=cache_dir,
        )
    else:
        if not isinstance(prepared, PreparedData):
            raise TypeError(f"Expected PreparedData, got {type(prepared).__name__}.")
        resolved_prepared = prepared

    input_dim = len(resolved_prepared.feature_names)
    output_dim = len(resolved_prepared.scaler.target_columns)
    effective_seed = ga_config.seed if retrain_seed is None else int(retrain_seed)
    history_target = Path(history_csv_path)
    ckpt_root = Path(checkpoint_dir)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    cache = GPUSplitCache(
        prepared=resolved_prepared,
        device=device,
        min_input_obs_ratio=proxy_config.min_input_obs_ratio,
        val_eval_start_offset=proxy_config.val_eval_start_offset,
        residual_target=(proxy_config.target_mode == "residual"),
    )

    ga_results: dict[str, GARunResult] = {}
    all_history_rows: list[dict[str, Any]] = []
    try:
        evaluator = ProxyEvaluator(cache=cache, config=proxy_config)
        for model_key in canonical_models:
            ga_res = run_ga(
                model_type=model_key,
                evaluator=evaluator,
                ga_config=ga_config,
                search_space=resolved_spaces.get(model_key),
                history_csv_path=history_target,
                prior_history_rows=all_history_rows,
                verbose=verbose,
            )
            ga_results[model_key] = ga_res
            all_history_rows.extend(ga_res.history_rows)
    finally:
        # Free ~275 MB GPU proxy tensors before full-split retraining starts.
        cache.release()

    if not all_history_rows:
        write_ga_history_csv([], history_target)

    resolved_device = resolve_device(device)
    model_summaries: dict[str, Any] = {}

    for model_key in canonical_models:
        ga_res = ga_results[model_key]
        best_chrom = ga_res.best_chromosome
        ga_stats = {
            "best_epoch": int(ga_res.best_epoch),
            "best_val_loss": float(ga_res.best_val_loss),
            "unique_evals": int(ga_res.unique_evals),
            "cache_hits": int(ga_res.cache_hits),
            "total_time_s": float(ga_res.total_time_s),
        }

        if skip_retrain:
            model_config = {
                "model_type": best_chrom.model_type,
                **best_chrom.to_model_kwargs(input_dim=input_dim, output_dim=output_dim),
            }
            model_summaries[model_key] = {
                "checkpoint_path": None,
                "seq_len": int(best_chrom.seq_len),
                "best_epoch": None,
                "best_val_loss": None,
                "best_val_mse": None,
                "target_mode": resolved_target_mode,
                "proxy_best_val_loss": float(ga_res.best_val_loss),
                "stopped_early": False,
                "total_time_s": 0.0,
                "device": str(resolved_device),
                "amp_enabled": bool(use_amp and resolved_device.type == "cuda"),
                "ga_stats": ga_stats,
                "chromosome": best_chrom.to_dict(),
                "model_config": model_config,
                "train_config": None,
                "history": [],
            }
            continue

        ckpt_path = ckpt_root / GA_CHECKPOINT_FILENAMES[model_key]
        train_config = _build_retrain_config(
            best_chrom,
            batch_size=retrain_batch_size,
            val_batch_size=retrain_val_batch_size,
            min_input_obs_ratio=min_input_obs_ratio,
            num_workers=num_workers,
            weight_decay=weight_decay,
            epochs=retrain_epochs,
            patience=retrain_patience,
            lr_patience=retrain_lr_patience,
            min_delta=retrain_min_delta,
            max_grad_norm=max_grad_norm,
            use_amp=use_amp,
            seed=effective_seed,
            max_train_batches=max_train_batches,
            max_val_batches=max_val_batches,
            proxy_val_loss=ga_res.best_val_loss,
            eta_min=eta_min_f,
            huber_beta=huber_beta_f,
            target_mode=resolved_target_mode,
        )
        retrain_res = retrain_best_chromosome(
            chromosome=best_chrom,
            prepared=resolved_prepared,
            checkpoint_path=ckpt_path,
            epochs=retrain_epochs,
            patience=retrain_patience,
            lr_patience=retrain_lr_patience,
            min_delta=retrain_min_delta,
            batch_size=retrain_batch_size,
            val_batch_size=retrain_val_batch_size,
            min_input_obs_ratio=min_input_obs_ratio,
            num_workers=num_workers,
            weight_decay=weight_decay,
            max_grad_norm=max_grad_norm,
            use_amp=use_amp,
            seed=effective_seed,
            max_train_batches=max_train_batches,
            max_val_batches=max_val_batches,
            proxy_val_loss=ga_res.best_val_loss,
            device=device,
            verbose=verbose,
            eta_min=eta_min_f,
            huber_beta=huber_beta_f,
            residual_target=resolved_residual_target,
        )
        model_summaries[model_key] = {
            "checkpoint_path": str(retrain_res.checkpoint_path),
            "seq_len": int(best_chrom.seq_len),
            "best_epoch": int(retrain_res.best_epoch),
            "best_val_loss": float(retrain_res.best_val_loss),
            "best_val_mse": (
                float(retrain_res.best_val_mse)
                if math.isfinite(retrain_res.best_val_mse)
                else None
            ),
            "target_mode": str(retrain_res.target_mode),
            "proxy_best_val_loss": float(ga_res.best_val_loss),
            "stopped_early": bool(retrain_res.stopped_early),
            "total_time_s": float(retrain_res.total_time_s),
            "device": str(retrain_res.device),
            "amp_enabled": bool(retrain_res.amp_enabled),
            "ga_stats": ga_stats,
            "chromosome": best_chrom.to_dict(),
            "model_config": retrain_res.model.get_config(),  # type: ignore[operator]
            "train_config": train_config,
            "history": list(retrain_res.history),
        }

    summary: dict[str, Any] = {
        "input_dim": int(input_dim),
        "output_dim": int(output_dim),
        "target_mode": resolved_target_mode,
        "loss_type": "huber",
        "huber_beta": float(huber_beta_f),
        "scheduler": "CosineAnnealingLR",
        "eta_min": float(eta_min_f),
        "ga_config": asdict(ga_config),
        "proxy_config": asdict(proxy_config),
        "history_csv": str(history_target),
        "models": model_summaries,
    }
    _atomic_json_dump(summary, ckpt_root / summary_filename)
    return summary


__all__ = [
    "GAConfig",
    "GARunResult",
    "GA_CHECKPOINT_FILENAMES",
    "GA_HISTORY_COLUMNS",
    "retrain_best_chromosome",
    "run_ga",
    "run_ga_and_retrain",
    "write_ga_history_csv",
]
