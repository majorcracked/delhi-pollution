"""CLI entrypoint for running GA hyperparameter optimization and full-split retraining."""

from __future__ import annotations

import argparse

from src.ga.optimizer import GAConfig, run_ga_and_retrain
from src.ga.proxy import ProxyConfig
from src.train import BASELINE_DEFAULT_CONFIG


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Genetic Algorithm optimization and full-split retraining for GA-LSTM and GA-LSTM-CNN."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["lstm", "lstm_cnn"],
        default=["lstm", "lstm_cnn"],
        help="Model families to optimize (default: lstm lstm_cnn)",
    )
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default="dataset",
        help="Raw CPCB dataset directory used if cache rebuild is needed",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default="checkpoints/preprocessing",
        help="Preprocessing cache directory (default: checkpoints/preprocessing)",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="checkpoints",
        help="Directory for retrained checkpoints and GA summary JSON",
    )
    parser.add_argument(
        "--history-csv",
        type=str,
        default="results/ga_history.csv",
        help="Output CSV path for per-generation GA evaluation history",
    )
    parser.add_argument(
        "--summary-filename",
        type=str,
        default="ga_training_summary.json",
        help="Summary JSON filename under checkpoint-dir",
    )

    # GA configuration flags
    parser.add_argument(
        "--population-size",
        type=int,
        default=15,
        help="Number of individuals per GA generation (default: 15)",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=15,
        help="Number of GA generations (default: 15)",
    )
    parser.add_argument(
        "--elitism-count",
        type=int,
        default=2,
        help="Top individuals copied unchanged to next generation (default: 2)",
    )
    parser.add_argument(
        "--tournament-size",
        type=int,
        default=3,
        help="Tournament selection group size (default: 3)",
    )
    parser.add_argument(
        "--crossover-rate",
        type=float,
        default=0.8,
        help="Uniform crossover probability (default: 0.8)",
    )
    parser.add_argument(
        "--mutation-rate",
        type=float,
        default=0.2,
        help="Per-gene mutation probability (default: 0.2)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed for GA search and retraining (default: 42)",
    )

    # Proxy evaluation flags
    parser.add_argument(
        "--proxy-epochs",
        type=int,
        default=6,
        help="Epochs per proxy chromosome evaluation (default: 6)",
    )
    parser.add_argument(
        "--proxy-batch-size",
        type=int,
        default=512,
        help="Training batch size during proxy evaluation (default: 512)",
    )
    parser.add_argument(
        "--proxy-val-batch-size",
        type=int,
        default=1024,
        help="Validation batch size during proxy evaluation (default: 1024)",
    )
    parser.add_argument(
        "--proxy-train-steps",
        type=int,
        default=80,
        help="Training steps per proxy epoch (default: 80)",
    )
    parser.add_argument(
        "--proxy-val-stride",
        type=int,
        default=6,
        help="Validation window stride across all stations (default: 6)",
    )
    parser.add_argument(
        "--proxy-val-start-offset",
        type=int,
        default=48,
        help="Shared validation evaluation start offset aligning seq_len targets (default: 48)",
    )

    # Full-split retraining flags
    parser.add_argument(
        "--retrain-epochs",
        type=int,
        default=BASELINE_DEFAULT_CONFIG["epochs"],
        help=f"Maximum epochs for full-split winner retraining (default: {BASELINE_DEFAULT_CONFIG['epochs']})",
    )
    parser.add_argument(
        "--retrain-patience",
        type=int,
        default=BASELINE_DEFAULT_CONFIG["patience"],
        help=f"Early stopping patience for winner retraining (default: {BASELINE_DEFAULT_CONFIG['patience']})",
    )
    parser.add_argument(
        "--retrain-lr-patience",
        type=int,
        default=None,
        help="Deprecated compatibility option (unused with CosineAnnealingLR)",
    )
    parser.add_argument(
        "--retrain-batch-size",
        type=int,
        default=BASELINE_DEFAULT_CONFIG["batch_size"],
        help=f"Training batch size for winner retraining (default: {BASELINE_DEFAULT_CONFIG['batch_size']})",
    )
    parser.add_argument(
        "--retrain-val-batch-size",
        type=int,
        default=BASELINE_DEFAULT_CONFIG["val_batch_size"],
        help=f"Validation batch size for winner retraining (default: {BASELINE_DEFAULT_CONFIG['val_batch_size']})",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=BASELINE_DEFAULT_CONFIG["weight_decay"],
        help=f"AdamW weight decay (default: {BASELINE_DEFAULT_CONFIG['weight_decay']})",
    )
    parser.add_argument(
        "--eta-min",
        type=float,
        default=BASELINE_DEFAULT_CONFIG["eta_min"],
        help=f"CosineAnnealingLR minimum learning rate (default: {BASELINE_DEFAULT_CONFIG['eta_min']})",
    )
    parser.add_argument(
        "--huber-beta",
        type=float,
        default=BASELINE_DEFAULT_CONFIG["huber_beta"],
        help=f"SmoothL1Loss (Huber) beta threshold (default: {BASELINE_DEFAULT_CONFIG['huber_beta']})",
    )
    parser.add_argument(
        "--target-mode",
        type=str,
        choices=["residual", "absolute"],
        default=BASELINE_DEFAULT_CONFIG["target_mode"],
        help=f"Target formulation: residual or absolute (default: {BASELINE_DEFAULT_CONFIG['target_mode']})",
    )
    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=None,
        help="Optional cap on full-retrain training batches per epoch (smoke testing)",
    )
    parser.add_argument(
        "--max-val-batches",
        type=int,
        default=None,
        help="Optional cap on full-retrain validation batches per epoch (smoke testing)",
    )
    parser.add_argument(
        "--skip-retrain",
        action="store_true",
        help="Skip full-split retraining after GA search completes",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device override (e.g., 'cuda', 'cpu'; default auto)",
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable CUDA automatic mixed precision for proxy and full retraining",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress GA generation and retraining progress logs",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for GA search and full-split winner retraining."""
    args = _build_arg_parser().parse_args(argv)
    ga_config = GAConfig(
        population_size=args.population_size,
        iterations=args.iterations,
        elitism_count=args.elitism_count,
        tournament_size=args.tournament_size,
        crossover_rate=args.crossover_rate,
        mutation_rate=args.mutation_rate,
        seed=args.seed,
    )
    proxy_config = ProxyConfig(
        epochs=args.proxy_epochs,
        batch_size=args.proxy_batch_size,
        val_batch_size=args.proxy_val_batch_size,
        train_steps_per_epoch=args.proxy_train_steps,
        val_stride=args.proxy_val_stride,
        val_eval_start_offset=args.proxy_val_start_offset,
        weight_decay=args.weight_decay,
        use_amp=not args.no_amp,
        seed=args.seed,
        eta_min=args.eta_min,
        huber_beta=args.huber_beta,
        target_mode=args.target_mode,
    )
    summary = run_ga_and_retrain(
        models=args.models,
        dataset_dir=args.dataset_dir,
        cache_dir=args.cache_dir,
        checkpoint_dir=args.checkpoint_dir,
        history_csv_path=args.history_csv,
        summary_filename=args.summary_filename,
        ga_config=ga_config,
        proxy_config=proxy_config,
        retrain_epochs=args.retrain_epochs,
        retrain_patience=args.retrain_patience,
        retrain_lr_patience=args.retrain_lr_patience,
        retrain_batch_size=args.retrain_batch_size,
        retrain_val_batch_size=args.retrain_val_batch_size,
        weight_decay=args.weight_decay,
        use_amp=not args.no_amp,
        retrain_seed=args.seed,
        max_train_batches=args.max_train_batches,
        max_val_batches=args.max_val_batches,
        skip_retrain=args.skip_retrain,
        device=args.device,
        verbose=not args.quiet,
        eta_min=args.eta_min,
        huber_beta=args.huber_beta,
        residual_target=(args.target_mode == "residual"),
    )
    if not args.quiet:
        for model_key, info in summary["models"].items():
            print(
                f"GA {model_key}: seq_len={info['seq_len']} "
                f"proxy_best_val_loss={info['proxy_best_val_loss']:.6f} "
                f"best_epoch={info['best_epoch']} "
                f"best_val_loss={info['best_val_loss']} "
                f"best_val_mse={info['best_val_mse']} "
                f"target_mode={info['target_mode']} "
                f"checkpoint={info['checkpoint_path']}"
            )


if __name__ == "__main__":
    main()
