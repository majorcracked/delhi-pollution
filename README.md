# Delhi Air Quality Forecasting (CPCB 2010–2026)
[![Ask DeepWiki](https://img.shields.io/badge/Ask_DeepWiki-devin-blue?style=flat&logo=bookstack&logoColor=white)](https://deepwiki.com/majorcracked/delhi-pollution)


Modular PyTorch & CUDA AMP pipeline for next-hour (`t+1`) multi-target forecasting of the six criteria air pollutants (`PM2.5`, `PM10`, `NO2`, `SO2`, `CO`, `Ozone`) across the 10 long-running CPCB/DPCC Delhi monitoring stations (`2010–2026`). Compares **Baseline LSTM**, **Baseline LSTM-CNN**, **GA-LSTM**, and **GA-LSTM-CNN** on a strict out-of-time `2025–2026` test split.

---

## Overview

- **Targets (`6` criteria pollutants, `t+1` hourly forecast)**:
  - `PM2.5 (µg/m³)`, `PM10 (µg/m³)`, `NO2 (µg/m³)`, `SO2 (µg/m³)`, `CO (mg/m³)`, `Ozone (µg/m³)`
- **Station Panel (`10` long-running stations, `2010–2026`)**:
  - `site_113` (Shadipur), `site_114` (IHBAS Dilshad Garden), `site_115` (NSIT Dwarka), `site_117` (ITO), `site_118` (DTU), `site_119` (Sirifort), `site_122` (Mandir Marg), `site_124` (R K Puram), `site_125` (Punjabi Bagh), `site_301` (Anand Vihar)
- **Model Families (`src/models/`)**:
  - `BaselineLSTM`: Multi-layer PyTorch `LSTM` (`input_dim=67`) with `LayerNorm` and linear projection head.
  - `LSTMCNNHybrid`: Causal left-padded `Conv1d` + `ReLU` + `Dropout` front-end feeding an `LSTM` backbone, concatenated with a direct `x_t` skip projection (`Linear -> LayerNorm -> GELU`), `LayerNorm`, and linear head.
- **Optimization & Mixed Precision**:
  - Trained and evaluated with PyTorch CUDA Automatic Mixed Precision (`torch.amp`), masked Huber Loss (`nn.SmoothL1Loss(beta=0.5)`), `CosineAnnealingLR` (`eta_min=1e-5`), `weight_decay=1e-3`, and gradient clipping over residual targets (`Δy = y_{t+1} - y_t`, reconstructed as `ŷ_{t+1} = y_t + Δŷ`).
  - Verified hardware stack: `Python 3.12.10`, `torch 2.5.1+cu121`, `NVIDIA GeForce RTX 4060 Laptop GPU`.

---

## Leakage-Free Data Pipeline & Split Design

1. **Strict Chronological Splits** (`src/data/constants.py`, `src/data/preprocess.py`):
   - **Train**: `2010–2022` (`<= 2022-12-31 23:00:00`, `1,081,224` hourly rows)
   - **Validation**: `2023–2024` (`2023-01-01 00:00:00` to `2024-12-31 23:00:00`, `175,440` hourly rows)
   - **Test**: `2025–2026` (`>= 2025-01-01 00:00:00`, `153,120` hourly rows)
2. **Causal Gap Filling, Glitch Cleaning & Feature Engineering (`67` input features)**:
   - Hourly timestamp reindexing per station; pointwise CPCB sensor-glitch upper-bound masking (`PM2.5 <= 600`, `PM10 <= 800`, `NO2 <= 300`, `SO2 <= 120`, `CO <= 15`, `Ozone <= 300`) and isolated 1-hour target spike masking (`1.5 × train_std` in `target_mask` only, zero `t+1` feature leakage); causal forward-fill capped at `ffill_limit=6` hours independently inside each split.
   - `13` physical measurement features, `12` causal 6h/24h rolling mean & std features (`PM2.5`, `PM10`, `NO2`), `12` causal 1h/3h velocity features (`x_t - x_{t-1}`, `x_t - x_{t-3}` across all 6 target pollutants), `6` cyclical encodings (`wd_sin`, `wd_cos`, `hour_sin`, `hour_cos`, `doy_sin`, `doy_cos`), `10` station one-hot flags, and `14` binary observation indicators (`obs_*`).
3. **Train-Only Standardization (`SplitScaler`, `src/data/scaler.py`)**:
   - Feature medians, means, and scales are fit exclusively on `2010–2022` training data.
   - Target statistics are fit strictly on observed training targets (`target_mask == True`); unobserved targets remain `0.0`-padded in standardized arrays for masked MSE and are masked to `NaN` after `inverse_transform_targets` during evaluation.
4. **Per-Station Sliding Windows (`AirQualityWindowDataset`, `src/data/dataset.py`)**:
   - Windows never cross station boundaries, exclude blackout windows below `min_input_obs_ratio=0.25`, and exclude rows where all 6 targets are unobserved (`813,620` train / `169,487` val / `149,467` test windows at `seq_len=24`).

---

## Repository Structure

```text
├── dataset/                    # Raw CPCB hourly station CSVs (2010–2026), DATA_DICTIONARY.md, STATION_COVERAGE.csv
├── src/
│   ├── data/                   # Loader, causal preprocessing, SplitScaler, AirQualityWindowDataset, cache CLI
│   ├── models/                 # BaselineLSTM, LSTMCNNHybrid, model registry & config factory
│   ├── ga/                     # SearchSpace, GPUSplitCache, ProxyEvaluator, 15x15 GA optimizer & CLI
│   ├── train.py                # CUDA AMP training loop, masked_mse_loss, early stopping, baseline CLI
│   └── evaluate.py             # Multi-seq_len test evaluation, masked physical metrics, CSV/MD/JSON/PNG suite
├── checkpoints/                # Persisted preprocessing cache, trained *_best.pt checkpoints, training summaries (gitignored)
├── results/                    # GA history, evaluation tables, summary JSON, and diagnostic PNG plots
└── tests/                      # 62 unit & integration tests covering Phases 1–4
```

---

## Reproducible Runbook (Phases 1–4)

Run each step from the repository root (`delhi_pollution/`):

### 1. Phase 1 — Prepare & Verify Leakage-Free Splits
```bash
python -m src.data.pipeline --dataset-dir dataset --cache-dir checkpoints/preprocessing --seq-len 24 --batch-size 256
```
Persists `checkpoints/preprocessing/{manifest.json, scalers.json, prepared_splits.npz}` and verifies windowing invariants across train/val/test.

### 2. Phase 2 — Train Baseline LSTM & Baseline LSTM-CNN
```bash
python -m src.train --models lstm lstm_cnn --dataset-dir dataset --cache-dir checkpoints/preprocessing --checkpoint-dir checkpoints --seq-len 24 --epochs 20 --batch-size 256 --val-batch-size 512 --lr 0.001 --seed 42
```
Saves `checkpoints/baseline_lstm_best.pt`, `checkpoints/baseline_lstm_cnn_best.pt`, and `checkpoints/baseline_training_summary.json`.

### 3. Phase 3 — Run 15 × 15 GA Search & Full-Split Retraining
```bash
python -m src.ga --models lstm lstm_cnn --dataset-dir dataset --cache-dir checkpoints/preprocessing --checkpoint-dir checkpoints --history-csv results/ga_history.csv --population-size 15 --iterations 15 --proxy-epochs 6 --proxy-batch-size 512 --proxy-val-batch-size 1024 --proxy-train-steps 80 --proxy-val-stride 6 --proxy-val-start-offset 48 --retrain-epochs 20 --seed 42
```
Searches over `seq_len ∈ {6,12,24,36,48}`, `hidden_size ∈ {64,96,128,192,256}`, `num_layers ∈ {1,2,3}`, `conv_filters ∈ {32,64,96,128}`, `kernel_size ∈ {3,5,7}`, `dropout ∈ {0.15,0.2,0.3,0.4}`, and `lr ∈ {0.0003,0.0005,0.001,0.0015}` (`225` proxy evaluations per family), logs all `450` evaluations to `results/ga_history.csv`, and retrains winners to `checkpoints/ga_lstm_best.pt`, `checkpoints/ga_lstm_cnn_best.pt`, and `checkpoints/ga_training_summary.json`.

### 4. Phase 4 — Evaluate All 4 Models & Generate Plots
```bash
python -m src.evaluate --dataset-dir dataset --cache-dir checkpoints/preprocessing --checkpoint-dir checkpoints --output-dir results --ga-history-csv results/ga_history.csv --eval-batch-size 512 --mape-threshold 0.1 --window-hours 168
```
Evaluates each checkpoint on the full `2025–2026` test split using its saved `seq_len` (`24`, `24`, `24`, `48`) under CUDA AMP and writes comparison reports and plots to `results/`.

### 5. Run Full Test Suite
```bash
python -m unittest discover -s tests -v
```
Executes all `62` unit and integration tests across Phases 1–4 (`test_loader`, `test_preprocess_and_scaler`, `test_dataset_and_pipeline`, `test_models`, `test_train`, `test_baseline_checkpoints`, `test_ga_search_and_proxy`, `test_ga_optimizer`, `test_ga_checkpoints`, and `test_evaluate`).

---

## Test Results & Evaluation Artifacts

### Held-Out Test Split Performance (`2025–2026`, CUDA AMP)

| Model | Type | Seq Len | Hidden / Layers / Conv / Kernel | Dropout | LR | Best Epoch | Val Loss (Std) | Test MSE (Std) | Macro RMSE | Macro MAE | Macro R² | Macro MAPE (%) | Test Windows |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline LSTM** | `lstm` | 24 | 128 / 2 / - / - | 0.20 | 0.001 | 9 | 0.059403 | 0.082789 | 14.8184 | **8.3496** | 0.8800 | **22.96** | 149,467 |
| **Baseline LSTM-CNN** | `lstm_cnn` | 24 | 128 / 2 / 64 / 3 | 0.20 | 0.001 | 16 | **0.058451** | **0.080804** | **14.7610** | 8.3667 | **0.8825** | 23.57 | 149,467 |
| **GA-LSTM** | `lstm` | 24 | 256 / 2 / - / - | 0.15 | 0.0015 | 5 | 0.059143 | 0.081087 | 14.8615 | 8.3794 | 0.8819 | 23.41 | 149,467 |
| **GA-LSTM-CNN** | `lstm_cnn` | 48 | 256 / 3 / 64 / 7 | 0.20 | 0.0015 | 11 | 0.059356 | 0.081494 | 14.8855 | 8.5207 | 0.8818 | 24.75 | 149,177 |

**Key Observations & Metric Notes**:
- **Best overall generalization**: **Baseline LSTM-CNN** (`seq_len=24`, 2 layers × 128 hidden, 64 Conv1D filters, `skip_connection=True`) achieved the lowest standardized test MSE (`0.080804`), lowest macro RMSE (`14.7610`), and highest macro R² (`0.8825`) across `149,467` test windows (`PM2.5 R² = 0.9182`, `Baseline LSTM PM2.5 R² = 0.9189`).
- **All 4 v2.0 models surpass `0.88` Macro R² and `0.916` PM2.5 R²**: Compared to v1.0 (`0.8160–0.8454` Macro R², `17.55–18.63` RMSE, `9.81–10.71` MAE, `30.34%–34.23%` MAPE), v2.0 residual forecasting, `67` causal features, `x_t` skip connection, Huber Loss (`beta=0.5`), `CosineAnnealingLR`, and CPCB sensor-glitch cleaning lifted every model family across every metric. Note that CPCB sensor-glitch masking (`TARGET_GLITCH_UPPER_BOUNDS` and `ISOLATED_SPIKE_STD_THRESHOLD=1.5`) removes extreme analyzer glitches across all splits, so v2.0 `test` metrics are evaluated on the glitch-cleaned `2025–2026` target mask.
- **Near-zero MAPE masking**: `MAPE (%)` is computed in original physical units strictly over observed entries (`mask == 1`) satisfying `|y_true| >= 0.1` (`--mape-threshold 0.1`) to avoid division-by-zero distortion near zero (most notably on `CO (mg/m³)`).
- **Heterogeneous units**: `PM2.5`, `PM10`, `NO2`, `SO2`, and `Ozone` are measured in `µg/m³`, whereas `CO` is measured in `mg/m³`. Consult per-pollutant breakdowns in `results/model_comparison.md` and `results/model_comparison.csv` alongside macro-averaged RMSE/MAE.

### Generated Outputs (`results/`)

| File | Description |
| --- | --- |
| `results/ga_history.csv` | All `450` GA proxy evaluations (`15 × 15` for `lstm` and `lstm_cnn`) |
| `results/model_comparison.csv` | Tidy `28`-row table (`OVERALL_MACRO` + `6` pollutants × `4` models) |
| `results/model_comparison.md` | Formatted overall & per-pollutant Markdown evaluation report |
| `results/evaluation_summary.json` | Strict RFC 8259 JSON summary with configs, metrics, timings, and plot paths |
| `results/timeseries_predictions.png` | `168h` timestamp-aligned multi-model prediction overlay across all 6 pollutants |
| `results/model_comparison_metrics.png` | 2×2 macro-averaged RMSE, MAE, R², and MAPE (%) bar comparison |
| `results/per_pollutant_comparison.png` | Per-pollutant RMSE & R² bar charts on independent unit scales |
| `results/ga_convergence.png` | Per-generation GA proxy validation loss convergence curves |
| `results/residual_diagnostics.png` | 6×2 predicted-vs-actual scatter and residual density diagnostics |

---

## Visualizations

### Macro-Averaged Model Comparison (`2025–2026`)
![Macro-Averaged Model Comparison](results/model_comparison_metrics.png)

### Per-Pollutant Test Performance (`RMSE` and `R²`)
![Per-Pollutant Comparison](results/per_pollutant_comparison.png)

### Multi-Model `168h` Time-Series Prediction Overlay
![Time-Series Predictions](results/timeseries_predictions.png)

### `15 × 15` Genetic Algorithm Convergence
![GA Convergence](results/ga_convergence.png)

### Residual & Predicted-vs-Actual Diagnostics
![Residual Diagnostics](results/residual_diagnostics.png)

---

## Pretrained Model Weights (Release `v2.0`)

Pretrained weights (`~32 MB` total) are distributed via GitHub Releases (`v2.0`) to keep the repository lightweight. Download the release assets and place them at:

- `checkpoints/baseline_lstm_best.pt` (`2.69 MB`)
- `checkpoints/baseline_lstm_cnn_best.pt` (`2.94 MB`)
- `checkpoints/ga_lstm_best.pt` (`9.87 MB`)
- `checkpoints/ga_lstm_cnn_best.pt` (`16.44 MB`)
- `checkpoints/baseline_training_summary.json`
- `checkpoints/ga_training_summary.json`
- `checkpoints/preprocessing/scalers.json`

Quick checkpoint loading example:

```python
import torch
from src.data.scaler import SplitScaler
from src.train import load_checkpoint

model, ckpt = load_checkpoint("checkpoints/baseline_lstm_cnn_best.pt", map_location="cpu")
scaler = SplitScaler.load("checkpoints/preprocessing/scalers.json")
model.eval()
```
