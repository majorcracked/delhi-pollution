# Delhi Air Quality Model Evaluation Report (2025–2026 Test Split)

## Overall Model Comparison (2025–2026 Test Split, Macro-Averaged)

| Model | Type | Seq Len | Hidden / Layers / Conv / Kernel | Dropout | LR | Best Epoch | Val Loss (Std) | Test MSE (Std) | Macro RMSE | Macro MAE | Macro R² | Macro MAPE (%) | Test Windows |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline LSTM | lstm | 24 | 128 / 2 / - / - | 0.20 | 0.001 | 9 | 0.059403 | 0.082789 | 14.8184 | 8.3496 | 0.8800 | 22.96 | 149,467 |
| Baseline LSTM-CNN | lstm_cnn | 24 | 128 / 2 / 64 / 3 | 0.20 | 0.001 | 16 | 0.058451 | 0.080804 | 14.7610 | 8.3667 | 0.8825 | 23.57 | 149,467 |
| GA-LSTM | lstm | 24 | 256 / 2 / - / - | 0.15 | 0.0015 | 5 | 0.059143 | 0.081087 | 14.8615 | 8.3794 | 0.8819 | 23.41 | 149,467 |
| GA-LSTM-CNN | lstm_cnn | 48 | 256 / 3 / 64 / 7 | 0.20 | 0.0015 | 11 | 0.059356 | 0.081494 | 14.8855 | 8.5207 | 0.8818 | 24.75 | 149,177 |

## Per-Pollutant Test Performance (Physical Units)

| Pollutant | Model | RMSE | MAE | R² | MAPE (%) | Observed N | MAPE Valid N |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PM2.5 (µg/m³) | Baseline LSTM | 22.0419 | 12.8370 | 0.9189 | 26.91 | 142,833 | 142,724 |
| PM2.5 (µg/m³) | Baseline LSTM-CNN | 22.1368 | 12.9222 | 0.9182 | 27.16 | 142,833 | 142,724 |
| PM2.5 (µg/m³) | GA-LSTM | 22.2106 | 12.7923 | 0.9176 | 26.12 | 142,833 | 142,724 |
| PM2.5 (µg/m³) | GA-LSTM-CNN | 22.3089 | 13.2107 | 0.9168 | 28.24 | 142,551 | 142,442 |
| PM10 (µg/m³) | Baseline LSTM | 42.4198 | 24.6078 | 0.8825 | 18.72 | 142,612 | 142,599 |
| PM10 (µg/m³) | Baseline LSTM-CNN | 42.1356 | 24.7371 | 0.8841 | 21.25 | 142,612 | 142,599 |
| PM10 (µg/m³) | GA-LSTM | 42.5319 | 24.7388 | 0.8819 | 20.64 | 142,612 | 142,599 |
| PM10 (µg/m³) | GA-LSTM-CNN | 42.5113 | 25.0250 | 0.8820 | 21.35 | 142,322 | 142,309 |
| NO2 (µg/m³) | Baseline LSTM | 9.9101 | 5.6460 | 0.8830 | 19.22 | 146,993 | 146,921 |
| NO2 (µg/m³) | Baseline LSTM-CNN | 9.8965 | 5.6631 | 0.8833 | 19.93 | 146,993 | 146,921 |
| NO2 (µg/m³) | GA-LSTM | 9.9814 | 5.7302 | 0.8813 | 19.45 | 146,993 | 146,921 |
| NO2 (µg/m³) | GA-LSTM-CNN | 9.9461 | 5.7868 | 0.8822 | 20.83 | 146,703 | 146,631 |
| SO2 (µg/m³) | Baseline LSTM | 5.1772 | 2.5794 | 0.8759 | 26.82 | 144,023 | 143,932 |
| SO2 (µg/m³) | Baseline LSTM-CNN | 5.0728 | 2.4869 | 0.8808 | 26.28 | 144,023 | 143,932 |
| SO2 (µg/m³) | GA-LSTM | 5.0582 | 2.4893 | 0.8815 | 27.38 | 144,023 | 143,932 |
| SO2 (µg/m³) | GA-LSTM-CNN | 5.0962 | 2.5318 | 0.8796 | 26.74 | 143,747 | 143,656 |
| CO (mg/m³) | Baseline LSTM | 0.3654 | 0.1897 | 0.8516 | 19.76 | 148,030 | 133,861 |
| CO (mg/m³) | Baseline LSTM-CNN | 0.3558 | 0.1902 | 0.8593 | 19.44 | 148,030 | 133,861 |
| CO (mg/m³) | GA-LSTM | 0.3529 | 0.1853 | 0.8615 | 19.05 | 148,030 | 133,861 |
| CO (mg/m³) | GA-LSTM-CNN | 0.3492 | 0.1957 | 0.8645 | 20.84 | 147,739 | 133,570 |
| Ozone (µg/m³) | Baseline LSTM | 8.9958 | 4.2376 | 0.8684 | 26.35 | 146,869 | 146,758 |
| Ozone (µg/m³) | Baseline LSTM-CNN | 8.9686 | 4.2006 | 0.8692 | 27.34 | 146,869 | 146,758 |
| Ozone (µg/m³) | GA-LSTM | 9.0340 | 4.3406 | 0.8672 | 27.85 | 146,869 | 146,758 |
| Ozone (µg/m³) | GA-LSTM-CNN | 9.1015 | 4.3741 | 0.8654 | 30.50 | 146,579 | 146,468 |

## Evaluation Methodology & Metric Notes

- **Chronological Test Split**: Strict out-of-time evaluation on `2025–2026` (`>= 2025-01-01 00:00:00`) using train-only (`2010–2022`) `SplitScaler` parameters (validation split `2023–2024`).
- **Station Isolation & Variable Lookback**: Per-station sliding windows never cross station or chronological split boundaries, dynamically honoring each checkpoint's `seq_len` and `min_input_obs_ratio`.
- **Target Reconstruction & Validation Loss**: All evaluated checkpoints use `target_mode='residual'` (reconstructing `y_hat_{t+1} = y_t + Δy_hat` in standardized space prior to `Test MSE (Std)` and `SplitScaler.inverse_transform_targets`). `Val Loss (Std)` reports each checkpoint's validation selection objective (e.g., masked Huber loss `beta=0.5` for v2.0 models, with reconstructed `best_val_mse` persisted in `evaluation_summary.json`), whereas `Test MSE (Std)` reports standardized target MSE.
- **Masked Targets & Inverse Scaling**: Standardized MSE and physical-unit `RMSE`, `MAE`, `R²`, and `MAPE` are accumulated in `float64` strictly over observed ground truths (`mask == 1`). Unobserved `0.0`-padded targets are masked to `NaN` after `SplitScaler.inverse_transform_targets`.
- **Heterogeneous Units**: `PM2.5`, `PM10`, `NO2`, `SO2`, and `Ozone` are evaluated in `µg/m³`, while `CO` is evaluated in `mg/m³`. Macro-averaged RMSE and MAE average across these mixed units; consult the per-pollutant table alongside macro summaries.
- **Near-Zero MAPE Masking**: `MAPE (%)` excludes near-zero ground truths with `|y_true| < 0.1` (in original physical units) to prevent division-by-zero distortion.
