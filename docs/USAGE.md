# Usage

This repository implements a full pipeline:

- **Train** a probabilistic (quantile) load model from **hourly weather → daily energy**.
- **Forecast** the next ~16 days: daily quantiles + an hourly “shape” expansion.
- **Forecast PV** with `pvlib` (PVWatts) using forecast irradiance.
- **Optimize battery charge/discharge** with a linear program (LP) in CVXPY.
- **Daily update loop**: ingest actual load + actual weather, score yesterday’s forecast, and optionally fine-tune.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick start (offline, synthetic)

1) Train on synthetic history:

```bash
python main.py --mode synthetic_train --model_type transformer
```

2) Run a synthetic planning cycle (15 days forward), writes plots and schedule:

```bash
python main.py --mode synthetic_plan --pv_kwdc 5 --batt_kwh 10
```

Outputs land in `./outputs/`.

## Quick start (real data demo)

This demo uses:
- UCI household power dataset as a stand-in for “utility energy” (kWh)
- Open-Meteo archive + forecast as weather source

Train:

```bash
python main.py --mode train --model_type transformer
```

Plan:

```bash
python main.py --mode plan --pv_kwdc 5 --batt_kwh 10
```

## Daily operation (forecast → observe → update)

A realistic daily loop is:

Day t (morning):
```bash
python main.py --mode plan --pv_kwdc 5 --batt_kwh 10
```

Day t+1 (after day t observations are available):
```bash
python main.py --mode update --new_load_csv inputs/new_load_hourly.csv \
  --retrain_policy error_or_uncertainty --mape_threshold 0.15 --width_ratio_threshold 0.6
```

Then repeat `--mode plan` again (now with the updated model).

### Input format for `--new_load_csv`

CSV columns:
- first column: timestamp (any name)
- `load_kw` **or** `load_kwh`

Example:
```csv
time,load_kw
2026-02-01 00:00:00+01:00,1.2
2026-02-01 01:00:00+01:00,1.1
...
```

## Outputs

Key artifacts:

- Training:
  - `outputs/training_curve.png`
  - `outputs/val_predictions_daily_kwh.csv`
  - `models/quantile_model.pt`
  - `models/scaler.joblib`

- Planning:
  - `outputs/forecast_weather_hourly_15d.csv`
  - `outputs/forecast_daily_kwh_quantiles.csv`
  - `outputs/forecast_hourly_load_kw.csv`
  - `outputs/forecast_hourly_pv_kw.csv`
  - `outputs/battery_schedule_hourly.csv`
  - Plots:
    - `outputs/forecast_daily_quantiles.png`
    - `outputs/plot_load_vs_pv.png`
    - `outputs/battery_schedule_plots_*.png`
  - Forecast history log:
    - `outputs/forecast_history.csv`

- Update:
  - `outputs/update_forecast_metrics.csv` (yesterday’s forecast vs actual)
  - `outputs/update_decision.json` (whether retraining was triggered)
  - `outputs/training_curve_update.png` (if retrained)

See also:
- `docs/MODELS.md`
- `docs/ONLINE_LEARNING.md`
- `docs/THEORY.md`
