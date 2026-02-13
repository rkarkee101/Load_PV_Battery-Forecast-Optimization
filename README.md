# Probabilistic Load Forecasting (Weather → Load) + PV Forecast + Battery Scheduling

This project is a complete, practical pipeline for:

1) Learning **weather → load** from historical data  
2) Producing **probabilistic forecasts** (quantiles, not just point forecasts)  
3) Forecasting **PV generation** with `pvlib`  
4) Optimizing a **battery schedule** (charge/discharge) with CVXPY  
5) Running a daily **forecast → observe → update** loop (conditional retraining)

---

## What you get

### Forecasting
- **Daily load quantiles**: P10 / P50 / P90
- **15–16 day horizon** (driven by available weather forecast)
- A pragmatic **daily→hourly shape** expansion for dispatch/scheduling

### PV + storage operations
- PV forecast using **PVWatts (pvlib)**
- Battery scheduling via a **linear program (LP)**

### Online / “active” learning (your scenario)
Every daily plan run is logged. When new actual load arrives the next day, the code:
- scores yesterday’s forecast (error + coverage + uncertainty)
- decides whether to fine-tune the model using a chosen retrain policy

---

## Plots included (saved to `outputs/`)
- `training_curve.png` (train/val pinball loss)
- `forecast_daily_quantiles.png` (daily quantile band)
- `plot_load_vs_pv.png` (hourly load vs PV)
- `battery_schedule_plots_*.png` (SOC / power / net grid)
- `training_curve_update.png` (after an update that retrains)

---

## Setup

### Windows (PowerShell) + Conda (recommended)
```powershell
conda create -n load_forecast python=3.11 -y
conda activate load_forecast
pip install -r requirements.txt
```

If `conda activate` fails in PowerShell, run once:
```powershell
conda init powershell
```
then close/reopen PowerShell.

### venv (Linux/macOS/WSL)
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### venv (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## Troubleshooting

### CVXPY solver not installed (planning modes)

Battery planning (`--mode plan` / `--mode synthetic_plan`) requires CVXPY **and at least one solver**.
This repo will try installed solvers automatically, but if your environment has none, install one:

```powershell
conda install -c conda-forge ecos -y
```

(Alternatively: `pip install ecos`)

### Daylight Savings Time edge cases

If you see pandas errors about *ambiguous* or *nonexistent* times during DST transitions, make sure you
are using the latest code in this repo; timezone localization is handled with DST-safe settings.
---

## Quick start (offline synthetic demo)

Train:
```bash
python main.py --mode synthetic_train --model_type transformer
```

Plan:
```bash
python main.py --mode synthetic_plan --pv_kwdc 5 --batt_kwh 10
```

---

## Quick start (real data demo)

This demo uses:
- UCI household power dataset as a stand-in for “utility energy”
- Open-Meteo archive + forecast for weather

**Timezone note (DST):** The UCI dataset timestamps are local Europe/Paris without an explicit DST flag.
On fall-back days (e.g., 2007-10-28 02:xx), some instants are *ambiguous* in the IANA timezone rules.
The loader handles this by marking ambiguous instants as NaT and dropping them (a few minutes per year).


Train:
```bash
python main.py --mode train --model_type transformer
```

Plan:
```bash
python main.py --mode plan --pv_kwdc 5 --batt_kwh 10
```

---

## Daily ops loop (plan → observe → update)

Day *t* (plan):
```bash
python main.py --mode plan --pv_kwdc 5 --batt_kwh 10
```

Day *t+1* (ingest actual hourly load and conditionally retrain):

**PowerShell (Windows):**
```powershell
python main.py --mode update --new_load_csv inputs\new_load_hourly.csv `
  --retrain_policy error_or_uncertainty --mape_threshold 0.15 --width_ratio_threshold 0.6
```

**Bash/Zsh (Linux/macOS/WSL):**
```bash
python main.py --mode update --new_load_csv inputs/new_load_hourly.csv \
  --retrain_policy error_or_uncertainty --mape_threshold 0.15 --width_ratio_threshold 0.6
```

### Retrain policies
`--retrain_policy` ∈:
- `always`, `never`
- `outside_interval` (if actual falls outside P10–P90)
- `error` (MAPE trigger)
- `uncertainty` (interval width ratio trigger)
- `error_or_uncertainty` (default)

Decision + metrics are written to:
- `outputs/update_forecast_metrics.csv`
- `outputs/update_decision.json`

Note: `update` will prefer evaluating forecasts from the persistent forecast log (`outputs/forecast_history.csv`). If no matching forecast is found for the ingested day, it falls back to evaluating the current model on the new window (hindcast) and records this in `metrics_source` inside `outputs/update_decision.json`.

Forecasts are logged to:
- `outputs/forecast_history.csv`

---

## Weather forecast bias correction (temperature + irradiance)

Real-world weather forecasts are biased (especially irradiance) and that bias propagates into both **load** and **PV** forecasts.
This repo implements a simple, low-variance “forecast → observe → correct” loop:

### What happens
1) `--mode plan` logs the **raw** Open-Meteo hourly forecast profile used for planning:
   - `outputs/weather_forecast_history.csv`
2) Later, when you run `--mode update` with new observed load, the code also downloads **realized** weather from the Open-Meteo archive for the same period and joins it with the forecast history to create forecast/actual pairs:
   - `outputs/weather_forecast_pairs.csv`
3) From these pairs it learns a **bias surface** per variable as a function of:
   - lead-time bucket (0–24h, 24–48h, …)
   - hour-of-day (local)

The learned corrector is saved to:
- `models/weather_bias_corrector.json`

On the next `--mode plan`, if that file exists, the forecast weather is automatically corrected and saved as:
- `outputs/forecast_weather_hourly_15d_corrected.csv`

### Variables corrected
By default the corrector targets the most important drivers for both PV + load:
- `temperature_2m`
- `shortwave_radiation`
- `direct_normal_irradiance`
- `diffuse_radiation`

### Why this avoids overfitting
- Uses a **robust median** per cell (lead bucket × hour-of-day)
- Requires a minimum number of samples per cell
- Trains on a **365-day rolling window**
- Blends updates conservatively with the previous corrector (EMA-style smoothing)

---

## Docs
- `docs/USAGE.md` – how to run each mode + outputs
- `docs/MODELS.md` – model architectures + quantile loss
- `docs/ONLINE_LEARNING.md` – how forecast logging + retrain triggers work
- `docs/THEORY.md` – PV + battery optimization design notes

---

## Notes / next upgrades
If you want the “advanced” version used in utility forecasting teams, typical extensions are:
- full hourly probabilistic model (instead of daily + shape)
- calibration / conformal prediction for intervals
- drift detection + automated threshold tuning
- chance-constrained battery optimization using quantiles
