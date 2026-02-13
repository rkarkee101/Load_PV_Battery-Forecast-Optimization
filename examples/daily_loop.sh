#!/usr/bin/env bash
set -euo pipefail

# Example daily operations loop.
# Assumes you already ran:
#   python main.py --mode train  (or synthetic_train)

# 1) Morning: plan the next 16 days and create a battery schedule
python main.py --mode plan --pv_kwdc 5 --batt_kwh 10

# 2) Next day: ingest yesterday's actual hourly load and conditionally retrain.
# Provide your own inputs/new_load_hourly.csv (see docs/USAGE.md).
python main.py --mode update --new_load_csv inputs/new_load_hourly.csv \
  --retrain_policy error_or_uncertainty --mape_threshold 0.15 --width_ratio_threshold 0.6
