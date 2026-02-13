# Online / “Active” Learning in this project

You described the typical production scenario:

1) Forecast 16 days.
2) Next day, observe **actual weather** and **actual load**.
3) If the forecast was “off”, update the model so it improves over time.

In strict ML terminology, this is **continual learning** (labels arrive over time).
In operations, people often call it “active learning” because you’re actively improving the model daily.

This repo implements that loop with:

- a **forecast history log** (`outputs/forecast_history.csv`)
- a **daily evaluation report** (`outputs/update_forecast_metrics.csv`)
- a **conditional retrain policy** (`--retrain_policy ...`)

## Forecast logging

Every time you run `--mode plan` (or `synthetic_plan`), the code appends the daily quantiles to:

- `outputs/forecast_history.csv`

Each row is: `(issue_time, issue_date, target_date, horizon_days, q0.1, q0.5, q0.9)`.

This lets the update step “look back” and answer: *what did we predict for the day that just finished?*

## Daily evaluation

When you run:

```bash
python main.py --mode update --new_load_csv inputs/new_load_hourly.csv
```

It:

1) Extracts the newly observed **daily kWh** from the hourly file.
2) Finds the most recent forecast in `forecast_history.csv` for that day.
3) Computes metrics:
   - median error, MAE, MAPE
   - whether actual was inside the 80% interval
   - interval width (and width/median ratio)
   - mean pinball loss (across q10/q50/q90)

Saved as:
- `outputs/update_forecast_metrics.csv`

## Conditional retraining (“uncertainty-triggered retraining”)

You control the decision using:

- `--retrain_policy`
- `--mape_threshold`
- `--width_ratio_threshold`
- `--force_retrain` (override)

Policies:

- `always`: always fine-tune after ingesting new data
- `never`: never fine-tune (still appends data)
- `outside_interval`: fine-tune if actual falls outside `[q0.1, q0.9]`
- `error`: fine-tune if MAPE > threshold (or outside interval)
- `uncertainty`: fine-tune if interval width ratio > threshold (or outside interval)
- `error_or_uncertainty`: trigger on either (default)

Why include uncertainty?
- If your interval is getting very wide (relative to the median), it often indicates drift or a regime the model hasn’t seen.
- Retraining isn’t guaranteed to shrink uncertainty, but in practice it’s a useful trigger to re-fit more frequently in “weird” periods.

## Update training window

During update, you can cap training to a recency window:

- `--update_window_days 730` (default = last 2 years)
- `0` = use all history

This keeps daily updates fast as the dataset grows.

## Recommended daily loop (cron-friendly)

1) morning: plan
2) next day: update
3) repeat

You can implement this with a simple cron job that runs the two commands on your schedule.
