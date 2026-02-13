# Models

The load model maps **a 24-hour weather profile** to **daily energy (kWh)**, and outputs **quantiles** rather than a single point.

## Input features

For each day, the model receives a `(24, D)` tensor:

- Hourly weather: `WEATHER_COLS` (temperature, humidity, pressure, radiation, etc.)
- Cyclic calendar features (added per hour):
  - hour-of-day: sin/cos
  - day-of-week: sin/cos
  - day-of-year: sin/cos

Features are scaled with a `StandardScaler` fit during training and reused for plan/update
(`models/scaler.joblib`). This is important so the model sees stable feature distributions over time.

## Output: quantiles

The model predicts quantiles `q ∈ {0.1, 0.5, 0.9}`:

- `q0.5` is the median forecast
- `[q0.1, q0.9]` is an 80% prediction interval

## Loss: pinball (quantile) loss

For a quantile `q` and prediction `ŷ_q`:

- If the observation `y` is above `ŷ_q`, you pay `q * (y - ŷ_q)`
- If `y` is below `ŷ_q`, you pay `(1-q) * (ŷ_q - y)`

Training minimizes the mean pinball loss across quantiles.

## Architectures

You can choose:

### 1) Transformer encoder (`--model_type transformer`) (default)

- Treat the 24-hour sequence as tokens.
- Apply a lightweight Transformer encoder stack.
- Mean-pool the encoded sequence → feed a small MLP head to produce quantiles.

This usually works well when weather→load has **nonlinear interactions across hours**.

### 2) LSTM (`--model_type lstm`)

- Encode the 24-hour sequence with an LSTM.
- Use the final hidden state for the quantile head.

This is a strong baseline and often more stable with small datasets.

## Why quantiles (vs Gaussian NLL)?

Energy/load residuals are often:
- asymmetric (e.g., cold snaps)
- heavy-tailed (rare extremes)

Quantiles let you model uncertainty without assuming a specific distribution family.
