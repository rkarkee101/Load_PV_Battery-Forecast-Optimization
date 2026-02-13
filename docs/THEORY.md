# Theory / design notes

## Why weather → load?

Daily energy demand is often driven by:
- temperature (heating/cooling degree effects)
- humidity (HVAC latent loads)
- pressure / weather regimes (proxy signals)
- solar radiation (occupancy + HVAC coupling)

This repo learns that relationship from data rather than hand-coding degree-day regressions.

## Hourly from daily

The core model forecasts **daily** kWh.
To create an **hourly** load forecast, we use a pragmatic approach:

- learn an average “shape” of hourly fractions by:
  - weekend vs weekday
  - month
  - hour-of-day

Then expand a forecasted daily total into 24 hourly values.
This is deliberately simple and easy to replace with a richer hourly model later.

## PV forecasting

We use `pvlib` (PVWatts) with forecast inputs from Open-Meteo:

- shortwave radiation
- DNI / DHI where available
- temperature / wind (affects cell temperature)

This yields an hourly PV power time series.

## Battery scheduling optimization

The optimizer is a linear program (LP) over the forecast horizon.

Decision variables per hour:
- charge power `p_ch(t) >= 0`
- discharge power `p_dis(t) >= 0`
- state of charge `soc(t)`

Constraints:
- SOC dynamics (with charge/discharge efficiencies)
- SOC bounds
- power bounds

Net grid import:
- `grid_import(t) = max(load(t) - pv(t) + p_ch(t) - p_dis(t), 0)`

Objective (toy version):
- buy energy cost: `price_buy(t) * grid_import(t)`
- sell credit: `price_sell(t) * grid_export(t)` (if enabled)
- degradation proxy: `c_deg * (p_ch(t) + p_dis(t))`

This can be extended to:
- demand charges (peak kW cost)
- reserve constraints
- robust or chance-constrained optimization using the quantile forecasts
