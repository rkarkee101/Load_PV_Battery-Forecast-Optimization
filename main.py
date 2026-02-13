from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data_uci import (
    download_uci_zip,
    extract_household_txt,
    load_minute_power,
    minute_to_hourly_kwh,
    hourly_to_daily_kwh_and_bill,
)
from src.weather_openmeteo import fetch_archive_hourly, fetch_forecast_hourly
from src.features import build_daily_supervised, train_val_split_time, make_hourly_shape, daily_to_hourly_forecast, DatasetPack
from src.model import TrainConfig, train_quantile_model, predict_quantiles, save_model, load_model
from src.synthetic import SyntheticConfig, generate_synthetic_weather, generate_synthetic_load
# Optional dependencies (pvlib/cvxpy) are only needed for planning modes.
# Import them lazily inside the relevant pipelines so that training modes can run
# even if those heavy dependencies are not installed.
from src.utils import ensure_dir, BatteryParams, coerce_datetime_index, coerce_datetime_series
from src.plotting import save_training_curve, plot_forecast_quantiles, plot_pv_load_series, plot_battery_schedule
from src.forecast_log import append_daily_forecast_log, read_forecast_log
from src.metrics import match_latest_forecasts_for_targets, evaluate_daily_quantile_forecast, decide_retrain
from src.weather_correction import (
    append_weather_forecast_log,
    read_weather_forecast_log,
    build_weather_pairs,
    WeatherBiasCorrector,
)


# ------------------------
# Defaults (edit these)
# ------------------------
LAT = 48.7766
LON = 2.2966
TZ = "Europe/Paris"

TARIFF_PER_KWH = 0.20  # used only to create a toy "bill" from kWh

# Weather features used for load model
WEATHER_COLS = [
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "shortwave_radiation",
]

# Weather features needed for PV forecasting
WEATHER_PV_COLS = [
    "temperature_2m",
    "wind_speed_10m",
    "shortwave_radiation",
    "direct_normal_irradiance",
    "diffuse_radiation",
]

FORECAST_LOG_FILE = "forecast_history.csv"

# Weather forecast correction artifacts
WEATHER_FORECAST_LOG_FILE = "weather_forecast_history.csv"   # raw Open-Meteo forecast profiles used in plan
WEATHER_PAIRS_FILE = "weather_forecast_pairs.csv"            # forecast vs realized pairs (built by update)
WEATHER_CORRECTOR_FILE = "weather_bias_corrector.json"        # learned bias surface (saved under models/)

# Variables we correct (temperature + irradiance, used by both load and PV pipelines)
WEATHER_CORRECTION_COLS = [
    "temperature_2m",
    "shortwave_radiation",
    "direct_normal_irradiance",
    "diffuse_radiation",
]


def _append_timeseries(existing_csv: Path, new_df: pd.DataFrame) -> None:
    existing_csv.parent.mkdir(parents=True, exist_ok=True)
    if existing_csv.exists():
        old = pd.read_csv(existing_csv, index_col=0)
        old.index = coerce_datetime_index(old.index, TZ)
        new2 = new_df.copy()
        new2.index = coerce_datetime_index(new2.index, TZ)
        combined = pd.concat([old, new2]).sort_index()
        combined = combined[~combined.index.duplicated(keep="last")]
    else:
        combined = new_df.copy()
        combined.index = coerce_datetime_index(combined.index, TZ)
        combined = combined.sort_index()
    combined.to_csv(existing_csv, index=True)


def _make_recency_weights(dates: pd.DatetimeIndex, half_life_days: float = 180.0) -> np.ndarray:
    """Exponential recency weights (newer samples get higher weight).

    Notes:
      * Pandas Index arithmetic can yield Index objects which do not implement
        numpy reductions (e.g. .mean()) in some versions.
      * We force numpy arrays here to avoid dtype/index surprises.
    """
    if len(dates) == 0:
        return np.asarray([], dtype=np.float32)

    # Age in (fractional) days as a numpy array.
    ages_days = (dates.max() - dates).to_numpy() / np.timedelta64(1, "D")
    ages_days = np.asarray(ages_days, dtype=np.float64).reshape(-1)

    tau = float(half_life_days) / np.log(2.0)
    w = np.exp(-ages_days / tau)
    w_mean = float(w.mean()) if w.size else 1.0
    if w_mean > 0:
        w = w / w_mean
    return w.astype(np.float32)


def _subset_last_window(pack: DatasetPack, window_days: int) -> DatasetPack:
    if window_days <= 0:
        return pack
    cutoff = pack.dates.max() - pd.Timedelta(days=int(window_days))
    mask = pack.dates >= cutoff
    if mask.sum() < 30:  # safety: don't starve training
        return pack
    return DatasetPack(
        X=pack.X[mask],
        y=pack.y[mask],
        dates=pack.dates[mask],
        scaler=pack.scaler,
        feature_names=pack.feature_names,
    )


def train_pipeline(workdir: Path, model_type: str) -> None:
    data_dir = ensure_dir(workdir / "data")
    outputs = ensure_dir(workdir / "outputs")
    models = ensure_dir(workdir / "models")
    cache = ensure_dir(workdir / "cache")

    # 1) Utility-like data: compute daily kWh and a toy bill
    zip_path = download_uci_zip(data_dir)
    txt_path = extract_household_txt(zip_path, data_dir)
    df_minute = load_minute_power(txt_path, tz=TZ)
    hourly_kwh = minute_to_hourly_kwh(df_minute)
    daily = hourly_to_daily_kwh_and_bill(hourly_kwh, tariff_per_kwh=TARIFF_PER_KWH)

    daily.to_csv(outputs / "historical_daily_kwh_and_bill.csv", index=True)
    hourly_kwh.to_csv(outputs / "historical_hourly_kwh.csv", index=True)

    # 2) Historical hourly weather over the same period
    start_date = hourly_kwh.index.min().date().isoformat()
    end_date = hourly_kwh.index.max().date().isoformat()
    weather_hist = fetch_archive_hourly(
        lat=LAT,
        lon=LON,
        start_date=start_date,
        end_date=end_date,
        hourly_vars=sorted(set(WEATHER_COLS + WEATHER_PV_COLS)),
        timezone=TZ,
        model="ERA5",
        cache_dir=cache / "openmeteo",
        chunk_days=180,
    )
    weather_hist.to_csv(outputs / "historical_weather_hourly.csv", index=True)

    # 3) Supervised dataset: (24h weather + cyclic time features) -> daily kWh
    pack = build_daily_supervised(
        daily_kwh=daily["daily_kwh"],
        weather_hourly=weather_hist,
        weather_cols=WEATHER_COLS,
        tz=TZ,
        scaler=None,
        fit_scaler=True,
    )
    train_pack, val_pack = train_val_split_time(pack, val_fraction=0.2)

    joblib.dump({"scaler": pack.scaler, "feature_names": pack.feature_names}, models / "scaler.joblib")

    cfg = TrainConfig(
        quantiles=(0.1, 0.5, 0.9),
        model_type=model_type,
        hidden_dim=64,
        num_layers=2,
        dropout=0.1,
        d_model=64,
        nhead=4,
        tf_layers=2,
        lr=1e-3,
        batch_size=128,
        epochs=50,
        weight_decay=1e-4,
        seed=42,
    )

    # Mild bias toward recent samples (helps with drift)
    w = _make_recency_weights(train_pack.dates, half_life_days=180.0)

    model, hist = train_quantile_model(train_pack.X, train_pack.y, val_pack.X, val_pack.y, cfg, sample_weights=w)
    save_model(model, models / "quantile_model.pt", cfg)
    save_training_curve(hist, outputs / "training_curve.png")

    # Validation predictions saved for diagnostics
    val_pred = predict_quantiles(model, val_pack.X)
    qcols = [f"q{q}" for q in cfg.quantiles]
    val_df = pd.DataFrame(val_pred, columns=qcols, index=val_pack.dates)
    val_df["y_true"] = val_pack.y
    val_df.to_csv(outputs / "val_predictions_daily_kwh.csv", index=True)

    meta = {
        "tz": TZ,
        "lat": LAT,
        "lon": LON,
        "weather_cols": WEATHER_COLS,
        "model_type": model_type,
        "quantiles": list(cfg.quantiles),
    }
    (outputs / "train_metadata.json").write_text(json.dumps(meta, indent=2))

    print(f"Saved model: {models / 'quantile_model.pt'}")
    print(f"Saved outputs under: {outputs}")


def synthetic_train_pipeline(workdir: Path, model_type: str) -> None:
    outputs = ensure_dir(workdir / "outputs")
    models = ensure_dir(workdir / "models")

    cfg_syn = SyntheticConfig(tz=TZ, seed=123)
    start = "2022-01-01"
    end = "2023-12-31 23:00"
    weather = generate_synthetic_weather(start, end, cfg_syn)
    hourly_load_kwh = generate_synthetic_load(weather)

    daily_kwh = hourly_load_kwh.resample("D").sum()
    daily = pd.DataFrame({"daily_kwh": daily_kwh, "bill_usd": daily_kwh * TARIFF_PER_KWH})
    daily.to_csv(outputs / "historical_daily_kwh_and_bill.csv", index=True)
    hourly_load_kwh.to_csv(outputs / "historical_hourly_kwh.csv", index=True)
    weather.to_csv(outputs / "historical_weather_hourly.csv", index=True)

    pack = build_daily_supervised(
        daily_kwh=daily["daily_kwh"],
        weather_hourly=weather,
        weather_cols=WEATHER_COLS,
        tz=TZ,
        scaler=None,
        fit_scaler=True,
    )
    train_pack, val_pack = train_val_split_time(pack, val_fraction=0.2)
    joblib.dump({"scaler": pack.scaler, "feature_names": pack.feature_names}, models / "scaler.joblib")

    cfg = TrainConfig(
        quantiles=(0.1, 0.5, 0.9),
        model_type=model_type,
        hidden_dim=64,
        num_layers=2,
        dropout=0.1,
        d_model=64,
        nhead=4,
        tf_layers=2,
        lr=1e-3,
        batch_size=128,
        epochs=40,
        weight_decay=1e-4,
        seed=42,
    )

    w = _make_recency_weights(train_pack.dates, half_life_days=120.0)
    model, hist = train_quantile_model(train_pack.X, train_pack.y, val_pack.X, val_pack.y, cfg, sample_weights=w)
    save_model(model, models / "quantile_model.pt", cfg)
    save_training_curve(hist, outputs / "training_curve.png")

    meta = {"tz": TZ, "lat": LAT, "lon": LON, "model_type": model_type, "synthetic": True}
    (outputs / "train_metadata.json").write_text(json.dumps(meta, indent=2))

    print("Synthetic training complete.")


def _build_X_for_days(
    weather_hourly: pd.DataFrame,
    scaler,
    tz: str,
) -> tuple[np.ndarray, pd.DatetimeIndex]:
    w = weather_hourly.copy()
    w.index = coerce_datetime_index(w.index, tz)
    if getattr(w.index, "hasnans", False):
        w = w.loc[~w.index.isna()].copy()
    if getattr(w.index, "has_duplicates", False):
        w = w.groupby(level=0).mean().sort_index()

    days = pd.date_range(w.index.min().floor("D"), w.index.max().floor("D"), freq="D", tz=tz)
    X_list, d_list = [], []
    for day in days:
        hours = pd.date_range(day, day + pd.Timedelta(hours=23), freq="h", tz=tz)
        if not hours.isin(w.index).all():
            continue
        wh = w.loc[hours, WEATHER_COLS].copy()
        wh = wh.interpolate(limit=3, limit_direction="both").ffill().bfill()

        hour = np.arange(24)
        hod_sin = np.sin(2 * np.pi * hour / 24.0)
        hod_cos = np.cos(2 * np.pi * hour / 24.0)
        dow = np.full(24, day.dayofweek)
        dow_sin = np.sin(2 * np.pi * dow / 7.0)
        dow_cos = np.cos(2 * np.pi * dow / 7.0)
        doy = np.full(24, day.dayofyear)
        doy_sin = np.sin(2 * np.pi * doy / 366.0)
        doy_cos = np.cos(2 * np.pi * doy / 366.0)

        feats = np.column_stack([wh.values, hod_sin, hod_cos, dow_sin, dow_cos, doy_sin, doy_cos]).astype(np.float32)
        X_list.append(scaler.transform(feats).astype(np.float32))
        d_list.append(day)

    return np.stack(X_list, axis=0), pd.DatetimeIndex(d_list)


def plan_pipeline(workdir: Path, pv_kwdc: float, batt_kwh: float) -> None:
    # Lazy imports: these require optional dependencies (pvlib and cvxpy).
    try:
        from src.pv_forecast import PVParams, pv_power_from_openmeteo
        from src.pricing import simple_tou_prices, simple_export_price
        from src.battery_opt import optimize_battery_schedule
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "Planning mode requires optional dependencies. Install via: pip install -r requirements.txt"
        ) from e

    outputs = ensure_dir(workdir / "outputs")
    models = ensure_dir(workdir / "models")
    cache = ensure_dir(workdir / "cache")

    scaler_pack = joblib.load(models / "scaler.joblib")
    scaler = scaler_pack["scaler"]
    feature_names = scaler_pack["feature_names"]

    cfg_fallback = TrainConfig(quantiles=(0.1, 0.5, 0.9))
    model = load_model(models / "quantile_model.pt", input_dim=len(feature_names), cfg_fallback=cfg_fallback)

    # Historical load used to derive hourly shape
    hourly_hist = pd.read_csv(outputs / "historical_hourly_kwh.csv", index_col=0)
    hourly_hist.index = coerce_datetime_index(hourly_hist.index, TZ)
    hourly_kwh_hist = hourly_hist.iloc[:, 0]
    shape = make_hourly_shape(hourly_kwh_hist, tz=TZ)

    # 4) 15-day weather forecast (Open-Meteo)
    weather_fcst = fetch_forecast_hourly(
        lat=LAT,
        lon=LON,
        forecast_days=16,
        hourly_vars=sorted(set(WEATHER_COLS + WEATHER_PV_COLS)),
        timezone=TZ,
        cache_dir=cache / "openmeteo",
    )

    fcst_start = weather_fcst.index.min().floor("D")
    fcst_end = fcst_start + pd.Timedelta(days=15) - pd.Timedelta(hours=1)
    weather_15d = weather_fcst.loc[fcst_start:fcst_end].copy()
    # Normalize forecast index to a single named timezone (avoids tz mismatch in downstream joins).
    weather_15d.index = coerce_datetime_index(weather_15d.index, TZ)
    if getattr(weather_15d.index, "hasnans", False):
        weather_15d = weather_15d.loc[~weather_15d.index.isna()].copy()
    if getattr(weather_15d.index, "has_duplicates", False):
        weather_15d = weather_15d.groupby(level=0).mean().sort_index()
    # Persist the raw Open-Meteo forecast profile.
    weather_15d.to_csv(outputs / "forecast_weather_hourly_15d.csv", index=True)

    # Issue time for all logs/corrections in this planning run.
    issue_time = pd.Timestamp.now(tz=TZ)

    # Log raw forecast weather so update() can learn bias corrections.
    append_weather_forecast_log(
        outputs / WEATHER_FORECAST_LOG_FILE,
        issue_time=issue_time,
        weather_hourly=weather_15d,
        tz=TZ,
        cols=sorted(set(WEATHER_COLS + WEATHER_PV_COLS)),
    )

    # Apply a learned bias corrector (if available). This improves both load and PV planning.
    weather_15d_corr = weather_15d
    corr_path = models / WEATHER_CORRECTOR_FILE
    if corr_path.exists():
        try:
            corr = WeatherBiasCorrector.load(corr_path)
            weather_15d_corr = corr.apply(weather_15d, issue_time=issue_time)
        except Exception as e:
            print(f"Warning: failed to apply weather bias corrector ({e}). Using raw forecast weather.")
            weather_15d_corr = weather_15d

    weather_15d_corr.to_csv(outputs / "forecast_weather_hourly_15d_corrected.csv", index=True)

    # Forecast load distribution (daily quantiles)
    X_fcst, fcst_days = _build_X_for_days(weather_15d_corr, scaler=scaler, tz=TZ)
    pred_q = predict_quantiles(model, X_fcst)
    qcols = [f"q{q}" for q in cfg_fallback.quantiles]
    daily_q = pd.DataFrame(pred_q, columns=qcols, index=fcst_days)
    daily_q.to_csv(outputs / "forecast_daily_kwh_quantiles.csv", index=True)
    plot_forecast_quantiles(fcst_days, daily_q, outputs / "forecast_daily_quantiles.png")

    # Log forecast for next-day evaluation
    append_daily_forecast_log(outputs / FORECAST_LOG_FILE, issue_time=issue_time, daily_quantiles=daily_q, tz=TZ)
    (outputs / "latest_plan_meta.json").write_text(
        json.dumps(
            {"issue_time": issue_time.isoformat(), "pv_kwdc": pv_kwdc, "batt_kwh": batt_kwh, "tz": TZ},
            indent=2,
        )
    )

    # Convert daily median -> hourly forecast (simple shape model)
    daily_median = daily_q["q0.5"].rename("daily_kwh")
    hourly_load_kwh = daily_to_hourly_forecast(daily_median, shape, tz=TZ)
    hourly_load_kw = (hourly_load_kwh / 1.0).rename("load_kw")
    hourly_load_kw.to_csv(outputs / "forecast_hourly_load_kw.csv", index=True)

    # PV forecast (pvlib PVWatts)
    pv = PVParams(
        pv_capacity_kwdc=pv_kwdc,
        inverter_capacity_kwac=pv_kwdc,
        tilt_deg=30.0,
        azimuth_deg=0.0,
        losses=0.14,
    )
    pv_kw = pv_power_from_openmeteo(weather_15d_corr, lat=LAT, lon=LON, pv=pv)
    pv_kw.to_csv(outputs / "forecast_hourly_pv_kw.csv", index=True)

    plot_pv_load_series(hourly_load_kw, pv_kw.reindex(hourly_load_kw.index).fillna(0.0), outputs / "plot_load_vs_pv.png")

    # Battery scheduling (LP)
    hourly_load_kw.index = coerce_datetime_index(hourly_load_kw.index, TZ)
    pv_kw.index = coerce_datetime_index(pv_kw.index, TZ)
    idx = hourly_load_kw.index.intersection(pv_kw.index)
    idx = pd.DatetimeIndex(idx).sort_values()
    load_kw = hourly_load_kw.reindex(idx).ffill().fillna(0.0)
    pv_kw = pv_kw.reindex(idx).fillna(0.0)

    price_buy = simple_tou_prices(idx)
    price_sell = simple_export_price(idx)

    batt = BatteryParams(
        capacity_kwh=batt_kwh,
        p_charge_max_kw=min(5.0, batt_kwh),
        p_discharge_max_kw=min(5.0, batt_kwh),
        eta_charge=0.95,
        eta_discharge=0.95,
        soc0_kwh=0.5 * batt_kwh,
        soc_min_kwh=0.1 * batt_kwh,
        soc_max_kwh=batt_kwh,
        degradation_cost_per_kwh=0.01,
        demand_charge_per_kw=0.0,
    )

    schedule = optimize_battery_schedule(load_kw, pv_kw, price_buy, price_sell, batt)
    schedule.to_csv(outputs / "battery_schedule_hourly.csv", index=True)
    plot_battery_schedule(schedule, outputs / "battery_schedule_plots.png")

    total_cost = schedule["objective_energy_cost"].sum() + schedule["objective_degradation_cost"].sum()
    baseline_import = (load_kw - pv_kw).clip(lower=0)
    baseline_cost = (price_buy * baseline_import).sum()

    summary = pd.DataFrame(
        {"metric": ["baseline_cost_no_battery", "optimized_cost_with_battery", "savings"], "value": [baseline_cost, total_cost, baseline_cost - total_cost]}
    )
    summary.to_csv(outputs / "summary_costs.csv", index=False)

    print(f"Saved forecasts + schedule under: {outputs}")
    print(summary)


def synthetic_plan_pipeline(workdir: Path, pv_kwdc: float, batt_kwh: float) -> None:
    """Offline demo: generate synthetic future weather (15 days) and run forecast + PV + battery schedule."""
    # Lazy imports: these require optional dependencies (pvlib and cvxpy).
    try:
        from src.pv_forecast import PVParams, pv_power_from_openmeteo
        from src.pricing import simple_tou_prices, simple_export_price
        from src.battery_opt import optimize_battery_schedule
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "Planning mode requires optional dependencies. Install via: pip install -r requirements.txt"
        ) from e

    outputs = ensure_dir(workdir / "outputs")
    models = ensure_dir(workdir / "models")

    scaler_pack = joblib.load(models / "scaler.joblib")
    scaler = scaler_pack["scaler"]
    feature_names = scaler_pack["feature_names"]

    cfg_fallback = TrainConfig(quantiles=(0.1, 0.5, 0.9))
    model = load_model(models / "quantile_model.pt", input_dim=len(feature_names), cfg_fallback=cfg_fallback)

    # Historical load used to derive hourly shape
    hourly_hist = pd.read_csv(outputs / "historical_hourly_kwh.csv", index_col=0)
    hourly_hist.index = coerce_datetime_index(hourly_hist.index, TZ)
    hourly_kwh_hist = hourly_hist.iloc[:, 0]
    shape = make_hourly_shape(hourly_kwh_hist, tz=TZ)

    start = pd.Timestamp.now(tz=TZ).floor("D")
    end = start + pd.Timedelta(days=15, hours=23)
    weather_15d = generate_synthetic_weather(str(start), str(end), SyntheticConfig(tz=TZ, seed=999))
    weather_15d.to_csv(outputs / "forecast_weather_hourly_15d.csv", index=True)

    # Forecast load distribution (daily quantiles)
    X_fcst, fcst_days = _build_X_for_days(weather_15d, scaler=scaler, tz=TZ)
    pred_q = predict_quantiles(model, X_fcst)
    qcols = [f"q{q}" for q in cfg_fallback.quantiles]
    daily_q = pd.DataFrame(pred_q, columns=qcols, index=fcst_days)
    daily_q.to_csv(outputs / "forecast_daily_kwh_quantiles.csv", index=True)
    plot_forecast_quantiles(fcst_days, daily_q, outputs / "forecast_daily_quantiles.png")

    issue_time = pd.Timestamp.now(tz=TZ)
    append_daily_forecast_log(outputs / FORECAST_LOG_FILE, issue_time=issue_time, daily_quantiles=daily_q, tz=TZ)
    (outputs / "latest_plan_meta.json").write_text(
        json.dumps({"issue_time": issue_time.isoformat(), "pv_kwdc": pv_kwdc, "batt_kwh": batt_kwh, "tz": TZ, "synthetic": True}, indent=2)
    )

    # Convert daily median -> hourly forecast
    daily_median = daily_q["q0.5"].rename("daily_kwh")
    hourly_load_kwh = daily_to_hourly_forecast(daily_median, shape, tz=TZ)
    hourly_load_kw = (hourly_load_kwh / 1.0).rename("load_kw")
    hourly_load_kw.to_csv(outputs / "forecast_hourly_load_kw.csv", index=True)

    # PV forecast
    pv = PVParams(pv_capacity_kwdc=pv_kwdc, inverter_capacity_kwac=pv_kwdc, tilt_deg=30.0, azimuth_deg=0.0, losses=0.14)
    pv_kw = pv_power_from_openmeteo(weather_15d, lat=LAT, lon=LON, pv=pv)
    pv_kw.to_csv(outputs / "forecast_hourly_pv_kw.csv", index=True)

    plot_pv_load_series(hourly_load_kw, pv_kw.reindex(hourly_load_kw.index).fillna(0.0), outputs / "plot_load_vs_pv.png")

    # Battery scheduling
    hourly_load_kw.index = coerce_datetime_index(hourly_load_kw.index, TZ)
    pv_kw.index = coerce_datetime_index(pv_kw.index, TZ)
    idx2 = hourly_load_kw.index.intersection(pv_kw.index)
    idx2 = pd.DatetimeIndex(idx2).sort_values()
    load_kw = hourly_load_kw.reindex(idx2).ffill().fillna(0.0)
    pv_kw2 = pv_kw.reindex(idx2).fillna(0.0)

    price_buy = simple_tou_prices(idx2)
    price_sell = simple_export_price(idx2)

    batt = BatteryParams(
        capacity_kwh=batt_kwh,
        p_charge_max_kw=min(5.0, batt_kwh),
        p_discharge_max_kw=min(5.0, batt_kwh),
        eta_charge=0.95,
        eta_discharge=0.95,
        soc0_kwh=0.5 * batt_kwh,
        soc_min_kwh=0.1 * batt_kwh,
        soc_max_kwh=batt_kwh,
        degradation_cost_per_kwh=0.01,
        demand_charge_per_kw=0.0,
    )

    schedule = optimize_battery_schedule(load_kw, pv_kw2, price_buy, price_sell, batt)
    schedule.to_csv(outputs / "battery_schedule_hourly.csv", index=True)
    plot_battery_schedule(schedule, outputs / "battery_schedule_plots.png")

    print(f"Synthetic plan written under: {outputs}")


def update_pipeline(
    workdir: Path,
    new_load_csv: Path,
    model_type: str,
    retrain_policy: str,
    mape_threshold: float,
    width_ratio_threshold: float,
    update_window_days: int,
    force_retrain: bool,
    update_epochs: int,
    update_lr: float,
) -> None:
    """Daily assimilation + conditional retraining.

    What it does:
      1) Append new observed load.
      2) Pull actual weather for that date range.
      3) Evaluate the most recent forecast for that day vs actual (if forecast log exists).
      4) Retrain / fine-tune if triggered by the chosen policy.
    """
    outputs = ensure_dir(workdir / "outputs")
    models = ensure_dir(workdir / "models")
    cache = ensure_dir(workdir / "cache")

    hist_hourly_path = outputs / "historical_hourly_kwh.csv"
    hist_weather_path = outputs / "historical_weather_hourly.csv"
    hist_daily_path = outputs / "historical_daily_kwh_and_bill.csv"

    if not hist_hourly_path.exists() or not hist_weather_path.exists() or not hist_daily_path.exists():
        raise FileNotFoundError("Run --mode train (or synthetic_train) first to create baseline historical files.")

    # ----------------------
    # Ingest new hourly load
    # ----------------------
    new_df = pd.read_csv(new_load_csv)
    time_col = new_df.columns[0]
    new_df = new_df.rename(columns={time_col: "time"})
    new_df["time"] = coerce_datetime_series(new_df["time"], TZ)
    new_df = new_df.set_index("time").sort_index()

    if "load_kwh" in new_df.columns:
        hourly_kwh_new = new_df["load_kwh"].astype(float)
    elif "load_kw" in new_df.columns:
        hourly_kwh_new = new_df["load_kw"].astype(float) * 1.0
    else:
        raise ValueError("new_load_csv must contain 'load_kw' or 'load_kwh' column.")

    hourly_kwh_new.name = "load_kwh"
    _append_timeseries(hist_hourly_path, hourly_kwh_new.to_frame())

    # New daily truth for evaluation (only the new chunk)
    daily_kwh_new = hourly_kwh_new.resample("D").sum()
    daily_kwh_new.name = "daily_kwh"

    # Recompute daily for the full history (used for training)
    hourly_all = pd.read_csv(hist_hourly_path, index_col=0)
    hourly_all.index = coerce_datetime_index(hourly_all.index, TZ)
    hourly_all_s = hourly_all.iloc[:, 0].astype(float)

    daily_kwh_all = hourly_all_s.resample("D").sum()
    daily_all = pd.DataFrame({"daily_kwh": daily_kwh_all, "bill_usd": daily_kwh_all * TARIFF_PER_KWH})
    daily_all.to_csv(hist_daily_path, index=True)

    # ----------------------
    # Pull actual weather for the new range and append
    # ----------------------
    start_date = hourly_kwh_new.index.min().date().isoformat()
    end_date = hourly_kwh_new.index.max().date().isoformat()
    weather_new = fetch_archive_hourly(
        lat=LAT,
        lon=LON,
        start_date=start_date,
        end_date=end_date,
        hourly_vars=sorted(set(WEATHER_COLS + WEATHER_PV_COLS)),
        timezone=TZ,
        model="ERA5",
        cache_dir=cache / "openmeteo",
        chunk_days=60,
    )
    _append_timeseries(hist_weather_path, weather_new)

    # ----------------------
    # Update weather forecast bias correction (temperature + irradiance)
    # ----------------------
    # This is intentionally *low variance*: it estimates a bias surface by lead-time bucket + hour-of-day.
    # We update it regardless of whether we retrain the load model, because it is cheap and stable.
    weather_fcst_log = read_weather_forecast_log(outputs / WEATHER_FORECAST_LOG_FILE)
    if weather_fcst_log is not None and len(weather_fcst_log) > 0:
        pairs_new = build_weather_pairs(
            weather_fcst_log,
            realized_weather_hourly=weather_new,
            tz=TZ,
            variables=WEATHER_CORRECTION_COLS,
        )
        if pairs_new is not None and len(pairs_new) > 0:
            pairs_path = outputs / WEATHER_PAIRS_FILE
            if pairs_path.exists():
                old_pairs = pd.read_csv(pairs_path)
                pairs_all = pd.concat([old_pairs, pairs_new], ignore_index=True)
            else:
                pairs_all = pairs_new.copy()

            # Deduplicate by (issue_time_utc, target_time_utc)
            if "issue_time_utc" in pairs_all.columns and "target_time_utc" in pairs_all.columns:
                pairs_all = pairs_all.drop_duplicates(subset=["issue_time_utc", "target_time_utc"], keep="last")
            pairs_all.to_csv(pairs_path, index=False)

            # Fit/update corrector on a rolling window to avoid overfitting to a single bad week.
            pairs_all["target_time_utc"] = pd.to_datetime(pairs_all["target_time_utc"], utc=True, errors="coerce")
            tmax = pairs_all["target_time_utc"].max()
            if pd.notna(tmax):
                cutoff = tmax - pd.Timedelta(days=365)
                pairs_recent = pairs_all[pairs_all["target_time_utc"] >= cutoff].copy()
            else:
                pairs_recent = pairs_all

            corr_path = models / WEATHER_CORRECTOR_FILE
            prev = None
            if corr_path.exists():
                try:
                    prev = WeatherBiasCorrector.load(corr_path)
                except Exception:
                    prev = None

            corr = WeatherBiasCorrector.fit(
                pairs_recent,
                tz=TZ,
                variables=WEATHER_CORRECTION_COLS,
                lead_bucket_hours=24,
                max_lead_hours=15 * 24,
                min_samples_per_cell=8,
                method="median",
                previous=prev,
                blend_alpha=0.35,
            )
            corr.save(corr_path)
            print(f"Weather correction updated: {len(pairs_new)} new pairs (rolling window={len(pairs_recent)}). Saved: {corr_path}")
        else:
            print("Weather correction skipped: no matching forecast entries for the new time range.")
    else:
        print("Weather correction skipped: no weather forecast history found (run --mode plan first).")

    # ----------------------
    # Evaluate forecast vs actual (if we have a forecast log)
    # ----------------------
    forecast_log_path = outputs / FORECAST_LOG_FILE
    metrics_df = pd.DataFrame()
    decision = None

    forecast_log = read_forecast_log(forecast_log_path)

    metrics_source = None
    matched_count = 0

    if forecast_log is not None and len(forecast_log) > 0:
        matched = match_latest_forecasts_for_targets(forecast_log, daily_kwh_new.index, tz=TZ)
        matched_count = int(len(matched))
        metrics_df = evaluate_daily_quantile_forecast(matched, daily_kwh_new, tz=TZ)
        metrics_source = "forecast_log"

    # Fallback: if we have no matching forecasts (or metrics are empty), evaluate the *current* model
    # on the new window using realized weather. This produces "hindcast" metrics that are still useful
    # for deciding whether the model is drifting, even if no forecast was logged for those days.
    if metrics_df is None or len(metrics_df) == 0:
        try:
            scaler_pack = joblib.load(models / "scaler.joblib")
            scaler = scaler_pack["scaler"]
            feature_names = scaler_pack["feature_names"]

            cfg_eval = TrainConfig(quantiles=(0.1, 0.5, 0.9), model_type=model_type)
            model_eval = load_model(models / "quantile_model.pt", input_dim=len(feature_names), cfg_fallback=cfg_eval)

            X_eval, eval_days = _build_X_for_days(weather_new, scaler=scaler, tz=TZ)
            if len(eval_days) > 0:
                pred_q = predict_quantiles(model_eval, X_eval)
                qcols = [f"q{q}" for q in cfg_eval.quantiles]
                daily_q = pd.DataFrame(pred_q, columns=qcols, index=eval_days)

                issue_time = pd.Timestamp.now(tz=TZ)
                td = coerce_datetime_index(daily_q.index, TZ).floor("D").strftime("%Y-%m-%d")
                matched = daily_q.copy()
                matched.index = td
                matched = matched.reset_index().rename(columns={"index": "target_date"})
                matched["issue_time"] = issue_time.isoformat()
                matched["issue_date"] = issue_time.floor("D").strftime("%Y-%m-%d")

                matched_count = int(len(matched))
                metrics_df = evaluate_daily_quantile_forecast(matched, daily_kwh_new, tz=TZ)
                metrics_source = "hindcast_current_model"
        except Exception as e:
            # Keep metrics empty; decide_retrain() will return no_metrics_available.
            if metrics_source is None:
                metrics_source = "none"

    if metrics_df is not None and len(metrics_df) > 0:
        metrics_df.to_csv(outputs / "update_forecast_metrics.csv", index=False)

    decision = decide_retrain(
        metrics_df,
        retrain_policy=retrain_policy,
        mape_threshold=mape_threshold,
        outside_interval_trigger=True,
        width_ratio_threshold=width_ratio_threshold,
    )

    (outputs / "update_decision.json").write_text(
        json.dumps(
            {
                "retrain": bool(decision.retrain),
                "reason": decision.reason,
                "stats": decision.stats,
                "policy": retrain_policy,
                "mape_threshold": mape_threshold,
                "width_ratio_threshold": width_ratio_threshold,
                "metrics_source": metrics_source,
                "matched_forecasts": matched_count,
            },
            indent=2,
        )
    )

    retrain = bool(force_retrain) or (bool(decision.retrain) if decision is not None else False)

    if not retrain:
        print("Update: appended new data (load + weather). Retraining skipped.")
        if decision is not None:
            print(f"Decision: retrain={decision.retrain} reason={decision.reason} stats={decision.stats}")
        return

    # ----------------------
    # Fine-tune (continual learning) using history + recency weighting
    # ----------------------
    weather_all = pd.read_csv(hist_weather_path, index_col=0)
    weather_all.index = coerce_datetime_index(weather_all.index, TZ)

    scaler_pack = joblib.load(models / "scaler.joblib")
    scaler = scaler_pack["scaler"]

    pack = build_daily_supervised(
        daily_kwh=daily_all["daily_kwh"],
        weather_hourly=weather_all,
        weather_cols=WEATHER_COLS,
        tz=TZ,
        scaler=scaler,
        fit_scaler=False,
    )
    pack = _subset_last_window(pack, update_window_days)
    train_pack, val_pack = train_val_split_time(pack, val_fraction=0.2)

    cfg_update = TrainConfig(
        quantiles=(0.1, 0.5, 0.9),
        model_type=model_type,
        lr=float(update_lr),
        batch_size=128,
        epochs=int(update_epochs),
        seed=42,
    )
    model = load_model(models / "quantile_model.pt", input_dim=train_pack.X.shape[-1], cfg_fallback=cfg_update)

    w = _make_recency_weights(train_pack.dates, half_life_days=90.0)
    model_ft, hist = train_quantile_model(train_pack.X, train_pack.y, val_pack.X, val_pack.y, cfg_update, sample_weights=w)

    save_model(model_ft, models / "quantile_model.pt", cfg_update)
    save_training_curve(hist, outputs / "training_curve_update.png")

    print("Update complete: appended new data and fine-tuned model.")
    print(f"Model updated at: {models / 'quantile_model.pt'}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workdir", type=str, default=".")
    p.add_argument("--mode", choices=["train", "plan", "update", "synthetic_train", "synthetic_plan"], required=True)

    p.add_argument("--model_type", choices=["lstm", "transformer"], default="transformer")
    p.add_argument("--pv_kwdc", type=float, default=5.0)
    p.add_argument("--batt_kwh", type=float, default=10.0)

    p.add_argument("--new_load_csv", type=str, default="", help="CSV with columns: time, load_kw (or load_kwh)")

    # Update / continual learning controls
    p.add_argument("--retrain_policy", choices=["always", "never", "outside_interval", "error", "uncertainty", "error_or_uncertainty"], default="error_or_uncertainty")
    p.add_argument("--mape_threshold", type=float, default=0.15)
    p.add_argument("--width_ratio_threshold", type=float, default=0.6)
    p.add_argument("--update_window_days", type=int, default=730, help="Train on last N days during update (0=all history).")
    p.add_argument("--force_retrain", action="store_true")
    p.add_argument("--update_epochs", type=int, default=10)
    p.add_argument("--update_lr", type=float, default=5e-4)

    args = p.parse_args()
    workdir = Path(args.workdir).resolve()

    if args.mode == "train":
        train_pipeline(workdir, model_type=args.model_type)
    elif args.mode == "synthetic_train":
        synthetic_train_pipeline(workdir, model_type=args.model_type)
    elif args.mode == "plan":
        plan_pipeline(workdir, pv_kwdc=args.pv_kwdc, batt_kwh=args.batt_kwh)
    elif args.mode == "synthetic_plan":
        synthetic_plan_pipeline(workdir, pv_kwdc=args.pv_kwdc, batt_kwh=args.batt_kwh)
    else:
        if not args.new_load_csv:
            raise ValueError("--new_load_csv is required for --mode update")
        update_pipeline(
            workdir,
            new_load_csv=Path(args.new_load_csv),
            model_type=args.model_type,
            retrain_policy=args.retrain_policy,
            mape_threshold=args.mape_threshold,
            width_ratio_threshold=args.width_ratio_threshold,
            update_window_days=args.update_window_days,
            force_retrain=args.force_retrain,
            update_epochs=args.update_epochs,
            update_lr=args.update_lr,
        )


if __name__ == "__main__":
    main()
