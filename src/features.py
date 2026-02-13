from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Optional
import numpy as np
import pandas as pd
from .utils import coerce_datetime_index
from sklearn.preprocessing import StandardScaler

@dataclass(frozen=True)
class DatasetPack:
    X: np.ndarray              # (N, 24, D)
    y: np.ndarray              # (N,)
    dates: pd.DatetimeIndex    # (N,) day timestamps (start of day)
    scaler: StandardScaler
    feature_names: List[str]

def _cyclic(v: np.ndarray, period: float) -> Tuple[np.ndarray, np.ndarray]:
    angle = 2.0 * np.pi * (v / period)
    return np.sin(angle), np.cos(angle)

def build_daily_supervised(
    daily_kwh: pd.Series,
    weather_hourly: pd.DataFrame,
    weather_cols: List[str],
    tz: str = "Europe/Paris",
    scaler: Optional[StandardScaler] = None,
    fit_scaler: bool = True,
) -> DatasetPack:
    """Build (X,y) where X is 24-hour weather profile + cyclic time features, y is daily kWh.

    - If `scaler` is provided and `fit_scaler=False`, it is used to transform features (stable scaling across updates).
    - If `scaler` is None, a new StandardScaler is fit.
    """
    daily_kwh = daily_kwh.copy()
    daily_kwh.index = coerce_datetime_index(daily_kwh.index, tz)

    w = weather_hourly.copy()
    w.index = coerce_datetime_index(w.index, tz)
    # If DST localization produced NaT or duplicate instants, clean them up.
    if getattr(w.index, "hasnans", False):
        w = w.loc[~w.index.isna()].copy()
    if getattr(w.index, "has_duplicates", False):
        w = w.groupby(level=0).mean().sort_index()

    start = max(daily_kwh.index.min(), w.index.min().floor("D"))
    end = min(daily_kwh.index.max(), w.index.max().floor("D"))
    daily = daily_kwh.loc[start:end].copy()

    X_list, y_list, d_list = [], [], []

    for day, y in daily.items():
        day_start = day.floor("D")
        hours = pd.date_range(day_start, day_start + pd.Timedelta(hours=23), freq="h", tz=tz)
        if not hours.isin(w.index).all():
            continue
        wh = w.loc[hours, weather_cols].copy()
        wh = wh.interpolate(limit=3, limit_direction="both").ffill().bfill()

        hour = np.arange(24)
        hod_sin, hod_cos = _cyclic(hour, 24.0)
        dow = np.full(24, day_start.dayofweek)
        dow_sin, dow_cos = _cyclic(dow, 7.0)
        doy = np.full(24, day_start.dayofyear)
        doy_sin, doy_cos = _cyclic(doy, 366.0)

        feats = np.column_stack([
            wh.values,
            hod_sin, hod_cos,
            dow_sin, dow_cos,
            doy_sin, doy_cos,
        ])
        X_list.append(feats.astype(np.float32))
        y_list.append(float(y))
        d_list.append(day_start)

    X_raw = np.stack(X_list, axis=0)
    y = np.array(y_list, dtype=np.float32)
    dates = pd.DatetimeIndex(d_list)

    feature_names = list(weather_cols) + [
        "hod_sin","hod_cos",
        "dow_sin","dow_cos",
        "doy_sin","doy_cos",
    ]

    if scaler is None:
        scaler = StandardScaler()
        fit_scaler = True

    X2d = X_raw.reshape(-1, X_raw.shape[-1])
    if fit_scaler:
        X_scaled = scaler.fit_transform(X2d).reshape(X_raw.shape).astype(np.float32)
    else:
        X_scaled = scaler.transform(X2d).reshape(X_raw.shape).astype(np.float32)

    return DatasetPack(X=X_scaled, y=y, dates=dates, scaler=scaler, feature_names=feature_names)

def train_val_split_time(pack: DatasetPack, val_fraction: float = 0.2) -> Tuple[DatasetPack, DatasetPack]:
    """Time-based split: last val_fraction used for validation."""
    n = pack.X.shape[0]
    n_val = max(1, int(n * val_fraction))
    n_train = n - n_val
    train = DatasetPack(
        X=pack.X[:n_train],
        y=pack.y[:n_train],
        dates=pack.dates[:n_train],
        scaler=pack.scaler,
        feature_names=pack.feature_names,
    )
    val = DatasetPack(
        X=pack.X[n_train:],
        y=pack.y[n_train:],
        dates=pack.dates[n_train:],
        scaler=pack.scaler,
        feature_names=pack.feature_names,
    )
    return train, val

def make_hourly_shape(hourly_kwh: pd.Series, tz: str = "Europe/Paris") -> pd.DataFrame:
    """Average hourly fraction of daily energy by (is_weekend, month, hour)."""
    s = hourly_kwh.copy()
    s.index = coerce_datetime_index(s.index, tz)
    if getattr(s.index, "hasnans", False):
        s = s.loc[~s.index.isna()].copy()
    if getattr(s.index, "has_duplicates", False):
        # If DST shift_forward created duplicates, sum energy contributions at the same instant.
        s = s.groupby(level=0).sum().sort_index()

    df = s.to_frame("kwh")
    df["date"] = df.index.floor("D")
    df["hour"] = df.index.hour
    df["month"] = df.index.month
    df["is_weekend"] = (df.index.dayofweek >= 5).astype(int)

    daily = df.groupby("date")["kwh"].sum().rename("daily_kwh")
    df = df.join(daily, on="date")
    df = df[df["daily_kwh"] > 0]
    df["frac"] = df["kwh"] / df["daily_kwh"]

    shape = df.groupby(["is_weekend","month","hour"])["frac"].mean().to_frame()

    def _renorm(g: pd.DataFrame) -> pd.DataFrame:
        return g / g.sum()

    shape = shape.groupby(level=[0,1]).apply(_renorm).reset_index(level=[0,1], drop=True)
    return shape

def daily_to_hourly_forecast(daily_kwh: pd.Series, shape: pd.DataFrame, tz: str = "Europe/Paris") -> pd.Series:
    """Expand daily kWh into an hourly forecast using historical hourly fraction shapes."""
    daily_kwh = daily_kwh.copy()
    daily_kwh.index = coerce_datetime_index(daily_kwh.index, tz)

    parts = []
    for day, ekwh in daily_kwh.items():
        day_start = day.floor("D")
        is_weekend = int(day_start.dayofweek >= 5)
        month = int(day_start.month)
        hours = pd.date_range(day_start, day_start + pd.Timedelta(hours=23), freq="h", tz=tz)

        try:
            frac_df = shape.loc[(is_weekend, month)]
        except KeyError:
            frac_df = shape.groupby(level=[1,2]).mean().loc[month]

        frac = frac_df.reindex(hours.hour).fillna(1/24).values.reshape(-1)
        frac = frac / frac.sum()
        parts.append(pd.Series(ekwh * frac, index=hours))

    out = pd.concat(parts).sort_index()
    out.name = "load_kwh"
    return out