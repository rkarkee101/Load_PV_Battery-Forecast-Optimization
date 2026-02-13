from __future__ import annotations

import numpy as np
import pandas as pd


def _as_datetime_index(index: pd.Index) -> pd.DatetimeIndex:
    """Ensure we have a DatetimeIndex (timezone-aware or naive).

    In some pipeline steps, intersections/reindexing can yield a plain Index of Timestamps.
    We normalize here so downstream code can safely use .hour, .dayofweek, etc.
    """
    if isinstance(index, pd.DatetimeIndex):
        return index
    dt = pd.to_datetime(index)
    if not isinstance(dt, pd.DatetimeIndex):
        dt = pd.DatetimeIndex(dt)
    return dt


def simple_tou_prices(index: pd.Index) -> pd.Series:
    """Toy time-of-use buy price ($/kWh)."""
    idx = _as_datetime_index(index)
    hours = idx.hour
    price = np.full(len(idx), 0.18, dtype=float)
    shoulder = (hours >= 7) & (hours < 16)
    peak = (hours >= 16) & (hours < 21)
    price[shoulder] = 0.25
    price[peak] = 0.35
    return pd.Series(price, index=idx, name="price_buy")


def simple_export_price(index: pd.Index) -> pd.Series:
    """Toy export price ($/kWh)."""
    idx = _as_datetime_index(index)
    return pd.Series(np.full(len(idx), 0.06, dtype=float), index=idx, name="price_sell")
