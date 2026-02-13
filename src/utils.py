from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Tuple
import hashlib
import json

import pandas as pd

def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def coerce_datetime_index(index: pd.Index, tz: str) -> pd.DatetimeIndex:
    """Coerce a datetime-like index to a single named timezone.

    Why this exists:
      * When tz-aware timestamps are written to CSV, pandas typically serializes them as
        ISO strings with a **fixed UTC offset** (e.g., ``+01:00`` / ``+02:00``).
      * If the series spans DST transitions, that CSV will contain **mixed offsets**.
      * ``pd.to_datetime(...)`` can raise ``ValueError: Mixed timezones detected`` on such data.

    This helper makes CSV round-trips robust by:
      1) Attempting a normal parse.
      2) Falling back to ``utc=True`` if mixed offsets are detected.
      3) Converting/localizing to the provided *named* timezone.

    It also handles DST edge cases when localizing *naive* timestamps (spring-forward gaps and
    fall-back ambiguity) by using pandas' ``nonexistent``/``ambiguous`` controls.
    """
    try:
        dt = pd.to_datetime(index)
    except ValueError as e:
        if "Mixed timezones" in str(e):
            dt = pd.to_datetime(index, utc=True)
        else:
            raise

    if not isinstance(dt, pd.DatetimeIndex):
        dt = pd.DatetimeIndex(dt)

    if dt.tz is None:
        # Naive -> localize with DST-safe options.
        try:
            return dt.tz_localize(tz, ambiguous="infer", nonexistent="shift_forward")
        except ValueError:
            # If inference fails, mark problematic instants as NaT (caller may drop).
            return dt.tz_localize(tz, ambiguous="NaT", nonexistent="NaT")
    return dt.tz_convert(tz)


def coerce_datetime_series(s: pd.Series, tz: str) -> pd.Series:
    """Coerce a datetime-like Series to a single named timezone (see coerce_datetime_index)."""
    try:
        dt = pd.to_datetime(s)
    except ValueError as e:
        if "Mixed timezones" in str(e):
            dt = pd.to_datetime(s, utc=True)
        else:
            raise

    # dt is a Series[datetime64[ns]] or Series[datetime64[ns, tz]]
    if getattr(dt.dt, "tz", None) is None:
        try:
            return dt.dt.tz_localize(tz, ambiguous="infer", nonexistent="shift_forward")
        except ValueError:
            return dt.dt.tz_localize(tz, ambiguous="NaT", nonexistent="NaT")
    return dt.dt.tz_convert(tz)

def sha1_of_dict(d: dict) -> str:
    payload = json.dumps(d, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(payload).hexdigest()

def date_chunks(start_date: str, end_date: str, chunk_days: int = 90) -> Iterable[Tuple[str, str]]:
    """Yield (start,end) ISO dates inclusive for chunked API calls."""
    import datetime as _dt
    s = _dt.date.fromisoformat(start_date)
    e = _dt.date.fromisoformat(end_date)
    cur = s
    while cur <= e:
        nxt = min(cur + _dt.timedelta(days=chunk_days - 1), e)
        yield (cur.isoformat(), nxt.isoformat())
        cur = nxt + _dt.timedelta(days=1)

@dataclass(frozen=True)
class BatteryParams:
    capacity_kwh: float = 10.0
    p_charge_max_kw: float = 5.0
    p_discharge_max_kw: float = 5.0
    eta_charge: float = 0.95
    eta_discharge: float = 0.95
    soc0_kwh: float = 5.0
    soc_min_kwh: float = 1.0
    soc_max_kwh: float = 10.0
    degradation_cost_per_kwh: float = 0.01  # $ per kWh throughput
    demand_charge_per_kw: float = 0.0       # $ per kW of peak import (optional)
