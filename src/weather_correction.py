from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional
import json

import numpy as np
import pandas as pd

from .utils import coerce_datetime_index


IRRADIANCE_COLS = {
    "shortwave_radiation",
    "direct_normal_irradiance",
    "diffuse_radiation",
}


def append_weather_forecast_log(
    path: Path,
    issue_time: pd.Timestamp,
    weather_hourly: pd.DataFrame,
    tz: str,
    cols: Optional[List[str]] = None,
) -> None:
    """Append the *raw* forecast weather profile used in `plan`.

    We log in UTC to avoid DST ambiguity and mixed-offset CSV round trips.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    issue_time = pd.Timestamp(issue_time)
    if issue_time.tzinfo is None:
        issue_time = issue_time.tz_localize(tz, ambiguous="infer", nonexistent="shift_forward")
    else:
        issue_time = issue_time.tz_convert(tz)

    w = weather_hourly.copy()
    w.index = coerce_datetime_index(w.index, tz)
    if cols is not None:
        keep = [c for c in cols if c in w.columns]
        w = w[keep]

    issue_utc = issue_time.tz_convert("UTC")
    target_utc = w.index.tz_convert("UTC")
    lead_hours = (target_utc - issue_utc) / pd.Timedelta(hours=1)

    out = w.copy()
    out = out.reset_index().rename(columns={out.index.name or "index": "target_time"})
    out["issue_time"] = issue_utc.isoformat()
    out["target_time"] = target_utc.astype(str)
    out["lead_hours"] = np.asarray(lead_hours, dtype=float)

    # Reorder columns for readability.
    base_cols = ["issue_time", "target_time", "lead_hours"]
    value_cols = [c for c in out.columns if c not in base_cols]
    out = out[base_cols + value_cols]

    if path.exists():
        old = pd.read_csv(path)
        combined = pd.concat([old, out], ignore_index=True)
    else:
        combined = out

    combined = combined.drop_duplicates(subset=["issue_time", "target_time"], keep="last")
    combined = combined.sort_values(["target_time", "issue_time"]).reset_index(drop=True)
    combined.to_csv(path, index=False)


def read_weather_forecast_log(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    return pd.read_csv(path)


def build_weather_pairs(
    weather_forecast_log: pd.DataFrame,
    realized_weather_hourly: pd.DataFrame,
    tz: str,
    variables: List[str],
) -> pd.DataFrame:
    """Join forecast weather history with realized (archive) weather to create training pairs.

    Returns a dataframe with columns:
      issue_time_utc, target_time_utc, lead_hours, hour_local,
      <var>, <var>_actual, err_<var>
    """
    if weather_forecast_log is None or len(weather_forecast_log) == 0:
        return pd.DataFrame()

    f = weather_forecast_log.copy()
    if "issue_time" not in f.columns or "target_time" not in f.columns:
        return pd.DataFrame()

    f["issue_time_utc"] = pd.to_datetime(f["issue_time"], utc=True, errors="coerce")
    f["target_time_utc"] = pd.to_datetime(f["target_time"], utc=True, errors="coerce")
    if "lead_hours" in f.columns:
        f["lead_hours"] = pd.to_numeric(f["lead_hours"], errors="coerce")
    else:
        f["lead_hours"] = (f["target_time_utc"] - f["issue_time_utc"]) / pd.Timedelta(hours=1)

    # Keep only valid rows
    f = f.dropna(subset=["issue_time_utc", "target_time_utc", "lead_hours"]).copy()

    # Realized weather to UTC index
    r = realized_weather_hourly.copy()
    r.index = coerce_datetime_index(r.index, tz)
    if getattr(r.index, "hasnans", False):
        r = r.loc[~r.index.isna()].copy()
    if getattr(r.index, "has_duplicates", False):
        r = r.groupby(level=0).mean().sort_index()
    r_utc = r.copy()
    r_utc.index = r_utc.index.tz_convert("UTC")

    # Limit to variables present in both
    vars_use = [v for v in variables if v in r_utc.columns and v in f.columns]
    if len(vars_use) == 0:
        return pd.DataFrame()

    r_utc = r_utc[vars_use].rename(columns={v: f"{v}_actual" for v in vars_use})
    f2 = f.set_index("target_time_utc")
    joined = f2.join(r_utc, how="inner")
    if len(joined) == 0:
        return pd.DataFrame()

    # Hour of day in local timezone
    local_times = joined.index.tz_convert(tz)
    joined["hour_local"] = local_times.hour.astype(int)

    # Compute errors
    for v in vars_use:
        joined[f"err_{v}"] = joined[f"{v}_actual"].astype(float) - joined[v].astype(float)

    out = joined.reset_index().rename(columns={"target_time_utc": "target_time_utc"})
    keep_cols = [
        "issue_time_utc",
        "target_time_utc",
        "lead_hours",
        "hour_local",
    ]
    for v in vars_use:
        keep_cols.extend([v, f"{v}_actual", f"err_{v}"])
    return out[keep_cols].copy()


@dataclass
class WeatherBiasCorrector:
    """Low-variance bias correction for Open-Meteo forecasts.

    We estimate a bias surface per variable as a function of:
      * lead-time bucket (e.g., 0–24h, 24–48h, ...)
      * hour-of-day (local)

    Corrected = forecast + bias
    """

    tz: str
    variables: List[str]
    lead_bucket_hours: int
    max_lead_hours: int
    bias: Dict[str, np.ndarray]          # (n_bins, 24)
    counts: Dict[str, np.ndarray]        # (n_bins, 24)
    method: str = "median"               # robust default

    @property
    def n_bins(self) -> int:
        return int(np.ceil(self.max_lead_hours / float(self.lead_bucket_hours)))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "tz": self.tz,
            "variables": self.variables,
            "lead_bucket_hours": int(self.lead_bucket_hours),
            "max_lead_hours": int(self.max_lead_hours),
            "method": self.method,
            "bias": {k: v.tolist() for k, v in self.bias.items()},
            "counts": {k: v.tolist() for k, v in self.counts.items()},
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "WeatherBiasCorrector":
        payload = json.loads(path.read_text(encoding="utf-8"))
        bias = {k: np.asarray(v, dtype=float) for k, v in payload["bias"].items()}
        counts = {k: np.asarray(v, dtype=int) for k, v in payload.get("counts", {}).items()}
        return cls(
            tz=payload["tz"],
            variables=list(payload["variables"]),
            lead_bucket_hours=int(payload["lead_bucket_hours"]),
            max_lead_hours=int(payload["max_lead_hours"]),
            bias=bias,
            counts=counts,
            method=str(payload.get("method", "median")),
        )

    @classmethod
    def fit(
        cls,
        pairs: pd.DataFrame,
        tz: str,
        variables: List[str],
        lead_bucket_hours: int = 24,
        max_lead_hours: int = 360,
        min_samples_per_cell: int = 8,
        method: str = "median",
        previous: Optional["WeatherBiasCorrector"] = None,
        blend_alpha: float = 0.35,
    ) -> "WeatherBiasCorrector":
        """Fit (or update) a bias corrector from forecast/actual pairs.

        The blend mechanism is intentionally conservative to avoid overfitting to a single bad week.
        """
        n_bins = int(np.ceil(max_lead_hours / float(lead_bucket_hours)))
        bias: Dict[str, np.ndarray] = {}
        counts: Dict[str, np.ndarray] = {}

        if pairs is None or len(pairs) == 0:
            # If no new data, fall back to previous or a zero-bias model.
            if previous is not None:
                return previous
            for v in variables:
                bias[v] = np.zeros((n_bins, 24), dtype=float)
                counts[v] = np.zeros((n_bins, 24), dtype=int)
            return cls(
                tz=tz,
                variables=list(variables),
                lead_bucket_hours=lead_bucket_hours,
                max_lead_hours=max_lead_hours,
                bias=bias,
                counts=counts,
                method=method,
            )

        p = pairs.copy()
        # Keep sane lead-times only
        p["lead_hours"] = pd.to_numeric(p["lead_hours"], errors="coerce")
        p = p.dropna(subset=["lead_hours", "hour_local"]).copy()
        p = p[(p["lead_hours"] >= 0.0) & (p["lead_hours"] <= max_lead_hours + lead_bucket_hours)].copy()
        if len(p) == 0:
            if previous is not None:
                return previous
            for v in variables:
                bias[v] = np.zeros((n_bins, 24), dtype=float)
                counts[v] = np.zeros((n_bins, 24), dtype=int)
            return cls(
                tz=tz,
                variables=list(variables),
                lead_bucket_hours=lead_bucket_hours,
                max_lead_hours=max_lead_hours,
                bias=bias,
                counts=counts,
                method=method,
            )

        lead_bin = np.floor(p["lead_hours"].to_numpy(dtype=float) / float(lead_bucket_hours)).astype(int)
        lead_bin = np.clip(lead_bin, 0, n_bins - 1)
        hour = np.clip(p["hour_local"].to_numpy(dtype=int), 0, 23)
        p = p.assign(_lead_bin=lead_bin, _hour=hour)

        for v in variables:
            err_col = f"err_{v}"
            if err_col not in p.columns:
                continue

            b = np.zeros((n_bins, 24), dtype=float)
            c = np.zeros((n_bins, 24), dtype=int)

            # Compute robust bias per cell
            for i in range(n_bins):
                for h in range(24):
                    cell = p[(p["_lead_bin"] == i) & (p["_hour"] == h)][err_col].dropna()
                    n = int(len(cell))
                    c[i, h] = n
                    if n < min_samples_per_cell:
                        b[i, h] = np.nan
                        continue
                    if method == "mean":
                        b[i, h] = float(cell.mean())
                    else:
                        b[i, h] = float(cell.median())

            # Fill missing cells with 0 or previous bias
            if previous is not None and v in previous.bias:
                prev_b = previous.bias[v]
                if prev_b.shape == b.shape:
                    b = np.where(np.isnan(b), prev_b, b)
            else:
                b = np.nan_to_num(b, nan=0.0)

            # Blend with previous for stability
            if previous is not None and v in previous.bias and previous.bias[v].shape == b.shape:
                b = blend_alpha * b + (1.0 - blend_alpha) * previous.bias[v]

            bias[v] = b
            counts[v] = c

        # Ensure all variables have arrays
        for v in variables:
            if v not in bias:
                if previous is not None and v in previous.bias:
                    bias[v] = previous.bias[v]
                    counts[v] = previous.counts.get(v, np.zeros((n_bins, 24), dtype=int))
                else:
                    bias[v] = np.zeros((n_bins, 24), dtype=float)
                    counts[v] = np.zeros((n_bins, 24), dtype=int)

        return cls(
            tz=tz,
            variables=list(variables),
            lead_bucket_hours=lead_bucket_hours,
            max_lead_hours=max_lead_hours,
            bias=bias,
            counts=counts,
            method=method,
        )

    def apply(self, weather_forecast_hourly: pd.DataFrame, issue_time: pd.Timestamp) -> pd.DataFrame:
        """Apply correction to a forecast weather dataframe."""
        df = weather_forecast_hourly.copy()
        df.index = coerce_datetime_index(df.index, self.tz)

        issue_time = pd.Timestamp(issue_time)
        if issue_time.tzinfo is None:
            issue_time = issue_time.tz_localize(self.tz, ambiguous="infer", nonexistent="shift_forward")
        else:
            issue_time = issue_time.tz_convert(self.tz)

        # Work in UTC for lead time stability
        issue_utc = issue_time.tz_convert("UTC")
        target_utc = df.index.tz_convert("UTC")
        lead_hours = (target_utc - issue_utc) / pd.Timedelta(hours=1)
        lead_bin = np.floor(np.asarray(lead_hours, dtype=float) / float(self.lead_bucket_hours)).astype(int)
        lead_bin = np.clip(lead_bin, 0, self.n_bins - 1)
        hour_local = df.index.hour.to_numpy(dtype=int)

        for v in self.variables:
            if v not in df.columns or v not in self.bias:
                continue
            b = self.bias[v]
            adj = b[lead_bin, hour_local]
            df[v] = df[v].astype(float) + adj
            if v in IRRADIANCE_COLS:
                df[v] = df[v].clip(lower=0.0)

        return df
