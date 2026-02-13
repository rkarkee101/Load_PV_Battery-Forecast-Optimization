from __future__ import annotations

from pathlib import Path
from typing import Optional
import pandas as pd

def _date_str_from_ts(ts: pd.Timestamp, tz: str) -> str:
    ts = pd.Timestamp(ts)
    if ts.tzinfo is None:
        try:
            ts = ts.tz_localize(tz, ambiguous="infer", nonexistent="shift_forward")
        except ValueError:
            # For a single instant, pandas may not be able to infer the DST fold.
            ts = ts.tz_localize(tz, ambiguous=False, nonexistent="shift_forward")
    else:
        ts = ts.tz_convert(tz)
    return ts.floor("D").strftime("%Y-%m-%d")

def append_daily_forecast_log(
    path: Path,
    issue_time: pd.Timestamp,
    daily_quantiles: pd.DataFrame,
    tz: str,
) -> None:
    """Append a daily quantile forecast to a persistent log.

    Design choice: store `issue_date` and `target_date` as **local dates** (YYYY-MM-DD) to avoid timezone
    boundary bugs when flooring.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    issue_time = pd.Timestamp(issue_time)
    issue_date = _date_str_from_ts(issue_time, tz)

    df = daily_quantiles.copy()
    df = df.reset_index().rename(columns={df.index.name or "index": "target_date"})
    df["target_date"] = pd.to_datetime(df["target_date"])
    # Convert target_date to local date string
    def _to_date_str(x):
        x = pd.Timestamp(x)
        return _date_str_from_ts(x, tz)

    df["target_date"] = df["target_date"].map(_to_date_str)
    df["issue_time"] = issue_time.isoformat()
    df["issue_date"] = issue_date

    # horizon_days
    td = pd.to_datetime(df["target_date"])
    idt = pd.to_datetime(df["issue_date"])
    df["horizon_days"] = (td - idt).dt.days.astype(int)

    qcols = [c for c in df.columns if c.startswith("q")]
    out = df[["issue_time", "issue_date", "target_date", "horizon_days"] + qcols].copy()

    if path.exists():
        old = pd.read_csv(path)
        combined = pd.concat([old, out], ignore_index=True)
    else:
        combined = out

    # Deduplicate by (issue_time, target_date)
    combined = combined.drop_duplicates(subset=["issue_time", "target_date"], keep="last")
    combined = combined.sort_values(["target_date", "issue_time"]).reset_index(drop=True)
    combined.to_csv(path, index=False)

def read_forecast_log(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    df = pd.read_csv(path)
    return df
