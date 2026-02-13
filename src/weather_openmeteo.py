from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional
import json
import warnings
import pandas as pd
import requests

from .utils import ensure_dir, sha1_of_dict, date_chunks

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

@dataclass(frozen=True)
class OpenMeteoRequest:
    url: str
    params: Dict[str, object]

def _fetch_json(req: OpenMeteoRequest) -> dict:
    r = requests.get(req.url, params=req.params, timeout=60)
    r.raise_for_status()
    return r.json()

def _hourly_to_df(payload: dict) -> pd.DataFrame:
    if "hourly" not in payload:
        raise ValueError(f"Unexpected Open-Meteo payload keys: {list(payload.keys())}")
    h = payload["hourly"]
    # Open-Meteo may return ISO timestamps with fixed UTC offsets (e.g. +01:00 / +02:00).
    # When a request spans a DST boundary, offsets can be mixed, and pandas will raise
    # "Mixed timezones detected" unless we parse via utc=True.
    try:
        times = pd.to_datetime(h["time"])
    except ValueError as e:
        if "Mixed timezones" in str(e):
            times = pd.to_datetime(h["time"], utc=True)
        else:
            raise
    df = pd.DataFrame({k: v for k, v in h.items() if k != "time"}, index=times)
    df.index.name = "time"
    return df


def _normalize_model(model: Optional[str]) -> Optional[str]:
    """Normalize model names to the Open-Meteo `models=` query parameter.

    Open-Meteo's historical/forecast APIs accept model identifiers like:
      * best_match
      * era5
      * era5_land
      * era5_seamless

    Users often copy the *display* names from the docs/UI (e.g. "ERA5", "ERA5-Land"),
    which will 400 if passed verbatim.
    """
    if model is None:
        return None
    m = str(model).strip()
    if m == "":
        return None

    m = m.lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "best": "best_match",
        "bestmatch": "best_match",
        "best_match": "best_match",
        "era5land": "era5_land",
        "era5_land": "era5_land",
        "era5": "era5",
        "era5seamless": "era5_seamless",
        "era5_seamless": "era5_seamless",
    }
    return aliases.get(m, m)

def fetch_archive_hourly(
    lat: float,
    lon: float,
    start_date: str,
    end_date: str,
    hourly_vars: List[str],
    timezone: str = "auto",
    model: str = "ERA5",
    cache_dir: Optional[Path] = None,
    chunk_days: int = 180,
) -> pd.DataFrame:
    """Fetch historical hourly weather data using the Open-Meteo archive endpoint."""
    cache_dir = ensure_dir(cache_dir or Path("cache") / "openmeteo")
    parts = []
    model_param = _normalize_model(model)
    for s, e in date_chunks(start_date, end_date, chunk_days=chunk_days):
        base_params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": s,
            "end_date": e,
            "hourly": ",".join(hourly_vars),
            "timezone": timezone,
        }
        params = dict(base_params)
        if model_param is not None:
            params["models"] = model_param

        def _get_or_fetch(p: Dict[str, object]) -> dict:
            key = sha1_of_dict({"url": ARCHIVE_URL, "params": p})
            cache_path = cache_dir / f"archive_{key}.json"
            if cache_path.exists():
                return json.loads(cache_path.read_text(encoding="utf-8"))
            data = _fetch_json(OpenMeteoRequest(url=ARCHIVE_URL, params=p))
            cache_path.write_text(json.dumps(data), encoding="utf-8")
            return data

        try:
            data = _get_or_fetch(params)
        except requests.HTTPError as ex:
            # If Open-Meteo rejects the chosen model for the requested variables/range,
            # fall back to `best_match` for robustness.
            resp = getattr(ex, "response", None)
            if (
                resp is not None
                and resp.status_code == 400
                and params.get("models") not in (None, "best_match")
            ):
                warnings.warn(
                    f"Open-Meteo returned 400 for models={params.get('models')!r}. "
                    "Retrying with models='best_match'.",
                    RuntimeWarning,
                )
                params2 = dict(base_params)
                params2["models"] = "best_match"
                data = _get_or_fetch(params2)
            else:
                raise
        parts.append(_hourly_to_df(data))

    out = pd.concat(parts).sort_index()
    out = out[~out.index.duplicated(keep="first")]
    return out

def fetch_forecast_hourly(
    lat: float,
    lon: float,
    forecast_days: int,
    hourly_vars: List[str],
    timezone: str = "auto",
    cache_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """Fetch forecast hourly weather data using the Open-Meteo forecast endpoint."""
    cache_dir = ensure_dir(cache_dir or Path("cache") / "openmeteo")
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(hourly_vars),
        "forecast_days": int(forecast_days),
        "timezone": timezone,
    }
    key = sha1_of_dict({"url": FORECAST_URL, "params": params})
    cache_path = cache_dir / f"forecast_{key}.json"
    if cache_path.exists():
        data = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        data = _fetch_json(OpenMeteoRequest(url=FORECAST_URL, params=params))
        cache_path.write_text(json.dumps(data), encoding="utf-8")

    out = _hourly_to_df(data).sort_index()
    out = out[~out.index.duplicated(keep="first")]
    return out
