from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

@dataclass(frozen=True)
class SyntheticConfig:
    tz: str = "UTC"
    seed: int = 123
    temp_base_c: float = 15.0
    temp_season_amp_c: float = 10.0
    temp_daily_amp_c: float = 4.0
    humidity_base: float = 60.0
    pressure_base_hpa: float = 1013.0

def _to_tz(ts_like: object, tz: str) -> pd.Timestamp:
    """Coerce a timestamp-like input to an IANA timezone.

    Why this exists:
      * In several places we pass `str(pd.Timestamp(..., tz=...))` which renders with a
        fixed UTC offset (e.g., `+01:00`).
      * Passing such strings into `pd.date_range(..., tz="Europe/Paris")` makes pandas
        infer a *fixed-offset* tz from the endpoints that does not equal the IANA tz,
        causing: `AssertionError: Inferred time zone not equal to passed time zone`.

    This helper parses the endpoint and ensures both endpoints are converted to the
    same IANA timezone before building the range.
    """
    ts = pd.Timestamp(ts_like)
    if ts.tz is None:
        try:
            return ts.tz_localize(tz, ambiguous="infer", nonexistent="shift_forward")
        except ValueError:
            # For single timestamps pandas may not be able to infer DST fold.
            return ts.tz_localize(tz, ambiguous=False, nonexistent="shift_forward")
    return ts.tz_convert(tz)


def generate_synthetic_weather(start: str, end: str, cfg: SyntheticConfig) -> pd.DataFrame:
    """Generate hourly synthetic weather with plausible seasonality and diurnal patterns."""
    rng = np.random.default_rng(cfg.seed)
    # Pandas >=2.2 is stricter about offset aliases; use "h" for hourly.
    start_ts = _to_tz(start, cfg.tz)
    end_ts = _to_tz(end, cfg.tz)
    idx = pd.date_range(start_ts, end_ts, freq="h")

    doy = idx.dayofyear.to_numpy()
    hod = idx.hour.to_numpy()
    season = np.sin(2*np.pi*(doy/365.25))
    daily = np.sin(2*np.pi*(hod/24.0 - 0.25))

    temp = cfg.temp_base_c + cfg.temp_season_amp_c*season + cfg.temp_daily_amp_c*daily + rng.normal(0, 1.0, size=len(idx))
    rh = np.clip(cfg.humidity_base + 15*np.cos(2*np.pi*(hod/24.0)) + rng.normal(0, 5.0, size=len(idx)), 20, 100)
    pres = cfg.pressure_base_hpa + 5*np.cos(2*np.pi*(doy/365.25)) + rng.normal(0, 1.5, size=len(idx))

    solar_elev = np.clip(np.sin(np.pi*(hod-6)/12.0), 0, 1)
    cloud = np.clip(rng.normal(0.7, 0.2, size=len(idx)), 0.05, 1.0)
    ghi = 800 * solar_elev * (0.6 + 0.4*(season+1)/2) * cloud
    dni = 900 * solar_elev * cloud
    dhi = np.clip(ghi - 0.6*dni, 0, None)

    wind = np.clip(rng.normal(10, 3, size=len(idx)), 0, None)  # km/h

    df = pd.DataFrame(
        {
            "temperature_2m": temp,
            "relative_humidity_2m": rh,
            "surface_pressure": pres,
            "shortwave_radiation": ghi,
            "direct_normal_irradiance": dni,
            "diffuse_radiation": dhi,
            "wind_speed_10m": wind,
        },
        index=idx,
    )
    df.index.name = "time"
    return df

def generate_synthetic_load(weather_hourly: pd.DataFrame, seed: int = 123) -> pd.Series:
    """Generate hourly load (kWh per hour) as a function of temperature + time-of-week."""
    rng = np.random.default_rng(seed)
    idx = weather_hourly.index
    temp = weather_hourly["temperature_2m"].to_numpy()

    hdd = np.clip(18 - temp, 0, None)
    cdd = np.clip(temp - 22, 0, None)

    hod = idx.hour.to_numpy()
    dow = idx.dayofweek.to_numpy()

    diurnal = 0.6 + 0.3*np.sin(2*np.pi*(hod/24.0 - 0.2)) + 0.15*np.sin(4*np.pi*(hod/24.0))
    weekend = (dow >= 5).astype(float)
    weekend_factor = 1.0 + 0.10*weekend

    base_kw = 1.2 * diurnal * weekend_factor
    temp_kw = 0.25*hdd + 0.18*cdd
    noise = rng.normal(0, 0.15, size=len(idx))

    load_kw = np.clip(base_kw + temp_kw + noise, 0.1, None)
    return pd.Series(load_kw, index=idx, name="load_kwh")
