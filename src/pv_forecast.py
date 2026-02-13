from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
import pvlib

@dataclass(frozen=True)
class PVParams:
    pv_capacity_kwdc: float = 5.0
    inverter_capacity_kwac: float = 5.0
    tilt_deg: float = 30.0
    azimuth_deg: float = 0.0   # Open-Meteo: 0=south, -90=east, 90=west
    albedo: float = 0.2
    gamma_pdc: float = -0.003
    losses: float = 0.14

def pv_power_from_openmeteo(weather_hourly: pd.DataFrame, lat: float, lon: float, pv: PVParams) -> pd.Series:
    """Compute PV AC power (kW) from Open-Meteo irradiance + weather using pvlib + PVWatts."""
    df = weather_hourly.sort_index().copy()
    idx = df.index

    ghi = np.clip(df["shortwave_radiation"].to_numpy(dtype=float), 0, None)
    dni = np.clip(df["direct_normal_irradiance"].to_numpy(dtype=float), 0, None)
    dhi = np.clip(df["diffuse_radiation"].to_numpy(dtype=float), 0, None)

    temp_air = df.get("temperature_2m", pd.Series(20.0, index=idx)).to_numpy(dtype=float)
    wind_kmh = df.get("wind_speed_10m", pd.Series(0.0, index=idx)).to_numpy(dtype=float)
    wind_ms = wind_kmh / 3.6

    solpos = pvlib.solarposition.get_solarposition(idx, lat, lon)

    poa = pvlib.irradiance.get_total_irradiance(
        surface_tilt=pv.tilt_deg,
        surface_azimuth=180 + pv.azimuth_deg,  # pvlib uses 180=south
        dni=dni,
        ghi=ghi,
        dhi=dhi,
        solar_zenith=solpos["apparent_zenith"],
        solar_azimuth=solpos["azimuth"],
        albedo=pv.albedo,
        model="isotropic",
    )
    poa_global = np.clip(poa["poa_global"].to_numpy(dtype=float), 0, None)

    t_cell = pvlib.temperature.faiman(poa_global, temp_air, wind_ms)

    pdc0 = pv.pv_capacity_kwdc * 1000.0
    pac0 = pv.inverter_capacity_kwac * 1000.0

    pdc = pvlib.pvsystem.pvwatts_dc(poa_global, t_cell, pdc0=pdc0, gamma_pdc=pv.gamma_pdc)
    pdc = pdc * (1.0 - pv.losses)
    pac = pvlib.inverter.pvwatts(pdc, pdc0=pac0)

    return pd.Series(pac / 1000.0, index=idx, name="pv_kw")
