from __future__ import annotations

from pathlib import Path
import zipfile
import pandas as pd
import requests
from tqdm import tqdm

UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/235/individual%2Bhousehold%2Belectric%2Bpower%2Bconsumption.zip"

def download_uci_zip(data_dir: Path) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / "uci_household_power.zip"
    if zip_path.exists() and zip_path.stat().st_size > 0:
        return zip_path

    resp = requests.get(UCI_ZIP_URL, stream=True, timeout=60)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))
    with open(zip_path, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc="Downloading UCI dataset") as pbar:
        for chunk in resp.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)
                pbar.update(len(chunk))
    return zip_path

def extract_household_txt(zip_path: Path, data_dir: Path) -> Path:
    txt_path = data_dir / "household_power_consumption.txt"
    if txt_path.exists() and txt_path.stat().st_size > 0:
        return txt_path
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.namelist()
        target = None
        for m in members:
            if m.endswith("household_power_consumption.txt"):
                target = m
                break
        if target is None:
            target = members[0]
        zf.extract(target, path=data_dir)
        extracted = data_dir / target
        extracted.rename(txt_path)
    return txt_path

def load_minute_power(txt_path: Path, tz: str = "Europe/Paris") -> pd.DataFrame:
    """Load the minute-level dataset and return a tz-aware dataframe indexed by timestamp."""
    df = pd.read_csv(
        txt_path,
        sep=";",
        low_memory=False,
        na_values=["?", ""],
        dtype={"Date": "string", "Time": "string"},
    )
    ts = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S", errors="coerce")
    df = df.drop(columns=["Date", "Time"])
    df.insert(0, "ts", ts)
    df = df.dropna(subset=["ts"]).set_index("ts").sort_index()

    try:
        df.index = df.index.tz_localize(tz, ambiguous="infer", nonexistent="shift_forward")
    except ValueError as e:
        # DST fall-back can produce "ambiguous" local times (e.g., 02:xx occurs twice).
        # If pandas cannot infer the fold, mark ambiguous instants as NaT and drop them.
        if "ambiguous" in str(e):
            localized = df.index.tz_localize(tz, ambiguous="NaT", nonexistent="shift_forward")
            mask = ~localized.isna()
            df = df.loc[mask].copy()
            df.index = localized[mask]
        else:
            raise

    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def minute_to_hourly_kwh(df_minute: pd.DataFrame) -> pd.Series:
    """Convert minute-level power (kW) to hourly energy (kWh)."""
    if "Global_active_power" not in df_minute.columns:
        raise ValueError("Expected column Global_active_power in UCI dataset.")
    p_kw = df_minute["Global_active_power"].copy()
    p_kw = p_kw.interpolate(limit=60, limit_direction="both").ffill().bfill()

    e_kwh_minute = p_kw / 60.0
    # Pandas >=2.2 is stricter about offset aliases; use "h" for hourly.
    hourly_kwh = e_kwh_minute.resample("h").sum()
    hourly_kwh.name = "load_kwh"
    return hourly_kwh

def hourly_to_daily_kwh_and_bill(hourly_kwh: pd.Series, tariff_per_kwh: float = 0.20) -> pd.DataFrame:
    daily_kwh = hourly_kwh.resample("D").sum()
    out = pd.DataFrame({"daily_kwh": daily_kwh})
    out["bill_usd"] = out["daily_kwh"] * float(tariff_per_kwh)
    return out
