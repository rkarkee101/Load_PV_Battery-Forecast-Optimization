from __future__ import annotations

from pathlib import Path
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd


def _format_time_axis(ax) -> None:
    """Make datetime x-axes readable (avoid overlapping tick labels)."""
    locator = mdates.AutoDateLocator(minticks=4, maxticks=10)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    # Rotate and align labels for readability.
    ax.figure.autofmt_xdate(rotation=30, ha="right")


def save_training_curve(hist: dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(hist.get("train", []), label="train")
    ax.plot(hist.get("val", []), label="val")
    ax.set_xlabel("epoch")
    ax.set_ylabel("pinball loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_forecast_quantiles(dates: pd.DatetimeIndex, q: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4))
    cols = sorted(q.columns, key=lambda s: float(s[1:]))
    if "q0.5" in q.columns:
        ax.plot(dates, q["q0.5"], label="median")
    if len(cols) >= 2:
        ax.fill_between(dates, q[cols[0]], q[cols[-1]], alpha=0.2, label=f"{cols[0]}–{cols[-1]}")
    ax.set_xlabel("date")
    ax.set_ylabel("daily kWh")
    ax.legend()
    _format_time_axis(ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_pv_load_series(load_kw: pd.Series, pv_kw: pd.Series, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(load_kw.index, load_kw.values, label="load_kw")
    ax.plot(pv_kw.index, pv_kw.values, label="pv_kw")
    ax.set_xlabel("time")
    ax.set_ylabel("kW")
    ax.legend()
    _format_time_axis(ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_battery_schedule(schedule: pd.DataFrame, out_path_stub: Path) -> None:
    """Save 3 simple plots: SOC, charge/discharge, net grid."""
    out_path_stub.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(schedule.index, schedule["soc_kwh"].values, label="soc_kwh")
    ax.set_xlabel("time")
    ax.set_ylabel("kWh")
    ax.legend()
    _format_time_axis(ax)
    fig.tight_layout()
    fig.savefig(out_path_stub.with_name(out_path_stub.stem + "_soc.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(schedule.index, schedule["charge_kw"].values, label="charge_kw")
    ax.plot(schedule.index, schedule["discharge_kw"].values, label="discharge_kw")
    ax.set_xlabel("time")
    ax.set_ylabel("kW")
    ax.legend()
    _format_time_axis(ax)
    fig.tight_layout()
    fig.savefig(out_path_stub.with_name(out_path_stub.stem + "_power.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(schedule.index, schedule["net_grid_kw"].values, label="net_grid_kw")
    ax.set_xlabel("time")
    ax.set_ylabel("kW")
    ax.legend()
    _format_time_axis(ax)
    fig.tight_layout()
    fig.savefig(out_path_stub.with_name(out_path_stub.stem + "_netgrid.png"), dpi=150)
    plt.close(fig)
