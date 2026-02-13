from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
import pandas as pd

from .utils import coerce_datetime_index

@dataclass(frozen=True)
class RetrainDecision:
    retrain: bool
    reason: str
    stats: dict

def match_latest_forecasts_for_targets(
    forecast_log: pd.DataFrame,
    target_dates: pd.DatetimeIndex,
    tz: str,
) -> pd.DataFrame:
    """For each target date, pick the most recent issued forecast that includes it.

    `forecast_log` stores dates as YYYY-MM-DD strings in local time.
    """
    df = forecast_log.copy()
    df["target_date"] = df["target_date"].astype(str)

    td = coerce_datetime_index(pd.DatetimeIndex(target_dates), tz)
    td_str = td.floor("D").strftime("%Y-%m-%d")

    df = df[df["target_date"].isin(set(td_str))]
    if df.empty:
        return df

    # issue_time is ISO string; lexical sort corresponds to time sort for ISO with offset/UTC
    df = df.sort_values(["target_date", "issue_time"])
    return df.groupby("target_date", as_index=False).tail(1).reset_index(drop=True)

def pinball(y: np.ndarray, qhat: np.ndarray, q: float) -> np.ndarray:
    err = y - qhat
    return np.maximum(q * err, (q - 1.0) * err)

def evaluate_daily_quantile_forecast(
    matched: pd.DataFrame,
    y_true: pd.Series,
    tz: str,
    quantiles: Tuple[float, ...] = (0.1, 0.5, 0.9),
    eps: float = 1e-6,
) -> pd.DataFrame:
    if matched is None or len(matched) == 0:
        return pd.DataFrame()

    y = y_true.copy()
    y.index = coerce_datetime_index(y.index, tz)
    y_str = y.index.floor("D").strftime("%Y-%m-%d")
    y_map = pd.Series(y.to_numpy(dtype=float), index=y_str)

    df = matched.copy()
    df = df.set_index("target_date").sort_index()
    df["y_true"] = y_map.reindex(df.index).astype(float)

    if "q0.5" in df.columns:
        df["err"] = df["y_true"] - df["q0.5"].astype(float)
        df["abs_err"] = df["err"].abs()
        df["ape"] = df["abs_err"] / np.maximum(df["y_true"].abs(), eps)
    else:
        df["err"] = np.nan
        df["abs_err"] = np.nan
        df["ape"] = np.nan

    if "q0.1" in df.columns and "q0.9" in df.columns:
        q10 = df["q0.1"].astype(float)
        q90 = df["q0.9"].astype(float)
        df["inside_80"] = (df["y_true"] >= q10) & (df["y_true"] <= q90)
        df["interval_width_80"] = (q90 - q10).astype(float)
        denom = np.maximum(df["q0.5"].astype(float).abs() if "q0.5" in df.columns else df["y_true"].abs(), eps)
        df["interval_width_ratio_80"] = df["interval_width_80"] / denom
    else:
        df["inside_80"] = np.nan
        df["interval_width_80"] = np.nan
        df["interval_width_ratio_80"] = np.nan

    pb = []
    for q in quantiles:
        col = f"q{q}"
        if col in df.columns:
            pb.append(pinball(df["y_true"].to_numpy(), df[col].astype(float).to_numpy(), q))
    if pb:
        df["pinball_mean"] = np.mean(np.stack(pb, axis=1), axis=1)
    else:
        df["pinball_mean"] = np.nan

    return df.reset_index()

def decide_retrain(
    metrics_df: pd.DataFrame,
    retrain_policy: str = "error_or_uncertainty",
    mape_threshold: float = 0.15,
    outside_interval_trigger: bool = True,
    width_ratio_threshold: float = 0.6,
) -> RetrainDecision:
    if metrics_df is None or len(metrics_df) == 0:
        return RetrainDecision(False, "no_metrics_available", {})

    mape = float(metrics_df["ape"].mean()) if "ape" in metrics_df.columns else float("nan")
    outside = None
    if "inside_80" in metrics_df.columns:
        outside = int((~metrics_df["inside_80"].fillna(True)).sum())
    width_ratio = float(metrics_df["interval_width_ratio_80"].mean()) if "interval_width_ratio_80" in metrics_df.columns else float("nan")

    stats = {
        "mean_mape": mape,
        "outside_80_count": outside,
        "mean_interval_width_ratio_80": width_ratio,
        "n_days": int(len(metrics_df)),
    }

    policy = retrain_policy.lower()
    if policy == "always":
        return RetrainDecision(True, "policy_always", stats)
    if policy == "never":
        return RetrainDecision(False, "policy_never", stats)

    triggers = []

    if outside_interval_trigger and outside is not None and outside > 0:
        triggers.append("actual_outside_80_interval")

    if policy in ("error", "error_or_uncertainty") and np.isfinite(mape) and mape > mape_threshold:
        triggers.append(f"mape_gt_{mape_threshold}")

    if policy in ("uncertainty", "error_or_uncertainty") and np.isfinite(width_ratio) and width_ratio > width_ratio_threshold:
        triggers.append(f"interval_width_ratio_gt_{width_ratio_threshold}")

    if policy == "outside_interval":
        retrain = (outside is not None and outside > 0)
    elif policy == "error":
        retrain = (np.isfinite(mape) and mape > mape_threshold) or (outside_interval_trigger and outside is not None and outside > 0)
    elif policy == "uncertainty":
        retrain = (np.isfinite(width_ratio) and width_ratio > width_ratio_threshold) or (outside_interval_trigger and outside is not None and outside > 0)
    else:
        retrain = len(triggers) > 0

    reason = "no_trigger" if not retrain else ";".join(triggers) if triggers else "triggered"
    return RetrainDecision(bool(retrain), reason, stats)
