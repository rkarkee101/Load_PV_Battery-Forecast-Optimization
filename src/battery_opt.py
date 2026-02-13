from __future__ import annotations

import warnings

import cvxpy as cp
import numpy as np
import pandas as pd

from .utils import BatteryParams


def optimize_battery_schedule(
    load_kw: pd.Series,
    pv_kw: pd.Series,
    price_buy: pd.Series,
    price_sell: pd.Series,
    batt: BatteryParams,
    solver: str | None = None,
) -> pd.DataFrame:
    """Linear battery scheduling optimization (LP) solved with CVXPY.

    This function is CPU-friendly and works on Windows.
    If `solver` is not installed, we automatically fall back to an available solver.
    """
    idx = load_kw.index
    pv_kw = pv_kw.reindex(idx).fillna(0.0)
    price_buy = price_buy.reindex(idx).ffill().fillna(0.25)
    price_sell = price_sell.reindex(idx).ffill().fillna(0.05)

    T = len(idx)
    dt = 1.0  # hours

    charge = cp.Variable(T, nonneg=True)
    discharge = cp.Variable(T, nonneg=True)
    soc = cp.Variable(T + 1)
    imp = cp.Variable(T, nonneg=True)
    exp = cp.Variable(T, nonneg=True)

    constraints = [
        charge <= batt.p_charge_max_kw,
        discharge <= batt.p_discharge_max_kw,
        soc[0] == batt.soc0_kwh,
        soc >= batt.soc_min_kwh,
        soc <= batt.soc_max_kwh,
    ]

    for t in range(T):
        constraints += [
            soc[t + 1]
            == soc[t]
            + batt.eta_charge * charge[t] * dt
            - (discharge[t] / batt.eta_discharge) * dt,
            load_kw.iloc[t] == pv_kw.iloc[t] + discharge[t] - charge[t] + imp[t] - exp[t],
        ]

    demand_charge = 0.0
    if batt.demand_charge_per_kw and batt.demand_charge_per_kw > 0:
        peak = cp.Variable(nonneg=True)
        constraints += [imp <= peak]
        demand_charge = batt.demand_charge_per_kw * peak

    energy_cost = cp.sum(
        cp.multiply(price_buy.to_numpy(), imp) * dt
        - cp.multiply(price_sell.to_numpy(), exp) * dt
    )
    throughput = cp.sum((charge + discharge) * dt)
    degr = batt.degradation_cost_per_kwh * throughput

    prob = cp.Problem(cp.Minimize(energy_cost + degr + demand_charge), constraints)

    installed = set(cp.installed_solvers())
    candidates: list[str] = []
    if solver is not None:
        candidates.append(str(solver))
    # Prefer fast LP/QP solvers; fall back to any installed solver.
    candidates += ["ECOS", "OSQP", "CLARABEL", "SCS", "SCIPY", "GLPK", "CBC"]

    tried: list[str] = []
    last_err: Exception | None = None
    used_solver: str | None = None

    for s in candidates:
        if s not in installed:
            continue
        try:
            prob.solve(solver=s, verbose=False)
            used_solver = s
            break
        except cp.error.SolverError as e:
            tried.append(s)
            last_err = e
            continue

    if used_solver is None:
        raise cp.error.SolverError(
            f"No suitable CVXPY solver installed. Installed={sorted(installed)}. "
            f"Tried={tried}. Last error={last_err}.\n"
            "On Windows/conda, a reliable option is: conda install -c conda-forge ecos"
        )

    if solver is not None and used_solver != solver:
        warnings.warn(
            f"Requested solver {solver!r} not available; used {used_solver!r} instead.",
            RuntimeWarning,
        )

    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"Optimization failed: status={prob.status}")

    df = pd.DataFrame(
        {
            "load_kw": load_kw.values,
            "pv_kw": pv_kw.values,
            "charge_kw": np.maximum(charge.value, 0),
            "discharge_kw": np.maximum(discharge.value, 0),
            "grid_import_kw": np.maximum(imp.value, 0),
            "grid_export_kw": np.maximum(exp.value, 0),
            "soc_kwh": soc.value[:-1],
            "soc_kwh_next": soc.value[1:],
            "price_buy": price_buy.values,
            "price_sell": price_sell.values,
        },
        index=idx,
    )
    df["net_grid_kw"] = df["grid_import_kw"] - df["grid_export_kw"]
    df["objective_energy_cost"] = (
        df["price_buy"] * df["grid_import_kw"]
        - df["price_sell"] * df["grid_export_kw"]
    ) * dt
    df["objective_degradation_cost"] = batt.degradation_cost_per_kwh * (
        df["charge_kw"] + df["discharge_kw"]
    ) * dt
    return df
