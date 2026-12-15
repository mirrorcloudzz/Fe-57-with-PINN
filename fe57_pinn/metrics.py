"""Evaluation metrics for PETRA 2026-04 electron-TOF curves and continuous depth-profile inversion."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from .constants import (
    PETRA_LOC_TAU,
    PETRA_SW11,
    PETRA_T_PTS,
    PETRA_TAU25,
    PETRA_Y_NORM,
)


def fit_exp_tau(t_ns: np.ndarray, y: np.ndarray) -> float:
    """Single-exponential decay constant tau (ns) from log-linear OLS fit."""
    t_arr = np.asarray(t_ns, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(t_arr) & np.isfinite(y_arr) & (y_arr > 0.0)
    if int(np.count_nonzero(mask)) < 2:
        return float("nan")
    x = t_arr[mask]
    ly = np.log(y_arr[mask])
    xm = float(np.mean(x))
    ym = float(np.mean(ly))
    denom = float(np.sum((x - xm) ** 2))
    if denom <= 0.0:
        return float("nan")
    slope = float(np.sum((x - xm) * (ly - ym)) / denom)
    return float("inf") if slope >= 0.0 else float(-1.0 / slope)


def eval_petra_metrics(t_ns: np.ndarray, y: np.ndarray, t0_shift: float = 0.0) -> Optional[Dict[str, object]]:
    """Evaluate a simulated TOF curve y(t_ns) on PETRA 2026-04's exact sampling protocol:
      - tau_25-150 over 125 uniform bins in [25.0608, 149.1848] ns
      - 11 ns sliding-window mean <tau_11> and rising-window count
      - 6-point local bin slopes & normalized count RMS
    """
    t_nuc_pts = PETRA_T_PTS - t0_shift
    if np.any(t_nuc_pts < t_ns[0] + 0.1) or np.any(t_nuc_pts > t_ns[-1] - 0.1):
        return None
    vals = np.interp(t_nuc_pts, t_ns, y)
    if np.any(vals <= 0.0):
        return None

    y_norm = vals / vals[0]
    loc_bins = (PETRA_T_PTS[1:] - PETRA_T_PTS[:-1]) / np.log(vals[:-1] / vals[1:])

    t_grid = np.linspace(25.0608, 149.1848, 125)
    y_grid = np.interp(t_grid - t0_shift, t_ns, y)
    tau25 = fit_exp_tau(t_grid, y_grid)

    sw11_t, sw11_v = [], []
    for tc in t_grid:
        if tc - 5.5 < t_grid[0] or tc + 5.5 > t_grid[-1]:
            continue
        m = (t_grid >= tc - 5.5) & (t_grid <= tc + 5.5)
        sw11_t.append(tc)
        sw11_v.append(fit_exp_tau(t_grid[m], y_grid[m]))
    sw11_t_arr = np.asarray(sw11_t, dtype=np.float64)
    sw11_v_arr = np.asarray(sw11_v, dtype=np.float64)
    fin = np.isfinite(sw11_v_arr)
    sw11_mean = float(np.mean(sw11_v_arr[fin])) if np.any(fin) else float("nan")
    n_rise = int(np.sum(~fin))

    rms_loc = float(np.sqrt(np.mean((loc_bins - PETRA_LOC_TAU) ** 2)))
    rms_cnt = float(np.sqrt(np.mean(((y_norm[1:] - PETRA_Y_NORM[1:]) / PETRA_Y_NORM[1:]) ** 2)) * 100.0)

    return {
        "t0_ns": float(t0_shift),
        "tau25_150_ns": float(tau25),
        "tau25_err_vs_petra_ns": float(tau25 - PETRA_TAU25),
        "sw11_mean_ns": sw11_mean,
        "sw11_err_vs_petra_ns": float(sw11_mean - PETRA_SW11) if np.isfinite(sw11_mean) else float("nan"),
        "n_rising": n_rise,
        "loc_bins_ns": loc_bins.tolist(),
        "y_norm": y_norm.tolist(),
        "rms_loc_ns": rms_loc,
        "rms_counts_pct": rms_cnt,
        "t_grid": t_grid,
        "y_grid": y_grid,
        "sw11_t": sw11_t_arr,
        "sw11_v": sw11_v_arr,
    }


def profile_reconstruction_metrics(
    z_nm: np.ndarray,
    true_vals: np.ndarray,
    pred_vals: np.ndarray,
    weight_lambda_nm: Optional[float] = None,
) -> Dict[str, float]:
    """Compute unweighted and optionally escape-depth-weighted RMSE/MAE/rel-L2 errors."""
    true_a = np.asarray(true_vals, dtype=np.float64)
    pred_a = np.asarray(pred_vals, dtype=np.float64)
    diff = pred_a - true_a
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))
    denom = float(np.sqrt(np.mean(true_a ** 2))) + 1e-12
    rel_l2 = rmse / denom
    out = {"rmse": rmse, "mae": mae, "rel_l2": rel_l2}
    if weight_lambda_nm is not None and weight_lambda_nm > 0:
        w = np.exp(-np.asarray(z_nm, dtype=np.float64) / weight_lambda_nm)
        w /= np.sum(w)
        out["weighted_rmse"] = float(np.sqrt(np.sum(w * (diff ** 2))))
        out["weighted_mae"] = float(np.sum(w * np.abs(diff)))
    return out
