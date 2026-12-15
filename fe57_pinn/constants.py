"""Verified fundamental Fe-57 M1 nuclear & iron X-ray optical constants,
exact I_e = 3/2 spin operators, and PETRA 2026-04 experimental reference loader.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from scipy.constants import c, electron_volt, hbar

# ---------------------------------------------------------------------------
# Fundamental Fe-57 & alpha-Fe X-ray constants (verified against Track A / PETRA)
# ---------------------------------------------------------------------------
TAU_NS: float = 141.0
ALPHA_IC: float = 8.6
BETA_IC: float = ALPHA_IC / (1.0 + ALPHA_IC)  # 0.8958333...
E0_EV: float = 14413.6
F_DW: float = 0.80
ETA_57: float = 0.95
N_FE_CM3: float = 8.30e22

# Wavevector & resonant nuclear absorption coefficient
K0_PER_UM: float = float((E0_EV * electron_volt / (hbar * c)) * 1e-6)  # 73044.2 um^-1
SIGMA0_UM2: float = float(2.0 * np.pi / (K0_PER_UM ** 2) * 2.0 / (1.0 + ALPHA_IC))
KAPPA_PER_UM: float = float(0.25 * (N_FE_CM3 * 1e-12) * ETA_57 * SIGMA0_UM2 * F_DW)  # 3.8690 um^-1

# Non-resonant electronic attenuation & dispersion (alpha-Fe at 14.4136 keV)
MU_X_PER_UM: float = 0.050
MU_PE_PER_UM: float = 0.048
BETA_E: float = float(MU_X_PER_UM / (2.0 * K0_PER_UM))  # 3.423e-7
R_E_UM: float = 2.8179403262e-9
DELTA_E: float = float(2.0 * np.pi * (26.0 * N_FE_CM3 * 1e-12) * R_E_UM / (K0_PER_UM ** 2))  # 7.161e-6
ALPHA_C_DEG: float = float(np.degrees(np.sqrt(2.0 * DELTA_E)))  # 0.2168 deg

# Bulk alpha-Fe (B_hf = 33.0 T) 6-line M1 hyperfine Doppler velocities & dimensionless detunings
B_HF_BULK_T: float = 33.0
VELOCITIES_BULK_MM_S: np.ndarray = np.array([-5.30, -3.08, -0.84, 0.84, 3.08, 5.30], dtype=np.float64)
DELTAS_BULK: np.ndarray = (
    E0_EV * electron_volt * (VELOCITIES_BULK_MM_S * 1e-3 / c) * (TAU_NS * 1e-9)
) / hbar
POLES_BULK: np.ndarray = 0.5 + 1j * DELTAS_BULK

# M1 transition selection rules & Clebsch-Gordan weights for the 6 Zeeman lines:
#   ell=0: m_g=-1/2 -> m_e=-3/2 (dq=-1, CG=1)
#   ell=1: m_g=-1/2 -> m_e=-1/2 (dq= 0, CG=sqrt(2/3))
#   ell=2: m_g=-1/2 -> m_e=+1/2 (dq=+1, CG=sqrt(1/3))
#   ell=3: m_g=+1/2 -> m_e=-1/2 (dq=-1, CG=sqrt(1/3))
#   ell=4: m_g=+1/2 -> m_e=+1/2 (dq= 0, CG=sqrt(2/3))
#   ell=5: m_g=+1/2 -> m_e=+3/2 (dq=+1, CG=1)
LINE_DQ: Tuple[int, ...] = (-1, 0, +1, -1, 0, +1)
LINE_CG: np.ndarray = np.array(
    [1.0, np.sqrt(2.0 / 3.0), np.sqrt(1.0 / 3.0), np.sqrt(1.0 / 3.0), np.sqrt(2.0 / 3.0), 1.0],
    dtype=np.float64,
)
W_ISO: np.ndarray = np.array([3.0, 2.0, 1.0, 1.0, 2.0, 3.0], dtype=np.float64) / 12.0

# Mapping from 6 transition indices to excited-state magnetic sublevels (0:+3/2, 1:+1/2, 2:-1/2, 3:-3/2)
MAP_GROUND_PLUS: Tuple[Tuple[int, int], ...] = ((5, 0), (4, 1), (3, 2))
MAP_GROUND_MINUS: Tuple[Tuple[int, int], ...] = ((2, 1), (1, 2), (0, 3))


def spin_3half_matrices() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return exact 4x4 spin-3/2 angular momentum operators (Jx, Jy, Jz)."""
    s3 = np.sqrt(3.0)
    jp = np.array(
        [
            [0.0, s3, 0.0, 0.0],
            [0.0, 0.0, 2.0, 0.0],
            [0.0, 0.0, 0.0, s3],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.complex128,
    )
    jm = jp.conj().T
    jx = 0.5 * (jp + jm)
    jy = -0.5j * (jp - jm)
    jz = np.diag([1.5, 0.5, -0.5, -1.5]).astype(np.complex128)
    return jx, jy, jz


JX, JY, JZ = spin_3half_matrices()


def cone_factor_q2(theta_acc_deg: float) -> float:
    """Exact analytical P_2 solid-angle attenuation factor for a circular acceptance cone
    of half-angle theta_acc: Q_2(theta_acc) = 0.5 * cos(theta_acc) * (1 + cos(theta_acc)).
    """
    c0 = float(np.cos(np.radians(theta_acc_deg)))
    return 0.5 * c0 * (1.0 + c0)


# ---------------------------------------------------------------------------
# PETRA 2026-04 Reference Data & Generic Data.txt Loader
# ---------------------------------------------------------------------------
PETRA_T_PTS: np.ndarray = np.array([25.0608, 50.0857, 80.1158, 100.1358, 125.1607, 149.1848], dtype=np.float64)
PETRA_Y_PTS: np.ndarray = np.array([1.2362e-5, 8.4093e-6, 6.1855e-6, 5.3978e-6, 4.0705e-6, 3.4290e-6], dtype=np.float64)
PETRA_Y_NORM: np.ndarray = PETRA_Y_PTS / PETRA_Y_PTS[0]
PETRA_LOC_TMID: np.ndarray = 0.5 * (PETRA_T_PTS[:-1] + PETRA_T_PTS[1:])
PETRA_LOC_TAU: np.ndarray = (PETRA_T_PTS[1:] - PETRA_T_PTS[:-1]) / np.log(PETRA_Y_PTS[:-1] / PETRA_Y_PTS[1:])
PETRA_TAU25: float = 96.07
PETRA_TAU25_ERR: float = 1.10
PETRA_SW11: float = 103.73
PETRA_SW11_ERR: float = 3.01


def load_petra_reference(json_path: str | Path | None = None) -> Dict[str, object]:
    """Load PETRA 2026-04 reference metadata from JSON (or built-in defaults)."""
    if json_path is not None and Path(json_path).is_file():
        return json.loads(Path(json_path).read_text(encoding="utf-8"))
    return {
        "tau_25_150_ns": PETRA_TAU25,
        "tau_25_150_err_ns": PETRA_TAU25_ERR,
        "sw11_mean_ns": PETRA_SW11,
        "sw11_err_ns": PETRA_SW11_ERR,
        "t_pts_ns": PETRA_T_PTS.tolist(),
        "y_pts": PETRA_Y_PTS.tolist(),
    }


def load_tof_text_data(
    path: str | Path,
    t_min_ns: float = 25.0,
    t_max_ns: float = 150.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load a 2-column (t_ns, rate) or 3-column (t_ns, rate, sigma) experimental TOF file
    such as PETRA's full 204-point Data.txt.

    Returns:
      t_ns, y_norm, sigma_norm (normalized so y_norm[0] == 1.0 within [t_min_ns, t_max_ns]).
    """
    rows = []
    for raw in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip().replace(",", " ")
        if not line or line.startswith("#") or line.startswith("%"):
            continue
        parts = line.split()
        try:
            vals = [float(x) for x in parts[:3]]
        except ValueError:
            continue
        if len(vals) >= 2:
            rows.append(vals)
    if not rows:
        raise ValueError(f"No numeric TOF data rows found in {path}")
    arr = np.asarray(rows, dtype=np.float64)
    t = arr[:, 0]
    y = arr[:, 1]
    sig = arr[:, 2] if arr.shape[1] >= 3 else np.maximum(0.02 * np.abs(y), 1e-12)
    mask = (t >= t_min_ns) & (t <= t_max_ns) & (y > 0.0)
    t, y, sig = t[mask], y[mask], sig[mask]
    order = np.argsort(t)
    t, y, sig = t[order], y[order], sig[order]
    y0 = float(y[0])
    return t, y / y0, sig / y0
