"""Independent high-precision NumPy/SciPy physical forward solvers.

Serves TWO critical roles (per PINN_Feasibility_Notes Section 5.3 Checklist):
  1. Synthetic ground-truth data generation for multi-view benchmarks.
  2. Independent blind verification of neural-network reconstructed profiles / solutions
     (completely decoupled from PyTorch autograd!).

Contains:
  - Track 1 (P0): Stratified continuous-depth 2x2 vector/Jones grazing-slab solver
    + exact I_e=3/2 coherent directional IC & vector dipole delayed PE readout.
  - Track 2 (1A/1B): 1D SVEA/RWA Maxwell-Bloch-Lindblad Method-of-Characteristics (RK4)
    reference solver (supporting both weak-field linear NFS and strong-XFEL nonlinear Rabi).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .constants import (
    B_HF_BULK_T,
    BETA_E,
    BETA_IC,
    DELTA_E,
    DELTAS_BULK,
    JX,
    JY,
    JZ,
    K0_PER_UM,
    KAPPA_PER_UM,
    LINE_CG,
    LINE_DQ,
    MAP_GROUND_MINUS,
    MAP_GROUND_PLUS,
    MU_PE_PER_UM,
    TAU_NS,
    W_ISO,
    cone_factor_q2,
)


# ---------------------------------------------------------------------------
# Smooth spherical local hyperfine frame & exact 2x2 complex matrix algebra
# ---------------------------------------------------------------------------
def spherical_basis_from_angles(theta_rad: np.ndarray, phi_rad: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth C^infty right-handed orthonormal frame (e1, e2, e3=m_hat) for arrays of angles.
    Shape of each returned array: (..., 3).
    """
    st, ct = np.sin(theta_rad), np.cos(theta_rad)
    sp, cp = np.sin(phi_rad), np.cos(phi_rad)
    e3 = np.stack([st * cp, st * sp, ct], axis=-1)
    e1 = np.stack([ct * cp, ct * sp, -st], axis=-1)
    e2 = np.stack([-sp, cp, np.zeros_like(sp)], axis=-1)
    return e1, e2, e3


def m_hat_to_angles(m_hat: Sequence[float]) -> Tuple[float, float]:
    """Convert unit vector m_hat = (mx, my, mz) to spherical angles (theta_rad, phi_rad)."""
    v = np.asarray(m_hat, dtype=np.float64)
    v = v / np.linalg.norm(v)
    theta = float(np.arccos(np.clip(v[2], -1.0, 1.0)))
    phi = float(np.arctan2(v[1], v[0]))
    return theta, phi


def build_depth_grid(z_max_nm: float = 120.0, nz: int = 32, power: float = 1.6) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a surface-refined depth grid covering [0, z_max_nm] in micrometers.
    Returns:
      z_edges_um: (nz + 1,) slice boundaries in um
      z_mid_um:   (nz,) slice midpoints in um
      dz_um:      (nz,) slice thicknesses in um
    """
    s = np.linspace(0.0, 1.0, nz + 1, dtype=np.float64)
    z_edges_um = (z_max_nm * 1e-3) * (s ** power)
    dz_um = np.diff(z_edges_um)
    z_mid_um = 0.5 * (z_edges_um[:-1] + z_edges_um[1:])
    return z_edges_um, z_mid_um, dz_um


def m1_jones_projectors_batch(
    k_hat: np.ndarray,
    e_sigma: np.ndarray,
    e_pi: np.ndarray,
    theta_m: np.ndarray,
    phi_m: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Build exact 2x2 M1 transition projectors P_mats (nz, 6, 2, 2) and excitation amplitudes
    C_exc (nz, 6, 2) for a stack of depth slices with magnetization angles (theta_m, phi_m).
    """
    b_s = np.cross(k_hat, e_sigma)  # (3,)
    b_p = np.cross(k_hat, e_pi)     # (3,)
    e1, e2, e3 = spherical_basis_from_angles(theta_m, phi_m)  # each (nz, 3)

    u_p = -(e1 + 1j * e2) / np.sqrt(2.0)
    u_0 = e3.astype(np.complex128)
    u_m = +(e1 - 1j * e2) / np.sqrt(2.0)
    u_map = {-1: u_m, 0: u_0, +1: u_p}

    nz = theta_m.shape[0]
    c_exc = np.zeros((nz, 6, 2), dtype=np.complex128)
    p_mats = np.zeros((nz, 6, 2, 2), dtype=np.complex128)
    s075 = np.sqrt(0.75)
    for ell, (dq, cg) in enumerate(zip(LINE_DQ, LINE_CG)):
        uq_conj = np.conj(u_map[dq])  # (nz, 3)
        vs = cg * np.einsum("zi,i->z", uq_conj, b_s)
        vp = cg * np.einsum("zi,i->z", uq_conj, b_p)
        v = np.stack([vs, vp], axis=-1)  # (nz, 2)
        c_exc[:, ell, :] = s075 * v
        p_mats[:, ell, :, :] = 0.75 * np.einsum("za,zb->zab", np.conj(v), v)
    return p_mats, c_exc, (e1, e2, e3)


def matrix_sqrt_2x2_passive(A: np.ndarray) -> np.ndarray:
    """Exact analytical, branch-cut-free, degeneracy-safe principal square root (Im >= 0)
    of a batch of passive 2x2 complex matrices A of shape (..., 2, 2) whose eigenvalues lie
    in the open upper half-plane (Im(lambda) > 0, guaranteed by beta_e > 0 and passive G_mat).

    Identity:
      det(A) = lam1 * lam2 with arg(lam1) + arg(lam2) in (0, 2*pi)
      => -det(A) has arg in (-pi, pi), never touching the negative real branch cut!
      => s = i * sqrt(-det(A)) = sqrt(lam1) * sqrt(lam2) with Im(s) > 0 ALWAYS
      => t = sqrt(tr(A) + 2*s) = sqrt(lam1) + sqrt(lam2) with Re(t) > 0, Im(t) > 0 ALWAYS
      => sqrt(A) = (A + s * I) / t.
    """
    a00 = A[..., 0, 0]
    a01 = A[..., 0, 1]
    a10 = A[..., 1, 0]
    a11 = A[..., 1, 1]
    tr = a00 + a11
    det = a00 * a11 - a01 * a10
    s = 1j * np.sqrt(-det)
    t = np.sqrt(tr + 2.0 * s)
    out = np.empty_like(A)
    out[..., 0, 0] = (a00 + s) / t
    out[..., 0, 1] = a01 / t
    out[..., 1, 0] = a10 / t
    out[..., 1, 1] = (a11 + s) / t
    return out


def matrix_exp_2x2(B: np.ndarray) -> np.ndarray:
    """Exact analytical matrix exponential exp(B) for (..., 2, 2) complex stack,
    singularity-free at zero traceless part (mu^2 = 0).
    """
    b00 = B[..., 0, 0]
    b01 = B[..., 0, 1]
    b10 = B[..., 1, 0]
    b11 = B[..., 1, 1]
    m = 0.5 * (b00 + b11)
    d00 = b00 - m
    d11 = b11 - m
    mu2 = d00 * d00 + b01 * b10
    small = np.abs(mu2) < 1e-8
    safe_mu2 = np.where(small, 1.0 + 0.0j, mu2)
    mu = np.sqrt(safe_mu2)
    ch = np.where(small, 1.0 + 0.5 * mu2 + (mu2 * mu2) / 24.0, np.cosh(mu))
    sh_over_mu = np.where(small, 1.0 + mu2 / 6.0 + (mu2 * mu2) / 120.0, np.sinh(mu) / mu)
    em = np.exp(m)
    out = np.empty_like(B)
    out[..., 0, 0] = em * (ch + sh_over_mu * d00)
    out[..., 0, 1] = em * (sh_over_mu * b01)
    out[..., 1, 0] = em * (sh_over_mu * b10)
    out[..., 1, 1] = em * (ch + sh_over_mu * d11)
    return out


def matrix_inv_2x2(A: np.ndarray) -> np.ndarray:
    """Exact analytical inverse for (..., 2, 2) complex matrix stack."""
    det = A[..., 0, 0] * A[..., 1, 1] - A[..., 0, 1] * A[..., 1, 0]
    out = np.empty_like(A)
    out[..., 0, 0] = A[..., 1, 1] / det
    out[..., 0, 1] = -A[..., 0, 1] / det
    out[..., 1, 0] = -A[..., 1, 0] / det
    out[..., 1, 1] = A[..., 0, 0] / det
    return out


def build_ic_readout_matrix_batch(
    m_frame: Tuple[np.ndarray, np.ndarray, np.ndarray],
    d_hat_lab: Sequence[float],
    b2_eff: float,
    theta_acc_deg: float = 30.0,
) -> np.ndarray:
    """Build local 6x6 coherent directional IC readout matrices W(z) of shape (nz, 6, 6)."""
    d_lab = np.asarray(d_hat_lab, dtype=np.float64)
    d_lab = d_lab / np.linalg.norm(d_lab)
    e1, e2, e3 = m_frame  # each (nz, 3)
    kx = np.einsum("zi,i->z", e1, d_lab)
    ky = np.einsum("zi,i->z", e2, d_lab)
    kz = np.einsum("zi,i->z", e3, d_lab)
    jk = (
        kx[:, None, None] * JX[None, :, :]
        + ky[:, None, None] * JY[None, :, :]
        + kz[:, None, None] * JZ[None, :, :]
    )  # (nz, 4, 4)
    q_op = np.einsum("zab,zbc->zac", jk, jk) - 1.25 * np.eye(4, dtype=np.complex128)[None, :, :]
    q2 = cone_factor_q2(theta_acc_deg)
    d_ic = np.eye(4, dtype=np.complex128)[None, :, :] + (q2 * b2_eff) * q_op  # (nz, 4, 4)

    nz = e1.shape[0]
    w_mat = np.zeros((nz, 6, 6), dtype=np.complex128)
    for l1, m1 in MAP_GROUND_PLUS:
        for l2, m2 in MAP_GROUND_PLUS:
            w_mat[:, l1, l2] += d_ic[:, m2, m1]
    for l1, m1 in MAP_GROUND_MINUS:
        for l2, m2 in MAP_GROUND_MINUS:
            w_mat[:, l1, l2] += d_ic[:, m2, m1]
    return w_mat


@dataclass
class SlabSimulationResult:
    """Full observable + hidden-state output of the stratified 2x2 grazing-slab solver."""

    t_ns: np.ndarray                 # (n_out,)
    z_mid_nm: np.ndarray             # (nz,)
    dz_nm: np.ndarray                # (nz,)
    ic_depth_rate: np.ndarray        # (nz, n_out) local directional IC density (1/(um*ns))
    pe_depth_rate: np.ndarray        # (nz, n_out) local vector dipole PE density (1/(um*ns))
    e_del_t: np.ndarray              # (nz, n_out, 2) hidden delayed vector field E_del(z, t)
    ic_by_lambda: Dict[float, np.ndarray]   # lambda_e_nm -> C_IC(t)
    pe_by_lambda: Dict[float, np.ndarray]   # lambda_e_nm -> C_PE(t)
    tot_by_lambda: Dict[float, np.ndarray]  # lambda_e_nm -> C_tot(t)


def solve_stratified_grazing_slab_numpy(
    alpha_deg: float,
    lambda_e_nm_list: Sequence[float],
    b_hf_z_t: np.ndarray,
    theta_m_z_rad: np.ndarray,
    phi_m_z_rad: np.ndarray,
    z_mid_um: np.ndarray,
    dz_um: np.ndarray,
    e_in: Sequence[complex] = (0.0, 1.0),
    d_hat_lab: Sequence[float] = (0.0, 0.0, -1.0),
    b2_eff: float = 0.05,
    theta_acc_deg: float = 30.0,
    fwhm_ns: float = 1.5,
    gamma_spin: float = 0.0,
    dt_ns: float = 0.25,
    n_fft: int = 8192,
    t_end_ns: float = 190.0,
    use_isotropic_prop: bool = False,
) -> SlabSimulationResult:
    """Exact stratified 2x2 vector/Jones grazing-slab solver with continuous depth profiles
    B_hf(z), theta_M(z), phi_M(z) and exact I_e=3/2 directional IC + vector dipole PE readout.

    Reduces identically to the uniform-slab solver when profiles are constant in z.
    """
    al = np.radians(alpha_deg)
    k_hat = np.array([np.cos(al), 0.0, np.sin(al)], dtype=np.float64)
    e_sigma = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e_pi = np.array([-np.sin(al), 0.0, np.cos(al)], dtype=np.float64)
    e_in_vec = np.asarray(e_in, dtype=np.complex128)
    e_in_vec = e_in_vec / np.linalg.norm(e_in_vec)

    d_lab = np.asarray(d_hat_lab, dtype=np.float64)
    d_lab = d_lab / np.linalg.norm(d_lab)
    q2 = cone_factor_q2(theta_acc_deg)
    d_pol = np.array([np.dot(d_lab, e_sigma), np.dot(d_lab, e_pi)], dtype=np.complex128)
    p_pe = (1.0 - q2) * np.eye(2, dtype=np.complex128) + 3.0 * q2 * np.outer(d_pol, np.conj(d_pol))

    nz = len(z_mid_um)
    b_hf_z = np.asarray(b_hf_z_t, dtype=np.float64)
    th_z = np.asarray(theta_m_z_rad, dtype=np.float64)
    ph_z = np.asarray(phi_m_z_rad, dtype=np.float64)
    p_mats, c_exc, m_frame = m1_jones_projectors_batch(k_hat, e_sigma, e_pi, th_z, ph_z)
    w_ic_batch = build_ic_readout_matrix_batch(m_frame, d_lab, b2_eff=b2_eff, theta_acc_deg=theta_acc_deg)

    # Frequency grid in dimensionless units of 1/TAU_NS
    du = dt_ns / TAU_NS
    omega = 2.0 * np.pi * np.fft.fftfreq(n_fft, d=du)  # (n_fft,)
    n_out = int(round(t_end_ns / dt_ns)) + 1
    t_ns = np.arange(n_out, dtype=np.float64) * dt_ns
    u_out = t_ns / TAU_NS

    sin_a = float(np.sin(al))
    kz0 = K0_PER_UM * sin_a
    i2 = np.eye(2, dtype=np.complex128)[None, :, :]
    el_diag = sin_a ** 2 - 2.0 * DELTA_E + 2j * BETA_E
    kz_el = K0_PER_UM * np.sqrt(el_diag)
    if kz_el.imag < 0.0:
        kz_el = -kz_el
    t_el = 2.0 * kz0 / (kz0 + kz_el)
    phase_ref = float(kz_el.real)

    # Precompute surface slice Kz(z_0) for exact 2x2 vacuum-surface Fresnel transmission
    def _slice_kz_and_denom(iz: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        poles_z = (0.5 + gamma_spin) + 1j * DELTAS_BULK * (b_hf_z[iz] / B_HF_BULK_T)  # (6,)
        denom = poles_z[None, :] + 1j * omega[:, None]  # (n_fft, 6)
        if use_isotropic_prop:
            g_scal = np.sum(W_ISO[None, :] / denom, axis=1)
            g_mat = g_scal[:, None, None] * i2
        else:
            g_mat = np.einsum("tl,lab->tab", 1.0 / denom, p_mats[iz], optimize=True)
        arg_mat = el_diag * i2 + (2j * KAPPA_PER_UM / K0_PER_UM) * g_mat
        kz_mat = K0_PER_UM * matrix_sqrt_2x2_passive(arg_mat)
        return kz_mat, denom, poles_z

    kz_0, _, _ = _slice_kz_and_denom(0)
    t_f = 2.0 * kz0 * matrix_inv_2x2(kz0 * i2 + kz_0)
    e_edge = np.einsum("tab,b->ta", t_f, e_in_vec)  # Field at z = 0^+ (n_fft, 2)

    ic_depth = np.zeros((nz, n_out), dtype=np.float64)
    pe_depth = np.zeros((nz, n_out), dtype=np.float64)
    e_del_all = np.zeros((nz, n_out, 2), dtype=np.complex128)

    for iz in range(nz):
        kz_mat, denom, poles_z = _slice_kz_and_denom(iz)
        kz_rel = kz_mat - phase_ref * i2
        dz_i = float(dz_um[iz])
        z_i = float(z_mid_um[iz])

        # Half-step to slice midpoint, then half-step to exit edge (2nd-order Strang/midpoint)
        prop_half = matrix_exp_2x2(1j * kz_rel * (0.5 * dz_i))
        e_mid = np.einsum("tab,tb->ta", prop_half, e_edge)
        e_edge = np.einsum("tab,tb->ta", prop_half, e_mid)

        e_el_z = (t_el * np.exp(1j * (kz_el - phase_ref) * z_i)) * e_in_vec  # (2,)
        e_del_hat = e_mid - e_el_z[None, :]

        # Delayed vector field E_del(z_i, t)
        e_del_t = np.fft.ifft(e_del_hat, axis=0)[:n_out] / du  # (n_out, 2)
        e_del_all[iz] = e_del_t
        pe_depth[iz] = (MU_PE_PER_UM / TAU_NS) * np.einsum(
            "ab,ta,tb->t", p_pe, e_del_t, np.conj(e_del_t)
        ).real

        # Driven 6-line nuclear excitation amplitudes q_ell(z_i, t)
        c_i = c_exc[iz]  # (6, 2)
        drive_del = e_del_hat @ c_i.T  # (n_fft, 6)
        drive_el = c_i @ e_el_z        # (6,)
        q_t = np.fft.ifft(drive_del / denom, axis=0)[:n_out] / du
        q_t = q_t + drive_el[None, :] * np.exp(-poles_z[None, :] * u_out[:, None])
        ic_depth[iz] = (BETA_IC * KAPPA_PER_UM / TAU_NS) * np.einsum(
            "ab,ta,tb->t", w_ic_batch[iz], q_t, np.conj(q_t)
        ).real

    # Integrate depth profiles for each requested escape depth lambda_e_nm
    ic_by_lam: Dict[float, np.ndarray] = {}
    pe_by_lam: Dict[float, np.ndarray] = {}
    tot_by_lam: Dict[float, np.ndarray] = {}
    sigma_pts = (fwhm_ns / np.sqrt(8.0 * np.log(2.0))) / dt_ns if fwhm_ns > 0.0 else 0.0

    for lam_nm in lambda_e_nm_list:
        lam_um = float(lam_nm) * 1e-3
        esc_w = dz_um * np.exp(-z_mid_um / lam_um)
        ic_curve = np.einsum("z,zt->t", esc_w, ic_depth)
        pe_curve = np.einsum("z,zt->t", esc_w, pe_depth)
        if sigma_pts > 0.0:
            ic_curve = gaussian_filter1d(ic_curve, sigma=sigma_pts, mode="nearest")
            pe_curve = gaussian_filter1d(pe_curve, sigma=sigma_pts, mode="nearest")
        ic_by_lam[float(lam_nm)] = ic_curve
        pe_by_lam[float(lam_nm)] = pe_curve
        tot_by_lam[float(lam_nm)] = ic_curve + pe_curve

    return SlabSimulationResult(
        t_ns=t_ns,
        z_mid_nm=z_mid_um * 1e3,
        dz_nm=dz_um * 1e3,
        ic_depth_rate=ic_depth,
        pe_depth_rate=pe_depth,
        e_del_t=e_del_all,
        ic_by_lambda=ic_by_lam,
        pe_by_lambda=pe_by_lam,
        tot_by_lambda=tot_by_lam,
    )


# ---------------------------------------------------------------------------
# Track 2 Independent Reference Solver: 1D SVEA/RWA Maxwell-Bloch-Lindblad (RK4)
# ---------------------------------------------------------------------------
def solve_1d_mbl_moc_numpy(
    z_grid: np.ndarray,
    tau_grid: np.ndarray,
    omega_in_fn,
    xi: float = 3.0,
    mu_e_l: float = 0.05,
    delta_z: Optional[np.ndarray] = None,
    gamma_rad: float = 1.0,
    gamma_deph: float = 0.0,
) -> Dict[str, np.ndarray]:
    """Independent 2nd-order Predictor-Corrector / RK4 Method-of-Characteristics solver
    for the dimensionless 1D SVEA/RWA 2-level Maxwell-Bloch-Lindblad system:

      dOmega/dz = -(mu_e_l / 2) * Omega + i * (2 * xi) * rho_eg
      drho/dtau = -i [H(Omega, Delta(z)), rho] + L_rad[rho] + L_deph[rho]

    with H = (Delta/2) sigma_z - (1/2)(Omega sigma_+ + Omega^* sigma_-).
    In the weak-field linear limit (rho_gg ~ 1), this reproduces exact resonant NFS:
      Omega(1, w) = Omega_in(w) * exp(-mu_e_l/2 - xi / (gamma_rad/2 + 2*gamma_deph + i*(Delta + w))).

    Returns dict with keys: z, tau, omega (nz, nt), rho_gg, rho_ee, rho_eg (nz, nt).
    """
    z = np.asarray(z_grid, dtype=np.float64)
    tau = np.asarray(tau_grid, dtype=np.float64)
    nz, nt = len(z), len(tau)
    dz = float(z[1] - z[0])
    dtau = float(tau[1] - tau[0])
    if delta_z is None:
        delta = np.zeros(nz, dtype=np.float64)
    else:
        delta = np.asarray(delta_z, dtype=np.float64)

    omega = np.zeros((nz, nt), dtype=np.complex128)
    rho_gg = np.ones((nz, nt), dtype=np.float64)
    rho_ee = np.zeros((nz, nt), dtype=np.float64)
    rho_eg = np.zeros((nz, nt), dtype=np.complex128)

    omega[0, :] = np.asarray(omega_in_fn(tau), dtype=np.complex128)
    gamma_coh = 0.5 * gamma_rad + 2.0 * gamma_deph

    def _bloch_rhs(r_ee: np.ndarray, r_eg: np.ndarray, om: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        w_inv = 2.0 * r_ee - 1.0  # rho_ee - rho_gg
        # d(rho_ee)/dtau = -gamma_rad * rho_ee - Im(Omega * rho_eg^*)
        # (conserves w_inv^2 + 4|rho_eg|^2 = 1 for gamma=0 and energy d_z|Omega|^2 + 4*xi*d_tau(rho_ee) <= 0)
        d_ee = -gamma_rad * r_ee - np.imag(om * np.conj(r_eg))
        # d(rho_eg)/dtau = -(gamma_coh + i*delta)*rho_eg - (i/2)*Omega*(rho_ee - rho_gg)
        d_eg = -(gamma_coh + 1j * delta) * r_eg - 0.5j * om * w_inv
        return d_ee, d_eg

    def _integrate_space(r_eg_col: np.ndarray, om0: complex) -> np.ndarray:
        """Trapezoidal integration of dOmega/dz = -a*Omega + b(z) along z."""
        a = 0.5 * mu_e_l
        src = 2j * xi * r_eg_col
        out = np.zeros(nz, dtype=np.complex128)
        out[0] = om0
        exp_a = np.exp(-a * dz)
        for iz in range(nz - 1):
            out[iz + 1] = out[iz] * exp_a + 0.5 * dz * (src[iz] * exp_a + src[iz + 1])
        return out

    # Step 0 spatial propagation (rho_eg = 0 at tau = 0)
    omega[:, 0] = _integrate_space(rho_eg[:, 0], omega[0, 0])

    # Coupled 4th-order Runge-Kutta (RK4) in tau with exact midpoint spatial Maxwell updates
    for it in range(nt - 1):
        t_mid = 0.5 * (tau[it] + tau[it + 1])
        om0_mid = complex(omega_in_fn(np.array([t_mid]))[0])
        om0_next = omega[0, it + 1]

        om1 = omega[:, it]
        ee_n = rho_ee[:, it]
        eg_n = rho_eg[:, it]

        k1_ee, k1_eg = _bloch_rhs(ee_n, eg_n, om1)

        ee2 = ee_n + 0.5 * dtau * k1_ee
        eg2 = eg_n + 0.5 * dtau * k1_eg
        om2 = _integrate_space(eg2, om0_mid)
        k2_ee, k2_eg = _bloch_rhs(ee2, eg2, om2)

        ee3 = ee_n + 0.5 * dtau * k2_ee
        eg3 = eg_n + 0.5 * dtau * k2_eg
        om3 = _integrate_space(eg3, om0_mid)
        k3_ee, k3_eg = _bloch_rhs(ee3, eg3, om3)

        ee4 = ee_n + dtau * k3_ee
        eg4 = eg_n + dtau * k3_eg
        om4 = _integrate_space(eg4, om0_next)
        k4_ee, k4_eg = _bloch_rhs(ee4, eg4, om4)

        ee_next = np.clip(ee_n + (dtau / 6.0) * (k1_ee + 2.0 * k2_ee + 2.0 * k3_ee + k4_ee), 0.0, 1.0)
        eg_next = eg_n + (dtau / 6.0) * (k1_eg + 2.0 * k2_eg + 2.0 * k3_eg + k4_eg)
        om_next = _integrate_space(eg_next, om0_next)

        rho_ee[:, it + 1] = ee_next
        rho_gg[:, it + 1] = 1.0 - ee_next
        rho_eg[:, it + 1] = eg_next
        omega[:, it + 1] = om_next

    return {
        "z": z,
        "tau": tau,
        "omega": omega,
        "rho_gg": rho_gg,
        "rho_ee": rho_ee,
        "rho_eg": rho_eg,
    }
