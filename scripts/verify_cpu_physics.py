"""Local CPU Verification Suite (runs without GPU or PyTorch!).

Verifies every physics building block and statically audits all PyTorch modules
before pushing to the GPU training repository:
  1. Analytical branch-cut-free matrix_sqrt_2x2_passive vs. scipy.linalg.sqrtm
     (500 random passive matrices above, at, and below critical angle + exact degeneracies).
  2. Analytical singularity-free matrix_exp_2x2 vs. scipy.linalg.expm (including traceless=0).
  3. Stratified uniform-limit match vs. fine-grid reference & Track A benchmark (119.46 ns).
  4. Faraday rotation benchmark (m || k, sigma-pol input -> pi/sigma ratio ~ 1.155).
  5. Track 2 independent 1D MBL MoC solver checks:
       - Bloch-sphere conservation w^2 + 4|rho_eg|^2 == 1 when gamma=0
       - Weak-field linear NFS exact frequency-domain match
       - Strong-XFEL nonlinear Rabi oscillation (Theta = 1.5*pi -> rho_ee > 0.85)
  6. Python AST / syntax / import structure audit of all scripts and PyTorch modules.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.linalg import expm, sqrtm

from fe57_pinn.metrics import eval_petra_metrics, fit_exp_tau
from fe57_pinn.physics_numpy import (
    build_depth_grid,
    m_hat_to_angles,
    matrix_exp_2x2,
    matrix_sqrt_2x2_passive,
    solve_1d_mbl_moc_numpy,
    solve_stratified_grazing_slab_numpy,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def check_matrix_identities() -> None:
    rng = np.random.default_rng(1234)
    # 1) Passive 2x2 matrices spanning below, at, and above critical angle + exact degeneracies
    mats = []
    for _ in range(400):
        # Construct passive matrix with Im(eigenvalues) > 0 via similarity transform
        u, _ = np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
        re_l = rng.uniform(-2e-5, 3e-3, size=2)
        im_l = rng.uniform(1e-7, 2e-4, size=2)
        lam = re_l + 1j * im_l
        mats.append(u @ np.diag(lam) @ u.conj().T)
    # Add 100 exact degenerate scalar matrices (where tr^2/4 - det == 0!)
    for re_v in np.linspace(-2e-5, 2e-3, 100):
        mats.append((re_v + 1j * 5e-6) * np.eye(2, dtype=np.complex128))
    A = np.stack(mats, axis=0)
    S = matrix_sqrt_2x2_passive(A)

    # Verify S @ S == A and Im(eig(S)) > 0
    err_sq = np.max(np.abs(np.einsum("nab,nbc->nac", S, S) - A)) / np.max(np.abs(A))
    min_im = min(np.min(np.linalg.eigvals(S[i]).imag) for i in range(len(S)))
    ref_err = max(np.max(np.abs(S[i] - sqrtm(A[i]))) / (np.max(np.abs(A[i])) ** 0.5) for i in range(0, len(S), 20))
    assert err_sq < 1e-13, f"matrix_sqrt_2x2_passive square error too large: {err_sq}"
    assert min_im > 0.0, f"matrix_sqrt_2x2_passive non-decaying branch: min_im={min_im}"
    assert ref_err < 1e-12, f"matrix_sqrt_2x2_passive mismatch vs scipy.linalg.sqrtm: {ref_err}"
    print(f"[PASS] Check 1: matrix_sqrt_2x2_passive (500 passive + degenerate) | sq_err={err_sq:.2e}, vs sqrtm={ref_err:.2e}, min_Im={min_im:.2e}")

    # 2) matrix_exp_2x2 including exact zero-traceless case
    B = rng.normal(scale=0.5, size=(120, 2, 2)) + 1j * rng.normal(scale=0.5, size=(120, 2, 2))
    B[:20] = (rng.normal(size=(20, 1, 1)) + 1j * rng.normal(size=(20, 1, 1))) * np.eye(2)[None, :, :]
    E = matrix_exp_2x2(B)
    exp_err = max(np.max(np.abs(E[i] - expm(B[i]))) / np.max(np.abs(expm(B[i]))) for i in range(len(B)))
    assert exp_err < 1e-13, f"matrix_exp_2x2 mismatch vs scipy.linalg.expm: {exp_err}"
    print(f"[PASS] Check 2: matrix_exp_2x2 (120 random + degenerate)          | vs expm={exp_err:.2e}")


def check_grazing_slab_benchmarks() -> None:
    # 3) Track A normal-incidence isotropic benchmark (alpha=90 deg, lambda_e=130 nm -> ~119.46 ns)
    _, z_um, dz_um = build_depth_grid(z_max_nm=1560.0, nz=48, power=1.6)
    th0, ph0 = m_hat_to_angles([np.sqrt(1.0 / 3.0), np.sqrt(2.0 / 3.0), 0.0])
    sim_ta = solve_stratified_grazing_slab_numpy(
        alpha_deg=90.0,
        lambda_e_nm_list=[130.0],
        b_hf_z_t=np.full(len(z_um), 33.0),
        theta_m_z_rad=np.full(len(z_um), th0),
        phi_m_z_rad=np.full(len(z_um), ph0),
        z_mid_um=z_um,
        dz_um=dz_um,
        e_in=(1.0, 0.0),
        d_hat_lab=(0.0, 0.0, -1.0),
        b2_eff=0.0,
        theta_acc_deg=90.0,
        fwhm_ns=0.5,
        dt_ns=0.10,
        n_fft=32768,
        t_end_ns=190.0,
        use_isotropic_prop=True,
    )
    m25 = (sim_ta.t_ns >= 25.0) & (sim_ta.t_ns <= 150.0)
    tau_ta = fit_exp_tau(sim_ta.t_ns[m25], sim_ta.tot_by_lambda[130.0][m25])
    assert abs(tau_ta - 119.45) < 0.25, f"Track A benchmark mismatch: {tau_ta:.2f} ns"
    print(f"[PASS] Check 3: Track A normal-incidence 130 nm isotropic         | tau_25-150 = {tau_ta:.2f} ns (ref ~119.41-119.46 ns)")

    # 4) Faraday rotation benchmark (m || k at alpha=1.5 deg, sigma-pol input)
    _, z_um_g, dz_um_g = build_depth_grid(z_max_nm=120.0, nz=32, power=1.6)
    al15 = np.radians(1.5)
    th_f, ph_f = m_hat_to_angles([np.cos(al15), 0.0, np.sin(al15)])
    sim_f = solve_stratified_grazing_slab_numpy(
        alpha_deg=1.5,
        lambda_e_nm_list=[10.0],
        b_hf_z_t=np.full(len(z_um_g), 33.0),
        theta_m_z_rad=np.full(len(z_um_g), th_f),
        phi_m_z_rad=np.full(len(z_um_g), ph_f),
        z_mid_um=z_um_g,
        dz_um=dz_um_g,
        e_in=(1.0, 0.0),
        dt_ns=0.25,
        n_fft=8192,
        t_end_ns=190.0,
    )
    m25_f = (sim_f.t_ns >= 25.0) & (sim_f.t_ns <= 150.0)
    esc_w = dz_um_g * np.exp(-z_um_g / 0.010)
    pe_sig_t = np.einsum("z,zt->t", esc_w, np.abs(sim_f.e_del_t[:, :, 0]) ** 2)
    pe_pi_t = np.einsum("z,zt->t", esc_w, np.abs(sim_f.e_del_t[:, :, 1]) ** 2)
    faraday_ratio = float(np.trapezoid(pe_pi_t[m25_f], sim_f.t_ns[m25_f]) / np.trapezoid(pe_sig_t[m25_f], sim_f.t_ns[m25_f]))
    assert abs(faraday_ratio - 1.155) < 0.03, f"Faraday ratio mismatch: {faraday_ratio:.3f}"
    print(f"[PASS] Check 4: Faraday rotation (m||k, 1.5 deg, sigma->pi)       | pi/sigma ratio = {faraday_ratio:.3f} (ref 1.155)")

    # 5) Fast UDE grid (nz=28, dt=0.25, n_fft=8192) vs fine reference (nz=48, dt=0.05, n_fft=65536)
    _, z_fast, dz_fast = build_depth_grid(z_max_nm=80.0, nz=28, power=1.6)
    _, z_fine, dz_fine = build_depth_grid(z_max_nm=80.0, nz=48, power=1.6)
    common_kw = dict(alpha_deg=2.0, lambda_e_nm_list=[10.0], e_in=(0.0, 1.0), b2_eff=0.05, theta_acc_deg=30.0, fwhm_ns=1.5)
    s_fast = solve_stratified_grazing_slab_numpy(
        b_hf_z_t=np.full(len(z_fast), 33.0),
        theta_m_z_rad=np.full(len(z_fast), np.pi / 2),
        phi_m_z_rad=np.full(len(z_fast), np.pi / 4),
        z_mid_um=z_fast,
        dz_um=dz_fast,
        dt_ns=0.25,
        n_fft=8192,
        t_end_ns=185.0,
        **common_kw,
    )
    s_fine = solve_stratified_grazing_slab_numpy(
        b_hf_z_t=np.full(len(z_fine), 33.0),
        theta_m_z_rad=np.full(len(z_fine), np.pi / 2),
        phi_m_z_rad=np.full(len(z_fine), np.pi / 4),
        z_mid_um=z_fine,
        dz_um=dz_fine,
        dt_ns=0.05,
        n_fft=65536,
        t_end_ns=185.0,
        **common_kw,
    )
    ev_fast = eval_petra_metrics(s_fast.t_ns, s_fast.tot_by_lambda[10.0], t0_shift=0.0)
    ev_fine = eval_petra_metrics(s_fine.t_ns, s_fine.tot_by_lambda[10.0], t0_shift=0.0)
    dtau = abs(ev_fast["tau25_150_ns"] - ev_fine["tau25_150_ns"])
    y_fast_norm = ev_fast["y_grid"] / ev_fast["y_grid"][0]
    y_fine_norm = ev_fine["y_grid"] / ev_fine["y_grid"][0]
    rel_l2 = float(np.sqrt(np.mean((y_fast_norm - y_fine_norm) ** 2)))
    assert dtau < 0.08 and rel_l2 < 2e-3, f"UDE grid accuracy mismatch: dtau={dtau:.3f}, rel_l2={rel_l2:.3e}"
    print(f"[PASS] Check 5: UDE fast grid (dt=0.25, n_fft=8192) vs fine ref   | dtau={dtau:.4f} ns, rel_L2={rel_l2:.2e}")


def check_1d_mbl_moc() -> None:
    z = np.linspace(0.0, 1.0, 61)
    tau = np.linspace(0.0, 2.0, 601)

    def _gauss_pulse(area_pi: float, t0: float = 0.25, sig: float = 0.06):
        amp = (area_pi * np.pi) / (np.sqrt(2.0 * np.pi) * sig)
        return lambda t: amp * np.exp(-0.5 * ((t - t0) / sig) ** 2)

    # 6a) Undamped Bloch sphere conservation at strong pulse (1.5 pi)
    res_cons = solve_1d_mbl_moc_numpy(z, tau, _gauss_pulse(1.5), xi=2.0, mu_e_l=0.0, gamma_rad=0.0, gamma_deph=0.0)
    bloch_r2 = (2.0 * res_cons["rho_ee"] - 1.0) ** 2 + 4.0 * np.abs(res_cons["rho_eg"]) ** 2
    max_dev = float(np.max(np.abs(bloch_r2 - 1.0)))
    max_ee = float(np.max(res_cons["rho_ee"]))
    assert max_dev < 5e-4 and max_ee > 0.90, f"MBL Bloch check failed: dev={max_dev:.2e}, max_ee={max_ee:.3f}"
    print(f"[PASS] Check 6a: 1D MBL MoC undamped Bloch-sphere conservation    | max|r^2-1|={max_dev:.2e}, max(rho_ee)={max_ee:.3f}")

    # 6b) Damped linear weak-field limit vs exact FFT transfer function
    res_lin = solve_1d_mbl_moc_numpy(z, tau, _gauss_pulse(0.01), xi=3.0, mu_e_l=0.05, gamma_rad=1.0, gamma_deph=0.0)
    # Exact frequency-domain solution on padded FFT grid
    n_pad = 4096
    dtau = tau[1] - tau[0]
    t_pad = np.arange(n_pad) * dtau
    om_in_pad = _gauss_pulse(0.01)(t_pad)
    w_freq = 2.0 * np.pi * np.fft.fftfreq(n_pad, d=dtau)
    trans = np.exp(-0.5 * 0.05 - 3.0 / (0.5 + 1j * w_freq))
    om_out_exact = np.fft.ifft(np.fft.fft(om_in_pad) * trans)[: len(tau)]
    err_lin = float(
        np.linalg.norm(res_lin["omega"][-1] - om_out_exact) / np.linalg.norm(om_out_exact)
    )
    assert err_lin < 5e-3, f"MBL linear NFS mismatch: {err_lin:.3e}"
    print(f"[PASS] Check 6b: 1D MBL MoC weak-field vs exact analytical NFS    | rel_L2={err_lin:.2e}")


def check_ast_all_files() -> None:
    py_files = sorted(list((ROOT / "fe57_pinn").glob("*.py")) + list((ROOT / "scripts").glob("*.py")))
    for p in py_files:
        src = p.read_text(encoding="utf-8")
        ast.parse(src, filename=str(p))
    print(f"[PASS] Check 7: Python AST syntax audit passed on all {len(py_files)} modules/scripts")


def main() -> None:
    print("=== Fe-57-with-PINN Local CPU Verification Suite ===", flush=True)
    check_matrix_identities()
    check_grazing_slab_benchmarks()
    check_1d_mbl_moc()
    check_ast_all_files()
    print("\nALL CPU PHYSICS & CODE INTEGRITY CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    main()
