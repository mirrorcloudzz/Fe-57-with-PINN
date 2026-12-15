"""Generate verified multi-view synthetic Fe-57 electron-TOF benchmarks using the
independent high-resolution NumPy/SciPy solver (fine grid nz=48, dt=0.1 ns, n_fft=32768
to avoid any inverse crime relative to the UDE's coarser nz=28, dt=0.25 ns training grid).

Generates:
  1. data/benchmarks/scenario_surface_oxide.npz
     - 0-4 nm oxidized/reduced-B_hf(z) surface layer (14 T -> 33 T bulk) + unknown t0=+2.4 ns
     - 6 views: alpha in {1.2, 2.0, 3.0} deg x lambda_e in {10, 40} nm (pi-pol)
  2. data/benchmarks/scenario_magnetization_twist.npz
     - Continuous depth-dependent magnetization canting theta_M(z) and twist phi_M(z)
     - 8 views: alpha in {1.5, 2.5} deg x pol in {pi, sigma} x lambda_e in {10, 50} nm
  3. data/benchmarks/benchmark_overview.png
     - Visual verification of ground-truth profiles, multi-view TOF curves, and IC/PE split
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fe57_pinn.metrics import fit_exp_tau
from fe57_pinn.physics_numpy import build_depth_grid, solve_stratified_grazing_slab_numpy

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def true_profile_surface_oxide(z_nm: np.ndarray):
    """Smooth nanometer-scale surface oxide/interface gradient: 14 T at z=0 -> 33 T in bulk."""
    b_hf = 14.0 + 19.0 * 0.5 * (1.0 + np.tanh((z_nm - 3.5) / 1.4))
    theta_m = np.full_like(z_nm, np.radians(90.0))
    phi_m = np.full_like(z_nm, np.radians(45.0))
    return b_hf, theta_m, phi_m


def true_profile_magnetization_twist(z_nm: np.ndarray):
    """Continuous surface-to-bulk magnetization canting & in-plane rotation over 0-12 nm."""
    b_hf = np.full_like(z_nm, 33.0)
    s = 0.5 * (1.0 + np.tanh((z_nm - 6.0) / 3.0))
    theta_m = np.radians(55.0 + 35.0 * s)  # 55 deg canted at surface -> 90 deg in-plane bulk
    phi_m = np.radians(20.0 + 45.0 * s)    # 20 deg -> 65 deg azimuth twist
    return b_hf, theta_m, phi_m


def _generate_scenario(
    name: str,
    z_max_nm: float,
    profile_fn,
    angle_pol_specs,
    lambda_list,
    t0_true_ns: float,
    b2_true: float,
    fwhm_ns: float,
    noise_rel: float,
    rng: np.random.Generator,
    out_npz: Path,
):
    print(f"\n=== Generating high-resolution benchmark: {name} ===", flush=True)
    # Deliberately finer grid than UDE training grid (no inverse crime!)
    _, z_mid_um, dz_um = build_depth_grid(z_max_nm=z_max_nm, nz=48, power=1.6)
    z_mid_nm = z_mid_um * 1e3
    b_true, th_true, ph_true = profile_fn(z_mid_nm)

    # PETRA-like observation grid: 1.0 ns spacing across [25, 150] ns (126 points per view)
    t_obs = np.linspace(25.0, 150.0, 126, dtype=np.float64)
    d_hat = (0.0, 0.0, -1.0)
    theta_acc = 30.0

    views_meta = []
    y_clean_all = []
    y_noisy_all = []
    sigma_all = []
    ic_clean_all = []
    pe_clean_all = []

    for alpha_deg, pol_name, e_in in angle_pol_specs:
        sim = solve_stratified_grazing_slab_numpy(
            alpha_deg=alpha_deg,
            lambda_e_nm_list=lambda_list,
            b_hf_z_t=b_true,
            theta_m_z_rad=th_true,
            phi_m_z_rad=ph_true,
            z_mid_um=z_mid_um,
            dz_um=dz_um,
            e_in=e_in,
            d_hat_lab=d_hat,
            b2_eff=b2_true,
            theta_acc_deg=theta_acc,
            fwhm_ns=fwhm_ns,
            gamma_spin=0.0,
            dt_ns=0.10,
            n_fft=32768,
            t_end_ns=190.0,
        )
        for lam_nm in lambda_list:
            tot_raw = np.interp(t_obs - t0_true_ns, sim.t_ns, sim.tot_by_lambda[float(lam_nm)])
            ic_raw = np.interp(t_obs - t0_true_ns, sim.t_ns, sim.ic_by_lambda[float(lam_nm)])
            pe_raw = np.interp(t_obs - t0_true_ns, sim.t_ns, sim.pe_by_lambda[float(lam_nm)])

            scale = float(tot_raw[0])
            y_clean = tot_raw / scale
            ic_norm = ic_raw / scale
            pe_norm = pe_raw / scale

            # Heteroscedastic Poisson-like + floor noise (~2% at 25 ns, growing as 1/sqrt(y))
            sig = noise_rel * np.sqrt(np.maximum(y_clean, 0.05)) * y_clean
            y_noisy = np.clip(y_clean + rng.normal(0.0, sig), 1e-6, None)
            # Re-normalize noisy observation to y_noisy[0] == 1.0 (matching experimental protocol)
            norm0 = float(y_noisy[0])
            y_noisy = y_noisy / norm0
            sig = sig / norm0

            tau_fit = fit_exp_tau(t_obs, y_clean)
            ic_frac = float(np.mean(ic_norm / np.maximum(y_clean, 1e-12)))
            vname = f"{pol_name}_a{alpha_deg:.1f}_lam{int(lam_nm)}"
            print(
                f"  view {vname:<18} | tau_25-150 = {tau_fit:6.2f} ns | mean IC frac = {100.0*ic_frac:5.1f}%",
                flush=True,
            )
            views_meta.append(
                {
                    "name": vname,
                    "alpha_deg": float(alpha_deg),
                    "lambda_e_nm": float(lam_nm),
                    "e_in_re": [float(np.real(e_in[0])), float(np.real(e_in[1]))],
                    "e_in_im": [float(np.imag(e_in[0])), float(np.imag(e_in[1]))],
                    "d_hat_lab": list(d_hat),
                    "theta_acc_deg": float(theta_acc),
                    "fwhm_ns": float(fwhm_ns),
                    "tau_clean_ns": float(tau_fit),
                    "ic_fraction": ic_frac,
                }
            )
            y_clean_all.append(y_clean)
            y_noisy_all.append(y_noisy)
            sigma_all.append(sig)
            ic_clean_all.append(ic_norm)
            pe_clean_all.append(pe_norm)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_npz,
        scenario=name,
        z_true_nm=z_mid_nm,
        b_hf_true_t=b_true,
        theta_m_true_rad=th_true,
        phi_m_true_rad=ph_true,
        t0_true_ns=np.array(t0_true_ns, dtype=np.float64),
        b2_true=np.array(b2_true, dtype=np.float64),
        t_obs_ns=t_obs,
        y_clean=np.stack(y_clean_all, axis=0),
        y_noisy=np.stack(y_noisy_all, axis=0),
        sigma_norm=np.stack(sigma_all, axis=0),
        ic_clean=np.stack(ic_clean_all, axis=0),
        pe_clean=np.stack(pe_clean_all, axis=0),
        views_json=np.array(json.dumps(views_meta)),
    )
    print(f"  Saved -> {out_npz}", flush=True)
    return {
        "z_nm": z_mid_nm,
        "b_true": b_true,
        "th_true_deg": np.degrees(th_true),
        "ph_true_deg": np.degrees(ph_true),
        "t_obs": t_obs,
        "y_clean": np.stack(y_clean_all, axis=0),
        "y_noisy": np.stack(y_noisy_all, axis=0),
        "ic_clean": np.stack(ic_clean_all, axis=0),
        "pe_clean": np.stack(pe_clean_all, axis=0),
        "views": views_meta,
    }


def main() -> None:
    rng = np.random.default_rng(202604)
    bench_dir = ROOT / "data" / "benchmarks"

    s1 = _generate_scenario(
        name="surface_oxide",
        z_max_nm=80.0,
        profile_fn=true_profile_surface_oxide,
        angle_pol_specs=[
            (1.2, "pi", (0.0, 1.0)),
            (2.0, "pi", (0.0, 1.0)),
            (3.0, "pi", (0.0, 1.0)),
        ],
        lambda_list=[10.0, 40.0],
        t0_true_ns=2.4,
        b2_true=0.05,
        fwhm_ns=1.5,
        noise_rel=0.02,
        rng=rng,
        out_npz=bench_dir / "scenario_surface_oxide.npz",
    )

    s2 = _generate_scenario(
        name="magnetization_twist",
        z_max_nm=90.0,
        profile_fn=true_profile_magnetization_twist,
        angle_pol_specs=[
            (1.5, "pi", (0.0, 1.0)),
            (1.5, "sigma", (1.0, 0.0)),
            (2.5, "pi", (0.0, 1.0)),
            (2.5, "sigma", (1.0, 0.0)),
        ],
        lambda_list=[10.0, 50.0],
        t0_true_ns=0.0,
        b2_true=0.06,
        fwhm_ns=1.5,
        noise_rel=0.02,
        rng=rng,
        out_npz=bench_dir / "scenario_magnetization_twist.npz",
    )

    # Diagnostic 2x2 overview plot
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.2,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.2), dpi=220)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.90, bottom=0.08, wspace=0.24, hspace=0.33)

    # (a) Scenario A depth profile
    ax = axes[0, 0]
    ax.plot(s1["z_nm"], s1["b_true"], "-", color="#1f78b4", lw=2.4, label=r"True $B_{\rm hf}(z)$")
    ax.axhline(33.0, color="#888888", ls="--", lw=1.0, label="Bulk 33.0 T")
    ax.axvspan(0, 5.0, color="#fdb462", alpha=0.18, label="Surface oxide / interface")
    ax.set_xlim(0, 25)
    ax.set_ylim(10, 36)
    ax.set_xlabel("Depth $z$ (nm)")
    ax.set_ylabel(r"Hyperfine field $B_{\rm hf}(z)$ (T)")
    ax.set_title("(a) Scenario A: Surface-Oxide $B_{\\rm hf}(z)$ Ground Truth")
    ax.grid(True, ls=":", alpha=0.35)
    ax.legend(frameon=True, fontsize=8.0)

    # (b) Scenario A multi-view synthetic data + IC/PE split
    ax = axes[0, 1]
    colors = ["#d95f02", "#1b9e77", "#7570b3", "#e7298a"]
    for idx, c in zip([0, 1, 2, 5], colors):
        v = s1["views"][idx]
        ax.plot(s1["t_obs"], s1["y_clean"][idx], color=c, lw=1.8, label=f"{v['name']} ($\\tau={v['tau_clean_ns']:.1f}$ ns)")
        ax.scatter(s1["t_obs"][::4], s1["y_noisy"][idx, ::4], color=c, s=11, alpha=0.65)
    ax.plot(s1["t_obs"], s1["ic_clean"][2], "--", color="#444444", lw=1.1, label="Hidden IC (pi, 2.0 deg, 10 nm)")
    ax.plot(s1["t_obs"], s1["pe_clean"][2], ":", color="#444444", lw=1.3, label="Hidden PE (pi, 2.0 deg, 10 nm)")
    ax.set_yscale("log")
    ax.set_xlim(24, 152)
    ax.set_ylim(1e-2, 1.3)
    ax.set_xlabel("Detector time $t$ (ns)")
    ax.set_ylabel("Normalized electron TOF rate")
    ax.set_title("(b) Scenario A: Multi-View Noisy TOF + Hidden IC/PE")
    ax.grid(True, which="both", ls=":", alpha=0.30)
    ax.legend(frameon=True, fontsize=7.4, loc="lower left")

    # (c) Scenario B magnetization canting/twist
    ax = axes[1, 0]
    ax.plot(s2["z_nm"], s2["th_true_deg"], "-", color="#b2182b", lw=2.3, label=r"Polar canting $\theta_M(z)$")
    ax.plot(s2["z_nm"], s2["ph_true_deg"], "--", color="#2166ac", lw=2.3, label=r"Azimuth twist $\phi_M(z)$")
    ax.set_xlim(0, 30)
    ax.set_ylim(10, 100)
    ax.set_xlabel("Depth $z$ (nm)")
    ax.set_ylabel("Magnetization angle (deg)")
    ax.set_title("(c) Scenario B: Magnetization Canting & Twist Ground Truth")
    ax.grid(True, ls=":", alpha=0.35)
    ax.legend(frameon=True, fontsize=8.0)

    # (d) Scenario B multi-pol multi-depth curves
    ax = axes[1, 1]
    for idx, c in zip([0, 1, 2, 3], colors):
        v = s2["views"][idx]
        ax.plot(s2["t_obs"], s2["y_clean"][idx], color=c, lw=1.8, label=f"{v['name']} ($\\tau={v['tau_clean_ns']:.1f}$ ns)")
        ax.scatter(s2["t_obs"][::4], s2["y_noisy"][idx, ::4], color=c, s=11, alpha=0.65)
    ax.set_yscale("log")
    ax.set_xlim(24, 152)
    ax.set_ylim(0.12, 1.25)
    ax.set_xlabel("Detector time $t$ (ns)")
    ax.set_ylabel("Normalized electron TOF rate")
    ax.set_title(r"(d) Scenario B: $\pi$-pol vs. $\sigma$-pol Multi-Depth TOF")
    ax.grid(True, which="both", ls=":", alpha=0.30)
    ax.legend(frameon=True, fontsize=7.6, loc="lower left")

    fig.suptitle(
        "Verified Independent-Solver Synthetic Multi-View Benchmarks (No Inverse Crime: nz=48, dt=0.10 ns)",
        fontsize=11.8,
        fontweight="bold",
        y=0.965,
    )
    out_png = bench_dir / "benchmark_overview.png"
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    print(f"\nSaved benchmark overview plot -> {out_png}", flush=True)


if __name__ == "__main__":
    main()
