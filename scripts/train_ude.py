"""Full GPU Training Script for Track 1 (P0): Hybrid UDE Continuous Depth-Profile &
Hidden-Evolution Reconstruction for Resonant Fe-57 Electron-TOF.

Workflow:
  1. Load multi-view synthetic benchmark (.npz) OR real PETRA 2026-04 experimental data
     (built-in 6-point reference or full 204-point Data.txt via --data-txt).
  2. Optimize `DepthProfileNet` + optional physical scalars (t0_ns, b2_eff, gamma_spin)
     using two-stage AdamW (warmup) -> L-BFGS (high-precision refinement) with TV regularization.
  3. Run INDEPENDENT BLIND VERIFICATION by exporting the learned continuous profiles
     (B_hf(z), theta_M(z), phi_M(z)) into the decoupled high-resolution NumPy/SciPy solver
     (`fe57_pinn.physics_numpy.solve_stratified_grazing_slab_numpy`, nz=48, dt=0.10 ns).
  4. Save checkpoints, JSON summary metrics, and a 2x2 diagnostic figure showing:
     - Training loss trajectory (AdamW -> L-BFGS)
     - Reconstructed depth profiles vs. ground truth (or PETRA profile)
     - Multi-view TOF curve fits (independent blind-verification overlay)
     - Hidden internal IC(t) vs. delayed PE(t) separation.

Example usage on GPU machine:
  python scripts/train_ude.py --config configs/ude_surface_oxide.yaml
  python scripts/train_ude.py --config configs/ude_magnetization_twist.yaml
  python scripts/train_ude.py --config configs/ude_petra_real.yaml --data-txt path/to/Data.txt
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from fe57_pinn.constants import PETRA_T_PTS, PETRA_Y_NORM, load_petra_reference, load_tof_text_data
from fe57_pinn.metrics import eval_petra_metrics, fit_exp_tau, profile_reconstruction_metrics
from fe57_pinn.physics_numpy import build_depth_grid, solve_stratified_grazing_slab_numpy
from fe57_pinn.ude_torch import DepthProfileNet, ObservationView, StratifiedGrazingSlabUDE


def load_views_from_benchmark(npz_path: Path) -> Tuple[List[ObservationView], Dict[str, np.ndarray]]:
    data = np.load(npz_path, allow_pickle=False)
    views_meta = json.loads(str(data["views_json"].item()))
    t_obs = data["t_obs_ns"]
    y_noisy = data["y_noisy"]
    sigma = data["sigma_norm"]

    views: List[ObservationView] = []
    for idx, vm in enumerate(views_meta):
        e_in = (
            complex(vm["e_in_re"][0], vm["e_in_im"][0]),
            complex(vm["e_in_re"][1], vm["e_in_im"][1]),
        )
        views.append(
            ObservationView(
                name=vm["name"],
                alpha_deg=float(vm["alpha_deg"]),
                lambda_e_nm=float(vm["lambda_e_nm"]),
                e_in=e_in,
                d_hat_lab=tuple(float(x) for x in vm["d_hat_lab"]),
                theta_acc_deg=float(vm["theta_acc_deg"]),
                fwhm_ns=float(vm["fwhm_ns"]),
                t_obs_ns=t_obs,
                y_obs_norm=y_noisy[idx],
                sigma_norm=sigma[idx],
                weight=1.0,
            )
        )
    truth = {
        "z_true_nm": data["z_true_nm"],
        "b_hf_true_t": data["b_hf_true_t"],
        "theta_m_true_rad": data["theta_m_true_rad"],
        "phi_m_true_rad": data["phi_m_true_rad"],
        "t0_true_ns": float(data["t0_true_ns"].item()),
        "b2_true": float(data["b2_true"].item()),
        "t_obs_ns": t_obs,
        "y_clean": data["y_clean"],
        "ic_clean": data["ic_clean"],
        "pe_clean": data["pe_clean"],
        "views_meta": views_meta,
    }
    return views, truth


def load_petra_views(cfg: dict, data_txt_override: Optional[str]) -> List[ObservationView]:
    exp = cfg["experiment"]
    pol = str(exp.get("polarization", "pi")).lower()
    e_in = (0.0, 1.0) if pol == "pi" else (1.0, 0.0)
    data_txt = data_txt_override or cfg.get("data_txt")
    if data_txt:
        t_obs, y_norm, sig_norm = load_tof_text_data(
            data_txt,
            t_min_ns=float(exp.get("t_min_ns", 25.0)),
            t_max_ns=float(exp.get("t_max_ns", 150.0)),
        )
        print(f"Loaded {len(t_obs)} experimental TOF points from {data_txt}")
    else:
        ref_path = ROOT / cfg.get("petra_reference_json", "data/petra_2026_04_reference.json")
        ref = load_petra_reference(ref_path)
        t_obs = np.asarray(ref["t_pts_ns"], dtype=np.float64)
        y_raw = np.asarray(ref["y_pts"], dtype=np.float64)
        y_norm = y_raw / y_raw[0]
        sig_norm = 0.015 * np.sqrt(np.maximum(y_norm, 0.1)) * y_norm
        print(f"Loaded built-in 6-point PETRA 2026-04 reference from {ref_path}")

    return [
        ObservationView(
            name=f"PETRA_{pol}_a{exp['alpha_deg']}",
            alpha_deg=float(exp["alpha_deg"]),
            lambda_e_nm=float(exp["lambda_e_nm"]),
            e_in=e_in,
            d_hat_lab=tuple(float(x) for x in exp["d_hat_lab"]),
            theta_acc_deg=float(exp["theta_acc_deg"]),
            fwhm_ns=float(exp["fwhm_ns"]),
            t_obs_ns=t_obs,
            y_obs_norm=y_norm,
            sigma_norm=sig_norm,
            weight=1.0,
        )
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Track 1 Hybrid UDE for Fe-57 Electron-TOF")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--adam-steps", type=int, default=None)
    parser.add_argument("--lbfgs-steps", type=int, default=None)
    parser.add_argument("--data-txt", type=str, default=None, help="Optional experimental Data.txt override")
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        cfg_path = ROOT / args.config
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    tr = cfg["training"]
    seed = int(tr.get("seed", 42))
    torch.manual_seed(seed)
    np.random.seed(seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    out_dir = Path(args.output_dir) if args.output_dir else (ROOT / cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    scenario = cfg["scenario"]
    print(f"=== Training Track 1 Hybrid UDE | scenario={scenario} | device={device} ===", flush=True)

    truth: Optional[Dict[str, object]] = None
    if scenario == "petra_real":
        views = load_petra_views(cfg, args.data_txt)
    else:
        bench_path = ROOT / cfg["benchmark_npz"]
        if not bench_path.is_file():
            raise FileNotFoundError(
                f"Benchmark {bench_path} not found. Run `python scripts/generate_benchmarks.py` first."
            )
        views, truth = load_views_from_benchmark(bench_path)
        print(f"Loaded {len(views)} observation views from {bench_path}", flush=True)

    g = cfg["grid"]
    pn = cfg["profile_net"]
    profile_net = DepthProfileNet(
        z_max_nm=float(g["z_max_nm"]),
        z_surf_scale_nm=float(pn.get("z_surf_scale_nm", 4.0)),
        hidden_dim=int(pn.get("hidden_dim", 32)),
        num_layers=int(pn.get("num_layers", 3)),
        b_hf_bounds=tuple(pn.get("b_hf_bounds", [0.0, 42.0])),
        b_hf_init=float(pn.get("b_hf_init", 33.0)),
        theta_init_deg=float(pn.get("theta_init_deg", 90.0)),
        phi_init_deg=float(pn.get("phi_init_deg", 45.0)),
        learn_b_hf=bool(pn.get("learn_b_hf", True)),
        learn_theta=bool(pn.get("learn_theta", False)),
        learn_phi=bool(pn.get("learn_phi", False)),
        learn_t0=bool(pn.get("learn_t0", False)),
        t0_init_ns=float(pn.get("t0_init_ns", 0.0)),
        t0_bounds_ns=tuple(pn.get("t0_bounds_ns", [-10.0, 10.0])),
        learn_b2=bool(pn.get("learn_b2", False)),
        b2_init=float(pn.get("b2_init", 0.05)),
        b2_bounds=tuple(pn.get("b2_bounds", [-0.10, 0.25])),
        learn_gamma_spin=bool(pn.get("learn_gamma_spin", False)),
        gamma_spin_init=float(pn.get("gamma_spin_init", 0.0)),
        gamma_spin_max=float(pn.get("gamma_spin_max", 1.0)),
    ).to(device)

    model = StratifiedGrazingSlabUDE(
        profile_net=profile_net,
        z_max_nm=float(g["z_max_nm"]),
        nz=int(g["nz"]),
        z_power=float(g.get("z_power", 1.6)),
        dt_ns=float(g.get("dt_ns", 0.25)),
        n_fft=int(g.get("n_fft", 8192)),
        t_end_ns=float(g.get("t_end_ns", 185.0)),
        use_isotropic_prop=bool(g.get("use_isotropic_prop", False)),
    ).to(device)

    adam_steps = args.adam_steps if args.adam_steps is not None else int(tr.get("adam_steps", 400))
    lbfgs_steps = args.lbfgs_steps if args.lbfgs_steps is not None else int(tr.get("lbfgs_steps", 80))
    lambda_tv = float(tr.get("lambda_tv", 1e-3))
    log_w = float(tr.get("log_weight", 1.0))
    lin_w = float(tr.get("lin_weight", 0.25))
    log_every = int(tr.get("log_every", 25))

    history = {"step": [], "stage": [], "total_loss": [], "data_loss": [], "tv_loss": []}
    t_start = time.perf_counter()

    # Stage 1: AdamW warmup
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(tr.get("adam_lr", 1e-2)), weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, adam_steps), eta_min=5e-4)

    for step in range(1, adam_steps + 1):
        optimizer.zero_grad()
        loss, info = model.compute_multiview_loss(views, lambda_tv=lambda_tv, log_weight=log_w, lin_weight=lin_w)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        scheduler.step()

        history["step"].append(step)
        history["stage"].append("adamw")
        history["total_loss"].append(info["total_loss"])
        history["data_loss"].append(info["data_loss"])
        history["tv_loss"].append(info["tv_loss"])

        if step == 1 or step % log_every == 0 or step == adam_steps:
            t0_v, b2_v, gam_v = [float(x.detach().cpu().item()) for x in profile_net.get_scalars()]
            print(
                f"[AdamW {step:4d}/{adam_steps}] loss={info['total_loss']:.4e} "
                f"(data={info['data_loss']:.4e}, tv={info['tv_loss']:.3e}) | "
                f"t0={t0_v:+.2f} ns, b2={b2_v:.4f}, gam={gam_v:.4f}",
                flush=True,
            )

    # Stage 2: L-BFGS second-order refinement
    if lbfgs_steps > 0:
        print(f"\n--- Switching to L-BFGS refinement ({lbfgs_steps} steps) ---", flush=True)
        lbfgs = torch.optim.LBFGS(
            model.parameters(),
            lr=float(tr.get("lbfgs_lr", 0.5)),
            max_iter=lbfgs_steps,
            history_size=30,
            line_search_fn="strong_wolfe",
        )
        lbfgs_counter = [0]

        def _closure() -> torch.Tensor:
            lbfgs.zero_grad()
            loss, info = model.compute_multiview_loss(views, lambda_tv=lambda_tv, log_weight=log_w, lin_weight=lin_w)
            loss.backward()
            lbfgs_counter[0] += 1
            history["step"].append(adam_steps + lbfgs_counter[0])
            history["stage"].append("lbfgs")
            history["total_loss"].append(info["total_loss"])
            history["data_loss"].append(info["data_loss"])
            history["tv_loss"].append(info["tv_loss"])
            if lbfgs_counter[0] % max(1, log_every // 2) == 0:
                print(
                    f"[L-BFGS eval {lbfgs_counter[0]:4d}] loss={info['total_loss']:.4e} "
                    f"(data={info['data_loss']:.4e}, tv={info['tv_loss']:.3e})",
                    flush=True,
                )
            return loss

        lbfgs.step(_closure)

    wall_s = time.perf_counter() - t_start
    print(f"\nTraining finished in {wall_s:.1f} s.", flush=True)

    # Save PyTorch checkpoint
    torch.save(
        {
            "config": cfg,
            "state_dict": model.state_dict(),
            "history": history,
            "wall_seconds": wall_s,
        },
        out_dir / "model_checkpoint.pt",
    )

    # -----------------------------------------------------------------------
    # INDEPENDENT BLIND VERIFICATION (decoupled fine-grid NumPy/SciPy solver)
    # -----------------------------------------------------------------------
    print("\n=== Running Independent Blind Verification (NumPy/SciPy fine grid nz=48, dt=0.10 ns) ===", flush=True)
    _, z_fine_um, dz_fine_um = build_depth_grid(z_max_nm=float(g["z_max_nm"]), nz=48, power=float(g.get("z_power", 1.6)))
    z_fine_nm = z_fine_um * 1e3

    with torch.no_grad():
        z_fine_t = torch.tensor(z_fine_nm, dtype=torch.float64, device=device)
        b_pred_t, th_pred_t, ph_pred_t = profile_net(z_fine_t)
        t0_pred, b2_pred, gam_pred = [float(x.cpu().item()) for x in profile_net.get_scalars()]
        b_pred = b_pred_t.cpu().numpy()
        th_pred = th_pred_t.cpu().numpy()
        ph_pred = ph_pred_t.cpu().numpy()

    blind_preds = []
    for v in views:
        sim_b = solve_stratified_grazing_slab_numpy(
            alpha_deg=v.alpha_deg,
            lambda_e_nm_list=[v.lambda_e_nm],
            b_hf_z_t=b_pred,
            theta_m_z_rad=th_pred,
            phi_m_z_rad=ph_pred,
            z_mid_um=z_fine_um,
            dz_um=dz_fine_um,
            e_in=v.e_in,
            d_hat_lab=v.d_hat_lab,
            b2_eff=b2_pred,
            theta_acc_deg=v.theta_acc_deg,
            fwhm_ns=v.fwhm_ns,
            gamma_spin=gam_pred,
            dt_ns=0.10,
            n_fft=32768,
            t_end_ns=190.0,
            use_isotropic_prop=bool(g.get("use_isotropic_prop", False)),
        )
        tot_at = np.interp(v.t_obs_ns - t0_pred, sim_b.t_ns, sim_b.tot_by_lambda[v.lambda_e_nm])
        ic_at = np.interp(v.t_obs_ns - t0_pred, sim_b.t_ns, sim_b.ic_by_lambda[v.lambda_e_nm])
        pe_at = np.interp(v.t_obs_ns - t0_pred, sim_b.t_ns, sim_b.pe_by_lambda[v.lambda_e_nm])
        s0 = float(tot_at[0])
        blind_preds.append(
            {
                "view": v,
                "tot_norm": tot_at / s0,
                "ic_norm": ic_at / s0,
                "pe_norm": pe_at / s0,
                "sim": sim_b,
            }
        )

    summary: Dict[str, object] = {
        "scenario": scenario,
        "device": str(device),
        "wall_seconds": wall_s,
        "final_loss": history["total_loss"][-1],
        "learned_scalars": {"t0_ns": t0_pred, "b2_eff": b2_pred, "gamma_spin": gam_pred},
        "view_blind_rel_rmse_pct": {},
    }

    for bp in blind_preds:
        v = bp["view"]
        rel_rmse = float(np.sqrt(np.mean(((bp["tot_norm"] - v.y_obs_norm) / v.y_obs_norm) ** 2)) * 100.0)
        summary["view_blind_rel_rmse_pct"][v.name] = rel_rmse
        print(f"  Blind verify [{v.name:<18}]: rel RMSE vs obs = {rel_rmse:.2f}%", flush=True)

    if truth is not None:
        # Interpolate predicted profile onto truth grid for exact metrics
        z_t = truth["z_true_nm"]
        b_on_t = np.interp(z_t, z_fine_nm, b_pred)
        th_on_t = np.interp(z_t, z_fine_nm, np.degrees(th_pred))
        ph_on_t = np.interp(z_t, z_fine_nm, np.degrees(ph_pred))
        summary["profile_metrics"] = {
            "B_hf_T": profile_reconstruction_metrics(z_t, truth["b_hf_true_t"], b_on_t, weight_lambda_nm=15.0),
            "theta_M_deg": profile_reconstruction_metrics(z_t, np.degrees(truth["theta_m_true_rad"]), th_on_t, weight_lambda_nm=15.0),
            "phi_M_deg": profile_reconstruction_metrics(z_t, np.degrees(truth["phi_m_true_rad"]), ph_on_t, weight_lambda_nm=15.0),
            "t0_err_ns": float(t0_pred - truth["t0_true_ns"]),
            "b2_err": float(b2_pred - truth["b2_true"]),
        }
        print(f"  Profile B_hf RMSE (weighted 15 nm): {summary['profile_metrics']['B_hf_T']['weighted_rmse']:.2f} T")
        print(f"  Profile theta_M RMSE (w15 nm):      {summary['profile_metrics']['theta_M_deg']['weighted_rmse']:.2f} deg")
        print(f"  Profile phi_M RMSE (w15 nm):        {summary['profile_metrics']['phi_M_deg']['weighted_rmse']:.2f} deg")
        print(f"  t0_pred={t0_pred:+.2f} ns (true {truth['t0_true_ns']:+.2f}), b2_pred={b2_pred:.4f} (true {truth['b2_true']:.4f})")
    else:
        ev = eval_petra_metrics(blind_preds[0]["sim"].t_ns, blind_preds[0]["sim"].tot_by_lambda[views[0].lambda_e_nm], t0_shift=t0_pred)
        if ev is not None:
            summary["petra_blind_metrics"] = {
                "tau25_150_ns": ev["tau25_150_ns"],
                "sw11_mean_ns": ev["sw11_mean_ns"],
                "n_rising": ev["n_rising"],
                "rms_loc_ns": ev["rms_loc_ns"],
                "rms_counts_pct": ev["rms_counts_pct"],
            }
            print(
                f"  PETRA blind metrics: tau25={ev['tau25_150_ns']:.2f} ns, "
                f"<tau_11>={ev['sw11_mean_ns']:.2f} ns, RMS_loc={ev['rms_loc_ns']:.1f} ns, cnt={ev['rms_counts_pct']:.2f}%"
            )

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Save 2x2 publication-quality diagnostic figure
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.4), dpi=220)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.90, bottom=0.08, wspace=0.24, hspace=0.33)

    # (a) Training loss curve
    ax = axes[0, 0]
    ax.plot(history["step"], history["total_loss"], color="#1f78b4", lw=2.0, label="Total loss")
    ax.plot(history["step"], history["data_loss"], "--", color="#33a02c", lw=1.4, label="Data loss")
    ax.axvline(adam_steps, color="#e31a1c", ls=":", lw=1.2, label="AdamW -> L-BFGS")
    ax.set_yscale("log")
    ax.set_xlabel("Optimization iteration")
    ax.set_ylabel("Loss")
    ax.set_title("(a) Hybrid UDE Convergence (AdamW -> L-BFGS)")
    ax.grid(True, which="both", ls=":", alpha=0.35)
    ax.legend(fontsize=8.0)

    # (b) Reconstructed continuous depth profile(s)
    ax = axes[0, 1]
    if pn.get("learn_b_hf", True):
        ax.plot(z_fine_nm, b_pred, "-", color="#d95f02", lw=2.3, label=r"UDE reconstructed $B_{\rm hf}(z)$")
        if truth is not None:
            ax.plot(truth["z_true_nm"], truth["b_hf_true_t"], "--", color="#1f78b4", lw=2.0, label=r"Ground truth $B_{\rm hf}(z)$")
        ax.set_ylabel(r"Hyperfine field $B_{\rm hf}(z)$ (T)")
    else:
        ax.plot(z_fine_nm, np.degrees(th_pred), "-", color="#b2182b", lw=2.2, label=r"UDE $\theta_M(z)$")
        ax.plot(z_fine_nm, np.degrees(ph_pred), "-", color="#2166ac", lw=2.2, label=r"UDE $\phi_M(z)$")
        if truth is not None:
            ax.plot(truth["z_true_nm"], np.degrees(truth["theta_m_true_rad"]), "--", color="#b2182b", alpha=0.7, lw=1.8, label=r"True $\theta_M(z)$")
            ax.plot(truth["z_true_nm"], np.degrees(truth["phi_m_true_rad"]), "--", color="#2166ac", alpha=0.7, lw=1.8, label=r"True $\phi_M(z)$")
        ax.set_ylabel("Magnetization angle (deg)")
    ax.set_xlim(0, min(35.0, float(g["z_max_nm"])))
    ax.set_xlabel("Depth $z$ (nm)")
    ax.set_title("(b) Continuous Depth-Profile Reconstruction")
    ax.grid(True, ls=":", alpha=0.35)
    ax.legend(fontsize=8.0)

    # (c) Independent blind-verification TOF curves
    ax = axes[1, 0]
    cols = ["#d95f02", "#1b9e77", "#7570b3", "#e7298a"]
    for idx, bp in enumerate(blind_preds[:4]):
        v = bp["view"]
        c = cols[idx % len(cols)]
        ax.scatter(v.t_obs_ns[:: max(1, len(v.t_obs_ns) // 30)], v.y_obs_norm[:: max(1, len(v.t_obs_ns) // 30)], color=c, s=16, alpha=0.7)
        ax.plot(v.t_obs_ns, bp["tot_norm"], color=c, lw=1.9, label=f"{v.name} (blind)")
    ax.set_yscale("log")
    ax.set_xlabel("Detector time $t$ (ns)")
    ax.set_ylabel("Normalized TOF rate")
    ax.set_title("(c) Independent NumPy Blind Verification of TOF Fits")
    ax.grid(True, which="both", ls=":", alpha=0.30)
    ax.legend(fontsize=7.6, loc="lower left")

    # (d) Hidden physical decomposition: C_IC(t) vs C_PE(t)
    ax = axes[1, 1]
    bp0 = blind_preds[0]
    t0_obs = bp0["view"].t_obs_ns
    ax.plot(t0_obs, bp0["tot_norm"], color="#222222", lw=2.0, label="Total (blind UDE)")
    ax.plot(t0_obs, bp0["ic_norm"], "-", color="#1f78b4", lw=2.0, label="Reconstructed hidden IC")
    ax.plot(t0_obs, bp0["pe_norm"], "-", color="#e31a1c", lw=2.0, label="Reconstructed hidden delayed PE")
    if truth is not None:
        ax.plot(t0_obs, truth["ic_clean"][0], "--", color="#1f78b4", alpha=0.7, lw=1.4, label="True hidden IC")
        ax.plot(t0_obs, truth["pe_clean"][0], "--", color="#e31a1c", alpha=0.7, lw=1.4, label="True hidden PE")
    ax.set_yscale("log")
    ax.set_xlabel("Detector time $t$ (ns)")
    ax.set_ylabel("Normalized channel rate")
    ax.set_title(f"(d) Hidden IC vs. PE Separation ({bp0['view'].name})")
    ax.grid(True, which="both", ls=":", alpha=0.30)
    ax.legend(fontsize=7.5, loc="lower left")

    fig.suptitle(f"Fe-57 Hybrid UDE Results & Blind Verification ({scenario})", fontsize=12.0, fontweight="bold", y=0.965)
    out_png = out_dir / "ude_results.png"
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    print(f"Saved results & diagnostic plot -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
