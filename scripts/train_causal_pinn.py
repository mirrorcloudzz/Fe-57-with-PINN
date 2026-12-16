"""Full GPU Training Script for Track 2 (1A/1B): 1D SVEA/RWA Maxwell-Bloch-Lindblad Causal-PINN.

Trains `MBLCausalPINN` with:
  - Multi-scale Fourier Feature Embedding
  - Exact Cholesky PSD/trace-1 density-matrix hard constraint
  - Exact IC (tau=0) and incident-pulse BC (z=0) hard embedding
  - Wang et al. causal temporal weighting
  - Two-stage AdamW -> chunked L-BFGS optimization
  - Crash-safe periodic checkpointing (atomic save + rolling backup + `--resume`)
Followed by INDEPENDENT BLIND VERIFICATION against `fe57_pinn.physics_numpy.solve_1d_mbl_moc_numpy`.

Example usage on GPU machine:
  python scripts/train_causal_pinn.py --config configs/pinn_1d_mbl.yaml --resume
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from fe57_pinn.causal_pinn_torch import MBLCausalPINN
from fe57_pinn.checkpoint import (
    InterruptGuard,
    PeriodicCheckpointer,
    atomic_torch_save,
    atomic_write_json,
    resolve_and_load_checkpoint,
    restore_rng_state,
)
from fe57_pinn.physics_numpy import solve_1d_mbl_moc_numpy


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Track 2 1D MBL Causal-PINN")
    parser.add_argument("--config", type=str, default="configs/pinn_1d_mbl.yaml")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--adam-steps", type=int, default=None)
    parser.add_argument("--lbfgs-steps", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument(
        "--resume",
        nargs="?",
        const="auto",
        default=None,
        help="Resume from checkpoint ('auto' or 'latest' loads checkpoint_latest.pt with backup fallback, or pass explicit .pt path).",
    )
    parser.add_argument("--save-every-steps", type=int, default=None, help="Save periodic checkpoint every N AdamW steps")
    parser.add_argument("--save-every-sec", type=float, default=None, help="Save periodic checkpoint every T wall seconds (default 120s)")
    parser.add_argument("--lbfgs-chunk-size", type=int, default=None, help="Iterations per resumable L-BFGS chunk (default 25)")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        cfg_path = ROOT / args.config
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    ph = cfg["physics"]
    md = cfg["model"]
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

    tau_max = float(ph["tau_max"])
    xi = float(ph["xi"])
    mu_e_l = float(ph["mu_e_l"])
    gamma_rad = float(ph["gamma_rad"])
    gamma_deph = float(ph["gamma_deph"])
    delta_const = float(ph["delta_const"])
    area_pi = float(ph["pulse_area_pi"])
    t_center = float(ph["pulse_center"])
    t_sig = float(ph["pulse_sigma"])
    amp = (area_pi * math.pi) / (math.sqrt(2.0 * math.pi) * t_sig)

    def omega_in_torch(tau_t: torch.Tensor):
        re = amp * torch.exp(-0.5 * ((tau_t - t_center) / t_sig) ** 2)
        return re, torch.zeros_like(re)

    def omega_in_numpy(tau_np: np.ndarray):
        return amp * np.exp(-0.5 * ((tau_np - t_center) / t_sig) ** 2)

    print(
        f"=== Training Track 2 Causal-PINN (1D MBL) | area={area_pi:.2f}*pi, xi={xi:.1f} | device={device} ===",
        flush=True,
    )

    model = MBLCausalPINN(
        tau_max=tau_max,
        hidden_dim=int(md.get("hidden_dim", 96)),
        num_layers=int(md.get("num_layers", 4)),
        num_fourier=int(md.get("num_fourier", 48)),
        fourier_scales=tuple(float(s) for s in md.get("fourier_scales", [0.5, 2.0, 6.0])),
        tau_ic_scale=float(md.get("tau_ic_scale", 0.05)),
        learn_delta_z=bool(md.get("learn_delta_z", False)),
    ).to(device)

    adam_steps = args.adam_steps if args.adam_steps is not None else int(tr.get("adam_steps", 4000))
    lbfgs_steps = args.lbfgs_steps if args.lbfgs_steps is not None else int(tr.get("lbfgs_steps", 300))
    n_colloc = int(tr.get("n_colloc", 4096))
    n_chunks = int(tr.get("num_time_chunks", 16))
    causal_eps = float(tr.get("causal_eps", 2.0))
    log_every = int(tr.get("log_every", 250))
    save_every_steps = (
        args.save_every_steps
        if args.save_every_steps is not None
        else int(tr.get("save_every_steps", min(250, max(1, adam_steps))))
    )
    save_every_sec = (
        args.save_every_sec
        if args.save_every_sec is not None
        else float(tr.get("save_every_sec", 120.0))
    )
    lbfgs_chunk_size = (
        args.lbfgs_chunk_size
        if args.lbfgs_chunk_size is not None
        else int(tr.get("lbfgs_chunk_size", 25))
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=float(tr.get("adam_lr", 1e-3)), weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, adam_steps), eta_min=5e-5)
    lbfgs = torch.optim.LBFGS(
        trainable_params,
        lr=float(tr.get("lbfgs_lr", 0.5)),
        max_iter=max(1, lbfgs_chunk_size),
        history_size=50,
        line_search_fn="strong_wolfe",
    )

    history = {"step": [], "causal_loss": [], "raw_pde_loss": [], "min_causal_w": []}
    start_adam_step = 0
    lbfgs_iter_done = 0
    elapsed_prior_s = 0.0
    initial_best_loss = float("inf")
    lbfgs_eval_count = 0

    ckpt = resolve_and_load_checkpoint(args.resume, out_dir=out_dir, map_location=device)
    if ckpt is not None:
        model.load_state_dict(ckpt["state_dict"])
        start_adam_step = int(ckpt.get("adam_step", 0))
        lbfgs_iter_done = int(ckpt.get("lbfgs_iter", 0))
        elapsed_prior_s = float(ckpt.get("wall_seconds", 0.0))
        initial_best_loss = float(ckpt.get("best_loss", float("inf")))
        saved_hist = ckpt.get("history")
        if isinstance(saved_hist, dict):
            for k in history:
                if k in saved_hist:
                    history[k] = list(saved_hist[k])
        lbfgs_eval_count = max(0, len(history["step"]) - start_adam_step)

        if "adam_optimizer_state_dict" in ckpt and ckpt["adam_optimizer_state_dict"] is not None:
            try:
                opt.load_state_dict(ckpt["adam_optimizer_state_dict"])
            except Exception as exc:
                print(f"[Resume] Warning: could not restore AdamW state ({exc}); continuing.", flush=True)
        if "adam_scheduler_state_dict" in ckpt and ckpt["adam_scheduler_state_dict"] is not None:
            try:
                sched.load_state_dict(ckpt["adam_scheduler_state_dict"])
                sched.T_max = max(1, adam_steps)
            except Exception as exc:
                print(f"[Resume] Warning: could not restore LR scheduler ({exc}); continuing.", flush=True)
        if "lbfgs_optimizer_state_dict" in ckpt and ckpt["lbfgs_optimizer_state_dict"] is not None:
            try:
                lbfgs.load_state_dict(ckpt["lbfgs_optimizer_state_dict"])
            except Exception as exc:
                print(f"[Resume] Warning: could not restore L-BFGS state ({exc}); resetting L-BFGS history.", flush=True)
        restore_rng_state(ckpt.get("rng_state"))
        print(
            f"[Resume] Continuing from stage={ckpt.get('stage', 'unknown')} "
            f"(adam={start_adam_step}/{adam_steps}, lbfgs={lbfgs_iter_done}/{lbfgs_steps}, "
            f"prior_wall={elapsed_prior_s:.1f}s, best_raw_pde={initial_best_loss:.4e})",
            flush=True,
        )

    resume_cmd = f"python scripts/train_causal_pinn.py --config {args.config} --output-dir {out_dir} --resume auto"
    if args.adam_steps is not None:
        resume_cmd += f" --adam-steps {args.adam_steps}"
    if args.lbfgs_steps is not None:
        resume_cmd += f" --lbfgs-steps {args.lbfgs_steps}"

    checkpointer = PeriodicCheckpointer(
        out_dir=out_dir,
        save_every_steps=save_every_steps,
        save_every_sec=save_every_sec,
        resume_cmd=resume_cmd,
        initial_best_loss=initial_best_loss,
    )

    t0 = time.perf_counter()

    def _elapsed_wall() -> float:
        return elapsed_prior_s + (time.perf_counter() - t0)

    def _build_payload():
        return {
            "config": cfg,
            "state_dict": model.state_dict(),
            "adam_optimizer_state_dict": opt.state_dict(),
            "adam_scheduler_state_dict": sched.state_dict(),
            "lbfgs_optimizer_state_dict": lbfgs.state_dict(),
            "history": history,
        }

    current_adam_step = start_adam_step
    last_raw_loss = history["raw_pde_loss"][-1] if history["raw_pde_loss"] else float("inf")

    with InterruptGuard() as guard:
        for step in range(start_adam_step + 1, adam_steps + 1):
            # Stratified random sampling along tau so every causal chunk is well populated
            z_c = torch.rand(n_colloc, 1, device=device, requires_grad=True)
            tau_c = (tau_max * torch.rand(n_colloc, 1, device=device)).requires_grad_(True)

            opt.zero_grad()
            loss, info = model.causal_pde_loss(
                z_c, tau_c, omega_in_torch,
                xi=xi, mu_e_l=mu_e_l, delta_const=delta_const,
                gamma_rad=gamma_rad, gamma_deph=gamma_deph,
                num_time_chunks=n_chunks, causal_eps=causal_eps,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=5.0)
            opt.step()
            sched.step()

            current_adam_step = step
            last_raw_loss = info["raw_pde_loss"]
            history["step"].append(step)
            history["causal_loss"].append(info["causal_loss"])
            history["raw_pde_loss"].append(info["raw_pde_loss"])
            history["min_causal_w"].append(info["min_causal_weight"])

            if step == 1 or step % log_every == 0 or step == adam_steps:
                print(
                    f"[AdamW {step:5d}/{adam_steps}] causal={info['causal_loss']:.3e} "
                    f"| raw_pde={info['raw_pde_loss']:.3e} | min_w={info['min_causal_weight']:.3f}",
                    flush=True,
                )

            if guard.interrupted:
                checkpointer.save(
                    _build_payload(),
                    metric_loss=last_raw_loss,
                    status="interrupted",
                    stage="adamw",
                    adam_step=current_adam_step,
                    adam_total=adam_steps,
                    lbfgs_iter=lbfgs_iter_done,
                    lbfgs_total=lbfgs_steps,
                    elapsed_wall_s=_elapsed_wall(),
                )
                print(f"[Interrupted] Resume anytime with:\n  {resume_cmd}", flush=True)
                sys.exit(130)

            if checkpointer.should_save(step, force=(step == adam_steps)):
                checkpointer.save(
                    _build_payload(),
                    metric_loss=last_raw_loss,
                    status="running",
                    stage="adamw",
                    adam_step=current_adam_step,
                    adam_total=adam_steps,
                    lbfgs_iter=lbfgs_iter_done,
                    lbfgs_total=lbfgs_steps,
                    elapsed_wall_s=_elapsed_wall(),
                )

        # Fixed dense grid collocation batch for chunked resumable L-BFGS polish
        if lbfgs_steps > 0 and lbfgs_iter_done < lbfgs_steps:
            print(
                f"\n--- Switching to chunked L-BFGS refinement "
                f"({lbfgs_iter_done} -> {lbfgs_steps} iters, chunk={lbfgs_chunk_size}) ---",
                flush=True,
            )
            zg_1d = torch.linspace(0.0, 1.0, 48, device=device)
            tg_1d = torch.linspace(0.0, tau_max, 96, device=device)
            Z_m, T_m = torch.meshgrid(zg_1d, tg_1d, indexing="ij")
            z_fix = Z_m.reshape(-1, 1).detach().requires_grad_(True)
            t_fix = T_m.reshape(-1, 1).detach().requires_grad_(True)
            first_param = trainable_params[0]

            while lbfgs_iter_done < lbfgs_steps:
                chunk = min(lbfgs_chunk_size, lbfgs_steps - lbfgs_iter_done)
                max_eval_chunk = max(chunk * 5, chunk + 4)
                lbfgs.param_groups[0]["max_iter"] = chunk
                lbfgs.param_groups[0]["max_eval"] = max_eval_chunk

                prev_state_iter = int(lbfgs.state[first_param].get("n_iter", 0))
                chunk_evals = [0]
                chunk_last_info = {}

                def _closure() -> torch.Tensor:
                    nonlocal lbfgs_eval_count
                    lbfgs.zero_grad()
                    loss, info = model.causal_pde_loss(
                        z_fix, t_fix, omega_in_torch,
                        xi=xi, mu_e_l=mu_e_l, delta_const=delta_const,
                        gamma_rad=gamma_rad, gamma_deph=gamma_deph,
                        num_time_chunks=n_chunks, causal_eps=causal_eps,
                    )
                    loss.backward()
                    lbfgs_eval_count += 1
                    chunk_evals[0] += 1
                    chunk_last_info.update(info)
                    history["step"].append(adam_steps + lbfgs_eval_count)
                    history["causal_loss"].append(info["causal_loss"])
                    history["raw_pde_loss"].append(info["raw_pde_loss"])
                    history["min_causal_w"].append(info["min_causal_weight"])
                    if lbfgs_eval_count % 50 == 0:
                        print(
                            f"[L-BFGS eval {lbfgs_eval_count:4d}] causal={info['causal_loss']:.3e} "
                            f"| raw_pde={info['raw_pde_loss']:.3e} | min_w={info['min_causal_weight']:.3f}",
                            flush=True,
                        )
                    return loss

                lbfgs.step(_closure)
                new_state_iter = int(lbfgs.state[first_param].get("n_iter", prev_state_iter + chunk))
                delta_iter = max(0, new_state_iter - prev_state_iter)
                if "raw_pde_loss" in chunk_last_info:
                    last_raw_loss = chunk_last_info["raw_pde_loss"]

                converged_early = (chunk_evals[0] <= 1) or (delta_iter < chunk and chunk_evals[0] < max_eval_chunk)
                if converged_early:
                    lbfgs_iter_done = lbfgs_steps
                    print(
                        f"  [L-BFGS converged early after +{delta_iter} iters] raw_pde={last_raw_loss:.3e}",
                        flush=True,
                    )
                else:
                    lbfgs_iter_done = min(lbfgs_steps, lbfgs_iter_done + delta_iter)

                if guard.interrupted:
                    checkpointer.save(
                        _build_payload(),
                        metric_loss=last_raw_loss,
                        status="interrupted",
                        stage="lbfgs",
                        adam_step=current_adam_step,
                        adam_total=adam_steps,
                        lbfgs_iter=lbfgs_iter_done,
                        lbfgs_total=lbfgs_steps,
                        elapsed_wall_s=_elapsed_wall(),
                    )
                    print(f"[Interrupted] Resume anytime with:\n  {resume_cmd}", flush=True)
                    sys.exit(130)

                checkpointer.save(
                    _build_payload(),
                    metric_loss=last_raw_loss,
                    status="running",
                    stage="lbfgs",
                    adam_step=current_adam_step,
                    adam_total=adam_steps,
                    lbfgs_iter=lbfgs_iter_done,
                    lbfgs_total=lbfgs_steps,
                    elapsed_wall_s=_elapsed_wall(),
                )
                if converged_early:
                    break

    wall_s = _elapsed_wall()
    print(f"\nTraining finished in {wall_s:.1f} s.", flush=True)
    final_payload = _build_payload()
    final_payload["wall_seconds"] = wall_s
    checkpointer.save(
        final_payload,
        metric_loss=last_raw_loss,
        status="completed",
        stage="completed",
        adam_step=current_adam_step,
        adam_total=adam_steps,
        lbfgs_iter=lbfgs_iter_done,
        lbfgs_total=lbfgs_steps,
        elapsed_wall_s=wall_s,
    )
    atomic_torch_save(final_payload, out_dir / "pinn_checkpoint.pt")

    # Independent blind verification vs Method-of-Characteristics NumPy solver
    print("\n=== Running Independent Blind Verification (NumPy MoC solver) ===", flush=True)
    z_eval = np.linspace(0.0, 1.0, 61)
    tau_eval = np.linspace(0.0, tau_max, 401)
    ref = solve_1d_mbl_moc_numpy(
        z_eval, tau_eval, omega_in_numpy,
        xi=xi, mu_e_l=mu_e_l,
        delta_z=np.full_like(z_eval, delta_const),
        gamma_rad=gamma_rad, gamma_deph=gamma_deph,
    )

    Z_e, T_e = np.meshgrid(z_eval, tau_eval, indexing="ij")
    with torch.no_grad():
        z_in = torch.tensor(Z_e.reshape(-1, 1), dtype=torch.float32, device=device)
        t_in = torch.tensor(T_e.reshape(-1, 1), dtype=torch.float32, device=device)
        pred = model.forward_fields(z_in, t_in, omega_in_torch)
        om_p = (pred["omega_re"].cpu().numpy() + 1j * pred["omega_im"].cpu().numpy()).reshape(Z_e.shape)
        ee_p = pred["rho_ee"].cpu().numpy().reshape(Z_e.shape)
        gg_p = pred["rho_gg"].cpu().numpy().reshape(Z_e.shape)
        eg_p = (pred["rho_eg_re"].cpu().numpy() + 1j * pred["rho_eg_im"].cpu().numpy()).reshape(Z_e.shape)

    om_rel_l2 = float(np.linalg.norm(om_p - ref["omega"]) / np.linalg.norm(ref["omega"]))
    ee_rmse = float(np.sqrt(np.mean((ee_p - ref["rho_ee"]) ** 2)))
    tr_err = float(np.max(np.abs(gg_p + ee_p - 1.0)))
    min_det = float(np.min(gg_p * ee_p - np.abs(eg_p) ** 2))
    print(f"  Blind verify Omega(z,tau) rel L2:  {om_rel_l2:.3e}")
    print(f"  Blind verify rho_ee(z,tau) RMSE:   {ee_rmse:.3e}")
    print(f"  Cholesky hard checks: max|Tr-1|={tr_err:.2e}, min det(rho)={min_det:.2e}")

    summary = {
        "device": str(device),
        "wall_seconds": wall_s,
        "final_raw_pde_loss": history["raw_pde_loss"][-1],
        "final_min_causal_w": history["min_causal_w"][-1],
        "blind_omega_rel_l2": om_rel_l2,
        "blind_rho_ee_rmse": ee_rmse,
        "max_trace_err": tr_err,
        "min_rho_det": min_det,
    }
    atomic_write_json(out_dir / "summary.json", summary)

    # 2x2 diagnostic figure
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.2), dpi=220)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.90, bottom=0.08, wspace=0.25, hspace=0.33)

    ax = axes[0, 0]
    ax.plot(history["step"], history["raw_pde_loss"], color="#1f78b4", lw=1.8, label="Raw PDE loss")
    ax.plot(history["step"], history["causal_loss"], "--", color="#d95f02", lw=1.5, label="Causal loss")
    ax.axvline(adam_steps, color="#e31a1c", ls=":", lw=1.2, label="AdamW -> L-BFGS")
    ax.set_yscale("log")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("PDE Residual")
    ax.set_title("(a) Causal-PINN Convergence")
    ax.grid(True, which="both", ls=":", alpha=0.35)
    ax.legend(fontsize=8.0)

    ax = axes[0, 1]
    ax.plot(tau_eval, np.abs(ref["omega"][-1]) ** 2, "-", color="#1f78b4", lw=2.2, label="Independent MoC |Omega(1,tau)|^2")
    ax.plot(tau_eval, np.abs(om_p[-1]) ** 2, "--", color="#d95f02", lw=2.0, label="Causal-PINN |Omega(1,tau)|^2")
    ax.set_xlabel(r"Retarded time $\tau = t/\tau_0$")
    ax.set_ylabel(r"Transmitted intensity $|\Omega(1, \tau)|^2$")
    ax.set_title(f"(b) Exit Field Match (rel L2 = {om_rel_l2:.2e})")
    ax.grid(True, ls=":", alpha=0.35)
    ax.legend(fontsize=8.0)

    ax = axes[1, 0]
    im1 = ax.imshow(
        ee_p, aspect="auto", origin="lower", extent=[0, tau_max, 0, 1], cmap="inferno", vmin=0.0, vmax=max(0.05, float(np.max(ref["rho_ee"])))
    )
    fig.colorbar(im1, ax=ax, label=r"$\rho_{ee}(z, \tau)$")
    ax.set_xlabel(r"Retarded time $\tau$")
    ax.set_ylabel(r"Depth $\tilde z$")
    ax.set_title("(c) Causal-PINN Excited Population $\\rho_{ee}(z, \\tau)$")

    ax = axes[1, 1]
    im2 = ax.imshow(np.abs(ee_p - ref["rho_ee"]), aspect="auto", origin="lower", extent=[0, tau_max, 0, 1], cmap="viridis")
    fig.colorbar(im2, ax=ax, label=r"$|\rho_{ee}^{\rm PINN} - \rho_{ee}^{\rm MoC}|$")
    ax.set_xlabel(r"Retarded time $\tau$")
    ax.set_ylabel(r"Depth $\tilde z$")
    ax.set_title(f"(d) Absolute Error vs. Independent MoC (RMSE={ee_rmse:.2e})")

    fig.suptitle(
        f"Track 2 PI-MBL Causal-PINN + Cholesky Verification (Area={area_pi:.2f} pi, xi={xi:.1f})",
        fontsize=12.0,
        fontweight="bold",
        y=0.965,
    )
    fig.savefig(out_dir / "causal_pinn_results.png", dpi=220)
    plt.close(fig)
    print(f"Saved results & plot -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
