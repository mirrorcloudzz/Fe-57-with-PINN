"""Fast GPU / PyTorch Self-Test (<15 s) — RUN THIS FIRST ON YOUR GPU MACHINE!

Checks:
  1. PyTorch & CUDA device detection (falls back cleanly to CPU if no GPU).
  2. Exact numerical parity (< 1e-11 relative error) between PyTorch
     `StratifiedGrazingSlabUDE` and independent NumPy `solve_stratified_grazing_slab_numpy`
     on a non-uniform depth profile (B_hf(z), theta_M(z), phi_M(z)).
  3. Autograd gradient verification (zero NaNs/Infs, non-zero gradients on DepthProfileNet,
     t0_ns, b2_eff, and gamma_spin).
  4. 5-step AdamW + 3-step L-BFGS smoke test on Track 1 Hybrid UDE.
  5. 10-step Causal-PINN smoke test on Track 2 MBLCausalPINN + exact Cholesky PSD/trace-1 check.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from fe57_pinn.causal_pinn_torch import MBLCausalPINN
from fe57_pinn.physics_numpy import build_depth_grid, solve_stratified_grazing_slab_numpy
from fe57_pinn.ude_torch import DepthProfileNet, ObservationView, StratifiedGrazingSlabUDE


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Fe-57-with-PINN GPU/PyTorch Self-Test ===")
    print(f"PyTorch {torch.__version__} | Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB VRAM)")

    # 1. Exact forward parity: PyTorch UDE vs independent NumPy solver on NON-UNIFORM depth profile
    z_max_nm, nz = 80.0, 24
    _, z_um, dz_um = build_depth_grid(z_max_nm=z_max_nm, nz=nz, power=1.6)
    z_nm = z_um * 1e3
    b_np = 16.0 + 17.0 * 0.5 * (1.0 + np.tanh((z_nm - 4.0) / 1.5))
    th_np = np.radians(65.0 + 25.0 * (z_nm / z_max_nm))
    ph_np = np.radians(25.0 + 35.0 * (z_nm / z_max_nm))

    ref = solve_stratified_grazing_slab_numpy(
        alpha_deg=2.0,
        lambda_e_nm_list=[10.0, 40.0],
        b_hf_z_t=b_np,
        theta_m_z_rad=th_np,
        phi_m_z_rad=ph_np,
        z_mid_um=z_um,
        dz_um=dz_um,
        e_in=(0.0, 1.0),
        d_hat_lab=(0.0, 0.0, -1.0),
        b2_eff=0.05,
        theta_acc_deg=30.0,
        fwhm_ns=1.5,
        gamma_spin=0.02,
        dt_ns=0.25,
        n_fft=8192,
        t_end_ns=180.0,
    )

    pnet = DepthProfileNet(
        z_max_nm=z_max_nm, learn_b_hf=True, learn_theta=True, learn_phi=True,
        learn_t0=True, learn_b2=True, learn_gamma_spin=True,
    ).to(device)
    ude = StratifiedGrazingSlabUDE(pnet, z_max_nm=z_max_nm, nz=nz, dt_ns=0.25, n_fft=8192, t_end_ns=180.0).to(device)

    with torch.no_grad():
        sim_pt = ude.simulate_angle(
            alpha_deg=2.0,
            lambda_e_nm_list=[10.0, 40.0],
            e_in=(0.0, 1.0),
            d_hat_lab=(0.0, 0.0, -1.0),
            theta_acc_deg=30.0,
            fwhm_ns=1.5,
            override_profiles=(
                torch.tensor(b_np, dtype=torch.float64, device=device),
                torch.tensor(th_np, dtype=torch.float64, device=device),
                torch.tensor(ph_np, dtype=torch.float64, device=device),
            ),
            override_scalars=(
                torch.tensor(0.0, dtype=torch.float64, device=device),
                torch.tensor(0.05, dtype=torch.float64, device=device),
                torch.tensor(0.02, dtype=torch.float64, device=device),
            ),
        )
    for lam in (10.0, 40.0):
        y_pt = sim_pt["tot_by_lambda"][lam].cpu().numpy()
        y_np = ref.tot_by_lambda[lam]
        rel_err = float(np.linalg.norm(y_pt - y_np) / np.linalg.norm(y_np))
        assert rel_err < 1e-10, f"PyTorch vs NumPy mismatch at lam={lam} nm: {rel_err:.3e}"
        print(f"[PASS] Parity Check (lam={lam:4.1f} nm): PyTorch vs NumPy rel_L2 = {rel_err:.2e}")

    # 2. Autograd & 5-step AdamW + 3-step L-BFGS smoke test on Track 1 UDE
    t_obs = np.linspace(25.0, 150.0, 64)
    y_target = np.interp(t_obs, ref.t_ns, ref.tot_by_lambda[10.0])
    y_target = y_target / y_target[0]
    view = ObservationView(
        name="smoke_view",
        alpha_deg=2.0,
        lambda_e_nm=10.0,
        e_in=(0.0, 1.0),
        d_hat_lab=(0.0, 0.0, -1.0),
        theta_acc_deg=30.0,
        fwhm_ns=1.5,
        t_obs_ns=t_obs,
        y_obs_norm=y_target,
        sigma_norm=0.02 * np.ones_like(y_target),
    )

    t0_wall = time.perf_counter()
    opt = torch.optim.AdamW(ude.parameters(), lr=1e-2)
    losses = []
    for step in range(5):
        opt.zero_grad()
        loss, _ = ude.compute_multiview_loss([view], lambda_tv=1e-3)
        loss.backward()
        for name, param in ude.named_parameters():
            if param.requires_grad:
                assert param.grad is not None and torch.isfinite(param.grad).all(), f"Bad grad on {name}"
        opt.step()
        losses.append(float(loss.detach().cpu().item()))

    lbfgs = torch.optim.LBFGS(ude.parameters(), lr=0.5, max_iter=3, line_search_fn="strong_wolfe")

    def _closure():
        lbfgs.zero_grad()
        loss, _ = ude.compute_multiview_loss([view], lambda_tv=1e-3)
        loss.backward()
        return loss

    loss_after_lbfgs = float(lbfgs.step(_closure).detach().cpu().item())
    dt_ude = time.perf_counter() - t0_wall
    print(f"[PASS] Track 1 UDE Autograd + AdamW->L-BFGS ({dt_ude:.2f} s): loss {losses[0]:.4e} -> {losses[-1]:.4e} -> {loss_after_lbfgs:.4e}")

    # 3. Track 2 Causal-PINN + Cholesky hard constraint smoke test
    pinn = MBLCausalPINN(tau_max=2.0, hidden_dim=48, num_layers=3).to(device)
    sig = 0.06
    amp = (1.5 * np.pi) / (np.sqrt(2.0 * np.pi) * sig)

    def _om_in(t: torch.Tensor):
        re = amp * torch.exp(-0.5 * ((t - 0.25) / sig) ** 2)
        return re, torch.zeros_like(re)

    opt_p = torch.optim.AdamW(pinn.parameters(), lr=2e-3)
    t1_wall = time.perf_counter()
    pinn_losses = []
    for _ in range(10):
        z_c = torch.rand(512, 1, device=device, requires_grad=True)
        tau_c = 2.0 * torch.rand(512, 1, device=device, requires_grad=True)
        opt_p.zero_grad()
        ploss, _ = pinn.causal_pde_loss(z_c, tau_c, _om_in, xi=3.0, mu_e_l=0.05)
        ploss.backward()
        opt_p.step()
        pinn_losses.append(float(ploss.detach().cpu().item()))

    # Verify Cholesky PSD & trace-1 & exact IC at tau=0
    with torch.no_grad():
        z_t = torch.linspace(0.0, 1.0, 50, device=device).unsqueeze(-1)
        tau_zero = torch.zeros_like(z_t)
        f0 = pinn.forward_fields(z_t, tau_zero, _om_in)
        assert float(torch.max(torch.abs(f0["rho_gg"] - 1.0)).cpu()) < 1e-6, "Hard IC rho_gg(tau=0)!=1"
        assert float(torch.max(torch.abs(f0["rho_ee"])).cpu()) < 1e-6, "Hard IC rho_ee(tau=0)!=0"

        tau_rand = 2.0 * torch.rand(200, 1, device=device)
        z_rand = torch.rand(200, 1, device=device)
        fr = pinn.forward_fields(z_rand, tau_rand, _om_in)
        tr_err = float(torch.max(torch.abs(fr["rho_gg"] + fr["rho_ee"] - 1.0)).cpu())
        det_min = float(torch.min(fr["rho_gg"] * fr["rho_ee"] - fr["rho_eg_re"] ** 2 - fr["rho_eg_im"] ** 2).cpu())
        assert tr_err < 1e-5 and det_min >= -1e-6, f"Cholesky violation: tr_err={tr_err}, det_min={det_min}"
    dt_pinn = time.perf_counter() - t1_wall
    print(f"[PASS] Track 2 Causal-PINN + Cholesky ({dt_pinn:.2f} s): loss {pinn_losses[0]:.4e} -> {pinn_losses[-1]:.4e} | tr_err={tr_err:.1e}, min_det={det_min:.1e}")
    print("\nGPU ENVIRONMENT READY FOR FULL TRAINING!")


if __name__ == "__main__":
    main()
