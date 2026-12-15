"""Track 2 (1A/1B): Physics-Informed Causal-PINN for 1D SVEA/RWA Maxwell-Bloch-Lindblad (PI-MBL).

Implements every hard constraint and stabilization strategy specified in PINN_Feasibility_Notes:
  1. Multi-scale Fourier Feature Embedding on (z_tilde, tau) to mitigate spectral bias.
  2. Exact Cholesky density-matrix hard constraint:
       rho = (L L^dag) / Tr(L L^dag)
     guaranteeing rho == rho^dag, rho >= 0 (PSD), and Tr(rho) == 1 identically everywhere.
  3. Exact hard embedding of initial condition rho(z, 0) = |g><g| and incident pulse BC
     Omega(0, tau) = Omega_in(tau).
  4. Wang et al. Causal Time Weighting across M temporal chunks so information flows
     strictly forward along retarded time tau (preventing trivial late-time collapse).
  5. Optional spatial detuning network Delta_phi(z) for 1D inverse problems (1A) and
     seamless support for strong-XFEL nonlinear Rabi regimes (1B).
"""

from __future__ import annotations

import math
from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class FourierFeatureEmbedding(nn.Module):
    """Multi-scale random Fourier feature map for 2D spacetime coordinates (z, tau)."""

    def __init__(self, in_dim: int = 2, num_freqs: int = 32, scales: Tuple[float, ...] = (1.0, 4.0, 12.0)) -> None:
        super().__init__()
        mats = []
        per_scale = max(1, num_freqs // len(scales))
        for s in scales:
            mats.append(torch.randn(in_dim, per_scale) * float(s))
        B = torch.cat(mats, dim=1)  # (in_dim, total_freqs)
        self.register_buffer("B", B)
        self.out_dim = in_dim + 2 * B.shape[1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = 2.0 * math.pi * (x @ self.B)
        return torch.cat([x, torch.sin(proj), torch.cos(proj)], dim=-1)


class SpatialDetuningNet(nn.Module):
    """Optional 1D neural network representing an unknown spatially varying detuning Delta(z)."""

    def __init__(self, hidden_dim: int = 32, delta_max: float = 10.0) -> None:
        super().__init__()
        self.delta_max = float(delta_max)
        self.net = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.delta_max * torch.tanh(self.net(z)).squeeze(-1)


class MBLCausalPINN(nn.Module):
    """Causal-PINN for the dimensionless 2-level 1D SVEA/RWA Maxwell-Bloch-Lindblad system:

      dOmega/dz = -(mu_e_l / 2) * Omega + i * (2 * xi) * rho_eg
      d(rho_ee)/dtau = -gamma_rad * rho_ee - Im(Omega * rho_eg^*)
      d(rho_eg)/dtau = -(gamma_coh + i * Delta(z)) * rho_eg - (i/2) * Omega * (2*rho_ee - 1)

    with exact Cholesky PSD/trace-1 density matrix and exact IC/BC hard constraints.
    """

    def __init__(
        self,
        tau_max: float = 2.0,
        hidden_dim: int = 96,
        num_layers: int = 4,
        num_fourier: int = 48,
        fourier_scales: Tuple[float, ...] = (0.5, 2.0, 6.0),
        tau_ic_scale: float = 0.05,
        learn_delta_z: bool = False,
        delta_max: float = 10.0,
    ) -> None:
        super().__init__()
        self.tau_max = float(tau_max)
        self.tau_ic_scale = float(tau_ic_scale)
        self.learn_delta_z = bool(learn_delta_z)

        self.embed = FourierFeatureEmbedding(in_dim=2, num_freqs=num_fourier, scales=fourier_scales)
        layers = []
        in_d = self.embed.out_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(in_d, hidden_dim))
            layers.append(nn.Tanh())
            in_d = hidden_dim
        self.trunk = nn.Sequential(*layers)
        # 6 real outputs: Re(Omega_tilde), Im(Omega_tilde), l00_raw, l11_raw, Re(l10), Im(l10)
        self.head = nn.Linear(hidden_dim, 6)
        nn.init.normal_(self.head.weight, mean=0.0, std=1e-2)
        nn.init.zeros_(self.head.bias)

        self.delta_net = SpatialDetuningNet(delta_max=delta_max) if self.learn_delta_z else None

    def forward_fields(
        self,
        z: torch.Tensor,
        tau: torch.Tensor,
        omega_in_fn: Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],
    ) -> Dict[str, torch.Tensor]:
        """Evaluate hard-constrained (Omega_re, Omega_im, rho_gg, rho_ee, rho_eg_re, rho_eg_im)
        at collocation points (z, tau), each of shape (N, 1).
        """
        x = torch.cat([z, tau / self.tau_max], dim=-1)  # normalized to [0, 1]^2
        raw = self.head(self.trunk(self.embed(x)))

        # Hard incident boundary condition at z = 0: Omega(0, tau) = Omega_in(tau)
        om_in_re, om_in_im = omega_in_fn(tau.squeeze(-1))
        z_flat = z.squeeze(-1)
        tau_flat = tau.squeeze(-1)
        om_re = om_in_re + z_flat * raw[:, 0]
        om_im = om_in_im + z_flat * raw[:, 1]

        # Hard initial condition at tau = 0: rho(z, 0) = |g><g| via Cholesky factor L
        # L = [[l00, 0], [l10, l11]], with L(tau=0) = [[1, 0], [0, 0]]
        gate = 1.0 - torch.exp(-tau_flat / self.tau_ic_scale)
        l00 = 1.0 + gate * (F.softplus(raw[:, 2]) - math.log(2.0))
        l00 = torch.clamp(l00, min=1e-4)
        l11 = gate * F.softplus(raw[:, 3])
        l10_re = gate * raw[:, 4]
        l10_im = gate * raw[:, 5]

        # rho = L L^dag / Tr(L L^dag)
        #   (L L^dag)_00 = l00^2           -> rho_gg (ground population)
        #   (L L^dag)_11 = |l10|^2 + l11^2 -> rho_ee (excited population)
        #   (L L^dag)_10 = l10 * l00       -> rho_eg (optical coherence <e|rho|g>)
        n00 = l00 * l00
        n11 = l10_re * l10_re + l10_im * l10_im + l11 * l11
        tr = n00 + n11 + 1e-12
        rho_gg = n00 / tr
        rho_ee = n11 / tr
        rho_eg_re = (l10_re * l00) / tr
        rho_eg_im = (l10_im * l00) / tr

        return {
            "omega_re": om_re,
            "omega_im": om_im,
            "rho_gg": rho_gg,
            "rho_ee": rho_ee,
            "rho_eg_re": rho_eg_re,
            "rho_eg_im": rho_eg_im,
        }

    def causal_pde_loss(
        self,
        z: torch.Tensor,
        tau: torch.Tensor,
        omega_in_fn: Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],
        xi: float = 3.0,
        mu_e_l: float = 0.05,
        delta_const: float = 0.0,
        gamma_rad: float = 1.0,
        gamma_deph: float = 0.0,
        num_time_chunks: int = 16,
        causal_eps: float = 2.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute Wang et al. causally weighted Maxwell-Bloch-Lindblad PDE residual loss.
        Requires z and tau to be tensors of shape (N, 1) with requires_grad=True.
        """
        out = self.forward_fields(z, tau, omega_in_fn)
        om_re, om_im = out["omega_re"], out["omega_im"]
        rho_ee = out["rho_ee"]
        eg_re, eg_im = out["rho_eg_re"], out["rho_eg_im"]

        ones = torch.ones_like(om_re)
        dom_re_dz = torch.autograd.grad(om_re, z, grad_outputs=ones, create_graph=True)[0].squeeze(-1)
        dom_im_dz = torch.autograd.grad(om_im, z, grad_outputs=ones, create_graph=True)[0].squeeze(-1)
        dee_dtau = torch.autograd.grad(rho_ee, tau, grad_outputs=ones, create_graph=True)[0].squeeze(-1)
        deg_re_dtau = torch.autograd.grad(eg_re, tau, grad_outputs=ones, create_graph=True)[0].squeeze(-1)
        deg_im_dtau = torch.autograd.grad(eg_im, tau, grad_outputs=ones, create_graph=True)[0].squeeze(-1)

        # Maxwell equation: dOmega/dz = -(mu_e_l/2)*Omega + i*(2*xi)*rho_eg
        #   Re: -(mu_e_l/2)*om_re - 2*xi*eg_im
        #   Im: -(mu_e_l/2)*om_im + 2*xi*eg_re
        r_max_re = dom_re_dz - (-0.5 * mu_e_l * om_re - 2.0 * xi * eg_im)
        r_max_im = dom_im_dz - (-0.5 * mu_e_l * om_im + 2.0 * xi * eg_re)

        # Bloch-Lindblad equations:
        #   d(rho_ee)/dtau = -gamma_rad * rho_ee - Im(Omega * rho_eg^*)
        #                  = -gamma_rad * rho_ee + (om_re * eg_im - om_im * eg_re)
        #   d(rho_eg)/dtau = -(gamma_coh + i*Delta)*rho_eg - (i/2)*Omega*(2*rho_ee - 1)
        gamma_coh = 0.5 * gamma_rad + 2.0 * gamma_deph
        delta_val = self.delta_net(z) if self.delta_net is not None else torch.full_like(om_re, float(delta_const))
        w_inv = 2.0 * rho_ee - 1.0

        r_ee = dee_dtau - (-gamma_rad * rho_ee + (om_re * eg_im - om_im * eg_re))
        rhs_eg_re = -gamma_coh * eg_re + delta_val * eg_im + 0.5 * om_im * w_inv
        rhs_eg_im = -gamma_coh * eg_im - delta_val * eg_re - 0.5 * om_re * w_inv
        r_eg_re = deg_re_dtau - rhs_eg_re
        r_eg_im = deg_im_dtau - rhs_eg_im

        # Normalize Maxwell residual by (1 + xi) so Maxwell & Bloch residuals stay balanced
        max_scale = 1.0 / (1.0 + float(xi)) ** 2
        res_pt = max_scale * (r_max_re ** 2 + r_max_im ** 2) + (r_ee ** 2 + r_eg_re ** 2 + r_eg_im ** 2)

        # Wang et al. causal weighting over M temporal bins
        tau_flat = tau.squeeze(-1).detach()
        edges = torch.linspace(0.0, self.tau_max, num_time_chunks + 1, device=z.device, dtype=z.dtype)
        chunk_losses = []
        for k in range(num_time_chunks):
            if k < num_time_chunks - 1:
                mask = (tau_flat >= edges[k]) & (tau_flat < edges[k + 1])
            else:
                mask = (tau_flat >= edges[k]) & (tau_flat <= edges[k + 1])
            if torch.any(mask):
                chunk_losses.append(torch.mean(res_pt[mask]))
            else:
                chunk_losses.append(torch.zeros((), device=z.device, dtype=z.dtype))

        chunk_tensor = torch.stack(chunk_losses)  # (M,)
        with torch.no_grad():
            cumsum_prev = torch.cumsum(chunk_tensor.detach(), dim=0) - chunk_tensor.detach()
            weights = torch.exp(-float(causal_eps) * cumsum_prev)
            min_w = float(torch.min(weights).cpu().item())

        causal_loss = torch.mean(weights * chunk_tensor)
        info = {
            "causal_loss": float(causal_loss.detach().cpu().item()),
            "raw_pde_loss": float(torch.mean(chunk_tensor).detach().cpu().item()),
            "min_causal_weight": min_w,
        }
        return causal_loss, info
