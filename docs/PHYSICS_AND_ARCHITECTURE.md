# Physics & Architecture Specification (`Fe-57-with-PINN`)

This repository implements a **physics-first, hard-constrained** dual-track framework for resonant $^{57}\mathrm{Fe}$ ($E_0 = 14.4136\,\mathrm{keV}$, $\tau_0 = 141.0\,\mathrm{ns}$, $\alpha_{\rm IC} = 8.6$) nuclear quantum optics and electron-TOF evolution reconstruction.

---

## 1. Track 1 (P0 Primary): Stratified $2\times 2$ Vector Grazing-Slab Hybrid UDE

### 1.1 Physical Forward Model (`fe57_pinn/physics_numpy.py` & `fe57_pinn/ude_torch.py`)

In the lab frame ($z \ge 0$ inward foil normal, $\hat{\bm k} = (\cos\alpha, 0, \sin\alpha)$, $\hat{\bm e}_\sigma = (0, 1, 0)$, $\hat{\bm e}_\pi = (-\sin\alpha, 0, \cos\alpha)$), continuous depth profiles of hyperfine field $B_{\rm hf}(z)$ and local magnetization unit vector $\hat{\bm m}(z) = (\sin\theta_M(z)\cos\phi_M(z),\, \sin\theta_M(z)\sin\phi_M(z),\, \cos\theta_M(z))$ enter through:

1. **Local $2\times 2$ M1 nuclear susceptibility tensor** ($\Omega$ in units of $\Gamma_0 = 1/\tau_0$):
   $$\bm G(z, \Omega) = \sum_{\ell=0}^{5} \frac{\bm P_\ell\big(\hat{\bm m}(z)\big)}{z_\ell(z) + i\Omega}, \qquad z_\ell(z) = \left(\frac{1}{2} + \gamma_{\rm spin}\right) + i\,\delta_\ell^{\rm bulk}\,\frac{B_{\rm hf}(z)}{33.0\,\mathrm{T}}$$
   where $\bm P_\ell = \frac{3}{4} \bm v_\ell^* \bm v_\ell^T$ obeys exact isotropic normalization $\sum_\ell \operatorname{Tr}(\bm P_\ell)/2 = 1$ and captures Faraday rotation ($\sigma \leftrightarrow \pi$) and nuclear birefringence without any ad-hoc scalar parameters.

2. **Exact passive $2\times 2$ normal wavevector $\bm K_z(z, \Omega)$** (branch-cut-free & degeneracy-safe):
   $$\bm A(z, \Omega) = \left(\sin^2\alpha - 2\delta_e + 2i\beta_e\right)\bm I_2 + \frac{2i\kappa}{k_0}\bm G(z, \Omega), \qquad \bm K_z(z, \Omega) = k_0 \sqrt{\bm A(z, \Omega)}$$
   Because passivity ($\beta_e > 0$, $\operatorname{Im}(i\bm G) \ge 0$) confines both eigenvalues $\lambda_{1,2}$ to the open upper half-plane $\arg(\lambda_j) \in (0, \pi)$ for every angle $\alpha > 0$ (both below and above $\alpha_c = 0.217^\circ$), we evaluate $\sqrt{\bm A}$ analytically via:
   $$s = i\sqrt{-\det(\bm A)}, \qquad t = \sqrt{\operatorname{tr}(\bm A) + 2s}, \qquad \sqrt{\bm A} = \frac{\bm A + s\,\bm I_2}{t}$$
   which has **zero branch-cut crossings** and **zero $\sqrt{0}$ autograd singularity** even when $\lambda_1 = \lambda_2$.

3. **Surface Fresnel Transmission & Stratified Strang/Midpoint Propagation**:
   $$\hat{\bm E}(0^+, \Omega) = 2 k_{z0}\left(k_{z0}\bm I_2 + \bm K_z(z_0, \Omega)\right)^{-1}\bm E_{\rm in}$$
   $$\hat{\bm E}(z_j, \Omega) = \exp\!\left(i\bm K_{z,{\rm rel}}(z_j,\Omega)\tfrac{\Delta z_j}{2}\right)\hat{\bm E}(z_{j-1/2}, \Omega), \quad \hat{\bm E}(z_{j+1/2}, \Omega) = \exp\!\left(i\bm K_{z,{\rm rel}}(z_j,\Omega)\tfrac{\Delta z_j}{2}\right)\hat{\bm E}(z_j, \Omega)$$
   When profiles are uniform in $z$, this reduces identically ($\sim 10^{-14}$) to the exact uniform-slab Jones solver.

4. **Exact $I_e = 3/2$ Coherent Directional IC & Vector Dipole Delayed PE Readout**:
   - Analytical circular acceptance cone attenuation: $Q_2(\theta_{\rm acc}) = \frac{1}{2}\cos\theta_{\rm acc}(1 + \cos\theta_{\rm acc})$ (`0.808` for $30^\circ$).
   - Local directional IC operator in the local hyperfine frame:
     $$\hat D_{\rm IC}(z) = \bm 1_4 + Q_2(\theta_{\rm acc})\,b_2^{\rm eff}\left[(\hat{\bm d}_e\cdot \bm J)^2 - \frac{5}{4}\bm 1_4\right]$$
   - Vector dipole delayed PE operator:
     $$\bm P_{\rm PE} = (1 - Q_2)\bm I_2 + 3 Q_2 (\bm d_{\rm pol}\bm d_{\rm pol}^\dagger)$$
   - Escape-depth weighting over $\lambda_e$ (e.g. $10\,\mathrm{nm}$ for shallow K/L-IC vs. $40\text{--}130\,\mathrm{nm}$ energy-filtered windows) + differentiable Gaussian timing resolution (FWHM) + differentiable $t_0$ shift.

### 1.2 Neural Parameterization & Hard Constraints (`DepthProfileNet`)

- Dual coordinate encoding $[z/z_{\max},\; \log(1+z/z_{\rm surf})/\log(1+z_{\max}/z_{\rm surf})]$ gives nanometer resolution near the surface without assuming fixed discrete layers.
- Hard sigmoid/tanh output bounds keep $B_{\rm hf}(z) \in [B_{\min}, B_{\max}]$, $\theta_M(z) \in [0,\pi]$, $\phi_M(z) \in [-\pi, \pi]$, $\gamma_{\rm spin} \ge 0$.
- Huber-smoothed Total Variation (TV) regularization preserves sharp oxide/interface steps while suppressing measurement noise.
- **Why multi-view data?** A single grazing curve suffers from the universal scaling degeneracy $\xi_{\rm eff} = \kappa\lambda_e/\sin\alpha$. Jointly fitting 2–3 grazing angles $\alpha_k$ and/or 2 escape depths $\lambda_e$ (or $\pi$ vs. $\sigma$ polarization) breaks this degeneracy cleanly.

---

## 2. Track 2 (1A/1B): 1D SVEA/RWA Maxwell–Bloch–Lindblad Causal-PINN

Implements the dimensionless 1D spacetime MBL PDE (`fe57_pinn/causal_pinn_torch.py`):
$$\frac{\partial \Omega}{\partial \tilde z} = -\frac{\mu_e L}{2}\Omega + i\,2\xi\,\rho_{eg}$$
$$\frac{\partial \rho_{ee}}{\partial \tau} = -\gamma_{\rm rad}\rho_{ee} - \operatorname{Im}(\Omega \rho_{eg}^*), \qquad \frac{\partial \rho_{eg}}{\partial \tau} = -\left(\frac{\gamma_{\rm rad}}{2} + 2\gamma_{\rm deph} + i\Delta(\tilde z)\right)\rho_{eg} - \frac{i}{2}\Omega(2\rho_{ee}-1)$$

Hard constraints & stability mechanisms:
1. **Cholesky density-matrix output**: $\rho = LL^\dagger/\operatorname{Tr}(LL^\dagger)$ strictly enforces $\rho = \rho^\dagger$, $\rho \succeq 0$, $\operatorname{Tr}\rho = 1$.
2. **Exact IC/BC hard embedding**: $L(\tilde z, 0) = \operatorname{diag}(1,0) \implies \rho(\tilde z,0) = |g\rangle\langle g|$; $\Omega(0,\tau) = \Omega_{\rm in}(\tau)$.
3. **Multi-scale Fourier Feature Embedding** to resolve dynamical beats & nonlinear Rabi oscillations.
4. **Wang et al. Causal Time Weighting**: $w_k = \exp(-\epsilon_{\rm causal}\sum_{j<k}\mathcal L_j)$ across $M$ temporal chunks.
5. **Independent Blind Verification**: Every trained Causal-PINN is verified against `solve_1d_mbl_moc_numpy` (2nd-order Method-of-Characteristics predictor-corrector solver).
