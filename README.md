# Fe-57-with-PINN

**物理约束混合 UDE 与因果 PINN 框架 — 面向共振 $^{57}\mathrm{Fe}$ 核量子光学与电子飞行时间谱（eTOF）演化重构**

*Physics-Constrained Hybrid UDE & Causal-PINN Framework for Resonant $^{57}\mathrm{Fe}$ Nuclear Quantum Optics and Electron-TOF Evolution Reconstruction*

---

## 1. 项目定位与双轨架构 / Overview

本仓库围绕 $^{57}\mathrm{Fe}$（$14.4136\,\mathrm{keV}$，$\tau_0 = 141.0\,\mathrm{ns}$，$\alpha_{\rm IC} = 8.6$）共振掠入射薄膜与电子飞行时间谱（PETRA III 2026-04 及后续 XFEL 实验）构建，严格遵循**“物理先验 + 严格硬约束 + 独立传统求解器盲测”**原则：

- **Track 1（P0 主线 — Hybrid UDE 可微物理反演）**：
  - 将精确的**连续深度分层 $2\times 2$ Jones 掠入射矢量电动力学** + **精确 $I_e = 3/2$ 相干方向性内转换（IC）算符**（含解析 $30^\circ$ 收集角因子 $Q_2 = 0.808$）+ **矢量偶极延迟光电子（PE）**完整实现为 PyTorch `complex128` 可微物理引擎（`fe57_pinn/ude_torch.py`）。
  - 仅用轻量神经网络 `DepthProfileNet` 参数化未知的连续深度剖面 $B_{\rm hf}(z), \theta_M(z), \phi_M(z)$（加 TV 平滑正则与物理边界硬约束）以及未知的 $t_0, b_2^{\rm eff}, \gamma_{\rm spin}$。
  - **可重构不可直接观测的内部演化信息**：从含噪多视角总电子计数率 $C_{\rm tot}(t)$ 中反向重建表面纳米级超精细场梯度、磁化倾角分布、样品内部延迟矢量场 $\bm E_{\rm del}(z, t)$ 以及隐藏的 **IC / PE 分通道时间演化**。
- **Track 2（1A/1B 扩展 — PI-MBL 因果 PINN）**：
  - 针对 1D SVEA/RWA Maxwell–Bloch–Lindblad 偏微分方程（`fe57_pinn/causal_pinn_torch.py`），内置**多尺度傅里叶特征编码**、**Cholesky 密度矩阵硬约束**（严格保证 $\rho = \rho^\dagger,\ \rho \succeq 0,\ \operatorname{Tr}\rho = 1$）、**精确初边值硬嵌入**与 **Wang et al. 因果时间权重**，支持线性核前向散射（1A）与强 XFEL 非线性拉比振荡（1B）。
- **独立盲测防作弊（Independent Blind Verification）**：
  - 所有训练脚本在训练结束后，自动把神经网络学到的剖面/解导入**完全独立的高精度 NumPy/SciPy 求解器**（`fe57_pinn/physics_numpy.py`，更细网格防 inverse crime）进行盲测验算并生成 2×2 诊断图。

> **框架选型说明**：采用 **PyTorch 2.x**（`complex128` 原生 FFT + 精确解析无分支割线 `matrix_sqrt_2x2` + 内置 `AdamW` & `LBFGS`），保证在 **Linux CUDA、Windows CUDA 与 CPU** 机器上均可一条命令直接运行，无需 WSL2 或多库版本对齐。

---

## 2. 仓库结构 / Repository Layout

```text
Fe-57-with-PINN/
├── configs/
│   ├── ude_surface_oxide.yaml         # 场景 A：0-4 nm 表面氧化/界面 B_hf(z) 梯度反演（多角度+双逸出深度）
│   ├── ude_magnetization_twist.yaml   # 场景 B：连续深度磁化倾角 theta_M(z) 与方位扭转 phi_M(z) 反演（pi/sigma）
│   ├── ude_petra_real.yaml            # PETRA 2026-04 真实实验反演配置（内置 6 点 + 支持完整 Data.txt）
│   └── pinn_1d_mbl.yaml               # Track 2：1D 线性/强场非线性 Maxwell-Bloch-Lindblad Causal-PINN
├── data/
│   ├── petra_2026_04_reference.json   # PETRA 2026-04 实验基准数据与全局指标
│   └── benchmarks/                    # 已在本地 CPU 验证并预生成的无 inverse-crime 多视角基准数据集
├── docs/
│   └── PHYSICS_AND_ARCHITECTURE.md    # 详细数学方程、无奇点矩阵开方推导与硬约束说明
├── fe57_pinn/
│   ├── checkpoint.py                  # 防崩溃原子定时保存、滚动双备份与无损断点续训工具
│   ├── constants.py                   # 经校验的 Fe-57 核与铁 X 射线常数 + Data.txt 读取器
│   ├── metrics.py                     # PETRA 指标（tau_25-150, 11 ns 滑窗）与剖面重构误差指标
│   ├── physics_numpy.py               # 独立高精度 NumPy/SciPy 正演求解器（Track 1 分层 + Track 2 MoC）
│   ├── ude_torch.py                   # Track 1：PyTorch 可微物理 Hybrid UDE 引擎
│   └── causal_pinn_torch.py           # Track 2：PyTorch 1D MBL Causal-PINN + Cholesky 硬约束
├── scripts/
│   ├── verify_cpu_physics.py          # 本地无 GPU 物理自检（已通过全部 7 项基准检验）
│   ├── generate_benchmarks.py         # 用独立细网格 NumPy 求解器生成合成多视角基准
│   ├── verify_gpu_setup.py            # 【GPU 机器第一步】<15 秒 CUDA + 精度对齐 + 梯度/优化冒烟测试
│   ├── train_ude.py                   # Track 1 Hybrid UDE 完整 GPU 训练 + 独立盲测 + 自动出图
│   └── train_causal_pinn.py           # Track 2 Causal-PINN 完整 GPU 训练 + 独立盲测 + 自动出图
├── requirements.txt
├── requirements-gpu.txt
└── environment.yml
```

---

## 3. 在 GPU 电脑上快速开始 / Quickstart on Your GPU Machine

### 第 1 步：克隆仓库并安装环境

```bash
git clone https://github.com/mirrorcloudzz/Fe-57-with-PINN.git
cd Fe-57-with-PINN
```

**方式 A（pip，推荐，Linux 与 Windows NVIDIA GPU 通用）**：
```bash
python -m venv .venv
# Linux:   source .venv/bin/activate
# Windows: .venv\Scripts\activate

# 根据本机 CUDA 版本安装 PyTorch（例如 CUDA 12.4；若为 12.1 改为 cu121）
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt tqdm
```

**方式 B（Conda）**：
```bash
conda env create -f environment.yml
conda activate fe57-pinn
```

### 第 2 步：运行 GPU 冒烟与数值等价性自检（必跑，< 15 秒）

```bash
python scripts/verify_gpu_setup.py
```

该脚本会自动验证：
1. CUDA GPU 识别与显存信息；
2. PyTorch 可微引擎与独立 NumPy 求解器在非均匀深度剖面上的前向误差 `< 1e-10`；
3. 自动微分梯度无 `NaN/Inf`；
4. Track 1（AdamW → L-BFGS）与 Track 2（Causal-PINN + Cholesky 迹/正定检验）端到端跑通。

### 第 3 步：启动正式 GPU 训练

**Track 1 — 场景 A（表面氧化层 $B_{\rm hf}(z)$ 梯度 + 未知 $t_0$ 反演，RTX 4090/A100 预计数分钟）**：
```bash
python scripts/train_ude.py --config configs/ude_surface_oxide.yaml
```

**Track 1 — 场景 B（深度磁化倾角 $\theta_M(z)$ 与方位扭转 $\phi_M(z)$ + 未知 $b_2^{\rm eff}$ 反演）**：
```bash
python scripts/train_ude.py --config configs/ude_magnetization_twist.yaml
```

**Track 1 — PETRA 2026-04 真实实验反演**：
```bash
# 默认已配置完整 204 点 data/PETRA_2026-04_Data.txt（25–150 ns 共 125 点），建议始终附加 --resume：
python scripts/train_ude.py --config configs/ude_petra_real.yaml --resume

# 也可通过 --data-txt 指定其他实验数据文件：
python scripts/train_ude.py --config configs/ude_petra_real.yaml --data-txt path/to/Data.txt --resume
```

**Track 2 — 1D 非线性 Maxwell–Bloch–Lindblad Causal-PINN（强 XFEL $1.5\pi$ 拉比振荡）**：
```bash
python scripts/train_causal_pinn.py --config configs/pinn_1d_mbl.yaml --resume
```

#### 定时保存与防崩溃断点续训（Checkpoint & Resume）

`train_ude.py` 与 `train_causal_pinn.py` 均已内置面向不稳定主机的防崩溃保存机制（`fe57_pinn/checkpoint.py`）：
- **原子落盘 + 滚动双备份**：写入 `*.tmp` → `fsync` → 原子替换，自动维护 `checkpoint_latest.pt`、`checkpoint_backup.pt`、`checkpoint_best.pt` 及可读进度文件 `run_status.json`；若最新文件因断电损坏会自动回退至备份文件。
- **步数 / 时间双触发 + 分块 L-BFGS**：默认按步数（`--save-every-steps`）或墙钟时间（`--save-every-sec 120`）定时保存，并将 L-BFGS 拆分为可续训分块（`--lbfgs-chunk-size`），同时捕获 `SIGINT`/`SIGTERM`/`SIGBREAK` 在退出前安全落盘。
- **无损续训**：附加 `--resume`（等价 `--resume auto`）即可在中断/重启后使用原命令直接恢复模型权重、优化器/调度器与 RNG 状态；也可指定 `--resume path/to/checkpoint.pt`。

所有训练结果（`model_checkpoint.pt`、`checkpoint_*.pt`、`run_status.json`、`summary.json`、独立盲测 2×2 诊断图 `*.png`）将自动保存在 `results/` 对应子目录下。

---

## 4. 本地 CPU 预验证记录 / Pre-Push Verification Status

在上传本仓库前，已在无 GPU 环境下通过 `scripts/verify_cpu_physics.py` 与 `scripts/generate_benchmarks.py` 完成以下验证：

- [x] **无分支割线/无退化奇点 `matrix_sqrt_2x2_passive`**：500 组随机无源矩阵（覆盖低于/等于/高于临界角 $\alpha_c = 0.217^\circ$ 及精确简并情况），与 `scipy.linalg.sqrtm` 误差 `< 1e-13`。
- [x] **Track A 正入射基准复现**：$\alpha = 90^\circ, \lambda_e = 130\,\mathrm{nm}$ 各向同性极限给出 $\tau_{25\text{–}150} \approx 119.46\,\mathrm{ns}$（参考值 $119.41\,\mathrm{ns}$）。
- [x] **法拉第旋转校验**：$\hat{\bm m} \parallel \hat{\bm k}, \alpha = 1.5^\circ$ $\sigma$ 偏振入射产生 $\pi/\sigma$ 延迟光电子比 $\approx 1.155$。
- [x] **训练网格精度校验**：快速 UDE 网格（`dt=0.25 ns, n_fft=8192, nz=28`）相对高精度参考网格（`dt=0.05 ns, n_fft=65536, nz=48`）寿命偏差 `< 0.05 ns`。
- [x] **Track 2 1D MBL 独立求解器守恒律**：无耗散 $1.5\pi$ 强场布洛赫球守恒 $|w^2 + 4|\rho_{eg}|^2 - 1| < 5\times 10^{-4}$；弱场线性极限与精确解析 FFT 传递函数吻合。
- [x] **预生成多视角无 inverse-crime 基准数据**：`data/benchmarks/scenario_surface_oxide.npz`、`scenario_magnetization_twist.npz` 及可视化总览图 `data/benchmarks/benchmark_overview.png`。
- [ ] **待 GPU 机器执行**：`verify_gpu_setup.py`、`train_ude.py`、`train_causal_pinn.py` 完整神经网络训练与盲测评估。
