# Code for "Hidden Dissipation or Reduced Irreversibility?"

This repository holds the code behind every figure, table and number of the report "Hidden Dissipation or
Reduced Irreversibility? Phase-Space Contraction and Error Growth in AI Emulators of Barotropic Flow"
(AMCS 255, KAUST). It trains CNN emulators of a barotropic vorticity model
and compares them with the model through three diagnostics: the phase-space contraction rate,
error growth in twin experiments, and the Lyapunov spectrum.

There are two ways to use it:

- **Redraw the figures** from the stored results: minutes, no GPU needed. See [Quick start](#quick-start).
- **Reproduce everything** from scratch: about two days of computing on one laptop with a GPU. See
  [Full reproduction](#full-reproduction).

---

## 1. What the code computes

**Model.** The forced barotropic vorticity equation on the sphere, in SpeedyWeather.jl:
- truncation T31;
- leapfrog with Δt = 40 min and the Robert–Asselin–Williams filter;
- Kolmogorov forcing ∝ sin 8φ, 10-day linear drag and ∇⁸ hyperdiffusion with a 4-h time scale at l = 31.

The model is used as a *map* on its state, the **restart map** Φ_T. It starts a fresh run from a
vorticity state, integrates for T and returns the vorticity. Two maps are used:
- Φ_40min, one model step;
- Φ_6h, nine model steps.

**Emulators.** One CNN architecture, trained on three data sets:

| name | step | training data | compared with |
|---|---|---|---|
| `0` (control) | 40 min | T31 model | Φ_40min |
| `B` (temporal coarse-graining) | 6 h | T31 model | Φ_6h |
| `C` (temporal + spatial) | 6 h | T85 run truncated to T31 | Φ_6h; for error growth, the T85 model itself |

Every emulator exists in three seeds (`_s0`, `_s1`, `_s2`) and in up to three versions:

| suffix | meaning | in the report |
|---|---|---|
| none | plain one-step training | "plain" |
| `_aug` | fine-tuned on randomly perturbed states with model targets (0 and B only) | intermediate step, App. C |
| `_dag` | then fine-tuned with DAgger on states of the emulator's own rollouts | "DAgger" |

For example, `B_s1_dag` is emulator B, seed 1, after DAgger.

**Diagnostics.**

| quantity | definition | where |
|---|---|---|
| σ_F, Δσ | σ_F = −(1/T) ln\|det J\| on the l ≥ 2 coefficients (positive means contraction); Δσ = σ_emulator − σ_model, paired at the same 50 states | `4_experiments/T1_*` |
| block decomposition | ln\|det J\| = large-scale block (l ≤ 20) + small-scale block (l > 20) + coupling (exact) | `4_experiments/T1c_*` |
| T_p | first day on which the mean error energy of 20 twin experiments reaches 0.5 E_sat (ε = 10⁻⁵) | `4_experiments/T2_*`, `C3_*`, `PC2_*` |
| Lyapunov spectrum | Benettin QR, all 1020 exponents. The Jacobians of every map are taken along one 90-day model trajectory (10 days to align, 80 days averaged); pair sums s_i = λ_i + λ_{N+1−i} | `4_experiments/T3_*` |

## 2. Conventions used in all scripts

- **State vector.** x ∈ ℝ¹⁰²³ holds the real degrees of freedom of the T31 vorticity coefficients,
  1 ≤ l ≤ 31: Re ζ_l0, then Re and Im of ζ_lm for m > 0. The order is defined in `src/PhysicsMap.jl`
  (`from_coeffs`, `to_coeffs`) and stored in `results/B1_data/meta.json` (`l`, `energy_weights`).
  Units are 1/s.
- **l = 1.** The three l = 1 coefficients are round-off (about 10⁻¹⁹) in all data. The emulators keep
  them fixed, and σ and all spectra use the 1020 coefficients with l ≥ 2.
- **Energy norm.** E = Σ w_i x_i², with w = (1 or 2)/(l(l+1)) (`energy_weights`).
- **Binary files.** Float64, or Float32 where stated, row-major (n_samples, 1023). Each folder's
  `meta.json` gives the details.
- **Paths.** Every script reads and writes `../results/<step>/`, a folder `results/` next to this
  repository (it is created by the scripts; at 2.3 GB it is not part of the repository). The figure
  scripts write to `../report/figures/`. Run all commands from the repository root:
  ```
  project/
  ├── butterfly-emulators/   this repository
  ├── results/               created by the scripts
  └── report/figures/        created by the figure scripts
  ```

## 3. Layout

```
report_code/
├── src/              shared code
│   ├── PhysicsMap.jl     model as maps Φ_T, leapfrog step, FD Jacobian, state <-> coefficients
│   ├── T85Lift.jl        T85 model as a map on T31 states (truth of emulator C)
│   ├── emulator.py       CNN emulator, data loading, autodiff Jacobian
│   ├── diagnostics.py    σ and Lyapunov tools for the validation maps (Hénon, Lorenz-63)
│   └── linear_scheme.py  exact contraction of the linear part of the time scheme
├── 1_model/          spin-up (T31) and the 25-year T85 run
├── 2_data/           training data, perturbed states, T85 -> T31 data, spectral <-> grid matrices
├── 3_emulators/      training, DAgger, evaluation; one pipeline script per emulator family
├── 4_experiments/    all measurements (σ, blocks, twins, Lyapunov spectra, budgets, checks)
├── 5_figures/        figN.py draws Fig. N of the report into ../report/figures/
├── julia/            Project.toml + Manifest.toml (exact Julia package versions)
└── environment.yml   Python environment
```

Script names keep the step labels of the project log, such as `T1` and `PC2`. Section 7 maps them to
the report.

## 4. Requirements

- **Julia 1.12** (tested with 1.12.7), with SpeedyWeather.jl pinned in `julia/Manifest.toml`. Install
  once:
  ```
  julia --project=julia -e "using Pkg; Pkg.instantiate()"
  ```
- **Python 3.11** with PyTorch 2.9.1:
  ```
  conda env create -f environment.yml      # creates the env "butterfly"
  conda activate butterfly
  ```
  `environment.yml` installs the CUDA 12.8 build of PyTorch. On a machine without a GPU, install the
  CPU build of `torch==2.9.1` instead.
- **GPU.** Recommended for training and for the emulator Jacobians. All scripts fall back to the CPU,
  but training is then very slow. Tested on one laptop GPU (NVIDIA RTX 3500 Ada). The Julia code runs
  on one CPU thread.
- **Disk.** About 2.5 GB for `results/`, of which 1.7 GB is training data.
- **Windows.** Set `PYTHONUTF8=1`, because some scripts print Unicode.

## 5. Quick start

To redraw the figures from stored results, `results/` must
contain the folders below:

| figure | needs |
|---|---|
| `fig1.py` (CNN pipeline) | `B1_data/` (`meta.json`, `x6h.bin`), `B2_transforms/`, `B2_emulators/B_s0_dag/` |
| `fig2.py` | `A1_analytic/`, `PC2/` |
| `fig3.py` | `T1/` |
| `fig4.py` | `PC2/base/`, `T1/`, `T2/`, `T2_small/` |
| `fig5.py` | `T3/`, `T4/` |

Then run:

```
cd 5_figures
for f in fig1 fig2 fig3 fig4 fig5; do python $f.py; done   # writes ../../report/figures/figN.pdf
```

To rebuild only the numbers, rerun any `*_analysis.py` script in `4_experiments/`. Each one takes
seconds and rewrites `results/<step>/summary.md`.

## 6. Full reproduction

Run the steps in this order. The times were measured on the machine above and give the scale.

### 6.1 Model and data

```
julia --project=julia 1_model/03_spinup.jl         # T31 spin-up -> results/03_spinup/.../final_state.csv
julia --project=julia 1_model/05_t85_run.jl        # T85: 5 years spin-up + 20 years data (about 1 h)
julia --project=julia 2_data/B1_data.jl            # 20 years of T31 states with 40-min and 6-h targets (about 5 min)
julia --project=julia 2_data/B1_augment.jl         # randomly perturbed states with model targets
julia --project=julia 2_data/B2_transforms.jl      # fixed spectral <-> Gaussian-grid matrices
julia --project=julia 2_data/C1_data.jl            # T85 data truncated to T31 (truth of C)
```

### 6.2 Emulators

One pipeline call trains a family for the given seeds. The steps are training (40 epochs), the `_aug`
step (0 and B only), DAgger states, true targets for these states, the `_dag` fine-tune and the
Jacobians at the 50 test states. The calls run one GPU job at a time and take about 2 h per emulator
and seed.

```
PYTHON=python bash 3_emulators/pipeline_0B.sh 0 1 2    # 0_s*, B_s* and their _aug / _dag versions
PYTHON=python bash 3_emulators/pipeline_C.sh 0 1 2     # C_s* and C_s*_dag
python 3_emulators/B2_evaluate.py                      # skill, 1-year stability, climate (0, B)
python 3_emulators/B2_evaluate.py --emulator C         # the same for C
```

Retraining will not reproduce the weights bit for bit, because cuDNN is not deterministic. The
differences between reruns should be of the size of the seed spread reported in the paper.

Several plain emulators diverge in long free runs. This is expected and is the reason for DAgger.
For C, the T85 model can blow up on a few off-attractor DAgger states. `C1_drop_nonfinite.py`, which
the pipeline calls, removes those pairs.

### 6.3 Measurements

```
# implementation checks and the model's own contraction (App. A, D)
python 4_experiments/02_validation.py                    # Hénon and Lorenz-63 checks
julia --project=julia 4_experiments/A2_fd_jacobians.jl   # FD Jacobians of the model maps (writes A2_fd/params.json)
python 4_experiments/A1_analytic.py                      # analytic per-degree contraction (reads A2_fd/params.json)
python 4_experiments/A2_compare.py                       # FD vs analytic
julia --project=julia 4_experiments/A3_twins.jl          # T_p vs time step and hyperdiffusion (App. E)
python 4_experiments/A3_analysis.py

# positive control: filters with known Δσ (Sec. 3.1, Fig. 2)
julia --project=julia 4_experiments/PC1_jacobians.jl
python 4_experiments/PC1_analysis.py
julia --project=julia 4_experiments/PC2_twins.jl         # also the model's own twin experiment (PC2/base)
python 4_experiments/PC2_analysis.py

# contraction of the emulators (Sec. 3.2, Fig. 3)
julia --project=julia 4_experiments/T1_base.jl           # the 50 states + model Jacobians
python 4_experiments/T1_emulators.py                     # all emulators (the pipelines already ran this)
python 4_experiments/T1_analysis.py
julia --project=julia 4_experiments/T1c_blocks_base.jl
python 4_experiments/T1c_blocks_emulators.py 0_s0 0_s0_dag 0_s1 0_s1_dag 0_s2 0_s2_dag \
       B_s0 B_s0_dag B_s1 B_s1_dag B_s2 B_s2_dag C_s0 C_s0_dag C_s1 C_s1_dag C_s2 C_s2_dag
python 4_experiments/T1c_blocks_analysis.py
julia --project=julia 4_experiments/T1_svd_base.jl       # one-step singular values (App. E)
python 4_experiments/T1_emulators.py --svd
python 4_experiments/T1_svd_analysis.py

# error growth (Sec. 3.3, Fig. 4)
python 4_experiments/T2_twins.py 0_s0_dag 0_s1_dag 0_s2_dag B_s0_dag B_s1_dag B_s2_dag C_s0_dag C_s1_dag C_s2_dag
julia --project=julia 4_experiments/C3_t85_twins.jl      # T85 truth of C (about 50 min)
python 4_experiments/T2_analysis.py
julia --project=julia 4_experiments/T2_small_base.jl     # perturbation at l >= 21 only, model
python 4_experiments/T2_twins.py --small 0_s0_dag 0_s1_dag 0_s2_dag B_s0_dag B_s1_dag B_s2_dag
python 4_experiments/T2_small_analysis.py

# Lyapunov spectra and budgets (Sec. 3.4, Fig. 5)
julia --project=julia 4_experiments/T3_traj.jl           # 90-day model trajectories
julia --project=julia 4_experiments/T3_base.jl phi_40min # about 4.5 h
julia --project=julia 4_experiments/T3_base.jl phi_6h    # about 1.5 h
python 4_experiments/T3_emulators.py 0_s0 0_s0_dag 0_s1 0_s1_dag 0_s2 0_s2_dag \
       B_s0 B_s0_dag B_s1 B_s1_dag B_s2 B_s2_dag C_s0 C_s0_dag C_s1 C_s1_dag C_s2 C_s2_dag
                                                         # about 1 h per 0 model, 7 min per B or C model
python 4_experiments/T3_analysis.py
python 4_experiments/T4_conservation.py                  # energy and enstrophy budgets
python 4_experiments/T4_budget_per_l.py
```

Then draw the figures as in Section 5.

**Reruns.** `T1_emulators.py` and `T1c_blocks_emulators.py` collect all models in one CSV. When a
model is rerun, its old rows are replaced, so no rows are duplicated. All other scripts overwrite
their output folder.

## 7. Where each part of the report comes from

| report | scripts | results |
|---|---|---|
| Fig. 1, CNN pipeline | `5_figures/fig1.py` | `B2_emulators/B_s0_dag`, `B1_data` |
| Fig. 2, scale of σ, positive control | `A1_analytic.py`, `PC2_twins.jl`, `PC2_analysis.py`; `fig2.py` | `A1_analytic`, `PC2` |
| Fig. 3, Δσ and block decomposition | `T1_*`, `T1c_blocks_*`; `fig3.py` | `T1` |
| Fig. 4, error growth | `T2_twins.py`, `C3_t85_twins.jl`, `T2_small_*`; `fig4.py` | `T2`, `T2_small` |
| Fig. 5, λ₁, pair sums, budgets | `T3_*`, `T4_*`; `fig5.py` | `T3`, `T4` |
| Table 2 | summaries of the steps above | `T1/summary.md`, `T1/blocks_summary.md`, `T2/summary.md`, `T2_small/summary.md`, `T3/summary.md` |
| Sec. 2.2, App. C, emulators | `2_data/*`, `3_emulators/*` | `B1_data`, `B2_emulators` (incl. `eval`, `eval_C`) |
| App. A, σ of the model and of the discrete map | `A1_analytic.py`, `A2_fd_jacobians.jl`, `A2_compare.py` | `A1_analytic`, `A2_fd` |
| App. D, implementation checks | `02_validation.py`, `PC1_*`, `T3_*` (Σ ln R_ii check in `T3/check_*.txt`) | `02_validation`, `PC1`, `T3` |
| App. E, supplementary | `A3_*`, `T1_svd_*`, `T1c_blocks_*` (per-degree ratios) | `A3_twins`, `T1` |

## 8. Not included

This repository contains only what the report uses. Exploratory scripts of the project (spin-up plots,
explainer figures of the restart map, a resume script) are not included; they are not needed to
reproduce the report. The stored results (`results/`, 2.3 GB) are not included either.
