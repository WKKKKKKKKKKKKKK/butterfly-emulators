# butterfly-emulators

Code for the report *Hidden Dissipation or Reduced Irreversibility? Phase-Space Contraction and Error
Growth in AI Emulators of Barotropic Flow* (AMCS 255, KAUST).

CNN emulators of the T31 barotropic vorticity model (SpeedyWeather.jl) are compared with the model
through their phase-space contraction, error growth in twin experiments and Lyapunov spectra.

**Emulators:** `0` (40-min step), `B` (6-h step), `C` (6-h step, trained on T85 truncated to T31).
Names such as `B_s1_dag` give the seed (`_s0`–`_s2`) and the version: none = plain, `_aug` =
perturbed-state fine-tune, `_dag` = after DAgger.

## Layout

```
src/            model as maps and their Jacobians (Julia), CNN emulator (Python)
1_model/        T31 spin-up, T85 run
2_data/         training data
3_emulators/    training, DAgger, evaluation (pipeline_0B.sh, pipeline_C.sh)
4_experiments/  all measurements
5_figures/      figN.py draws Fig. N of the report
```

All scripts read and write `../results/`, next to this repository (2.3 GB, not included); figures go
to `../report/figures/`. Run everything from the repository root.

## Setup

```
julia --project=julia -e "using Pkg; Pkg.instantiate()"   # Julia 1.12, SpeedyWeather pinned
conda env create -f environment.yml                       # Python 3.11, PyTorch 2.9.1 (CUDA)
```

A GPU is recommended for training. On Windows set `PYTHONUTF8=1`.

## Run order

```
# model and data
julia --project=julia 1_model/03_spinup.jl
julia --project=julia 1_model/05_t85_run.jl              # ~1 h
julia --project=julia 2_data/B1_data.jl
julia --project=julia 2_data/B1_augment.jl
julia --project=julia 2_data/B2_transforms.jl
julia --project=julia 2_data/C1_data.jl

# emulators (~2 h per emulator and seed)
bash 3_emulators/pipeline_0B.sh 0 1 2
bash 3_emulators/pipeline_C.sh 0 1 2
python 3_emulators/B2_evaluate.py
python 3_emulators/B2_evaluate.py --emulator C

# measurements: for each step, the Julia script (model) before the Python scripts
python 4_experiments/02_validation.py                    # checks (App. D)
julia --project=julia 4_experiments/A2_fd_jacobians.jl   # model contraction (App. A)
python 4_experiments/A1_analytic.py
python 4_experiments/A2_compare.py
julia --project=julia 4_experiments/A3_twins.jl          # App. E
python 4_experiments/A3_analysis.py
julia --project=julia 4_experiments/PC1_jacobians.jl     # positive control (Sec. 3.1)
python 4_experiments/PC1_analysis.py
julia --project=julia 4_experiments/PC2_twins.jl
python 4_experiments/PC2_analysis.py
julia --project=julia 4_experiments/T1_base.jl           # Δσ (Sec. 3.2)
python 4_experiments/T1_emulators.py
python 4_experiments/T1_analysis.py
julia --project=julia 4_experiments/T1c_blocks_base.jl   # block decomposition (Sec. 3.2)
python 4_experiments/T1c_blocks_emulators.py 0_s0 0_s0_dag 0_s1 0_s1_dag 0_s2 0_s2_dag \n       B_s0 B_s0_dag B_s1 B_s1_dag B_s2 B_s2_dag C_s0 C_s0_dag C_s1 C_s1_dag C_s2 C_s2_dag
python 4_experiments/T1c_blocks_analysis.py
julia --project=julia 4_experiments/T1_svd_base.jl       # singular values (App. E)
python 4_experiments/T1_emulators.py --svd
python 4_experiments/T1_svd_analysis.py
python 4_experiments/T2_twins.py 0_s0_dag 0_s1_dag 0_s2_dag \n       B_s0_dag B_s1_dag B_s2_dag C_s0_dag C_s1_dag C_s2_dag   # error growth (Sec. 3.3)
julia --project=julia 4_experiments/C3_t85_twins.jl
python 4_experiments/T2_analysis.py
julia --project=julia 4_experiments/T2_small_base.jl
python 4_experiments/T2_twins.py --small 0_s0_dag 0_s1_dag 0_s2_dag \n       B_s0_dag B_s1_dag B_s2_dag
python 4_experiments/T2_small_analysis.py
julia --project=julia 4_experiments/T3_traj.jl           # Lyapunov spectra (Sec. 3.4)
julia --project=julia 4_experiments/T3_base.jl phi_40min
julia --project=julia 4_experiments/T3_base.jl phi_6h
python 4_experiments/T3_emulators.py 0_s0 0_s0_dag 0_s1 0_s1_dag 0_s2 0_s2_dag \n       B_s0 B_s0_dag B_s1 B_s1_dag B_s2 B_s2_dag C_s0 C_s0_dag C_s1 C_s1_dag C_s2 C_s2_dag
python 4_experiments/T3_analysis.py
python 4_experiments/T4_conservation.py                  # budgets (Sec. 3.4)
python 4_experiments/T4_budget_per_l.py

# figures
cd 5_figures && for f in fig1 fig2 fig3 fig4 fig5; do python $f.py; done
```

## Report ↔ code

| report | scripts | results |
|---|---|---|
| Fig. 1 | `fig1.py` | `B2_emulators/B_s0_dag` |
| Fig. 2 | `A1_analytic.py`, `PC2_*`, `fig2.py` | `A1_analytic`, `PC2` |
| Fig. 3 | `T1_*`, `T1c_blocks_*`, `fig3.py` | `T1` |
| Fig. 4 | `T2_*`, `C3_t85_twins.jl`, `fig4.py` | `T2`, `T2_small` |
| Fig. 5 | `T3_*`, `T4_*`, `fig5.py` | `T3`, `T4` |
| Table 2 | as Figs. 3–5 | `summary.md` in `T1`, `T2`, `T2_small`, `T3` |
| App. A | `A1_analytic.py`, `A2_*` | `A1_analytic`, `A2_fd` |
| App. C | `2_data/`, `3_emulators/` | `B1_data`, `B2_emulators` |
| App. D | `02_validation.py`, `PC1_*`, `T3_*` | `02_validation`, `PC1`, `T3` |
| App. E | `A3_*`, `T1_svd_*`, `T1c_blocks_*` | `A3_twins`, `T1` |
