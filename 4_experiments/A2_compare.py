"""Step A.2: finite-difference Jacobians of the physics maps against the analytic results of A.1.

Reads results/A2_fd/ (4_experiments/A2_fd_jacobians.jl) and results/A1_analytic/analytic.json
(4_experiments/A1_analytic.py); writes results/A2_fd/{summary.md, comparison.png}.

Checks
  1. zero state: ln|det J| of the augmented step against the analytic value (exact test of the
     linear part: drag, hyperdiffusion, RAW filter, β-term)
  2. step test: ln|det J| and A_l against the finite-difference step h
  3. attractor states: nonlinear residual ln|det J| − analytic, its mean, spread and 95% interval
  4. per-degree damping of Φ_6h, A_l, against the linear analytic value
  5. the Python measurement function (src/diagnostics.log_abs_det) gives the same ln|det J|
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]   # project root (results/ lives there)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from diagnostics import DTYPE, log_abs_det  # noqa: E402

RES = ROOT / "results" / "A2_fd"
DAY, T6H = 86400.0, 6 * 3600.0
an = json.loads((ROOT / "results" / "A1_analytic" / "analytic.json").read_text())["dt40_hd4"]
lay = json.loads((RES / "layout.json").read_text())
N, dt = lay["N"], lay["dt"]
zero = pd.read_csv(RES / "zero_state.csv")
step = pd.read_csv(RES / "steptest.csv")
st = pd.read_csv(RES / "states.csv")
Al = pd.read_csv(RES / "Al_states.csv").drop(columns="state").to_numpy()
ls = np.arange(1, 32)
rng = np.random.default_rng(0)


def ci95(x, n_boot=10000):
    b = rng.choice(x, size=(n_boot, len(x))).mean(1)
    return np.percentile(b, [2.5, 97.5])


md = ["# Step A.2 – finite-difference Jacobians vs analytic (main configuration dt40_hd4)", ""]

# 1. zero state
z_aug = zero[zero.quantity == "logdet_aug"].value.item()
z_phi = zero[zero.quantity == "logdet_phi"].value.item()
md += ["## 1. Zero state (linear part only)", "", "| map | ln\\|det J\\| finite differences | analytic | relative difference |",
       "|---|---|---|---|",
       f"| augmented leapfrog step | {z_aug:.9f} | {an['logdet_aug']:.9f} | {abs(z_aug / an['logdet_aug'] - 1):.1e} |",
       f"| Φ_6h | {z_phi:.6f} | {an['logdet_phi_linear']:.6f} | {abs(z_phi / an['logdet_phi_linear'] - 1):.1e} |", "",
       "The augmented step at ζ = 0 is exactly linear, so it tests the derivation to round-off. Φ_6h is not: over 6 h "
       "the forcing builds a weak zonal flow whose advection enters the Jacobian, so a small difference is expected there.", ""]

# 2. step test
ref = {m: step[(step["map"] == m) & (step.h_rel == 1e-4)].logdet.item() for m in ("aug", "phi")}
Al_step = step[step["map"] == "phi"].set_index("h_rel")[[f"A_{l}" for l in ls]]
window = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
Al_change = (Al_step.loc[window].max() / Al_step.loc[window].min() - 1).max()
md += ["## 2. Finite-difference step", "",
       "| h (relative to rms state) | ln\\|det\\| aug − value at 1e-4 | ln\\|det\\| Φ_6h − value at 1e-4 |", "|---|---|---|"]
for h in sorted(step.h_rel.unique(), reverse=True):
    da = step[(step["map"] == "aug") & (step.h_rel == h)].logdet.item() - ref["aug"]
    dp = step[(step["map"] == "phi") & (step.h_rel == h)].logdet.item() - ref["phi"]
    md.append(f"| {h:.0e} | {da:+.1e} | {dp:+.1e} |")
md += ["", f"Largest relative change of any A_l for h from 1e-2 to 1e-6 (100× and more): {Al_change:.1e} (criterion < 1%).",
       "The augmented step is quadratic in the state, so central differences are exact for any h up to round-off.", ""]

# 3. attractor states
rows = []
for col, key, T, dof in (("logdet_aug", "logdet_aug", dt, 2 * N), ("logdet_phi", "logdet_phi_linear", T6H, N)):
    x = st[col].to_numpy()
    resid = x - an[key]
    lo, hi = ci95(x)
    rows.append((col, x.mean(), x.std(ddof=1), lo, hi, an[key], resid.mean(), resid.mean() / abs(an[key]),
                 -x.mean() / T * DAY, -an[key] / T * DAY))
md += ["## 3. Attractor states (20 states, 10 days apart)", "",
       "| map | mean ln\\|det\\| | std | 95% interval of mean | analytic (linear part) | nonlinear residual | relative | σ measured (1/day) | σ analytic (1/day) |",
       "|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    md.append(f"| {r[0][7:]} | {r[1]:.5f} | {r[2]:.1e} | [{r[3]:.5f}, {r[4]:.5f}] | {r[5]:.5f} | {r[6]:+.4f} | {r[7]:+.1e} | {r[8]:.2f} | {r[9]:.2f} |")
md += ["", "Advection does not contract phase space to first order (zero diagonal), so the measured value differs from "
       "the analytic linear value only by a small, state-dependent second-order residual.", ""]

# 4. per-degree damping of Φ_6h
Al_mean = Al.mean(0)
rate_meas = -np.log(Al_mean) / T6H * DAY
rate_an = np.array(an["rate_phi"])
rate_cont = np.array(an["rate_cont"])
dev = np.abs(rate_meas - rate_an) / rate_an
md += ["## 4. Per-degree damping of Φ_6h", "",
       f"Rate −ln(A_l)/6 h, mean over states: largest relative difference to the linear analytic rate "
       f"{dev.max():.1e} at l = {ls[dev.argmax()]}; at l ≥ 20 at most {dev[ls >= 20].max():.1e}.",
       "At low l the analytic rate is only the drag (0.1/day), and A_l also contains the redistribution of variance between "
       "degrees by advection over 6 h, so it reads more damping than the linear part there.", ""]

# 5. Python measurement code on the same Jacobians
Ja = torch.from_numpy(np.fromfile(RES / "J_aug_1.bin", dtype=np.float64).reshape(2 * N, 2 * N, order="F")).to(DTYPE)
Jp = torch.from_numpy(np.fromfile(RES / "J_phi_1.bin", dtype=np.float64).reshape(N, N, order="F")).to(DTYPE)
py_a, py_p = log_abs_det(Ja).item(), log_abs_det(Jp).item()
jl_a, jl_p = st.logdet_aug[0], st.logdet_phi[0]
md += ["## 5. Same Jacobians through `src/diagnostics.log_abs_det`", "",
       f"augmented: Julia {jl_a:.10f}, Python {py_a:.10f} (difference {abs(py_a - jl_a):.1e}); "
       f"Φ_6h: Julia {jl_p:.10f}, Python {py_p:.10f} (difference {abs(py_p - jl_p):.1e}).", "", "![comparison](comparison.png)"]

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for m, lab in (("aug", "augmented step"), ("phi", r"$\Phi_{6h}$")):
    s = step[step["map"] == m]
    ax[0].loglog(s.h_rel, np.abs(s.logdet - ref[m]) + 1e-16, "o-", label=lab)
ax[0].set(xlabel="finite-difference step h (relative)", ylabel=r"|ln|det J|(h) − ln|det J|(1e-4)|", title="Step test")
ax[0].legend(frameon=False)
ax[1].plot(st.state, st.logdet_aug - an["logdet_aug"], "o-", label="augmented step")
ax[1].plot(st.state, st.logdet_phi - an["logdet_phi_linear"], "s-", label=r"$\Phi_{6h}$")
ax[1].axhline(0, c="k", lw=0.6)
ax[1].set(xlabel="state", ylabel="ln|det J| − analytic linear value", title="Nonlinear residual on the attractor")
ax[1].legend(frameon=False)
ax[2].semilogy(ls, rate_cont, lw=3, alpha=0.4, label=r"continuous $\nu_l + c$")
ax[2].semilogy(ls, rate_an, "--", label=r"$\Phi_{6h}$ analytic (linear)")
ax[2].semilogy(ls, rate_meas, "o", ms=3, label=r"$\Phi_{6h}$ measured $-\ln A_l / 6$h")
ax[2].set(xlabel="degree l", ylabel="damping rate (1/day)", title="Per-degree damping")
ax[2].legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(RES / "comparison.png", dpi=140)
(RES / "summary.md").write_text("\n".join(md), encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8")
print("\n".join(md))
