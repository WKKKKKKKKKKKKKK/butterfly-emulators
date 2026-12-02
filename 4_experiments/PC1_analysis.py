"""Step PC.1: does the measurement pipeline recover a known extra dissipation?

Reads results/PC1/{params.json, logdet.csv, Al.csv} (4_experiments/PC1_jacobians.jl); writes
results/PC1/{summary.md, pc1.png}.

For every positive-control map and state: Δσ = −(ln|det J_pc| − ln|det J_base|)/6 h, paired over
the same 50 states, with a bootstrap 95% interval of the mean. Expected values:
  (a) post-filter: exact, Δσ = Σ_dof ν_x,l (state-independent)
  (b) in-dynamics: linear part of the scheme (src/linear_scheme.py) with the stronger diffusion,
      minus the same for the base; the nonlinear residual is not included
Per degree: ratio R_l = A_l^pc / A_l^base (mean over states) and the equivalent extra
hyperdiffusion ν_eff,l = −ln(R_l)/6 h, against the true extra diffusion ν_x,l.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]   # project root (results/ lives there)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from linear_scheme import T6H, A_l_restart, logdet_restart, modes  # noqa: E402

RES = ROOT / "results" / "PC1"
DAY = 86400.0
rng = np.random.default_rng(0)
P = json.loads((RES / "params.json").read_text())
raw = json.loads((ROOT / "results" / "A2_fd" / "params.json").read_text())["dt40_hd4"]
base_p = dict(raw)
ld = pd.read_csv(RES / "logdet.csv").pivot(index="state", columns="map", values="logdet")
Al = pd.read_csv(RES / "Al.csv").set_index(["state", "map"])
ls = np.arange(1, 32)
n_states = len(ld)


def boot_ci(x, n=10000):
    m = rng.choice(x, size=(n, len(x))).mean(1)
    return np.percentile(m, [2.5, 97.5])


nu_b = np.array(P["base"]["nu_l"])
lin_base = logdet_restart(base_p)
Al_lin_base = A_l_restart(base_p)
rows, curves = [], {}
for key, pc in P.items():
    if key == "base":
        continue
    tau = pc["tau_min"]
    nu_x = np.array(pc["nu_l"]) - nu_b
    exact_a = sum(n * nu_x[l] for l, m, n in modes()) * DAY
    pc_p = dict(base_p, nu_l=pc["nu_l"], D_l=pc["D_l"])
    lin_b = -(logdet_restart(pc_p) - lin_base) / T6H * DAY
    R_lin_b = A_l_restart(pc_p) / Al_lin_base
    for kind, expected in (("a", exact_a), ("b", lin_b)):
        name = f"{kind}_{tau}min"
        d = -(ld[name] - ld["base"]).to_numpy() / T6H * DAY
        lo, hi = boot_ci(d)
        ratio = (Al.xs(name, level="map").to_numpy() / Al.xs("base", level="map").to_numpy()).mean(0)
        nu_eff = -np.log(ratio) / T6H
        R_exp = R_lin_b if kind == "b" else np.array(pc["filter_l"])[ls]
        curves[name] = (nu_x, nu_eff, R_exp)
        big = np.abs(np.log(R_exp)) > 0.01                        # degrees with > 1% expected damping
        ratio_err = np.max(np.abs(np.log(ratio[big]) / np.log(R_exp[big]) - 1)) if big.any() else np.nan
        rows.append(dict(control=name, tau_min=tau, expected=expected, mean=d.mean(), std=d.std(ddof=1), lo=lo, hi=hi,
                         inside=lo - 1e-9 * expected <= expected <= hi + 1e-9 * expected, rel_err=d.mean() / expected - 1,
                         ratio_err=ratio_err, n_big=int(big.sum())))
df = pd.DataFrame(rows)

sig_base = -ld["base"].to_numpy() / T6H * DAY
se_unpaired = sig_base.std(ddof=1) / np.sqrt(n_states)
b = df[df.control.str.startswith("b")]
se_paired = (b["std"] / np.sqrt(n_states)).min()

md = ["# Step PC.1 – positive control: recovering a known extra dissipation", "",
      f"{n_states} states of the main configuration, 10 days apart; base σ = {sig_base.mean():.2f} /day "
      f"(std over states {sig_base.std(ddof=1):.3f}). Δσ in 1/day, bootstrap 95% interval of the mean.", "",
      "(a) post-filter F ∘ Φ_6h (exact expectation); (b) extra hyperdiffusion inside the dynamics (expectation = linear part only).", "",
      "| control | total diffusion time scale | expected Δσ | measured Δσ | std over states | 95% interval | inside | relative error | per-degree: max \\|ln R_l / ln R_l,expected − 1\\| (degrees) |",
      "|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    md.append(f"| {r['control']} | {r['tau_min']} min | {r['expected']:.3f} | {r['mean']:.3f} | {r['std']:.1e} | "
              f"[{r['lo']:.3f}, {r['hi']:.3f}] | {'yes' if r['inside'] else 'no'} | {r['rel_err']:+.1e} | {r['ratio_err']:.1e} ({r['n_big']}) |")
md += ["", "R_l = A_l^pc / A_l^base; expected R_l: the filter factor for (a), the linear scheme for (b), "
       "compared at degrees with more than 1% expected damping. For (b) the expectation leaves out the nonlinear "
       "interaction of the extra damping with advection.", "", "## Detection limit", "",
       f"- Paired (emulator and base evaluated at the same states, as planned): standard error of the mean Δσ "
       f"≈ {se_paired:.4f} /day for in-dynamics dissipation, so Δσ ≳ {2 * se_paired:.3f} /day "
       f"({2 * se_paired / sig_base.mean():.1e} of σ_base) is detectable at 2 standard errors.",
       f"- Unpaired (σ of two maps from different state sets): standard error ≈ {se_unpaired:.4f} /day, "
       f"limit ≈ {2 * np.sqrt(2) * se_unpaired:.3f} /day.", "", "![pc1](pc1.png)"]
(RES / "summary.md").write_text("\n".join(md), encoding="utf-8")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
ax[0].plot(df.expected, df["mean"], "o")
for _, r in df.iterrows():
    ax[0].errorbar(r.expected, r["mean"], yerr=[[r["mean"] - r.lo], [r.hi - r["mean"]]], fmt="none", c="k")
    ax[0].annotate(r.control, (r.expected, r["mean"]), fontsize=7, xytext=(4, -8), textcoords="offset points")
lim = [0, df.expected.max() * 1.1]
ax[0].plot(lim, lim, "k--", lw=0.7)
ax[0].set(xlabel="expected Δσ (1/day)", ylabel="measured Δσ (1/day)", title="Δσ: measured vs expected")
for name, (nu_x, nu_eff, _) in curves.items():
    if name.endswith("60min") or name.endswith("180min"):
        line, = ax[1].semilogy(ls, nu_x[ls] * DAY, lw=3, alpha=0.3)
        ax[1].semilogy(ls, nu_eff * DAY, "o" if name.startswith("a") else "x", ms=4, c=line.get_color(), label=name)
ax[1].set(xlabel="degree l", ylabel="extra diffusion (1/day)", title=r"$\nu_{\rm eff}$ from $A_l^{pc}/A_l^{base}$ (marks) vs true $\nu_x$ (lines)")
ax[1].legend(fontsize=7, frameon=False)
for name, (nu_x, nu_eff, R_exp) in curves.items():
    if name.startswith("b"):
        line, = ax[2].plot(ls, np.exp(-nu_eff * T6H), "x", ms=4, label=f"{name} measured")
        ax[2].plot(ls, R_exp, "-", c=line.get_color(), lw=0.8)
ax[2].set(xlabel="degree l", ylabel=r"$A_l^{pc}/A_l^{base}$", title="(b) per-degree ratio vs linear expectation (lines)")
ax[2].legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(RES / "pc1.png", dpi=140)
sys.stdout.reconfigure(encoding="utf-8")
print("\n".join(md))
