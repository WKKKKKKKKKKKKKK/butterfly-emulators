"""Step A.1: per-wavenumber damping and contraction of the discrete model, from the scheme alone.

The linear part of the T31 model acts on each coefficient ζ_lm separately: drag -c, β-term
iω_lm (ω_lm = 2Ωm/(l(l+1))), implicit hyperdiffusion D_l = 1/(1 + 2Δt ν_l), RAW filter (w1, w2).
Nonlinear advection does not enter the determinant to first order: its Jacobian has zero
diagonal in any orthogonal basis (∫ a J(a, b) = 0), so A.2 measures only a small residual.

Per mode, the augmented leapfrog map (ζ_n, ζ̄_{n-1}) -> (ζ_{n+1}, ζ̄_n) is the 2×2 matrix
    G = [[(1-w2) a + 2 w2, (1-w2) D - w2], [w1 a + 1 - 2 w1, w1 (1 + D)]],  a = 2Δt D (-c + iω),
with det G = w1 a + K, K = 2 w1 w2 (1 + D) - ((1-w2) D - w2)(1 - 2 w1).
The restart map Φ_6h (Euler Δt/2, leapfrog Δt, then 2Δt with RAW) is a scalar recursion per mode.

Reads results/A2_fd/params.json (written by 4_experiments/A2_fd_jacobians.jl); writes
results/A1_analytic/{analytic.json, summary.md, damping.png}.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]   # project root (results/ lives there)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from linear_scheme import T6H, TRUNC, aug_matrix, modes, restart_gain, scheme  # noqa: E402

OUT = ROOT / "results" / "A1_analytic"
OUT.mkdir(parents=True, exist_ok=True)
DAY = 86400.0
params = json.loads((ROOT / "results" / "A2_fd" / "params.json").read_text())

res, md = {}, ["# Step A.1 – analytic damping and contraction (linear part of the scheme)", "",
               "Rates per day; σ = −(1/T)·ln|det J| (positive = contraction), summed over all degrees of freedom.", "",
               "| config | Δt (s) | σ continuous eq. (N dof) | σ augmented leapfrog (2N dof) | of which RAW filter | σ Φ_6h, linear part (N dof) |",
               "|---|---|---|---|---|---|"]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for name, p in params.items():
    dt, c, w1, w2, nu, D = scheme(p)
    ls = np.arange(1, TRUNC)
    sig_cont = sum(n * (nu[l] + c) for l, m, n in modes()) * DAY
    logdet_aug = sum(n * np.log(abs(np.linalg.det(aug_matrix(p, l, m)))) for l, m, n in modes())
    logdet_aug_nofilter = sum(n * np.log(D[l]) for l, m, n in modes())   # det = det D exactly without RAW
    logdet_phi = sum(n * np.log(abs(restart_gain(p, l, m))) for l, m, n in modes())
    sig_aug, sig_raw = -logdet_aug / dt * DAY, -(logdet_aug - logdet_aug_nofilter) / dt * DAY
    sig_phi = -logdet_phi / T6H * DAY
    # per-degree rates (m = 0 mode): continuous, physical and computational leapfrog modes, Φ_6h
    ev = np.array([sorted(abs(np.linalg.eigvals(aug_matrix(p, l, 0))), reverse=True) for l in ls])
    rate_phys, rate_comp = -np.log(ev[:, 0]) / dt * DAY, -np.log(ev[:, 1]) / dt * DAY
    rate_cont = (nu[ls] + c) * DAY
    A_l = np.array([np.sqrt(sum(n * abs(restart_gain(p, l, m)) ** 2 for ll, m, n in modes() if ll == l) / (2 * l + 1))
                    for l in ls])
    rate_phi = -np.log(A_l) / T6H * DAY
    res[name] = dict(dt=dt, sigma_cont=sig_cont, sigma_aug=sig_aug, sigma_aug_raw=sig_raw, sigma_phi_linear=sig_phi,
                     logdet_aug=logdet_aug, logdet_phi_linear=logdet_phi, l=ls.tolist(), rate_cont=rate_cont.tolist(),
                     rate_phys=rate_phys.tolist(), rate_comp=rate_comp.tolist(), A_l_phi=A_l.tolist(),
                     rate_phi=rate_phi.tolist())
    md.append(f"| {name} | {dt:.0f} | {sig_cont:.2f} | {sig_aug:.1f} | {sig_raw:.1f} | {sig_phi:.2f} |")
    line, = ax[0].semilogy(ls, rate_cont, lw=2, alpha=0.4, label=f"{name}: continuous ν_l + c")
    ax[0].semilogy(ls, rate_phys, "--", c=line.get_color(), label=f"{name}: leapfrog physical mode")
    ax[0].semilogy(ls, rate_phi, ":", c=line.get_color(), label=f"{name}: Φ_6h (linear)")
    ax[1].plot(ls, rate_comp, c=line.get_color(), label=name)

ax[0].set(xlabel="degree l", ylabel="damping rate (1/day)", title="Physical damping per degree (m = 0)")
ax[0].legend(fontsize=6, frameon=False, ncol=2)
ax[1].set(xlabel="degree l", ylabel="damping rate (1/day)", title="Leapfrog computational mode (m = 0)")
ax[1].legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(OUT / "damping.png", dpi=140)
(OUT / "analytic.json").write_text(json.dumps(res, indent=1))
main = res["dt40_hd4"]
md += ["", f"Main configuration (dt40_hd4): ln|det J_aug| = {main['logdet_aug']:.6f} per step, "
           f"ln|det J_Φ6h| (linear part) = {main['logdet_phi_linear']:.6f}.", "", "![damping](damping.png)"]
(OUT / "summary.md").write_text("\n".join(md), encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8")
print("\n".join(md))
