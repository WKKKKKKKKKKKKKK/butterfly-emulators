"""Figure 4: no emulator is less chaotic or closer to the paired (reversible) structure, and Delta sigma is not
a property of the state budget.

(a) leading Lyapunov exponent lambda_1 (T.3, Benettin along the physical trajectory); bar = mean over seeds,
    error bar = range; dashed line = physics. results/T3/spectrum_<model>.csv
(b) spread (sd) of the pair sums s_i = lambda_i + lambda_{N+1-i}, i = 1..20; H_B predicts a spread below physics.
(c) one-step enstrophy budget error per degree, emulator - physics, % per day of the climatological Z_l;
    plain B (Delta sigma = -31 %) and B DAgger (Delta sigma ~ 0); line = mean over seeds, band = range.
    results/T4/budget_per_l.csv
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from style import RES, TEXTWIDTH, EMU, LS, GREY, panel_labels, save

D = RES / "T3"
K = 20
GROUPS = [("0", "plain"), ("0", "dag"), ("B", "plain"), ("B", "dag"), ("C", "plain"), ("C", "dag")]


def stats(name):
    lam = pd.read_csv(D / f"spectrum_{name}.csv")["lambda"].to_numpy()
    s = lam[:K] + lam[::-1][:K]
    return lam[0], s.std(ddof=1)


def members(e, v):
    ms = [f"{e}_s{s}" + ("_dag" if v == "dag" else "") for s in range(3)]
    return [m for m in ms if (D / f"spectrum_{m}.csv").exists()]


phys = {k: stats(k) for k in ("phi_40min", "phi_6h")}
fig, ax = plt.subplots(1, 3, figsize=(TEXTWIDTH, 2.55), gridspec_kw=dict(width_ratios=[1, 1, 1.25]))
XPOS = [3 * "0BC".index(e) + (v == "dag") for e, v in GROUPS]     # pairs: plain, DAgger
LIM = (0.3, 2.0)                                       # y limits of (a) and (b)

for p, (a, lim) in enumerate(zip(ax[:2], LIM)):
    for i, (e, v) in zip(XPOS, GROUPS):
        vals = np.array([stats(m)[p] for m in members(e, v)])
        m = vals.mean()
        filled = v == "dag"
        a.bar(i, min(m, lim), width=0.62, color=EMU[e] if filled else "white", edgecolor=EMU[e], lw=0.9,
              alpha=0.35 if filled else 1)
        if len(vals) > 1 and vals.max() < lim:
            a.errorbar(i, m, yerr=[[m - vals.min()], [vals.max() - m]], fmt="none", ecolor="black",
                       elinewidth=0.7, capsize=2)
        if m > lim:                                    # clipped bar: print its value
            txt = f"{vals.min():.1f}–{vals.max():.1f}" if len(vals) > 1 else f"{vals[0]:.2f}"
            a.text(i, lim * 0.97, txt, ha="center", va="top", fontsize=6.5, rotation=90)
    ref = np.mean([phys[k][p] for k in phys])
    a.axhline(ref, color="black", lw=0.9, ls=(0, (3, 1.5)))
    a.set_xticks([0.5, 3.5, 6.5], ["0", "B", "C"])
    a.set_xlim(-0.6, 7.6)
    a.set_ylim(0, lim)
ax[0].set_ylabel(r"$\lambda_1$ (day$^{-1}$)")
fig.legend(handles=[Patch(facecolor="white", edgecolor=GREY, lw=0.9, label="plain"),
                    Patch(color=GREY, alpha=0.35, lw=0, label="DAgger"),
                    Line2D([], [], color="black", lw=0.9, ls=(0, (3, 1.5)), label="physics")],
           loc="outside upper center", ncol=3)
ax[1].set_ylabel(r"pair-sum spread (day$^{-1}$)")

b = pd.read_csv(RES / "T4" / "budget_per_l.csv")
for v, dsig in (("plain", r"$-31\%$"), ("dag", r"$\approx 0$")):
    M = np.array([b[b.model == m].sort_values("l").dZ_pct_day.to_numpy()
                  for m in [f"B_s{s}" + ("_dag" if v == "dag" else "") for s in range(3)]])[:, 1:]
    lv = np.arange(2, 32)
    ax[2].fill_between(lv, M.min(0), M.max(0), color=EMU["B"], alpha=0.2, lw=0)
    ax[2].plot(lv, M.mean(0), color=EMU["B"], ls=LS[v],
               label=f"B {'DAgger' if v == 'dag' else 'plain'} ($\\Delta\\sigma$ {dsig})")
ax[2].axhline(0, color="black", lw=0.6)
ax[2].set(xlabel="degree $l$", ylabel="enstrophy budget error\n(% of $Z_l$ per day)", xlim=(2, 31))
ax[2].legend(loc="lower left")

panel_labels(ax)
save(fig, "fig5")
