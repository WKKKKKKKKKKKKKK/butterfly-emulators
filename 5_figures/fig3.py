"""Figure 2: the emulators' contraction differs from physics at small scales, with a sign set by the coarse-graining.

(a) Delta sigma / sigma_base (%) per emulator and version; one point per seed (mean over the 50 paired
    states of T.1); bar = mean over the 3 seeds, error bar = range (min-max) over seeds. results/T1/delta_sigma.csv
(b) exact block decomposition of Delta sigma (1/day): large-scale block (2 <= l <= 20), small-scale block
    (21 <= l <= 31) and their coupling; bar = mean over seeds, error bar = range over seeds. results/T1/{base,emu}_blocks.csv
    (the per-degree ratio R_l is not used: within 6 h advection moves perturbations between degrees, which R_l misses)
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.patches import Patch

from style import RES, TEXTWIDTH, EMU, GREY, panel_labels, save

D = RES / "T1"
GROUPS = [("0", "plain"), ("0", "dag"), ("B", "plain"), ("B", "dag"), ("C", "plain"), ("C", "dag")]
STEP_DAYS = {"0": 40 / 60 / 24, "B": 0.25, "C": 0.25}
BASE = {"0": "phi_40min", "B": "phi_6h", "C": "phi_6h"}


def members(e, v):
    return [f"{e}_s{s}" + ("_dag" if v == "dag" else "") for s in range(3)]


ds = pd.read_csv(D / "delta_sigma.csv")
rel = (ds.groupby("model").dsigma.mean() / ds.groupby("model").sigma_base.mean()) * 100

bb, eb = pd.read_csv(D / "base_blocks.csv"), pd.read_csv(D / "emu_blocks.csv")
for df, T in ((bb, bb.T_s / 86400), (eb, eb.step_h / 24)):
    for k in ("full", "LL", "SS"):
        df["s_" + k] = -df["ld_" + k] / T
    df["s_cpl"] = df.s_full - df.s_LL - df.s_SS
COMP = [("s_LL", "large scales"), ("s_SS", "small scales"), ("s_cpl", "coupling")]


def blocks(model, e):
    g = eb[eb.model == model].set_index("state")
    base = bb[bb["map"] == BASE[e]].set_index("state").loc[g.index]
    return [(g[c] - base[c]).mean() for c, _ in COMP]


fig, ax = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.4), gridspec_kw=dict(width_ratios=[1, 1.5]))

XA = [3 * "0BC".index(e) + (v == "dag") for e, v in GROUPS]          # (a): pairs plain, DAgger
XB = [2.6 * "0BC".index(e) + (v == "dag") for e, v in GROUPS]        # (b): pairs of 3-bar groups
for i, (e, v) in zip(XA, GROUPS):
    vals = np.array([rel[m] for m in members(e, v)])
    filled = v == "dag"
    m = vals.mean()
    ax[0].bar(i, m, width=0.62, color=EMU[e] if filled else "white", edgecolor=EMU[e], lw=0.9,
              alpha=0.35 if filled else 1)
    ax[0].errorbar(i, m, yerr=[[m - vals.min()], [vals.max() - m]], fmt="none", ecolor="black", elinewidth=0.7, capsize=2)
ax[0].axhline(0, color="black", lw=0.6)
ax[0].set_xticks([0.5, 3.5, 6.5], ["0", "B", "C"])
ax[0].set_xlim(-0.6, 7.6)
ax[0].legend(handles=[Patch(facecolor="white", edgecolor=GREY, lw=0.9, label="plain"),
                      Patch(color=GREY, alpha=0.35, lw=0, label="DAgger")], loc="lower left")
ax[0].set_ylabel(r"$\Delta\sigma/\sigma_\mathrm{phys}$ (%)")
ax[0].text(0.98, 0.04, "less contraction\nthan physics", transform=ax[0].transAxes, ha="right", va="bottom",
           color=GREY, fontsize=7)

W = 0.26
STYLE = [dict(alpha=0.35), dict(alpha=1.0), dict(alpha=1.0, hatch="////")]
for i, (e, v) in zip(XB, GROUPS):
    vals = np.array([blocks(m, e) for m in members(e, v)])          # (seeds, 3)
    for j, st in enumerate(STYLE):
        x = i + (j - 1) * W
        kw = dict(color=EMU[e], lw=0) if j < 2 else dict(facecolor="white", edgecolor=EMU[e], lw=0.6)
        m = vals[:, j].mean()
        ax[1].bar(x, m, width=W * 0.92, **kw, **{k: a for k, a in st.items() if k == "hatch"},
                  alpha=st["alpha"] if j < 2 else 1)
        ax[1].errorbar(x, m, yerr=[[m - vals[:, j].min()], [vals[:, j].max() - m]], fmt="none", ecolor="black",
                       elinewidth=0.6, capsize=1.5)
ax[1].axhline(0, color="black", lw=0.6)
ax[1].set_xticks(XB, ["plain" if v == "plain" else "DAgger" for e, v in GROUPS], fontsize=6.5)
for k, e in enumerate("0BC"):                                         # emulator name under each pair
    ax[1].text(2.6 * k + 0.5, -0.12, e, transform=ax[1].get_xaxis_transform(), ha="center", va="top", fontsize=8)
ax[1].set_ylabel(r"$\Delta\sigma$ by block (day$^{-1}$)")
ax[1].legend(handles=[Patch(color=GREY, alpha=0.35, lw=0, label=r"large scales ($l\leq20$)"),
                      Patch(color=GREY, lw=0, label="small scales ($l>20$)"),
                      Patch(facecolor="white", edgecolor=GREY, hatch="////", lw=0.6, label="coupling")],
             loc="lower right")

panel_labels(ax)
save(fig, "fig3")
