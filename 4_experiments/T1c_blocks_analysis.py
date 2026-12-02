"""Step T.1c analysis: split Delta sigma into large scales, small scales and cross-scale coupling.

sigma_X = -ld_X / T (1/day); Delta = emulator - its physics map, paired on the 50 states:
  full      = LL + SS + coupling        (exact; coupling = ld_full - ld_LL - ld_SS)
  diag      per-degree diagonal blocks (what R_l sees); full - diag = all inter-degree coupling
Reads results/T1/{base,emu}_blocks.csv, writes results/T1/blocks_summary.md.
"""
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(__file__).resolve().parents[2] / "results" / "T1"
b = pd.read_csv(D / "base_blocks.csv")
e = pd.read_csv(D / "emu_blocks.csv")
for df, tcol in ((b, "T_s"), (e, None)):
    T = df[tcol] / 86400 if tcol else df.step_h / 24
    for k in ("full", "LL", "SS", "diag"):
        df["s_" + k] = -df["ld_" + k] / T
    df["s_cpl"] = df.s_full - df.s_LL - df.s_SS
    df["s_offdiag"] = df.s_full - df.s_diag

cols = ["s_full", "s_LL", "s_SS", "s_cpl", "s_offdiag"]
rows = []
for name, g in e.groupby("model", sort=False):
    base = b[b["map"] == ("phi_40min" if name.startswith("0_") else "phi_6h")].set_index("state")
    d = g.set_index("state")[cols] - base.loc[g.state, cols].to_numpy()
    rows.append(dict(model=name, **{c: d[c].mean() for c in cols}, sigma_base=base.s_full.mean()))
df = pd.DataFrame(rows)

md = ["# T.1c – where does Δσ sit?", "",
      "Δ (1/day, emulator − physics, mean over 50 states). L: 2 ≤ l ≤ 20, S: 21 ≤ l ≤ 31.",
      "full = LL + SS + coupling (exact). 'off-diagonal' = full − Σ_l (per-degree diagonal blocks), i.e. what R_l misses.", "",
      "| model | Δσ full | Δσ/σ | large scales (LL) | small scales (SS) | L–S coupling | all off-diagonal |",
      "|---|---|---|---|---|---|---|"]
for r in df.itertuples():
    md.append(f"| {r.model} | {r.s_full:+.1f} | {100 * r.s_full / r.sigma_base:+.1f}% | {r.s_LL:+.1f} | {r.s_SS:+.1f} | "
              f"{r.s_cpl:+.1f} | {r.s_offdiag:+.1f} |")
md += ["", "Physics (1/day): " + ", ".join(
    f"{m}: full {g.s_full.mean():.1f}, LL {g.s_LL.mean():.1f}, SS {g.s_SS.mean():.1f}, coupling {g.s_cpl.mean():+.1f}, "
    f"off-diagonal {g.s_offdiag.mean():+.1f}" for m, g in b.groupby("map"))]
(D / "blocks_summary.md").write_text("\n".join(md), encoding="utf-8")
print("\n".join(md))
