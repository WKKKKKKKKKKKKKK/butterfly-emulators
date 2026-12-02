"""RQ4 per-degree one-step enstrophy and energy budget error, saved for the report figure.

Same definition as 4_experiments/T4_conservation.py (part 1): on the test pairs (x, y = Φ_T(x)),
dZ_l = mean(Z_l(F(x)) − Z_l(y)) / T, in % per day of the climatological Z_l of the emulator's truth.
Writes results/T4/budget_per_l.csv: model, l, dZ_pct_day, dE_pct_day.

usage: python 4_experiments/T4_budget_per_l.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import emulator as em

dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
meta = em.load_meta()
l = np.array(meta["l"])
w = np.array(meta["energy_weights"])
wz = w * l * (l + 1)
L = np.arange(1, 32)
by_l = lambda q, wt: np.stack([(q[:, l == k] ** 2) @ wt[l == k] for k in L], 1)
MODELS = [f"{e}_s{s}{v}" for e in "0BC" for v in ("", "_dag") for s in range(3)]

clim = {}
for e in "0BC":
    tr = em.load_states(em.TRUTH[e])[em.split_slices(meta)["train"]]
    clim[e] = (by_l(tr, wz).mean(0), by_l(tr, w).mean(0))

rows = []
for name in MODELS:
    e = name[0]
    model, ck = em.load(em.ROOT / "results" / "B2_emulators" / name, dtype=torch.float32, device=dev)
    T = ck["step_hours"] / 24
    x, y = em.pairs(e, "test")
    x = x.astype(np.float32).astype(np.float64)
    with torch.no_grad():
        f = np.concatenate([model(torch.as_tensor(x[i:i + 512], dtype=torch.float32, device=dev)).double().cpu().numpy()
                            for i in range(0, len(x), 512)])
    dZ = 100 * (by_l(f, wz) - by_l(y, wz)).mean(0) / T / clim[e][0]
    dE = 100 * (by_l(f, w) - by_l(y, w)).mean(0) / T / clim[e][1]
    rows += [dict(model=name, l=k, dZ_pct_day=a, dE_pct_day=b) for k, a, b in zip(L, dZ, dE)]
    print(name, "done", flush=True)
pd.DataFrame(rows).to_csv(em.ROOT / "results" / "T4" / "budget_per_l.csv", index=False)
