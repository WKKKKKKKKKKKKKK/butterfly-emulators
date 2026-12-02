"""Step B.2b: states that an emulator actually visits in free rollouts (one DAgger round).

From N_IC states of the training split, roll the emulator out for up to LEAD_MAX days and keep
PER_IC states at random leads (uniform in [1, LEAD_MAX] days; states with energy > 2 × the
climatological mean are dropped). 3_emulators/B1_targets.jl then computes the true restart map of each
state, so the emulator is fine-tuned on the true dynamics where its own rollouts go (no artificial
contraction is taught). Writes results/B1_data/dag_<emulator>[_s<seed>]_x.bin (Float32, row-major (n, N)).

usage: python 3_emulators/B2_dagger_states.py --model results/B2_emulators/B_s0_aug
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import emulator as em

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--n_ic", type=int, default=2000)
p.add_argument("--per_ic", type=int, default=5)
p.add_argument("--lead_max", type=float, default=10.0)
p.add_argument("--chunk", type=int, default=250)
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dev = "cuda" if torch.cuda.is_available() else "cpu"
rng = np.random.default_rng(a.seed)

model, ck = em.load(em.ROOT / a.model, dtype=torch.float32, device=dev)
emu, h = ck["emulator"], ck["step_hours"]
meta = em.load_meta()
w = np.array(meta["energy_weights"])
xtr = em.load_states(em.TRUTH[emu])[em.split_slices(meta)["train"]]
E_mean = np.mean((xtr ** 2) @ w)
ic = np.linspace(0, len(xtr) - 1, a.n_ic).astype(int)
nsteps = round(a.lead_max * 24 / h)
leads = rng.integers(round(24 / h), nsteps + 1, size=(a.n_ic, a.per_ic))   # in steps
keep = []
with torch.no_grad():
    for c0 in range(0, a.n_ic, a.chunk):                        # chunks keep GPU memory small
        c = np.arange(c0, min(c0 + a.chunk, a.n_ic))
        z = torch.as_tensor(xtr[ic[c]], dtype=torch.float32, device=dev)
        for k in range(1, nsteps + 1):
            z = model(z)
            rows = np.where((leads[c] == k).any(1))[0]
            if len(rows):
                s = z[rows].double().cpu().numpy()
                ok = np.isfinite(s).all(1) & ((s ** 2) @ w < 2 * E_mean)
                for j, r in enumerate(rows):
                    if ok[j]:
                        keep.extend([s[j]] * int((leads[c[r]] == k).sum()))
        print(f"  ICs {c[-1] + 1}/{a.n_ic}, kept {len(keep)}", flush=True)
X = np.array(keep, dtype=np.float32)
out = em.DATA / f"dag_{emu}{'' if ck.get('seed', 0) == 0 else '_s' + str(ck['seed'])}_x.bin"   # seed 0 keeps the original name
X.tofile(out)
print(f"{len(X)} states (of {a.n_ic * a.per_ic}) from {a.model} -> {out.name}")
