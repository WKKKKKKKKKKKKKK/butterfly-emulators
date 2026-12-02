"""Step T.1c (emulators): block decomposition of log|det J| (see 4_experiments/T1c_blocks_base.jl).

Same 50 states, same split: L = 2 <= l <= 20, S = 21 <= l <= 31; per state and model
ld_full (l >= 2 block), ld_LL, ld_SS and the per-degree diagonal sum ld_diag. coupling = ld_full - ld_LL - ld_SS.
Writes results/T1/emu_blocks.csv.

usage: python 4_experiments/T1c_blocks_emulators.py model ...
"""
import sys

from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import emulator as em

dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
OUT = em.ROOT / "results" / "T1"
meta = em.load_meta()
N, l = meta["N"], np.array(meta["l"])
X = np.fromfile(OUT / "states.bin", dtype=np.float64).reshape(-1, N)


L = np.where((l >= 2) & (l <= 20))[0]
S = np.where(l >= 21)[0]
act = np.concatenate([L, S])
degs = [np.where(l == k)[0] for k in range(2, 32)]
ld = lambda A: np.linalg.slogdet(A)[1]
root = em.ROOT / "results" / "B2_emulators"

em.drop_rows(OUT / "emu_blocks.csv", sys.argv[1:])    # rerunning a model replaces its rows
new = not (OUT / "emu_blocks.csv").exists()
with open(OUT / "emu_blocks.csv", "a") as io:
    if new:
        io.write("state,model,step_h,ld_full,ld_LL,ld_SS,ld_diag\n")
    for name in sys.argv[1:]:
        model, ck = em.load(root / name, dtype=torch.float32, device=dev)
        for p in model.parameters():
            p.requires_grad_(False)
        for s, x in enumerate(X, 1):
            J = em.jacobian(model, torch.as_tensor(x, dtype=torch.float32, device=dev)).double().cpu().numpy()
            io.write(f"{s},{name},{ck['step_hours']},{ld(J[np.ix_(act, act)]):.12e},{ld(J[np.ix_(L, L)]):.12e},"
                     f"{ld(J[np.ix_(S, S)]):.12e},{sum(ld(J[np.ix_(d, d)]) for d in degs):.12e}\n")
        io.flush()
        print(f"{name} done", flush=True)
