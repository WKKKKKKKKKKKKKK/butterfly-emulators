"""Step B.2: validate the trained emulators.

For every model in results/B2_emulators/<emulator>_s<seed>/ (float32 rollouts on the GPU, TF32 off):
  forecast skill   40 initial states of the test split, 18 days apart; error energy up to 10 days,
                   relative to E_sat = 2 × climatological anomaly energy (training split)
  stability        1-year rollouts from 20 test states: finite, energy bounded
  climate          days 30–365 of those rollouts: mean energy, anomaly energy, spectrum E_l
Writes results/B2_emulators/eval/{metrics.csv, summary.md, eval.png}.

usage: python 3_emulators/B2_evaluate.py [--emulator C]   (C: only the C models, against the T85-truncated truth; -> eval_C/)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import emulator as em

sys.stdout.reconfigure(encoding="utf-8")
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False   # TF32 would add ~1e-3 relative noise per step
DT = torch.float32
EMU_C = "--emulator" in sys.argv and sys.argv[sys.argv.index("--emulator") + 1] == "C"   # C: T85-truncated truth
OUT = em.ROOT / "results" / "B2_emulators" / ("eval_C" if EMU_C else "eval")
OUT.mkdir(parents=True, exist_ok=True)
meta = em.load_meta()
w, l = np.array(meta["energy_weights"]), np.array(meta["l"])
x = em.load_states(em.TRUTH["C"] if EMU_C else "x6h.bin")
sl = em.split_slices(meta)
train, test = x[sl["train"]], x[sl["test"]]
clim_mu = train.mean(0)
E_anom = np.mean(((train - clim_mu) ** 2) @ w)
E_sat = 2 * E_anom
E_mean_truth = np.mean((train ** 2) @ w)
spec_truth = np.array([np.mean((train[:, l == k] ** 2) @ w[l == k]) for k in range(1, 32)])

ic_fc = np.arange(0, 40 * 72, 72)                  # 40 states, 18 days apart
ic_long = np.arange(0, 20 * 36, 36)                # 20 states, 9 days apart
LEAD_DAYS, LONG_DAYS, CLIM_FROM = 10, 365, 30


def rollout(model, x0, days, step_hours, every_hours=6):
    """States every `every_hours` (including the start), shape (n_out, batch, N)."""
    n = round(days * 24 / step_hours)
    k = round(every_hours / step_hours)
    z = torch.as_tensor(x0, dtype=DT, device=dev)
    out = [z.double().cpu().numpy()]
    with torch.no_grad():
        for i in range(1, n + 1):
            z = model(z)
            if i % k == 0:
                out.append(z.double().cpu().numpy())
    return np.array(out)


rows, curves, energies, spectra, hists = [], {}, {}, {}, {}
for d in sorted(p for p in (em.ROOT / "results" / "B2_emulators").glob("*_s*") if (p / "model.pt").exists() and p.name.startswith("C_") == EMU_C):
    model, ck = em.load(d, dtype=DT, device=dev)
    name, h = d.name, ck["step_hours"]
    # forecast skill
    fc = rollout(model, test[ic_fc], LEAD_DAYS, h)                       # (41, 40, N)
    truth = np.array([test[ic_fc + j] for j in range(fc.shape[0])])
    err = (((fc - truth) ** 2) @ w).mean(1) / E_sat
    pers = (((test[ic_fc][None] - truth) ** 2) @ w).mean(1) / E_sat
    curves[name] = err
    # long rollouts
    lr = rollout(model, test[ic_long], LONG_DAYS, h, every_hours=24)    # (366, 20, N)
    E = (lr ** 2) @ w                                                     # (366, 20)
    finite = np.isfinite(lr).all()
    energies[name] = E
    seg = lr[CLIM_FROM:].reshape(-1, lr.shape[-1])
    ok = finite and E.max() < 10 * E_mean_truth
    if ok:
        mu_e = seg.mean(0)
        spectra[name] = np.array([np.mean((seg[:, l == k] ** 2) @ w[l == k]) for k in range(1, 32)])
    hists[name] = pd.read_csv(d / "history.csv")
    lead = lambda days: err[round(days * 4)]
    rows.append(dict(model=name, step_h=h, epoch=ck["epoch"], val_loss=ck["val_loss"],
                     err_1d=lead(1), err_5d=lead(5), err_10d=lead(10), stable_1yr=ok,
                     E_mean_rel=np.mean((seg ** 2) @ w) / E_mean_truth if ok else np.nan,
                     E_anom_rel=np.mean(((seg - mu_e) ** 2) @ w) / E_anom if ok else np.nan))
    print(rows[-1], flush=True)

df = pd.DataFrame(rows)
df.to_csv(OUT / "metrics.csv", index=False)

fig, ax = plt.subplots(2, 2, figsize=(13, 9))
for name, hst in hists.items():
    ax[0, 0].semilogy(hst.epoch, hst.val_loss, label=name)
ax[0, 0].set(xlabel="epoch", ylabel="validation loss (1 = persistence)", title="Training")
t = np.arange(LEAD_DAYS * 4 + 1) / 4
for name, c in curves.items():
    ax[0, 1].semilogy(t, c, label=name)
ax[0, 1].semilogy(t, pers, "k--", label="persistence")
ax[0, 1].axhline(0.5, c="k", lw=0.6, ls=":")
ax[0, 1].set(xlabel="lead (days)", ylabel=r"$E_{err}/E_{sat}$", title="Forecast error, 40 test states")
for name, E in energies.items():
    ax[1, 0].plot(np.arange(E.shape[0]), np.nanmean(E, 1) / E_mean_truth, label=name)
ax[1, 0].axhline(1, c="k", lw=0.6)
ax[1, 0].set(xlabel="days", ylabel="mean energy / truth", title="1-year rollouts (20 states)", ylim=(0, 2))
ax[1, 1].loglog(range(1, 32), spec_truth, "k", lw=2, label="truth (training split)")
for name, sp in spectra.items():
    ax[1, 1].loglog(range(1, 32), sp, label=name)
ax[1, 1].set(xlabel="degree l", ylabel=r"$E_l$", title="Climatological spectrum, rollout days 30–365")
for a in ax.flat:
    a.legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(OUT / "eval.png", dpi=130)

md = ["# Step B.2 – emulator validation", "",
      "Errors are mean error energy / E_sat (E_sat = 2 × climatological anomaly energy); 0.5 ≈ a climatological forecast. "
      "Persistence: " + ", ".join(f"{d} d {pers[d * 4]:.3f}" for d in (1, 5, 10)) + ".", "",
      "| model | step (h) | best epoch | val loss | error 1 d | error 5 d | error 10 d | stable 1 yr | mean energy | anomaly energy |",
      "|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    md.append(f"| {r['model']} | {r['step_h']:.2f} | {r['epoch']} | {r['val_loss']:.2e} | {r['err_1d']:.2e} | {r['err_5d']:.2e} | "
              f"{r['err_10d']:.2e} | {'yes' if r['stable_1yr'] else 'no'} | {r['E_mean_rel']:.2f} | {r['E_anom_rel']:.2f} |")
md += ["", "Energies relative to the truth climatology.", "", "![eval](eval.png)"]
(OUT / "summary.md").write_text("\n".join(md), encoding="utf-8")
print("\n".join(md))
