"""Step 0.2: validate the diagnostics on maps with analytically known answers.

Hénon map:   det J = -b everywhere, so sigma = -ln b and lambda1 + lambda2 = ln b.
Lorenz-63:   divergence = -(s + 1 + beta) everywhere, so the flow contracts at 41/3;
             the RK4 one-step map is treated as a black box, like an emulator.

Writes results/02_validation/{validation.md, validation.json, *.png}.
"""
import json
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

ROOT = Path(__file__).resolve().parents[2]   # project root (results/ lives there)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from diagnostics import (DTYPE, contraction_rate, fd_jacobian, jacobian,  # noqa: E402
                         log_abs_det, lyapunov_spectrum, orbit)

torch.set_num_threads(1)  # tiny matrices: threading only adds overhead

OUT = ROOT / "results" / "02_validation"
OUT.mkdir(parents=True, exist_ok=True)

# literature values (Sprott 2003, Chaos and Time-Series Analysis, Table A.1)
HENON_L1 = 0.41922
LORENZ_L = (0.9056, 0.0, -14.5723)

checks = []


def check(name, value, target, tol, what):
    ok = abs(value - target) < tol
    checks.append(dict(test=name, value=value, target=target, tol=tol, passed=bool(ok), checks=what))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {value:.10g} (target {target:.10g}, tol {tol:g})")


# ---------------------------------------------------------------- Hénon
a, b = 1.4, 0.3


def henon(x):
    return torch.stack([1 - a * x[0] ** 2 + x[1], b * x[0]])


def henon_jac_exact(x):
    return torch.tensor([[-2 * a * x[0], 1.0], [b, 0.0]], dtype=DTYPE)


t0 = time.time()
x0 = torch.tensor([0.1, 0.1], dtype=DTYPE)
states = orbit(henon, x0, n_steps=100_000, n_transient=1_000)

err_ad = max((jacobian(henon, x) - henon_jac_exact(x)).abs().max().item() for x in states[:1000])
err_fd = max((fd_jacobian(henon, x) - henon_jac_exact(x)).abs().max().item() for x in states[:1000])
check("Hénon: autodiff Jacobian, max error", err_ad, 0.0, 1e-12, "autodiff Jacobian")
check("Hénon: finite-difference Jacobian, max error", err_fd, 0.0, 1e-8, "finite-difference Jacobian")

sigma, _ = contraction_rate(henon, states[:1000], dt=1.0)
check("Hénon: sigma per step", sigma, -math.log(b), 1e-6, "log-det and sign convention")

lam, run_h = lyapunov_spectrum(henon, states, dt=1.0)
check("Hénon: lambda1", lam[0].item(), HENON_L1, 0.01, "Benettin QR")
check("Hénon: lambda1 + lambda2", lam.sum().item(), math.log(b), 1e-6, "Benettin QR, exponent sum")
lam_h = lam.tolist()
print(f"  Hénon done in {time.time() - t0:.0f} s, lambda = {lam_h}")

# ---------------------------------------------------------------- Lorenz-63
s, rho, beta = 10.0, 28.0, 8.0 / 3.0
SIGMA_EXACT = s + 1 + beta  # = 41/3


def lorenz_rhs(x):
    return torch.stack([s * (x[1] - x[0]), x[0] * (rho - x[2]) - x[1], x[0] * x[1] - beta * x[2]])


def rk4_map(dt):
    def F(x):
        k1 = lorenz_rhs(x)
        k2 = lorenz_rhs(x + 0.5 * dt * k1)
        k3 = lorenz_rhs(x + 0.5 * dt * k2)
        k4 = lorenz_rhs(x + dt * k3)
        return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return F


# (1) contraction rate of the RK4 map versus time step: deviation should shrink ~ dt^4
x0 = torch.tensor([1.0, 1.0, 20.0], dtype=DTYPE)
dts = [0.04, 0.02, 0.01, 0.005]
dev = []
for dt in dts:
    F = rk4_map(dt)
    n_states = int(round(200 / dt))  # 200 time units of attractor
    st = orbit(F, x0, n_steps=n_states, n_transient=int(round(20 / dt)))
    sig, _ = contraction_rate(F, st[:: max(1, n_states // 20_000)], dt)
    dev.append(sig - SIGMA_EXACT)
    print(f"  Lorenz RK4 dt={dt}: sigma = {sig:.10f}, deviation = {sig - SIGMA_EXACT:.3e}")
ratios = [abs(dev[i] / dev[i + 1]) for i in range(len(dev) - 1)]
F01 = rk4_map(0.01)
check("Lorenz RK4 (dt=0.01): sigma", SIGMA_EXACT + dev[2], SIGMA_EXACT, 1e-3, "time normalization by dt")
check("Lorenz RK4: deviation ratio when dt halves (0.01 -> 0.005)", ratios[-1], 16.0, 3.0,
      "fourth-order convergence of the map's contraction to the flow's")

# (2) Lyapunov spectrum at dt = 0.01 and the sum-versus-log-det identity on the same orbit
t0 = time.time()
st = orbit(F01, x0, n_steps=100_000, n_transient=5_000)
lam, run_l = lyapunov_spectrum(F01, st, dt=0.01)
check("Lorenz RK4: lambda1", lam[0].item(), LORENZ_L[0], 0.02, "Benettin QR in continuous time")
check("Lorenz RK4: |lambda2| (zero exponent)", abs(lam[1].item()), 0.0, 0.01, "resolving a zero exponent")
sig_same, _ = contraction_rate(F01, st, dt=0.01)
rel = abs(lam.sum().item() + sig_same) / sig_same
check("Lorenz RK4: |sum(lambda) + sigma| / sigma, same orbit", rel, 0.0, 1e-4,
      "sum of exponents (JVP + QR) vs log-det (reverse-mode Jacobian)")
print(f"  Lorenz done in {time.time() - t0:.0f} s, lambda = {lam.tolist()}")

# (3) finite-difference step-size test on the RK4 map
x = st[1234]
J_ad = jacobian(F01, x)
hs = [10.0 ** (-p) for p in range(1, 13)]
fd_err = [(fd_jacobian(F01, x, h) - J_ad).abs().max().item() / J_ad.abs().max().item() for h in hs]
best_h = hs[min(range(len(hs)), key=lambda i: fd_err[i])]
check("Lorenz RK4: best finite-difference relative error", min(fd_err), 0.0, 1e-8,
      "finite-difference step choice (truncation vs round-off)")

# ---------------------------------------------------------------- figures
fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
ax[0].plot(*zip(*run_h), label="Hénon")
ax[0].axhline(HENON_L1, ls="--", c="k", lw=0.8)
ax[0].plot(*zip(*run_l), label="Lorenz-63 RK4")
ax[0].axhline(LORENZ_L[0], ls=":", c="k", lw=0.8)
ax[0].set(xlabel="time (steps / model units)", ylabel=r"running $\lambda_1$", xscale="log",
          title="Convergence of $\\lambda_1$")
ax[0].legend(frameon=False)
ax[1].loglog(dts, [abs(d) for d in dev], "o-", label="|σ_RK4 − 41/3|")
ax[1].loglog(dts, [abs(dev[0]) * (d / dts[0]) ** 4 for d in dts], "k--", lw=0.8, label=r"$\propto\Delta t^4$")
ax[1].set(xlabel=r"$\Delta t$", ylabel="deviation", title="Map vs flow contraction")
ax[1].legend(frameon=False)
ax[2].loglog(hs, fd_err, "o-")
ax[2].set(xlabel="finite-difference step h", ylabel="relative error", title="FD Jacobian vs autodiff")
fig.tight_layout()
fig.savefig(OUT / "validation.png", dpi=150)

# ---------------------------------------------------------------- report
json.dump(dict(checks=checks, henon_lambda=lam_h, lorenz_sigma_deviation=dict(zip(map(str, dts), dev)),
               lorenz_deviation_ratios=ratios, lorenz_lambda=lam.tolist(),
               fd_best_h=best_h, fd_rel_err=dict(zip(map(str, hs), fd_err))),
          open(OUT / "validation.json", "w"), indent=2)
lines = ["# Step 0.2 – validation of the diagnostics", "",
         "| Test | Measured | Exact / reference | Tolerance | Checks | Result |", "|---|---|---|---|---|---|"]
for c in checks:
    lines.append(f"| {c['test']} | {c['value']:.6g} | {c['target']:.6g} | {c['tol']:g} | {c['checks']} | "
                 f"{'PASS' if c['passed'] else 'FAIL'} |")
lines += ["", f"Lorenz RK4 deviation of σ from 41/3: " +
          ", ".join(f"Δt={d}: {v:.2e}" for d, v in zip(dts, dev)),
          f"Ratios when Δt halves: " + ", ".join(f"{r:.1f}" for r in ratios),
          f"Best finite-difference step on the RK4 map: h = {best_h:g}", "",
          "![validation](validation.png)"]
(OUT / "validation.md").write_text("\n".join(lines), encoding="utf-8")
n_fail = sum(not c["passed"] for c in checks)
print(f"\n{len(checks) - n_fail}/{len(checks)} checks passed")
sys.exit(1 if n_fail else 0)
