"""Phase-space contraction and Lyapunov diagnostics for one-step maps.

Every function takes a map F: R^N -> R^N (torch, float64) and never the
underlying equations, so the same code is used for the validation maps,
the emulators and (through a wrapper) the physics model.

Convention: sigma = -(1/dt) <ln|det dF/dx|>, positive for contraction.
"""
import torch
from torch.func import jacrev, jvp, vmap

DTYPE = torch.float64


def jacobian(F, x):
    """Jacobian dF/dx by reverse-mode autodiff."""
    return jacrev(F)(x)


def fd_jacobian(F, x, h=1e-6):
    """Jacobian by central finite differences, one column per pair of calls."""
    n = x.numel()
    J = torch.empty(n, n, dtype=x.dtype)
    for j in range(n):
        e = torch.zeros_like(x)
        e[j] = h
        J[:, j] = (F(x + e) - F(x - e)) / (2 * h)
    return J


def log_abs_det(J):
    """ln|det J| via LU (slogdet), safe against over/underflow in high dimension."""
    return torch.linalg.slogdet(J).logabsdet


def contraction_rate(F, states, dt, jac=jacobian):
    """Mean contraction rate over `states` and the per-state values."""
    per_state = torch.stack([-log_abs_det(jac(F, x)) / dt for x in states])
    return per_state.mean().item(), per_state


def orbit(F, x0, n_steps, n_transient=0):
    """States x_1..x_n of the orbit after discarding a transient."""
    x = x0.clone()
    for _ in range(n_transient):
        x = F(x)
    states = []
    for _ in range(n_steps):
        states.append(x)
        x = F(x)
    return states


def tangent_map(F, x, Q):
    """J(x) @ Q by forward-mode JVPs, without forming J."""
    def push(v):
        return jvp(F, (x,), (v,))[1]
    return vmap(push, in_dims=1, out_dims=1)(Q)


def lyapunov_spectrum(F, states, dt, k=None, seed=0):
    """Leading k Lyapunov exponents along a precomputed orbit (Benettin QR).

    J_k Q_{k-1} = Q_k R_k,  lambda_i = (1/(n dt)) sum_k ln|(R_k)_ii|.
    Also returns the running estimate of the leading exponent (convergence check).
    """
    n = states[0].numel()
    k = n if k is None else k
    g = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(n, k, dtype=states[0].dtype, generator=g))
    acc = torch.zeros(k, dtype=states[0].dtype)
    running = []
    for i, x in enumerate(states, start=1):
        Q, R = torch.linalg.qr(tangent_map(F, x, Q))
        acc += torch.log(torch.diagonal(R).abs())
        if i % max(1, len(states) // 200) == 0:
            running.append((i * dt, (acc[0] / (i * dt)).item()))
    lam = acc / (len(states) * dt)
    return lam, running
