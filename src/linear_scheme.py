"""Linear part of the T31 leapfrog scheme of SpeedyWeather, per spherical-harmonic mode.

Each coefficient ζ_lm evolves under drag −c, the β-term iω_lm (ω_lm = 2Ωm/(l(l+1))), implicit
hyperdiffusion D_l = 1/(1 + 2Δt ν_l) and the RAW filter (w1, w2). Nonlinear advection does not
enter these formulas. A parameter set `p` holds dt, drag_c, w1, w2, nu_l and D_l (index = l).
"""
import numpy as np

OMEGA = 7.29e-5          # SpeedyWeather default Earth rotation [1/s]
T6H = 6 * 3600.0
TRUNC = 32               # active degrees 1..31


def modes():
    """(l, m, number of real dof) for 1 <= l <= 31."""
    return [(l, m, 1 if m == 0 else 2) for l in range(1, TRUNC) for m in range(l + 1)]


def scheme(p):
    return p["dt"], p["drag_c"], p["w1"], p["w2"], np.array(p["nu_l"]), np.array(p["D_l"])


def aug_matrix(p, l, m):
    """Augmented leapfrog step (ζ_n, ζ̄_{n-1}) -> (ζ_{n+1}, ζ̄_n) for mode (l, m)."""
    dt, c, w1, w2, nu, D = scheme(p)
    d = D[l]
    a = 2 * dt * d * (-c + 1j * 2 * OMEGA * m / (l * (l + 1)))
    return np.array([[(1 - w2) * a + 2 * w2, (1 - w2) * d - w2], [w1 * a + 1 - 2 * w1, w1 * (1 + d)]])


def restart_gain(p, l, m, period=T6H):
    """Complex amplification of ζ_lm by the linear part of the restart map Φ_period
    (Euler Δt/2, leapfrog Δt, then leapfrog 2Δt with RAW filter)."""
    dt, c, w1, w2, nu, D = scheme(p)
    lam, d, n = -c + 1j * 2 * OMEGA * m / (l * (l + 1)), D[l], round(period / dt)
    x0 = 1.0 + 0j
    half = x0 + dt / 2 * d * (lam * x0 - nu[l] * x0)            # implicit factor is for 2Δt in all steps
    prev, cur = x0, x0 + dt * d * (lam * half - nu[l] * x0)
    for _ in range(n - 1):
        new = d * (prev + 2 * dt * lam * cur)
        upd = prev - 2 * cur + new
        prev, cur = cur + w1 * upd, new - w2 * upd
    return cur


def logdet_restart(p, period=T6H):
    """ln|det| of the linear part of Φ_period (N real dof)."""
    return sum(n * np.log(abs(restart_gain(p, l, m, period))) for l, m, n in modes())


def A_l_restart(p, period=T6H):
    """‖J_ll‖_F / √(2l+1) of the linear part of Φ_period, l = 1..31."""
    return np.array([np.sqrt(sum(n * abs(restart_gain(p, l, m, period)) ** 2 for ll, m, n in modes() if ll == l)
                             / (2 * l + 1)) for l in range(1, TRUNC)])
