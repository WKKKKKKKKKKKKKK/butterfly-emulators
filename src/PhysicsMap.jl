# The SpeedyWeather barotropic model as explicit maps on a real state vector.
#
#   physics_map(pm, x; period)       restart map Φ_T: x = ζ at t  ->  ζ at t + T, started like
#                                    a fresh run (Euler Δt/2, leapfrog Δt, then 2Δt with RAW filter)
#   leapfrog_step(pm, xprev, xcur)   one filtered leapfrog step on the augmented state
#                                    (ζ̄_{n-1}, ζ_n) -> (ζ̄_n, ζ_{n+1})  (Part A)
#
# The state x holds the N = trunc² - 1 real degrees of freedom of the vorticity
# coefficients with 1 <= l <= trunc - 1 (0-based l): Re ζ_l0, then Re and Im of ζ_lm for m > 0.
# Units are 1/s (unscaled vorticity).
module PhysicsMap

using SpeedyWeather
using SpeedyWeather: get_step, scale_prognostic!, unscale!, time_step!, time_stepping!, finalize!

export PhysMap, build_map, physics_map, leapfrog_step, continuous_run, from_coeffs, to_coeffs,
    energy_weights, energy_norm, load_state, fd_jacobian, rms

const DAY = 86400.0

struct PhysMap{S}
    sim::S
    k::Vector{Int}          # coefficient index of each real dof
    imag::BitVector         # true: imaginary part of coefficient k
    l::Vector{Int}          # 0-based degree of each real dof
    m::Vector{Int}          # 0-based order of each real dof
    ncoeff::Int
    Δt::Float64             # leapfrog Δt [s]
end

function build_map(; truncation = 32, strength = 8.0e-5, drag_days = 10.0, wavenumber = 8,
        dt_at_T32_minutes = 40, diffusion_hours = 4)
    sg = SpectralGrid(truncation = truncation, nlayers = 1, NF = Float64)
    model = BarotropicModel(
        sg;
        time_stepping = Leapfrog(sg; Δt_at_T32 = Minute(dt_at_T32_minutes)),
        forcing = KolmogorovFlow(sg; strength = strength, wavenumber = wavenumber),
        drag = LinearVorticityDrag(sg; c = 1 / (drag_days * DAY)),
        # diffusion_hours = nothing: SpeedyWeather's default (resolution-scaled), as in the T85 run (05_t85_run.jl)
        horizontal_diffusion = diffusion_hours === nothing ? HyperDiffusion(sg) :
                               HyperDiffusion(sg; time_scale = Minute(round(Int, 60 * diffusion_hours))),
    )
    sim = initialize!(model)
    vor = get_step(sim.variables.prognostic.vorticity, 1)
    L, M = vor.spectrum.l_indices .- 1, vor.spectrum.m_indices .- 1
    k, im_, ls, ms = Int[], Bool[], Int[], Int[]
    for c in eachindex(L)
        (1 <= L[c] < truncation) || continue
        push!(k, c); push!(im_, false); push!(ls, L[c]); push!(ms, M[c])
        M[c] > 0 && (push!(k, c); push!(im_, true); push!(ls, L[c]); push!(ms, M[c]))
    end
    return PhysMap(sim, k, BitVector(im_), ls, ms, length(L), Float64(model.time_stepping.Δt))
end

Base.length(pm::PhysMap) = length(pm.k)

"""Real state vector from complex coefficients (length ncoeff)."""
from_coeffs(pm::PhysMap, c) = [pm.imag[i] ? imag(c[pm.k[i]]) : real(c[pm.k[i]]) for i in eachindex(pm.k)]

"""Complex coefficients from a real state vector; l = 0, l = trunc and Im ζ_l0 are zero."""
function to_coeffs(pm::PhysMap, x)
    c = zeros(ComplexF64, pm.ncoeff)
    for i in eachindex(pm.k)
        pm.imag[i] ? (c[pm.k[i]] += im * x[i]) : (c[pm.k[i]] += x[i])
    end
    return c
end

"""Weights such that Σ w x² is the energy norm Σ w_m |ζ_lm|² / (l(l+1)) (w_0 = 1, w_m>0 = 2)."""
energy_weights(pm::PhysMap) = [(m == 0 ? 1.0 : 2.0) / (l * (l + 1)) for (l, m) in zip(pm.l, pm.m)]
energy_norm(w, x) = sqrt(sum(w .* x .^ 2))

"""State vector from a final_state.csv (columns l, m, re, im with 0-based l, m) written by 03_spinup.jl."""
function load_state(pm::PhysMap, path)
    rows = split.(readlines(path)[2:end], ',')
    c = [parse(Float64, r[3]) + im * parse(Float64, r[4]) for r in rows]
    @assert length(c) == pm.ncoeff
    return from_coeffs(pm, c)
end

vorticity_step(pm::PhysMap, i) = get_step(pm.sim.variables.prognostic.vorticity, i)

function set_steps!(pm::PhysMap, xprev, xcur)
    @assert pm.sim.variables.prognostic.scale[] == 1 "variables must be unscaled"
    vorticity_step(pm, 1).data[:, 1] .= to_coeffs(pm, xprev)
    vorticity_step(pm, 2).data[:, 1] .= to_coeffs(pm, xcur)
    return nothing
end

get_steps(pm::PhysMap) =
    (from_coeffs(pm, vorticity_step(pm, 1).data[:, 1]), from_coeffs(pm, vorticity_step(pm, 2).data[:, 1]))

"""Integrate a fresh run from x for `steps` stepper steps (the first is the Euler Δt/2 step).
Returns (step 1, step 2) = (filtered previous, current) state."""
function continuous_run(pm::PhysMap, x; steps::Int)
    set_steps!(pm, x, x)
    initialize!(pm.sim; steps = steps)   # scales, copies step 1 -> 2, resets the clock
    time_stepping!(pm.sim)
    finalize!(pm.sim)                    # unscales
    return get_steps(pm)
end

"""Restart map Φ_T: ζ(t) -> ζ(t + T) for a run started from x (T must be a multiple of Δt)."""
function physics_map(pm::PhysMap, x; period::Real = 6 * 3600)
    n = round(Int, period / pm.Δt)
    @assert n * pm.Δt ≈ period "period must be a multiple of Δt = $(pm.Δt) s"
    return continuous_run(pm, x; steps = n + 1)[2]
end

"""One filtered leapfrog step (ζ̄_{n-1}, ζ_n) -> (ζ̄_n, ζ_{n+1}) as in the running model."""
function leapfrog_step(pm::PhysMap, xprev, xcur)
    (; variables, model) = pm.sim
    set_steps!(pm, xprev, xcur)
    scale_prognostic!(variables, model.planet.radius)
    SpeedyWeather.transform!(variables, model)          # grid fields from the current (2nd) step
    variables.prognostic.clock.step_counter = 2         # 2Δt leapfrog with RAW filter
    time_step!(variables, model.time_stepping, model)
    unscale!(variables)
    return get_steps(pm)
end

"""Central finite-difference Jacobian of f at x with step h (one column per pair of calls)."""
function fd_jacobian(f, x, h)
    J = zeros(length(f(x)), length(x))
    for j in eachindex(x)
        xp = copy(x); xp[j] += h
        xm = copy(x); xm[j] -= h
        J[:, j] .= (f(xp) .- f(xm)) ./ (2h)
    end
    return J
end

rms(x) = sqrt(sum(abs2, x) / length(x))

end
