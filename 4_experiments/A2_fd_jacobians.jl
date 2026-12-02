# Steps A.1 / A.2: damping parameters of the Part A configurations, and finite-difference
# Jacobians of the physics maps of the main configuration.
#
#  - params.json       Δt, drag c, RAW weights w1 w2, hyperdiffusion ν_l and implicit factor D_l
#                      read from the initialized model, for the 4 Part A configurations
#  - zero_state.csv    ln|det J| and A_l of both maps at ζ = 0 (only the linear part acts there:
#                      drag, hyperdiffusion, RAW filter, β-term)
#  - steptest.csv      ln|det J| and A_l versus the finite-difference step, one state
#  - states.csv        ln|det J| of both maps at 20 attractor states 10 days apart
#  - Al_states.csv     A_l of Φ_6h at those states
#  - J_aug_1.bin, J_phi_1.bin   Jacobians at state 1 (Float64, column-major) for the Python check
# Outputs to results/A2_fd/. Analysis in 4_experiments/A1_analytic.py and 4_experiments/A2_compare.py.
#
# usage: julia --project=julia 4_experiments/A2_fd_jacobians.jl

include(joinpath(@__DIR__, "..", "src", "PhysicsMap.jl"))
using .PhysicsMap
using LinearAlgebra, Printf

const OUT = joinpath(@__DIR__, "..", "..", "results", "A2_fd"); mkpath(OUT)
const DAY = 86400.0
const T6H = 6 * 3600.0
const H_MAIN = 1e-4                         # step, relative to the rms of the state
const H_TEST = 10.0 .^ (-1:-1:-9)
const N_STATES, SPACING_DAYS = 20, 10

# --- Part A configurations: time step at T32 [min] × hyperdiffusion time scale [h] ------
configs = [(name = "dt40_hd4", dt = 40, hd = 4), (name = "dt20_hd4", dt = 20, hd = 4),
           (name = "dt40_hd12", dt = 40, hd = 12), (name = "dt20_hd12", dt = 20, hd = 12)]
entries = String[]
for c in configs
    p = build_map(dt_at_T32_minutes = c.dt, diffusion_hours = c.hd)
    m = p.sim.model
    R = m.planet.radius
    hd = m.horizontal_diffusion
    ν = -hd.expl[1:32, 1] ./ R                # [1/s], index = 0-based l + 1
    D = hd.impl[1:32, 1]
    ts = m.time_stepping
    push!(entries, """ "$(c.name)": {"dt": $(p.Δt), "dt_at_T32_min": $(c.dt), "diffusion_hours": $(c.hd),
  "drag_c": $(m.drag.c), "robert": $(ts.robert_filter), "williams": $(ts.williams_filter),
  "w1": $(ts.robert_filter * ts.williams_filter / 2), "w2": $(ts.robert_filter * (1 - ts.williams_filter) / 2),
  "nu_l": $(collect(ν)), "D_l": $(collect(D))}""")
end
write(joinpath(OUT, "params.json"), "{" * join(entries, ",\n") * "}")

# --- maps of the main configuration as functions of one real vector ----------------------
pm = build_map()
N = length(pm)
f_aug(v) = vcat(leapfrog_step(pm, v[1:N], v[N+1:end])...)   # (ζ̄_{n-1}, ζ_n) -> (ζ̄_n, ζ_{n+1})
f_phi(v) = physics_map(pm, v)

lsets = [findall(==(l), pm.l) for l in 1:31]
A_l(J) = [norm(J[i, i]) / sqrt(length(i)) for i in lsets]   # ‖J_ll‖_F / √(2l+1)

# states: 20 attractor states 10 days apart; augmented state from a run of 1 day
x0 = load_state(pm, joinpath(@__DIR__, "..", "..", "results", "03_spinup", "kolmo_s8e-5_drag10d", "final_state.csv"))
states = [x0]
for _ in 2:N_STATES
    y = states[end]
    for _ in 1:round(Int, SPACING_DAYS * DAY / T6H); y = physics_map(pm, y); end
    push!(states, y)
end
aug(x) = vcat(continuous_run(pm, x; steps = round(Int, DAY / pm.Δt) + 1)...)

# zero state: absolute step (the maps are affine in the linear part, any step works)
h0 = H_MAIN * rms(x0)
Jz_aug = fd_jacobian(f_aug, zeros(2N), h0)
Jz_phi = fd_jacobian(f_phi, zeros(N), h0)
open(joinpath(OUT, "zero_state.csv"), "w") do io
    println(io, "quantity,l,value")
    @printf(io, "logdet_aug,-1,%.12e\n", logabsdet(Jz_aug)[1])
    @printf(io, "logdet_phi,-1,%.12e\n", logabsdet(Jz_phi)[1])
    foreach(((l, a),) -> @printf(io, "Al_phi,%d,%.12e\n", l, a), enumerate(A_l(Jz_phi)))
end

# step test at state 1
v1 = aug(states[1])
open(joinpath(OUT, "steptest.csv"), "w") do io
    println(io, "h_rel,map,logdet," * join(("A_$l" for l in 1:31), ","))
    for h in H_TEST
        Ja = fd_jacobian(f_aug, v1, h * rms(v1))
        Jp = fd_jacobian(f_phi, v1[N+1:end], h * rms(v1))
        @printf(io, "%.0e,aug,%.12e,%s\n", h, logabsdet(Ja)[1], join(fill("", 31), ","))
        @printf(io, "%.0e,phi,%.12e,%s\n", h, logabsdet(Jp)[1], join((@sprintf("%.10e", a) for a in A_l(Jp)), ","))
        println("step test h = $h done")
    end
end

# all states
open(joinpath(OUT, "states.csv"), "w") do io
    open(joinpath(OUT, "Al_states.csv"), "w") do io_al
        println(io, "state,logdet_aug,logdet_phi")
        println(io_al, "state," * join(("A_$l" for l in 1:31), ","))
        for (s, x) in enumerate(states)
            v = aug(x)
            Ja = fd_jacobian(f_aug, v, H_MAIN * rms(v))
            Jp = fd_jacobian(f_phi, v[N+1:end], H_MAIN * rms(v))
            @printf(io, "%d,%.12e,%.12e\n", s, logabsdet(Ja)[1], logabsdet(Jp)[1])
            println(io_al, "$s," * join((@sprintf("%.10e", a) for a in A_l(Jp)), ","))
            if s == 1
                write(joinpath(OUT, "J_aug_1.bin"), Ja)
                write(joinpath(OUT, "J_phi_1.bin"), Jp)
            end
            println("state $s done")
        end
    end
end
write(joinpath(OUT, "layout.json"), """{"N": $N, "l": $(pm.l), "m": $(pm.m), "imag": $(Int.(pm.imag)),
 "h_main_rel": $H_MAIN, "dt": $(pm.Δt), "map_period_s": $T6H}""")
