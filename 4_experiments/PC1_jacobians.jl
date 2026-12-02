# Step PC.1: Jacobians of the positive-control maps at 50 attractor states of the main configuration.
#
# Two kinds of known extra dissipation, each at 4 strengths (extra hyperdiffusion of the same
# ∇⁸ shape, ν_x,l = ν_l(τ_pc) − ν_l(4 h), with total diffusion time scale τ_pc):
#   (a) post-filter:  Φ_a = F ∘ Φ_6h with F = diag(exp(−6 h · ν_x,l)), state-independent, so
#       Δσ and the per-degree ratio are known exactly
#   (b) in-dynamics:  the model integrated with time scale τ_pc, i.e. the extra damping acts
#       inside every time step and interacts with advection, like a learned dissipation would
# All maps are evaluated at the same states (from the main configuration), as for the emulators.
# Outputs to results/PC1/: params.json, logdet.csv, Al.csv. Analysis in 4_experiments/PC1_analysis.py.
#
# usage: julia --project=julia 4_experiments/PC1_jacobians.jl

include(joinpath(@__DIR__, "..", "src", "PhysicsMap.jl"))
using .PhysicsMap
using LinearAlgebra, Printf

const OUT = joinpath(@__DIR__, "..", "..", "results", "PC1"); mkpath(OUT)
const DAY, T6H = 86400.0, 6 * 3600.0
const H_REL = 1e-4
const N_STATES, SPACING_DAYS = 50, 10
const TAU_PC_MIN = [230, 180, 120, 60]       # total diffusion time scale [min]; base is 240

base = build_map()
pcs = [build_map(diffusion_hours = τ / 60) for τ in TAU_PC_MIN]
N = length(base)
R = base.sim.model.planet.radius
nu(p) = -p.sim.model.horizontal_diffusion.expl[1:32, 1] ./ R
D(p) = p.sim.model.horizontal_diffusion.impl[1:32, 1]
filt = [exp.(-T6H .* (nu(p) .- nu(base))) for p in pcs]           # per 0-based l + 1
fvec = [f[base.l .+ 1] for f in filt]                               # per real dof

entries = [""" "tau_$(τ)min": {"tau_min": $τ, "nu_l": $(nu(p)), "D_l": $(D(p)), "filter_l": $(f)}"""
           for (τ, p, f) in zip(TAU_PC_MIN, pcs, filt)]
write(joinpath(OUT, "params.json"), """{"base": {"nu_l": $(nu(base)), "D_l": $(D(base)), "dt": $(base.Δt),
 "drag_c": $(base.sim.model.drag.c)},\n""" * join(entries, ",\n") * "}")

lsets = [findall(==(l), base.l) for l in 1:31]
A_l(J) = [norm(J[i, i]) / sqrt(length(i)) for i in lsets]

x0 = load_state(base, joinpath(@__DIR__, "..", "..", "results", "03_spinup", "kolmo_s8e-5_drag10d", "final_state.csv"))
states = [x0]
for _ in 2:N_STATES
    y = states[end]
    for _ in 1:round(Int, SPACING_DAYS * DAY / T6H); y = physics_map(base, y); end
    push!(states, y)
end

names = vcat(["base"], ["a_$(τ)min" for τ in TAU_PC_MIN], ["b_$(τ)min" for τ in TAU_PC_MIN])
open(joinpath(OUT, "logdet.csv"), "w") do io
    open(joinpath(OUT, "Al.csv"), "w") do io_al
        println(io, "state,map,logdet")
        println(io_al, "state,map," * join(("A_$l" for l in 1:31), ","))
        for (s, x) in enumerate(states)
            h = H_REL * rms(x)
            Jb = fd_jacobian(v -> physics_map(base, v), x, h)
            Js = vcat([Jb], [fv .* Jb for fv in fvec], [fd_jacobian(v -> physics_map(p, v), x, h) for p in pcs])
            for (name, J) in zip(names, Js)
                @printf(io, "%d,%s,%.12e\n", s, name, logabsdet(J)[1])
                println(io_al, "$s,$name," * join((@sprintf("%.10e", a) for a in A_l(J)), ","))
            end
            flush(io); flush(io_al)
            println("state $s done")
        end
    end
end
