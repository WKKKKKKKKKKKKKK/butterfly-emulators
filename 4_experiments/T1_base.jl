# Step T.1 (baseline): finite-difference Jacobians of the physical restart maps Φ_40min and Φ_6h at the
# 50 attractor states of PC.1 (main configuration, 10 days apart, regenerated with the same recipe).
#
# The states are written first (results/T1/states.bin, Float64, row-major (50, N)) so that the emulator
# Jacobians (4_experiments/T1_emulators.py) can be computed at exactly the same states in parallel.
# Per state and map: log|det J| on the l >= 2 block (the l = 1 dof are round-off, see B.1) and on the
# full matrix, and the per-degree amplitude A_l = ||J_ll||_F / sqrt(2l+1) (diagonal l-block).
# Outputs to results/T1/: states.bin, base_logdet.csv, base_Al.csv.
#
# usage: julia --project=julia 4_experiments/T1_base.jl

include(joinpath(@__DIR__, "..", "src", "PhysicsMap.jl"))
using .PhysicsMap
using LinearAlgebra, Printf

const OUT = joinpath(@__DIR__, "..", "..", "results", "T1"); mkpath(OUT)
const DAY, T6H = 86400.0, 6 * 3600.0
const H_REL = 1e-4
const N_STATES, SPACING_DAYS = 50, 10

pm = build_map()
N = length(pm)
act = findall(>=(2), pm.l)
lsets = [findall(==(l), pm.l) for l in 1:31]
A_l(J) = [norm(J[i, i]) / sqrt(length(i)) for i in lsets]

x0 = load_state(pm, joinpath(@__DIR__, "..", "..", "results", "03_spinup", "kolmo_s8e-5_drag10d", "final_state.csv"))
states = [x0]
for _ in 2:N_STATES
    y = states[end]
    for _ in 1:round(Int, SPACING_DAYS * DAY / T6H); y = physics_map(pm, y); end
    push!(states, y)
end
open(io -> foreach(x -> write(io, x), states), joinpath(OUT, "states.bin"), "w")
println("states written")

maps = [("phi_40min", pm.Δt), ("phi_6h", T6H)]
open(joinpath(OUT, "base_logdet.csv"), "w") do io
    open(joinpath(OUT, "base_Al.csv"), "w") do io_al
        println(io, "state,map,T_s,logdet_l2,logdet_full")
        println(io_al, "state,map," * join(("A_$l" for l in 1:31), ","))
        for (s, x) in enumerate(states)
            h = H_REL * rms(x)
            for (name, T) in maps
                J = fd_jacobian(v -> physics_map(pm, v; period = T), x, h)
                @printf(io, "%d,%s,%.1f,%.12e,%.12e\n", s, name, T, logabsdet(J[act, act])[1], logabsdet(J)[1])
                println(io_al, "$s,$name," * join((@sprintf("%.10e", a) for a in A_l(J)), ","))
            end
            flush(io); flush(io_al)
            println("state $s done")
        end
    end
end
