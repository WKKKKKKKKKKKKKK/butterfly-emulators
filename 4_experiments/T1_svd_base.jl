# Step T.1b (baseline): singular values of the l >= 2 block of the FD Jacobians of Φ_40min and Φ_6h
# at the 50 T.1 states (results/T1/states.bin). The largest singular values are the strongest one-step
# stretching, the smallest the strongest contraction; Σ ln s_i = log|det J| (check against T.1).
# Writes results/T1/base_svd.csv: state, map, T_s, s_1 ≥ … ≥ s_n.
#
# usage: julia --project=julia 4_experiments/T1_svd_base.jl

include(joinpath(@__DIR__, "..", "src", "PhysicsMap.jl"))
using .PhysicsMap
using LinearAlgebra, Printf

const OUT = joinpath(@__DIR__, "..", "..", "results", "T1")
const H_REL = 1e-4

pm = build_map()
N = length(pm)
act = findall(>=(2), pm.l)
X = reshape(reinterpret(Float64, read(joinpath(OUT, "states.bin"))), N, :)

open(joinpath(OUT, "base_svd.csv"), "w") do io
    println(io, "state,map,T_s," * join(("s_$i" for i in eachindex(act)), ","))
    for s in axes(X, 2)
        x = Vector(X[:, s])
        for (name, T) in (("phi_40min", pm.Δt), ("phi_6h", 6 * 3600.0))
            J = fd_jacobian(v -> physics_map(pm, v; period = T), x, H_REL * rms(x))
            sv = svdvals(J[act, act])
            println(io, "$s,$name,$T," * join((@sprintf("%.10e", v) for v in sv), ","))
        end
        flush(io)
        println("state $s done"); flush(stdout)
    end
end
