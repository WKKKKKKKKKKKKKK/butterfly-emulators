# Step T.1c (baseline): where does the contraction sit? Block decomposition of log|det J| on the l >= 2 dof,
# split into large scales L (2 <= l <= 20) and small scales S (21 <= l <= 31):
#   log|det J| = log|det J_LL| + log|det (J_SS - J_SL J_LL^-1 J_LS)|      (exact, Schur complement)
#              = log|det J_LL| + log|det J_SS| + coupling
# plus the per-degree diagonal-block sum  sum_l log|det J_ll|  (what R_l sees).
# FD Jacobians of Φ_40min and Φ_6h at the 50 T.1 states. Writes results/T1/base_blocks.csv.
#
# usage: julia --project=julia 4_experiments/T1c_blocks_base.jl
include(joinpath(@__DIR__, "..", "src", "PhysicsMap.jl"))
using .PhysicsMap
using LinearAlgebra, Printf

const OUT = joinpath(@__DIR__, "..", "..", "results", "T1")
const H_REL = 1e-4
pm = build_map()
N = length(pm)
L = findall(l -> 2 <= l <= 20, pm.l)
S = findall(>=(21), pm.l)
act = vcat(L, S)
degs = [findall(==(k), pm.l) for k in 2:31]
X = reshape(reinterpret(Float64, read(joinpath(OUT, "states.bin"))), N, :)
ld(A) = logabsdet(A)[1]

open(joinpath(OUT, "base_blocks.csv"), "w") do io
    println(io, "state,map,T_s,ld_full,ld_LL,ld_SS,ld_diag")
    for s in axes(X, 2)
        x = Vector(X[:, s])
        for (name, T) in (("phi_40min", pm.Δt), ("phi_6h", 6 * 3600.0))
            J = fd_jacobian(v -> physics_map(pm, v; period = T), x, H_REL * rms(x))
            @printf(io, "%d,%s,%.1f,%.12e,%.12e,%.12e,%.12e\n", s, name, T, ld(J[act, act]), ld(J[L, L]), ld(J[S, S]),
                    sum(ld(J[d, d]) for d in degs))
        end
        flush(io)
        println("state $s done"); flush(stdout)
    end
end
