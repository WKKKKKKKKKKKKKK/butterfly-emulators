# Step B.1b: off-attractor training pairs with the true dynamics.
#
# Emulators trained only on attractor states blow up in long rollouts (small scales grow, B.2).
# Plain input-noise training (target = the unperturbed next state) would teach the emulator to undo
# the perturbation in one step, i.e. artificial contraction, which is the quantity we measure.
# Instead, for every state of the training split, x' = x + ε σ ⊙ ξ (σ = per-dof climatological std,
# ξ ~ N(0, I) on the l >= 2 dof, ε log-uniform in [EPS_MIN, EPS_MAX]) and the targets are the
# true restart maps Φ_40min(x') and Φ_6h(x'). The emulators thus learn the model's own dynamics,
# including its real damping, in a neighbourhood of the attractor.
# The perturbed input is rounded to Float32 before the maps are applied, so input and target are
# exactly consistent in the stored Float32 files.
# Outputs to results/B1_data/: aug_x.bin, aug_y40.bin, aug_y6h.bin (Float32, row-major (n, N)),
# aug_eps.bin (Float32, n), aug_meta.json.
#
# usage: julia --project=julia 2_data/B1_augment.jl

include(joinpath(@__DIR__, "..", "src", "PhysicsMap.jl"))
using .PhysicsMap
using Printf, Random, Statistics

const DATA = joinpath(@__DIR__, "..", "..", "results", "B1_data")
const EPS_MIN, EPS_MAX = 0.003, 0.1
const SEED = 20261105

pm = build_map()
N = length(pm)
per_year = 365 * 4
ntrain = 16 * per_year
X = Matrix(reshape(reinterpret(Float64, read(joinpath(DATA, "x6h.bin"))), N, :))   # column = state
Xtr = X[:, 1:ntrain]
σ = vec(std(Xtr; dims = 2)) .* (pm.l .>= 2)
rng = MersenneTwister(SEED)

t = @elapsed open(joinpath(DATA, "aug_x.bin"), "w") do iox
    open(joinpath(DATA, "aug_y40.bin"), "w") do io40
        open(joinpath(DATA, "aug_y6h.bin"), "w") do io6
            open(joinpath(DATA, "aug_eps.bin"), "w") do ioe
                for n in 1:ntrain
                    ε = EPS_MIN * (EPS_MAX / EPS_MIN)^rand(rng)
                    x32 = Float32.(Xtr[:, n] .+ ε .* σ .* randn(rng, N))
                    x = Float64.(x32)
                    write(iox, x32)
                    write(io40, Float32.(physics_map(pm, x; period = pm.Δt)))
                    write(io6, Float32.(physics_map(pm, x; period = 6 * 3600)))
                    write(ioe, Float32(ε))
                    n % 2000 == 0 && @printf("%d / %d\n", n, ntrain)
                end
            end
        end
    end
end
write(joinpath(DATA, "aug_meta.json"), """{"n": $ntrain, "N": $N, "dtype": "float32", "order": "row-major (n, N)",
 "source": "x6h.bin training split, sample i -> row i", "eps_range": [$EPS_MIN, $EPS_MAX], "seed": $SEED,
 "targets": {"aug_y40.bin": "restart map 40 min", "aug_y6h.bin": "restart map 6 h"}}""")
@printf("B.1b: %d perturbed states in %.0f s\n", ntrain, t)
