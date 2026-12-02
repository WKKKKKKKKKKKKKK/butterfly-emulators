# Step B.2b: true restart maps Φ_T of the states in a Float32 file (from 3_emulators/B2_dagger_states.py).
# usage: julia --project=julia 3_emulators/B1_targets.jl results/B1_data/dag_B_x.bin 21600
#   writes <input>_y.bin  (…_x.bin -> …_y.bin), Float32, row-major (n, N)
include(joinpath(@__DIR__, "..", "src", "PhysicsMap.jl"))
using .PhysicsMap
using Printf

inp, period = ARGS[1], parse(Float64, ARGS[2])
pm = build_map()
N = length(pm)
X = reshape(reinterpret(Float32, read(inp)), N, :)
out = replace(inp, "_x.bin" => "_y.bin")
t = @elapsed open(out, "w") do io
    for n in axes(X, 2)
        write(io, Float32.(physics_map(pm, Float64.(X[:, n]); period = period)))
    end
end
@printf("%d targets (T = %.0f s) in %.0f s -> %s\n", size(X, 2), period, t, out)
