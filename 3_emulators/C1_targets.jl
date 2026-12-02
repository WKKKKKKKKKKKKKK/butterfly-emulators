# Emulator C, DAgger targets: for each T31 state of a Float32 file (3_emulators/B2_dagger_states.py), the T85
# 6 h map started from the state lifted to T85 with zero sub-grid content, truncated back to T31
# (src/T85Lift.jl; C1_data.jl measures this lift error: about 4% of the 6 h change).
# usage: julia --project=julia 3_emulators/C1_targets.jl results/B1_data/dag_C_x.bin     -> ..._y.bin (Float32)
include(joinpath(@__DIR__, "..", "src", "T85Lift.jl"))
using Printf

inp = ARGS[1]
N = length(pm31)
X = reshape(reinterpret(Float32, read(inp)), N, :)
out = replace(inp, "_x.bin" => "_y.bin")
t = @elapsed open(out, "w") do io
    for n in axes(X, 2)
        write(io, Float32.(phi85_31(Float64.(X[:, n]))))
    end
end
@printf("%d T85 targets in %.0f s -> %s\n", size(X, 2), t, out)
