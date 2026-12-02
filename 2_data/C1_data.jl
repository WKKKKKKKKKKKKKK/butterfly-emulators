# Emulator C, data: the 6-hourly T85 states truncated to T31 (results/05_t85/t31_6h.bin, complex T31 layout)
# converted to the 1023 real dof of the PhysicsMap layout -> results/B1_data/xC6h.bin (Float64, row-major
# (n, N)); the first 20 × 365 × 4 = 29200 snapshots, so the train/val/test years are those of B.1.
# Checks:
#   1. the T85 map of src/T85Lift.jl reproduces the T85 run: full stored T85 state j, one 6 h restart map,
#      truncated, against T31 snapshot 40 j + 1 (relative error, should be small);
#   2. phi85_31 (zero sub-grid content) against the same snapshot: the error of the lift used for the
#      DAgger targets, compared with the 6 h change itself.
#
# usage: julia --project=julia 2_data/C1_data.jl
include(joinpath(@__DIR__, "..", "src", "T85Lift.jl"))
using Printf

const R = joinpath(@__DIR__, "..", "..", "results")
mtxt = read(joinpath(R, "05_t85", "meta.json"), String)
ncs = [parse(Int, m.captures[1]) for m in eachmatch(r"\"n_coeffs\": (\d+)", mtxt)]
n31 = ncs[1]
@assert n31 == pm31.ncoeff "T31 layout: $n31 vs $(pm31.ncoeff)"
raw = reinterpret(ComplexF64, read(joinpath(R, "05_t85", "t31_6h.bin")))
C = reshape(raw, n31, :)
nkeep = 20 * 365 * 4
open(joinpath(R, "B1_data", "xC6h.bin"), "w") do io
    for j in 1:nkeep
        write(io, from_coeffs(pm31, C[:, j]))
    end
end
println("wrote $nkeep states, N = $(length(pm31)); T85 Δt = $(pm85.Δt) s")

n85 = ncs[2]
@assert n85 == pm85.ncoeff
F = reshape(reinterpret(ComplexF64, read(joinpath(R, "05_t85", "t85_states.bin"))), n85, :)
w = energy_weights(pm31)
en(v) = sqrt(sum(w .* v .^ 2))
for j in (1, 100, 300)
    x85 = from_coeffs(pm85, F[:, j])
    x0 = from_coeffs(pm31, C[:, 40 * (j - 1) + 1])
    x1 = from_coeffs(pm31, C[:, 40 * (j - 1) + 2])
    full = truncate(physics_map(pm85, x85))
    lifted = phi85_31(x0)
    @printf("state %3d: |trunc(x85) - snapshot| / |x| = %.1e;  6 h map error: full %.2e, lifted %.2e  (relative to the 6 h change)\n",
        j, en(truncate(x85) - x0) / en(x0), en(full - x1) / en(x1 - x0), en(lifted - x1) / en(x1 - x0))
end
