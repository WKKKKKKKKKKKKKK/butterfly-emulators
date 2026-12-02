# Emulator C: the T85 model as a map on T31 states (for the DAgger targets and the T85 twin runs).
#
#   lift(x31)      T31 real state -> T85 real state, coefficients with l > 31 set to zero
#   truncate(x85)  T85 real state -> T31 real state (drops l > 31)
#   phi85_31(x31)  truncate(Φ_6h^T85(lift(x31))): "the true 6 h map" for a T31 state with no sub-grid content
# The T85 model is configured exactly as in 1_model/05_t85_run.jl (default resolution-scaled hyperdiffusion).
include(joinpath(@__DIR__, "PhysicsMap.jl"))
using .PhysicsMap

const pm31 = build_map()
const pm85 = build_map(truncation = 86, diffusion_hours = nothing)
const idx85 = let d = Dict((pm85.l[i], pm85.m[i], pm85.imag[i]) => i for i in eachindex(pm85.l))
    [d[(pm31.l[i], pm31.m[i], pm31.imag[i])] for i in eachindex(pm31.l)]
end

lift(x31) = (x = zeros(length(pm85)); x[idx85] .= x31; x)
truncate(x85) = x85[idx85]
phi85_31(x31; period = 6 * 3600.0) = truncate(physics_map(pm85, lift(x31); period = period))
