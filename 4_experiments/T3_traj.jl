# Step T.3 (trajectories): one physical trajectory per baseline map, along which all Lyapunov spectra are
# computed (physics by finite differences in T3_base.jl, emulators by autodiff in T3_emulators.py).
# Start: the first T.1 state. Φ_40min iterated 90 days (3240 steps), Φ_6h iterated 90 days (360 steps).
# Outputs results/T3/traj_phi_40min.bin and traj_phi_6h.bin (Float64, row-major (steps + 1, N)).
#
# usage: julia --project=julia 4_experiments/T3_traj.jl
include(joinpath(@__DIR__, "..", "src", "PhysicsMap.jl"))
using .PhysicsMap

const OUT = joinpath(@__DIR__, "..", "..", "results", "T3"); mkpath(OUT)
const DAYS = 90
pm = build_map()
N = length(pm)
x0 = Vector{Float64}(undef, N)
read!(joinpath(@__DIR__, "..", "..", "results", "T1", "states.bin"), x0)   # first T.1 state
for (name, T) in (("phi_40min", pm.Δt), ("phi_6h", 6 * 3600.0))
    n = round(Int, DAYS * 86400 / T)
    open(joinpath(OUT, "traj_$name.bin"), "w") do io
        x = copy(x0); write(io, x)
        for _ in 1:n
            x = physics_map(pm, x; period = T); write(io, x)
        end
    end
    println("$name: $n steps")
end
