# Small-scale-only butterfly experiment, physical baseline (Φ_6h).
# Same protocol and initial times as PC.2 base (results/PC2/base): 1-year spin-up from the main final state,
# 1 year of climatology, 20 initial times 10 days apart, 120 days. Only change: one perturbation per initial
# time, random on the l >= 21 dof only, ε = 1e-5 of the climatological anomaly energy.
# Output results/T2_small/physics/{clim.json, error.csv} (PC.2 format).
#
# usage: julia --project=julia 4_experiments/T2_small_base.jl
include(joinpath(@__DIR__, "..", "src", "PhysicsMap.jl"))
using .PhysicsMap
using Printf, Random, Statistics

const DIR = joinpath(@__DIR__, "..", "..", "results", "T2_small", "physics"); mkpath(DIR)
const DAY, T6H = 86400.0, 6 * 3600.0
const N_IC, SPACING_DAYS, RUN_DAYS, EPS, LMIN = 20, 10, 120, 1e-5, 21

pm = build_map()
w = energy_weights(pm)
F(x) = physics_map(pm, x)
steps(days) = round(Int, days * DAY / T6H)
function run(x, n)
    out = [x]
    for _ in 1:n; push!(out, F(out[end])); end
    return out
end
x = load_state(pm, joinpath(@__DIR__, "..", "..", "results", "03_spinup", "kolmo_s8e-5_drag10d", "final_state.csv"))
x = run(x, steps(365))[end]
clim = run(x, steps(365))[2:end]
μ = mean(clim)
E_anom = mean(sum(w .* (y .- μ) .^ 2) for y in clim)
E_mean = mean(sum(w .* y .^ 2) for y in clim)
write(joinpath(DIR, "clim.json"), """{"E_anom": $E_anom, "E_mean": $E_mean, "eps": [$EPS], "n_ic": $N_IC, "run_days": $RUN_DAYS, "lmin": $LMIN}""")
ics = [clim[end]]
for _ in 2:N_IC; push!(ics, run(ics[end], steps(SPACING_DAYS))[end]); end
rng = Xoshiro(4)
mask = pm.l .>= LMIN
open(joinpath(DIR, "error.csv"), "w") do io
    println(io, "ic,eps,t_days,E," * join(("E_$l" for l in 1:31), ","))
    for (j, x0) in enumerate(ics)
        ctrl = run(x0, steps(RUN_DAYS))
        d = randn(rng, length(x0)) .* mask
        d .*= sqrt(EPS * E_anom / sum(w .* d .^ 2))
        pert = run(x0 .+ d, steps(RUN_DAYS))
        for k in 1:4:length(ctrl)
            e = pert[k] .- ctrl[k]
            El = [sum(w[i] * e[i]^2 for i in eachindex(e) if pm.l[i] == l) for l in 1:31]
            @printf(io, "%d,%.0e,%d,%.6e,%s\n", j, EPS, (k - 1) ÷ 4, sum(El), join((@sprintf("%.4e", v) for v in El), ","))
        end
        flush(io)
    end
end
println("physics small-scale done")
