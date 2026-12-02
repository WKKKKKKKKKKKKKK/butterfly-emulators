# Step PC.2: butterfly fingerprint of a known dissipation.
#
# Maps x -> f ⊙ Φ_6h(x) with a per-degree filter f_l applied after every 6 h:
#   base      f = 1
#   S180      ∇⁸ shape, as PC.1 control a_180min       (Δσ = 463 /day)
#   S60       ∇⁸ shape, as PC.1 control a_60min        (Δσ = 4165 /day)
#   M         ∇² shape  f_l = exp(−κ l(l+1)), same Δσ as S180
#   U         uniform   f = exp(−r), same Δσ as S180 ("Hamiltonian skeleton + uniform damping")
# Δσ = −Σ_dof ln f / 6 h exactly. For each map: 1-year spin-up from the main final state,
# 1 year of 6-hourly climatology, then 20 initial times 10 days apart, ε ∈ {1e-5, 1e-1} of the
# map's own climatological anomaly energy, 120 days. Control and perturbed runs use the same map,
# as in the emulator experiments.
# Outputs to results/PC2/: filters.json, <map>/{clim.json, clim_spectrum.csv, error.csv}.
#
# usage: julia --project=julia 4_experiments/PC2_twins.jl

include(joinpath(@__DIR__, "..", "src", "PhysicsMap.jl"))
using .PhysicsMap
using Printf, Random, Statistics

const OUT = joinpath(@__DIR__, "..", "..", "results", "PC2"); mkpath(OUT)
const DAY, T6H = 86400.0, 6 * 3600.0
const SPINUP_DAYS, CLIM_DAYS = 365, 365
const N_IC, SPACING_DAYS, RUN_DAYS = 20, 10, 120
const EPS = [1e-5, 1e-1]

pm = build_map()
w = energy_weights(pm)
R = pm.sim.model.planet.radius
nu(p) = -p.sim.model.horizontal_diffusion.expl[1:32, 1] ./ R       # index = l + 1
ls = 0:31
dof(f_l) = f_l[pm.l .+ 1]                                             # per-degree -> per real dof
f_S(τ) = exp.(-T6H .* (nu(build_map(diffusion_hours = τ / 60)) .- nu(pm)))
fS180, fS60 = f_S(180), f_S(60)
target = -sum(log.(dof(fS180)))                                       # ln|det| change per 6 h
κ = target / sum(pm.l .* (pm.l .+ 1))
fM = exp.(-κ .* ls .* (ls .+ 1))
fU = fill(exp(-target / length(pm)), 32)
filters = [("base", ones(32)), ("S180", fS180), ("S60", fS60), ("M", fM), ("U", fU)]
write(joinpath(OUT, "filters.json"), "{" * join(("\"$n\": {\"f_l\": $(collect(f)), \"dsigma_per_day\": $(-sum(log.(dof(f))) / T6H * DAY)}"
    for (n, f) in filters), ",\n") * "}")

steps(days) = round(Int, days * DAY / T6H)
for (name, f_l) in filters
    dir = joinpath(OUT, name); mkpath(dir)
    fd = dof(f_l)
    F(x) = fd .* physics_map(pm, x)
    function run(x, n)                       # n maps, returns all states including the start
        out = [x]
        for _ in 1:n; push!(out, F(out[end])); end
        return out
    end
    x = load_state(pm, joinpath(@__DIR__, "..", "..", "results", "03_spinup", "kolmo_s8e-5_drag10d", "final_state.csv"))
    t = @elapsed begin
        x = run(x, steps(SPINUP_DAYS))[end]
        clim = run(x, steps(CLIM_DAYS))[2:end]
        μ = mean(clim)
        E_anom = mean(sum(w .* (y .- μ) .^ 2) for y in clim)
        E_mean = mean(sum(w .* y .^ 2) for y in clim)
        spec = [mean(sum(w[i] * y[i]^2 for i in eachindex(y) if pm.l[i] == l) for y in clim) for l in 1:31]
        write(joinpath(dir, "clim.json"), """{"E_anom": $E_anom, "E_mean": $E_mean, "eps": $EPS, "n_ic": $N_IC, "run_days": $RUN_DAYS}""")
        write(joinpath(dir, "clim_spectrum.csv"), "l,E_l\n" * join(("$l,$(spec[l])" for l in 1:31), "\n") * "\n")

        ics = [clim[end]]
        for _ in 2:N_IC; push!(ics, run(ics[end], steps(SPACING_DAYS))[end]); end
        rng = Xoshiro(4)
        open(joinpath(dir, "error.csv"), "w") do io
            println(io, "ic,eps,t_days,E," * join(("E_$l" for l in 1:31), ","))
            for (j, x0) in enumerate(ics)
                ctrl = run(x0, steps(RUN_DAYS))
                for ε in EPS
                    d = randn(rng, length(x0))
                    d .*= sqrt(ε * E_anom / sum(w .* d .^ 2))
                    pert = run(x0 .+ d, steps(RUN_DAYS))
                    for k in 1:4:length(ctrl)            # daily
                        e = pert[k] .- ctrl[k]
                        El = [sum(w[i] * e[i]^2 for i in eachindex(e) if pm.l[i] == l) for l in 1:31]
                        @printf(io, "%d,%.0e,%d,%.6e,%s\n", j, ε, (k - 1) ÷ 4, sum(El), join((@sprintf("%.4e", v) for v in El), ","))
                    end
                end
            end
        end
    end
    @printf("%-5s %.0f s\n", name, t)
end
