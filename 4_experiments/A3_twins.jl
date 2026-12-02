# Step A.3: twin runs of the discrete model for the 4 Part A configurations.
#
# For each configuration (time step × hyperdiffusion time scale): 2-year spin-up from the main
# configuration's final state, 1 year of 6-hourly states for the climatology, then 20 initial
# times 10 days apart. Perturbations are white noise in the real coefficient vector, scaled so
# their energy is ε × the climatological anomaly energy, ε ∈ {1e-5, 1e-1}. Control and perturbed
# runs use the model's own continuous leapfrog integration (not the restart map), 120 days.
# Outputs to results/A3_twins/<config>/: clim.json, error.csv (energy of the difference per
# degree l, daily). Analysis in 4_experiments/A3_analysis.py.
#
# usage: julia --project=julia 4_experiments/A3_twins.jl

include(joinpath(@__DIR__, "..", "src", "PhysicsMap.jl"))
using .PhysicsMap
using Printf, Random, Statistics

const OUT = joinpath(@__DIR__, "..", "..", "results", "A3_twins")
const DAY = 86400.0
const SPINUP_DAYS, CLIM_DAYS = 730, 365
const N_IC, SPACING_DAYS, RUN_DAYS = 20, 10, 120
const EPS = [1e-5, 1e-1]

configs = [(name = "dt40_hd4", dt = 40, hd = 4), (name = "dt20_hd4", dt = 20, hd = 4),
           (name = "dt40_hd12", dt = 40, hd = 12), (name = "dt20_hd12", dt = 20, hd = 12)]

"""Continuous leapfrog run from ζ = x; returns the current state every `every` steps, `n` times."""
function trajectory(pm, x, every, n)
    s = continuous_run(pm, x; steps = 2)              # (ζ_0, ζ_Δt)
    out = Vector{Vector{Float64}}(undef, n)
    k = 1                                             # leapfrog steps done (time kΔt)
    for i in 1:n
        while k < i * every
            s = leapfrog_step(pm, s...); k += 1
        end
        out[i] = s[2]
    end
    return out, s
end

for c in configs
    dir = joinpath(OUT, c.name); mkpath(dir)
    pm = build_map(dt_at_T32_minutes = c.dt, diffusion_hours = c.hd)
    w = energy_weights(pm)
    per_day = round(Int, DAY / pm.Δt)
    x = load_state(pm, joinpath(@__DIR__, "..", "..", "results", "03_spinup", "kolmo_s8e-5_drag10d", "final_state.csv"))
    t_spin = @elapsed (x = trajectory(pm, x, per_day * SPINUP_DAYS, 1)[1][end])
    clim = trajectory(pm, x, per_day ÷ 4, 4 * CLIM_DAYS)[1]     # 6-hourly
    μ = mean(clim)
    E_anom = mean(sum(w .* (y .- μ) .^ 2) for y in clim)        # climatological anomaly energy
    E_mean = mean(sum(w .* y .^ 2) for y in clim)
    ics = trajectory(pm, clim[end], per_day * SPACING_DAYS, N_IC)[1]
    write(joinpath(dir, "clim.json"), """{"E_anom": $E_anom, "E_mean": $E_mean, "dt": $(pm.Δt),
 "dt_at_T32_min": $(c.dt), "diffusion_hours": $(c.hd), "eps": $EPS, "n_ic": $N_IC, "run_days": $RUN_DAYS}""")

    rng = Xoshiro(3)
    t_run = @elapsed open(joinpath(dir, "error.csv"), "w") do io
        println(io, "ic,eps,t_days,E," * join(("E_$l" for l in 1:31), ","))
        for (j, x0) in enumerate(ics)
            ctrl = trajectory(pm, x0, per_day, RUN_DAYS)[1]
            for ε in EPS
                d = randn(rng, length(x0))
                d .*= sqrt(ε * E_anom / sum(w .* d .^ 2))
                pert = trajectory(pm, x0 .+ d, per_day, RUN_DAYS)[1]
                for (t, e) in enumerate(vcat([d], pert .- ctrl))
                    El = [sum(w[i] * e[i]^2 for i in eachindex(e) if pm.l[i] == l) for l in 1:31]
                    @printf(io, "%d,%.0e,%d,%.6e,%s\n", j, ε, t - 1, sum(El), join((@sprintf("%.4e", v) for v in El), ","))
                end
            end
        end
    end
    @printf("%-10s Δt = %4.0f s  spin-up %.0f s  twins %.0f s\n", c.name, pm.Δt, t_spin, t_run)
end
