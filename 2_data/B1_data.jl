# Step B.1: training data for emulators 0 and B (T31 main configuration).
#
# One continuous run (chained leapfrog steps, identical to the model's own run) from the main
# spin-up state: 1 year of further spin-up, then DATA_YEARS of data. Every 6 h it writes
#   x6h.bin   the state ζ_n                                  (emulator B: pairs n -> n + 1)
#   x40.bin   the state one model step (40 min) later, ζ_n+  (emulator 0: pairs ζ_n -> ζ_n+)
# so both emulators get the same number of training pairs from the same states. Both files are
# Float64, row-major (n_samples × N), N = 1023 real dof in the PhysicsMap layout.
# Restart check: on every 120th sample (30 days apart) it also evaluates the restart maps
# Φ_40min and Φ_6h, the baselines of the emulators, and records how far the trajectory data are
# from them relative to the one-step change (restart_check.csv).
# Outputs to results/B1_data/: x6h.bin, x40.bin, restart_check.csv, energy.csv, meta.json.
#
# usage: julia --project=julia 2_data/B1_data.jl        (env DATA_YEARS overrides 20)

include(joinpath(@__DIR__, "..", "src", "PhysicsMap.jl"))
using .PhysicsMap
using Printf

const OUT = joinpath(@__DIR__, "..", "..", "results", "B1_data"); mkpath(OUT)
const DAY = 86400.0
const DATA_YEARS = parse(Int, get(ENV, "DATA_YEARS", "20"))
const SPINUP_DAYS = 365
const CHECK_EVERY = 120                      # samples (30 days)

pm = build_map()
w = energy_weights(pm)
N = length(pm)
per6h = round(Int, 6 * 3600 / pm.Δt)
@assert per6h * pm.Δt ≈ 6 * 3600
nsamples = DATA_YEARS * 365 * 4

x = load_state(pm, joinpath(@__DIR__, "..", "..", "results", "03_spinup", "kolmo_s8e-5_drag10d", "final_state.csv"))
prev, cur = continuous_run(pm, x; steps = round(Int, SPINUP_DAYS * DAY / pm.Δt) + 1)

enorm(v) = sqrt(sum(w .* v .^ 2))
t = @elapsed open(joinpath(OUT, "x6h.bin"), "w") do io6
    open(joinpath(OUT, "x40.bin"), "w") do io40
        open(joinpath(OUT, "restart_check.csv"), "w") do ioc
            open(joinpath(OUT, "energy.csv"), "w") do ioe
                println(ioc, "sample,t_days,step40_change,restart40_diff,step6h_change,restart6h_diff")
                println(ioe, "sample,t_days,E")
                global prev, cur
                for n in 0:nsamples-1
                    write(io6, cur)
                    @printf(ioe, "%d,%.2f,%.10e\n", n, n / 4, sum(w .* cur .^ 2))
                    x0 = copy(cur)
                    check = n % CHECK_EVERY == 0 && n + 1 < nsamples
                    phi40 = check ? physics_map(pm, x0; period = pm.Δt) : nothing
                    phi6 = check ? physics_map(pm, x0; period = 6 * 3600) : nothing
                    for k in 1:per6h
                        prev, cur = leapfrog_step(pm, prev, cur)
                        k == 1 && write(io40, cur)
                        if check && k == 1
                            global d40 = (enorm(cur .- x0), enorm(phi40 .- cur))
                        end
                    end
                    check && @printf(ioc, "%d,%.2f,%.6e,%.6e,%.6e,%.6e\n", n, n / 4, d40..., enorm(cur .- x0), enorm(phi6 .- cur))
                end
            end
        end
    end
end

write(joinpath(OUT, "meta.json"), """{"n_samples": $nsamples, "N": $N, "dtype": "float64", "order": "row-major (n_samples, N)",
 "interval_hours": 6, "step0_minutes": $(pm.Δt / 60), "data_years": $DATA_YEARS, "spinup_days_after_03": $SPINUP_DAYS,
 "split_years": {"train": [0, $(DATA_YEARS - 4)], "val": [$(DATA_YEARS - 4), $(DATA_YEARS - 2)], "test": [$(DATA_YEARS - 2), $DATA_YEARS]},
 "l": $(pm.l), "m": $(pm.m), "energy_weights": $w,
 "config": {"strength": 8.0e-5, "drag_days": 10.0, "wavenumber": 8, "dt_minutes": $(pm.Δt / 60), "diffusion_hours": 4}}""")
@printf("B.1: %d samples (%d years) in %.0f s\n", nsamples, DATA_YEARS, t)
