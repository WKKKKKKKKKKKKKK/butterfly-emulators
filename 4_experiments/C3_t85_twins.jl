# Emulator C, reference error growth: butterfly experiment with the T85 model itself (the "truth" of C).
# Same protocol as T.2: 20 initial times 10 days apart (stored T85 states of the test years), control run and
# perturbed runs with ε ∈ {1e-5, 1e-1} of the climatological anomaly energy of the T31-truncated T85 data,
# white noise on the T31 dof with l >= 2, 120 days. Errors measured on the T31 scales (truncated).
# Integration: daily restarts of the T85 model (identical for control and perturbed runs).
# Outputs results/T2/physics_T85/{clim.json, clim_spectrum.csv, error.csv} (T.2 format).
#
# usage: julia --project=julia 4_experiments/C3_t85_twins.jl
include(joinpath(@__DIR__, "..", "src", "T85Lift.jl"))
using Printf, Random, Statistics

const R = joinpath(@__DIR__, "..", "..", "results")
const DIR = joinpath(R, "T2", "physics_T85"); mkpath(DIR)
const DAY = 86400.0
const N_IC, RUN_DAYS, EPS = 20, 120, [1e-5, 1e-1]
N31 = length(pm31)
w = energy_weights(pm31)

# climatology of the T31-truncated T85 data, training years (as for the emulators)
X = reshape(reinterpret(Float64, read(joinpath(R, "B1_data", "xC6h.bin"))), N31, :)
tr = X[:, 1:16 * 365 * 4]
μ = vec(mean(tr; dims = 2))
E_anom = mean(sum(w .* (tr .- μ) .^ 2; dims = 1))
E_mean = mean(sum(w .* tr .^ 2; dims = 1))
spec = [mean(sum(w[pm31.l .== l] .* tr[pm31.l .== l, :] .^ 2; dims = 1)) for l in 1:31]
write(joinpath(DIR, "clim.json"), """{"E_anom": $E_anom, "E_mean": $E_mean, "eps": $EPS, "n_ic": $N_IC, "run_days": $RUN_DAYS}""")
write(joinpath(DIR, "clim_spectrum.csv"), "l,E_l\n" * join(("$l,$(spec[l])" for l in 1:31), "\n") * "\n")

mtxt = read(joinpath(R, "05_t85", "meta.json"), String)
n85 = [parse(Int, m.captures[1]) for m in eachmatch(r"\"n_coeffs\": (\d+)", mtxt)][2]
F = reshape(reinterpret(ComplexF64, read(joinpath(R, "05_t85", "t85_states.bin"))), n85, :)
i0 = round(Int, 18 * 365 / 10) + 2                     # first stored state in the test years
ics = [from_coeffs(pm85, F[:, i0 + j]) for j in 0:N_IC - 1]
day(x) = physics_map(pm85, x; period = DAY)
function run(x)
    out = [x]
    for _ in 1:RUN_DAYS; push!(out, day(out[end])); end
    return out
end
rng = Xoshiro(4)
mask = pm31.l .>= 2
t = @elapsed open(joinpath(DIR, "error.csv"), "w") do io
    println(io, "ic,eps,t_days,E," * join(("E_$l" for l in 1:31), ","))
    for (j, x0) in enumerate(ics)
        ctrl = run(x0)
        for ε in EPS
            d = randn(rng, N31) .* mask
            d .*= sqrt(ε * E_anom / sum(w .* d .^ 2))
            pert = run(x0 .+ lift(d))
            for k in eachindex(ctrl)
                e = truncate(pert[k]) .- truncate(ctrl[k])
                El = [sum(w[i] * e[i]^2 for i in eachindex(e) if pm31.l[i] == l) for l in 1:31]
                @printf(io, "%d,%.0e,%d,%.6e,%s\n", j, ε, k - 1, sum(El), join((@sprintf("%.4e", v) for v in El), ","))
            end
        end
        flush(io)
        println("ic $j done"); flush(stdout)
    end
end
@printf("T85 twins: %.0f s\n", t)
