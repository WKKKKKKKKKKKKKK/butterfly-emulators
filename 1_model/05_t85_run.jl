# Step 0.5: long T85 run of the main configuration, for emulator C (stage 2).
#
# Same forcing and drag as the T31 main configuration (strength 8e-5, drag 10 days); the
# hyperdiffusion and Δt follow SpeedyWeather's resolution scaling. After SPINUP_YEARS, stores
#   - 6-hourly vorticity truncated to T31 (same coefficient order as the T31 model) -> t31_6h.bin
#   - full T85 states every 10 days (initial conditions for T85-truth twin runs)    -> t85_states.bin
#   - energy, enstrophy and zonal energy fraction every 6 h over the whole run        -> timeseries.csv
# Outputs to results/05_t85/. The run takes about an hour on one thread.
#
# usage: julia --project=julia 1_model/05_t85_run.jl

using SpeedyWeather
using SpeedyWeather: get_step
using Printf

const OUT = joinpath(@__DIR__, "..", "..", "results", "05_t85"); mkpath(OUT)
const DAY = 86400.0
# years can be overridden for a quick test, e.g. SPINUP_YEARS=0 DATA_YEARS=0.1
const SPINUP_YEARS = parse(Float64, get(ENV, "SPINUP_YEARS", "5"))
const DATA_YEARS = parse(Float64, get(ENV, "DATA_YEARS", "20"))
const STATE_EVERY_DAYS = 10

mutable struct Recorder <: SpeedyWeather.AbstractCallback
    every::Int                  # 6 h in time steps
    data_from::Float64          # [s]
    idx_t31::Vector{Int}        # T85 coefficient index of each T31 coefficient
    extra_t31::BitVector        # T31 coefficients with 0-based l = 32 (set to zero)
    io_t31::IO
    io_full::IO
    n_t31::Int
    n_full::Int
    t::Vector{Float64}
    E::Vector{Float64}
    Z::Vector{Float64}
    E_zonal::Vector{Float64}
end
SpeedyWeather.initialize!(::Recorder, args...) = nothing
SpeedyWeather.finalize!(::Recorder, args...) = nothing

function SpeedyWeather.callback!(r::Recorder, vars, model)
    clock = vars.prognostic.clock
    clock.step_counter % r.every == 0 || return nothing
    vor = get_step(vars.prognostic.vorticity, 2)
    ζ = vec(vor.data[:, 1]) ./ vars.prognostic.scale[]
    E = Z = Ez = 0.0
    for (k, c) in enumerate(ζ)
        l, m = vor.spectrum.l_indices[k] - 1, vor.spectrum.m_indices[k] - 1
        (l == 0 || l >= model.spectral_grid.truncation) && continue
        s = (m == 0 ? 1.0 : 2.0) * abs2(c)
        Z += s; E += s / (l * (l + 1)); m == 0 && (Ez += s / (l * (l + 1)))
    end
    t = clock.step_counter * model.time_stepping.Δt
    push!(r.t, t); push!(r.E, E); push!(r.Z, Z); push!(r.E_zonal, Ez)
    if t >= r.data_from
        ζ31 = ζ[r.idx_t31]
        ζ31[r.extra_t31] .= 0       # the T31 layout's extra degree l = 32 is not part of the T31 state
        write(r.io_t31, ζ31); r.n_t31 += 1
        if round(Int, t - r.data_from) % round(Int, STATE_EVERY_DAYS * DAY) == 0
            write(r.io_full, ζ); r.n_full += 1
        end
    end
    return nothing
end

sg = SpectralGrid(truncation = 86, nlayers = 1, NF = Float64)
model = BarotropicModel(
    sg;
    time_stepping = Leapfrog(sg),
    forcing = KolmogorovFlow(sg; strength = 8.0e-5, wavenumber = 8),
    drag = LinearVorticityDrag(sg; c = 1 / (10.0 * DAY)),
)
every = round(Int, 6 * 3600 / model.time_stepping.Δt)
@assert every * model.time_stepping.Δt ≈ 6 * 3600 "Δt = $(model.time_stepping.Δt) s does not divide 6 h"

# T31 coefficient order from a T31 spectral grid, located in the T85 coefficient vector
s31 = get_step(initialize!(BarotropicModel(SpectralGrid(truncation = 32, nlayers = 1))).variables.prognostic.vorticity, 1).spectrum
lm85 = Dict{Tuple{Int, Int}, Int}()
rec = nothing
sim = initialize!(model)
spec85 = get_step(sim.variables.prognostic.vorticity, 1).spectrum
foreach(k -> lm85[(spec85.l_indices[k], spec85.m_indices[k])] = k, eachindex(spec85.l_indices))
idx_t31 = [lm85[(s31.l_indices[k], s31.m_indices[k])] for k in eachindex(s31.l_indices)]

open(joinpath(OUT, "t31_6h.bin"), "w") do io_t31
    open(joinpath(OUT, "t85_states.bin"), "w") do io_full
        global rec = Recorder(every, round(Int, SPINUP_YEARS * 365) * DAY, idx_t31, s31.l_indices .- 1 .>= 32, io_t31, io_full, 0, 0,
            Float64[], Float64[], Float64[], Float64[])
        add!(model, :recorder => rec)
        elapsed = @elapsed run!(sim, period = Day(round(Int, 365 * (SPINUP_YEARS + DATA_YEARS))))
        @printf("T85 run: %.0f s, Δt = %.0f s, T31 snapshots = %d, T85 states = %d\n",
            elapsed, model.time_stepping.Δt, rec.n_t31, rec.n_full)
    end
end

open(joinpath(OUT, "timeseries.csv"), "w") do io
    println(io, "t_days,E,Z,E_zonal")
    for i in eachindex(rec.t)
        @printf(io, "%.4f,%.10e,%.10e,%.10e\n", rec.t[i] / DAY, rec.E[i], rec.Z[i], rec.E_zonal[i])
    end
end
open(joinpath(OUT, "meta.json"), "w") do io
    print(io, """{"t31_6h": {"n_snapshots": $(rec.n_t31), "n_coeffs": $(length(idx_t31)), "dtype": "complex128",
 "interval_hours": 6, "l_indices_1based": $(s31.l_indices), "m_indices_1based": $(s31.m_indices), "truncation": 32},
 "t85_states": {"n_states": $(rec.n_full), "n_coeffs": $(length(spec85.l_indices)), "interval_days": $STATE_EVERY_DAYS,
 "l_indices_1based": $(spec85.l_indices), "m_indices_1based": $(spec85.m_indices), "truncation": 86},
 "strength": 8.0e-5, "drag_days": 10.0, "dt_seconds": $(model.time_stepping.Δt),
 "spinup_years": $SPINUP_YEARS, "data_years": $DATA_YEARS}""")
end
