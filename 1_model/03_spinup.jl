# Step 0.3: spin up forced 2-D turbulence at T31 and check statistical steadiness.
#
# Runs a few forcing/drag configurations, records energy and enstrophy every 6 h,
# and stores 6-hourly vorticity snapshots of the last years (for the decorrelation time).
# Outputs to results/03_spinup/<config>/ : timeseries.csv, snapshots.bin (+ .json header),
# final_state.csv. Plots are made by scripts/03_spinup_plots.py (not included).
#
# usage: julia --project=julia 1_model/03_spinup.jl

using SpeedyWeather
using Printf

const OUT = joinpath(@__DIR__, "..", "..", "results", "03_spinup")
const YEARS = 5
const SNAPSHOT_YEARS = 2
const DAY = 86400.0

# --- diagnostics callback ----------------------------------------------------------
# E ∝ Σ S_l / (l(l+1)), Z ∝ Σ S_l with S_l = Σ_m w_m |ζ_lm|², w_0 = 1, w_m>0 = 2
# (real field). Units are spectral-normalized; only time behaviour and ratios matter here.
mutable struct Monitor <: SpeedyWeather.AbstractCallback
    every::Int                   # record every `every` time steps (6 h)
    snapshot_from::Float64       # store vorticity snapshots after this time [s]
    t::Vector{Float64}
    E::Vector{Float64}
    Z::Vector{Float64}
    E_zonal::Vector{Float64}
    urms::Vector{Float64}        # rms speed over grid points [m/s] (octahedral grid ≈ equal area)
    snapshots::Vector{Vector{ComplexF64}}
    ubar_lat::Vector{Float64}    # latitudes of the rings [°N]
    ubar_sum::Vector{Float64}    # accumulated zonal-mean u per ring over the snapshot period
    ubar_n::Int
end
Monitor(every, snapshot_from) = Monitor(every, snapshot_from, Float64[], Float64[], Float64[], Float64[],
    Float64[], Vector{ComplexF64}[], Float64[], Float64[], 0)

SpeedyWeather.initialize!(::Monitor, args...) = nothing
SpeedyWeather.finalize!(::Monitor, args...) = nothing

function current_vorticity(vars)
    vor = SpeedyWeather.get_step(vars.prognostic.vorticity, 2)   # leapfrog: step 2 is the current one
    scale = vars.prognostic.scale[]                              # vorticity is radius-scaled during a run
    return vec(vor.data[:, 1]) ./ scale, vor.spectrum
end

function SpeedyWeather.callback!(m::Monitor, vars, model)
    clock = vars.prognostic.clock
    clock.step_counter % m.every == 0 || return nothing
    ζ, spectrum = current_vorticity(vars)
    E = Z = Ez = 0.0
    for (k, c) in enumerate(ζ)
        l = spectrum.l_indices[k] - 1          # 0-based degree
        mm = spectrum.m_indices[k] - 1
        (l == 0 || l >= model.spectral_grid.truncation) && continue
        w = mm == 0 ? 1.0 : 2.0
        s = w * abs2(c)
        Z += s
        e = s / (l * (l + 1))
        E += e
        mm == 0 && (Ez += e)
    end
    t = clock.step_counter * model.time_stepping.Δt
    u = vec(vars.grid.u.data[:, 1]); v = vec(vars.grid.v.data[:, 1])
    push!(m.t, t); push!(m.E, E); push!(m.Z, Z); push!(m.E_zonal, Ez)
    push!(m.urms, sqrt(sum(abs2, u) / length(u) + sum(abs2, v) / length(v)))
    if t >= m.snapshot_from
        push!(m.snapshots, copy(ζ))
        latd = model.geometry.latds
        if isempty(m.ubar_lat)
            m.ubar_lat = sort(unique(latd)); m.ubar_sum = zeros(length(m.ubar_lat))
        end
        for (j, φ) in enumerate(m.ubar_lat)
            idx = findall(==(φ), latd)
            m.ubar_sum[j] += sum(u[idx]) / length(idx)
        end
        m.ubar_n += 1
    end
    return nothing
end

# --- configurations ----------------------------------------------------------------
configs = [
    # first round (2026-11-02): s2e-5 with 5 d and 10 d drag ends (almost) purely zonal and laminar
    (name = "kolmo_s2e-5_drag10d", strength = 2.0e-5, drag_days = 10.0),
    (name = "kolmo_s4e-5_drag10d", strength = 4.0e-5, drag_days = 10.0),
    (name = "kolmo_s8e-5_drag10d", strength = 8.0e-5, drag_days = 10.0),
    (name = "kolmo_s4e-5_drag20d", strength = 4.0e-5, drag_days = 20.0),
    (name = "kolmo_s8e-5_drag20d", strength = 8.0e-5, drag_days = 20.0),
]

for cfg in configs
    dir = joinpath(OUT, cfg.name); mkpath(dir)
    sg = SpectralGrid(truncation = 32, nlayers = 1, NF = Float64)
    model = BarotropicModel(
        sg;
        time_stepping = Leapfrog(sg),
        forcing = KolmogorovFlow(sg; strength = cfg.strength, wavenumber = 8),
        drag = LinearVorticityDrag(sg; c = 1 / (cfg.drag_days * DAY)),
    )
    every = round(Int, 6 * 3600 / model.time_stepping.Δt)
    mon = Monitor(every, (YEARS - SNAPSHOT_YEARS) * 365 * DAY)
    add!(model, :monitor => mon)
    sim = initialize!(model)
    elapsed = @elapsed run!(sim, period = Day(365 * YEARS))
    @printf("%-24s  %.1f s  Δt = %.0f s  samples = %d  snapshots = %d\n",
        cfg.name, elapsed, model.time_stepping.Δt, length(mon.t), length(mon.snapshots))

    open(joinpath(dir, "timeseries.csv"), "w") do io
        println(io, "t_days,E,Z,E_zonal,urms")
        for i in eachindex(mon.t)
            @printf(io, "%.4f,%.10e,%.10e,%.10e,%.6f\n", mon.t[i] / DAY, mon.E[i], mon.Z[i], mon.E_zonal[i], mon.urms[i])
        end
    end
    open(joinpath(dir, "zonal_mean_u.csv"), "w") do io
        println(io, "lat_deg,u_mean")
        foreach(j -> @printf(io, "%.4f,%.6f\n", mon.ubar_lat[j], mon.ubar_sum[j] / mon.ubar_n), eachindex(mon.ubar_lat))
    end

    # snapshots as raw little-endian complex128, shape (n_snapshots, n_coeffs)
    ζ, spectrum = current_vorticity(sim.variables)
    open(io -> foreach(s -> write(io, s), mon.snapshots), joinpath(dir, "snapshots.bin"), "w")
    open(joinpath(dir, "snapshots.json"), "w") do io
        print(io, """{"n_snapshots": $(length(mon.snapshots)), "n_coeffs": $(length(ζ)), "dtype": "complex128",
 "interval_hours": 6, "l_indices_1based": $(spectrum.l_indices), "m_indices_1based": $(spectrum.m_indices),
 "truncation": $(sg.truncation), "strength": $(cfg.strength), "drag_days": $(cfg.drag_days),
 "dt_seconds": $(model.time_stepping.Δt)}""")
    end
    open(joinpath(dir, "final_state.csv"), "w") do io
        println(io, "l,m,re,im")
        for k in eachindex(ζ)
            @printf(io, "%d,%d,%.17e,%.17e\n", spectrum.l_indices[k] - 1, spectrum.m_indices[k] - 1, real(ζ[k]), imag(ζ[k]))
        end
    end
end
