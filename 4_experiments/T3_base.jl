# Step T.3 (physics): full Lyapunov spectrum of a baseline map along its own trajectory (T3_traj.jl).
# Benettin QR on the l >= 2 block (1020 dof, as for σ in T.1): Q_k R_k = J(x_{k-1}) Q_{k-1}, J by central
# finite differences. The first 10 days only align Q; λ_i = mean of ln|R_ii| over the remaining 80 days.
# B.3 check at every step: Σ ln|R_ii| = ln|det J| (Q is orthogonal).
# Outputs results/T3/spectrum_<map>.csv (i, lambda per day), running_<map>.csv (day, λ1), check_<map>.txt.
#
# usage: julia --project=julia 4_experiments/T3_base.jl phi_40min    (or phi_6h)
include(joinpath(@__DIR__, "..", "src", "PhysicsMap.jl"))
using .PhysicsMap
using LinearAlgebra, Printf, Random

const OUT = joinpath(@__DIR__, "..", "..", "results", "T3")
const DAY, H_REL, SPIN_DAYS = 86400.0, 1e-4, 10
name = ARGS[1]
pm = build_map()
N = length(pm)
T = name == "phi_40min" ? pm.Δt : 6 * 3600.0
act = findall(>=(2), pm.l)
raw = Vector{Float64}(undef, filesize(joinpath(OUT, "traj_$name.bin")) ÷ 8)
read!(joinpath(OUT, "traj_$name.bin"), raw)
X = reshape(raw, N, :)                       # column k = state k-1
nsteps = size(X, 2) - 1
nspin = round(Int, SPIN_DAYS * DAY / T)

Q = Matrix(qr(randn(MersenneTwister(0), length(act), length(act))).Q)
acc = zeros(length(act)); logdet_sum = 0.0; maxdiff = 0.0
t0 = time()
open(joinpath(OUT, "running_$name.csv"), "w") do io
    println(io, "day,lambda1,sum")
    for k in 1:nsteps
        x = X[:, k]
        J = fd_jacobian(v -> physics_map(pm, v; period = T), x, H_REL * rms(x))[act, act]
        F = qr(J * Q)
        global Q = Matrix(F.Q)
        r = log.(abs.(diag(F.R)))
        global maxdiff = max(maxdiff, abs(sum(r) - logabsdet(J)[1]) / abs(logabsdet(J)[1]))
        if k > nspin
            acc .+= r
            global logdet_sum += logabsdet(J)[1]
            m = k - nspin
            if m % round(Int, DAY / T) == 0
                @printf(io, "%.4f,%.8f,%.6f\n", m * T / DAY, acc[1] / (m * T / DAY), sum(acc) / (m * T / DAY))
                flush(io)
            end
        end
        k % 100 == 0 && println("$name step $k/$nsteps, $(round(time() - t0)) s"); flush(stdout)
    end
end
navg = nsteps - nspin
lam = sort(acc ./ (navg * T / DAY); rev = true)
open(joinpath(OUT, "spectrum_$name.csv"), "w") do io
    println(io, "i,lambda")
    for (i, l) in enumerate(lam); @printf(io, "%d,%.10e\n", i, l); end
end
open(joinpath(OUT, "check_$name.txt"), "w") do io
    println(io, "steps averaged: $navg ($(navg * T / DAY) days)")
    println(io, "sum lambda (1/day): $(sum(lam))")
    println(io, "mean ln|det J| / T (1/day): $(logdet_sum / (navg * T / DAY))")
    println(io, "max per-step |sum ln R_ii - ln|det J|| / |ln|det J||: $maxdiff")
end
println("$name done, $(round(time() - t0)) s")
