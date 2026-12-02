# Step B.2: fixed linear maps between the T31 state and a 48 × 96 Gaussian grid (for the CNN emulators).
#
#   S_zeta, S_U, S_V   (4608 × 1023)  state x -> grid ζ, U = u cos φ, V = v cos φ (SpeedyWeather convention, radius 1)
#   A                  (1023 × 4608)  grid field -> state (spectral analysis, truncated to the T31 dof)
# All are exact linear functions of the state; A · S_zeta = I is checked. The grid is ring by ring from
# north to south, 96 longitudes per ring. Writes results/B2_transforms/{S_zeta,S_U,S_V,A}.bin
# (Float64, column-major as Julia stores them) and grid.json (latitudes).
#
# usage: julia --project=julia 2_data/B2_transforms.jl

include(joinpath(@__DIR__, "..", "src", "PhysicsMap.jl"))
using .PhysicsMap
using SpeedyWeather, Printf, LinearAlgebra

const OUT = joinpath(@__DIR__, "..", "..", "results", "B2_transforms"); mkpath(OUT)
pm = build_map()
N = length(pm)
sg = SpectralGrid(truncation = 32, Grid = FullGaussianGrid, nlayers = 1, NF = Float64)
S = SpectralTransform(sg)
spec(c) = (s = zeros(LowerTriangularMatrix{ComplexF64}, 33, 32); s.data .= c; s)
G = length(transform(spec(zeros(ComplexF64, pm.ncoeff)), S).data)

Sz, SU, SV = zeros(G, N), zeros(G, N), zeros(G, N)
for i in 1:N
    e = zeros(N); e[i] = 1
    vor = spec(to_coeffs(pm, e))
    U = zeros(LowerTriangularMatrix{ComplexF64}, 33, 32); V = similar(U); V .= 0
    SpeedyTransforms.UV_from_vor!(U, V, vor, S; radius = 1)
    Sz[:, i] = transform(vor, S).data
    SU[:, i] = transform(U, S).data
    SV[:, i] = transform(V, S).data
end
A = zeros(N, G)
grid0 = transform(spec(zeros(ComplexF64, pm.ncoeff)), S)
for j in 1:G
    grid0.data .= 0; grid0.data[j] = 1
    A[:, j] = from_coeffs(pm, transform(grid0, S).data)
end
err = maximum(abs.(A * Sz - I(N)))
@printf("grid points %d, max |A S_zeta - I| = %.2e\n", G, err)
@assert err < 1e-10
for (n, M) in (("S_zeta", Sz), ("S_U", SU), ("S_V", SV), ("A", A))
    write(joinpath(OUT, "$n.bin"), M)
end
lat = SpeedyWeather.RingGrids.get_latd(sg.grid)
write(joinpath(OUT, "grid.json"), """{"G": $G, "N": $N, "nlat": $(length(lat)), "nlon": $(G ÷ length(lat)), "latd": $(collect(lat)),
 "storage": "column-major Julia arrays: S_* are (G, N), A is (N, G)"}""")
