# Regrids the global ETOPO 2022 relief (60 arc-second, downloaded and cached by NumericalEarth on
# first use, ~0.5 GB) onto a ~5 km Black Sea model grid over 27.0-42.0°E, 40.5-47.0°N, and writes
# it in the layout FjordSim's `simulation_grid` reads: `lon` and `lat` cell centres, `z_faces`,
# and `h(lon, lat)` as bottom height (negative below sea level, 0 on land).
#
#   julia --project=/home/eya/src/FjordSim.jl prepare_bathy.jl
#
# 6.5° of latitude over 145 rows gives Δy = 0.0448° (4.99 km); 15° of longitude over 240 columns
# gives Δλ = 0.0625° — 5.0 km at the basin's mid-latitude 43.75°N, 5.3 km on the southern edge and
# 4.7 km on the northern. Each model cell averages a ~4 x 3 block of ETOPO nodes. The model reads
# the grid size and box from this file, so a setup using it states the same `size`, `longitude`,
# `latitude` and `z_faces` in its `EvenGrid`.
#
# `major_basins = 1` keeps only the largest connected water body, which removes the Sea of Marmara
# (the ~1 km Bosphorus closes at this resolution) and any lakes. The Kerch Strait (~4 km) *does*
# survive the regridding, so the Sea of Azov is excluded explicitly: the strait cells are set to
# land and the then-disconnected Azov is dropped by a largest-water-body pass. The Bosphorus and
# Kerch exchanges have to enter the model as boundary or river fluxes instead.

using FjordSim: fjord_data_root
using Oceananigans: CPU, LatitudeLongitudeGrid
using Oceananigans.Architectures: on_architecture
using Oceananigans.Fields: interior
using NumericalEarth: regrid_bathymetry, ETOPO2022
using NCDatasets
using CairoMakie: Figure, Axis, heatmap!, Colorbar, save

const OUTPUT_FILE = "bathymetry_blacksea.nc"
const PLOT_FILE = "bathymetry_blacksea.png"

const LONGITUDE = (27.0, 42.0)
const LATITUDE = (40.5, 47.0)
const SIZE = (240, 145)

# 77 levels over the 2200 m the basin reaches (ETOPO's deepest point in it is 2212 m; deeper cells
# are capped at the bottom face): 200 m steps in the abyss, tightening to 5 m across 15-200 m,
# where the Black Sea's permanent oxycline and suboxic zone sit, and to 1-3 m at the surface.
const Z_FACES = vcat(
    -2200.0:200.0:-800.0,
    -750.0:50.0:-600.0,
    -575.0:25.0:-300.0,
    -290.0:10.0:-200.0,
    -195.0:5.0:-20.0,
    [-15.0, -10.0, -7.5, -5.0, -3.0, -2.0, -1.0, 0.0],
)

# The box closing the Kerch Strait: every wet cell inside it becomes land, disconnecting the Sea
# of Azov so the largest-water-body pass removes it. Wide enough to cut the strait at any
# regridded coastline; the cells it lands are the strait itself, which ~5 km cells cannot resolve.
const KERCH_LONGITUDE = (36.2, 36.8)
const KERCH_LATITUDE = (45.0, 45.7)

# The Bosphorus exchange with the Sea of Marmara enters the model at the strait's northern
# entrance, which the regridded coastline holds as land. The cell nearest the entrance is carved
# to this depth so the setups' Bosphorus exchange (cases/blacksea/blacksea.jl computes the same
# cell from these coordinates) has a wet column of the strait's sill depth to act on.
const BOSPHORUS_LONGITUDE = 29.09
const BOSPHORUS_LATITUDE = 41.24
const BOSPHORUS_DEPTH = 40.0

# Cells shallower than this become land: wind stress on a wet column of a few metres — the NW
# shelf's lagoon and estuary fringes — overheats it and limits the time step.
const MINIMUM_DEPTH = 5.0

"""
    largest_water_body(wet)

The mask of the largest 4-connected component of `wet`. After the Kerch Strait is closed the Sea
of Azov has no exchange with the model sea, and any wet cell left connected to the rest only
through the strait goes with it.
"""
function largest_water_body(wet)
    labels = zeros(Int, size(wet))
    sizes = Int[]
    stack = CartesianIndex{2}[]
    steps = (CartesianIndex(1, 0), CartesianIndex(-1, 0), CartesianIndex(0, 1), CartesianIndex(0, -1))

    for start in CartesianIndices(wet)
        (wet[start] && labels[start] == 0) || continue
        push!(sizes, 0)
        label = length(sizes)
        labels[start] = label
        push!(stack, start)
        while !isempty(stack)
            cell = pop!(stack)
            sizes[label] += 1
            for step in steps
                neighbour = cell + step
                checkbounds(Bool, wet, neighbour) || continue
                (wet[neighbour] && labels[neighbour] == 0) || continue
                labels[neighbour] = label
                push!(stack, neighbour)
            end
        end
    end

    isempty(sizes) && error("The regridded bathymetry has no water")
    return labels .== argmax(sizes)
end

function prepare_bathymetry_blacksea()
    directory = fjord_data_root("blacksea")
    mkpath(directory)

    grid = LatitudeLongitudeGrid(CPU();
        size = (SIZE[1], SIZE[2], length(Z_FACES) - 1),
        longitude = LONGITUDE,
        latitude = LATITUDE,
        z = Z_FACES,
        halo = (7, 7, 7),
    )

    @info "Regridding ETOPO 2022 onto the $(SIZE[1]) x $(SIZE[2]) Black Sea grid"
    bottom_height = regrid_bathymetry(grid;
        dataset = ETOPO2022(),
        minimum_depth = MINIMUM_DEPTH,
        interpolation_passes = 1,
        major_basins = 1,
    )

    height = Float64.(Array(interior(on_architecture(CPU(), bottom_height), :, :, 1)))
    height[height .>= 0] .= 0            # land elevation is not the model's business
    height .= max.(height, first(Z_FACES))

    longitude = [LONGITUDE[1] + (i - 1 // 2) * (LONGITUDE[2] - LONGITUDE[1]) / SIZE[1] for i in 1:SIZE[1]]
    latitude = [LATITUDE[1] + (j - 1 // 2) * (LATITUDE[2] - LATITUDE[1]) / SIZE[2] for j in 1:SIZE[2]]

    strait = [KERCH_LONGITUDE[1] <= λ <= KERCH_LONGITUDE[2] &&
              KERCH_LATITUDE[1] <= φ <= KERCH_LATITUDE[2]
              for λ in longitude, φ in latitude]
    closed = strait .& (height .< 0)
    height[closed] .= 0
    connected = largest_water_body(height .< 0)
    disconnected = (height .< 0) .& .!connected
    height[disconnected] .= 0

    bosphorus_i = argmin(abs.(longitude .- BOSPHORUS_LONGITUDE))
    bosphorus_j = argmin(abs.(latitude .- BOSPHORUS_LATITUDE))
    height[bosphorus_i, bosphorus_j] = -BOSPHORUS_DEPTH
    neighbours = ((bosphorus_i - 1, bosphorus_j), (bosphorus_i + 1, bosphorus_j),
                  (bosphorus_i, bosphorus_j - 1), (bosphorus_i, bosphorus_j + 1))
    any(height[i, j] < 0 for (i, j) in neighbours) ||
        error("The Bosphorus cell ($bosphorus_i, $bosphorus_j) touches no sea; move it to the coast")
    @info "Bosphorus cell ($bosphorus_i, $bosphorus_j) at " *
          "($(round(longitude[bosphorus_i]; digits = 3))°E, " *
          "$(round(latitude[bosphorus_j]; digits = 3))°N) carved to $(BOSPHORUS_DEPTH) m"

    wet = height .< 0
    @info "Black Sea bathymetry: $(SIZE[1]) x $(SIZE[2]) cells, $(count(wet)) wet; " *
          "deepest $(-minimum(height)) m (capped at $(-first(Z_FACES)) m); " *
          "$(count(closed)) cells closing the Kerch Strait and " *
          "$(count(disconnected)) cells of the disconnected Sea of Azov set to land"
    @info "Wet cells on the edges (open-edge candidates): " *
          "west $(count(wet[1, :])), east $(count(wet[end, :])), " *
          "south $(count(wet[:, 1])), north $(count(wet[:, end]))"

    output_path = joinpath(directory, OUTPUT_FILE)
    rm(output_path; force = true)
    NCDataset(output_path, "c") do output
        output.attrib["title"] = "Black Sea model bathymetry, ~5 km, Sea of Azov excluded"
        output.attrib["source"] = "ETOPO 2022 v1, 60 arc-second surface elevation"
        output.attrib["history"] =
            "NumericalEarth.regrid_bathymetry onto $(SIZE[1]) x $(SIZE[2]) cells over " *
            "$(LONGITUDE[1])-$(LONGITUDE[2])°E, $(LATITUDE[1])-$(LATITUDE[2])°N; " *
            "minimum_depth = $MINIMUM_DEPTH m, major_basins = 1; " *
            "Kerch Strait closed and the disconnected Sea of Azov set to land; " *
            "capped at $(first(Z_FACES)) m; land set to h = 0"
        defVar(output, "lon", longitude, ("lon",);
            attrib = ["units" => "degrees_east", "long_name" => "cell centre longitude"])
        defVar(output, "lat", latitude, ("lat",);
            attrib = ["units" => "degrees_north", "long_name" => "cell centre latitude"])
        defVar(output, "z_faces", Z_FACES, ("z_faces",);
            attrib = ["units" => "m", "positive" => "up", "long_name" => "vertical model grid faces"])
        defVar(output, "h", height, ("lon", "lat");
            attrib = ["units" => "m", "positive" => "up",
                      "long_name" => "bottom height, negative below sea level, 0 on land"])
    end

    figure = Figure(size = (1100, 650))
    axis = Axis(figure[1, 1]; xlabel = "Longitude (°E)", ylabel = "Latitude (°N)",
                title = "Black Sea bathymetry, $(SIZE[1]) x $(SIZE[2]) cells (~5 km, ETOPO 2022)",
                aspect = (LONGITUDE[2] - LONGITUDE[1]) * cosd(sum(LATITUDE) / 2) / (LATITUDE[2] - LATITUDE[1]))
    depth = ifelse.(wet, -height, NaN)
    plot = heatmap!(axis, longitude, latitude, depth; colormap = :deep, nan_color = :tan)
    Colorbar(figure[1, 2], plot; label = "Depth (m)")
    save(joinpath(directory, PLOT_FILE), figure)

    @info "Bathymetry written to $output_path, plot to $(joinpath(directory, PLOT_FILE))"
    return output_path
end

prepare_bathymetry_blacksea()
