
using Oceananigans
using NCDatasets
using NetCDF
using Printf
using Oceananigans.Units
using Oceananigans.Utils: maybe_int
using CairoMakie
using CairoMakie: heatmap!, contour!, lines!
using Statistics

# Put the helper code in a separate file:
include("plot_nc_stuff.jl")
using .plot_nc_stuff
import .plot_nc_stuff: prettydays, replace_zeros_with_NaN!, raw_slice, mark_water_zeros!,
       tracer_colorrange, LAND_COLOR, ZERO_COLOR, get_interior,
       plot_ztime, plot_ztime_Ci, plot_param_transect, plot_bottom_depth_map!,
       compute_pressure_from_depth,
         compute_oxygen_saturation_fields, compute_bottom_index_from_tracer,
       vert_transect_slice, make_bottom_depth_and_transect_figure,
       plot_tracer_subplot_map!, bottom_slices_at_day, bottom_slice_at_day, oxygen_saturation,
       record_horizontal_tracer, record_bottom_tracer, 
       get_365_days_indices, plot_six_animations_365_days,
       prepare_six_animations

# ===================== MAIN CODE STARTS HERE =====================
base_dir = dirname(@__DIR__)
folder = joinpath(homedir(), "FjordSim_results", "inneroslofjorden_oxydep")
snapshot_files = filter(readdir(folder)) do name
    (startswith(name, "snapshot_ocean") || startswith(name, "snapshots_ocean")) &&
        endswith(name, ".nc") &&
        isfile(joinpath(folder, name))
end
isempty(snapshot_files) && error("No snapshot_ocean*.nc files found in $folder")
filename = joinpath(folder, argmax(name -> stat(joinpath(folder, name)).mtime, snapshot_files))
#folder = joinpath(base_dir, "data", "output", "inner_oslofjord_fine")
#filename = joinpath(folder, "snapshots_ocean_fine")

# ===================== PLOTTING CONFIGURATION =====================
# Map plotting parameters for each tracer (also used for bottom maps and animations)
const PLOT = Dict(
    :T       => (label="T [°C]",      colorrange=(-1, 20),    colormap=Reverse(:RdYlBu),            whiteline=0.0),
    :S       => (label="S [psu]",     colorrange=(0, 35),   colormap=:viridis,                    whiteline=0.0),
    :e       => (label="e [m²/s²]",   colorrange=nothing,    colormap=Reverse(:CMRmap),            whiteline=1.0),
    :O2      => (label="O₂ [μM]",     colorrange=(0, 350),   colormap=:turbo,                      whiteline=67.0),
    :O2sat   => (label="O₂ [%]",      colorrange=(0, 150),   colormap=:gist_stern,                 whiteline=100.0),
    :P       => (label="PHY [μM N]",  colorrange=(0, 5),     colormap=Reverse(:cubehelix),         whiteline=0.0),
    :HET     => (label="HET [μM N]",  colorrange=(0, 1),     colormap=Reverse(:afmhot),            whiteline=0.0),
    :NUT     => (label="NUT [μM N]",  colorrange=(0, 40),    colormap=Reverse(:cherry),            whiteline=0.0),
    :DOM     => (label="DOM [μM N]",  colorrange=(0, 15),    colormap=Reverse(:CMRmap),            whiteline=0.0),
    :POM     => (label="POM [μM N]",  colorrange=(0, 5),     colormap=Reverse(:greenbrownterrain), whiteline=0.0),
    :u       => (label="u [m/s]",     colorrange=(-0.2, 0.2),colormap=Reverse(:seismic),           whiteline=0.0),
    :v       => (label="v [m/s]",     colorrange=(-0.2, 0.2),colormap=Reverse(:seismic),           whiteline=0.0),
    :Vel     => (label="Velocities [m/s]", colorrange=(0, 0.25), colormap=Reverse(:magma),         whiteline=0.0),
    :Ci_free => (label="Ci_free [ng/l]",  colorrange=(0, 1500.0), colormap=Reverse(:cubehelix),     whiteline=0.0),
    :Ci_DOM  => (label="Ci_DOM [ng/l]",   colorrange=(0, 150.0),  colormap=Reverse(:cubehelix),     whiteline=0.0),
    :Ci_part => (label="Ci_part [ng/l]",  colorrange=(0, 0.2),    colormap=Reverse(:cubehelix),     whiteline=0.0),
    :Ci_PHY  => (label="Ci_PHY [ng/l]",   colorrange=(0, 0.2),  colormap=Reverse(:cubehelix),     whiteline=0.0),
    :Ci_HET  => (label="Ci_HET [ng/l]",   colorrange=(0, 0.2),   colormap=Reverse(:cubehelix),     whiteline=0.0),
    :Ci_POM  => (label="Ci_POM [ng/l]",   colorrange=(0, 0.2),   colormap=Reverse(:cubehelix),     whiteline=0.0),
    :Ci_float => (label="Ci_diss [ng/l]", colorrange=(0, 1500.0), colormap=Reverse(:cubehelix),     whiteline=0.0),
    :Ci_tot => (label="Ci_tot [ng/l]",  colorrange=(0, 1500.0), colormap=Reverse(:cubehelix),     whiteline=0.0),
)

# Transect-specific overrides (different labels/colormaps/whitelines from maps)
"""
const TRANSECT = Dict(
    :O2  => (label="O₂ [μM]",   colorrange=(0, 350), colormap=:turbo,   whiteline=20.0), #67 
    :NUT => (label="NUT [μM]",  colorrange=(0, 50),  colormap=:viridis, whiteline=10.0),
    :e   => (label="e [m²/s²]", colorrange=nothing,  colormap=:viridis, whiteline=1.0),
    :S   => (label="S [psu]",   colorrange=(10, 25), colormap=:viridis, whiteline=15.0),
    :P   => (label="P [μM]",    colorrange=(0, 5),   colormap=:viridis, whiteline=5.0),
    :POM => (label="POM [μM]",  colorrange=(0, 3),   colormap=:viridis, whiteline=1.0),
    :DOM => (label="DOM [μM]",  colorrange=(0, 10),   colormap=:viridis, whiteline=3.0),
    :Ci_free => (label="Ci_free [μM]", colorrange=(0, 2),    colormap=:turbo, whiteline=0.01),
    :Ci_DOM  => (label="Ci_DOM [μM]",  colorrange=(0, 0.1), colormap=:turbo, whiteline=0.01),
    :Ci_float => (label="Ci_float [μM]", colorrange=(0, 2),    colormap=:turbo, whiteline=0.01),
    :Ci_PHY  => (label="Ci_PHY [μM]",  colorrange=(0, 0.01), colormap=:turbo, whiteline=0.01),
    :Ci_HET  => (label="Ci_HET [μM]",  colorrange=(0, 0.01), colormap=:turbo, whiteline=0.01),
    :Ci_POM  => (label="Ci_POM [μM]",  colorrange=(0, 0.1), colormap=:turbo, whiteline=0.01),
    :Ci_part => (label="Ci_part [μM]", colorrange=(0, 0.01), colormap=:turbo, whiteline=0.01),
)
"""
ds       = NCDataset("$filename", "r")


###################################################
# flags to control which plots to make:
BGC_             = true     # to include BGC fields and related plots
Ci_              = true     # to include Ci fields and related plots
maps_animations_ = true     # to prepare individual tracer animations 
six_animations_  = false    # to prepare 6-maps-tracer animations 
# general settings for plots:
plot_dates     = [25, 70, 115, 160, 205, 250, 295, 350] # for maps and transects 
#plot_dates     = [40, 100, 160, 220, 280, 340] # for maps and transects 
animation_speed = 10.0  # model days per second of animation
#plot_dates     = [36, 72, 108, 144, 180, 226, 262, 298, 334]

###################################################
# ----- Explore the contents of the NetCDF file ---

println("1D Variables in $filename:")
for (varname, var) in ds
    if ndims(var) == 1
        println("$varname, Dimensions: ", dimnames(var), ", Sizes: ", size(var))
    end
end

println("2D Variables in $filename:")
for (varname, var) in ds
    if ndims(var) == 2
        println("$varname, Dimensions: ", dimnames(var), ", Sizes: ", size(var))
    end
end

println("3D Variables in $filename:")
for (varname, var) in ds
    if ndims(var) == 3
        println("$varname, Dimensions: ", dimnames(var), ", Sizes: ", size(var))
    end
end

println("4D Variables in $filename:")
for (varname, var) in ds
    if ndims(var) == 4
        println("$varname, Dimensions: ", dimnames(var), ", Sizes: ", size(var))
    end
end

println("Groups in file:")
for (name, grp) in ds.group
    println(" - ", name)
end

Nx = size(ds["λ_caa"], 1)
Ny = size(ds["φ_aca"], 1)
Nz = size(ds["z_aac"], 1)
println("Grid dimensions: Nx=$Nx, ", typeof(Nx), ", Ny=$Ny, ", typeof(Ny), ", Nz=$Nz, ", typeof(Nz))

# ------------------ Extract fields from NetCDF ------------------

times = ds["time"][:]
depth = ds["z_aac"][:]
println("Time stats (in seconds) — min: ", minimum(times), ", max: ", maximum(times))

T   = ds["T"][:, :, :, :]
println("T stats — min: ", minimum(T), ", max: ", maximum(T))

S   = ds["S"][:, :, :, :]
println("S stats — min: ", minimum(S), ", max: ", maximum(S))

e = ds["e"][:, :, :, :]
println("e stats — min: ", minimum(e), ", max: ", maximum(e))

u = ds["u"][:, :, :, :]
println("u stats — min: ", minimum(u), ", max: ", maximum(u))

v = ds["v"][:, :, :, :]
println("v stats — min: ", minimum(v), ", max: ", maximum(v))

if BGC_
    P   = ds["P"][:, :, :, :]
    println("P stats — min: ", minimum(P), ", max: ", maximum(P))

    HET = ds["HET"][:, :, :, :]
    println("HET stats — min: ", minimum(HET), ", max: ", maximum(HET))

    NUT = ds["NUT"][:, :, :, :]
    println("NUT stats — min: ", minimum(NUT), ", max: ", maximum(NUT))

    POM = ds["POM"][:, :, :, :]
    println("POM stats — min: ", minimum(POM), ", max: ", maximum(POM))

    DOM = ds["DOM"][:, :, :, :]
    println("DOM stats — min: ", minimum(DOM), ", max: ", maximum(DOM))

    O₂  = ds["O₂"][:, :, :, :]
    println("O₂ stats — min: ", minimum(O₂), ", max: ", maximum(O₂))
end

if Ci_
    Ci_free = ds["Ci_free"][:, :, :, :]
    println("Ci_free stats — min: ", minimum(Ci_free), ", max: ", maximum(Ci_free))

    Ci_DOM  = ds["Ci_DOM"][:, :, :, :]
    println("Ci_DOM stats — min: ", minimum(Ci_DOM), ", max: ", maximum(Ci_DOM))

    Ci_PHY  = ds["Ci_PHY"][:, :, :, :]
    println("Ci_PHY stats — min: ", minimum(Ci_PHY), ", max: ", maximum(Ci_PHY))

    Ci_HET  = ds["Ci_HET"][:, :, :, :]
    println("Ci_HET stats — min: ", minimum(Ci_HET), ", max: ", maximum(Ci_HET))

    Ci_POM  = ds["Ci_POM"][:, :, :, :]
    println("Ci_POM stats — min: ", minimum(Ci_POM), ", max: ", maximum(Ci_POM))
end

@info "all arrays extracted from NetCDF file. Starting to make plots ..."

##########################################
# ------------------ Coordinates for plotting ------------------
# Drammenfjord: lon 10.23–10.45, lat 59.585–59.755
#oslo_fjord_lon_min = 10.23
#oslo_fjord_lon_max = 10.45
#oslo_fjord_lat_min = 59.585
#oslo_fjord_lat_max = 59.755

# Inner Oslofjord: lon 10.46, 10.79, lat 59.64, 59.92
oslo_fjord_lon_min = 10.46
oslo_fjord_lon_max = 10.79
oslo_fjord_lat_min = 59.64
oslo_fjord_lat_max = 59.92

# Use actual data dimensions (may differ from grid coordinate variables due to staggering)
data_Nx = size(T, 1)
data_Ny = size(T, 2)
real_lon = range(oslo_fjord_lon_min, oslo_fjord_lon_max, length=data_Nx)
real_lat = range(oslo_fjord_lat_min, oslo_fjord_lat_max, length=data_Ny)

##########################################
# -----------Compute additional variables ------------------
# oxygen saturation and bottom depth from water salinity
if BGC_
    Pressure = compute_pressure_from_depth(T, depth, Nz)
    O₂_sat_val, O₂_sat = compute_oxygen_saturation_fields(T, S, Pressure, O₂)
    println("O₂_sat_val stats — min: ", minimum(O₂_sat_val), ", max: ", maximum(O₂_sat_val))
    println("O₂_sat % stats — min: ", minimum(O₂_sat), ", max: ", maximum(O₂_sat))

    bottom_z = compute_bottom_index_from_tracer(S, Nz)

    # Build 3D water mask from bottom_z: water cells are k >= bottom_z[i,j]
    water_mask = falses(data_Nx, data_Ny, Nz)
    for i in 1:data_Nx, j in 1:data_Ny
        bz = bottom_z[i, j]
        # Salinity identifies water even where dissolved oxygen is zero.
        if S[i, j, bz, 1] != 0
            water_mask[i, j, bz:Nz] .= true
        end
    end
    n_water = sum(water_mask)
    println("Water mask: $n_water water cells out of $(data_Nx * data_Ny * Nz) total")
end

# Region-specific transect (Inner Oslofjord). For each column `j`, pick the
# horizontal point `i` whose water is deepest within the given `i` range and
# record it. With the `bottom_z` convention (smaller index = deeper seabed, `Nz`
# = land/no water), the deepest point is the minimum `bottom_z` over the range,
# so `max_depth_index` is that maximum-depth bottom index. Columns that are all
# land are skipped.
function deepest_transect_point!(transect, bottom_z, j, i_range, Nz)
    max_depth_index, idx = findmin(@view bottom_z[i_range, j])
    max_depth_index == Nz && return
    push!(transect, (length(transect) + 1, i_range[idx], j, max_depth_index))
    return
end

function compute_transect(bottom_z, Nz)
    transect = Vector{Tuple{Int,Int,Int,Int}}()

    lier    = 0
    drammen = 0
    oslo    = 1

    if drammen == 1
        println("Computing transect for Drammen fjord...")
        for j in 1:66
            deepest_transect_point!(transect, bottom_z, j, 1:17, Nz)
        end
    end

    if lier == 1
        println("Computing transect for Lier bay fjord...")
        for j in 1:14
            deepest_transect_point!(transect, bottom_z, j, 1:11, Nz)
        end
    end

    if oslo == 1
        println("Computing transect for Oslo fjord...")
        #from S to N
        for j in 1:25
            deepest_transect_point!(transect, bottom_z, j, 26:38, Nz)
        end
        for j in 25:28
            deepest_transect_point!(transect, bottom_z, j, 26:28, Nz)
        end
        for j in 28:40
            deepest_transect_point!(transect, bottom_z, j, 21:28, Nz)
        end
        for j in 40:52
            deepest_transect_point!(transect, bottom_z, j, 15:22, Nz)
        end
        for j in 52:56
            deepest_transect_point!(transect, bottom_z, j, 16:29, Nz)
        end
        for j in 56:100
            deepest_transect_point!(transect, bottom_z, j, 19:38, Nz)
        end
    #"for j in 36:100
    #        deepest_transect_point!(transect, bottom_z, j, 1:38, Nz)
    #    end
        #from N to S
        for j in 100:-1:40
            deepest_transect_point!(transect, bottom_z, j, 38:50, Nz)
        end
    end

    println("✅ Total transect points found: ", length(transect))
    return transect
end

# compute coordinated of the transect line (i, j) points along the 
# deepest bottom, for each column in the horizontal plane
transect = compute_transect(bottom_z, Nz)
i_vals   = [t[2] for t in transect]
j_vals   = [t[3] for t in transect]

# Land / absence-of-data masks derived from the water mask. `true` marks a dry
# cell, drawn grey; wet cells keep their value, and genuine zeros among them are
# shown in the zero colour by the plotting helpers.
horizontal_landmask(depth_index) = .!Array(view(water_mask, :, :, depth_index))
bottom_landmask = .!dropdims(any(water_mask, dims=3), dims=3)
transect_landmask = [!water_mask[i, j, k] for (_, i, j, _) in transect, k in 1:Nz]

function transect_distances(transect)
    dist = zeros(Float64, length(transect))
    for n in 2:length(transect)
        (_, i1, j1, _) = transect[n-1]
        (_, i2, j2, _) = transect[n]
        dist[n] = dist[n-1] + hypot(i2 - i1, j2 - j1) * 0.2
    end
    return dist
end

velocity_magnitude(u_data, v_data) = sqrt.(u_data .^ 2 .+ v_data .^ 2)

function center_velocity_slices(u_slice, v_slice, nx, ny)
    u_center = Array{Float64}(undef, nx, ny)
    v_center = Array{Float64}(undef, nx, ny)

    for i in 1:nx, j in 1:ny
        u_center[i, j] = if size(u_slice, 1) == nx + 1
            0.5 * (u_slice[i, j] + u_slice[i + 1, j])
        else
            u_slice[i, j]
        end
        v_center[i, j] = if size(v_slice, 2) == ny + 1
            0.5 * (v_slice[i, j] + v_slice[i, j + 1])
        else
            v_slice[i, j]
        end
    end

    return u_center, v_center
end

function velocity_slice(u_data, v_data, depth_index, day_index)
    u_slice = replace_zeros_with_NaN!(u_data, depth_index, day_index)
    v_slice = replace_zeros_with_NaN!(v_data, depth_index, day_index)
    nx = min(size(u_slice, 1), size(v_slice, 1))
    ny = min(size(u_slice, 2), size(v_slice, 2))
    u_center, v_center = center_velocity_slices(u_slice, v_slice, nx, ny)
    return velocity_magnitude(u_center, v_center), u_center, v_center
end

function bottom_velocity_slices_at_day(u_data, v_data, bottom_z, day_index)
    nx, ny = size(bottom_z)
    u_slice = Array{Float64}(undef, nx, ny)
    v_slice = Array{Float64}(undef, nx, ny)

    for i in 1:nx, j in 1:ny
        k = bottom_z[i, j]
        u_slice[i, j] = if size(u_data, 1) == nx + 1
            0.5 * (Float64(u_data[i, j, k, day_index]) + Float64(u_data[i + 1, j, k, day_index]))
        else
            Float64(u_data[i, j, k, day_index])
        end
        v_slice[i, j] = if size(v_data, 2) == ny + 1
            0.5 * (Float64(v_data[i, j, k, day_index]) + Float64(v_data[i, j + 1, k, day_index]))
        else
            Float64(v_data[i, j, k, day_index])
        end
    end

    @. u_slice = ifelse(u_slice == 0, NaN, u_slice)
    @. v_slice = ifelse(v_slice == 0, NaN, v_slice)
    return velocity_magnitude(u_slice, v_slice), u_slice, v_slice
end

function velocity_transect_slice(u_data, v_data, transect, t, Nz)
    nmax = length(transect)
    u_slice = Array{Float64}(undef, nmax, Nz)
    v_slice = Array{Float64}(undef, nmax, Nz)

    for (n, (_, i, j, _)) in enumerate(transect)
        for k in 1:Nz
            u_slice[n, k] = if size(u_data, 1) > i
                0.5 * (Float64(u_data[i, j, k, t]) + Float64(u_data[i + 1, j, k, t]))
            else
                Float64(u_data[i, j, k, t])
            end
            v_slice[n, k] = if size(v_data, 2) > j
                0.5 * (Float64(v_data[i, j, k, t]) + Float64(v_data[i, j + 1, k, t]))
            else
                Float64(v_data[i, j, k, t])
            end
        end
    end

    return velocity_magnitude(u_slice, v_slice)
end

function plot_velocity_subplot_map!(fig, pos, speed, u_slice, v_slice, title_str, longitudes, latitudes;
                                    colorrange=(0, 0.25), colormap=:magma, arrow_stride=6)
    ni, nj = size(speed)
    if length(longitudes) != ni
        longitudes = range(first(longitudes), last(longitudes), length=ni)
    end
    if length(latitudes) != nj
        latitudes = range(first(latitudes), last(latitudes), length=nj)
    end

    ax = Axis(fig[pos...]; title=title_str,
              width=180, height=300,
              xlabel="Longitude (°E)", ylabel="Latitude (°N)")

    hm = heatmap!(ax, longitudes, latitudes, speed;
                  colorrange=colorrange, colormap=colormap, nan_color=LAND_COLOR)

    i_inds = 1:arrow_stride:ni
    j_inds = 1:arrow_stride:nj
    xs = Float64[]
    ys = Float64[]
    us = Float64[]
    vs = Float64[]
    for i in i_inds, j in j_inds
        if isfinite(speed[i, j]) && isfinite(u_slice[i, j]) && isfinite(v_slice[i, j])
            push!(xs, longitudes[i])
            push!(ys, latitudes[j])
            push!(us, u_slice[i, j])
            push!(vs, v_slice[i, j])
        end
    end
    arrows2d!(ax, xs, ys, us, vs;
              lengthscale=0.08, color=:white,
              shaftwidth=1.2, tipwidth=7, tiplength=9)
    Colorbar(fig[pos[1], pos[2]+1], hm, vertical=true)
end

function plot_transect_panel!(fig, pos, data, spec, depth, dist; landmask=nothing)
    axis = Axis(fig[pos...];
                title = spec.label,
                xlabel = pos[1] == 2 ? "Distance along transect (km)" : "",
                ylabel = pos[2] == 1 ? "Depth (m)" : "")

    data_plot = Float64.(data)
    if landmask !== nothing && size(landmask) == size(data_plot)
        data_plot[landmask] .= NaN
    end
    land_mask = isnan.(data_plot)
    finite_data = data_plot[.!land_mask]
    if isempty(finite_data)
        data_plot .= 0.0
        heatmap!(axis, dist, depth, data_plot;
                 colorrange = (0.0, 1.0), colormap = [LAND_COLOR], interpolate = false)
        return nothing
    end

    colorrange = tracer_colorrange(data_plot, spec.colorrange)
    mark_water_zeros!(data_plot, colorrange[1])
    hm = heatmap!(axis, dist, depth, data_plot;
                  colorrange = colorrange,
                  colormap = spec.colormap,
                  interpolate = false,
                  nan_color = LAND_COLOR,
                  lowclip = ZERO_COLOR)

    if spec.whiteline != 0.0
        contour_data = Float64.(data)
        contour_data[land_mask] .= spec.whiteline + 1000.0
        contour!(axis, dist, depth, contour_data;
                 levels = [spec.whiteline], color = :white,
                 linewidth = 2, linestyle = :dot)
    end

    Colorbar(fig[pos[1], pos[2] + 1], hm, label = spec.label, width = 14)
    return nothing
end

function plot_transect_sheet(folder, day, depth, transect, slices; landmask=nothing)
    dist = transect_distances(transect)
    fig = Figure(size = (2400, 900), fontsize = 18)
    Label(fig[0, 1:10], "Transects for day $day", fontsize = 26)

    upper = [(:T, slices.T), (:S, slices.S), (:Vel, slices.Vel), (:e, slices.e), (:O2, slices.O₂)]
    lower = [(:P, slices.P), (:HET, slices.HET), (:POM, slices.POM), (:DOM, slices.DOM), (:NUT, slices.NUT)]

    for (column, (name, data)) in enumerate(upper)
        plot_transect_panel!(fig, (1, 2column - 1), data, PLOT[name], depth, dist; landmask=landmask)
    end
    for (column, (name, data)) in enumerate(lower)
        plot_transect_panel!(fig, (2, 2column - 1), data, PLOT[name], depth, dist; landmask=landmask)
    end

    filename = joinpath(folder, "transects_bgc_day_$(day).png")
    save(filename, fig, px_per_unit = 2)
    @info "Saved: transects_bgc_day_$(day).png"
    return fig
end

##########################################
# Bottom depth map
fig_depth_map0 = Figure(size=(1200, 1000))
plot_bottom_depth_map!(fig_depth_map0, (1, 1), bottom_z, depth;
                       title_str="Bottom depth (m)", use_abs=true,
                       colormap=Reverse(:oslo25), whiteline=0.0)
save(joinpath(folder, "Bottom_depth_map.png"), fig_depth_map0)
println("Saved: Bottom_depth_map.png")

##########################################
# -- Bottom map with transect line -------
make_bottom_depth_and_transect_figure(folder, bottom_z, depth, real_lon, real_lat, i_vals, j_vals)

##########################################
# - Vertical-time plots of BGC variables -
# Drammensfjord: 16, 22,; 10, 44 
# Inner Oslofjord 20, 39, 9, 36,: 
# Inner Oslofjord  ans 20, 39, 9, 36,: 
plot_ztime(NUT, O₂, O₂_sat, P, HET, T, DOM, POM, S, 23, 62, times, depth, folder)
plot_ztime(NUT, O₂, O₂_sat, P, HET, T, DOM, POM, S, 50, 67, times, depth, folder)
plot_ztime(NUT, O₂, O₂_sat, P, HET, T, DOM, POM, S, 32, 5, times, depth, folder)

if Ci_
    plot_ztime_Ci(Ci_free, Ci_DOM, Ci_PHY, Ci_HET, Ci_POM, 23, 62, times, depth, folder; plot_config=PLOT)
    plot_ztime_Ci(Ci_free, Ci_DOM, Ci_PHY, Ci_HET, Ci_POM, 50, 67, times, depth, folder; plot_config=PLOT)
    plot_ztime_Ci(Ci_free, Ci_DOM, Ci_PHY, Ci_HET, Ci_POM, 32, 5, times, depth, folder; plot_config=PLOT)
end

##########################################
# AVERAGED VALUES OVER THE VOLUME
#    days = ds["times"][:] ./ 4.0   # seconds → days
   nt = length(times)
   dt_days = 6 / 24     # 0.25  
   times_days = (0:nt-1) .* dt_days
#    day_index = plot_day * round(Int, length(times) / 365)   

    # Allocate arrays
    Int_S   = zeros(nt)
    Int_T   = zeros(nt)
    Int_e   = zeros(nt)
    if BGC_    
        Int_NUT = zeros(nt)
        Int_P   = zeros(nt)
        Int_HET = zeros(nt)
        Int_POM = zeros(nt)
        Int_DOM = zeros(nt)
        Int_O2  = zeros(nt)
    end
    if Ci_
        Int_Ci_free = zeros(nt)
        Int_Ci_PHY  = zeros(nt)
        Int_Ci_HET = zeros(nt)
        Int_Ci_POM = zeros(nt)
        Int_Ci_DOM = zeros(nt)
    end
    # Helper function: NaN-safe mean
    nanmean(A) = mean(filter(!isnan, vec(A)))
    # Average only over water cells identified by bottom_z
    for t in 1:nt
        Int_S[t]  = mean(ds["S"][:, :, :, t][water_mask])
        Int_T[t]  = mean(ds["T"][:, :, :, t][water_mask])
        Int_e[t]  = mean(ds["e"][:, :, :, t][water_mask])
        if BGC_
            Int_NUT[t] = mean(ds["NUT"][:, :, :, t][water_mask])
            Int_P[t]   = mean(ds["P"][:, :, :, t][water_mask])
            Int_HET[t] = mean(ds["HET"][:, :, :, t][water_mask])
            Int_POM[t] = mean(ds["POM"][:, :, :, t][water_mask])
            Int_DOM[t] = mean(ds["DOM"][:, :, :, t][water_mask])
            Int_O2[t]  = mean(ds["O₂"][:, :, :, t][water_mask])
        end
        if Ci_
            Int_Ci_free[t] = mean(ds["Ci_free"][:, :, :, t][water_mask])
            Int_Ci_PHY[t]  = mean(ds["Ci_PHY"][:, :, :, t][water_mask])
            Int_Ci_HET[t] = mean(ds["Ci_HET"][:, :, :, t][water_mask])
            Int_Ci_POM[t] = mean(ds["Ci_POM"][:, :, :, t][water_mask])
            Int_Ci_DOM[t] = mean(ds["Ci_DOM"][:, :, :, t][water_mask])
        end
    end

# ---------------- Monthly & annual averaged table ----------------
# Assign each timestep to a month (1–12) assuming 365-day year starting Jan 1
month_days = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]  # days per month
month_cumdays = cumsum(month_days)  # cumulative end-of-month day

function day_to_month(d)
    d_mod = mod(d, 365)  # wrap for multi-year
    for m in 1:12
        if d_mod < month_cumdays[m]
            return m
        end
    end
    return 12
end

# Map each timestep to its month
timestep_month = [day_to_month(times_days[t]) for t in 1:nt]

# Collect all variable names and their arrays
avg_vars = Pair{String, Vector{Float64}}[]
push!(avg_vars, "T" => Int_T)
push!(avg_vars, "S" => Int_S)
push!(avg_vars, "e*1e6" => Int_e .* 1e6)
if BGC_
    push!(avg_vars, "NUT" => Int_NUT)
    push!(avg_vars, "P"   => Int_P)
    push!(avg_vars, "HET" => Int_HET)
    push!(avg_vars, "POM" => Int_POM)
    push!(avg_vars, "DOM" => Int_DOM)
    push!(avg_vars, "O2"  => Int_O2)
end
if Ci_
    push!(avg_vars, "Ci_free" => Int_Ci_free)
    push!(avg_vars, "Ci_PHY"  => Int_Ci_PHY)
    push!(avg_vars, "Ci_HET"  => Int_Ci_HET)
    push!(avg_vars, "Ci_POM"  => Int_Ci_POM)
    push!(avg_vars, "Ci_DOM"  => Int_Ci_DOM)
    push!(avg_vars, "Ci_tot"  => Int_Ci_free .+ Int_Ci_PHY .+ Int_Ci_HET .+ Int_Ci_POM .+ Int_Ci_DOM)
end

# Compute monthly and annual means
month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# Print header
global header = @sprintf("%-10s", "Variable") * join([@sprintf("%10s", mn) for mn in month_names]) * @sprintf("%10s", "Annual")
println("\n", "="^length(header))
println("Volume-averaged monthly and annual means")
println("="^length(header))
println(header)
println("-"^length(header))

for (varname, vardata) in avg_vars
    row = @sprintf("%-10s", varname)
    for m in 1:12
        idx = findall(timestep_month .== m)
        if isempty(idx)
            row *= @sprintf("%10s", "N/A")
        else
            row *= @sprintf("%10.5f", mean(vardata[idx]))
        end
    end
    row *= @sprintf("%10.5f", mean(vardata))
    println(row)
end
println("="^length(header))

# Also save the table to a text file
table_file = joinpath(folder, "monthly_annual_averages.txt")
open(table_file, "w") do io
    println(io, "Volume-averaged monthly and annual means")
    println(io, "="^length(header))
    println(io, header)
    println(io, "-"^length(header))
    for (varname, vardata) in avg_vars
        row = @sprintf("%-10s", varname)
        for m in 1:12
            idx = findall(timestep_month .== m)
            if isempty(idx)
                row *= @sprintf("%10s", "N/A")
            else
                row *= @sprintf("%10.5f", mean(vardata[idx]))
            end
        end
        row *= @sprintf("%10.5f", mean(vardata))
        println(io, row)
    end
    println(io, "="^length(header))
end
println("Monthly/annual averages table saved to: ", table_file)

# ---------------- Plot averaged values over time ---------------- 
fig = Figure(size = (800, 800))

ax1 = Axis(fig[1, 1], xlabel = "Time (days)", ylabel = "T")    
ax2 = Axis(fig[1, 2], xlabel = "Time (days)", ylabel = "S")
ax3 = Axis(fig[1, 3], xlabel = "Time (days)", ylabel = "e")
lines!(ax1, times_days, Int_T, linewidth = 2, color = :cyan)
lines!(ax2, times_days, Int_S, linewidth = 2, color = :magenta)
lines!(ax3, times_days, Int_e, linewidth = 2, color = :blue)

if BGC_
    ax4 = Axis(fig[2, 1], xlabel = "Time (days)", ylabel = "P")    
    ax5 = Axis(fig[2, 2], xlabel = "Time (days)", ylabel = "HET")
    ax6 = Axis(fig[2, 3], xlabel = "Time (days)", ylabel = "POM")
    ax7 = Axis(fig[3, 1], xlabel = "Time (days)", ylabel = "DOM")
    ax8 = Axis(fig[3, 2], xlabel = "Time (days)", ylabel = "NUT")
    ax9 = Axis(fig[3, 3], xlabel = "Time (days)", ylabel = "N-total")
lines!(ax4, times_days, Int_P,   linewidth = 2, color = :green)
lines!(ax5, times_days, Int_HET, linewidth = 2, color = :orange)
lines!(ax6, times_days, Int_POM, linewidth = 2, color = :blue)
lines!(ax7, times_days, Int_DOM, linewidth = 2, color = :purple)
lines!(ax8, times_days, Int_NUT, linewidth = 2, color = :red)
lines!(ax9, times_days, Int_NUT .+ Int_P .+ Int_HET .+ Int_POM .+ Int_DOM,  linewidth = 2, color = :black)
lines!(ax9, times_days, Int_NUT, linewidth = 2, color = :red)
lines!(ax9, times_days, Int_NUT .+ Int_P,  linewidth = 2, color = :green)
lines!(ax9, times_days, Int_NUT .+ Int_P .+ Int_HET,  linewidth = 2, color = :orange)
lines!(ax9, times_days, Int_NUT .+ Int_P .+ Int_HET .+ Int_POM,  linewidth = 2, color = :blue)
end

    CairoMakie.ylims!(ax1, nothing, nothing)
    CairoMakie.ylims!(ax2, nothing, nothing)
    CairoMakie.ylims!(ax3, 0, nothing)
if BGC_    
    CairoMakie.ylims!(ax4, 0, nothing)
    CairoMakie.ylims!(ax5, 0, nothing)
    CairoMakie.ylims!(ax6, 0, nothing)
    CairoMakie.ylims!(ax7, 0, nothing)
    CairoMakie.ylims!(ax8, 0, nothing)
    CairoMakie.ylims!(ax9, 0, nothing)
end
filename1 = joinpath(folder, "vol_averaged_timeseries.png")
save(filename1, fig)
println("averaged values figure saved to: ", filename1)
# ---
if Ci_
fig11 = Figure(size = (800, 800))

ax11 = Axis(fig11[1, 1], xlabel = "Time (days)", ylabel = "Ci_tot")    
ax12 = Axis(fig11[1, 2], xlabel = "Time (days)", ylabel = "Ci_float")
ax13 = Axis(fig11[1, 3], xlabel = "Time (days)", ylabel = "Ci_part")
lines!(ax11, times_days, Int_Ci_free .+ Int_Ci_PHY .+ Int_Ci_HET .+ Int_Ci_POM .+ Int_Ci_DOM, linewidth = 2, color = :cyan)
lines!(ax12, times_days, Int_Ci_free .+ Int_Ci_DOM, linewidth = 2, color = :magenta)
lines!(ax13, times_days, Int_Ci_PHY .+ Int_Ci_HET .+ Int_Ci_POM, linewidth = 2, color = :blue)

    ax14 = Axis(fig11[2, 1], xlabel = "Time (days)", ylabel = "Ci_PHY")    
    ax15 = Axis(fig11[2, 2], xlabel = "Time (days)", ylabel = "Ci_HET")
    ax16 = Axis(fig11[2, 3], xlabel = "Time (days)", ylabel = "Ci_POM")
    ax17 = Axis(fig11[3, 1], xlabel = "Time (days)", ylabel = "Ci_DOM")
    ax18 = Axis(fig11[3, 2], xlabel = "Time (days)", ylabel = "Ci_free")
    ax19 = Axis(fig11[3, 3], xlabel = "Time (days)", ylabel = "Ci_tot")
lines!(ax14, times_days, Int_Ci_PHY,   linewidth = 2, color = :green)
lines!(ax15, times_days, Int_Ci_HET, linewidth = 2, color = :orange)
lines!(ax16, times_days, Int_Ci_POM, linewidth = 2, color = :blue)
lines!(ax17, times_days, Int_Ci_DOM, linewidth = 2, color = :purple)
lines!(ax18, times_days, Int_Ci_free, linewidth = 2, color = :red)
lines!(ax19, times_days, Int_Ci_free .+ Int_Ci_PHY .+ Int_Ci_HET .+ Int_Ci_POM .+ Int_Ci_DOM,  linewidth = 2, color = :black)
lines!(ax19, times_days, Int_Ci_free, linewidth = 2, color = :red)
lines!(ax19, times_days, Int_Ci_free .+ Int_Ci_PHY,  linewidth = 2, color = :green)
lines!(ax19, times_days, Int_Ci_free .+ Int_Ci_PHY .+ Int_Ci_HET,  linewidth = 2, color = :orange)
lines!(ax19, times_days, Int_Ci_free .+ Int_Ci_PHY .+ Int_Ci_HET .+ Int_Ci_POM,  linewidth = 2, color = :blue)
lines!(ax19, times_days, Int_Ci_free .+ Int_Ci_PHY .+ Int_Ci_HET .+ Int_Ci_POM .+ Int_Ci_DOM,  linewidth = 2, color = :purple)

filename11 = joinpath(folder, "vol_averaged_Ci_timeseries.png")
save(filename11, fig11)
println("averaged Ci_ values figure saved to: ", filename11)

end

##########################################
# - Maximum values over the water volume -

function water_maximum_timeseries(water_mask, fields...)
    return [maximum(sum(field[index, t] for field in fields)
                    for index in CartesianIndices(water_mask) if water_mask[index])
            for t in axes(first(fields), 4)]
end

maximum_times_days = times ./ (24 * 3600)
max_T = water_maximum_timeseries(water_mask, T)
max_S = water_maximum_timeseries(water_mask, S)
max_e = water_maximum_timeseries(water_mask, e)

fig_max = Figure(size = (800, 1000))
maximum_panels = [
    (1, 1, "T", max_T, :cyan),
    (1, 2, "S", max_S, :magenta),
    (1, 3, "e", max_e, :blue),
]

if BGC_
    max_P = water_maximum_timeseries(water_mask, P)
    max_HET = water_maximum_timeseries(water_mask, HET)
    max_POM = water_maximum_timeseries(water_mask, POM)
    max_DOM = water_maximum_timeseries(water_mask, DOM)
    max_NUT = water_maximum_timeseries(water_mask, NUT)
    max_O2 = water_maximum_timeseries(water_mask, O₂)
    max_NUT_P = water_maximum_timeseries(water_mask, NUT, P)
    max_NUT_P_HET = water_maximum_timeseries(water_mask, NUT, P, HET)
    max_NUT_P_HET_POM = water_maximum_timeseries(water_mask, NUT, P, HET, POM)
    max_N_total = water_maximum_timeseries(water_mask, NUT, P, HET, POM, DOM)
    append!(maximum_panels, [
        (2, 1, "P", max_P, :green),
        (2, 2, "HET", max_HET, :orange),
        (2, 3, "POM", max_POM, :blue),
        (3, 1, "DOM", max_DOM, :purple),
        (3, 2, "NUT", max_NUT, :red),
        (4, 1, "O₂", max_O2, :cyan),
    ])
    ax_max_N = Axis(fig_max[3, 3], xlabel = "Time (days)", ylabel = "Maximum N-total")
    for (values, color) in ((max_NUT, :red), (max_NUT_P, :green),
                            (max_NUT_P_HET, :orange), (max_NUT_P_HET_POM, :blue),
                            (max_N_total, :black))
        lines!(ax_max_N, maximum_times_days, values, linewidth = 2, color = color)
    end
end

for (row, column, name, values, color) in maximum_panels
    axis = Axis(fig_max[row, column], xlabel = "Time (days)", ylabel = "Maximum $name")
    lines!(axis, maximum_times_days, values, linewidth = 2, color = color)
end
filename_max = joinpath(folder, "volume_maximum_timeseries.png")
save(filename_max, fig_max)
println("maximum values figure saved to: ", filename_max)

if Ci_
    max_Ci_free = water_maximum_timeseries(water_mask, Ci_free)
    max_Ci_PHY = water_maximum_timeseries(water_mask, Ci_PHY)
    max_Ci_HET = water_maximum_timeseries(water_mask, Ci_HET)
    max_Ci_POM = water_maximum_timeseries(water_mask, Ci_POM)
    max_Ci_DOM = water_maximum_timeseries(water_mask, Ci_DOM)
    max_Ci_diss = water_maximum_timeseries(water_mask, Ci_free, Ci_DOM)
    max_Ci_part = water_maximum_timeseries(water_mask, Ci_PHY, Ci_HET, Ci_POM)
    max_Ci_free_PHY = water_maximum_timeseries(water_mask, Ci_free, Ci_PHY)
    max_Ci_free_PHY_HET = water_maximum_timeseries(water_mask, Ci_free, Ci_PHY, Ci_HET)
    max_Ci_free_PHY_HET_POM = water_maximum_timeseries(water_mask, Ci_free, Ci_PHY, Ci_HET, Ci_POM)
    max_Ci_tot = water_maximum_timeseries(water_mask, Ci_free, Ci_PHY, Ci_HET, Ci_POM, Ci_DOM)

    fig_max_Ci = Figure(size = (800, 800))
    ci_maximum_panels = [
        (1, 1, :Ci_tot, max_Ci_tot, :cyan),
        (1, 2, :Ci_float, max_Ci_diss, :magenta),
        (1, 3, :Ci_part, max_Ci_part, :blue),
        (2, 1, :Ci_PHY, max_Ci_PHY, :green),
        (2, 2, :Ci_HET, max_Ci_HET, :orange),
        (2, 3, :Ci_POM, max_Ci_POM, :blue),
        (3, 1, :Ci_DOM, max_Ci_DOM, :purple),
        (3, 2, :Ci_free, max_Ci_free, :red),
    ]
    for (row, column, name, values, color) in ci_maximum_panels
        axis = Axis(fig_max_Ci[row, column], xlabel = "Time (days)", ylabel = "Maximum $(PLOT[name].label)")
        lines!(axis, maximum_times_days, values, linewidth = 2, color = color)
    end
    ax_max_Ci = Axis(fig_max_Ci[3, 3], xlabel = "Time (days)", ylabel = "Maximum $(PLOT[:Ci_tot].label)")
    for (values, color) in ((max_Ci_free, :red), (max_Ci_free_PHY, :green),
                            (max_Ci_free_PHY_HET, :orange), (max_Ci_free_PHY_HET_POM, :blue),
                            (max_Ci_tot, :purple))
        lines!(ax_max_Ci, maximum_times_days, values, linewidth = 2, color = color)
    end
    filename_max_Ci = joinpath(folder, "volume_maximum_Ci_timeseries.png")
    save(filename_max_Ci, fig_max_Ci)
    println("maximum Ci values figure saved to: ", filename_max_Ci)
end

##########################################
# - Maps and transects at selected dates -

bottom_layer   = Nz
depth_indexes  = [Nz]
fig_width      = 1900
fig_height     = 850

for plot_day in plot_dates
    day_index = plot_day * round(Int, length(times) / 365)

    for depth_index in depth_indexes
        println("Plotting full map figure for day $plot_day ...")
        ####################
        # vertical TRANSECTS
        T_transect = vert_transect_slice(T, transect, day_index, Nz)
        S_transect = vert_transect_slice(S, transect, day_index, Nz)
        Vel_transect = velocity_transect_slice(u, v, transect, day_index, Nz)
        e_transect = vert_transect_slice(e, transect, day_index, Nz)
        O2_slice = vert_transect_slice(O₂, transect, day_index, Nz)
        NUT_slice = vert_transect_slice(NUT, transect, day_index, Nz)
        P_slice = vert_transect_slice(P, transect, day_index, Nz)
        HET_slice = vert_transect_slice(HET, transect, day_index, Nz)
        POM_slice = vert_transect_slice(POM, transect, day_index, Nz)
        DOM_slice = vert_transect_slice(DOM, transect, day_index, Nz)
        plot_transect_sheet(folder, plot_day, depth, transect, (
            T = T_transect,
            S = S_transect,
            Vel = Vel_transect,
            e = e_transect,
            O₂ = O2_slice,
            P = P_slice,
            NUT = NUT_slice,
            DOM = DOM_slice,
            POM = POM_slice,
            HET = HET_slice,
        ); landmask=transect_landmask)
           
    if Ci_
        Ci_free_slice = vert_transect_slice(Ci_free, transect, day_index, Nz)
        Ci_DOM_slice  = vert_transect_slice(Ci_DOM, transect, day_index, Nz)
        Ci_PHY_slice  = vert_transect_slice(Ci_PHY, transect, day_index, Nz)
        Ci_HET_slice  = vert_transect_slice(Ci_HET, transect, day_index, Nz)
        Ci_POM_slice  = vert_transect_slice(Ci_POM, transect, day_index, Nz)
        Ci_diss_slice = Ci_free_slice .+ Ci_DOM_slice
        Ci_part_slice = Ci_PHY_slice .+ Ci_HET_slice .+ Ci_POM_slice
        Ci_tot_slice = Ci_diss_slice .+ Ci_part_slice

        dist = transect_distances(transect)
        fig_ci = Figure(size = (2000, 900), fontsize = 18)
        Label(fig_ci[0, 1:8], "Ci transects for day $plot_day", fontsize = 26)

        upper = [(:Ci_tot, Ci_tot_slice), (:Ci_free, Ci_free_slice), (:Ci_float, Ci_diss_slice), (:Ci_part, Ci_part_slice)]
        lower = [(:Ci_PHY, Ci_PHY_slice), (:Ci_HET, Ci_HET_slice), (:Ci_POM, Ci_POM_slice), (:Ci_DOM, Ci_DOM_slice)]

        for (column, (name, data)) in enumerate(upper)
            plot_transect_panel!(fig_ci, (1, 2column - 1), data, PLOT[name], depth, dist; landmask=transect_landmask)
        end
        for (column, (name, data)) in enumerate(lower)
            plot_transect_panel!(fig_ci, (2, 2column - 1), data, PLOT[name], depth, dist; landmask=transect_landmask)
        end

        save(joinpath(folder, "transects_Ci_day_$(plot_day).png"), fig_ci, px_per_unit = 2)
        @info "Saved: transects_Ci_day_$(plot_day).png"
        end

        ####################
        # horizontal slices for maps
        landmask_h   = horizontal_landmask(depth_index)
        T_slice      = raw_slice(T, depth_index, day_index)
        S_slice      = raw_slice(S, depth_index, day_index)
        O₂_slice     = raw_slice(O₂, depth_index, day_index)
        NUT_slice    = raw_slice(NUT, depth_index, day_index)
        P_slice      = raw_slice(P, depth_index, day_index)
        HET_slice    = raw_slice(HET, depth_index, day_index)
        DOM_slice    = raw_slice(DOM, depth_index, day_index)
        POM_slice    = raw_slice(POM, depth_index, day_index)
        O₂_sat_slice = raw_slice(O₂_sat, depth_index, day_index)
        Vel_slice, u_slice, v_slice = velocity_slice(u, v, depth_index, day_index)

        if Ci_
            Ci_free_slice = raw_slice(Ci_free, depth_index, day_index)
            Ci_DOM_slice  = raw_slice(Ci_DOM, depth_index, day_index)
            Ci_PHY_slice  = raw_slice(Ci_PHY, depth_index, day_index)
            Ci_POM_slice  = raw_slice(Ci_POM, depth_index, day_index)
            Ci_HET_slice  = raw_slice(Ci_HET, depth_index, day_index)
        end

        ####################
        # HORIZONTAL MAPS
        println("Creating maps for day $plot_day at depth index $depth_index ...")
        local fig = Figure(size=(fig_width, fig_height))
        plot_tracer_subplot_map!(fig, (1, 1), T_slice,       PLOT[:T].label,      real_lon, real_lat;
                                 colorrange=PLOT[:T].colorrange, colormap=PLOT[:T].colormap, whiteline=PLOT[:T].whiteline, landmask=landmask_h)
        plot_tracer_subplot_map!(fig, (1, 3), S_slice,       PLOT[:S].label,      real_lon, real_lat;
                                 colorrange=PLOT[:S].colorrange, colormap=PLOT[:S].colormap, whiteline=PLOT[:S].whiteline, landmask=landmask_h)
        plot_velocity_subplot_map!(fig, (1, 5), Vel_slice, u_slice, v_slice, PLOT[:Vel].label, real_lon, real_lat;
                       colorrange=PLOT[:Vel].colorrange, colormap=PLOT[:Vel].colormap)
        plot_tracer_subplot_map!(fig, (1, 7), O₂_slice,      PLOT[:O2].label,     real_lon, real_lat;
                                 colorrange=PLOT[:O2].colorrange, colormap=PLOT[:O2].colormap, whiteline=PLOT[:O2].whiteline, landmask=landmask_h)
        plot_tracer_subplot_map!(fig, (1, 9), O₂_sat_slice,  PLOT[:O2sat].label,  real_lon, real_lat;
                     colorrange=PLOT[:O2sat].colorrange, colormap=PLOT[:O2sat].colormap, whiteline=PLOT[:O2sat].whiteline, landmask=landmask_h)

        plot_tracer_subplot_map!(fig, (2, 1), P_slice,       PLOT[:P].label,      real_lon, real_lat;
                                 colorrange=PLOT[:P].colorrange, colormap=PLOT[:P].colormap, whiteline=PLOT[:P].whiteline, landmask=landmask_h)
        plot_tracer_subplot_map!(fig, (2, 3), HET_slice,     PLOT[:HET].label,    real_lon, real_lat;
                                 colorrange=PLOT[:HET].colorrange, colormap=PLOT[:HET].colormap, whiteline=PLOT[:HET].whiteline, landmask=landmask_h)
        plot_tracer_subplot_map!(fig, (2, 5), POM_slice,     PLOT[:POM].label,    real_lon, real_lat;
                                 colorrange=PLOT[:POM].colorrange, colormap=PLOT[:POM].colormap, whiteline=PLOT[:POM].whiteline, landmask=landmask_h)
        plot_tracer_subplot_map!(fig, (2, 7), DOM_slice,     PLOT[:DOM].label,    real_lon, real_lat;
                     colorrange=PLOT[:DOM].colorrange, colormap=PLOT[:DOM].colormap, whiteline=PLOT[:DOM].whiteline, landmask=landmask_h)
        plot_tracer_subplot_map!(fig, (2, 9), NUT_slice,     PLOT[:NUT].label,    real_lon, real_lat;
                                 colorrange=PLOT[:NUT].colorrange, colormap=PLOT[:NUT].colormap, whiteline=PLOT[:NUT].whiteline, landmask=landmask_h)

        save(joinpath(folder, "map_bgc_iz_$(depth_index)_day_$(plot_day).png"), fig)
        @info "Saved: map_bgc_iz_$(depth_index)_day_$(plot_day).png"

        if Ci_
            fig2 = Figure(size=(fig_width, fig_height))

            Ci_diss_slice = Ci_free_slice .+ Ci_DOM_slice
            Ci_part_slice = Ci_PHY_slice .+ Ci_HET_slice .+ Ci_POM_slice
            Ci_tot_slice = Ci_diss_slice .+ Ci_part_slice

            plot_tracer_subplot_map!(fig2, (1, 1), Ci_tot_slice, PLOT[:Ci_tot].label, real_lon, real_lat;
                                     colorrange=PLOT[:Ci_tot].colorrange, colormap=PLOT[:Ci_tot].colormap, whiteline=PLOT[:Ci_tot].whiteline, landmask=landmask_h)
            plot_tracer_subplot_map!(fig2, (1, 3), Ci_free_slice, PLOT[:Ci_free].label, real_lon, real_lat;
                                     colorrange=PLOT[:Ci_free].colorrange, colormap=PLOT[:Ci_free].colormap, whiteline=PLOT[:Ci_free].whiteline, landmask=landmask_h)
            plot_tracer_subplot_map!(fig2, (1, 5), Ci_diss_slice, PLOT[:Ci_float].label, real_lon, real_lat;
                                     colorrange=PLOT[:Ci_float].colorrange, colormap=PLOT[:Ci_float].colormap, whiteline=PLOT[:Ci_float].whiteline, landmask=landmask_h)
            plot_tracer_subplot_map!(fig2, (1, 7), Ci_part_slice, PLOT[:Ci_part].label, real_lon, real_lat;
                                     colorrange=PLOT[:Ci_part].colorrange, colormap=PLOT[:Ci_part].colormap, whiteline=PLOT[:Ci_part].whiteline, landmask=landmask_h)
            plot_tracer_subplot_map!(fig2, (2, 1), Ci_PHY_slice,  PLOT[:Ci_PHY].label,  real_lon, real_lat;
                                     colorrange=PLOT[:Ci_PHY].colorrange, colormap=PLOT[:Ci_PHY].colormap, whiteline=PLOT[:Ci_PHY].whiteline, landmask=landmask_h)
            plot_tracer_subplot_map!(fig2, (2, 3), Ci_HET_slice,  PLOT[:Ci_HET].label,  real_lon, real_lat;
                                     colorrange=PLOT[:Ci_HET].colorrange, colormap=PLOT[:Ci_HET].colormap, whiteline=PLOT[:Ci_HET].whiteline, landmask=landmask_h)
            plot_tracer_subplot_map!(fig2, (2, 5), Ci_POM_slice,  PLOT[:Ci_POM].label,  real_lon, real_lat;
                                     colorrange=PLOT[:Ci_POM].colorrange, colormap=PLOT[:Ci_POM].colormap, whiteline=PLOT[:Ci_POM].whiteline, landmask=landmask_h)
            plot_tracer_subplot_map!(fig2, (2, 7), Ci_DOM_slice,  PLOT[:Ci_DOM].label,  real_lon, real_lat;
                                     colorrange=PLOT[:Ci_DOM].colorrange, colormap=PLOT[:Ci_DOM].colormap, whiteline=PLOT[:Ci_DOM].whiteline, landmask=landmask_h)
            save(joinpath(folder, "map_Ci_iz_$(depth_index)_day_$(plot_day).png"), fig2)
            @info "Saved: map_Ci_iz_$(depth_index)_day_$(plot_day).png"
        end
    end

    # bottom maps for this day
    fig_b = Figure(size=(fig_width, fig_height))

    T_slice_bot, S_slice_bot, O₂_slice_bot,
    P_slice_bot, HET_slice_bot, O₂_sat_slice_bot,
    DOM_slice_bot, POM_slice_bot, NUT_slice_bot =
        bottom_slices_at_day(T, S, O₂, P, HET, O₂_sat, DOM, POM, NUT, bottom_z, day_index)
    Vel_slice_bot, u_slice_bot, v_slice_bot = bottom_velocity_slices_at_day(u, v, bottom_z, day_index)

    plot_tracer_subplot_map!(fig_b, (1, 1), T_slice_bot, PLOT[:T].label,      real_lon, real_lat;
                             colorrange=PLOT[:T].colorrange, colormap=PLOT[:T].colormap, whiteline=PLOT[:T].whiteline, landmask=bottom_landmask)
    plot_tracer_subplot_map!(fig_b, (1, 3), S_slice_bot, PLOT[:S].label,      real_lon, real_lat;
                             colorrange=PLOT[:S].colorrange, colormap=PLOT[:S].colormap, whiteline=PLOT[:S].whiteline, landmask=bottom_landmask)
    plot_velocity_subplot_map!(fig_b, (1, 5), Vel_slice_bot, u_slice_bot, v_slice_bot, PLOT[:Vel].label, real_lon, real_lat;
                               colorrange=PLOT[:Vel].colorrange, colormap=PLOT[:Vel].colormap)
    plot_tracer_subplot_map!(fig_b, (1, 7), O₂_slice_bot, PLOT[:O2].label,    real_lon, real_lat;
                             colorrange=PLOT[:O2].colorrange, colormap=PLOT[:O2].colormap, whiteline=0.0, landmask=bottom_landmask ) #PLOT[:O2].whiteline)
    plot_tracer_subplot_map!(fig_b, (1, 9), O₂_sat_slice_bot, PLOT[:O2sat].label, real_lon, real_lat;
                             colorrange=PLOT[:O2sat].colorrange, colormap=PLOT[:O2sat].colormap, whiteline=0.0, landmask=bottom_landmask )#PLOT[:O2sat].whiteline)

    plot_tracer_subplot_map!(fig_b, (2, 1), P_slice_bot, PLOT[:P].label,      real_lon, real_lat;
                             colorrange=PLOT[:P].colorrange, colormap=PLOT[:P].colormap, whiteline=PLOT[:P].whiteline, landmask=bottom_landmask)
    plot_tracer_subplot_map!(fig_b, (2, 3), HET_slice_bot, PLOT[:HET].label,  real_lon, real_lat;
                             colorrange=PLOT[:HET].colorrange, colormap=PLOT[:HET].colormap, whiteline=PLOT[:HET].whiteline, landmask=bottom_landmask)
    plot_tracer_subplot_map!(fig_b, (2, 5), POM_slice_bot, PLOT[:POM].label,   real_lon, real_lat;
                             colorrange=PLOT[:POM].colorrange, colormap=PLOT[:POM].colormap, whiteline=PLOT[:POM].whiteline, landmask=bottom_landmask)
    plot_tracer_subplot_map!(fig_b, (2, 7), DOM_slice_bot, PLOT[:DOM].label,   real_lon, real_lat;
                             colorrange=PLOT[:DOM].colorrange, colormap=PLOT[:DOM].colormap, whiteline=PLOT[:DOM].whiteline, landmask=bottom_landmask)
    plot_tracer_subplot_map!(fig_b, (2, 9), NUT_slice_bot, PLOT[:NUT].label,   real_lon, real_lat;
                             colorrange=PLOT[:NUT].colorrange, colormap=PLOT[:NUT].colormap, whiteline=PLOT[:NUT].whiteline, landmask=bottom_landmask)

    save(joinpath(folder, "map_bottom_bgc_day_$(plot_day).png"), fig_b)
    @info "Saved: map_bottom_bgc_day_$(plot_day).png"

    # bottom maps of the Ci fields for this day
    if Ci_
        fig_b2 = Figure(size=(fig_width, fig_height))

        Ci_free_slice_bot = bottom_slice_at_day(Ci_free, bottom_z, day_index)
        Ci_DOM_slice_bot  = bottom_slice_at_day(Ci_DOM, bottom_z, day_index)
        Ci_PHY_slice_bot  = bottom_slice_at_day(Ci_PHY, bottom_z, day_index)
        Ci_HET_slice_bot  = bottom_slice_at_day(Ci_HET, bottom_z, day_index)
        Ci_POM_slice_bot  = bottom_slice_at_day(Ci_POM, bottom_z, day_index)
        Ci_diss_slice_bot = Ci_free_slice_bot .+ Ci_DOM_slice_bot
        Ci_part_slice_bot = Ci_PHY_slice_bot .+ Ci_HET_slice_bot .+ Ci_POM_slice_bot
        Ci_tot_slice_bot = Ci_diss_slice_bot .+ Ci_part_slice_bot

        plot_tracer_subplot_map!(fig_b2, (1, 1), Ci_tot_slice_bot, PLOT[:Ci_tot].label, real_lon, real_lat;
                                 colorrange=PLOT[:Ci_tot].colorrange, colormap=PLOT[:Ci_tot].colormap, whiteline=PLOT[:Ci_tot].whiteline, landmask=bottom_landmask)
        plot_tracer_subplot_map!(fig_b2, (1, 3), Ci_free_slice_bot, PLOT[:Ci_free].label, real_lon, real_lat;
                                 colorrange=PLOT[:Ci_free].colorrange, colormap=PLOT[:Ci_free].colormap, whiteline=PLOT[:Ci_free].whiteline, landmask=bottom_landmask)
        plot_tracer_subplot_map!(fig_b2, (1, 5), Ci_diss_slice_bot, PLOT[:Ci_float].label, real_lon, real_lat;
                                 colorrange=PLOT[:Ci_float].colorrange, colormap=PLOT[:Ci_float].colormap, whiteline=PLOT[:Ci_float].whiteline, landmask=bottom_landmask)
        plot_tracer_subplot_map!(fig_b2, (1, 7), Ci_part_slice_bot, PLOT[:Ci_part].label, real_lon, real_lat;
                                 colorrange=PLOT[:Ci_part].colorrange, colormap=PLOT[:Ci_part].colormap, whiteline=PLOT[:Ci_part].whiteline, landmask=bottom_landmask)
        plot_tracer_subplot_map!(fig_b2, (2, 1), Ci_PHY_slice_bot,  PLOT[:Ci_PHY].label,  real_lon, real_lat;
                                 colorrange=PLOT[:Ci_PHY].colorrange, colormap=PLOT[:Ci_PHY].colormap, whiteline=PLOT[:Ci_PHY].whiteline, landmask=bottom_landmask)
        plot_tracer_subplot_map!(fig_b2, (2, 3), Ci_HET_slice_bot,  PLOT[:Ci_HET].label,  real_lon, real_lat;
                                 colorrange=PLOT[:Ci_HET].colorrange, colormap=PLOT[:Ci_HET].colormap, whiteline=PLOT[:Ci_HET].whiteline, landmask=bottom_landmask)
        plot_tracer_subplot_map!(fig_b2, (2, 5), Ci_POM_slice_bot,  PLOT[:Ci_POM].label,  real_lon, real_lat;
                                 colorrange=PLOT[:Ci_POM].colorrange, colormap=PLOT[:Ci_POM].colormap, whiteline=PLOT[:Ci_POM].whiteline, landmask=bottom_landmask)
        plot_tracer_subplot_map!(fig_b2, (2, 7), Ci_DOM_slice_bot,  PLOT[:Ci_DOM].label,  real_lon, real_lat;
                                 colorrange=PLOT[:Ci_DOM].colorrange, colormap=PLOT[:Ci_DOM].colormap, whiteline=PLOT[:Ci_DOM].whiteline, landmask=bottom_landmask)

        save(joinpath(folder, "map_bottom_Ci_day_$(plot_day).png"), fig_b2)
        @info "Saved: map_bottom_Ci_day_$(plot_day).png"
    end
end

##########################################
#        record_horizontal_tracer(Ci_free, times, folder, "Ci_free", "Ci_free [μM N]",
#                                real_lon, real_lat;
#                                colorrange=(0, 1), colormap=Reverse(:cherry), iz=Nz)


if maps_animations_ 
# ------------------ Movies ------------------
    record_horizontal_tracer(T,   times, folder, "Tsurf",    PLOT[:T].label,
                            real_lon, real_lat;
                            colorrange=PLOT[:T].colorrange, colormap=PLOT[:T].colormap, iz=Nz, speed=animation_speed, water_mask=water_mask)
    record_horizontal_tracer(S,   times, folder, "Ssurf",    PLOT[:S].label,
                            real_lon, real_lat;
                            colorrange=(0, 25), colormap=PLOT[:S].colormap, iz=Nz, speed=animation_speed, water_mask=water_mask)
    record_horizontal_tracer(NUT, times, folder, "NUTsurf",  PLOT[:NUT].label,
                            real_lon, real_lat;
                            colorrange=PLOT[:NUT].colorrange, colormap=PLOT[:NUT].colormap, iz=Nz, speed=animation_speed, water_mask=water_mask)
    record_horizontal_tracer(DOM, times, folder, "DOMsurf",  PLOT[:DOM].label,
                            real_lon, real_lat;
                            colorrange=(0, 5), colormap=Reverse(:cherry), iz=Nz, speed=animation_speed, water_mask=water_mask)
    record_horizontal_tracer(O₂,  times, folder, "O2surf",   PLOT[:O2].label,
                            real_lon, real_lat;
                            colorrange=PLOT[:O2].colorrange, colormap=PLOT[:O2].colormap, iz=Nz, speed=animation_speed, water_mask=water_mask)
    record_horizontal_tracer(P,   times, folder, "PHYsurf",  PLOT[:P].label,
                            real_lon, real_lat;
                            colorrange=PLOT[:P].colorrange, colormap=PLOT[:P].colormap, iz=Nz, speed=animation_speed, water_mask=water_mask)
#for Iiz in 9:11
#    record_horizontal_tracer(Ci_free,   times, folder, "Ci_free_surf",  PLOT[:Ci_free].label,
#                            real_lon, real_lat;
#                            colorrange=PLOT[:Ci_free].colorrange, colormap=PLOT[:Ci_free].colormap, iz=Iiz, speed=animation_speed)#
#end

    if Ci_
        record_horizontal_tracer(Ci_free .+ Ci_DOM, times, folder, "Ci_float", PLOT[:Ci_float].label,
                                real_lon, real_lat;
                                colorrange=PLOT[:Ci_float].colorrange, colormap=PLOT[:Ci_float].colormap, iz=Nz, speed=animation_speed, water_mask=water_mask)
        record_horizontal_tracer(Ci_free, times, folder, "Ci_free", PLOT[:Ci_free].label,
                                real_lon, real_lat;
                                colorrange=PLOT[:Ci_free].colorrange, colormap=PLOT[:Ci_free].colormap, iz=Nz, speed=animation_speed, water_mask=water_mask)
        record_horizontal_tracer(Ci_PHY,  times, folder, "Ci_PHY",  PLOT[:Ci_PHY].label,
                                real_lon, real_lat;
                                colorrange=PLOT[:Ci_PHY].colorrange, colormap=PLOT[:Ci_PHY].colormap, iz=Nz, speed=animation_speed, water_mask=water_mask)
        record_horizontal_tracer(Ci_HET,  times, folder, "Ci_HET",  PLOT[:Ci_HET].label,
                                real_lon, real_lat;
                                colorrange=PLOT[:Ci_HET].colorrange, colormap=PLOT[:Ci_HET].colormap, iz=Nz, speed=animation_speed, water_mask=water_mask)
        record_horizontal_tracer(Ci_POM,  times, folder, "Ci_POM",  PLOT[:Ci_POM].label,
                                real_lon, real_lat;
                                colorrange=PLOT[:Ci_POM].colorrange, colormap=PLOT[:Ci_POM].colormap, iz=Nz, speed=animation_speed, water_mask=water_mask)
        record_horizontal_tracer(Ci_DOM,  times, folder, "Ci_DOM",  PLOT[:Ci_DOM].label,
                                real_lon, real_lat;
                                colorrange=PLOT[:Ci_DOM].colorrange, colormap=PLOT[:Ci_DOM].colormap, iz=Nz, speed=animation_speed, water_mask=water_mask)

        record_bottom_tracer(Ci_free, "Ci_free_bottom", Nz, times, folder,
                            real_lon, real_lat;
                            colorrange=PLOT[:Ci_free].colorrange, colormap=PLOT[:Ci_free].colormap, figsize=(400, 550), speed=animation_speed, water_mask=water_mask)
    end

    record_bottom_tracer(O₂, "O2_bottom", Nz, times, folder,
                        real_lon, real_lat;
                        colorrange=(-1, 350), colormap=PLOT[:O2].colormap, figsize=(400, 550), speed=animation_speed, water_mask=water_mask)
    record_bottom_tracer(NUT, "NUT_bottom", Nz, times, folder,
                        real_lon, real_lat;
                        colorrange=PLOT[:NUT].colorrange, colormap=PLOT[:NUT].colormap, figsize=(400, 550), speed=animation_speed, water_mask=water_mask)
    record_bottom_tracer(DOM, "DOM_bottom", Nz, times, folder,
                        real_lon, real_lat;
                        colorrange=PLOT[:DOM].colorrange, colormap=PLOT[:DOM].colormap, figsize=(400, 550), speed=animation_speed, water_mask=water_mask)
    record_bottom_tracer(POM, "POM_bottom", Nz, times, folder,
                        real_lon, real_lat;
                        colorrange=PLOT[:POM].colorrange, colormap=PLOT[:POM].colormap, figsize=(400, 550), speed=animation_speed, water_mask=water_mask)
end
##########################################
#-------Six animation in 1 figure---------
if six_animations_
    prepare_six_animations(tracers=[NUT, O₂, P, HET, POM, DOM],
                           times=times, folder=folder,
                           real_lon=real_lon, real_lat=real_lat,
                           Nz=Nz, water_mask=water_mask)
end

close(ds)
@info "Script completed!"
