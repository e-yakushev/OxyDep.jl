# The JRA55-do 1.5.0 atmosphere of one typical year (2005) for the Black Sea setup, as a FjordSim
# atmosphere config.
#
# Included by a setup, it defines `JRA55TypicalYearConfig`, which `download_atmosphere`,
# `prepare_atmosphere` and `run_simulation` dispatch on. Run as a script, it prepares the
# atmosphere for the domain of `bathymetry_blacksea.nc` directly:
#
#   julia prepare_atm.jl
#
# Direct execution activates the sibling FjordSim.jl project. Set FJORDSIM_PROJECT to use a
# different checkout; including this file from a setup keeps that setup's active environment.
#
# The nine global year files (uas, vas, tas, huss, psl, prra, prsn, rsds, rlds; ~1-2 GB each) are
# downloaded once from an ESGF input4MIPs mirror (`JRA55_MIRRORS`) into
# `~/FjordSim_data/blacksea/JRA55/`, subset to the domain's box (a few MB in `JRA55/subset/`,
# re-cut when the existing subset does not cover the domain), regridded, and written as
# `~/FjordSim_data/blacksea/atmosphere_blacksea.nc` with its plot for `START_DATE` to `STOP_DATE`.
#
# The year is a *typical* year, not the weather of the simulated window: records are dated by
# calendar position (month, day, hour), so a multi-year run replays the same annual cycle and
# 29 February takes 28 February. 2005 itself is not a leap year, so the files hold exactly
# 365 x 8 three-hourly records.

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    import Pkg
    project_directory = abspath(get(ENV, "FJORDSIM_PROJECT",
        joinpath(@__DIR__, "..", "..", "..", "FjordSim.jl")))
    isfile(joinpath(project_directory, "Project.toml")) || error(
        "FjordSim project not found at $project_directory; set FJORDSIM_PROJECT to its directory.",
    )
    Pkg.activate(project_directory)
end

import FjordSim
using FjordSim: fjord_data_root
using FjordSim.Configs: AbstractAtmosphereConfig
using FjordSim.Atmospheres:
    Atmospheres, atmosphere_directory, atmosphere_path, atmosphere_target_axes,
    atmosphere_variable_attributes
using FjordSim.Atmospheres.NORA3: MultiYearNORA3, NORA3PrescribedAtmosphere, NORA3PrescribedRadiation
using FjordSim.Plotting: plot_atmosphere
using NumericalEarth: MultiYearJRA55
using NumericalEarth.DataWrangling: Metadatum, metadata_path, metadata_url
using Oceananigans: CPU
using Oceananigans.Grids: x_domain, y_domain
using NCDatasets
using Dates: DateTime, Hour, Date
import Dates

# Prepared name => JRA55-do source variables, summed. Rain and snow are separate source fluxes.
const JRA55_SOURCE_VARIABLES = Dict(
    "u_wind_10m" => ("uas",),
    "v_wind_10m" => ("vas",),
    "air_temperature_2m" => ("tas",),
    "specific_humidity_2m" => ("huss",),
    "air_pressure_at_sea_level" => ("psl",),
    "precipitation" => ("prra", "prsn"),
    "swrad" => ("rsds",),
    "lwrad" => ("rlds",),
)

# Source variable => the NumericalEarth metadata name that downloads its year file.
const JRA55_METADATA_NAMES = Dict(
    "uas" => :eastward_velocity,
    "vas" => :northward_velocity,
    "tas" => :temperature,
    "huss" => :specific_humidity,
    "psl" => :sea_level_pressure,
    "prra" => :rain_freshwater_flux,
    "prsn" => :snow_freshwater_flux,
    "rsds" => :downwelling_shortwave_radiation,
    "rlds" => :downwelling_longwave_radiation,
)

# Source cells kept around the prepared grid so bilinear interpolation has a full stencil at its edge.
const JRA55_SUBSET_MARGIN_CELLS = 2
const JRA55_STEPS_PER_DAY = 8
const JRA55_DEFLATE_LEVEL = 5

# ESGF nodes serving the input4MIPs MRI-JRA55-do-1-5-0 archive, tried in order. The dataset is
# replicated, so any node serves the same files; transfer rates differ by an order of magnitude
# and a node can stall mid-file, which is why the download goes through `curl` with resume rather
# than a single-URL fetch.
const JRA55_MIRRORS = (
    "https://esgf.ceda.ac.uk/thredds/fileServer/esg_cmip6/input4MIPs/CMIP6/OMIP/MRI/MRI-JRA55-do-1-5-0/",
    "https://esgf-node.ornl.gov/thredds/fileServer/user_pub_work/input4MIPs/CMIP6/OMIP/MRI/MRI-JRA55-do-1-5-0/",
    "https://esgf-data04.diasjp.net/thredds/fileServer/esg_dataroot/input4MIPs/CMIP6/OMIP/MRI/MRI-JRA55-do-1-5-0/",
)

"""
    JRA55TypicalYearConfig(; data_root, kw...)

Atmosphere configuration for one typical year of the JRA55-do 1.5.0 multi-year forcing: the global
3-hourly year files `<variable>_input4MIPs_..._gr_<year>...nc` on the TL319 grid, downloaded from
an ESGF input4MIPs mirror (`JRA55_MIRRORS`) into `atmosphere_directory`.

The year is a climatological proxy, not the weather of the simulated window, so `regrid_atmosphere`
dates each record by its calendar position: the record for a given month, day and hour of the
simulated window is the one at the same position in the year file, with 29 February taking
28 February. The instantaneous variables are sampled on the hours 0, 3, ..., 21 and the flux
variables are 3-hour means centred on 1:30, 4:30, ...; both are stored by position, which dates the
fluxes 1.5 h early — the same convention the JRA55 repeat-year files carry.

# Fields
- `data_root`, `output_directory`: `output_directory` receives the global year files; the subset
  goes into its `subset` folder.
- `output_file`, `plot_file`: the prepared file and its diagnostic plot.
- `year`: the typical year the forcing replays.
- `start_date`, `stop_date`: the prepared file's coverage window.
- `resolution`, `padding`: prepared grid spacing and margin around the ocean domain, in degrees.
"""
Base.@kwdef mutable struct JRA55TypicalYearConfig <: AbstractAtmosphereConfig
    data_root::String
    output_directory::String = "JRA55"
    output_file::String = "atmosphere_blacksea.nc"
    plot_file::String = "atmosphere_blacksea.png"
    year::Int = 2005
    start_date::DateTime = DateTime(2005, 1, 1)
    stop_date::DateTime = DateTime(2006, 1, 1)
    resolution::Float64 = 0.25
    padding::Float64 = 1.0
end

jra55_source_names() = sort!(unique(reduce(vcat, collect.(values(JRA55_SOURCE_VARIABLES)))))

jra55_metadatum(config::JRA55TypicalYearConfig, name) = Metadatum(
    JRA55_METADATA_NAMES[name];
    dataset = MultiYearJRA55(),
    date = DateTime(config.year, 1, 1),
    dir = atmosphere_directory(config),
)

jra55_source_path(config::JRA55TypicalYearConfig, name) = metadata_path(jra55_metadatum(config, name))

jra55_subset_path(config::JRA55TypicalYearConfig, name) =
    joinpath(atmosphere_directory(config), "subset", "$(name)_$(config.year).nc")

"""
    jra55_download(metadatum)

Download `metadatum`'s global year file into `metadata_path(metadatum)`, trying each ESGF mirror in
`JRA55_MIRRORS` in order. `curl` resumes a partial file (`-C -`), so a stalled transfer retried on
the same or another mirror continues where it stopped rather than starting over.
"""
function jra55_download(metadatum)
    path = metadata_path(metadatum)
    partial_path = path * ".partial"
    suffix = last(split(metadata_url(metadatum), "MRI-JRA55-do-1-5-0/"))

    for mirror in JRA55_MIRRORS
        url = mirror * suffix
        command = `curl -fSL --retry 3 --speed-limit 10000 --speed-time 30 -C - -o $partial_path $url`
        try
            run(command)
            mv(partial_path, path; force = true)
            return path
        catch
            @warn "Download from $mirror failed or stalled; trying the next mirror"
        end
    end
    error("Could not download $(basename(path)) from any of $(length(JRA55_MIRRORS)) ESGF mirrors")
end

# The index range of a regular ascending axis covering [lower, upper] plus the margin cells.
function jra55_window(axis, lower, upper)
    (lower >= first(axis) && upper <= last(axis)) ||
        error("Requested $lower to $upper lies outside the source axis $(first(axis)) to $(last(axis))")
    first_index = max(searchsortedlast(axis, lower) - JRA55_SUBSET_MARGIN_CELLS, 1)
    last_index = min(searchsortedfirst(axis, upper) + JRA55_SUBSET_MARGIN_CELLS, length(axis))
    return first_index:last_index
end

# Whether the subset at `subset_path` already spans the prepared `longitude` and `latitude`.
function jra55_subset_covers(subset_path, longitude, latitude)
    isfile(subset_path) || return false
    return NCDataset(subset_path) do ds
        subset_longitude = ds["lon"][:]
        subset_latitude = ds["lat"][:]
        first(subset_longitude) <= first(longitude) && last(longitude) <= last(subset_longitude) &&
            first(subset_latitude) <= first(latitude) && last(latitude) <= last(subset_latitude)
    end
end

"""
    fetch_atmosphere(target_grid, config::JRA55TypicalYearConfig)

Download each global JRA55-do year file that is not on disk yet, and subset it to the prepared
grid's box, into `atmosphere_directory(config)/subset`.

A subset that already spans the prepared grid is kept; one that does not, cut for another domain,
`resolution` or `padding`, is cut again. Returns the subset directory.
"""
function Atmospheres.fetch_atmosphere(target_grid, config::JRA55TypicalYearConfig)
    longitude, latitude = atmosphere_target_axes(target_grid, config)
    mkpath(dirname(jra55_subset_path(config, first(jra55_source_names()))))

    for name in jra55_source_names()
        subset_path = jra55_subset_path(config, name)
        jra55_subset_covers(subset_path, longitude, latitude) && continue

        metadatum = jra55_metadatum(config, name)
        source_path = metadata_path(metadatum)
        if !isfile(source_path)
            @info "Downloading $(basename(source_path))"
            jra55_download(metadatum)
        end

        @info "Subsetting $(basename(source_path))"
        temporary_path = subset_path * ".tmp"
        NCDataset(source_path) do source
            source_longitude = Float64.(source["lon"][:])
            source_latitude = Float64.(source["lat"][:])
            longitude_window = jra55_window(source_longitude, first(longitude), last(longitude))
            latitude_window = jra55_window(source_latitude, first(latitude), last(latitude))
            values = Float32.(coalesce.(source[name][longitude_window, latitude_window, :], NaN32))

            NCDataset(temporary_path, "c") do output
                defDim(output, "lon", length(longitude_window))
                defDim(output, "lat", length(latitude_window))
                defDim(output, "time", size(values, 3))
                defVar(output, "lon", source_longitude[longitude_window], ("lon",))
                defVar(output, "lat", source_latitude[latitude_window], ("lat",))
                variable = defVar(output, name, Float32, ("lon", "lat", "time");
                    chunksizes = [size(values, 1), size(values, 2), 1],
                    deflatelevel = JRA55_DEFLATE_LEVEL,
                    attrib = ["_FillValue" => NaN32])
                variable[:, :, :] = values
            end
        end
        mv(temporary_path, subset_path; force = true)
    end

    return dirname(jra55_subset_path(config, first(jra55_source_names())))
end

# Position of `date` in the 365-day typical year as a 1-based record index.
function jra55_cycle_index(date)
    calendar_day = Dates.dayofyear(Date(2001, Dates.month(date), min(Dates.day(date), Dates.month(date) == 2 ? 28 : 31)))
    return (calendar_day - 1) * JRA55_STEPS_PER_DAY + Dates.hour(date) ÷ 3 + 1
end

# Lower source index and weight of each target coordinate on a sorted source axis.
function jra55_interpolation_weights(axis, targets)
    (first(targets) >= first(axis) && last(targets) <= last(axis)) || error(
        "Prepared grid reaches outside the subset ($(first(targets)) to $(last(targets)) vs " *
        "$(first(axis)) to $(last(axis))). Re-run `download_atmosphere` to cut a new subset.",
    )
    lower = [clamp(searchsortedlast(axis, target), 1, length(axis) - 1) for target in targets]
    weight = [(target - axis[index]) / (axis[index + 1] - axis[index]) for (target, index) in zip(targets, lower)]
    return lower, weight
end

function jra55_interpolate!(output, slab, longitude_weights, latitude_weights)
    (lower_i, weight_i), (lower_j, weight_j) = longitude_weights, latitude_weights
    for j in axes(output, 2), i in axes(output, 1)
        a, b = lower_i[i], lower_j[j]
        s, t = weight_i[i], weight_j[j]
        output[i, j] = (1 - s) * (1 - t) * slab[a, b] + s * (1 - t) * slab[a + 1, b] +
                       (1 - s) * t * slab[a, b + 1] + s * t * slab[a + 1, b + 1]
    end
    return output
end

"""
    regrid_atmosphere(target_grid, config::JRA55TypicalYearConfig; coverage)

Regrid the subset onto a regular lon/lat grid and write the prepared file the simulation reads.

`coverage` is the `(first, last)` window the run needs, from `coverage_window`. The time axis is the
window at the source's 3-hour spacing, both ends included, each record taken from the matching
calendar position in the typical year. Returns `(; output_file, times, variables)`.
"""
function Atmospheres.regrid_atmosphere(target_grid, config::JRA55TypicalYearConfig;
                                       coverage = (config.start_date, config.stop_date))
    isnothing(coverage) && error("Typical-year data needs a simulation window to date its records")
    longitude, latitude = atmosphere_target_axes(target_grid, config)

    arrays = Dict{String,Array{Float32,3}}()
    source_longitude = source_latitude = nothing
    for name in jra55_source_names()
        subset_path = jra55_subset_path(config, name)
        isfile(subset_path) || error("$subset_path does not exist; run `download_atmosphere` for this setup first.")
        NCDataset(subset_path) do ds
            source_longitude = Float64.(ds["lon"][:])
            source_latitude = Float64.(ds["lat"][:])
            arrays[name] = Float32.(coalesce.(ds[name][:, :, :], NaN32))
        end
    end

    longitude_weights = jra55_interpolation_weights(source_longitude, longitude)
    latitude_weights = jra55_interpolation_weights(source_latitude, latitude)

    step = Hour(24 ÷ JRA55_STEPS_PER_DAY)
    times = collect(floor(coverage[1], step):step:ceil(coverage[2], step))
    variables = sort!(collect(keys(JRA55_SOURCE_VARIABLES)))
    @info "Regridding $(length(times)) steps from $(first(times)) to $(last(times)) onto $(length(longitude)) x $(length(latitude)) cells"

    output_file = atmosphere_path(config)
    mkpath(dirname(output_file))
    rm(output_file; force = true)
    Nx, Ny = length(longitude), length(latitude)
    slab = Matrix{Float32}(undef, Nx, Ny)
    source_slab = Matrix{Float32}(undef, size(first(values(arrays)))[1:2]...)

    NCDataset(output_file, "c") do ds
        defDim(ds, "lon", Nx)
        defDim(ds, "lat", Ny)
        defDim(ds, "time", length(times))
        defVar(ds, "lon", Float64, ("lon",))[:] = longitude
        defVar(ds, "lat", Float64, ("lat",))[:] = latitude
        defVar(ds, "time", times, ("time",))

        for name in variables
            defVar(ds, name, Float32, ("lon", "lat", "time");
                chunksizes = [Nx, Ny, 1],
                deflatelevel = JRA55_DEFLATE_LEVEL,
                attrib = ["_FillValue" => NaN32; atmosphere_variable_attributes(name)])
        end

        for (time_index, date) in enumerate(times)
            record = jra55_cycle_index(date)
            for name in variables
                fill!(source_slab, 0)
                for source_name in JRA55_SOURCE_VARIABLES[name]
                    source_slab .+= view(arrays[source_name], :, :, record)
                end
                jra55_interpolate!(slab, source_slab, longitude_weights, latitude_weights)
                all(isfinite, slab) || error("Non-finite $name at $date")
                ds[name][:, :, time_index] = slab
            end
        end
    end

    return (; output_file, times, variables)
end

Atmospheres.prescribed_atmosphere(config::JRA55TypicalYearConfig, architecture; reference_date = nothing) =
    NORA3PrescribedAtmosphere(architecture; dataset = MultiYearNORA3(config), reference_date)

Atmospheres.prescribed_radiation(config::JRA55TypicalYearConfig, architecture; reference_date = nothing) =
    NORA3PrescribedRadiation(architecture; dataset = MultiYearNORA3(config), reference_date)

function Atmospheres.atmosphere_date_range(config::JRA55TypicalYearConfig)
    return NCDataset(atmosphere_path(config)) do ds
        times = ds["time"][:]
        return (DateTime(first(times)), DateTime(last(times)))
    end
end

# --- Run as a script ---------------------------------------------------------------------------

# The run window the prepared file must span: the Black Sea setup's `start_date` and
# `stop_date`. Re-run this script after changing the atmosphere's coverage.
const START_DATE = DateTime(2005, 1, 1)
const STOP_DATE = DateTime(2006, 1, 1)
const BATHYMETRY_FILE = "bathymetry_blacksea.nc"

"""
    prepare_jra55_atmosphere_blacksea()

Download, subset and regrid the JRA55-do typical year for the domain of `bathymetry_blacksea.nc`
over `START_DATE` to `STOP_DATE`, writing `atmosphere_blacksea.nc` and its plot under
`fjord_data_root("blacksea")`.
"""
function prepare_jra55_atmosphere_blacksea()
    data_root = fjord_data_root("blacksea")
    config = JRA55TypicalYearConfig(data_root = data_root)

    bathymetry_file = joinpath(data_root, BATHYMETRY_FILE)
    isfile(bathymetry_file) || error("$bathymetry_file does not exist; run prepare_bathy.jl first.")
    target_grid = FjordSim.Grids.ImmersedBoundaryGrid(bathymetry_file, CPU(), (1, 1, 1)).underlying_grid
    @info "Domain of $(BATHYMETRY_FILE): $(x_domain(target_grid))°E, $(y_domain(target_grid))°N"

    Atmospheres.fetch_atmosphere(target_grid, config)
    result = Atmospheres.regrid_atmosphere(target_grid, config; coverage = (START_DATE, STOP_DATE))
    plot_file = plot_atmosphere(config, result.output_file)

    @info "Atmosphere file saved to $(result.output_file)"
    @info "Atmosphere plot saved to $plot_file"
    return result.output_file
end

if abspath(PROGRAM_FILE) == @__FILE__
    prepare_jra55_atmosphere_blacksea()
end
