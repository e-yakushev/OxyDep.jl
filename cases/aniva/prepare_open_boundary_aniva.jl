#=
Prepare Aniva's hydrophysical and OxyDep open-boundary forcing with the current FjordSim.

Run from this directory with `julia prepare_open_boundary_aniva.jl`. Direct execution activates
the sibling FjordSim.jl checkout; FJORDSIM_PROJECT can select another checkout.

Reads bathymetry_aniva.nc and copernicus_1day/{copernicus_boundary_2023,copernicus_bgc_2023}.nc
under fjord_data_root("aniva"), and writes boundaries_aniva.nc for the open southern edge.
Oxygen comes from oxygen_t05_mean_2023.nc, is interpolated in time and depth, and is uniform
along the transect at each depth. Depths outside the measured range use the nearest measured
depth. Its umol/L values are numerically equal to mmol/m3.
HET and POM use the concentrations in aniva_oxydep.jl, and phytoplankton carbon is converted
to nitrogen with its Redfield factor. No downloads or source-file rewrites occur.

Outside the oxygen measurements' time range, the nearest measured profile is held constant. The
hourly output interpolates daily means; it contains no resolved tidal forcing.
=#
if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    import Pkg
    project_directory = abspath(get(ENV, "FJORDSIM_PROJECT",
        joinpath(@__DIR__, "..", "..", "..", "FjordSim.jl")))
    isfile(joinpath(project_directory, "Project.toml")) || error(
        "FjordSim project not found at $project_directory; set FJORDSIM_PROJECT to its directory.",
    )
    Pkg.activate(project_directory)
end

using FjordSim: fjord_data_root
using Oceananigans: CPU
using Dates: DateTime

if !isdefined(@__MODULE__, :OxyDepBoundaryDataConfig)
    include(joinpath(@__DIR__, "aniva_oxydep.jl"))
end

function boundary_oxygen_profiles(oxygen_file, dates, grid_depths)
    return NCDataset(oxygen_file) do dataset
        depth_variable = dataset["depth"]
        get(depth_variable.attrib, "units", "") == "m" ||
            error("Oxygen depths must be in metres")
        get(depth_variable.attrib, "positive", "") == "down" ||
            error("Oxygen depths must be positive down")
        get(dataset["oxygen"].attrib, "units", "") == "umol L-1" ||
            error("Oxygen concentrations must be in umol L-1")

        source_depths = Float64.(depth_variable[:])
        source_dates = DateTime.(dataset["time"][:])
        length(source_depths) >= 2 && all(isfinite, source_depths) && all(diff(source_depths) .> 0) ||
            error("Oxygen depths must be strictly increasing")
        length(source_dates) >= 2 && all(diff(source_dates) .> Dates.Millisecond(0)) ||
            error("Oxygen measurements need at least two strictly increasing dates")
        oxygen_records = dataset["oxygen"][:, :]
        size(oxygen_records) == (length(source_dates), length(source_depths)) ||
            error("Oxygen measurements must have dimensions (depth, time)")
        source_values = permutedims(Float64.(coalesce.(oxygen_records, NaN)))
        all(value -> isfinite(value) && value >= 0, source_values) ||
            error("Oxygen measurements contain invalid concentrations")
        all(isfinite, grid_depths) || error("Boundary depths contain invalid values")

        depth_interpolated = Matrix{Float64}(undef, length(grid_depths), length(source_dates))
        for (index, z) in enumerate(grid_depths)
            depth = clamp(-Float64(z), first(source_depths), last(source_depths))
            lower = clamp(searchsortedlast(source_depths, depth), 1, length(source_depths) - 1)
            weight = (depth - source_depths[lower]) / (source_depths[lower + 1] - source_depths[lower])
            depth_interpolated[index, :] .=
                (1 - weight) .* source_values[lower, :] .+ weight .* source_values[lower + 1, :]
        end

        profiles = Matrix{Float32}(undef, length(grid_depths), length(dates))
        for (index, date) in enumerate(dates)
            if date <= first(source_dates)
                profiles[:, index] = depth_interpolated[:, 1]
            elseif date >= last(source_dates)
                profiles[:, index] = depth_interpolated[:, end]
            else
                lower = searchsortedlast(source_dates, date)
                upper = lower + 1
                weight = Dates.value(date - source_dates[lower]) /
                         Dates.value(source_dates[upper] - source_dates[lower])
                profiles[:, index] = Float32.(
                    (1 - weight) .* depth_interpolated[:, lower] .+
                    weight .* depth_interpolated[:, upper],
                )
            end
        end
        return profiles
    end
end

function merge_boundary_bgc!(output_file, bgc_file, oxygen_file, config)
    return NCDataset(bgc_file) do bgc
        NCDataset(output_file, "a") do output
            dates = DateTime.(output["time"][:])
            dates == DateTime.(bgc["time"][:]) || error("The BGC boundary file is on another time axis")
            haskey(output, "Nz") || error("Prepared boundaries have no vertical coordinate")
            oxygen = boundary_oxygen_profiles(oxygen_file, dates, output["Nz"][:])
            for edge in config.open_edges
                temperature_name = BoundaryData.boundary_variable_name(edge, "T")
                salinity_name = BoundaryData.boundary_variable_name(edge, "S")
                shape = size(output[temperature_name])[1:2]
                size(oxygen, 1) == shape[2] || error("Oxygen profiles do not match boundary depths")
                for tracer in OXYDEP_TRACERS
                    name = String(tracer)
                    variable_name = BoundaryData.boundary_variable_name(edge, name)
                    attributes = ["_FillValue" => NaN32, "units" => "mmol m-3"]
                    if tracer == last(OXYDEP_TRACERS)
                        append!(attributes, [
                            "long_name" => "Oxygen concentration interpolated from T05 measurements",
                            "oxygen_source" => basename(oxygen_file),
                            "temporal_interpolation" => "linear; nearest endpoint held outside measurement dates",
                        ])
                    end
                    defVar(output, variable_name, Float32,
                        BoundaryData.boundary_dimension_names(Val(edge), name);
                        chunksizes = [shape..., 1], deflatelevel = 5, attrib = attributes)
                end
                for (index, date) in enumerate(dates)
                    temperature = coalesce.(output[temperature_name][:, :, index], NaN32)
                    salinity = coalesce.(output[salinity_name][:, :, index], NaN32)
                    wet = isfinite.(temperature) .& isfinite.(salinity)
                    for tracer in OXYDEP_TRACERS
                        name = String(tracer)
                        variable_name = BoundaryData.boundary_variable_name(edge, name)
                        values = fill(NaN32, shape)
                        if haskey(COPERNICUS_BGC, name)
                            values .= COPERNICUS_BGC[name].scale .* coalesce.(bgc[variable_name][:, :, index], NaN32)
                        elseif haskey(CONSTANT_TRACERS, name)
                            values .= CONSTANT_TRACERS[name]
                        elseif tracer == last(OXYDEP_TRACERS)
                            for level in axes(values, 2)
                                values[:, level] .= oxygen[level, index]
                            end
                        else
                            error("No boundary source configured for $name")
                        end
                        all(isfinite, values[wet]) || error("Non-finite $variable_name at $date")
                        values[.!wet] .= NaN32
                        output[variable_name][:, :, index] = values
                    end
                end
            end
        end
    end
end

"""
    prepare_open_boundary_aniva(; data_root, coverage, open_edges, architecture, oxygen_file)

Regrid the local physical and BGC files separately on their native source grids, then merge
them with oxygen from T05 measurements. Oxygen is interpolated linearly in time and depth, with
the nearest measured profile held outside the measurement dates. The default window is calendar 2023.
Only replace boundaries_aniva.nc after both regridding passes and the BGC merge succeed.
"""
function prepare_open_boundary_aniva(;
    data_root = fjord_data_root("aniva"),
    coverage = (DateTime(2023, 1, 1), DateTime(2024, 1, 1)),
    open_edges = :south,
    architecture = :auto,
    oxygen_file = joinpath(data_root, "copernicus_1day", "oxygen_t05_mean_2023.nc"),
)
    coverage[1] < coverage[2] || throw(ArgumentError("coverage must have increasing dates"))
    bathymetry_file = joinpath(data_root, "bathymetry_aniva.nc")
    physics = CopernicusBoundaryDataConfig(;
        data_root,
        output_directory = "copernicus_1day",
        open_edges,
        architecture,
    )
    source_files = (
        bathymetry_file,
        copernicus_boundary_file(physics),
        joinpath(data_root, "copernicus_1day", COPERNICUS_BGC_COMBINED_FILE),
        oxygen_file,
    )
    for filepath in source_files
        isfile(filepath) || error("Required boundary input does not exist: $filepath")
    end
    grid = Grids.ImmersedBoundaryGrid(bathymetry_file, CPU(), (1, 1, 1), Float32)
    output_file = joinpath(data_root, "boundaries_aniva.nc")
    @warn "Boundary inputs are interpolated hourly; tidal variability is not restored."

    return mktempdir(data_root; prefix = "aniva_boundaries_") do directory
        config = OxyDepBoundaryDataConfig(
            physics;
            output_file = joinpath(directory, "boundaries_aniva.nc"),
            plot_file = joinpath(directory, "boundaries_aniva.png"),
        )
        result = BoundaryData.regrid_boundary_data(grid, config.hydrophysics)
        bgc = BoundaryData.regrid_boundary_data(grid, config.biogeochemistry)
        merge_boundary_bgc!(result.output_file, bgc.output_file, oxygen_file, config)
        expected = [BoundaryData.boundary_variable_name(edge, name)
                    for edge in config.open_edges
                    for name in ("T", "S", "u", "v", "eta", "ubar", "vbar", String.(OXYDEP_TRACERS)...)]
        NCDataset(result.output_file) do dataset
            all(name -> haskey(dataset, name), expected) || error("Prepared boundary variables are incomplete")
            dates = DateTime.(dataset["time"][:])
            first(dates) <= coverage[1] && last(dates) >= coverage[2] ||
                error("Prepared boundaries do not cover the requested dates")
        end
        mv(result.output_file, output_file; force = true)
        @info "Boundary forcing saved" output_file edges=config.open_edges variables=expected
        return (; result..., output_file, variables = expected)
    end
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    prepare_open_boundary_aniva()
end