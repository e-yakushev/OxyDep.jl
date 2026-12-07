# Daily river forcing for the Black Sea OxyDep setup: water, NUT, DOM, POM and T for the Danube,
# Dnieper, Kizilirmak, Dniester, Sakarya and Kamchiya, through editable per-river CSV files in the
# same format as `~/FjordSim_data/inneroslofjorden/Rivers/`.
#
#   julia prepare_rivers.jl
#
# Direct execution activates the sibling FjordSim.jl project. Set FJORDSIM_PROJECT to use a
# different checkout; including this file from a setup keeps that setup's active environment and
# defines `BlackSeaRiversConfig`, which `add_rivers` and `run_simulation` dispatch on.
#
# The preparation runs in two stages, so the river loads stay hand-editable:
#
# 1. Missing CSVs in `~/FjordSim_data/blacksea/Rivers/` are generated from the Deltares DOORS
#    Black Sea Catchment model (Zenodo record 15675191, CC-BY-4.0; daily discharge in m³/s and
#    concentrations in mg/L for 13 rivers over 2011-2020, downloaded once as a 3.6 MB zip).
#    One file per river and tracer, named `<tracer>_from_<id>_year_2005.csv` — for river 1:
#    `NUT_from_1_year_2005.csv`, `DOM_from_1_year_2005.csv`, `POM_from_1_year_2005.csv`,
#    `T_from_1_year_2005.csv`, `S_from_1_year_2005.csv` — with the Inner Oslofjord column layout
#    `DayOfYear;flux_m3/s;c_mmol/m3;dis_mmol/s` and one row per day of the (non-leap) year 2005.
#    Rivers are numbered by *descending mean discharge*: 1 Danube, 2 Dnieper, 3 Kizilirmak,
#    4 Dniester, 5 Sakarya, 6 Kamchiya.
# 2. The prepared NetCDF the simulation reads is built from those CSVs, never from the DOORS
#    data directly — so **edit the CSVs by hand and re-run this script** to change river loads.
#    Column 3 is the concentration a run uses (mmol N/m³; °C for T); column 2 is the discharge,
#    which must agree across one river's files; column 4 is their informational product and is
#    never read. An existing CSV is never overwritten: delete a file (or call
#    `BlackSeaRiverSources.write_river_csvs(config; overwrite = true)`) to regenerate it.
#
# The run replays a typical year, so the generated CSVs hold the DOORS day-of-year *climatology*,
# labelled year 2005 to match the setup's atmosphere: the day-of-year median over 2011-2020 for
# concentrations and temperature (the source holds isolated non-physical spikes — single days with
# Danube NO3 above 100 mg N/L against a 1.5 mean — that would survive a mean), and the mean for
# discharge, whose extremes are real flood volume. Any simulated date maps to its calendar day,
# with 29 February taking 28 February.
#
# OxyDep tracers from the dataset's nitrogen variables (mg N/L → mmol N/m³, × 1000/14.0067):
# - NUT = NO3 + NH4: dissolved inorganic nitrogen. OxyDep's single nutrient; ammonium is small
#   against nitrate in these rivers but would otherwise drop out of the nitrogen budget.
# - POM = PON1 + AlgN: particulate organic nitrogen plus nitrogen in live river phytoplankton,
#   which does not survive in the sea and settles/decays with the POM pool.
# - DOM: the dataset's TotN is exactly NO3 + NH4 + PON1 + AlgN — the model carries no dissolved
#   organic nitrogen pool — so DOM cannot be derived from it (and no carbon conversion applies:
#   the dataset has no DOC either). Each river gets a constant literature-scale DON instead
#   (`RIVER_DON_MG_N_PER_L`, roughly 15-25% of its total nitrogen), plus whatever TotN remainder
#   a future dataset version may carry.
# - T from the dataset's Temp (°C, in the generic c_mmol/m3 column); S = `RIVER_SALINITY`
#   (0.2 PSU, a nominal river salinity, the same for all six rivers, in its own editable CSV);
#   P = HET = 0; O₂ = 300 mmol/m³ as constants, not CSVs.
#
# The Kamchiya is not in the dataset. Its CSVs are generated from an approximate literature
# monthly discharge climatology (annual mean ≈ 23 m³/s, winter-spring maximum, late-summer
# minimum) and the Danube's concentration and temperature series as a proxy; edit them like any
# other CSV when better data is available.

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    import Pkg
    project_directory = abspath(get(ENV, "FJORDSIM_PROJECT",
        joinpath(@__DIR__, "..", "..", "..", "FjordSim.jl")))
    isfile(joinpath(project_directory, "Project.toml")) || error(
        "FjordSim project not found at $project_directory; set FJORDSIM_PROJECT to its directory.",
    )
    Pkg.activate(project_directory)
end

module BlackSeaRiverSources

using Dates: Date, DateTime, Day, dayofyear, daysinyear, isleapyear, month, day
using DelimitedFiles: readdlm
using Downloads: Downloads
using Printf: @sprintf
using Statistics: mean, median
using FjordSim: Rivers, Plotting, fjord_data_root
using FjordSim.Configs: AbstractRiverConfig
using FjordSim.Rivers: RiverLocation
using Oceananigans: CPU
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid

export BlackSeaRiversConfig

const ZENODO_URL =
    "https://zenodo.org/records/15675191/files/DOORS_T5-2_RiverFluxes_2011-2020.zip?download=1"
const ZIP_NAME = "DOORS_T5-2_RiverFluxes_2011-2020.zip"
const SOURCE_SUBDIRECTORY = "DOORS_T5-2_RiverFluxes_2011-2020"

const MG_N_PER_L_TO_MMOL_N_PER_M3 = 1000 / 14.0067

# The tracers written as (and read from) CSVs; everything else a run needs is a constant.
const CSV_TRACERS = ("NUT", "DOM", "POM", "T", "S")
const CSV_HEADER = "DayOfYear;flux_m3/s;c_mmol/m3;dis_mmol/s"
const CONSTANT_TRACERS = Dict("P" => 0.0, "HET" => 0.0, "O₂" => 300.0)

# The nominal salinity (PSU) the generated S CSVs carry, for every river.
const RIVER_SALINITY = 0.2

# Outlets, numbered by descending 2011-2020 mean discharge (Danube 6270, Dnieper 1630,
# Kizilirmak 196, Dniester 191, Sakarya 166, Kamchiya ≈ 23 m³/s). The coordinates are the
# dataset's (from its data-description sheet) except the Dnieper's, moved from inside the
# Dnieper-Bug liman — which the 5 km bathymetry resolves as land — to the Kinburn Strait, where
# its water actually enters the model sea. The Kamchiya's is its mouth on the Bulgarian coast
# south of Varna. `dataset` is the column the CSV generation reads; the Kamchiya reads the
# Danube's concentrations (see the header).
const RIVERS = (
    (location = RiverLocation(1, "Danube", 29.73, 45.23), dataset = "Danube"),
    (location = RiverLocation(2, "Dnieper", 31.50, 46.58), dataset = "Dniepr"),
    (location = RiverLocation(3, "Kizilirmak", 35.955, 41.7325), dataset = "Kizilirmak"),
    (location = RiverLocation(4, "Dniester", 30.47, 46.08), dataset = "Dniestr"),
    (location = RiverLocation(5, "Sakarya", 30.655, 41.1325), dataset = "Sakarya"),
    (location = RiverLocation(6, "Kamchiya", 27.90, 43.03), dataset = "Danube"),
)

# Approximate Kamchiya discharge climatology (m³/s) by month: snowmelt/rain maximum in late
# winter and spring, low flow in late summer; annual mean ≈ 23 m³/s (catchment ≈ 5 400 km²).
const KAMCHIYA_MONTHLY_DISCHARGE =
    (30.0, 38.0, 45.0, 40.0, 28.0, 18.0, 10.0, 6.0, 6.0, 10.0, 16.0, 25.0)

# Constant dissolved organic nitrogen per river, mg N/L — see the header. Order-of-magnitude
# literature values (DON is typically 15-25% of a river's total nitrogen); edit the generated
# DOM CSVs directly, or these and regenerate. Keys are the model river names.
const RIVER_DON_MG_N_PER_L = Dict(
    "Danube" => 0.35,
    "Dnieper" => 0.30,
    "Kizilirmak" => 0.20,
    "Dniester" => 0.35,
    "Sakarya" => 0.30,
    "Kamchiya" => 0.35,
)

"""
    BlackSeaRiversConfig(; data_root, kw...)

River configuration for the six Black Sea rivers, read from the per-river CSVs in `directory`
(generated from the DOORS dataset when missing — see the file header).

# Fields
- `data_root`, `directory`: `directory` holds the CSVs, the Zenodo zip and its extracted files.
- `output_file`, `plot_file`: the prepared river file and its diagnostic plot.
- `year`: the typical year in the CSV file names and their day count.
- `start_date`, `stop_date`: the prepared file's coverage window.
- `search_radius`: cells an outlet may move to reach coastal water; the Danube delta and the
  Dniester liman put the stated outlets a few cells from the nearest wet cell.
- `maximum_inflow_velocity`: m/s; the Danube's ~15 000 m³/s flood peak spreads over several
  ~25 km² columns at 2e-4 rather than entering one column at 6e-4.
"""
Base.@kwdef struct BlackSeaRiversConfig <: AbstractRiverConfig
    data_root::String = fjord_data_root("blacksea")
    directory::String = joinpath(fjord_data_root("blacksea"), "Rivers")
    output_file::String = "forcing_rivers_blacksea.nc"
    plot_file::String = "forcing_rivers_blacksea.png"
    year::Int = 2005
    start_date::DateTime = DateTime(2005, 1, 1)
    stop_date::DateTime = DateTime(2006, 1, 1)
    search_radius::Int = 10
    maximum_inflow_velocity::Float64 = 2e-4
end

csv_path(config::BlackSeaRiversConfig, tracer, id) =
    joinpath(config.directory, "$(tracer)_from_$(id)_year_$(config.year).csv")

Rivers.river_locations(::BlackSeaRiversConfig) = [river.location for river in RIVERS]

# --- Stage 1: generating the CSVs from the DOORS dataset ------------------------------------------

function download_doors(config)
    flows_file = joinpath(config.directory, SOURCE_SUBDIRECTORY, "flows.csv")
    isfile(flows_file) && return nothing

    mkpath(config.directory)
    zip_path = joinpath(config.directory, ZIP_NAME)
    if !isfile(zip_path)
        @info "Downloading DOORS river fluxes from Zenodo record 15675191"
        Downloads.download(ZENODO_URL, zip_path)
    end
    isnothing(Sys.which("unzip")) && error("`unzip` is required to extract $zip_path")
    run(`unzip -o -q $zip_path -d $(config.directory)`)
    isfile(flows_file) || error("Extracting $zip_path did not produce $flows_file")
    return nothing
end

# Both DOORS CSVs are wide tables: a DateTime column, one Fortran-formatted value column per
# river (flows.csv) or per river_variable pair (concs.csv), and a trailing comma on every line.
function read_doors_table(path)
    isfile(path) || error("$path does not exist")
    lines = filter(!isempty, strip.(readlines(path)))
    header = strip.(split(first(lines), ','))
    header[1] == "DateTime" || error("Expected a DateTime first column in $path")
    names = String.(header[2:findlast(!isempty, header)])

    dates = Vector{Date}(undef, length(lines) - 1)
    values = Matrix{Float64}(undef, length(lines) - 1, length(names))
    for (row, line) in enumerate(lines[2:end])
        fields = strip.(split(line, ','))
        dates[row] = Date(replace(String(fields[1])[1:10], "/" => "-"))
        length(fields) >= 1 + length(names) || error("Short row $(row + 1) in $path")
        for column in 1:length(names)
            values[row, column] = parse(Float64, fields[1 + column])
        end
    end
    issorted(dates) || error("Dates are not increasing in $path")
    all(isfinite, values) || error("Non-finite value in $path")
    return (; dates, names, values)
end

# Day-of-year climatology of one column: `statistic` over every record sharing the calendar day,
# indexed by the day's position in a leap year so 29 February (sampled in 2012, 2016 and 2020)
# has its own entry.
function day_of_year_climatology(dates, values; statistic)
    samples = [Float64[] for _ in 1:366]
    for (date, value) in zip(dates, values)
        push!(samples[dayofyear(Date(2012, month(date), day(date)))], value)
    end
    all(!isempty, samples) || error("The source does not cover every calendar day")
    return statistic.(samples)
end

climatology_value(climatology, date) = climatology[dayofyear(Date(2012, month(date), day(date)))]

function doors_climatologies(config)
    source_directory = joinpath(config.directory, SOURCE_SUBDIRECTORY)
    flows = read_doors_table(joinpath(source_directory, "flows.csv"))
    concentrations = read_doors_table(joinpath(source_directory, "concs.csv"))
    @info "DOORS records span $(first(flows.dates)) to $(last(flows.dates)); " *
          "taking their day-of-year climatology"

    columns = Dict{String,Vector{Float64}}()
    for (column, name) in enumerate(flows.names)
        columns["flow_" * name] =
            day_of_year_climatology(flows.dates, view(flows.values, :, column); statistic = mean)
    end
    for (column, name) in enumerate(concentrations.names)
        columns[name] = day_of_year_climatology(
            concentrations.dates, view(concentrations.values, :, column); statistic = median)
    end
    return columns
end

"""
    write_river_csvs(config; overwrite = false)

Generate the per-river tracer CSVs from the DOORS climatology, into `config.directory`. An
existing file is kept — it may hold manual edits — unless `overwrite = true`; the DOORS zip is
only downloaded when a file actually has to be generated.
"""
function write_river_csvs(config::BlackSeaRiversConfig; overwrite = false)
    paths = [(river, tracer, csv_path(config, tracer, river.location.id))
             for river in RIVERS for tracer in CSV_TRACERS]
    pending = overwrite ? paths : filter(entry -> !isfile(entry[3]), paths)
    if isempty(pending)
        @info "All $(length(paths)) river CSVs exist in $(config.directory); keeping them as-is"
        return nothing
    end

    download_doors(config)
    columns = doors_climatologies(config)
    dates = Date(config.year, 1, 1) .+ Day.(0:daysinyear(config.year) - 1)

    for (river, tracer, path) in pending
        if river.location.name == "Kamchiya"
            discharge = [KAMCHIYA_MONTHLY_DISCHARGE[month(date)] for date in dates]
        else
            discharge = [climatology_value(columns["flow_" * river.dataset], date) for date in dates]
        end
        concentration(variable) =
            [climatology_value(columns["$(river.dataset)_$variable"], date) for date in dates]

        values = if tracer == "NUT"
            (concentration("NO3") .+ concentration("NH4")) .* MG_N_PER_L_TO_MMOL_N_PER_M3
        elseif tracer == "POM"
            (concentration("PON1") .+ concentration("AlgN")) .* MG_N_PER_L_TO_MMOL_N_PER_M3
        elseif tracer == "DOM"
            remainder = concentration("TotN") .- concentration("NO3") .- concentration("NH4") .-
                        concentration("PON1") .- concentration("AlgN")
            (max.(remainder, 0.0) .+ RIVER_DON_MG_N_PER_L[river.location.name]) .*
                MG_N_PER_L_TO_MMOL_N_PER_M3
        elseif tracer == "S" # PSU
            fill(RIVER_SALINITY, length(dates))
        else # T, °C
            concentration("Temp")
        end

        open(path, "w") do io
            println(io, CSV_HEADER)
            for (index, (flux, value)) in enumerate(zip(discharge, values))
                println(io, @sprintf("%d;%.6g;%.6g;%.6g", index, flux, value, flux * value))
            end
        end
    end
    @info "Generated $(length(pending)) river CSVs in $(config.directory)"
    return nothing
end

Rivers.fetch_rivers(target_grid, config::BlackSeaRiversConfig) = write_river_csvs(config)

# --- Stage 2: reading the (possibly hand-edited) CSVs ---------------------------------------------

function read_river_csv(config, tracer, id)
    path = csv_path(config, tracer, id)
    isfile(path) || error("Missing river CSV: $path. Run `fetch_rivers` / this script first.")
    table, header = readdlm(path, ';', Float64; header = true)
    strip.(header[1:2]) == ["DayOfYear", "flux_m3/s"] ||
        error("Expected the header `$CSV_HEADER` in $path")
    rows = daysinyear(config.year)
    size(table, 1) == rows && size(table, 2) >= 3 ||
        error("Expected $rows rows of at least three columns in $path")
    all(isfinite, table[:, 1:3]) || error("Non-finite day, discharge or concentration in $path")
    table[:, 1] == 1:rows || error("Column 1 must be the days 1:$rows in order in $path")
    all(>=(0), table[:, 2]) || error("Negative discharge in $path")
    return (; discharge = table[:, 2], concentration = table[:, 3])
end

# The CSV row a simulated time reads: its calendar day's position in the CSV year, with
# 29 February taking 28 February when the CSV year has no such day.
function day_index(config, time)
    date = Date(time)
    day_of_month = month(date) == 2 && day(date) == 29 && !isleapyear(config.year) ? 28 : day(date)
    return dayofyear(Date(config.year, month(date), day_of_month))
end

function Rivers.river_discharge(config::BlackSeaRiversConfig, times)
    discharge = Matrix{Float64}(undef, length(RIVERS), length(times))
    for (row, river) in enumerate(RIVERS)
        records = read_river_csv(config, first(CSV_TRACERS), river.location.id)
        discharge[row, :] = [records.discharge[day_index(config, time)] for time in times]
    end
    return discharge
end

function Rivers.river_series(config::BlackSeaRiversConfig, times)
    shape = (length(RIVERS), length(times))
    series = Dict(name => fill(value, shape) for (name, value) in CONSTANT_TRACERS)
    for tracer in CSV_TRACERS
        series[tracer] = Matrix{Float64}(undef, shape)
    end

    for (row, river) in enumerate(RIVERS)
        id = river.location.id
        reference = read_river_csv(config, first(CSV_TRACERS), id)
        for tracer in CSV_TRACERS
            records = read_river_csv(config, tracer, id)
            all(isapprox.(records.discharge, reference.discharge; rtol = 1e-6, atol = 1e-8)) ||
                error("River $id: the $tracer and $(first(CSV_TRACERS)) CSVs disagree on discharge")
            series[tracer][row, :] =
                [records.concentration[day_index(config, time)] for time in times]
        end
    end

    for (name, values) in series
        all(isfinite, values) || error("Non-finite river concentration for $name")
        name == "T" || all(>=(0), values) || error("Negative river concentration for $name")
    end
    return series
end

# --- Run as a script -----------------------------------------------------------------------------

# The run window the prepared file must span: the Black Sea setup's `start_date` and
# `stop_date`, as for the atmosphere. The CSVs are a typical year, so any window works.
const START_DATE = DateTime(2005, 1, 1)
const STOP_DATE = DateTime(2006, 1, 1)
const BATHYMETRY_FILE = "bathymetry_blacksea.nc"

function main(; config = BlackSeaRiversConfig(), coverage = (START_DATE, STOP_DATE), overwrite = false)
    bathymetry_file = joinpath(config.data_root, BATHYMETRY_FILE)
    isfile(bathymetry_file) || error("$bathymetry_file does not exist; run prepare_bathy.jl first.")
    output_file = Rivers.river_forcing_path(config)
    isfile(output_file) && !overwrite &&
        error("Output already exists: $output_file. Call main(overwrite=true) to replace it.")

    grid = ImmersedBoundaryGrid(bathymetry_file, CPU(), (7, 7, 7), Float32)
    Rivers.fetch_rivers(grid, config)
    result = Rivers.place_rivers(grid, config; coverage)
    plot_file = Plotting.plot_rivers(grid, config, result.output_file, result.mouths)

    @info "Black Sea river forcing saved to $(result.output_file)"
    @info "River plot saved to $plot_file"
    return result
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    BlackSeaRiverSources.main(overwrite = true)
end
