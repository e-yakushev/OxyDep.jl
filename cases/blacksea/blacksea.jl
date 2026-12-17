# The Black Sea hydrophysics setup: a closed ~5 km basin (bathymetry_blacksea.nc,
# prepare_bathy.jl), the JRA55-do typical year 2005 as the atmosphere (prepare_atm.jl), the six
# rivers of prepare_rivers.jl, and the Bosphorus exchange with the Sea of Marmara. The OxyDep
# variant `blacksea_oxydep.jl` adds the biogeochemistry on top of this physics.
#
#   julia --project=/home/eya/src/FjordSim.jl -m FjordSim prepare_bathymetry --config blacksea.jl  # checks the file
#   julia --project=/home/eya/src/FjordSim.jl -m FjordSim add_rivers         --config blacksea.jl
#   julia --project=/home/eya/src/FjordSim.jl -m FjordSim run_simulation     --config blacksea.jl
#
# `bathymetry_blacksea.nc` and `atmosphere_blacksea.nc` are prepared by their own scripts
# (prepare_bathy.jl, prepare_atm.jl); `prepare_bathymetry` only checks the file matches the grid.
#
# --- The Bosphorus exchange ----------------------------------------------------------------------
#
# The strait itself is one carved 40 m cell at its northern entrance (`BOSPHORUS_LONGITUDE/LATITUDE`,
# the same constants prepare_bathy.jl carves it from). The two-layer exchange is represented by the
# two mechanisms FjordSim/Oceananigans provide:
#
# - The *surface outflow* is a river outlet: `BosphorusRiversConfig` wraps the six-river CSV config
#   with a seventh river whose daily discharge is minus the sum of the six rivers' discharge that
#   day minus the bottom inflow (`BOSPHORUS_INFLOW`), so the upper layer exports exactly the
#   fresh-water input plus the returned Marmara volume. A negative-discharge river in FjordSim
#   removes volume through the surface of its columns carrying the water's own values — precisely
#   the upper-layer outflow — and its mouth spreads over the columns its peak discharge needs.
#
# - The *bottom inflow* is `BosphorusModel`, a model-config wrapper whose `coupled_model` merges two
#   forcing terms into the model: a constant free-surface source of `BOSPHORUS_INFLOW` at the
#   strait cell (the volume; a hydrostatic free-surface model can only add volume through `η`), and
#   one tracer source per Marmara property in the strait cell's bottom 10 m
#   (`BOSPHORUS_INFLOW_BOTTOM` to `BOSPHORUS_INFLOW_TOP`): `Q/V · (c_Marmara − c)` — inflow `Q`
#   carrying `c_Marmara` displacing resident water, the same bounded form as FjordSim's
#   `RiverTracerSource`, which can never push the layer beyond the Marmara values. The dense salty
#   layer then spreads as a gravity current by the model's own dynamics. This setup names
#   T = 14.5 °C and S = 36 (`MARMARA_INFLOW`); the OxyDep setup adds NUT, DOM and O₂.
#
# Net volume: the outlet removes (rivers + 10000) m³/s, the η source adds 10000 m³/s back at the
# same column, so the basin's net export equals the river input and the free surface stays bounded.

using FjordSim
using FjordSim: Bathymetry, Grids, Rivers, Simulations
using FjordSim.Configs: AbstractBathymetryConfig, AbstractModelConfig, AbstractRiverConfig
using FjordSim.Rivers: RiverLocation
using Oceananigans:
    CATKEVerticalDiffusivity,
    HydrostaticSphericalCoriolis,
    SeawaterBuoyancy,
    WENO,
    WENOVectorInvariant
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid
using Oceananigans.TurbulenceClosures: HorizontalScalarBiharmonicDiffusivity
using Oceananigans.Units: days, hour, hours, minutes, second, seconds
using Adapt: Adapt
using NCDatasets
using Dates: DateTime
using SeawaterPolynomials.TEOS10: TEOS10EquationOfState
using NumericalEarth: FreezingLimitedOceanTemperature

# prepare_atm.jl defines JRA55TypicalYearConfig and its pipeline hooks; prepare_rivers.jl the
# BlackSeaRiverSources module. Both are inert when included (their work runs only as scripts).
if !isdefined(@__MODULE__, :JRA55TypicalYearConfig)
    include(joinpath(@__DIR__, "prepare_atm.jl"))
end
if !isdefined(@__MODULE__, :BlackSeaRiverSources)
    include(joinpath(@__DIR__, "prepare_rivers.jl"))
end
using .BlackSeaRiverSources: BlackSeaRiversConfig

# --- The domain, stated once (prepare_bathy.jl holds the same numbers) ----------------------------

const BLACKSEA_LONGITUDE = (27.0, 42.0)
const BLACKSEA_LATITUDE = (40.5, 47.0)
const BLACKSEA_SIZE = (240, 145)

# Must equal prepare_bathy.jl's Z_FACES; `prepare_bathymetry` checks the file against this.
blacksea_z_faces() = vcat(
    -2200.0:200.0:-800.0,
    -750.0:50.0:-600.0,
    -575.0:25.0:-300.0,
    -290.0:10.0:-200.0,
    -195.0:5.0:-20.0,
    [-15.0, -10.0, -7.5, -5.0, -3.0, -2.0, -1.0, 0.0],
)

# --- Bosphorus constants ---------------------------------------------------------------------------

# The strait cell: the same coordinates prepare_bathy.jl carves to 40 m. `bosphorus_cell` finds the
# nearest cell centre exactly as the carving does, so the two can never disagree.
const BOSPHORUS_LONGITUDE = 29.09
const BOSPHORUS_LATITUDE = 41.24

# The Marmara lower-layer inflow: volume, the layer it fills, and the water it carries. The upper
# 30 m of the 40 m strait cell belong to the surface outflow.
const BOSPHORUS_INFLOW = 10000.0        # m³/s
const BOSPHORUS_INFLOW_BOTTOM = -40.0   # m
const BOSPHORUS_INFLOW_TOP = -30.0      # m
const MARMARA_INFLOW = (T = 14.5, S = 36.0)

const BOSPHORUS_RIVER_ID = 7

function bosphorus_cell()
    centers(range, n) = [range[1] + (i - 1 // 2) * (range[2] - range[1]) / n for i in 1:n]
    i = argmin(abs.(centers(BLACKSEA_LONGITUDE, BLACKSEA_SIZE[1]) .- BOSPHORUS_LONGITUDE))
    j = argmin(abs.(centers(BLACKSEA_LATITUDE, BLACKSEA_SIZE[2]) .- BOSPHORUS_LATITUDE))
    return i, j
end

# --- Bathymetry: prepared outside the pipeline, checked against the grid --------------------------

"""
    BlackSeaBathymetryConfig

A bathymetry file prepared by `prepare_bathy.jl`, in the `lon`/`lat`/`h`/`z_faces` layout
`ImmersedBoundaryGrid` reads. `prepare_bathymetry` only checks that it matches the setup's
`EvenGrid` and that the Bosphorus cell is wet; it does not write it.
"""
Base.@kwdef mutable struct BlackSeaBathymetryConfig <: AbstractBathymetryConfig
    data_root::String
    output_file::String
    plot_file::String
end

function Bathymetry.process_bathymetry(grid_config, config::BlackSeaBathymetryConfig, boundary_data_config)
    filepath = Bathymetry.resolve_bathymetry_file(config)
    Nx, Ny, Nz = grid_config.size
    centers(range, n) = [range[1] + (i - 1 // 2) * (range[2] - range[1]) / n for i in 1:n]

    NCDataset(filepath) do ds
        size(ds["h"]) == (Nx, Ny) || error("$filepath is $(size(ds["h"])) cells, the grid ($Nx, $Ny).")
        ds["z_faces"][:] ≈ grid_config.z_faces || error("$filepath has other z_faces than the grid.")
        ds["lon"][:] ≈ centers(grid_config.longitude, Nx) && ds["lat"][:] ≈ centers(grid_config.latitude, Ny) ||
            error("$filepath covers another box than the grid's $(grid_config.longitude), $(grid_config.latitude).")
        h = coalesce.(ds["h"][:, :], 0.0)
        i, j = bosphorus_cell()
        h[i, j] <= BOSPHORUS_INFLOW_BOTTOM || error(
            "The Bosphorus cell ($i, $j) of $filepath is $(h[i, j]) m, shallower than the " *
            "$(BOSPHORUS_INFLOW_BOTTOM) m inflow layer. Re-run prepare_bathy.jl.",
        )
        @info "$filepath matches the grid: $Nx x $Ny x $Nz, $(count(<(0), h)) wet columns; " *
              "Bosphorus cell ($i, $j) at $(h[i, j]) m"
    end

    return (; output_file = filepath)
end

# --- Rivers: the six CSV rivers plus the Bosphorus surface outflow --------------------------------

"""
    BosphorusRiversConfig(base::BlackSeaRiversConfig)

`base`'s six rivers plus the Bosphorus surface outflow: a seventh river at the strait cell whose
discharge each day is `−(Σ rivers + BOSPHORUS_INFLOW)`. A negative discharge is a FjordSim outlet —
the volume leaves through the surface of its columns carrying the water's own values — so the
tracer rows appended for it are placeholders that are never read.
"""
struct BosphorusRiversConfig{B} <: AbstractRiverConfig
    base::B
    data_root::String
    output_file::String
    plot_file::String
    search_radius::Int
    maximum_inflow_velocity::Float64
    start_date::DateTime
    stop_date::DateTime
end

BosphorusRiversConfig(base::BlackSeaRiversConfig) = BosphorusRiversConfig(
    base, base.data_root, base.output_file, base.plot_file,
    base.search_radius, base.maximum_inflow_velocity, base.start_date, base.stop_date,
)

function Rivers.river_locations(config::BosphorusRiversConfig)
    return vcat(
        Rivers.river_locations(config.base),
        [RiverLocation(BOSPHORUS_RIVER_ID, "Bosphorus outflow", BOSPHORUS_LONGITUDE, BOSPHORUS_LATITUDE)],
    )
end

Rivers.fetch_rivers(target_grid, config::BosphorusRiversConfig) =
    Rivers.fetch_rivers(target_grid, config.base)

function Rivers.river_discharge(config::BosphorusRiversConfig, times)
    rivers = Rivers.river_discharge(config.base, times)
    outflow = -(sum(rivers; dims = 1) .+ BOSPHORUS_INFLOW)
    return vcat(rivers, outflow)
end

function Rivers.river_series(config::BosphorusRiversConfig, times)
    series = Rivers.river_series(config.base, times)
    # The outlet's values are never used (see the struct docstring) but must be finite.
    return Dict(name => vcat(values, zeros(1, length(times))) for (name, values) in series)
end

# --- The Bosphorus bottom inflow as model forcing --------------------------------------------------

"""
    BosphorusSurfaceInflow(base, i, j, rate)

The free-surface forcing with the Marmara inflow added: `base` (the rivers' `RiverInflow`) plus a
constant `rate` m/s at the strait cell — `BOSPHORUS_INFLOW` over the cell's area. One callable
rather than a tuple because the split-explicit solver calls `forcing.η` directly.
"""
struct BosphorusSurfaceInflow{F,FT}
    base::F
    i::Int
    j::Int
    rate::FT
end

Adapt.adapt_structure(to, forcing::BosphorusSurfaceInflow) =
    BosphorusSurfaceInflow(Adapt.adapt(to, forcing.base), forcing.i, forcing.j, forcing.rate)

@inline function (forcing::BosphorusSurfaceInflow)(i, j, k, grid, clock, fields)
    return forcing.base(i, j, k, grid, clock, fields) +
           ifelse((i == forcing.i) & (j == forcing.j), forcing.rate, zero(grid))
end

"""
    MarmaraSource(i, j, k_bottom, k_top, rate, value, field_name)

One tracer's Marmara inflow in the strait cell's bottom layer: `rate (value − c)` for cells
`k_bottom ≤ k ≤ k_top` of column `(i, j)`, zero elsewhere. `rate` is `Q / V_layer`, so the term is
the inflow `Q` carrying `value` displacing the resident water — `RiverTracerSource`'s form, bounded
by `value`.
"""
struct MarmaraSource{FT,N}
    i::Int
    j::Int
    k_bottom::Int
    k_top::Int
    rate::FT
    value::FT
    field_name::N
end

@inline function (source::MarmaraSource)(i, j, k, grid, clock, fields)
    value = @inbounds fields[i, j, k, source.field_name]
    inside = (i == source.i) & (j == source.j) & (source.k_bottom <= k) & (k <= source.k_top)
    return ifelse(inside, source.rate * (source.value - value), zero(grid))
end

"""
    BosphorusModel(base, inflow_values)

`base`, a `CoupledHydrostaticModel`, with the Bosphorus bottom inflow merged into its forcing:
the η source and one `MarmaraSource` per property in `inflow_values`, appended to whatever forcing
the tracer already carries (the rivers').
"""
struct BosphorusModel{M,V} <: AbstractModelConfig
    base::M
    inflow_values::V
end

Simulations.model_tracers(model::BosphorusModel) = Simulations.model_tracers(model.base)

function Simulations.coupled_model(model::BosphorusModel, grid; forcing, kwargs...)
    return Simulations.coupled_model(
        model.base, grid;
        forcing = add_bosphorus_inflow(forcing, grid, model.inflow_values),
        kwargs...,
    )
end

"""
    add_bosphorus_inflow(forcing, grid, inflow_values)

`forcing` with the Bosphorus bottom inflow added — see `BosphorusModel`. The cell area is computed
analytically from the domain constants and the grid's radius, because the grid may live on the GPU.
"""
function add_bosphorus_inflow(forcing, grid, inflow_values)
    haskey(forcing, :η) || error(
        "The Bosphorus inflow extends the rivers' free-surface forcing, but there is none: " *
        "the setup must name a river config.",
    )
    FT = eltype(grid)
    i, j = bosphorus_cell()

    Δλ = (BLACKSEA_LONGITUDE[2] - BLACKSEA_LONGITUDE[1]) / BLACKSEA_SIZE[1]
    Δφ = (BLACKSEA_LATITUDE[2] - BLACKSEA_LATITUDE[1]) / BLACKSEA_SIZE[2]
    south = BLACKSEA_LATITUDE[1] + (j - 1) * Δφ
    underlying = grid isa ImmersedBoundaryGrid ? grid.underlying_grid : grid
    area = deg2rad(Δλ) * underlying.radius^2 * (sind(south + Δφ) - sind(south))

    faces = blacksea_z_faces()
    k_bottom = findfirst(≈(BOSPHORUS_INFLOW_BOTTOM), faces)
    k_above = findfirst(≈(BOSPHORUS_INFLOW_TOP), faces)
    (isnothing(k_bottom) || isnothing(k_above)) && error(
        "The inflow layer $(BOSPHORUS_INFLOW_BOTTOM) to $(BOSPHORUS_INFLOW_TOP) m does not lie on z faces",
    )
    k_top = k_above - 1
    layer_volume = area * (BOSPHORUS_INFLOW_TOP - BOSPHORUS_INFLOW_BOTTOM)

    @info "Bosphorus inflow at cell ($i, $j), k = $k_bottom:$k_top: " *
          "$(BOSPHORUS_INFLOW) m³/s over $(round(area / 1e6; sigdigits = 3)) km², " *
          "layer turnover $(round(layer_volume / BOSPHORUS_INFLOW / 3600; sigdigits = 3)) h"

    sources = map(keys(inflow_values)) do name
        source = MarmaraSource(
            i, j, k_bottom, k_top,
            convert(FT, BOSPHORUS_INFLOW / layer_volume),
            convert(FT, inflow_values[name]),
            Val(name),
        )
        return name => haskey(forcing, name) ? (forcing[name], source) : source
    end

    η = BosphorusSurfaceInflow(forcing.η, i, j, convert(FT, BOSPHORUS_INFLOW / area))
    return merge(forcing, (; η, sources...))
end

# --- Initial conditions ----------------------------------------------------------------------------

# A cold-start state: winter surface temperature and a basin-mean salinity. The Bosphorus inflow
# and the rivers build the haline stratification from here; a multi-year spin-up (`loops`) is what
# brings the halocline in. The OxyDep setup adds its own uniform biogeochemical values.
const BLACKSEA_UNIFORM_INITIAL_CONDITIONS = (
    T = 8.5f0,
    S = 22.0f0,
    u = 0f0,
    v = 0f0,
)

"""
    initial_conditions_for_run(source, uniform; results_directory)

`uniform` for `source == :uniform`. For `source == :results`, a `FromResults` of the
lexicographically last `.nc` file in `results_directory`.
"""
function initial_conditions_for_run(source, uniform; results_directory)
    source == :uniform && return uniform
    source == :results || error(
        "initial_conditions_source must be :uniform or :results, got $(repr(source))",
    )

    isdir(results_directory) || error(
        "No results directory $results_directory; run the first year before selecting :results.",
    )
    netcdf_files = sort(filter(
        name -> endswith(name, ".nc") && isfile(joinpath(results_directory, name)),
        readdir(results_directory),
    ))
    isempty(netcdf_files) && error(
        "No .nc files found in $results_directory. " *
        "Run the first year before selecting :results.",
    )
    return FromResults(joinpath(results_directory, last(netcdf_files)))
end

# How many times the typical year repeats. The forcing is a climatological cycle, so looping it is
# the spin-up; raise it for a longer one. The prepared files cover one cycle and every reader wraps.
const BLACKSEA_LOOPS = 5

"""
    blacksea(;
        architecture = :auto,
        initial_conditions_source = :uniform,
        initial_results_directory = fjord_results_root("blacksea_init"),
        pickup = false,
    )

Black Sea hydrophysics for the typical year 2005 on the 240 x 145 x 77 grid of
`bathymetry_blacksea.nc` (~5 km cells, closed basin). The rivers and the Bosphorus exchange are
described at the top of this file; the atmosphere is the JRA55-do typical year. The run repeats
the yearly cycle `BLACKSEA_LOOPS` times. `blacksea_oxydep.jl` adds OxyDep on top of this physics.
"""
function blacksea(;
    architecture = :auto,
    initial_conditions_source = :uniform,
    initial_results_directory = fjord_results_root("blacksea_init"),
    pickup = false,
)
    data_root = fjord_data_root("blacksea")
    FT = Float32

    return FjordConfig(
        grid_config = EvenGrid(
            size      = (BLACKSEA_SIZE[1], BLACKSEA_SIZE[2], length(blacksea_z_faces()) - 1),
            halo      = (7, 7, 7),
            longitude = BLACKSEA_LONGITUDE,
            latitude  = BLACKSEA_LATITUDE,
            z_faces   = blacksea_z_faces(),
            float_type = FT,
        ),
        bathymetry_config = BlackSeaBathymetryConfig(
            data_root   = data_root,
            output_file = "bathymetry_blacksea.nc",
            plot_file   = "bathymetry_blacksea.png",
        ),
        river_config = BosphorusRiversConfig(BlackSeaRiversConfig()),
        # The basin is closed: no boundary data config, every lateral boundary a wall.
        boundary_data_config = nothing,
        atmosphere_config = JRA55TypicalYearConfig(data_root = data_root),
        model_config = BosphorusModel(
            CoupledHydrostaticModel(
                buoyancy = SeawaterBuoyancy(FT, equation_of_state = TEOS10EquationOfState(FT)),
                closure = (
                    CATKEVerticalDiffusivity(FT; minimum_tke = 9e-7, maximum_tracer_diffusivity = 1e-3),
                    #CATKEVerticalDiffusivity(FT; minimum_tke = 1e-6, maximum_tracer_diffusivity = 1e-3),
                    # Grid-scale noise control for 5 km cells: Oslofjord's 2e4 m⁴ s⁻¹ at 193 m
                    # scaled by (5000/193)⁴ ≈ 4.5e5 and rounded down — a ~90 min e-folding of the
                    # 2Δx mode, explicit limit Δt ≤ Δx⁴/32ν₄ ≈ 1900 s, above `max_time_step`.
                    # κ = 0: biharmonic tracer diffusion overshoots at fronts.
                    HorizontalScalarBiharmonicDiffusivity(FT; ν = 1e10, κ = 0),
                ),
                # T and S upwinded within three cells of the river and Bosphorus columns, so no
                # face reconstructs across a mouth's front; salinity bounded to (0, 40), inside
                # which the 36 Marmara inflow stays. `e` is CATKE's TKE, bounded positive: an
                # unbounded WENO undershoot makes it negative in tens of thousands of cells within
                # weeks, and CATKE's e^(3/2) dissipation is a GPU DomainError on the first one.
                tracer_advection = (
                    T = RiverMouthAdvection(interior = WENO(FT), width_cells = 3, narrow_cells = false),
                    S = RiverMouthAdvection(interior = WENO(FT; bounds = (0, 40)), width_cells = 3, narrow_cells = false),
                    e = WENO(FT; bounds = (0, 10)),
                ),
                momentum_advection = WENOVectorInvariant(FT),
                tracers = (:T, :S),
                coriolis = HydrostaticSphericalCoriolis(FT),
                # The NW shelf freezes in cold winters.
                sea_ice = FreezingLimitedOceanTemperature(FT),
                radiative_forcing = nothing,
                free_surface = SplitExplicitFreeSurfaceConfig(cfl = 0.7),
                extra_kwargs = (;),
            ),
            MARMARA_INFLOW,
        ),
        boundary_condition_configs = (
            AirSeaFluxes(),
            QuadraticBottomDrag(coefficient = 0.003),
        ),
        run_config = RunConfig(
            results_root = fjord_results_root("blacksea"),
            architecture = architecture,
            writers = (
                SnapshotWriter(
                    name               = :ocean,
                    output_file        = "snapshots_ocean.nc",
                    variables          = (:T, :S, :u, :v, :e),
                    # 5 days: a year of full-depth 240 x 145 x 77 snapshots is ~4 GB per loop.
                    interval           = 5days,
                    split_times        = Float64[],
                    overwrite_existing = true,
                ),
                FieldSnapshotWriter(
                    name               = :surface,
                    output_file        = "snapshots_surface.jld2",
                    variables          = (:η,),
                    interval           = 6hours,
                    overwrite_existing = true,
                ),
                CheckpointWriter(interval = 1days, cleanup = true),
            ),
            callbacks = (ProgressCallback(name = :progress, interval = 24hours, report = progress),),
            time_stepping = AdaptiveTimeStep(
                initial_time_step    = 10seconds,
                cfl                  = 0.2,
                # The wizard sizes Δt from horizontal advection alone, but the stiff limit here is
                # the steep salinity front over the 1 m top cells at the river mouths and the
                # Bosphorus strait: once currents calm near day 50 and Δt reached 5.7 min, one such
                # cell's salinity overshot below -32, which faults TEOS10's √(S + 32) on the GPU
                # (a DomainError). The run was stable at Δt ≤ 4.6 min, so cap well below that.
                max_time_step        = 4minutes, #2.5minutes,
                max_time_step_change = 1.01,
            ),
            initial_conditions = initial_conditions_for_run(
                initial_conditions_source,
                BLACKSEA_UNIFORM_INITIAL_CONDITIONS;
                results_directory = initial_results_directory,
            ),
            # The typical year: 2005 is not a leap year, so 365 days lands on midnight, and every
            # loop replays the same forcing cycle.
            start_date = DateTime(2005, 1, 1),
            stop_date  = DateTime(2006, 1, 1),
            loops      = BLACKSEA_LOOPS,
            pickup     = pickup,
        ),
    )
end

blacksea(architecture = :cpu, pickup = true)
