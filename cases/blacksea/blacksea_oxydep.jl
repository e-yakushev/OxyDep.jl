"""
The `blacksea.jl` hydrophysics with OxyDep biogeochemistry (NUT, P, HET, POM, DOM, O₂).

There is no interior forcing. The model reads only:

- `bathymetry_blacksea.nc` (prepare_bathy.jl; `prepare_bathymetry` checks it),
- `forcing_rivers_blacksea.nc`, the six CSV rivers plus the Bosphorus surface outflow
  (`add_rivers` with this config; the CSVs come from prepare_rivers.jl and are hand-editable),
- `atmosphere_blacksea.nc`, the JRA55-do typical year 2005 (prepare_atm.jl),

all under `fjord_data_root("blacksea")`.
OxyDep coefficients are read from `oxydep_bgc_params_BS.toml` beside this setup.

    julia --project=/home/eya/src/FjordSim.jl -m FjordSim run_simulation \\
        --config cases/blacksea/blacksea_oxydep.jl

The Bosphorus exchange is `blacksea.jl`'s (see its header): here the Marmara bottom inflow
additionally carries NUT, DOM and O₂ (`MARMARA_INFLOW_OXYDEP`) — the hypoxic Marmara lower layer —
and the biogeochemical tracers ride the same surface outflow, rivers and advection schemes as T
and S.

The initial state is set by `INITIAL_CONDITIONS_SOURCE` below: `:uniform` starts from
`blacksea.jl`'s T and S plus the uniform biogeochemical values here; `:results` starts from the
last record of the lexicographically last `.nc` file in `INITIAL_RESULTS_DIRECTORY`. Either way the
run starts on `start_date`, 1 January 2005, and repeats the typical-year cycle `BLACKSEA_LOOPS`
times.
"""

using FjordSim
using FjordSim: Simulations
using FjordSim.Configs: AbstractBiogeochemistryConfig, AbstractModelConfig
using Oceananigans.Units: days, hours
using OceanBioME.Light: TwoBandPhotosyntheticallyActiveRadiation
using OceanBioME: ScaleNegativeTracers
using Oceananigans.BoundaryConditions: FieldBoundaryConditions

include(joinpath(@__DIR__, "blacksea.jl"))
if !isdefined(@__MODULE__, :OXYDEPModel)
    include(joinpath(@__DIR__, "..", "..", "src", "Oxydep.jl"))
end
using .OXYDEPModel: OXYDEP, bgh_oxydep_boundary_conditions, oxydep_sediment_forcings

const OXYDEP_TRACERS = (:NUT, :P, :HET, :POM, :DOM, :O₂)

# What the Marmara bottom inflow carries in this run: `blacksea.jl`'s T and S plus the lower-layer
# nutrients and the hypoxic oxygen. P, HET and POM are not forced — the inflow carries none.
const MARMARA_INFLOW_OXYDEP = merge(
    MARMARA_INFLOW,
    (NUT = 10.0, DOM = 4.0, O₂ = 50.0),
)

# The initial-conditions switch: `:uniform` for the uniform state, `:results` for the last record
# (last day of the last simulated year) of the lexicographically last `.nc` file in
# `INITIAL_RESULTS_DIRECTORY`. The new run writes to `fjord_results_root("blacksea_oxydep")` in both
# cases, so archive what is there first.
INITIAL_CONDITIONS_SOURCE = :results
INITIAL_RESULTS_DIRECTORY = fjord_results_root("blacksea_oxydep_ini")

# `true` resumes the run in `fjord_results_root("blacksea_oxydep")` from its newest checkpoint,
# superseding the initial conditions above; with no checkpoint there it warns and starts fresh.
# `false` starts fresh and refuses a directory that still holds an earlier run's checkpoints.
PICKUP = false

"""
    OxyDepModel(base, tracers)

`base` — here the `BosphorusModel` wrapping the physics — with OxyDep's sediment forcing added to
the forcing and its surface condition replacing the top boundary condition of each tracer it names.
"""
struct OxyDepModel{M,T} <: AbstractModelConfig
    base::M
    tracers::T
end

struct OxyDepBiogeochemistry{P} <: AbstractBiogeochemistryConfig
    parameter_file::String
    surface_PAR::P
end

Simulations.model_tracers(model::OxyDepModel) = model.tracers

# FjordSim's forcing (the rivers and the Bosphorus inflow) stays, and OxyDep's sediment term is
# added to each tracer it names.
function oxydep_forcing(base, bgc)
    sediment = oxydep_sediment_forcings(bgc)
    combined = map(keys(sediment)) do name
        haskey(base, name) ? (base[name], sediment[name]) : sediment[name]
    end
    return merge(base, NamedTuple{keys(sediment)}(combined))
end

with_top_condition(conditions, top) = FieldBoundaryConditions(
    conditions.west, conditions.east, conditions.south, conditions.north,
    conditions.bottom, top, conditions.immersed,
)

# FjordSim's conditions stay, and OxyDep's surface condition replaces the top.
function oxydep_boundary_conditions(base, bgc, grid)
    oxydep = bgh_oxydep_boundary_conditions(bgc, grid.Nz)
    combined = map(keys(oxydep)) do name
        haskey(base, name) ? with_top_condition(base[name], oxydep[name].top) : oxydep[name]
    end
    return merge(base, NamedTuple{keys(oxydep)}(combined))
end

function Simulations.model_biogeochemistry(config::OxyDepBiogeochemistry, grid)
    light_attenuation = TwoBandPhotosyntheticallyActiveRadiation(grid, config.surface_PAR)
    # Over the six OxyDep tracers only, with `invalid_fill_value = 0` rather than `NaN`: a `NaN` in
    # one cell spreads to the whole domain within a few advection steps.
    negative_tracer_modifier = ScaleNegativeTracers(OXYDEP_TRACERS; invalid_fill_value = 0)
    return OXYDEP(
        grid,
        config.parameter_file;
        scale_negatives = false,
        modifiers = negative_tracer_modifier,
        light_attenuation_model = light_attenuation,
    )
end

function Simulations.coupled_model(
    model::OxyDepModel, grid; forcing, boundary_conditions, biogeochemistry, kwargs...,
)
    return Simulations.coupled_model(
        model.base,
        grid;
        forcing = oxydep_forcing(forcing, biogeochemistry),
        boundary_conditions = oxydep_boundary_conditions(boundary_conditions, biogeochemistry, grid),
        biogeochemistry = biogeochemistry,
        kwargs...,
    )
end

# Clear-sky PAR at the surface, W m⁻². `time` is seconds from `start_date`, 1 January, so
# day-of-year needs no offset; moving `start_date` means adding one here.
@inline function surface_PAR(longitude, latitude, time)
    day_of_year = time / days
    latitude_radians = deg2rad(latitude)
    solar_declination = deg2rad(23.44) *
                        sin(2π * (day_of_year - 81) / 365)
    solar_time = mod(time / hours + longitude / 15, 24)
    hour_angle = deg2rad(15) * (solar_time - 12)
    solar_elevation = sin(latitude_radians) * sin(solar_declination) +
                      cos(latitude_radians) * cos(solar_declination) * cos(hour_angle)
    earth_orbit_factor = 1 + 0.033 * cos(2π * (day_of_year - 3) / 365)
    return max(0, 1361 * 0.43 * 0.5 * earth_orbit_factor * solar_elevation)
end

function blacksea_oxydep(;
    architecture = :auto,
    initial_conditions_source = INITIAL_CONDITIONS_SOURCE,
    initial_results_directory = INITIAL_RESULTS_DIRECTORY,
)
    base = blacksea(; architecture)
    physics = base.model_config.base    # the CoupledHydrostaticModel inside the BosphorusModel
    run = base.run_config
    tracers = (:T, :S, OXYDEP_TRACERS...)
    # The basin-mean-like cold start: low oxygen and high DOM reflect that most of the basin's
    # volume is anoxic and DOM-rich; the surface layer ventilates within the first simulated
    # winter while the loops spin the stratification up.
    uniform_initial_conditions = merge(
        BLACKSEA_UNIFORM_INITIAL_CONDITIONS,
        (
            NUT = 6.0f0,
            P = 0.05f0,
            HET = 0.01f0,
            POM = 0.01f0,
            DOM = 110.0f0,
            :O₂ => 50.0f0,
        ),
    )
    model = CoupledHydrostaticModel(
        buoyancy = physics.buoyancy,
        closure = physics.closure,
        # Temperature's scheme for the six OxyDep tracers: upwind within three cells of a river or
        # Bosphorus column, WENO elsewhere. The river file carries NUT, POM and DOM, which make the
        # same front at a mouth as salinity does, and a tracer the NamedTuple omits would fall back
        # to the unbounded `Centered()`.
        tracer_advection = merge(
            physics.tracer_advection,
            NamedTuple{OXYDEP_TRACERS}(map(_ -> physics.tracer_advection.T, OXYDEP_TRACERS)),
        ),
        momentum_advection = physics.momentum_advection,
        tracers = tracers,
        coriolis = physics.coriolis,
        sea_ice = physics.sea_ice,
        radiative_forcing = physics.radiative_forcing,
        free_surface = physics.free_surface,
        extra_kwargs = physics.extra_kwargs,
    )
    return FjordConfig(
        grid_config = base.grid_config,
        bathymetry_config = base.bathymetry_config,
        # The same CSV rivers plus Bosphorus outflow; the file carries NUT, POM, DOM, T and S.
        river_config = base.river_config,
        boundary_data_config = nothing,
        atmosphere_config = base.atmosphere_config,
        model_config = OxyDepModel(BosphorusModel(model, MARMARA_INFLOW_OXYDEP), tracers),
        biogeochemistry_config = OxyDepBiogeochemistry(
            joinpath(@__DIR__, "oxydep_bgc_params_BS.toml"),
            surface_PAR,
        ),
        boundary_condition_configs = base.boundary_condition_configs,
        run_config = RunConfig(
            results_root = fjord_results_root("blacksea_oxydep"),
            architecture = run.architecture,
            writers = (
                SnapshotWriter(
                    name = :ocean,
                    output_file = "snapshots_ocean.nc",
                    variables = (:T, :S, :u, :v, :e, OXYDEP_TRACERS...),
                    # 5 days: a year of full-depth snapshots with the OxyDep tracers is ~9 GB
                    # per loop.
                    interval = 5days,
                    split_times = Float64[],
                    overwrite_existing = true,
                ),
                FieldSnapshotWriter(
                    name = :surface,
                    output_file = "snapshots_surface.jld2",
                    variables = (:η,),
                    interval = 6hours,
                    overwrite_existing = true,
                ),
                CheckpointWriter(interval = 30days, cleanup = true),
            ),
            callbacks = run.callbacks,
            time_stepping = run.time_stepping,
            initial_conditions = initial_conditions_for_run(
                initial_conditions_source,
                uniform_initial_conditions;
                results_directory = initial_results_directory,
            ),
            start_date = run.start_date,
            stop_date = run.stop_date,
            # One typical year per invocation, then stop; continue by pointing :results at the
            # previous run's output (INITIAL_RESULTS_DIRECTORY).
            loops = 1,
            pickup = PICKUP,
        ),
    )
end

blacksea_oxydep()
