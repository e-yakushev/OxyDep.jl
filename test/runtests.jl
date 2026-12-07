using Test
using Oceananigans
using Oceananigans.Architectures: on_architecture
using CUDA

const OXYDEP_CI = true
include(joinpath(@__DIR__, "..", "src", "Oxydep.jl"))
using .OXYDEPModel: OXYDEP

const CI_NAMES = (:Ci_free, :Ci_PHY, :Ci_HET, :Ci_POM, :Ci_DOM)
const TRACERS = (:T, :S, :NUT, :P, :HET, :POM, :DOM, :O₂, CI_NAMES...)

@testset "CECi instantaneous partitioning" begin
    for FT in (Float32, Float64)
        for biomass in ((0, 0, 0, 0), (1, 2, 3, 4), (-1, 2, 3, 4),
                        (100_000, 200_000, 300_000, 400_000))
            shares = OXYDEPModel.ci_shares(FT.(biomass)...)
            @test all(>=(0), shares)
            @test sum(shares) ≈ 1 atol=8eps(FT)
            partition = OXYDEPModel.ci_partition(FT(5), shares..., FT(79), FT(40), FT(10))
            @test all(>=(0), partition)
            @test sum(partition) ≈ 5 rtol=8eps(FT)
        end

        shares = OXYDEPModel.ci_shares(FT(1), FT(2), FT(3), FT(4))
        partition = OXYDEPModel.ci_partition(FT(5), shares..., FT(79), FT(40), FT(10))
        @test partition[3] / partition[2] ≈ 2 rtol=8eps(FT)
        @test partition[4] / partition[2] ≈ 3 * 40 / 79 rtol=8eps(FT)
        @test partition[5] / partition[2] ≈ 4 * 10 / 79 rtol=8eps(FT)

        saturated = OXYDEPModel.ci_shares(FT(100_000), FT(200_000), FT(300_000), FT(400_000))
        @test saturated[5] == 0
        @test saturated[1] / saturated[2] ≈ 0.5 rtol=8eps(FT)
    end

    architectures = CUDA.functional() ? ((CPU(), Float64), (GPU(), Float32)) : ((CPU(), Float64),)
    for (arch, FT) in architectures
        grid = RectilinearGrid(arch, FT; size=(2, 2, 2), extent=(10, 10, 10))
        bgc = OXYDEP(grid; Kow_bio=79.0, Kow_pom=40.0, Kow_dom=10.0,
                     sinking_speeds=(P=0.0, HET=0.0, POM=0.0, Ci_PHY=0.0, Ci_HET=0.0, Ci_POM=0.0))
        @test_throws ArgumentError OXYDEP(grid; Kow_bio=0.0)
        model = HydrostaticFreeSurfaceModel(grid; biogeochemistry=bgc, buoyancy=nothing,
                                           tracers=TRACERS, momentum_advection=nothing,
                                           tracer_advection=nothing)

        set!(model; T=10, S=30, NUT=5, P=1, HET=2, POM=3, DOM=4, O₂=200,
             Ci_free=-1, Ci_PHY=2, Ci_HET=0, Ci_POM=0, Ci_DOM=0)
        scaled = map(name -> on_architecture(CPU(), model.tracers[name])[1, 1, 1], CI_NAMES)
        @test all(>=(0), scaled)
        @test sum(scaled) ≈ 1 atol=30eps(FT)

        for timestep in (1.0, 180.0)
            set!(model; T=10, S=30, NUT=5, P=1, HET=2, POM=3, DOM=4, O₂=200,
                 Ci_free=1, Ci_PHY=0, Ci_HET=0, Ci_POM=0, Ci_DOM=0)
            for _ in 1:3
                time_step!(model, timestep)
                tracers = model.tracers
                value(name) = on_architecture(CPU(), tracers[name])[1, 1, 1]
                biomass = map(value, (:P, :HET, :POM, :DOM))
                actual = map(value, CI_NAMES)
                expected = OXYDEPModel.ci_partition(sum(actual), OXYDEPModel.ci_shares(biomass...)...,
                                                    79.0, 40.0, 10.0)
                @test biomass != (1.0, 2.0, 3.0, 4.0)
                @test sum(actual) ≈ 1 atol=30eps(FT)
                @test all(isapprox.(actual, expected; rtol=30eps(FT), atol=eps(FT)^2))
            end
        end
    end

    rates = (K_biodegrad=0.001, K_biodegrad_anae=0.001, K_hydrolysis=0.002,
             K_photolysis=0.003, q10=2.0, t_ref=20.0, t_upt_min=10.0,
             t_upt_max=32.0, Iopt=80.0, O2_suboxic=30.0)
    tendencies = OXYDEPModel.ci_perturbation(rates, 0.0, 0.0, 0.0, 0.0, 200.0,
                                             20.0, 80.0, 1.0, 0.0, 0.0, 0.0, 0.0)
    @test tendencies[1] ≈ -0.006
    @test all(iszero, tendencies[2:end])
end
