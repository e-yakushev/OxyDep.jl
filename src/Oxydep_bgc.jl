"""
OxyDep basic biogeochemical transformations between NUT, P, HET, DOM, POM, O2.
This file is organized: pure BGC code first, then Ci_ additions (when enabled).
"""

# P is mmol N/m3; the light model requires chlorophyll in mg/m3.
@inline OceanBioME.chlorophyll(bgc::OXYDEP, model) =
    convert(eltype(model.grid), bgc.chlorophyll_ratio) * model.tracers.P

# =====================================================================
# BGC helper functions: limiters, growth, grazing, decay (used by both modes)
# =====================================================================

# Limiting equations and switches
@inline yy(consta, value) = value^2 / (value^2 + consta^2)   # squared Michaelis–Menten
# Transition width is half the threshold, so the switch spreads smoothly with O₂ scale.
@inline F_ox(conc, threshold)    = (0.5 + 0.5 * tanh((conc - threshold) / (threshold / 1.5)))
@inline F_subox(conc, threshold) = (0.5 - 0.5 * tanh((conc - threshold) / (threshold / 1.5)))

# P
@inline LimLight(PAR, Iopt) = PAR / Iopt * exp(1.0 - PAR / Iopt)      # Steele (1962)
@inline LimN(Knut, NUT, P)  = yy(Knut, NUT / max(0.0001, P))          # NUT limitation
@inline Q₁₀(T)              = 1.88^(T / 10)                           # (не используется)
@inline LimT(T)             = exp(0.0663 * (T - 0.0))                 # Arctic, Moore 2002 / Jin 2008

# NOTE: the photosynthetic slope α is no longer multiplied in GrowthPhy
# (it is already passed through LimLight implicitly via Iopt). The α argument
# is kept in the signature only for backward compatibility with callers.
@inline GrowthPhy(Max_uptake, PAR, α, T, Knut, NUT, P, Iopt) =
    Max_uptake * LimT(T) * LimN(Knut, NUT, P) * LimLight(PAR, Iopt) * P
@inline RespPhy(r_phy_nut, P)  = r_phy_nut * P
@inline MortPhy(r_phy_pom, P)  = r_phy_pom * P
@inline ExcrPhy(r_phy_dom, P)  = r_phy_dom * P

# HET
@inline GrazPhy(r_phy_het, Kphy, P, HET) =
    r_phy_het * yy(Kphy, max(0.0, P - 0.01) / max(0.0001, HET)) * HET
@inline GrazPOM(r_pom_het, Kpom, POM, HET) =
    r_pom_het * yy(Kpom, max(0.0, POM - 0.01) / max(0.0001, HET)) * HET
@inline RespHet(r_het_nut, HET) = r_het_nut * HET
@inline MortHet(r_het_pom, HET, O₂, O2_suboxic) =
    (r_het_pom + F_subox(O₂, O2_suboxic) * 0.01 * r_het_pom) * HET

# POM
@inline POM_decay_ox(r_pom_nut_oxy, POM, O₂, O2_suboxic) =
    r_pom_nut_oxy * POM * F_ox(O₂, O2_suboxic)
@inline POM_decay_denitr(r_pom_nut_nut, POM, O₂, O2_suboxic, NUT) =
    r_pom_nut_nut * POM * F_subox(O₂, O2_suboxic) * F_ox(NUT, 0.1)
@inline Autolys(r_pom_dom, POM) = r_pom_dom * POM

# DOM
@inline DOM_decay_ox(r_dom_nut_oxy, DOM, O₂, O2_suboxic) =
    r_dom_nut_oxy * DOM * F_ox(O₂, O2_suboxic)
@inline DOM_decay_denitr(r_dom_nut_nut, DOM, O₂, O2_suboxic, NUT) =
    r_dom_nut_nut * DOM * F_subox(O₂, O2_suboxic) * F_ox(NUT, 0.1)

# =====================================================================
# Pure BGC tendency functions (active when Ci_ == false)
# =====================================================================

if !Ci_

@inline function (bgc::OXYDEP)(::Val{:NUT},
        x, y, z, t,
        NUT, P, HET, POM, DOM, O₂, T,
        PAR)

    Max_uptake   = bgc.Max_uptake
    Knut         = bgc.Knut
    α            = bgc.initial_photosynthetic_slope
    r_phy_nut    = bgc.r_phy_nut
    r_het_nut    = bgc.r_het_nut
    r_pom_nut_oxy = bgc.r_pom_nut_oxy
    r_dom_nut_oxy = bgc.r_dom_nut_oxy
    NtoN         = bgc.NtoN
    r_pom_nut_nut = bgc.r_pom_nut_nut
    O2_suboxic   = bgc.O2_suboxic
    r_dom_nut_nut = bgc.r_dom_nut_nut
    Iopt         = bgc.Iopt

    return (
        RespPhy(r_phy_nut, P) +
        RespHet(r_het_nut, HET) +
        DOM_decay_ox(r_dom_nut_oxy, DOM, O₂, O2_suboxic) +
        POM_decay_ox(r_pom_nut_oxy, POM, O₂, O2_suboxic) -
        GrowthPhy(Max_uptake, PAR, α, T, Knut, NUT, P, Iopt) -
        NtoN * (
            POM_decay_denitr(r_pom_nut_nut, POM, O₂, O2_suboxic, NUT) +
            DOM_decay_denitr(r_dom_nut_nut, DOM, O₂, O2_suboxic, NUT)
        )
    )
end

@inline function (bgc::OXYDEP)(::Val{:P},
        x, y, z, t,
        NUT, P, HET, POM, DOM, O₂, T,
        PAR)

    Max_uptake = bgc.Max_uptake
    Knut       = bgc.Knut
    α          = bgc.initial_photosynthetic_slope
    r_phy_het  = bgc.r_phy_het
    Kphy       = bgc.Kphy
    r_phy_nut  = bgc.r_phy_nut
    r_phy_pom  = bgc.r_phy_pom
    r_phy_dom  = bgc.r_phy_dom
    Iopt       = bgc.Iopt

    return (
        GrowthPhy(Max_uptake, PAR, α, T, Knut, NUT, P, Iopt) -
        GrazPhy(r_phy_het, Kphy, P, HET) - RespPhy(r_phy_nut, P) -
        MortPhy(r_phy_pom, P) - ExcrPhy(r_phy_dom, P)
    )
end

@inline function (bgc::OXYDEP)(::Val{:HET},
        x, y, z, t,
        NUT, P, HET, POM, DOM, O₂, T,
        PAR)

    r_phy_het  = bgc.r_phy_het
    Kphy       = bgc.Kphy
    r_pom_het  = bgc.r_pom_het
    Kpom       = bgc.Kpom
    r_het_nut  = bgc.r_het_nut
    r_het_pom  = bgc.r_het_pom
    Uz         = bgc.Uz
    O2_suboxic = bgc.O2_suboxic

    return (
        Uz * (GrazPhy(r_phy_het, Kphy, P, HET) + GrazPOM(r_pom_het, Kpom, POM, HET)) -
        MortHet(r_het_pom, HET, O₂, O2_suboxic) - RespHet(r_het_nut, HET)
    )
end

@inline function (bgc::OXYDEP)(::Val{:POM},
        x, y, z, t,
        NUT, P, HET, POM, DOM, O₂, T,
        PAR)

    r_phy_het     = bgc.r_phy_het
    Kphy          = bgc.Kphy
    r_pom_het     = bgc.r_pom_het
    Kpom          = bgc.Kpom
    Uz            = bgc.Uz
    Hz            = bgc.Hz
    r_phy_pom     = bgc.r_phy_pom
    r_het_pom     = bgc.r_het_pom
    r_pom_nut_oxy = bgc.r_pom_nut_oxy
    r_pom_dom     = bgc.r_pom_dom
    r_pom_nut_nut = bgc.r_pom_nut_nut
    O2_suboxic    = bgc.O2_suboxic

    return (
        (1.0 - Uz) * (1.0 - Hz) *
        (GrazPhy(r_phy_het, Kphy, P, HET) + GrazPOM(r_pom_het, Kpom, POM, HET)) +
        MortPhy(r_phy_pom, P) +
        MortHet(r_het_pom, HET, O₂, O2_suboxic) -
        POM_decay_ox(r_pom_nut_oxy, POM, O₂, O2_suboxic) -
        Autolys(r_pom_dom, POM) - GrazPOM(r_pom_het, Kpom, POM, HET) -
        POM_decay_denitr(r_pom_nut_nut, POM, O₂, O2_suboxic, NUT)
    )
end

@inline function (bgc::OXYDEP)(::Val{:DOM},
        x, y, z, t,
        NUT, P, HET, POM, DOM, O₂, T,
        PAR)

    r_phy_het     = bgc.r_phy_het
    Kphy          = bgc.Kphy
    r_pom_het     = bgc.r_pom_het
    Kpom          = bgc.Kpom
    Uz            = bgc.Uz
    Hz            = bgc.Hz
    r_phy_dom     = bgc.r_phy_dom
    r_dom_nut_oxy = bgc.r_dom_nut_oxy
    r_pom_dom     = bgc.r_pom_dom
    r_pom_nut_nut = bgc.r_pom_nut_nut
    O2_suboxic    = bgc.O2_suboxic

    return (
        (1.0 - Uz) * Hz *
        (GrazPhy(r_phy_het, Kphy, P, HET) + GrazPOM(r_pom_het, Kpom, POM, HET)) +
        ExcrPhy(r_phy_dom, P) -
        DOM_decay_ox(r_dom_nut_oxy, DOM, O₂, O2_suboxic) +
        Autolys(r_pom_dom, POM) +
        POM_decay_denitr(r_pom_nut_nut, POM, O₂, O2_suboxic, NUT)
    )
end

@inline function (bgc::OXYDEP)(::Val{:O₂},
        x, y, z, t,
        NUT, P, HET, POM, DOM, O₂, T,
        PAR)

    Max_uptake    = bgc.Max_uptake
    Knut          = bgc.Knut
    α             = bgc.initial_photosynthetic_slope
    r_phy_nut     = bgc.r_phy_nut
    r_het_nut     = bgc.r_het_nut
    r_pom_nut_oxy = bgc.r_pom_nut_oxy
    r_dom_nut_oxy = bgc.r_dom_nut_oxy
    OtoN          = bgc.OtoN
    O2_suboxic    = bgc.O2_suboxic
    Iopt          = bgc.Iopt

    return (
        -OtoN * (
            RespPhy(r_phy_nut, P) +
            RespHet(r_het_nut, HET) +
            DOM_decay_ox(r_dom_nut_oxy, DOM, O₂, O2_suboxic) +
            POM_decay_ox(r_pom_nut_oxy, POM, O₂, O2_suboxic) -
            GrowthPhy(Max_uptake, PAR, α, T, Knut, NUT, P, Iopt) +
            DOM_decay_ox(r_dom_nut_oxy, DOM, O₂, O2_suboxic) *
            F_subox(O₂, 0.5 * O2_suboxic)
        )
    )
end

end # if !Ci_

# =====================================================================
# Oxygen saturation and gas exchange
# =====================================================================

# Weiss (1970) coefficients for O2 solubility in seawater, T in Kelvin, S in PSU.
# Output of ln(O2) is in ml(STP)/L at 1 atm total pressure.
# NOTE: the previous version mixed the Weiss A and B coefficients and used
# three coefficients (B1, B2, B3) that do not belong to Weiss (1970).
# This caused O2_sat to be ~2.3x too low, so "%" = O2/O2_sat came out > 100
# everywhere, and looked "empty" wherever O2 happened to be small.
const A1 = -173.4292
const A2 =  249.6339
const A3 =  143.3483
const A4 =  -21.8492
const B1 =   -0.033096
const B2 =    0.014259
const B3 =   -0.0017
const C1 =    0.0

""" Weiss (1970) oxygen saturation in seawater.
    Returns O₂_sat in µmol/L (≈ mmol/m³), same units as the BGC O₂ tracer. """
function oxygen_saturation(T, S, P)

    T_kelvin = T + 273.15  # K

    ln_O2_sat =
        A1 +
        A2 * (100 / T_kelvin) +
        A3 * log(T_kelvin / 100) +
        A4 * (T_kelvin / 100) +
        S * (B1 + B2 * (T_kelvin / 100) + B3 * (T_kelvin / 100)^2) +
        C1 * S^2

    # exp(ln_O2_sat) → ml(STP)/L; × 44.66 → µmol/L (≈ mmol/m³)
    O2_sat = exp(ln_O2_sat) * 44.66

    # Weiss pressure correction (P in atm) — small effect, kept as-is.
    P_corr = 1.0 + P * (5.6e-6 + 2.0e-11 * P)

    return O2_sat * P_corr
end

""" Sc, Schmidt number for O2, Wanninkhof 2014 """
@inline function OxygenSchmidtNumber(T)
    return (1920.4 - 135.6 * T + 5.2122 * T^2 - 0.10939 * T^3 + 0.00093777 * T^4)
end

""" WindDependence, [mmol m-2 s-1] """
function WindDependence(windspeed)
    return 0.251 * windspeed^2.0
end

""" OxygenSeaWaterFlux, [mmol m-2 s-1] """
function OxygenSeaWaterFlux(T, S, P, O₂, windspeed)
    return (
        WindDependence(windspeed) *
        (OxygenSchmidtNumber(T) / 660.0)^(-0.5) *
        (O₂ - oxygen_saturation(T, S, P)) *
        0.24 / 86400.0
    )
end

# =====================================================================
# Conserved tracers and sinking
# =====================================================================

@inline nitrogen_flux(i, j, k, grid, advection, bgc::OXYDEP, tracers) =
    sinking_flux(i, j, k, grid, advection, Val(:POM), bgc, tracers) +
    sinking_flux(i, j, k, grid, advection, Val(:P),   bgc, tracers)
@inline conserved_tracers(::OXYDEP) = (:NUT, :P, :HET, :POM, :DOM, :O₂)
@inline sinking_tracers(bgc::OXYDEP) = keys(bgc.sinking_velocities)

# =====================================================================
# Sediment/boundary parameters
# =====================================================================

# NOTE: Trel is effectively "seconds per day" (86400), used to convert
# sediment fluxes given in mmol/m²/d into per-second tendencies.
Trel = 86400.0

# positive for flux from water to the sediments:
b_O2_ox     =   5.0   # mmol/m²/d
b_O2_subox  =  10.0
b_NUT_ox    =  -2.0
b_NUT_subox =   7.0
b_DOM_ox    =  -2.0
b_DOM_subox =  -8.0
bu          =   0.1
windspeed   =   5.0   # m/s at 10 m

function apply_sediment_config!(sed::Dict)
    haskey(sed, "O2_suboxic") && throw(ArgumentError(
        "Set O2_suboxic in [O2], not [sediment]; water and sediment use the same threshold.",
    ))
    global Trel, b_O2_ox, b_O2_subox
    global b_NUT_ox, b_NUT_subox, b_DOM_ox, b_DOM_subox, bu, windspeed
    haskey(sed, "Trel")        && (Trel        = sed["Trel"])
    haskey(sed, "b_O2_ox")     && (b_O2_ox     = sed["b_O2_ox"])
    haskey(sed, "b_O2_subox")  && (b_O2_subox  = sed["b_O2_subox"])
    haskey(sed, "b_NUT_ox")    && (b_NUT_ox    = sed["b_NUT_ox"])
    haskey(sed, "b_NUT_subox") && (b_NUT_subox = sed["b_NUT_subox"])
    haskey(sed, "b_DOM_ox")    && (b_DOM_ox    = sed["b_DOM_ox"])
    haskey(sed, "b_DOM_subox") && (b_DOM_subox = sed["b_DOM_subox"])
    haskey(sed, "bu")          && (bu          = sed["bu"])
    haskey(sed, "windspeed")   && (windspeed   = sed["windspeed"])
    nothing
end

@inline function _is_seafloor(i, j, k, grid)
    return bottommost_active_node(i, j, k, grid, Center(), Center(), Center())
end

@inline bottom_tendency(bottom, flux, tracer) =
    ifelse(bottom, convert(typeof(tracer), flux), zero(tracer))

# Sediment forcing kernels

@inline function _oxy_sediment(i, j, k, grid, clock, fields, p)
    bottom = _is_seafloor(i, j, k, grid)
    O₂ = @inbounds fields.O₂[i, j, k]
    flux = O₂ ≤ 0 ? zero(O₂) :
        -(F_ox(O₂, p.O2_suboxic) * p.b_O2_ox +
          F_subox(O₂, p.O2_suboxic) * p.b_O2_subox) *
        min(1, O₂ / p.O2_suboxic) / p.Trel
    return bottom_tendency(bottom, flux / Δzᶜᶜᶜ(i, j, k, grid), O₂)
end

@inline function _nut_sediment(i, j, k, grid, clock, fields, p)
    bottom = _is_seafloor(i, j, k, grid)
    O₂  = @inbounds fields.O₂[i, j, k]
    NUT = @inbounds fields.NUT[i, j, k]
    flux = NUT ≤ 0 ? zero(NUT) :
        -(F_ox(O₂, p.O2_suboxic) * p.b_NUT_ox +
          F_subox(O₂, p.O2_suboxic) * p.b_NUT_subox) / p.Trel
    return bottom_tendency(bottom, flux / Δzᶜᶜᶜ(i, j, k, grid), NUT)
end

@inline function _dom_sediment(i, j, k, grid, clock, fields, p)
    bottom = _is_seafloor(i, j, k, grid)
    O₂  = @inbounds fields.O₂[i, j, k]
    DOM = @inbounds fields.DOM[i, j, k]
    flux = -(F_ox(O₂, p.O2_suboxic) * p.b_DOM_ox +
             F_subox(O₂, p.O2_suboxic) * p.b_DOM_subox) / p.Trel
    # BUG FIX: был `O₂`, должен быть `DOM` (тип трассера для bottom_tendency).
    return bottom_tendency(bottom, flux / Δzᶜᶜᶜ(i, j, k, grid), DOM)
end

# Burial kernels

@inline function _P_burial(i, j, k, grid, clock, fields, p)
    bottom = _is_seafloor(i, j, k, grid)
    P = @inbounds fields.P[i, j, k]
    w = @inbounds p.w[i, j, k]
    flux = p.bu * w * P  # w < 0 (downward) → removes P
    return bottom_tendency(bottom, flux / Δzᶜᶜᶜ(i, j, k, grid), P)
end

@inline function _HET_burial(i, j, k, grid, clock, fields, p)
    bottom = _is_seafloor(i, j, k, grid)
    HET = @inbounds fields.HET[i, j, k]
    w = @inbounds p.w[i, j, k]
    flux = p.bu * w * HET
    return bottom_tendency(bottom, flux / Δzᶜᶜᶜ(i, j, k, grid), HET)
end

@inline function _POM_burial(i, j, k, grid, clock, fields, p)
    bottom = _is_seafloor(i, j, k, grid)
    POM = @inbounds fields.POM[i, j, k]
    w = @inbounds p.w[i, j, k]
    flux = p.bu * w * POM
    return bottom_tendency(bottom, flux / Δzᶜᶜᶜ(i, j, k, grid), POM)
end

# =====================================================================
# Sediment forcings assembly
# =====================================================================

function oxydep_sediment_forcings(biogeochemistry)
    bgc   = biogeochemistry.underlying_biogeochemistry
    w_P   = biogeochemical_drift_velocity(bgc, Val(:P)).w
    w_HET = biogeochemical_drift_velocity(bgc, Val(:HET)).w
    w_POM = biogeochemical_drift_velocity(bgc, Val(:POM)).w

    sed = (O2_suboxic  = Float64(bgc.O2_suboxic), Trel       = Float64(Trel),
           b_O2_ox     = Float64(b_O2_ox),        b_O2_subox  = Float64(b_O2_subox),
           b_NUT_ox    = Float64(b_NUT_ox),       b_NUT_subox = Float64(b_NUT_subox),
           b_DOM_ox    = Float64(b_DOM_ox),       b_DOM_subox = Float64(b_DOM_subox))
    bu_val = Float64(bu)

    base = (
        O₂  = DiscreteForcing(_oxy_sediment; parameters=sed),
        NUT = DiscreteForcing(_nut_sediment; parameters=sed),
        DOM = DiscreteForcing(_dom_sediment; parameters=sed),
        P   = DiscreteForcing(_P_burial;     parameters=(w=w_P,   bu=bu_val)),
        HET = DiscreteForcing(_HET_burial;   parameters=(w=w_HET, bu=bu_val)),
        POM = DiscreteForcing(_POM_burial;   parameters=(w=w_POM, bu=bu_val)),
    )

    if Ci_
        w_Ci_PHY = biogeochemical_drift_velocity(bgc, Val(:Ci_PHY)).w
        w_Ci_HET = biogeochemical_drift_velocity(bgc, Val(:Ci_HET)).w
        w_Ci_POM = biogeochemical_drift_velocity(bgc, Val(:Ci_POM)).w
        return merge(base, (
            Ci_PHY = DiscreteForcing(_Ci_PHY_burial; parameters=(w=w_Ci_PHY, bu=bu_val)),
            Ci_HET = DiscreteForcing(_Ci_HET_burial; parameters=(w=w_Ci_HET, bu=bu_val)),
            Ci_POM = DiscreteForcing(_Ci_POM_burial; parameters=(w=w_Ci_POM, bu=bu_val)),
        ))
    else
        return base
    end
end

# =====================================================================
# Boundary conditions (O₂ surface gas exchange)
# =====================================================================

function bgh_oxydep_boundary_conditions(biogeochemistry, Nz)

    Oxy_top_cond(i, j, grid, clock, fields, p) = @inbounds (OxygenSeaWaterFlux(
        fields.T[i, j, Nz],
        fields.S[i, j, Nz],
        0.0,                # surface pressure
        fields.O₂[i, j, Nz],
        p.windspeed,
    ))

    OXY_top = FluxBoundaryCondition(Oxy_top_cond;
                                    discrete_form = true,
                                    parameters = (windspeed = Float64(windspeed),))
    oxy_bcs = FieldBoundaryConditions(top = OXY_top)

    return (O₂ = oxy_bcs,)
end