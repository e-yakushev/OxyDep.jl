"""
Chemical-Equilibrium contaminant transformations (CECi), ported from the FABM module
`fabm_niva_brom_partit` (E. Yakushev).

This is a drop-in alternative to `Oxydep_Ci.jl`: it carries the same five Ci tracers
(Ci_free, Ci_PHY, Ci_HET, Ci_POM, Ci_DOM) and the same Ci-aware BGC tendencies, but it
redistributes the Ci tracers at partitioning equilibrium instead of routing them along the
organic-matter flows.  Each model state update repartitions the total contaminant across
the free dissolved form and the biota/POM/DOM forms using the current biomass and
octanol-water coefficients.  It runs after the configured state modifiers, at initialization,
after each timestep, and at intermediate model state updates. This instantaneous redistribution
is independent of the timestep; biodegradation, hydrolysis and photolysis remain continuous
tendencies.
The mineral/clay form (Ci_miner) of the Fortran module is dropped, OXYDEP having no clay variable.

To use this file in place of `Oxydep_Ci.jl`, the OXYDEP struct (its Ci_ branch), the
constructor, `adapt_structure` and the TOML loader must additionally provide these fields,
the rate constants in 1/s (divide the 1/day values by `day`, as the loader does for the
other rates):

    Kow_bio, Kow_pom, Kow_dom          # positive, finite partitioning coefficients (-)
    K_biodegrad, K_biodegrad_anae      # biodegradation rate, oxic / anaerobic (1/s)
    K_hydrolysis, K_photolysis         # hydrolysis / photolysis rate (1/s)
    q10, t_ref, t_upt_min, t_upt_max   # Q10 temperature-dependence parameters

`Iopt` and `O2_suboxic` are already OXYDEP struct fields and are reused here.
"""

####################################################################
# CECi: partitioning helpers
####################################################################

# coeff. to transfer organic matter (µmol/l N) -> (g DryWeight/l).
# Fortran: `real(rk) :: uMn2lip=0.0084`.
const uMn2lip = 0.0084

# Fortran `thr_l(threshold_value,var_conc,koef) = 0.5 - 0.5*tanh((var_conc-threshold)*koef)`:
# a smooth low-pass switch, ~1 below the threshold and ~0 above it. Used with koef = 1 to
# gate the anaerobic biodegradation term on O₂ (see ci_perturbation).
@inline ci_thr_l(threshold, value, koef) = 0.5 - 0.5 * tanh((value - threshold) * koef)

# Volume (as weight fraction of 1 l of water) occupied by each partitioning medium.
# Fortran assumes organic matter has the density of water (1 g = 1 ml) and works in weight
# units: `sha_xxx = uMn2lip/1000. * <biomass>` (g -> kg via /1000), guarded to 0 when the
# biomass is non-positive. Mapping of the Fortran biomass sums to OXYDEP tracers:
#   sha_phy : Fortran Phy+Baae+Bhae+Baan+Bhan  -> OXYDEP P (P already aggregates
#             phytoplankton and bacteria; OXYDEP has no separate bacteria tracers)
#   sha_het : Fortran Het                      -> OXYDEP HET
#   sha_pom : Fortran POML+POMR                -> OXYDEP POM (no labile/refractory split)
#   sha_dom : Fortran DOML+DOMR               -> OXYDEP DOM (no labile/refractory split)
# If organic shares exceed the available volume, normalize them to sum to one.
# The total of all shares is one up to floating-point rounding.
@inline function ci_shares(P, HET, POM, DOM)
    c = convert(typeof(P), uMn2lip / 1000)
    sha_phy = c * max(zero(P), P)
    sha_het = c * max(zero(HET), HET)
    sha_pom = c * max(zero(POM), POM)
    sha_dom = c * max(zero(DOM), DOM)
    scale = max(one(sha_phy), sha_phy + sha_het + sha_pom + sha_dom)
    sha_phy /= scale
    sha_het /= scale
    sha_pom /= scale
    sha_dom /= scale
    sha_free = ifelse(scale > one(scale), zero(sha_phy),
                      max(zero(sha_phy), one(sha_phy) - (sha_phy + sha_het + sha_pom + sha_dom)))
    return sha_phy, sha_het, sha_pom, sha_dom, sha_free
end

# Partition the total contaminant across the forms using the shares and the Kow coefficients.
# Direct weights also work when the free-water share is zero.
@inline function ci_partition(Ci_total, sha_phy, sha_het, sha_pom, sha_dom, sha_free,
        Kow_bio, Kow_pom, Kow_dom)
    w_phy = Kow_bio * sha_phy
    w_het = Kow_bio * sha_het
    w_pom = Kow_pom * sha_pom
    w_dom = Kow_dom * sha_dom
    denom = sha_free + w_phy + w_het + w_pom + w_dom
    pol_free = Ci_total * (sha_free / denom)
    pol_phy = Ci_total * (w_phy / denom)
    pol_het = Ci_total * (w_het / denom)
    pol_pom = Ci_total * (w_pom / denom)
    pol_dom = Ci_total * (w_dom / denom)
    return pol_free, pol_phy, pol_het, pol_pom, pol_dom
end

function update_biogeochemical_state!(model, bgc::OXYDEP)
    tracers = model.tracers
    biomass = (; tracers.P, tracers.HET, tracers.POM, tracers.DOM)
    contaminant = (; tracers.Ci_free, tracers.Ci_PHY, tracers.Ci_HET, tracers.Ci_POM, tracers.Ci_DOM)
    grid = model.grid

    synchronize_communication!(values(contaminant))
    launch!(architecture(grid), grid, :xyz, _equilibrate_ci!,
            grid, biomass, contaminant, bgc.Kow_bio, bgc.Kow_pom, bgc.Kow_dom)
    fill_halo_regions!(contaminant, model.clock, fields(model))
    return nothing
end

@kernel function _equilibrate_ci!(grid, biomass, contaminant, Kow_bio, Kow_pom, Kow_dom)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        Ci_free = contaminant.Ci_free[i, j, k]
        Ci_phy = contaminant.Ci_PHY[i, j, k]
        Ci_het = contaminant.Ci_HET[i, j, k]
        Ci_pom = contaminant.Ci_POM[i, j, k]
        Ci_dom = contaminant.Ci_DOM[i, j, k]
        total = Ci_free + Ci_phy + Ci_het + Ci_pom + Ci_dom
        shares = ci_shares(biomass.P[i, j, k], biomass.HET[i, j, k],
                           biomass.POM[i, j, k], biomass.DOM[i, j, k])
        pol_free, pol_phy, pol_het, pol_pom, pol_dom =
            ci_partition(total, shares..., Kow_bio, Kow_pom, Kow_dom)
        solid = immersed_cell(i, j, k, grid)
        contaminant.Ci_free[i, j, k] = ifelse(solid, Ci_free, pol_free)
        contaminant.Ci_PHY[i, j, k] = ifelse(solid, Ci_phy, pol_phy)
        contaminant.Ci_HET[i, j, k] = ifelse(solid, Ci_het, pol_het)
        contaminant.Ci_POM[i, j, k] = ifelse(solid, Ci_pom, pol_pom)
        contaminant.Ci_DOM[i, j, k] = ifelse(solid, Ci_dom, pol_dom)
    end
end

# Q10 temperature factor for the decomposition rates (modified from Blackford et al., 2006).
# Fortran:
#   f_t = (q10**((temp-t_upt_min)/10) - q10**((temp-t_upt_max)/3))
#        /(q10**((t_ref-t_upt_min)/10) - q10**((t_ref-t_upt_max)/3))
@inline ci_f_t(T, q10, t_ref, t_upt_min, t_upt_max) =
    (q10^((T - t_upt_min) / 10.0) - q10^((T - t_upt_max) / 3.0)) /
    (q10^((t_ref - t_upt_min) / 10.0) - q10^((t_ref - t_upt_max) / 3.0))

# Continuous biodegradation / hydrolysis / photolysis tendencies. Partitioning is performed
# separately by update_biogeochemical_state! on the current tracer concentrations.
# Fortran local `Iz` (local photosynthetically active radiation) maps to OXYDEP `PAR`.
@inline function ci_perturbation(bgc, P, HET, POM, DOM, O₂, T, PAR,
        Ci_free, Ci_PHY, Ci_HET, Ci_POM, Ci_DOM)

    K_biodegrad = bgc.K_biodegrad
    K_biodegrad_anae = bgc.K_biodegrad_anae
    K_hydrolysis = bgc.K_hydrolysis
    K_photolysis = bgc.K_photolysis
    q10 = bgc.q10
    t_ref = bgc.t_ref
    t_upt_min = bgc.t_upt_min
    t_upt_max = bgc.t_upt_max
    Iopt = bgc.Iopt
    O2_suboxic = bgc.O2_suboxic

    f_t = ci_f_t(T, q10, t_ref, t_upt_min, t_upt_max)
    # Fortran:
    #   spec_rate_biodegrad  = K_biodegrad - (K_biodegrad - K_biodegrad_anae)*thr_l(O2_suboxic,O2,1)*f_t
    #   spec_rate_photolysis = K_photolysis * Iz/Iopt * exp(1 - Iz/Iopt) * f_t
    #   spec_rate_hydrolysis = K_hydrolysis * f_t
    # Note (faithful to the Fortran): f_t multiplies only the anaerobic correction of the
    # biodegradation rate, not the whole K_biodegrad term.
    spec_rate_biodegrad = K_biodegrad -
        (K_biodegrad - K_biodegrad_anae) * ci_thr_l(O2_suboxic, O₂, 1.0) * f_t
    spec_rate_photolysis = K_photolysis * PAR / Iopt * exp(1.0 - PAR / Iopt) * f_t
    spec_rate_hydrolysis = K_hydrolysis * f_t

    dCi_free = -Ci_free * (spec_rate_biodegrad + spec_rate_photolysis + spec_rate_hydrolysis)
    dCi_phy = -Ci_PHY * spec_rate_biodegrad
    dCi_het = -Ci_HET * spec_rate_biodegrad
    dCi_pom = -Ci_POM * spec_rate_biodegrad
    dCi_dom = -Ci_DOM * (spec_rate_biodegrad + spec_rate_photolysis)

    return dCi_free, dCi_phy, dCi_het, dCi_pom, dCi_dom
end

####################################################################
# CECi: Ci-aware BGC tendency functions (NUT, P, HET, POM, DOM, O₂)
# These replace the pure BGC tendency functions when Ci_ == true.
# They are copied verbatim from Oxydep_Ci.jl (the BGC dynamics are unchanged by the port);
# the Ci tracers appear in the signature but are not used here.
####################################################################

@inline function (bgc::OXYDEP)(::Val{:NUT},
        x, y, z, t,
        NUT, P, HET, POM, DOM, O₂, T,
        Ci_free, Ci_PHY, Ci_HET, Ci_POM, Ci_DOM, PAR)

    Max_uptake = bgc.Max_uptake
    Knut = bgc.Knut
    α = bgc.initial_photosynthetic_slope
    r_phy_nut = bgc.r_phy_nut
    r_het_nut = bgc.r_het_nut
    r_pom_nut_oxy = bgc.r_pom_nut_oxy
    r_dom_nut_oxy = bgc.r_dom_nut_oxy
    NtoN = bgc.NtoN
    r_pom_nut_nut = bgc.r_pom_nut_nut
    O2_suboxic = bgc.O2_suboxic
    r_dom_nut_nut = bgc.r_dom_nut_nut
    Iopt = bgc.Iopt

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
    # Denitrification of POM and DOM leads to decrease of NUT (i.e. NOx)
end

@inline function (bgc::OXYDEP)(::Val{:P},
        x, y, z, t,
        NUT, P, HET, POM, DOM, O₂, T,
        Ci_free, Ci_PHY, Ci_HET, Ci_POM, Ci_DOM, PAR)

    Max_uptake = bgc.Max_uptake
    Knut = bgc.Knut
    α = bgc.initial_photosynthetic_slope
    r_phy_het = bgc.r_phy_het
    Kphy = bgc.Kphy
    r_phy_nut = bgc.r_phy_nut
    r_phy_pom = bgc.r_phy_pom
    r_phy_dom = bgc.r_phy_dom
    Iopt = bgc.Iopt

    return (
        GrowthPhy(Max_uptake, PAR, α, T, Knut, NUT, P, Iopt) -
        GrazPhy(r_phy_het, Kphy, P, HET) - RespPhy(r_phy_nut, P) - MortPhy(r_phy_pom, P) -
        ExcrPhy(r_phy_dom, P)
    )
end

@inline function (bgc::OXYDEP)(::Val{:HET},
        x, y, z, t,
        NUT, P, HET, POM, DOM, O₂, T,
        Ci_free, Ci_PHY, Ci_HET, Ci_POM, Ci_DOM, PAR)

    r_phy_het = bgc.r_phy_het
    Kphy = bgc.Kphy
    r_pom_het = bgc.r_pom_het
    Kpom = bgc.Kpom
    r_het_nut = bgc.r_het_nut
    r_het_pom = bgc.r_het_pom
    Uz = bgc.Uz
    O2_suboxic = bgc.O2_suboxic

    return (
        Uz * (GrazPhy(r_phy_het, Kphy, P, HET) + GrazPOM(r_pom_het, Kpom, POM, HET)) -
        MortHet(r_het_pom, HET, O₂, O2_suboxic) - RespHet(r_het_nut, HET)
    )
end

@inline function (bgc::OXYDEP)(::Val{:POM},
        x, y, z, t,
        NUT, P, HET, POM, DOM, O₂, T,
        Ci_free, Ci_PHY, Ci_HET, Ci_POM, Ci_DOM, PAR)

    r_phy_het = bgc.r_phy_het
    Kphy = bgc.Kphy
    r_pom_het = bgc.r_pom_het
    Kpom = bgc.Kpom
    Uz = bgc.Uz
    Hz = bgc.Hz
    r_phy_pom = bgc.r_phy_pom
    r_het_pom = bgc.r_het_pom
    r_pom_nut_oxy = bgc.r_pom_nut_oxy
    r_pom_dom = bgc.r_pom_dom
    r_pom_nut_nut = bgc.r_pom_nut_nut
    O2_suboxic = bgc.O2_suboxic

    return (
        (1.0 - Uz) *
        (1.0 - Hz) *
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
        Ci_free, Ci_PHY, Ci_HET, Ci_POM, Ci_DOM, PAR)

    r_phy_het = bgc.r_phy_het
    Kphy = bgc.Kphy
    r_pom_het = bgc.r_pom_het
    Kpom = bgc.Kpom
    Uz = bgc.Uz
    Hz = bgc.Hz
    r_phy_dom = bgc.r_phy_dom
    r_dom_nut_oxy = bgc.r_dom_nut_oxy
    r_pom_dom = bgc.r_pom_dom
    r_pom_nut_nut = bgc.r_pom_nut_nut
    O2_suboxic = bgc.O2_suboxic

    return (
        (1.0 - Uz) *
        Hz *
        (GrazPhy(r_phy_het, Kphy, P, HET) + GrazPOM(r_pom_het, Kpom, POM, HET)) +
        ExcrPhy(r_phy_dom, P) - 
        DOM_decay_ox(r_dom_nut_oxy, DOM, O₂, O2_suboxic)  +
        Autolys(r_pom_dom, POM) +
        POM_decay_denitr(r_pom_nut_nut, POM, O₂, O2_suboxic, NUT)
    )
    # Denitrification of "real DOM" into NH4 (DOM_decay_denitr) will not change state variable DOM
end

@inline function (bgc::OXYDEP)(::Val{:O₂},
        x, y, z, t,
        NUT, P, HET, POM, DOM, O₂, T,
        Ci_free, Ci_PHY, Ci_HET, Ci_POM, Ci_DOM, PAR)

    Max_uptake = bgc.Max_uptake
    Knut = bgc.Knut
    α = bgc.initial_photosynthetic_slope
    r_phy_nut = bgc.r_phy_nut
    r_het_nut = bgc.r_het_nut
    r_pom_nut_oxy = bgc.r_pom_nut_oxy
    r_dom_nut_oxy = bgc.r_dom_nut_oxy
    OtoN = bgc.OtoN
    O2_suboxic = bgc.O2_suboxic
    Iopt = bgc.Iopt

    return (
        -OtoN * (
            RespPhy(r_phy_nut, P) +
            RespHet(r_het_nut, HET) +
            DOM_decay_ox(r_dom_nut_oxy, DOM, O₂, O2_suboxic) +
            POM_decay_ox(r_pom_nut_oxy, POM, O₂, O2_suboxic) -
            GrowthPhy(Max_uptake, PAR, α, T, Knut, NUT, P, Iopt) + 
            DOM_decay_ox(r_dom_nut_oxy, DOM, O₂, O2_suboxic) * 
            (F_subox(O₂, O2_suboxic))
        )
    )
    # (POM_decay_denitr + DOM_decay_denitr) & !denitrification doesn't change oxygen
    # (DOM_decay_ox(r_dom_nut_oxy, DOM, O₂, O2_suboxic) *(F_subox) !additional consumption of O₂ due to oxidation of reduced froms of S,Mn,Fe etc.
    # in suboxic conditions (F_subox) equals consumption for NH4 oxidation (Yakushev et al, 2008)

end

####################################################################
# CECi: Ci tracer tendency functions (Ci_free, Ci_PHY, Ci_HET, Ci_POM, Ci_DOM)
# Biodegradation / hydrolysis / photolysis.
# Each method calls the shared ci_perturbation and returns its own component of the
# returned tuple: [1]=Ci_free, [2]=Ci_PHY, [3]=Ci_HET, [4]=Ci_POM, [5]=Ci_DOM, matching
# the order of dCi_free, dCi_phy, dCi_het, dCi_pom, dCi_dom in ci_perturbation.
####################################################################

@inline function (bgc::OXYDEP)(::Val{:Ci_free},
        x, y, z, t,
        NUT, P, HET, POM, DOM, O₂, T,
        Ci_free, Ci_PHY, Ci_HET, Ci_POM, Ci_DOM, PAR)
    return ci_perturbation(bgc, P, HET, POM, DOM, O₂, T, PAR,
        Ci_free, Ci_PHY, Ci_HET, Ci_POM, Ci_DOM)[1]
end

@inline function (bgc::OXYDEP)(::Val{:Ci_PHY},
        x, y, z, t,
        NUT, P, HET, POM, DOM, O₂, T,
        Ci_free, Ci_PHY, Ci_HET, Ci_POM, Ci_DOM, PAR)
    return ci_perturbation(bgc, P, HET, POM, DOM, O₂, T, PAR,
        Ci_free, Ci_PHY, Ci_HET, Ci_POM, Ci_DOM)[2]
end

@inline function (bgc::OXYDEP)(::Val{:Ci_HET},
        x, y, z, t,
        NUT, P, HET, POM, DOM, O₂, T,
        Ci_free, Ci_PHY, Ci_HET, Ci_POM, Ci_DOM, PAR)
    return ci_perturbation(bgc, P, HET, POM, DOM, O₂, T, PAR,
        Ci_free, Ci_PHY, Ci_HET, Ci_POM, Ci_DOM)[3]
end

@inline function (bgc::OXYDEP)(::Val{:Ci_POM},
        x, y, z, t,
        NUT, P, HET, POM, DOM, O₂, T,
        Ci_free, Ci_PHY, Ci_HET, Ci_POM, Ci_DOM, PAR)
    return ci_perturbation(bgc, P, HET, POM, DOM, O₂, T, PAR,
        Ci_free, Ci_PHY, Ci_HET, Ci_POM, Ci_DOM)[4]
end

@inline function (bgc::OXYDEP)(::Val{:Ci_DOM},
        x, y, z, t,
        NUT, P, HET, POM, DOM, O₂, T,
        Ci_free, Ci_PHY, Ci_HET, Ci_POM, Ci_DOM, PAR)
    return ci_perturbation(bgc, P, HET, POM, DOM, O₂, T, PAR,
        Ci_free, Ci_PHY, Ci_HET, Ci_POM, Ci_DOM)[5]
end

####################################################################
# CECi: Ci burial functions (accelerated sinking of the particulate forms)
# Fortran counterpart: subroutine get_vertical_movement, which adds sinking velocities to
# the particulate Ci forms (Ci_phy, Ci_het, Ci_POM, Ci_miner). Here the settling velocity
# itself is applied through biogeochemical_drift_velocity / the [sinking] TOML speeds; these
# kernels only remove the particulate Ci that reaches the seafloor (burial), using the same
# `bu` burial coefficient as the BGC P/HET/POM burial. Ci_miner is dropped (no clay tracer).
# The dissolved forms (Ci_free, Ci_DOM) do not sink and have no burial kernel.
####################################################################

@inline function _Ci_PHY_burial(i, j, k, grid, clock, fields, p)
    bottom = _is_seafloor(i, j, k, grid)
    val = @inbounds fields.Ci_PHY[i, j, k]
    w = @inbounds p.w[i, j, k]
    flux = p.bu * w * val
    return ifelse(bottom, flux / Δzᶜᶜᶜ(i, j, k, grid), zero(val))
end

@inline function _Ci_HET_burial(i, j, k, grid, clock, fields, p)
    bottom = _is_seafloor(i, j, k, grid)
    val = @inbounds fields.Ci_HET[i, j, k]
    w = @inbounds p.w[i, j, k]
    flux = p.bu * w * val
    return ifelse(bottom, flux / Δzᶜᶜᶜ(i, j, k, grid), zero(val))
end

@inline function _Ci_POM_burial(i, j, k, grid, clock, fields, p)
    bottom = _is_seafloor(i, j, k, grid)
    val = @inbounds fields.Ci_POM[i, j, k]
    w = @inbounds p.w[i, j, k]
    flux = p.bu * w * val
    return ifelse(bottom, flux / Δzᶜᶜᶜ(i, j, k, grid), zero(val))
end
