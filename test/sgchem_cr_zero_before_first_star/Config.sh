# copy of Config_stella_default.sh (production configuration under test) in a periodic box with isolated gravity,
# plus the cosmic-ray rule of the zoom (last block)
# Stella default configuration: net 5 on the C++ chemistry backend, no dust model, subgrid photoionization,
# subgrid FUV (tree G0, HEALPix columns RT_USE_TREECOL_FOR_NH=12), no M1/TreeRay transport.
#!/bin/bash
# Config.sh for resolved-ISM single-star galaxy formation (gizmo-cpp)
# Mapped from gizmo2017 configuration

## -- Hydro solver --
HYDRO_MESHLESS_FINITE_MASS

## -- Star formation & resolved ISM --
GALSF_RESOLVEDISM
GALSF_RESOLVEDISM_FB
GALSF_RESOLVEDISM_PHOTOION       % subgrid photoionization (Stromgren)
GALSF_RESOLVEDISM_SAMPLE_IMF
N_STELLAR_MASS=5
#GALSF_RESOLVEDISM_SF_INSTANT_CUTOFF    % disabled — using pure Jeans criterion (Hu 2023)
GALSF_RESOLVEDISM_INSTANT_SN
GALSF_RESOLVEDISM_G0_VARIABLE
#GALSF_RESOLVEDISM_NUV_VARIABLE
#GALSF_RESOLVEDISM_OPT_VARIABLE
GALSF_RESOLVEDISM_STELLAR_TABLES
GALSF_RESOLVEDISM_WINDS
GALSF_RESOLVEDISM_WINDS_CONTINUOUS   % ADOPTED 2026-07-05: per-step Mdot dt injection, exact int(Mdot v)dt, one batched walk/step (six-way matrix verdict)
GALSF_RESOLVEDISM_WINDS_THERMAL      % ADOPTED 2026-07-05: inelastic-residual heating; with CONTINUOUS -> energy-driven bubbles at 1 Msun res (p_r x3.7 vs momentum-only)
#GALSF_RESOLVEDISM_FB_HEALPIX  % HEALPix FB weighting (candidate default; enable deliberately)
#RESOLVEDISM_HOTSYNC_CLAMP     % hot-region timebin clamp (validated with spawn; production adoption undecided)
GALSF_RESOLVEDISM_METALS_INDIVIDUAL
GALSF_RESOLVEDISM_RADPRESSURE
GALSF_RESOLVEDISM_TYPE_IA
#GALSF_RESOLVEDISM_DUST          % off: dust-to-gas ratio fixed from metallicity
#SGCHEM_DGR_INDEPENDENT_OF_METALLICITY  % off: DGR = DGRnormalized x MW at every Z; with DGRnormalized 0.01 (relative to MW) reproduces gizmo2017
SGCHEM_DGR_REMY_RUYER14          % DGR: Remy-Ruyer+14 broken power law below 0.26 Zsun (linear in Z above)
GALSF_RESOLVEDISM_SF_CRITERION      % Stella star-formation criterion: Jeans mass (Hu and Sternberg 2023)

## -- Cooling & chemistry --
COOLING
COOLING_OPERATOR_SPLIT
SGCHEM
CHEMISTRYNETWORK=5
CO_SHIELDING
WSS_CIE_COOL
#GALSF_SGCHEM_VARIABLE_XH_AND_ABHE     % per-particle X_H and abhe driven from ElementAbundance[H/He]
#GALSF_SGCHEM_DEBUG_INPUT      % validate species-vs-pool invariants on DVODE entry, print full context on violation (debug runs)
#CR_SCALE_WITH_G0                % disabled for testing — using fixed CosmicRayIonRate from params
TURB_DIFF_METALS

## -- Tree column densities --
RT_USE_TREECOL_FOR_NH=12         % HEALPix NSIDE=1; gas, dust-weighted, H2, CO columns
NEED_HEALPIX

## -- Metals & MHD --
METALS
MAGNETIC
MHD_B_SET_IN_PARAMS

## -- M1 Radiation Transport (alternative to subgrid PHOTOION/G0_VARIABLE/RADPRESSURE) --
## When enabling, comment out: GALSF_RESOLVEDISM_PHOTOION, GALSF_RESOLVEDISM_G0_VARIABLE, GALSF_RESOLVEDISM_RADPRESSURE
#RT_M1                           % M1 moment method (triggers RT_EVOLVE_FLUX + RADTRANSFER)
#RT_CHEM_PHOTOION=2              % 4 ionizing bins: H0, He0, He1, He2
#RT_PHOTOION_MULTIFREQUENCY
#RT_PHOTOELECTRIC                % 8-13.6 eV (dust PE heating)
#RT_LYMAN_WERNER                 % 11.2-13.6 eV (H2 photodissociation)
#RT_INFRARED                     % dust-reprocessed IR
#RT_SPEEDOFLIGHT_REDUCTION=0.1   % reduced speed of light (10% of c; 0.003 too slow, 0.1 standard)
#RT_RAD_PRESSURE_FORCES          % radiation pressure on gas

## -- Stella CR: one setting for clouds and galaxies (CR fluid on for production, off for cheap smoke tests) --
## Fluid on: comment out CR_BACKGROUND_IONRATE_ATTENUATED and CR_SCALE_WITH_G0 (zeta then comes from the CR fluid only) and set the Stella CR params.
## Sources: subgrid SN and fast-wind (>1000 km/s) injection of CosmicRay_SNeFraction of the ejecta energy; resolved shocks are not relied upon.
## Transport runs along B (no isotropic fallback at B = 0, setups carry a field); P dV-only CR-gas exchange is automatic.
## Initial state is per setup: cloud boxes CosmicRayInitialAmbient/Cloud_eVcm3 (Fitz Axen+24: 1 / 0.1), galaxies start at zero.
#COSMIC_RAY_FLUID
#CRFLUID_DIFFUSION_MODEL=7       % variable kappa: self-confinement (streaming instability vs ion-neutral damping) + extrinsic turbulence (Hopkins+21), as Fitz Axen+24 DVAR
#CRFLUID_SPEEDOFLIGHT_REDUCTION=(3.e7/C_LIGHT_CGS) % Stella default with COSMIC_RAY_FLUID: 300 km/s CR transport speed (set here only to override)
#CR_BACKGROUND_IONRATE_ATTENUATED % CR fluid OFF only: chemistry zeta = CosmicRayIonRate x STARFORGE column attenuation (TreeCol N_H); no CR energy or pressure
#CRFLUID_INJECTION_AT_SHOCKS=(0.1) % opt-in, not relied upon: resolved shock acceleration (CosmicRay_ShockAccelEfficiency)
#INPUT_READ_COSMICRAYENERGY      % keep CosmicRayEnergy from the IC on fresh starts (transport tests)
#SGCHEM_KEEP_IC_ABUNDANCES     % keep SGChemTracAbund from the IC on fresh starts (molecular cloud ICs; default zeroes it)

## -- Turbulent metal diffusion --
#TURB_DIFF_METALS

## -- SMBH (gravitational capture) --
#SINK_PARTICLES
#SINK_GRAVCAPTURE_GAS
#SINK_CALC_DISTANCES

## -- Stellar-mass BH promotion (dead stars -> accreting Type 5 sinks) --
#GALSF_RESOLVEDISM_BH_PROMOTION    % auto-enables SINK_PARTICLES + SINK_GRAVCAPTURE_GAS

## -- Box geometry & PM grid (for zoom-ins, molecular clouds) --
#BOX_PERIODIC
#PMGRID=256
#SHIFT_BY_HALF_BOX
#SHIFTBACK_ON_OUTPUT

## -- Gravity & density --
ADAPTIVE_GRAVSOFT_FORGAS      % adaptive softening for gas only; stars use fixed SofteningStars
TIDAL_TIMESTEP_CRITERION         % tidal tensor timestep (more accurate for few-body, Grudic+2021)
#ADAPTIVE_TREEFORCE_UPDATE=0.0625 % disabled — stales the tree columns and radiation fields
DO_DENSITY_AROUND_NONGAS_PARTICLES

## -- KETJU regularized integrator for close encounters --
#KETJU_REGULARIZATION              % MSTAR chain regularization; needs fixed star softening (no adaptive softening on stars, SofteningStars <= KetjuRegionRadius)
#KETJU_MERGE_STARS                 % enable stellar collision mergers (Type 4+4) in KETJU
#KETJU_MERGE_BH                    % enable BH mergers (Type 5+5, Type 5+4) in KETJU
#KETJU_PN_REMNANT_TAG              % stamp StellarRemnantType at SN time + dispatch PN on Type 4 NS/BH remnants (needs GALSF_RESOLVEDISM_FB; no sink/BH_PROMOTION required)

## -- Misc --
NO_ISEND_IRECV_IN_DOMAIN
MULTIPLEDOMAINS=16
EVALPOTENTIAL
OUTPUT_GRADIENT_VEL
OUTPUT_TIMESTEP
OUTPUT_TEMPERATURE
OUTPUT_COOLRATE
OUTPUT_INDIVIDUAL_COOLRATES

## -- box of the test (as test/stella_dense_sf) --
BOX_PERIODIC
GRAVITY_NOT_PERIODIC
## -- cosmic-ray rule of Config_stella_zoom.sh --
CR_SCALE_WITH_G0                 % zeta = clamp(G0/1.7 x CosmicRayIonRate, 1e-21, 2e-16)
SGCHEM_COSMIC_RAYS_ZERO_BEFORE_FIRST_STAR  % zeta = 0 until a star or sink exists
GALSF_RESOLVEDISM_MERGE_KEEPS_SF_COOLDOWN        % a gas merge keeps the SF cooldown mass-weighted and the spawn block of either cell (STL-429, Uli 2026-11-29)
WAKEUP_MERGE_SPLIT_FROM_OWN_TIMESTEP             % a cell woken by a merge, a split or a feedback deposit starts on its own timestep (capped at the highest active bin)
RESOLVED_ISM_FB_RAISES_RECEIVER_SIGNAL_SPEED     % a feedback deposit raises the receiver's signal speed to the post-injection value (STL-183, STL-559)
RESOLVED_ISM_FB_AFTER_CLOSING_KICK        % Stella default (Uli 2026-12-02, STL-618): feedback after the closing kick, hydro pass redone after SN/Ia deposits
GALSF_RESOLVEDISM_TABLES_PHASE_MATCHED_LOOKUP   % table age lookups at each grid star's own lifetime fraction (Stella default, Uli 2026-12-04; STL-391, 392, 411)
GALSF_RESOLVEDISM_IC_ELEMENTS_FROM_METALLICITY   % fresh start: an IC Metallicity sets the total Z of the solar element pattern (STL-468, Uli 2026-11-29)
GALSF_RESOLVEDISM_RADIATION_BANDS_DISJOINT   % radiation pressure and photon caps on disjoint bands: LW not counted again inside UV, NUV 3.4-6 eV (STL-401; no ionising momentum)
## -- gku_stella_dev names of always-on Stella behaviour --
GALSF_RESOLVEDISM_METAL_ORIGIN_TRACERS   % required in Stella builds (no off path; gku name)
GALSF_RESOLVEDISM_EVENT_LOGS             % required in Stella builds (no off path; gku name)
GALSF_RESOLVEDISM_PHOTOION_EVERY_STEP    % required with GALSF_RESOLVEDISM_PHOTOION (no off path; gku name)
GALSF_RESOLVEDISM_TYPE_IA_CHANDRASEKHAR_MATTER % required with GALSF_RESOLVEDISM_TYPE_IA (no off path; gku name)
