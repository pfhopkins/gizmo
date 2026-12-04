# Stella cosmological zoom of a small dwarf galaxy (stella_zoom.params): ComovingIntegrationOn 1, periodic box
# with the PM grid and a nested PM grid around the zoom region; high-z chemistry (network 17, Pop III), no
# radiation pressure.
# Variant: no stellar winds and no radiation pressure (the zoom has none anyway); Type Ia stays on.
# Complete: every switch of the model is an active line, in the order and groups of gku_stella_dev's
# scripts/stella/Config_stella_*.sh; flag names are stella_dev's (no STELLA_DEFAULTS: its switches are written out).
# (gku: X) names gku_stella_dev's line for the same physics; trailing comments use % (stella_dev tools strip only %).
# Options precompiler_logic.h derives are not set here (the build prints them under the effective settings).
## hydro and gravity
HYDRO_MESHLESS_FINITE_MASS              % MFM hydro
MAGNETIC                                % MHD
MHD_B_SET_IN_PARAMS                     % initial uniform B from the params (BiniX/Y/Z)
ADAPTIVE_GRAVSOFT_FORGAS                % adaptive softening for gas only; stars at fixed SofteningStars
EVALPOTENTIAL                           % gravitational potential (energy books, outputs)
TIDAL_TIMESTEP_CRITERION                % tidal-tensor timestep limit
DO_DENSITY_AROUND_NONGAS_PARTICLES      % kernel lengths and densities around stars (feedback kernels)
BOX_PERIODIC                            % periodic box
PMGRID=256                              % PM grid for the long-range gravity
PM_PLACEHIGHRESREGION=1+2               % nested PM grid around the zoom region (types 1 and 2)
## star formation
GALSF_RESOLVEDISM                       % single stars with masses drawn from the IMF
GALSF_RESOLVEDISM_STELLAR_TABLES        % stellar evolution from the stella-tables tables
GALSF_RESOLVEDISM_SAMPLE_IMF            % a new star collects its drawn mass from the gas around it
N_STELLAR_MASS=5                        % sampled-star slots per star particle (stella_dev only)
GALSF_SFR_CRITERION=(64)                % Stella star-formation criterion, Jeans mass (defines GALSF_RESOLVEDISM_SF_CRITERION)
GALSF_RESOLVEDISM_MERGE_KEEPS_SF_COOLDOWN % a gas merge keeps the SF cooldown (gku: always with the criterion)
GALSF_RESOLVEDISM_POPIII_STARS          % Pop III channel in gas below PopIII_Zcrit_solar
## feedback
GALSF_RESOLVEDISM_FB                    % single-star feedback (gku: GALSF_FB_MECHANICAL, _MASS_KERNEL_WEIGHTS)
GALSF_RESOLVEDISM_INSTANT_SN            % SNe before TimeInstantSN (0 in the params: inert; gku: not set)
#GALSF_RESOLVEDISM_WINDS                % stellar winds during the stars' lives (off: no winds)
#GALSF_RESOLVEDISM_WINDS_CONTINUOUS     % the wind a star owes goes out every star step
#GALSF_RESOLVEDISM_WINDS_THERMAL        % inelastic residual of the wind deposit as heat (stella_dev only)
GALSF_RESOLVEDISM_TYPE_IA               % Type Ia SNe of white-dwarf remnants, the table's M_Ch of Ia matter (gku: + _TYPE_IA_CHANDRASEKHAR_MATTER)
GALSF_RESOLVEDISM_TYPE_IA_CHANDRASEKHAR_MATTER % a Type Ia is the table's M_Ch of Ia matter (gku name; required, no off path)
GALSF_RESOLVEDISM_PHOTOION              % photoionisation, every ionising star every step, overlaps in star ID order (gku: GALSF_FB_PHOTOIONIZATION_PER_DIRECTION + GALSF_RESOLVEDISM_PHOTOION_EVERY_STEP)
GALSF_RESOLVEDISM_PHOTOION_EVERY_STEP   % every ionising star solves every step, overlaps in star ID order (gku name; required, no off path)
WAKEUP_MERGE_SPLIT_FROM_OWN_TIMESTEP    % receiver wake after feedback deposits (STL-183/STL-559): woken cells start on their own timestep
RESOLVED_ISM_FB_RAISES_RECEIVER_SIGNAL_SPEED % receiver wake after feedback deposits (STL-183/STL-559): a deposit raises the receiver's signal speed
RESOLVED_ISM_FB_AFTER_CLOSING_KICK      % feedback after the closing kick, hydro pass redone after SN/Ia deposits (Stella default, Uli 2026-12-02, STL-618; gku: deposit after the closing kick, no GALSF_FB_MECHANICAL_BEFORE_HYDRO_FORCES)
GALSF_RESOLVEDISM_TABLES_PHASE_MATCHED_LOOKUP   % table age lookups at each grid star's own lifetime fraction (Stella default, Uli 2026-12-04; STL-391, 392, 411)
## radiation (TreeCol)
RT_USE_TREECOL_FOR_NH=12                % TreeCol columns in 12 HEALPix pixels from the gravity walk (gku: GALSF_RESOLVEDISM_TREECOL_PIXELS=12)
NEED_HEALPIX                            % HEALPix pixel functions (stella_dev only)
GALSF_RESOLVEDISM_G0_VARIABLE           % stellar band fluxes per pixel from the tree, the FUV field (gku: GALSF_RESOLVEDISM_TREECOL_PIXELS_STELLAR_BAND_FLUXES)
RT_NUV                                  % tree NUV band for grain heating and H- without radiation pressure (gku: SGCHEM_NUV_OPTICAL_FROM_STELLAR_BANDS)
RT_OPTICAL_NIR                          % tree optical band, as RT_NUV
## chemistry, cooling and metals
COOLING                                 % radiative cooling
COOLING_OPERATOR_SPLIT                  % cooling operator-split from the hydro
SGCHEM                                  % SGChem non-equilibrium chemistry
CHEMISTRYNETWORK=17                     % network 17: primordial H/He + D/HD + CO
SGCHEM_PRIMORDIAL_HELIUM                % He/H = 0.079 (Y = 0.24), X_H = 0.76
SGCHEM_HMINUS_PHOTODETACHMENT_FROM_STELLAR_BANDS % H- photodetachment from the stellar band fields
CR_SCALE_WITH_G0                        % cosmic-ray rate clamp(G0/1.7 x CosmicRayIonRate, 1e-21, 2e-16)
SGCHEM_COSMIC_RAYS_ZERO_BEFORE_FIRST_STAR % that rate is 0 until the first star (or stars in the IC or snapshot)
SGCHEM_DGR_REMY_RUYER14                 % dust-to-gas ratio of Remy-Ruyer+14 below 0.26 Zsun
WSS_CIE_COOL                            % WSS CIE metal-line cooling above 1e4 K
CO_SHIELDING                            % CO self- and H2 cross-shielding (Visser+09)
METALS                                  % metals
GALSF_RESOLVEDISM_IC_ELEMENTS_FROM_METALLICITY % an IC Metallicity sets the total Z of the solar element pattern
TURB_DIFF_METALS                        % turbulent metal diffusion
GALSF_RESOLVEDISM_METALS_INDIVIDUAL     % 27 elements: yields from the tables
GALSF_RESOLVEDISM_METAL_ORIGIN_TRACERS  % metal tracers by source (SN, AGB, winds, Type Ia) (gku name; required, no off path)
## outputs
OUTPUT_TEMPERATURE
OUTPUT_GRADIENT_VEL
OUTPUT_TIMESTEP
OUTPUT_COOLRATE
OUTPUT_INDIVIDUAL_COOLRATES
GALSF_RESOLVEDISM_EVENT_LOGS            % per-event logs of the single stars (gku name; required, no off path)
## domain decomposition (read on stella_dev only)
NO_ISEND_IRECV_IN_DOMAIN
MULTIPLEDOMAINS=16
