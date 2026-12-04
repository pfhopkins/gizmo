# Stella tall box: uniform FUV field and CR rate scaled with the recent SFR (no tree FUV field), radiation
# pressure, x/y-periodic gravity by 2D Ewald plus the Hu+21 potential (stella_tallbox.params).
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
BOX_LONG_Z=20                           % box 20 times taller in z
BOX_OUTFLOW_Z                           % outflow boundaries in z
GRAVITY_PERIODIC_XY                     % 2D Ewald x/y-periodic gravity (exact sheet field)
GALSF_RESOLVEDISM_TALLBOX               % Hu+21 stellar disk + vertical NFW at R0 (gku: GRAVITY_ANALYTIC_TALLBOX_HU21)
## star formation
GALSF_RESOLVEDISM                       % single stars with masses drawn from the IMF
GALSF_RESOLVEDISM_STELLAR_TABLES        % stellar evolution from the stella-tables tables
GALSF_RESOLVEDISM_SAMPLE_IMF            % a new star collects its drawn mass from the gas around it
N_STELLAR_MASS=5                        % sampled-star slots per star particle (stella_dev only)
GALSF_SFR_CRITERION=(64)                % Stella star-formation criterion, Jeans mass (defines GALSF_RESOLVEDISM_SF_CRITERION)
GALSF_RESOLVEDISM_MERGE_KEEPS_SF_COOLDOWN % a gas merge keeps the SF cooldown (gku: always with the criterion)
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
#GALSF_RESOLVEDISM_RADPRESSURE          % radiation pressure of single stars in the table bands (off: no radiation pressure) (gku: GALSF_FB_RADPRESSURE_SINGLE_STAR_BANDS)
#GALSF_RESOLVEDISM_RADIATION_BANDS_DISJOINT % disjoint bands, no ionising momentum (gku: the default)
WAKEUP_MERGE_SPLIT_FROM_OWN_TIMESTEP    % receiver wake after feedback deposits (STL-183/STL-559): woken cells start on their own timestep
RESOLVED_ISM_FB_RAISES_RECEIVER_SIGNAL_SPEED % receiver wake after feedback deposits (STL-183/STL-559): a deposit raises the receiver's signal speed
RESOLVED_ISM_FB_AFTER_CLOSING_KICK      % feedback after the closing kick, hydro pass redone after SN/Ia deposits (Stella default, Uli 2026-12-02, STL-618; gku: deposit after the closing kick, no GALSF_FB_MECHANICAL_BEFORE_HYDRO_FORCES)
GALSF_RESOLVEDISM_TABLES_PHASE_MATCHED_LOOKUP   % table age lookups at each grid star's own lifetime fraction (Stella default, Uli 2026-12-04; STL-391, 392, 411)
## radiation (TreeCol)
RT_USE_TREECOL_FOR_NH=12                % TreeCol columns in 12 HEALPix pixels from the gravity walk (gku: GALSF_RESOLVEDISM_TREECOL_PIXELS=12)
NEED_HEALPIX                            % HEALPix pixel functions (stella_dev only)
GHOSDT_G0_CR                            % uniform FUV field and CR rate scaled with the recent SFR (gku: ISRF_AND_CR_RATE_SCALE_WITH_RECENT_SFR)
## chemistry, cooling and metals
COOLING                                 % radiative cooling
COOLING_OPERATOR_SPLIT                  % cooling operator-split from the hydro
SGCHEM                                  % SGChem non-equilibrium chemistry
CHEMISTRYNETWORK=5                      % network 5: H, H2, CO
CR_SCALE_WITH_G0                        % cosmic-ray rate clamp(G0/1.7 x CosmicRayIonRate, 1e-21, 2e-16)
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
