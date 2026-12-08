# Stella default (Config_stella_default.sh) plus the isolated-feedback test hooks, adiabatic (no cooling/chemistry update) and the synced energy line
HYDRO_MESHLESS_FINITE_MASS
GALSF_RESOLVEDISM
GALSF_RESOLVEDISM_FB
GALSF_RESOLVEDISM_PHOTOION       % subgrid photoionization (Stromgren)
GALSF_RESOLVEDISM_SAMPLE_IMF
N_STELLAR_MASS=5
GALSF_RESOLVEDISM_INSTANT_SN
GALSF_RESOLVEDISM_G0_VARIABLE
GALSF_RESOLVEDISM_STELLAR_TABLES
GALSF_RESOLVEDISM_WINDS
GALSF_RESOLVEDISM_WINDS_CONTINUOUS   % ADOPTED 2026-07-05: per-step Mdot dt injection, exact int(Mdot v)dt, one batched walk/step (six-way matrix verdict)
GALSF_RESOLVEDISM_WINDS_THERMAL      % ADOPTED 2026-07-05: inelastic-residual heating; with CONTINUOUS -> energy-driven bubbles at 1 Msun res (p_r x3.7 vs momentum-only)
GALSF_RESOLVEDISM_METALS_INDIVIDUAL
GALSF_RESOLVEDISM_RADPRESSURE
GALSF_RESOLVEDISM_TYPE_IA
SGCHEM_DGR_REMY_RUYER14          % DGR: Remy-Ruyer+14 broken power law below 0.26 Zsun (linear in Z above)
GALSF_RESOLVEDISM_SF_CRITERION      % Stella star-formation criterion: Jeans mass (Hu and Sternberg 2023)
COOLING
COOLING_OPERATOR_SPLIT
SGCHEM
CHEMISTRYNETWORK=5
CO_SHIELDING
WSS_CIE_COOL
TURB_DIFF_METALS
RT_USE_TREECOL_FOR_NH=12         % HEALPix NSIDE=1; gas, dust-weighted, H2, CO columns
NEED_HEALPIX
METALS
MAGNETIC
MHD_B_SET_IN_PARAMS
ADAPTIVE_GRAVSOFT_FORALL=1+16    % adaptive softening for gas (Type 0) + stars (Type 4)
TIDAL_TIMESTEP_CRITERION         % tidal tensor timestep (more accurate for few-body, Grudic+2021)
DO_DENSITY_AROUND_NONGAS_PARTICLES
NO_ISEND_IRECV_IN_DOMAIN
MULTIPLEDOMAINS=16
EVALPOTENTIAL
OUTPUT_GRADIENT_VEL
OUTPUT_TIMESTEP
OUTPUT_TEMPERATURE
OUTPUT_COOLRATE
OUTPUT_INDIVIDUAL_COOLRATES
GALSF_RESOLVEDISM_ISOLATED_FB_TEST
RESOLVEDISM_ADIABATIC_NOCOOL
ENERGY_BUDGET_DIAGNOSTIC
BOX_PERIODIC
GRAVITY_NOT_PERIODIC
OUTPUT_ENERGY_STEP_TRACE                 % energy step trace (gizmo.conservation_trace)
## -- gku_stella_dev names of always-on Stella behaviour --
GALSF_RESOLVEDISM_METAL_ORIGIN_TRACERS   % required in Stella builds (no off path; gku name)
GALSF_RESOLVEDISM_EVENT_LOGS             % required in Stella builds (no off path; gku name)
GALSF_RESOLVEDISM_PHOTOION_EVERY_STEP    % required with GALSF_RESOLVEDISM_PHOTOION (no off path; gku name)
GALSF_RESOLVEDISM_TYPE_IA_CHANDRASEKHAR_MATTER % required with GALSF_RESOLVEDISM_TYPE_IA (no off path; gku name)
