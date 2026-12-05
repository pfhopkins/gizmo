# Stella model with high-z chemistry (stella + high-z chemistry), cosmological zoom of a small dwarf galaxy: network 17 with
# primordial helium, H- photodetachment and NUV/optical light from the stellar bands, Pop III stars, cosmic-ray rate scaled
# with G0 and zero before the first star.
# ComovingIntegrationOn 1 in the parameter file; the UV background (TREECOOL, copied from data/cooling if the run
# directory has none) reaches the chemistry only where SGChem reads the UV background; the tree is built on the
# periodic box with the PM grid and a nested PM grid around the zoom region. No radiation pressure (zoom reference).
# Complete: every switch of the model is an active line. [SD] = switched on by STELLA_DEFAULTS (precompiler_logic.h), written
# out here; [SG] = set by the SGChem module itself (cooling/sgchem/sgchem_config.h) from SGCHEM, METALS and the TreeCol flags
# whatever this file says: listed so the file shows the whole model, deleting such a line does not turn it off.
# [PL] = switched on by precompiler_logic.h for the other lines, written out at the end (same definitions); the other
# derived options are named in the comment block after them.
STELLA_DEFAULTS                         # the Stella model; the code reads the name itself (begrun banner, a build check)
## hydro and gravity
HYDRO_MESHLESS_FINITE_MASS              # MFM hydro
MAGNETIC                                # MHD
MHD_B_SET_IN_PARAMS                     # initial uniform B from the params (BiniX/Y/Z)
ADAPTIVE_GRAVSOFT_FORGAS                # adaptive softening for gas (hydro kernel); stars and DM at fixed softening (Uli 2026-12-03: FORGAS, not FORALL=1)
EVALPOTENTIAL                           # gravitational potential (energy books, outputs)
TIDAL_TIMESTEP_CRITERION                # [SD] tidal-tensor timestep limit
DO_DENSITY_AROUND_NONGAS_PARTICLES      # [SD] kernel lengths and densities around stars (feedback kernels)
BOX_PERIODIC                            # periodic box
PMGRID=256                              # PM grid for the long-range gravity
PM_PLACEHIGHRESREGION=1+2               # nested PM grid around the zoom region (types 1 and 2)
## star formation
GALSF                                   # [SD] star formation
GALSF_RESOLVEDISM                       # [SD] single stars with masses drawn from the IMF
GALSF_RESOLVEDISM_STELLAR_TABLES        # [SD] stellar evolution from the stella-tables tables
GALSF_RESOLVEDISM_TABLES_PHASE_MATCHED_LOOKUP  # table age lookups read each grid star at the same fraction of its own lifetime (STL-391, 392, 411; Stella default, as stella_dev 2d2ba1828)
GALSF_RESOLVEDISM_SAMPLE_IMF            # [SD] a new star collects its drawn mass from the gas around it
GALSF_SFR_CRITERION=(64)                # Stella star-formation criterion, Jeans mass (defines GALSF_RESOLVEDISM_SF_CRITERION)
GALSF_RESOLVEDISM_SF_INSTANT_CUTOFF     # hard SF density cut on top of the Jeans criterion: a cell above nHcutoffSF (params, 1e5 cm^-3) forms its star at once (Uli 2026-12-05, all Stella setups)
GALSF_RESOLVEDISM_POPIII_STARS          # Pop III channel in gas below PopIII_Zcrit_solar
## feedback
GALSF_FB_MECHANICAL                     # [SD] mechanical feedback (SNe, winds, AGB, Type Ia)
GALSF_FB_MECHANICAL_MASS_KERNEL_WEIGHTS # [SD] feedback shared over the source kernel, weights mass x kernel
RESOLVED_ISM_FB_AFTER_CLOSING_KICK      # all stellar feedback after the closing kick, hydro pass redone after SN/Ia deposits
GALSF_RESOLVEDISM_WINDS                 # stellar winds during the stars' lives (not part of STELLA_DEFAULTS)
GALSF_RESOLVEDISM_WINDS_CONTINUOUS      # the wind a star owes goes out every star step
GALSF_RESOLVEDISM_WINDS_THERMAL         # the wind deposit's leftover energy as heat (stella_dev name; off: momentum-only winds)
GALSF_RESOLVEDISM_TYPE_IA               # [SD] Type Ia supernovae of white-dwarf remnants
GALSF_RESOLVEDISM_TYPE_IA_CHANDRASEKHAR_MATTER # [SD] a Type Ia is the table's M_Ch of Ia matter
GALSF_FB_PHOTOIONIZATION_PER_DIRECTION  # photoionisation per HEALPix direction
GALSF_RESOLVEDISM_PHOTOION_EVERY_STEP   # [SD] every ionising star solves every step, overlaps in star ID order
WAKEUP_MERGE_SPLIT_FROM_OWN_TIMESTEP    # receiver wake after feedback deposits (STL-183/STL-559): woken cells start on their own timestep
RESOLVED_ISM_FB_RAISES_RECEIVER_SIGNAL_SPEED  # receiver wake after feedback deposits (STL-183/STL-559): a deposit raises the receiver's signal speed
## radiation (TreeCol)
GALSF_RESOLVEDISM_TREECOL_PIXELS=12     # TreeCol columns in 12 HEALPix pixels from the gravity walk
GALSF_RESOLVEDISM_TREECOL_PIXELS_STELLAR_BAND_FLUXES  # stellar band fluxes per pixel from the tree (the FUV field)
RT_TREECOL_DUST_WEIGHTED                # [SG] per-pixel dust columns
RT_TREECOL_H2_CO                        # [SG] per-pixel H2 and CO columns
GALSF_RESOLVEDISM_G0_VARIABLE           # [SG] per-pixel FUV field from the stellar band fluxes
## chemistry, cooling and metals
COOLING                                 # [SD] radiative cooling
COOLING_OPERATOR_SPLIT                  # [SD] cooling operator-split from the hydro
SGCHEM                                  # SGChem non-equilibrium chemistry
CHEMISTRYNETWORK=17                     # network 17: primordial H/He + D/HD + CO
SGCHEM_PRIMORDIAL_HELIUM                # He/H = 0.079 (Y = 0.24), X_H = 0.76
SGCHEM_HMINUS_PHOTODETACHMENT_FROM_STELLAR_BANDS  # H- photodetachment from the stellar band fields
SGCHEM_NUV_OPTICAL_FROM_STELLAR_BANDS   # grain heating and H- read the stars' NUV/optical light without radiation pressure
CR_SCALE_WITH_G0                        # cosmic-ray rate clamp(G0/1.7 x SGChemCosmicRayIonRate, 1e-21, 2e-16)
SGCHEM_COSMIC_RAYS_ZERO_BEFORE_FIRST_STAR  # that rate is 0 until the first star (or stars in the IC or snapshot)
SGCHEM_DGR_REMY_RUYER14                 # [SD] dust-to-gas ratio of Remy-Ruyer+14 below 0.26 Zsun
WSS_CIE_COOL                            # [SG] WSS CIE metal-line cooling above 1e4 K
CO_SHIELDING                            # [SG] CO self- and H2 cross-shielding (Visser+09)
SGCHEM_CELL_GRAIN_HEATING_FIELD         # [SG] grain heating from the cell's field
METALS                                  # metals
GALSF_RESOLVEDISM_IC_ELEMENTS_FROM_METALLICITY # [SD] an IC Metallicity sets the total Z of the solar element pattern
TURB_DIFF_METALS                        # turbulent metal diffusion
GALSF_RESOLVEDISM_METALS_INDIVIDUAL     # 27 elements: yields from the tables; SGChem takes N and the CIE metals from the cell metals
GALSF_RESOLVEDISM_METAL_ORIGIN_TRACERS  # metal tracers by source (SN, AGB, winds, Type Ia)
## outputs
INPUT_POSITIONS_IN_DOUBLE               # positions of a large box need more than float precision
OUTPUT_TEMPERATURE
OUTPUT_GRADIENT_VEL
OUTPUT_TIMESTEP
OUTPUT_COOLRATE
OUTPUT_INDIVIDUAL_COOLRATES
OUTPUT_SGCHEM_RADIATION_FIELDS
OUTPUT_MASS_METAL_ENERGY_LEDGER         # mass, metal and energy books (ledger.txt)
OUTPUT_MASS_BALANCE_STEP_CHECKPOINTS    # mass balance at checkpoints in the step (mass_balance_steps.txt) and by metal origin (mass_balance_origin.txt), as stella_dev
GALSF_RESOLVEDISM_EVENT_LOGS            # per-event logs of the single stars
## [PL] options precompiler_logic.h switches on for the lines above, written out so the file shows the physics (deleting one does not turn it off)
DIVBCLEANING_DEDNER                     # [PL] Dedner div-B cleaning (from MAGNETIC)
GALSF_GENERATIONS=1                     # [PL] star particles one gas cell may form
GALSF_FB_MECHANICAL_SNE_THERMAL_ONLY    # [PL] single-star supernovae: thermal energy only
GALSF_FB_MASS_RETURN_EVENTS             # [PL] the mechanical feedback loop also returns stellar mass
RT_SOURCES=16                           # [PL] Type-4 stars are the light sources
RT_SEPARATELY_TRACK_LUMPOS              # [PL] the tree carries the light centroid of its nodes
RT_PHOTOELECTRIC                        # [PL] tree band 8-13.6 eV
RT_LYMAN_WERNER                         # [PL] tree band 11.2-13.6 eV
RT_NUV                                  # [PL] tree band 3.444-6 eV
RT_OPTICAL_NIR                          # [PL] tree band 0.4133-3.444 eV
RT_GENERIC_USER_FREQ                    # [PL] tree band 6-8 eV
RT_NUV_SPLIT_AT_6EV_WITH_6_8EV_IN_GENERIC_USER_BAND  # [PL] the NUV band ends at 6 eV, 6-8 eV in its own band
METALS_EXACT_PAIRWISE_EXCHANGE          # [PL] pairwise metal exchange conserving metal mass to round-off
MERGE_SPLIT_LIMIT_KINETIC_DISSIPATION   # [PL] merges that would dissipate too much kinetic energy are vetoed
MERGE_SPLIT_LIMIT_KINETIC_DISSIPATION_ALL_GAS  # [PL] that veto for all gas pairs
SLOPE_LIMITER_TOLERANCE=1               # [PL] hydro slope-limiter tolerance
WAKEUP_TARGET_BIN_PARAMETER             # [PL] woken cells' bin set by the parameter WakeupTargetBin
STOP_WHEN_BELOW_MINTIMESTEP             # [PL] the run stops if a step falls below MinSizeTimestep
## derived by precompiler_logic.h from the lines above (not set by hand; the run prints them under the effective settings):
#   HYDRO_FIX_MESH_MOTION METALS_EXTRA_PASSIVE_SPECIES RT_SPEEDOFLIGHT_REDUCTION SINGLE_STAR_SINK_FORMATION
# split and merge thresholds are 2.01 x the largest and 0.49 x the smallest gas mass in the IC (init.cc); a zoom IC
# carries gas of several masses, so set them from the target cell mass instead (code units, 1e10 Msun/h per unit):
#MERGE_SPLIT_HARDCODE_MAX_MASS=(2.01*1.0e-10)
#MERGE_SPLIT_HARDCODE_MIN_MASS=(0.49*1.0e-10)
