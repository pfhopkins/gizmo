# Stella model (stella), default: the counterpart of stella_dev Config_stella_default.sh (797d65f70), i.e. Config_stella_cloud.sh
# without the cloud-box lines (open boundaries, isolated gravity; chemistry from the code, no IC abundances; no background CR attenuation).
# Without the per-stage energy trace (OUTPUT_ENERGY_STEP_TRACE, off by default).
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
#BOX_PERIODIC                           # off: no periodic box (stella_dev default)
#GRAVITY_NOT_PERIODIC                   # off: without a periodic box gravity is isolated anyway
## star formation
GALSF                                   # [SD] star formation
GALSF_RESOLVEDISM                       # [SD] single stars with masses drawn from the IMF
GALSF_RESOLVEDISM_STELLAR_TABLES        # [SD] stellar evolution from the stella-tables tables
GALSF_RESOLVEDISM_TABLES_PHASE_MATCHED_LOOKUP  # table age lookups read each grid star at the same fraction of its own lifetime (STL-391, 392, 411; Stella default, as stella_dev 2d2ba1828)
GALSF_RESOLVEDISM_SAMPLE_IMF            # [SD] a new star collects its drawn mass from the gas around it
GALSF_SFR_CRITERION=(64)                # Stella star-formation criterion, Jeans mass (defines GALSF_RESOLVEDISM_SF_CRITERION)
GALSF_RESOLVEDISM_SF_INSTANT_CUTOFF     # hard SF density cut on top of the Jeans criterion: a cell above nHcutoffSF (params, 1e5 cm^-3) forms its star at once (Uli 2026-12-05, all Stella setups)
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
GALSF_FB_RADPRESSURE_SINGLE_STAR_BANDS  # radiation pressure of single stars in the table bands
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
CHEMISTRYNETWORK=5                      # network 5: H, H2, CO
#SGCHEM_NUV_OPTICAL_FROM_STELLAR_BANDS   # off: on only in the zoom (with radiation pressure the bands reach the chemistry anyway)
#SGCHEM_KEEP_IC_ABUNDANCES              # off: chemical abundances set by the code at a fresh start (stella_dev default)
#CR_BACKGROUND_IONRATE_ATTENUATED       # off: fixed cosmic-ray ionisation rate from the params (stella_dev default)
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
OUTPUT_TEMPERATURE
OUTPUT_GRADIENT_VEL
OUTPUT_TIMESTEP
OUTPUT_COOLRATE
OUTPUT_INDIVIDUAL_COOLRATES
OUTPUT_SGCHEM_RADIATION_FIELDS
OUTPUT_MASS_METAL_ENERGY_LEDGER         # mass, metal and energy books (ledger.txt)
OUTPUT_MASS_BALANCE_STEP_CHECKPOINTS    # mass balance at checkpoints in the step (mass_balance_steps.txt) and by metal origin (mass_balance_origin.txt), as stella_dev
OUTPUT_ADDITIONAL_RUNINFO               # energy.txt, and cpu.txt every step (energy books, timings)
GALSF_RESOLVEDISM_EVENT_LOGS            # per-event logs of the single stars
## [PL] options precompiler_logic.h switches on for the lines above, written out so the file shows the physics (deleting one does not turn it off)
DIVBCLEANING_DEDNER                     # [PL] Dedner div-B cleaning (from MAGNETIC)
GALSF_GENERATIONS=1                     # [PL] star particles one gas cell may form
GALSF_FB_MECHANICAL_SNE_THERMAL_ONLY    # [PL] single-star supernovae: thermal energy only
GALSF_FB_MASS_RETURN_EVENTS             # [PL] the mechanical feedback loop also returns stellar mass
GALSF_FB_FIRE_RT_LOCALRP                # [PL] local radiation-pressure loop that carries the single-star bands
GALSF_FB_RADPRESSURE_ABSORPTION_FROM_TREECOL  # [PL] radiation-pressure direct term per gas cell from the pixel fluxes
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
