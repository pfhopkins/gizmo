# Stella isolated galaxy (default model with the galaxy run parameters of stella_galaxy.params)
# no box flags: open boundaries, tree gravity, the halo inside the box. Cosmic-ray rate fixed from the parameter file
# (SGChemCosmicRayIonRate); for the CR fluid or the rate scaled with the stars' field see the options at the end.
# Complete: every switch of the model is an active line. [SD] = switched on by STELLA_DEFAULTS (precompiler_logic.h), written
# out here; [SG] = set by the SGChem module itself (cooling/sgchem/sgchem_config.h) from SGCHEM, METALS and the TreeCol flags
# whatever this file says: listed so the file shows the whole model, deleting such a line does not turn it off.
# The flags precompiler_logic.h derives from these are named at the end (comments: they are not set by hand).
STELLA_DEFAULTS                         # the Stella model; the code reads the name itself (begrun banner, a build check)
## hydro and gravity
HYDRO_MESHLESS_FINITE_MASS              # MFM hydro
MAGNETIC                                # MHD
MHD_B_SET_IN_PARAMS                     # initial uniform B from the params (BiniX/Y/Z)
ADAPTIVE_GRAVSOFT_FORALL=1              # adaptive softening for gas only; stars at fixed SofteningStars
EVALPOTENTIAL                           # gravitational potential (energy books, outputs)
TIDAL_TIMESTEP_CRITERION                # [SD] tidal-tensor timestep limit
STARS_APPROACH_TIMESTEP                 # stars' two-body step to the nearest star (STARFORGE rule, from the gravity walk)
DO_DENSITY_AROUND_NONGAS_PARTICLES      # [SD] kernel lengths and densities around stars (feedback kernels)
## star formation
GALSF                                   # [SD] star formation
GALSF_SINGLE_STARS_FROM_IMF             # [SD] single stars with masses drawn from the IMF
GALSF_SINGLE_STARS_EVOLUTION_TABLES     # [SD] stellar evolution from the stella-tables tables
GALSF_SINGLE_STARS_COLLECT_GAS_FROM_NEIGHBORS  # [SD] a new star collects its drawn mass from the gas around it
GALSF_SINGLE_STARS_SF_CRITERION         # [SD] Stella star-formation criterion
## feedback
GALSF_FB_MECHANICAL                     # [SD] mechanical feedback (SNe, winds, AGB, Type Ia)
GALSF_FB_MECHANICAL_MASS_KERNEL_WEIGHTS # [SD] feedback shared over the source kernel, weights mass x kernel
GALSF_FB_MECHANICAL_BEFORE_HYDRO_FORCES # deposit in the force call, before the hydro forces
GALSF_SINGLE_STARS_WINDS                # stellar winds during the stars' lives (not part of STELLA_DEFAULTS)
GALSF_SINGLE_STARS_TYPE_IA              # [SD] Type Ia supernovae of white-dwarf remnants
GALSF_SINGLE_STARS_TYPE_IA_CHANDRASEKHAR_MATTER  # [SD] a Type Ia is the table's M_Ch of Ia matter
GALSF_FB_PHOTOIONIZATION_PER_DIRECTION  # photoionisation per HEALPix direction
GALSF_SINGLE_STARS_PHOTOION_EVERY_STEP  # [SD] every ionising star solves every step, overlaps in star ID order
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
COOL_METAL_LINES_BY_SPECIES             # [SD] metal-line cooling by species
SGCHEM                                  # SGChem non-equilibrium chemistry
CHEMISTRYNETWORK=5                      # network 5: H, H2, CO
#SGCHEM_NUV_OPTICAL_FROM_STELLAR_BANDS   # off: on only in the zoom (with radiation pressure the bands reach the chemistry anyway; set 1 keeps stella_dev's set-1 chemistry)
SGCHEM_DGR_REMY_RUYER14                 # [SD] dust-to-gas ratio of Remy-Ruyer+14 below 0.26 Zsun
WSS_CIE_COOL                            # [SG] WSS CIE metal-line cooling above 1e4 K
CO_SHIELDING                            # [SG] CO self- and H2 cross-shielding (Visser+09)
SGCHEM_CELL_GRAIN_HEATING_FIELD         # [SG] grain heating from the cell's field
GALSF_RESOLVEDISM_METALS_INDIVIDUAL     # [SG] chemistry element abundances from the cell metals
METALS                                  # metals
GALSF_SINGLE_STARS_IC_ELEMENTS_FROM_METALLICITY  # [SD] an IC Metallicity sets the total Z of the solar element pattern
TURB_DIFF_METALS                        # turbulent metal diffusion
GALSF_SINGLE_STARS_27_ELEMENT_YIELDS    # 27-element yields from the tables
GALSF_SINGLE_STARS_METAL_ORIGIN_TRACERS # metal tracers by source (SN, AGB, winds, Type Ia)
## outputs
OUTPUT_TEMPERATURE
OUTPUT_GRADIENT_VEL
OUTPUT_TIMESTEP
OUTPUT_COOLRATE
OUTPUT_INDIVIDUAL_COOLRATES
OUTPUT_SGCHEM_RADIATION_FIELDS
OUTPUT_MASS_METAL_ENERGY_LEDGER         # mass, metal and energy books (ledger.txt)
GALSF_SINGLE_STARS_EVENT_LOGS           # per-event logs of the single stars
## derived by precompiler_logic.h from the lines above (not set by hand; the run prints them under the effective settings):
#   ADAPTIVE_GRAVSOFT_FORGAS ADAPTIVE_GRAVSOFT_SYMMETRIZE_FORCE_BY_AVERAGING GALSF_FB_FIRE_RT_LOCALRP
#   GALSF_FB_MECHANICAL_SNE_THERMAL_ONLY GALSF_GENERATIONS HYDRO_FIX_MESH_MOTION MERGE_SPLIT_LIMIT_KINETIC_DISSIPATION
#   METALS_EXACT_PAIRWISE_EXCHANGE METALS_EXTRA_PASSIVE_SPECIES OUTPUT_SOFTENING RT_GENERIC_USER_FREQ RT_LYMAN_WERNER RT_NUV
#   RT_OPTICAL_NIR RT_PHOTOELECTRIC RT_SEPARATELY_TRACK_LUMPOS RT_SOURCES RT_SPEEDOFLIGHT_REDUCTION SINK_CALC_DISTANCES
#   SLOPE_LIMITER_TOLERANCE STOP_WHEN_BELOW_MINTIMESTEP WAKEUP_TARGET_BIN_PARAMETER
# options, each off by default
#CR_SCALE_WITH_G0                       # cosmic-ray rate scaled with the stars' field
#COSMIC_RAY_FLUID                       # CR fluid: also CRFLUID_DIFFUSION_MODEL=7 and the CosmicRay* parameters
#CRFLUID_DIFFUSION_MODEL=7
#KETJU_REGULARIZATION                   # stars are at fixed softening (ADAPTIVE_GRAVSOFT_FORALL=1)
#KETJU_MERGE_STARS
