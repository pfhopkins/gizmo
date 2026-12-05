HYDRO_MESHLESS_FINITE_MASS              # MFM hydro
DO_DENSITY_AROUND_NONGAS_PARTICLES      # [SD] kernel lengths and densities around stars (feedback kernels)
BOX_PERIODIC                            # periodic box
GALSF                                   # [SD] star formation
GALSF_RESOLVEDISM                       # [SD] single stars with masses drawn from the IMF
GALSF_RESOLVEDISM_STELLAR_TABLES        # [SD] stellar evolution from the stella-tables tables
GALSF_RESOLVEDISM_TABLES_PHASE_MATCHED_LOOKUP  # table age lookups read each grid star at the same fraction of its own lifetime (STL-391, 392, 411; Stella default, as stella_dev 2d2ba1828)
GALSF_RESOLVEDISM_SAMPLE_IMF            # [SD] a new star collects its drawn mass from the gas around it
GALSF_SFR_CRITERION=(64)                # Stella star-formation criterion, Jeans mass (defines GALSF_RESOLVEDISM_SF_CRITERION)
GALSF_FB_MECHANICAL                     # [SD] mechanical feedback (SNe, winds, AGB, Type Ia)
GALSF_FB_MECHANICAL_MASS_KERNEL_WEIGHTS # [SD] feedback shared over the source kernel, weights mass x kernel
RESOLVED_ISM_FB_AFTER_CLOSING_KICK      # all stellar feedback after the closing kick, hydro pass redone after SN/Ia deposits
GALSF_RESOLVEDISM_TYPE_IA               # [SD] Type Ia supernovae of white-dwarf remnants
GALSF_RESOLVEDISM_TYPE_IA_CHANDRASEKHAR_MATTER # [SD] a Type Ia is the table's M_Ch of Ia matter
WAKEUP_MERGE_SPLIT_FROM_OWN_TIMESTEP    # receiver wake after feedback deposits (STL-183/STL-559): woken cells start on their own timestep
RESOLVED_ISM_FB_RAISES_RECEIVER_SIGNAL_SPEED  # receiver wake after feedback deposits (STL-183/STL-559): a deposit raises the receiver's signal speed
METALS                                  # metals
TURB_DIFF_METALS                        # turbulent metal diffusion
OUTPUT_GRADIENT_VEL
OUTPUT_TIMESTEP
OUTPUT_MASS_METAL_ENERGY_LEDGER         # mass, metal and energy books (ledger.txt)
OUTPUT_MASS_BALANCE_STEP_CHECKPOINTS    # mass balance at checkpoints in the step (mass_balance_steps.txt) and by metal origin (mass_balance_origin.txt), as stella_dev
OUTPUT_ADDITIONAL_RUNINFO               # energy.txt, and cpu.txt every step (energy books, timings)
GALSF_RESOLVEDISM_EVENT_LOGS            # per-event logs of the single stars
GALSF_GENERATIONS=1                     # [PL] star particles one gas cell may form
GALSF_FB_MECHANICAL_SNE_THERMAL_ONLY    # [PL] single-star supernovae: thermal energy only
GALSF_FB_MASS_RETURN_EVENTS             # [PL] the mechanical feedback loop also returns stellar mass
METALS_EXACT_PAIRWISE_EXCHANGE          # [PL] pairwise metal exchange conserving metal mass to round-off
MERGE_SPLIT_LIMIT_KINETIC_DISSIPATION   # [PL] merges that would dissipate too much kinetic energy are vetoed
MERGE_SPLIT_LIMIT_KINETIC_DISSIPATION_ALL_GAS  # [PL] that veto for all gas pairs
SLOPE_LIMITER_TOLERANCE=1               # [PL] hydro slope-limiter tolerance
WAKEUP_TARGET_BIN_PARAMETER             # [PL] woken cells' bin set by the parameter WakeupTargetBin
STOP_WHEN_BELOW_MINTIMESTEP             # [PL] the run stops if a step falls below MinSizeTimestep
SELFGRAVITY_OFF
EOS_GAMMA=(5.0/3.0)
OUTPUT_ENERGY_STEP_TRACE
OUTPUT_IN_DOUBLEPRECISION
INPUT_READ_STELLA_STARS                 # the flag under test: fresh starts keep the single stars of the initial conditions
