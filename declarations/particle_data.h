/* This structure holds all the information that is stored for each particle of the simulation. */

extern ALIGN(32) struct particle_data
{
    short int Type;                 /*!< flags particle type.  0=gas, 1=halo/high-res dm, 2=alt dm/disk/collisionless, 3=pic/dust/bulge/alt dm, 4=new stars, 5=sink */
    short int TimeBin;
    MyIDType ID;                    /*! < unique ID of particle (assigned at beginning of the simulation) */
    MyIDType ID_child_number;       /*! < child number for particles 'split' from main (retain ID, get new child number) */
#ifndef SINK_WIND_SPAWN
    int ID_generation;              /*! < generation (need to track for particle-splitting to ensure each 'child' gets a unique child number */
#else
    MyIDType ID_generation;
#endif
    
    integertime Ti_begstep;         /*!< marks start of current timestep of particle on integer timeline */
    integertime Ti_current;         /*!< current time of the particle */
#if defined(PRECISION_DIET) && (PRECISION_DIET >= 2)
    MyFloat KernelRadius;           /*!< search radius around particle for neighbors/interactions (=2 layout: in the alignment hole before Pos, so a neighbour-search candidate touches one cache line less) */
#endif
    
    ALIGN(32) Vec3<MyDouble> Pos;   /*!< particle position at its current time */
    MyDouble Mass;                  /*!< particle mass */

    Vec3<MyDouble> Vel;             /*!< particle velocity at its current time */
    Vec3<MyDouble> dp;
    MyScratchFloat Particle_DivVel;        /*!< velocity divergence of neighbors (for predict step) */
    
    Vec3<MyDouble> GravAccel;       /*!< particle acceleration due to gravity */
#ifdef GRAVACCEL_RETAINED_ON_SKIPPED_WALK
    Vec3<MyDouble> GravAccel_Retained; /*!< tree part of GravAccel (walked or extrapolated), before analytic terms and forces added after gravity: what a skipped walk advances (precompiler_logic.h) */
#endif
#ifdef PMGRID
    Vec3<MyFloat> GravPM;           /*!< particle acceleration due to long-range PM gravity force */
#endif
    MyScratchFloat OldAcc;                    /*!< magnitude of old gravitational force. Used in relative opening criterion */
#ifdef SPECIAL_POINT_MOTION
    Vec3<MyFloat> Acc_Total_PrevStep;  /*!< old total acceleration on a given cell/particle */
#endif
#ifdef HERMITE_INTEGRATION
    Vec3<MyFloat> Hermite_OldAcc;
    Vec3<MyFloat> OldPos;
    Vec3<MyFloat> OldVel;
    Vec3<MyFloat> OldJerk;
#ifdef STARS_HERMITE_DIRECT_GRAVITY
    MyDouble Hermite_dt_ratio; /*!< Aarseth step / last step, from the last corrector; 0 = none yet */
#endif
#ifdef KETJU_REGULARIZATION
    short int HermiteHistoryStale;      /*!< 1 when particle just exited a KETJU chain — fall back to KDK for one step until OldX is reseeded */
#endif
#ifdef HERMITE_SYMMETRIC_TIMESTEP_ACTIVE
    MyDouble dt_crit_last;  /*!< step criterion (code time, all factors and caps, not quantised) from the latest get_timestep call; 0 if not Hermite-eligible then */
    MyDouble dt_crit_prev;  /*!< dt_crit_last as it stood when the current step started */
#endif
#endif
#ifdef COUNT_MASS_IN_GRAVTREE
    MyFloat TreeMass;  /*!< Mass seen by the particle as it sums up the gravitational force from the tree - should be equal to total mass, a useful debug diagnostic  */
#endif
#if defined(EVALPOTENTIAL) || defined(COMPUTE_POTENTIAL_ENERGY) || defined(OUTPUT_POTENTIAL)
    MyScratchFloat Potential;        /*!< gravitational potential */
#if defined(EVALPOTENTIAL) && defined(PMGRID)
    MyFloat PM_Potential;
#endif
#ifdef PM_EXACT_SELF_POTENTIAL_DIAG
    MyFloat PM_SelfPotential; /*!< particle's own share of PM_Potential (energy diagnostics only) */
#endif
#ifdef TREE_SHORTRANGE_POT_FROM_FORCE_DIAG
    MyFloat TreePotForceCorr; /*!< force-consistent minus stored tree pair potential inside the softening (energy diagnostics only) */
#endif
#endif
#if defined(GALSF_SFR_TIDAL_HILL_CRITERION) || defined(TIDAL_TIMESTEP_CRITERION) || defined(COMPUTE_JERK_IN_GRAVTREE) || defined(OUTPUT_TIDAL_TENSOR) || defined(ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION)
#define COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
    SymmetricTensor2<MyScratchFloat> tidal_tensorps;     /*!< tidal tensor (=second derivatives of grav. potential) */
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    MyScratchFloat tidal_tensor_mag_prev;                /*!< saved frobenius norm of the tidal tensor, from the previous timestep >*/
    SymmetricTensor2<MyScratchFloat> tidal_tensorps_prevstep; /*!< save the entire tensor if this is active >*/
    MyFloat tidal_zeta;                                  /*!< also need to calculate an analog of the ags zeta variable here >*/
#endif
#ifdef PMGRID
    SymmetricTensor2<MyScratchFloat> tidal_tensorpsPM;   /*!< for TreePM simulations, long range tidal field */
#endif
#endif
    
#ifdef SNE_BROADCAST_TIMESTEP
    MyFloat SNe_ArrivalTime; /*!< earliest time after an SN that its ejecta can reach this cell; caps the next step it chooses */
#endif
#ifdef ADAPTIVE_TREEFORCE_UPDATE
    MyFloat time_since_last_treeforce;
    MyFloat tdyn_step_for_treeforce;
#ifndef COMPUTE_JERK_IN_GRAVTREE
#define COMPUTE_JERK_IN_GRAVTREE
#endif
#endif
    
#ifdef COMPUTE_JERK_IN_GRAVTREE
    Vec3<double> GravJerk;
#endif
    
#ifdef GALSF
    MyFloat FormationTime;     /*!< All.Time at which this star or sink formed, or this gas cell was spawned (a scale factor in
                                    comoving runs: take elapsed times from the accessors next to evaluate_stellar_age_Gyr) */
#endif
#ifdef METALS
    MyFloat Metallicity[NUM_METAL_SPECIES]; /*!< metallicity (species-by-species) of gas or star particle */
#endif
#ifdef GALSF_SFR_IMF_VARIATION
    MyFloat IMF_Mturnover; /*!< IMF turnover mass [in solar] (or any other parameter which conveniently describes the IMF) */
    MyFloat IMF_FormProps[N_IMF_FORMPROPS]; /*!< formation properties of star particles to record for output */
#endif
#ifdef GALSF_SFR_IMF_SAMPLING
    MyFloat IMF_NumMassiveStars; /*!< number of massive stars to associate with this star particle (for feedback) */
#ifdef GALSF_SFR_IMF_SAMPLING_DISTRIBUTE_SF
    MyFloat TimeDistribOfStarFormation; /*!< free-fall time at the moment of star formation, which defines for this particle the delay distribution for forming the relevant O-stars */
    MyFloat IMF_WeightedMeanStellarFormationTime; /*!< O-star-number-weighted mean formation time; stellar evolution measures the age from it instead of FormationTime */
#endif
#endif
    
#if !(defined(PRECISION_DIET) && (PRECISION_DIET >= 2))
    MyFloat KernelRadius;           /*!< search radius around particle for neighbors/interactions */
#endif
    MyFloat NumNgb;                 /*!< neighbor number around particle */
    MyScratchFloat DrkernNgbFactor;        /*!< correction factor needed for varying kernel lengths */
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
    MyScratchFloat DensityAroundParticle;         /*!< gas density in the neighborhood of the collisionless particle (evaluated from neighbors) */
#endif
#if defined(DO_DENSITY_AROUND_NONGAS_PARTICLES) || defined(COOLING)
    Vec3<MyScratchFloat> GradRho;          /*!< gas density gradient evaluated simply from the neighboring particles, for collisionless centers */
#endif
#if defined(RT_USE_TREECOL_FOR_NH) && !defined(RT_TREECOL_GAS_TARGETS_ONLY)
    MyFloat ColumnDensityBins[TREECOL_NSPECIES][RT_USE_TREECOL_FOR_NH];     /*!< angular bins for column density, per column species */
#endif
#ifdef RT_TREECOL_EFFECTIVE_COLUMN_FOR_NH
    MyFloat SigmaEff;              /*!< effective column density -log(avg(exp(-sigma))) averaged over column density bins from the gravity tree (does not include the self-contribution) */
#endif
#ifdef GALSF_RESOLVEDISM_G0_VARIABLE
    MyFloat UV_luminosity;                /*!< FUV luminosity [erg/s], 6-13.6 eV (tree-ray) or 8-13.6 eV (M1 RT) */
    MyFloat PE_luminosity;                /*!< FUV luminosity [erg/s], 8-13.6 eV (RT_PHOTOELECTRIC bin; UV - PE = 6-8 eV bin) */
    MyFloat LW_luminosity;                /*!< Lyman-Werner luminosity [erg/s], 11.2-13.6 eV (for H2 photodissociation) */
#ifdef GALSF_RESOLVEDISM_NUV_VARIABLE
    MyFloat NUV_luminosity;               /*!< near-UV luminosity [erg/s], 3.4-8 eV */
#endif
#ifdef GALSF_RESOLVEDISM_OPT_VARIABLE
    MyFloat OPT_luminosity;               /*!< optical+NIR luminosity [erg/s], 0.4-3.4 eV */
#endif
#ifdef GALSF_RESOLVEDISM_PHOTOION
    MyFloat Lyman_photons_per_sec;        /*!< ionizing photon rate [sec^-1] */
#endif
#ifdef TREE_RAY_PI
    MyFloat Ion_luminosity;               /*!< ionizing (>13.6 eV) luminosity [erg/s] = Q_ion * <hnu>=27.2 eV (TreeRay PI band) */
#endif
#endif
#ifdef GALSF_RESOLVEDISM_PER_PARTICLE_STAR_MODEL
    signed char StarModel;     /* owner model of a star (STAR_MODEL_*), fixed at birth */
#endif
#ifdef GALSF_RESOLVEDISM_SAMPLE_IMF
    int sampled;                          /*!< flag: 1 if IMF has been sampled for this star */
    MyFloat MstarSampleIMF[N_STELLAR_MASS]; /*!< individual stellar masses from IMF sampling */
#endif
#ifdef GALSF_RESOLVEDISM_POPIII_STARS
    signed char PopIIIStar;               /*!< 1: formed through the Pop III channel (pristine gas, Pop III IMF) */
#endif
#if defined(GALSF_RESOLVEDISM_SAMPLE_IMF) || defined(GALSF_RESOLVEDISM_STOCHASTIC_IMF)
    MyFloat FormationDensity;             /*!< physical gas density at time of star formation (code units * cf_a3inv at formation) */
#endif
#ifdef GALSF_RESOLVEDISM_STELLAR_TABLES
    MyFloat BirthMetallicity;             /*!< total metallicity Z at birth, for table lookups */
#ifdef STELLA_ORIGIN_LABELS_THROUGH_STARS
    MyFloat BirthMetalMassFrom[N_METAL_ORIGIN_SLOTS]; /*!< origin labels of the gas the star formed from, per unit birth mass (slots as CellP.MetalMassFrom) */
#endif
#endif
/* GALSF_RESOLVEDISM_METALS_INDIVIDUAL: per-species mass fractions live in P[].Metallicity[NUM_METAL_SPECIES=28]:
 *   [0] = total Z, [1] = H, [2] = He, [3..27] = C..Zn; slot = MET_OF(StellarElement) (see precompiler_logic.h).
 * No separate ElementAbundance[] array is stored. */
#if defined(SGCHEM) && (CHEMISTRYNETWORK == 17)
    MyFloat DeuteriumAbundance;       /*!< total D mass fraction (free + D+ + HD), for diffusion of D pool in network 17 */
#endif
#ifdef GALSF_RESOLVEDISM_WINDS
    MyFloat WindMassAccum;       /*!< accumulated wind mass since last injection [Msun] (used for momentum) */
    MyFloat WindMomentumAccum;   /*!< accumulated wind momentum magnitude [Msun * km/s] */
    MyFloat M_current_old;       /*!< M_current at start of previous timestep [Msun] */
    MyFloat last_wind_log_age;   /*!< log10(age in yr) at last wind injection, for telescoping cumulative-table lookup */
#endif
#ifdef GALSF_RESOLVEDISM_FB
    /* Σ_j (Mass_j × kernel.wk) measured by a FB weighting pre-pass.  Used as the
     * bit-exact normalizer in the FB injection pass (replacing stale
     * P[i].DensityAroundParticle): wk_j_normalized = Mass_j × kernel.wk /
     * FB_Area_weighted_sum → Σwk = 1 by construction → all per-event sums
     * (Mej, Esne, p_ejecta, yields[k]) conserve exactly.  STARFORGE pattern
     * adapted from mechanical_fb.cc:282.  Zeroed before each weighting pass. */
    MyDouble FB_Area_weighted_sum;
    /* Particle mass [Msun] snapshotted in resolvedism_determine_SNe() at the
     * moment SNe_ThisTimeStep is set (death detection).  The FB walks later
     * drain P[i].Mass down to ~rem_mass, so the bookkeeping loop in
     * resolvedism_inject_fb_energy() must use this snapshot value to log the
     * actual ejecta mass (M_at_SN_trigger - rem_mass) rather than the post-walk
     * residual (~0).  Reset to -1 when bookkeeping is done. */
    MyFloat M_at_SN_trigger;
    MyDouble FB_VecSum[3];  /* Σ_j Mass_j W_j r̂_j from the momentum weighting pass (direction symmetrisation) */
    MyDouble FB_QnormSum;   /* Σ_j |w_j (r̂_j - m)| from the wind/AGB or radp normalisation pass */
    MyDouble FB_RecoilAccum[3]; /* momentum deposited this walk (all returns); applied once after the walk */
    char FB_Deposited;      /* this step's flagged event reached gas (set by the FB passes) */
#ifdef GALSF_RESOLVEDISM_TYPE_IA
#endif
    MyDouble FB_DepositedP, FB_DepositedZ; /* momentum (sum |dp_j|, physical code units) and metal mass the walks delivered for this star: what the ledger books */
    short FB_NoDepositCount; /* consecutive steps an event found no gas; reset on success */
#ifdef GALSF_RESOLVEDISM_SN_SPAWN
    /* SN ejecta-spawn prototype (2026-07-05): when the FB kernel holds less gas than
     * ~f*Mej (f = flag value), the SN is NOT kernel-deposited; instead the payload is
     * stored here and a new gas cell (mass+THERMAL energy+yields; v=v_star) is created
     * in merge_split_routine's safe phase; the split/merge machinery then regularizes
     * it to local resolution and hydro drives the blast. Inert without the flag. */
    int SN_SpawnPending;                              /*!< 1 = payload waiting to spawn */
    MyFloat SpawnEjMass;                              /*!< code-mass ejecta */
    MyFloat SpawnEjEnergy;                            /*!< code thermal energy (1e51 erg) */
    MyFloat SpawnEjZ[NUM_RESOLVEDISM_ELEMENTS];       /*!< code-mass yields per element */
    MyFloat FB_KernelGasMass;                         /*!< gas mass measured in FB weight walk */
#endif
#ifdef GALSF_RESOLVEDISM_FB_HEALPIX
    /* GRIFFIN-style solid-angle-uniform FB injection (Lahen+23; 2026-07-05): the
     * weighting walk counts gas neighbors per 12 HEALPix base pixels around the star;
     * the injection walk then weights each receiver 1/(N_occupied_pix * N_in_pixel)
     * instead of kernel wk — isotropic deposition, no funnelling into the nearest
     * dense clump (Lahen+23 fig. 4). Sum of weights = 1 exactly by construction. */
    MyFloat FB_HpxCount[12];
#endif
#endif
#ifdef GALSF_RESOLVEDISM_TYPE_IA
    MyFloat M_drawn_Ia;          /*!< original drawn mass for Type Ia DTD [Msun], >0 = WD eligible */
#endif
#ifdef GALSF_RESOLVEDISM_STOCHASTIC_IMF
    MyFloat Mstar;                        /*!< single massive-star mass assigned to particle */
#endif
#if defined(RT_SOURCE_INJECTION)
    MyScratchFloat KernelSum_Around_RT_Source; /*!< kernel summation around sources for radiation injection (save so can be different from 'density') */
#endif
    
#ifdef GALSF_RESOLVEDISM_FB
    MyFloat InternalEnergyAroundParticle; /*!< mass-weighted ambient internal energy around star (from density loop) */
#endif
#ifdef GALSF_RESOLVEDISM_DUST
    MyFloat DGR_around; /*!< kernel-weighted local dust-to-gas ratio around star (from density loop) */
#endif
#if defined(GALSF_FB_MECHANICAL) || defined(GALSF_FB_THERMAL) || defined(GALSF_RESOLVEDISM_FB)
    MyFloat SNe_ThisTimeStep; /* flag that indicated number of SNe for the particle in the timestep */
#ifdef GALSF_RESOLVEDISM_PER_PARTICLE_STAR_MODEL
    MyFloat StellaFBEvent_ThisTimeStep; /* Stella event code: 1=SN, 2=AGB death, 3=wind, 4=Ia, -1=done */
#endif
#ifdef GALSF_FB_FIRE_STELLAREVOLUTION
    MyFloat MassReturn_ThisTimeStep; /* gas return from stellar winds */
#ifdef GALSF_FB_FIRE_RPROCESS
    MyFloat RProcessEvent_ThisTimeStep; /* R-process event tracker */
#endif
#ifdef GALSF_FB_FIRE_AGE_TRACERS
    MyFloat AgeDeposition_ThisTimeStep; /* age-tracer deposition */
#endif
#endif
#endif
#ifdef GALSF_FB_MECHANICAL
#define AREA_WEIGHTED_SUM_ELEMENTS 12 /* number of weights needed for full momentum-and-energy conserving system */
    MyFloat Area_weighted_sum[AREA_WEIGHTED_SUM_ELEMENTS]; /* normalized weights for particles in kernel weighted by area, not mass */
#endif
#ifdef GALSF_FB_FIRE_RT_LOCALRP
    MyFloat NewStar_Momentum_For_JetFeedback; /* amount of momentum to return from protostellar jet sub-grid model */
#endif
    
#if defined(GRAIN_FLUID)
    MyFloat Grain_Size;
    MyFloat Gas_Density;
    MyFloat Gas_InternalEnergy;
    Vec3<MyFloat> Gas_Velocity;
    MyFloat Grain_AccelTimeMin;
#if defined(GRAIN_BACKREACTION)
    Vec3<MyFloat> Grain_DeltaMomentum;
#endif
#if defined(GRAIN_LORENTZFORCE)
    Vec3<MyFloat> Gas_B;
#endif
#endif
#if defined(PIC_MHD)
    short int MHD_PIC_SubType;
#endif
    
#if defined(SINK_PARTICLES)
    MyIDType SwallowID;
    int IndexMapToTempStruc;   /*!< allows for mapping to SinkTempInfo struc */
    short int SinkSubType;     /*!< 0=SMBH (from IC or seeded), 1=stellar-mass BH (from dead star) */
#ifdef SINK_WIND_SPAWN
    MyFloat unspawned_wind_mass;    /*!< tabulates the wind mass which has not yet been spawned */
#ifdef SINGLE_STAR_FB_JETS
    MyFloat unspawned_jet_mass;    /*!< separate reservoir for jet (accretion) mass not yet spawned; jets and MS winds bank into their own reservoirs and only whichever currently dominates (P.wind_mode) actually drains via discrete spawning, see sink.cc */
#endif
#endif
#ifdef SINK_COUNTPROGS
    int Sink_CountProgs;
#endif
    MyFloat Sink_Mass;
    MyFloat Sink_Formation_Mass; /* initial mass of sink (total particle) when it formed */
#ifdef SINK_RIAF_SUBEDDINGTON_MODEL
    MyFloat Sink_Mdot_ROI;
    MyFloat Sink_ROI;
#endif
#if defined(SINK_GRAVCAPTURE_FIXEDSINKRADIUS)
    MyFloat SinkRadius;
#endif
#ifdef SINK_INTERACT_ON_GAS_TIMESTEP
    MyFloat dt_since_last_gas_search; /* keep track of time since the sink's last neighbor search and gas interaction (for feedback/accretion) */
    short int do_gas_search_this_timestep; /* flag for deciding whether to do gas stuff for a given timestep */
#endif
#ifdef GRAIN_FLUID
    MyFloat Sink_Dust_Mass;
#endif
#ifdef RT_REINJECT_ACCRETED_PHOTONS
    MyFloat Sink_accreted_photon_energy;
#endif
#ifdef SINGLE_STAR_SINK_DYNAMICS
    MyFloat SwallowTime; /* freefall time of a particle onto a sink particle  */
#endif
#if defined(SINGLE_STAR_TIMESTEPPING)
    MyFloat Sink_SurroundingGasVel; /* Relative speed of sink to surrounding gas  */
#endif
#if (SINGLE_STAR_SINK_FORMATION & 8)
    int Sink_Ngb_Flag; /* whether or not the gas lives in a sink's hydro stencil */
#endif
#ifdef SINK_ALPHADISK_ACCRETION
    MyFloat Sink_Mass_Reservoir;
#endif
#if defined(SINK_SWALLOWGAS) && !defined(SINK_GRAVCAPTURE_GAS)
    MyFloat Sink_AccretionDeficit; /* difference between continuously-accreted and discretely-accreted masses, needs to be evolved to ensure exact conservation with some modules */
#endif
#ifdef SINK_FOLLOW_ACCRETED_ANGMOM
    Vec3<MyFloat> Sink_Specific_AngMom;
#endif
#ifdef SINK_RETURN_BFLUX
    Vec3<MyDouble> B;
#endif
#ifdef JET_DIRECTION_FROM_KERNEL_AND_SINK
    MyFloat Mgas_in_Kernel;
    Vec3<MyFloat> Jgas_in_Kernel;
#endif
    MyFloat Sink_Mdot;
    int Sink_TimeBinGasNeighbor;
#if defined(SINGLE_STAR_TIMESTEPPING)
    MyFloat Sink_dr_to_NearestGasNeighbor;
#endif
#ifdef SINK_REPOSITION_ON_POTMIN
    Vec3<MyFloat> Sink_PotentialMinimumOfNeighborsPos;
    MyFloat Sink_PotentialMinimumOfNeighbors;
#endif
#endif  /* if defined(SINK_PARTICLES) */
#ifdef SINK_SEED_FROM_LOCALGAS_TOTALMENCCRITERIA
    MyFloat MencInRcrit;
#endif
    
    
#ifdef SINK_CALC_DISTANCES
    MyFloat Min_Distance_to_Sink;
    Vec3<MyFloat> Min_xyz_to_Sink;
#ifdef SPECIAL_POINT_MOTION
    Vec3<MyFloat> vel_of_nearest_special;
    Vec3<MyFloat> acc_of_nearest_special;
#ifdef SPECIAL_POINT_WEIGHTED_MOTION
    MyFloat weight_sum_for_special_point_smoothing;
#endif
#endif
#ifdef STARS_APPROACH_TIMESTEP
    MyFloat Min_Sink_Freefall_time; /* as below, for Type-4 stars */
    MyFloat Min_Sink_Approach_Time;
#endif
#ifdef SINGLE_STAR_TIMESTEPPING
    MyFloat Min_Sink_Freefall_time;
    MyFloat Min_Sink_Approach_Time;
#ifdef KETJU_REGULARIZATION
    /* KETJU also needs COM-frame quantities to size the host step for chain
     * members: COM_dt_tidal sets dt_tidal and COM_GravAccel sets the
     * acceleration-based dt (otherwise the chain partner's gravity dominates
     * P[i].GravAccel and forces a tiny dt regardless of any tidal fix). */
    MyDouble COM_dt_tidal;
    Vec3<MyDouble> COM_GravAccel;
#endif
#ifdef SINGLE_STAR_FB_TIMESTEPLIMIT
    MyFloat MaxFeedbackVel; // maximum signal velocity of any feedback mechanism emanating from the star
    MyFloat Min_Sink_FeedbackTime;  // minimum time for feedback to arrive from a star
#endif
#endif
#endif
    
    
#ifdef SINGLE_STAR_STARFORGE_PROTOSTELLAR_EVOLUTION
    MyFloat ProtoStellarStageStartTime; /*!< All.Time at which the sink entered its current ProtoStellarStage (its ZAMS time from stage 5 on) */
    MyFloat ProtoStellarRadius_inSolar; /*!< protostellar radius (also tracks evolution from protostar to ZAMS star) */
    int ProtoStellarStage; /* Track the stage of protostellar evolution, 0: pre collapse, 1: no burning, 2: fixed Tc burning, 3: variable Tc burning, 4: shell burning, 5: main sequence, 6: supernova, see Offner 2009 Appendix B*/ //IO flag IO_STAGE_PROTOSTAR
    MyFloat Mass_D; /* Mass of gas in the protostar that still contains D to burn */ // IO flag IO_MASS_D_PROTOSTAR
    MyFloat StarLuminosity_Solar; /* the total luminosity of the star in L_solar units*/ //IO flag IO_LUM_SINGLESTAR
    MyFloat ZAMS_Mass; /* The mass the star has when reaching the main sequence */ //IO flag IO_ZAMS_MASS
#ifdef SINGLE_STAR_FB_WINDS
    MyFloat Wind_direction[6]; // direction of wind launches, to reduce anisotropy launches go along a random axis then a random perpendicular one, then one perpendicular to both.
    int wind_mode; // tells what kind of wind model to use, 1 for particle spawning and 2 for using the FIRE wind module
    double wind_mode_change_time; /* All.Time of the last wind mode change, read by the spawning hysteresis. Double because it stores
                              All.Time: at large code times a float's quantum exceeds the interval between evaluations, the stored
                              value stops moving, and the hysteresis clock reads zero elapsed forever -- pinning the mode. */
#endif
#ifdef  SINGLE_STAR_FB_SNE
    MyFloat Mass_final; //final mass of the star before going SN (Since this is not saved to snapshots, hard restarts in the middle of spawning an SN will do weird things)
#endif
#endif

#ifdef STARS_INTEGRATED_BY_RUMI
    Vec3<MyDouble> RumiTargetPos;  /* RUMI++ end-of-step position (the chord drift reaches it to roundoff) */
    Vec3<MyDouble> RumiTrueVel;    /* RUMI++ end-of-step velocity, swapped in after the drift */
    Vec3<MyDouble> RumiStartVel;   /* velocity at the start of the step (outputs there) */
    Vec3<MyDouble> RumiMidPos, RumiMidVel; /* RUMI++ state at an output inside the step */
    Vec3<MyDouble> RumiDirectAcc;  /* exact star-star acceleration of a not-yet-member (G-free), taken out of its opening kick when it joins */
    integertime RumiTiStart, RumiTiEnd, RumiMidTi; /* the RUMI++ step this star is on; the output inside it (-1: none) */
    short int RumiIntegrated;      /* 1 while on a RUMI++ step */
    short int RumiMember;          /* 1 once integrated by RUMI++ (joined the members' common bin) */
#endif
#ifdef KETJU_REGULARIZATION
    MyDouble KetjuFinalVel[3];  /* true physical velocity from KETJU, swapped in after drift */
    short int KetjuIntegrated;  /* 1 if this particle was KETJU-integrated this step */
    MyIDType KetjuChainID;      /* shared ID of the KETJU chain this particle is in (= smallest member ID); 0 if not in a chain. Used by the tree walk and the direct star sum to skip same-chain Type-5 neighbors when accumulating Min_Sink_Approach_Time / Min_Sink_Freefall_time, so dt_2body reflects only non-chain encounters. */
#ifdef KETJU_SINKS
    MyDouble KetjuSpin[3];     /* BH spin angular momentum vector S [length*mass*velocity units] */
#endif
#ifndef SINGLE_STAR_TIMESTEPPING
    MyDouble COM_dt_tidal;      /* chain-external tidal timescale of a chain member (ketju_compute_com_quantities); 0 = not set */
    Vec3<MyDouble> COM_GravAccel; /* chain-external gravitational acceleration of a chain member */
#endif
#ifdef KETJU_PN_REMNANT_TAG
    signed char RemnantType;   /* StellarRemnantType code; -1 = still a live star, set at SN time */
#endif
#ifdef KETJU_TYPE4_STARS
    double KetjuTreeSoft[2], KetjuTreeZeta[2]; /* softening/zeta the last gravity call used ([0] target, [1] secondary) */
    double KetjuTreeMass; /* mass the last gravity call used (0: not recorded) */
    double KetjuTargetPos[3];    /* exact absolute end-of-step position of a chain member; snapped to after the drift so the tree sees what the negative half-kick subtracted */
    double KetjuChainSphere[4];  /* chain bounding sphere (center, radius; comoving) at the end of the MSTAR step: the tree opens nodes overlapping it */
    double KetjuTrueVel[3];      /* MSTAR end-of-step velocity before the second negative half-kick: what a snapshot at the step end should show */
#endif
#endif

#if defined(DM_SIDM)
    double dtime_sidm; /*!< timestep used if self-interaction probabilities greater than 0.2 are found */
    long unsigned int NInteractions; /*!< Total number of interactions */
#endif
    
#if defined(SUBFIND)
    int GrNr;
    int SubNr;
    int DM_NumNgb;
    unsigned short targettask, origintask2;
    int origintask, submark, origindex;
    MyFloat DM_KernelRadius;
    union
    {
        MyFloat DM_Density;
        MyFloat DM_Potential;
    } u;
    union
    {
        MyFloat DM_VelDisp;
        MyFloat DM_BindingEnergy;
    } v;
#ifdef FOF_DENSITY_SPLIT_TYPES
    union
    {
        MyFloat int_energy;
        MyFloat density_sum;
    } w;
#endif
#endif
    
    float GravCost[GRAVCOSTLEVELS];   /*!< weight factor used for balancing the work-load */
    
#ifdef WAKEUP
    integertime dt_step;
#endif
    
#if defined(FIRE_SUPERLAGRANGIAN_JEANS_REFINEMENT) || defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM)
    MyFloat Time_Of_Last_MergeSplit;
#endif
    
#ifdef SPECIAL_POINT_WEIGHTED_MOTION
    MyFloat Time_Of_Last_SmoothedVelUpdate;
#endif
    
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || defined(AGS_KERNELRADIUS_CALCULATION_IS_ACTIVE)
    MyScratchFloat AGS_zeta;               /*!< correction term for adaptive gravitational softening lengths */
#endif
    
#if defined(SUBFIND_HBT) && !defined(SUBFIND_HBT_FIXED_SOFTENING)
    MyDouble HBTSnapSoftening;          /*!< snapshot run (RestartFlag 3): gravitational kernel radius as stored in the snapshot, for the finders */
#endif
#ifdef AGS_KERNELRADIUS_CALCULATION_IS_ACTIVE
    MyDouble AGS_KernelRadius;          /*!< smoothing length (for gravitational forces) */
    MyDouble AGS_vsig;          /*!< signal velocity of particle approach, to properly time-step */
#endif
    
#if defined(WAKEUP)
    short int wakeup;                     /*!< flag to wake up particle */
#endif
#ifdef MERGE_INACTIVE_PARENT_COMPLETES_STEP_WITH_OWN_RATES
    signed char MergeOldStepCompleted;    /*!< 1: a merge kicked this inactive cell from its step's midpoint to the current time; the wake skips that kick and clears it */
#endif
    
#ifdef GALSF_MERGER_STARCLUSTER_PARTICLES
    MyFloat StarParticleEffectiveSize;   /*!< effective 'size' of a star particle at formation */
#endif
    
#ifdef DM_FUZZY
    MyFloat AGS_Density;                /*!< density calculated corresponding to AGS routine (over interacting DM neighbors) */
    Vec3<MyFloat> AGS_Gradients_Density;   /*!< density gradient calculated corresponding to AGS routine (over interacting DM neighbors) */
    Mat3<MyFloat> AGS_Gradients2_Density;   /*!< density gradient calculated corresponding to AGS routine (over interacting DM neighbors) */
    MyFloat AGS_Numerical_QuantumPotential; /*!< additional potential terms 'generated' by un-resolved compression [numerical diffusivity] */
    MyFloat AGS_Dt_Numerical_QuantumPotential; /*!< time derivative of the above */
#if (DM_FUZZY > 0)
    MyFloat AGS_Psi_Re;
    MyFloat AGS_Psi_Re_Pred;
    MyFloat AGS_Dt_Psi_Re;
    Vec3<MyFloat> AGS_Gradients_Psi_Re;
    Mat3<MyFloat> AGS_Gradients2_Psi_Re;
    MyFloat AGS_Psi_Im;
    MyFloat AGS_Psi_Im_Pred;
    MyFloat AGS_Dt_Psi_Im;
    Vec3<MyFloat> AGS_Gradients_Psi_Im;
    Mat3<MyFloat> AGS_Gradients2_Psi_Im;
    MyFloat AGS_Dt_Psi_Mass;
#endif
#endif
#if defined(AGS_FACE_CALCULATION_IS_ACTIVE)
    Mat3<MyDouble> NV_T;                                           /*!< holds the tensor used for gradient estimation */
#endif
#ifdef CBE_INTEGRATOR
    double CBE_basis_moments[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NMOMENTS];         /* moments per basis function */
    double CBE_basis_moments_dt[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NMOMENTS];      /* time-derivative of moments per basis function */
#ifdef CBE_INTEGRATOR_WITHGRADIENTS
    CBE_basis_moments_Gradients[CBE_INTEGRATOR_NBASIS][3]; /* gradients of the scalar weight of each basis function */
#endif
#endif

    /* member functions */
    inline integertime integertime_step() const { /*!< integer timestep for this particle */
#ifndef WAKEUP
        return GET_INTEGERTIME_FROM_TIMEBIN(TimeBin);
#else
        return dt_step;
#endif
    }

    inline double Get_Particle_Size() const { /*!< effective particle/cell size from kernel radius and neighbor number */
#if (NUMDIMS == 1)
        return 2.00000 * KernelRadius / NumNgb; // (2)^(1/1)
#elif (NUMDIMS == 2)
        return 1.77245 * KernelRadius / NumNgb; // (pi)^(1/2)
#else
        return 1.61199 * KernelRadius / NumNgb; // (4pi/3)^(1/3)
#endif
    }
}
*P,                /*!< holds particle data on local processor */
*DomainPartBuf;        /*!< buffer for particle data used in domain decomposition */

#ifdef GALSF_RESOLVEDISM_PER_PARTICLE_STAR_MODEL
#define STAR_MODEL_UNKNOWN 0          /* not a star, or not yet inferred (absent snapshot datasets read as 0) */
#define STAR_MODEL_FIRE_SSP 1         /* FIRE-3 stellar population */
#define STAR_MODEL_STELLA 2           /* Stella single star */
#define STAR_MODEL_STARFORGE_SINK 3   /* STARFORGE sink */
#define STAR_MODEL_STELLA_REMNANT 4   /* Stella remnant, gravity only */
#define STELLA_OWNS_STAR(p) ((p).Type == 4 && ((p).StarModel == STAR_MODEL_STELLA || (p).StarModel == STAR_MODEL_STELLA_REMNANT))
#define STELLA_FB_EVENT(p) ((p).StellaFBEvent_ThisTimeStep)
#define SF_CHANNEL_SSP 1              /* cell forms a FIRE-3 SSP */
#define SF_CHANNEL_STELLA 2           /* cell forms Stella stars by IMF sampling */
#define SF_CHANNEL_SINK 3             /* cell forms a STARFORGE sink (not implemented) */
#else
#define STELLA_OWNS_STAR(p) ((p).Type == 4)
#define STELLA_FB_EVENT(p) ((p).SNe_ThisTimeStep)
#endif

