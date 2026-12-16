
/*! \file allvars.h
 *  \brief declares global variables.
 *
 *  This file declares all global variables. Further variables should be added here, and declared as
 *  'extern'. The actual existence of these variables is provided by the file 'allvars.c'. To produce
 *  'allvars.c' from 'allvars.h', do the following:
 *
 *     - Erase all #define statements
 *     - add #include "../declarations/allvars.h"
 *     - delete all keywords 'extern'
 *     - delete all struct definitions enclosed in {...}, e.g.
 *        "extern struct global_data_all_processes {....} All;"
 *        becomes "struct global_data_all_processes All;"
 */

/*!
 * This file was originally part of the GADGET3 code developed by
 * Volker Springel. The code has been modified extensively
 * by Phil Hopkins (phopkins@caltech.edu) for GIZMO (many new variables,
 * structures, and different naming conventions for some old variables).
 * The declarations have also been divided into a new scheme which improves
 * read-ability and ease of use and separates all of the macros written for
 * GIZMO.
 */


#ifndef ALLVARS_H
#define ALLVARS_H

#define GIZMO_VERSION     2026  /*!< code version (should be an int corresponding to the year) */

#include <mpi.h>
#include <stdio.h>
#include <gsl/gsl_rng.h>
#include <gsl/gsl_math.h>
#include <gsl/gsl_integration.h>
#include <gsl/gsl_spline.h>
#include <gsl/gsl_errno.h>
#include <hdf5.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "../GIZMO_config.h"

#include "precompiler_logic.h"

#include "constants.h"

#include "../eos/eos.h"

#ifdef COOL_GRACKLE
#include <grackle.h>
#endif

#include "../system/tags.h"

#include <assert.h>
#include <algorithm>
#include <type_traits>
#include <vector>

#include "macros.h"

#include "typedefs.h"
#include "../math_types/vec3.h"
#include "../math_types/mat3.h"
#include "../math_types/symmetric_tensor2.h"

#ifdef CHIMES
#include "../cooling/chimes/chimes_proto.h"
#endif

#ifdef GALSF_RESOLVEDISM_STELLAR_TABLES
#include "../galaxy_sf/resolvedism_stellar_tables.h"
#endif

/*********************************************************/
/*  Global variables                                     */
/*********************************************************/

#ifdef BOX_PERIODIC
extern MyDouble boxSize, boxHalf;
#else
#define boxSize (All.BoxSize)
#define boxHalf (0.5*All.BoxSize)
#endif
#ifdef BOX_LONG_X
extern MyDouble boxSize_X, boxHalf_X;
#else
#define boxSize_X boxSize
#define boxHalf_X boxHalf
#endif
#ifdef BOX_LONG_Y
extern MyDouble boxSize_Y, boxHalf_Y;
#else
#define boxSize_Y boxSize
#define boxHalf_Y boxHalf
#endif
#ifdef BOX_LONG_Z
extern MyDouble boxSize_Z, boxHalf_Z;
#else
#define boxSize_Z boxSize
#define boxHalf_Z boxHalf
#endif

#ifdef BOX_SHEARING
extern MyDouble Shearing_Box_Vel_Offset;
extern MyDouble Shearing_Box_Pos_Offset;
#endif

#ifdef RANDOMIZE_GRAVTREE
/* the periodic path shifts all coordinates by a random vector mod box, which is only valid
 * where every periodic dimension is a pure translation symmetry */
#if defined(BOX_SHEARING)
#error "RANDOMIZE_GRAVTREE is incompatible with BOX_SHEARING: an x-translation couples into the shear velocity offset (see do_box_wrapping) and corrupts velocities."
#endif
#if defined(BOX_PERIODIC) && (defined(BOX_REFLECT_X) || defined(BOX_REFLECT_Y) || defined(BOX_REFLECT_Z) || defined(BOX_OUTFLOW_X) || defined(BOX_OUTFLOW_Y) || defined(BOX_OUTFLOW_Z))
#error "RANDOMIZE_GRAVTREE + BOX_PERIODIC is incompatible with reflecting/outflow boundaries: those dimensions are not translation-invariant."
#endif
/* Which randomization method applies is decided by whether GRAVITY is periodic, NOT by whether
 * the box is. Under GRAVITY_NOT_PERIODIC the tree uses bare |dx| (see the GRAVITY_NGB_* macros
 * in forcetree.cc), so translating coordinates mod box is NOT a symmetry: wrapping a particle
 * across the boundary moves it a full box away gravitationally, which would corrupt the forces.
 * Those runs (STARFORGE-style setups, and anything BOX_SHEARING implies) must therefore use the
 * non-periodic method -- moving and enlarging the root node -- even though the box is periodic.
 * The cost is the root-node doubling and the bit of Peano resolution it spends. */
#if defined(BOX_PERIODIC) && !defined(GRAVITY_NOT_PERIODIC)
#define RANDOMIZE_GRAVTREE_PERIODIC /* use the coordinate-translation method */
#endif
#endif

#if defined(BOX_REFLECT_X) || defined(BOX_REFLECT_Y) || defined(BOX_REFLECT_Z) || defined(BOX_OUTFLOW_X) || defined(BOX_OUTFLOW_Y) || defined(BOX_OUTFLOW_Z)
extern short int special_boundary_condition_xyz_def_reflect[3];
extern short int special_boundary_condition_xyz_def_outflow[3];
#endif

#define G0_FLOOR_Z0 0.324e-2 /* Habing: z = 0 UV background, floor of the G0_VARIABLE field */
#define G0_FLOOR_BACKGROUND (G0_FLOOR_Z0) /* one fixed floor, not scaled by All.G0 (Uli 2026-11-19) */
#ifdef GHOSDT_G0_CR /* GHOSDT; the SGCHEM field follows Hu+21 Sec. 2.2: u_UV = (Sigma_SFR/Sigma_SFR,0) u_UV,0, SFR over 30 Myr, floor G0_FLOOR_Z0 */
#define HU21_SIGMA_SFR0 2.4e-3 /* Msun yr^-1 kpc^-2, solar neighbourhood (Fuchs+09) */
#define HU21_U_UV0 8.94e-14    /* erg cm^-3, Draine field */
#define ISRF_BACKGROUND_STRENGTH (DMAX(All.FactorG0 * All.InterstellarRadiationFieldStrength, G0_FLOOR_Z0/1.7))
#else
#define ISRF_BACKGROUND_STRENGTH (All.InterstellarRadiationFieldStrength)
#endif
#ifdef GALSF_RESOLVEDISM_CR_SIGMA_SFR
/* ---- cosmic-ray ionisation rate from the star formation surface density in rings ----
 * ISOLATED DISCS ONLY. The geometry is galactocentric annuli; there is no cosmological
 * version. The ring update refuses ComovingIntegrationOn.
 *
 * xi_H is the PRIMARY ATOMIC HYDROGEN ionisation rate. It is NOT a per-H2 rate:
 * H -> H+ runs at 1.0 xi_H but H2 -> H2+ at 2.0 xi_H (Le Teuff+2000).
 * Applying xi_H directly to H2 leaves the H2 rate a factor 2 low.
 *
 * Choices made here where the prescription leaves them open:
 *  - the functional form of the Sigma_SFR scaling: xi_H is normalised to a solar
 *    neighbourhood value, which implies a ratio, so linear is assumed (exponent 1).
 *  - the attenuation's constant of proportionality. Continuity at NH0 forces
 *    (N_H/1e20)^-0.423, equivalent to clamping the factor at 1 below the threshold.
 *  - cylindrical vs spherical annuli, and any z cut. Cylindrical, no z cut, taken here
 *    as the natural reading for a disc.
 *  - behaviour inside the innermost radius and beyond the outermost annulus. Held at
 *    the nearest evaluated value here, so xi_H never falls discontinuously to zero.
 * NO floor and NO ceiling on xi_H are imposed.
 * NO inverse scaling with the local gas surface density (unlike Kim+2024): it over-heats
 * diffuse gas. Do not add one. */
#define CR_SIGMA_SFR_XI_H0           3.0e-17  /* s^-1 at the normalisation Sigma_SFR; 0.15x Kim+2024,
                                               * set so the H2 rate matches Obolentseva+2024.
                                               * Already a deliberate downward revision -- do not raise. */
#define CR_SIGMA_SFR_XI_H2_BRANCH    2.0      /* H2 -> H2+ per xi_H */
#define CR_SIGMA_SFR_NORM            2.5e-3   /* Msun kpc^-2 yr^-1, solar neighbourhood (Kim+2024).
                                               * NB our HU21_SIGMA_SFR0 is 2.4e-3 from Fuchs+2009 --
                                               * different sources agreeing to 4%, not a discrepancy. */
#define CR_SIGMA_SFR_AGE_MYR         40.0     /* hard lookback cut, plain mass sum, no weighting */
#define CR_SIGMA_SFR_UPDATE_MYR      1.0      /* fixed interval, not tied to a timestep criterion */
#define CR_SIGMA_SFR_ANN_WIDTH_KPC   0.5      /* annulus WIDTH */
#define CR_SIGMA_SFR_ANN_STEP_KPC    0.1      /* evaluated every 100 pc: SLIDING, OVERLAPPING windows */
#define CR_SIGMA_SFR_ANN_RMIN_KPC    0.25     /* innermost evaluation radius */
#define CR_SIGMA_SFR_ANN_NMAX        256      /* ring buffer size; covers R <= 25.6 kpc at 0.1 kpc steps */
#define CR_SIGMA_SFR_NH0             1.0e20   /* cm^-2, attenuation threshold, TOTAL N_H */
#define CR_SIGMA_SFR_NH_SLOPE        (-0.423) /* Padovani+2009, Padovani+2022, after Brugaletta+2025 */
#endif

template<typename T> inline void nearest_xyz(Vec3<T>& v, int sign=1) { NEAREST_XYZ(v[0], v[1], v[2], sign); }


#ifdef CHIMES
extern struct gasVariables *ChimesGasVars;
extern struct globalVariables ChimesGlobalVars;
extern char ChimesDataPath[DEFAULT_PATH_BUFFERSIZE_TOUSE];
extern char ChimesEqAbundanceTable[DEFAULT_PATH_BUFFERSIZE_TOUSE];
extern char ChimesPhotoIonTable[DEFAULT_PATH_BUFFERSIZE_TOUSE];
extern double chimes_rad_field_norm_factor;
extern double shielding_length_factor;
extern double cr_rate;
extern int ChimesEqmMode;
extern int ChimesUVBMode;
extern int ChimesInitIonState;
extern int Chimes_incl_full_output;
extern int N_chimes_full_output_freq;
#endif // CHIMES
#ifdef TREE_RAY_PI
/* TreeRay-PI band constants (blackbody-weighted at Teff=4e4 K, mirroring the M1
 * rt_chem.cc init exactly): per-band species cross sections [cm^2], effective
 * photon energy [eV], and stellar luminosity fraction. Filled once by
 * treeray_pi_init_bands() (called at gravity_tree entry, before any consumer). */
extern double TRPI_sigma_HI[N_TRPI_BANDS], TRPI_sigma_HeI[N_TRPI_BANDS], TRPI_sigma_HeII[N_TRPI_BANDS];
extern double TRPI_Eev[N_TRPI_BANDS], TRPI_lumfrac[N_TRPI_BANDS];
extern double TRPI_H2_per_HI;
extern int TRPI_bands_ready;
void treeray_pi_init_bands(void);
#endif
#ifdef CHIMES_METAL_DEPLETION
#define DEPL_N_ELEM 17
struct Chimes_depletion_data_structure
{
    double SolarAbund[DEPL_N_ELEM];
    double DeplPars[DEPL_N_ELEM][3];
    double DustToGasSaturated;
    double ChimesDepletionFactors[7];
    double ChimesDustRatio;
};
extern struct Chimes_depletion_data_structure *ChimesDepletionData;
#endif // CHIMES_METAL_DEPLETION


extern std::vector<int> ActiveParticleList;
extern unsigned char *ProcessedFlag;
extern int TimeBinCount[TIMEBINS];
extern int TimeBinCountGas[TIMEBINS];
extern int TimeBinActive[TIMEBINS];
extern int FirstInTimeBin[TIMEBINS];
extern int LastInTimeBin[TIMEBINS];
extern std::vector<int> NextInTimeBin;
extern std::vector<int> PrevInTimeBin;
#ifdef GALSF
extern double TimeBinSfr[TIMEBINS];
#endif

#ifdef SINK_PARTICLES
extern double TimeBin_Sink_mass[TIMEBINS];
extern double TimeBin_Sink_dynamicalmass[TIMEBINS];
extern double TimeBin_Sink_Mdot[TIMEBINS];
extern double TimeBin_Sink_Medd[TIMEBINS];
#endif


extern int ThisTask;		/*!< the number of the local processor  */
extern int NTask;		/*!< number of processors */
extern int PTask;		/*!< note: NTask = 2^PTask */
extern MPI_Comm GizmoNodeComm;	/*!< persistent node-local (shared-memory) communicator */
extern int GizmoNodeRankOfTask;	/*!< this task's rank within its node */
extern int GizmoRanksThisNode;	/*!< MPI tasks sharing this node */
extern int GizmoNodeCount;	/*!< number of distinct shared-memory nodes */
extern double CPUThisRun;	/*!< Sums CPU time of current process */
extern int NumForceUpdate;	/*!< number of active particles on local processor in current timestep  */
extern long long GlobNumForceUpdate;
extern int NumGasUpdate;	/*!< number of active gas cells on local processor in current timestep  */
extern int MaxTopNodes;	        /*!< Maximum number of nodes in the top-level tree used for domain decomposition */
extern int RestartFlag;		/*!< taken from command line used to start code. 0 is normal start-up from initial conditions, 1 is resuming a run from a set of restart files, while 2 marks a restart from a snapshot file. */
extern int RestartSnapNum;
#ifdef INPUT_READ_STELLA_STARS
extern int IC_StellaStarBlocksAbsent; /*!< bit 0 StellarFormationTime, 1 SampleIMFStellarMasses, 2 BirthMetallicity: absent for PartType4 in the IC */
#endif
extern int IC_Metallicity_Columns[6]; /*!< columns of the Metallicity dataset the ICs hold for each particle type on a fresh start (0 = absent, 1 = total only) */
extern int SelRnd;
extern int TakeLevel;
extern int *Exportflag;	        /*!< Buffer used for flagging whether a particle needs to be exported to another process */
extern int *Exportnodecount;
extern int *Exportindex;
extern int *Send_offset, *Send_count, *Recv_count, *Recv_offset;
extern size_t AllocatedBytes;
extern size_t HighMarkBytes;
extern size_t FreeBytes;
extern double CPU_Step[CPU_PARTS];
extern char CPU_Symbol[CPU_PARTS];
extern char CPU_SymbolImbalance[CPU_PARTS];
extern char CPU_String[CPU_STRING_LEN + 1];
extern double WallclockTime;    /*!< This holds the last wallclock time measurement for timings measurements */
extern int Flag_FullStep;	/*!< Flag used to signal that the current step involves all particles */
extern size_t HighMark_run,  HighMark_domain, HighMark_gravtree, HighMark_pmperiodic,
  HighMark_pmnonperiodic,  HighMark_gasdensity, HighMark_hydro, HighMark_GasGrad;

#ifdef TURB_DRIVING
extern size_t HighMark_turbpower;
#endif
extern int TreeReconstructFlag; /*!< the standing tree is CONDEMNED: its storage/topology must be
    replaced by a rearrange+treebuild before the next walk. Consumed at the step-start ladder
    (core/run.cc) or mid-step by gravity_tree()/compute_potential(); both decomposition paths
    self-raise it to defer the actual build to the next tree consumer. Distinct from
    DomainReconstructFlag (ownership/balance decomposition owed -- strictly more expensive) and from
    TreeMomentsStaleFlag below (moments re-derivation on intact topology -- strictly cheaper).
    Serialized in restartfiles. */
#ifdef RESOLVED_ISM_FB_AFTER_CLOSING_KICK
extern int HydroPassRepeatsStep; /*!< 1 during the feedback hydro recompute (run.cc): the metal exchange was already applied this step */
#endif
extern int TreeMomentsStaleFlag; /*!< flag to refresh tree node moments without a full tree rebuild, e.g. after star formation or sink mass changes */
#ifdef TREE_REFRESH_INCREMENTAL
extern int TreeMomentsDirtyFlag; /*!< some node is marked (force_mark_moments_dirty): the next refresh may re-derive only the marked chains, unless TreeMomentsStaleFlag asks for all */
#endif
extern int DomainReconstructFlag; /*!< a full domain decomposition (particle ownership/balance) is owed.
    Consumed ONLY by the step-start ladder in run.cc; cleared by the decomposition itself, which
    self-raises TreeReconstructFlag for the tree half. Physics events that merely condemn the tree
    raise TreeReconstructFlag instead and cost a rebuild, not a decomposition. Serialized in
    restartfiles. */
extern int NtotSwallowedThisStep; /*!< global (Allreduce'd) count of particles swallowed in this step's sink pass; gates the cleanup rearrange in run.cc. Rank-uniform by construction. */
extern int TreeWalkValidatePending; /*!< set (rank-local) when a maintained rearrange changed the walk threading; the next tree consumer runs force_validate_tree_links() and clears it. Cleared by force_treebuild (fresh tree). */
enum TreeOpsIndex {TREEOPS_BUILD=0, TREEOPS_REFRESH, TREEOPS_DECOMP, TREEOPS_DECOMP_LIGHT, TREEOPS_DEFER, TREEOPS_ESCALATE, TREEOPS_REARRANGE, TREEOPS_CONDEMNED_WALK, TREEOPS_REPAIR, TREEOPS_N};
extern long long ForceAddElementToTree_CallsSinceBuild; /*!< rank-local insertions accepted by the standing tree since its build; the ladder SUM-reduces this and condemns the tree past a fixed fraction of TotNumPart (insertions attach at existing nodes, so tree quality degrades with their count) */
extern long long TreeOpsCount[TREEOPS_N]; /*!< running counts of whole-tree builds, moment refreshes, full/light decompositions, deferred-rebuild ladder steps, rearranges, walks started on a condemned tree (a protocol violation: should stay 0), and escapes answered by ownership repair instead of a decomposition. All are collective events, so every rank agrees; reported in cpu.txt. Diagnostic only: not serialized, resets on resume. */
extern double TreeMaintTime_SwapPointers; /*!< rank-local cumulative seconds in swap_treewalk_pointers (the per-swap O(tree) pointer surgery MAINTAIN_TREE_IN_REARRANGE pays); MAX across ranks in cpu.txt */
extern double TreeMaintTime_Rearrange; /*!< rank-local cumulative seconds in rearrange_particle_sequence; MAX across ranks in cpu.txt */
extern long long TreeMaintCount_SwapPointers; /*!< rank-local count of swap_treewalk_pointers calls */
extern int TreeAuditMomentsPending; /*!< set when a rearrange edited the list; the next moments refresh gets a FULL audit regardless of the sampling stride (TREE_INTEGRITY_AUDITS builds) */
extern int TreeDiscardImminent; /*!< held by the decomposition paths across their merge/split+rearrange prelude: the standing tree dies before the next walk, so split daughters are deliberately not inserted and the rearrange-time audit must not treat them as orphans */
extern int GlobFlag;
extern char DumpFlag;
#ifdef WAKEUP
extern int NeedToWakeupParticles;
extern int NeedToWakeupParticles_local;
#endif

extern int NumPart;		/*!< number of particles on the LOCAL processor */
extern int N_gas;		/*!< number of gas particles on the LOCAL processor  */
#ifdef SINK_WIND_SPAWN
extern double Max_Unspawned_MassUnits_fromSink;
#endif

extern long long Ntype[6];	/*!< total number of particles of each type */
extern int NtypeLocal[6];	/*!< local number of particles of each type */
extern int Gas_split;           /*!< current number of newly-spawned gas particles outside block */
#ifdef GALSF
extern int Stars_converted;	/*!< current number of star particles in gas particle block */
#endif

extern double TimeOfLastTreeConstruction;	/*!< holds what it says */
extern std::vector<int> Ngblist;		/*!< Buffer to hold indices of neighbours retrieved by the neighbour search routines */
extern double *R2ngblist;
extern double DomainCorner[3], DomainCenter[3], DomainLen, DomainFac;
extern int *DomainStartList, *DomainEndList;
extern int DomainSegmentsPerTask;  /*!< Peano segments per rank in the current decomposition (<= MULTIPLEDOMAINS, which sizes DomainStartList/EndList) */
extern double *DomainWork;
extern int *DomainCount;
extern int *DomainCountGas;
extern int *DomainTask;
extern int *DomainNodeIndex;
extern int *DomainList, DomainNumChanged;
extern peanokey *Key, *KeySorted;


#ifdef HERMITE_INTEGRATION
extern int HermiteOnlyFlag;     /*!< flag to only do Hermite integration for applicable particles (ie. stars) in the gravity routine - set =1 on the first prediction pass and =2 on the second correction pass */
#endif

#ifdef RT_CHEM_PHOTOION
extern double rt_ion_nu_min[N_RT_FREQ_BINS];
extern double rt_nu_eff_eV[N_RT_FREQ_BINS];
extern double rt_ion_precalc_stellar_luminosity_fraction[N_RT_FREQ_BINS];
extern double rt_ion_sigma_HI[N_RT_FREQ_BINS];
extern double rt_ion_sigma_HeI[N_RT_FREQ_BINS];
extern double rt_ion_sigma_HeII[N_RT_FREQ_BINS];
extern double rt_ion_G_HI[N_RT_FREQ_BINS];
extern double rt_ion_G_HeI[N_RT_FREQ_BINS];
extern double rt_ion_G_HeII[N_RT_FREQ_BINS];
#endif

#if defined(CRFLUID_EVOLVE_SPECTRUM) /* define some global variables we will need to use semi-constantly to make reference to the CR spectra */
extern double CR_global_min_rigidity_in_bin[N_CR_PARTICLE_BINS];
extern double CR_global_max_rigidity_in_bin[N_CR_PARTICLE_BINS];
extern double CR_global_rigidity_at_bin_center[N_CR_PARTICLE_BINS];
extern double CR_global_charge_in_bin[N_CR_PARTICLE_BINS];
extern int CR_species_ID_in_bin[N_CR_PARTICLE_BINS];
#define N_CR_SPECTRUM_LUT 101 /*!< number of elements per bin in the look-up-tables we will pre-compute to use for inverting the energy-number relation to determine the spectral slope */
extern double CR_global_slope_lut[N_CR_PARTICLE_BINS][N_CR_SPECTRUM_LUT]; /*!< holder for the actual look-up-tables */
extern int CR_secondary_species_listref[N_CR_PARTICLE_SPECIES][N_CR_PARTICLE_SPECIES]; /*!< list for each type of the different secondaries to which it can decay */
extern int CR_secondary_target_bin[N_CR_PARTICLE_BINS][N_CR_PARTICLE_SPECIES]; /*!< destination bin for the secondaries produced by different primaries */
extern double CR_frag_secondary_coeff[N_CR_PARTICLE_BINS][N_CR_PARTICLE_SPECIES]; /*!< coefficients for fragmentation to the given secondaries (also pre-computed for simplicity) */
extern double CR_frag_coeff[N_CR_PARTICLE_BINS]; /*!< total coefficients for fragmentation processes (pre-compute b/c cross-sections are complicated) */
extern double CR_rad_decay_coeff[N_CR_PARTICLE_BINS]; /*!< radioactive decay coefficients (pre-computed for ease, also because of dilation dependence) */
extern int CR_species_ID_active_list[N_CR_PARTICLE_SPECIES]; /*!< holds the list of species ids to loop over */
#endif


extern int MaxNodes;        /*!< maximum allowed number of internal nodes */
extern int Numnodestree;    /*!< number of (internal) nodes in each tree */

extern int *Nextnode;        /*!< gives next node in tree walk  (nodes array) */
extern int *Father;        /*!< gives parent node in tree (Prenodes array) */

extern int maxThreads;

#ifdef TURB_DRIVING // other global variables for forcing field (need to be carried through all timesteps)
extern double* StOUPhases; // random fluctuating component of the amplitudes
extern double* StAmpl; // relative amplitude for each k
extern double* StAka; // phases (real part)
extern double* StAkb; // phases (imag part)
extern double* StMode; // k vectors
extern int StNModes; // total number of modes
extern integertime StTPrev; // time of last update (to determine when next will be)
extern gsl_rng* StRng; // random number generator key
#endif


#if defined(DM_SIDM)
#define GEOFACTOR_TABLE_LENGTH 1000    /*!< length of the table used for the geometric factor spline */
extern MyDouble GeoFactorTable[GEOFACTOR_TABLE_LENGTH];
#endif
extern int NTopnodes, NTopleaves;

/* variables for input/output , usually only used on process 0 */
extern char ParameterFile[256];    /*!< file name of parameterfile used for starting the simulation */
extern FILE
#ifdef OUTPUT_ADDITIONAL_RUNINFO
*FdTimebin,    /*!< file handle for timebin.txt log-file. */
*FdInfo,       /*!< file handle for info.txt log-file. */
*FdEnergy,     /*!< file handle for energy.txt log-file. */
*FdTimings,    /*!< file handle for timings.txt log-file. */
*FdBalance,    /*!< file handle for balance.txt log-file. */
#ifdef RT_CHEM_PHOTOION
*FdPhotoIonChemStats,        /*!< file handle for photoionization chemistry log-file. */
#endif
#ifdef TURB_DRIVING
*FdTurb,       /*!< file handle for turbulent driving log-file */
#endif
#ifdef GR_TABULATED_COSMOLOGY
*FdDE,         /*!< file handle for darkenergy.txt log-file. */
#endif
#endif
*FdCPU;        /*!< file handle for cpu.txt log-file. */
#ifdef GALSF
extern FILE *FdSfr;        /*!< file handle for star formation log-file. */
#endif
#ifdef GALSF_RESOLVEDISM_FB
extern FILE *FdSNinfo;     /*!< file handle for SNinfo.txt per-SN diagnostic log */
extern FILE *FdAGBinfo;    /*!< file handle for AGBinfo.txt per-AGB-death diagnostic log */
extern FILE *FdFeedbackBudget; /*!< file handle for FeedbackBudget.txt conservation log */
extern FILE *FdWINDinfo;   /*!< file handle for WINDinfo.txt per-wind-injection log */
extern FILE *FdENERGYinfo; /*!< file handle for ENERGYinfo.txt energy conservation log */
#endif
#ifdef GALSF_RESOLVEDISM
extern FILE *FdSFinfo;     /*!< file handle for SFinfo.txt per-SF-event diagnostic log */
extern FILE *FdIMFinfo;    /*!< file handle for IMFinfo.txt per-donor mass tracing log */
#endif
#ifdef GALSF_RESOLVEDISM
extern FILE *FdSFRrism;    /*!< file handle for sfr_rism.txt resolved ISM SFR log */
#endif
#ifdef GALSF_FB_FIRE_RT_LOCALRP
extern FILE *FdMomWinds;    /*!< file handle for local photon-momentum subgrid model log-file */
#endif
#ifdef GALSF_FB_FIRE_RT_HIIHEATING
extern FILE *FdHIIHeating;    /*!< file handle for local HII model log-file */
#endif
#ifdef GALSF_FB_MECHANICAL
extern FILE *FdSNeFBLogFile;    /*!< file handle for mechanical feedback log-file */
#endif
#ifdef SINK_PARTICLES
extern FILE *FdSinks;    /*!< file handle for sinks.txt log-file. */
#endif
#if (defined(OUTPUT_ADDITIONAL_RUNINFO) || defined(SINK_OUTPUT_MOREINFO)) && defined(SINK_PARTICLES)
extern FILE *FdSinksDetails;
#ifdef SINK_WIND_KICK
extern FILE *FdSinkWindDetails;
#endif
#endif


extern double DriftTable[DRIFT_TABLE_LENGTH]; /*! table for the cosmological drift factors */
extern double GravKickTable[DRIFT_TABLE_LENGTH]; /*! table for the cosmological kick factor for gravitational forces */
extern void *CommBuffer;    /*!< points to communication buffer, which is used at a few places */


#ifdef SUBFIND
extern int GrNr;
extern int NumPartGroup;
#endif

extern peanokey *DomainKeyBuf;

/* Tree variables */
extern long Nexport, Nimport;
extern int BufferCollisionFlag;
extern int BufferFullFlag;
extern int NextParticle;
extern int NextJ;
extern int TimerFlag;




extern struct topnode_data
{
  peanokey Size;
  peanokey StartKey;
  long long Count;
  MyFloat GravCost;
  int Daughter;
  int Pstart;
  int Blocks;
  int Leaf;
} *TopNodes;



#ifdef SUBFIND
extern struct Subfind_DensityOtherPropsEval_data_out
{
    MyOutputFloat M200, R200;
#ifdef SUBFIND_ADDIO_VELDISP
    MyOutputFloat V200[3], Disp200;
#endif
#ifdef SUBFIND_ADDIO_BARYONS
    MyOutputFloat gas_mass, star_mass, temp, xlum;
#endif
}
*Subfind_DensityOtherPropsEval_DataResult, *Subfind_DensityOtherPropsEval_DataOut, *Subfind_DensityOtherPropsEval_GlobalPasser;
#endif



/*! This structure contains data which is the SAME for all tasks (mostly code parameters read from the
 * parameter file).  Holding this data in a structure is convenient for writing/reading the restart file, and
 * it allows the introduction of new global variables in a simple way. The only thing to do is to introduce
 * them into this structure.
 */
extern struct global_data_all_processes
{
  long long TotNumPart;		/*!<  total particle numbers (global value) */
  long long TotN_gas;		/*!<  total gas particle number (global value) */

#ifdef SINK_PARTICLES
  int TotSinks;
#endif

#if defined(DM_SIDM)
    MyDouble DM_InteractionCrossSection;  /*!< self-interaction cross-section in [cm^2/g]*/
    MyDouble DM_DissipationFactor;  /*!< dimensionless parameter governing efficiency of dissipation (1=dissipative, 0=elastic) */
    MyDouble DM_KickPerCollision;  /*!< for exo-thermic DM reactions, this determines the energy gain 'per event': kick in code units (equivalent to specific energy) associated 'per event' */
    MyDouble DM_InteractionVelocityScale; /*!< scale above which the scattering becomes velocity-dependent */
#endif

  int MaxPart;			/*!< This gives the maxmimum number of particles that can be stored on one processor. Set when the initial conditions are read and raised at a domain boundary by resize_particle_storage(), which is the ONLY route by which it may change once storage exists.  IDENTICAL ON EVERY RANK, and that is its contract: it is both the physical size of P[] and the gravity tree's node-index base (Nodes = Nodes_base - MaxPart, root = MaxPart, pseudo-particles at MaxPart + MaxNodes), and those indices travel between ranks inside exported node lists.  The domain exchange also compares every rank's load against it while running over globally-reduced counts.  A per-rank value would break both. */
  int MaxPartGas;		/*!< This gives the maxmimum number of gas cells that can be stored on one processor. Rank-identical and raised alongside MaxPart; see there. */
  int MaxPartExpandable;	/*!< Hard ceiling on MaxPart for the whole run: the largest particle capacity a rank may be raised to.  Fixed when the initial conditions are read and carried through restart files, so a resumed run keeps the ceiling it started with.  It is a bound on growth, not a prediction of what fits: whether the memory is there remains the allocator's answer at the moment it is asked.  Derived from the mymalloc budget (Max_Memory_Per_MPI_Task_in_MB), since that budget is a fixed-size arena and is what growth actually spends, and held down by a wide multiple of the starting capacity so a small problem does not size for slots it will never hold. */
  int ICFormat;			/*!< selects different versions of IC file-format */
  int SnapFormat;		/*!< selects different versions of snapshot file-formats */
  int NumFilesPerSnapshot;	/*!< number of files in multi-file snapshot dumps */
  int NumFilesWrittenInParallel;	/*!< maximum number of files that may be written simultaneously when writing/reading restart-files, or when writing snapshot files */
  double BufferSize;		/*!< size of communication buffer in MB */
  long BunchSize;     	        /*!< number of particles fitting into the buffer in the parallel tree algorithm  */

  double PartAllocFactor;	/*!< in order to maintain work-load balance, the particle load will usually NOT be balanced.  Each processor allocates memory for PartAllocFactor times the average number of particles to allow for that */
  double TreeAllocFactor;	/*!< Each processor allocates a number of nodes which is TreeAllocFactor times the maximum(!) number of particles.  Note: A typical local tree for N particles needs usually about ~0.65*N nodes. */
  double TopNodeAllocFactor;	/*!< Each processor allocates a number of nodes which is TreeAllocFactor times the maximum(!) number of particles.  Note: A typical local tree for N particles needs usually about ~0.65*N nodes. */

#ifdef DM_SCALARFIELD_SCREENING
  double ScalarBeta;
  double ScalarScreeningLength;
#endif

  /* some gas/fluid arbitrary-mesh parameters */
  double DesNumNgb;		/*!< Desired number of gas cell neighbours */
#if defined(SUBFIND) || defined(SUBFIND_HBT)
  int DesLinkNgb;       /*! < Number of neighbors used for linking and density estimation in SUBFIND */
#endif
#ifdef SUBCLOUD /* cloud finder (structure/subcloud/); defaults in begrun.cc */
  double SubcloudMinDensityNH, SubcloudMinH2Fraction, SubcloudMaxTemperature, SubcloudLinkFactor, SubcloudLinkMaxPc, SubcloudLinkLengthPc, SubcloudMinMassMsun, SubcloudMinSharedFraction, SubcloudClusterMinFraction;
  int SubcloudLinkMode, SubcloudMinCells, SubcloudSearchWholeGroup, SubcloudLineage;
#endif

  double MaxNumNgbDeviation;	/*!< Maximum allowed deviation neighbour number */
  double ArtBulkViscConst;	/*!< Sets the parameter \f$\alpha\f$ of the artificial viscosity */
  double InitGasTemp;		/*!< may be used to set the temperature in the IC's */
  double InitGasU;		/*!< the same, but converted to thermal energy per unit mass */
  double MinGasTemp;		/*!< may be used to set a floor for the gas temperature */
#ifdef CHIMES
  int ChimesThermEvolOn;        /*!< Flag to determine whether to evolve the temperature in CHIMES. */
#ifdef CHIMES_STELLAR_FLUXES
  double Chimes_f_esc_ion;
  double Chimes_f_esc_G0;
#endif
#endif // CHIMES
#ifdef SGCHEM
  char SGCHEMTablesDir[256];    /*!< directory of the installed chemistry tables (C++ backend) */
  double G0;                    /*!< UV radiation field strength in Habing units */
  double CosmicRayIonRate;      /*!< cosmic ray ionization rate [s^-1] */
#ifdef SGCHEM_COSMIC_RAYS_ZERO_BEFORE_FIRST_STAR
  int StarFormationHasSetIn;    /*!< 1 once a star or sink exists or has formed in this run (the same on every task), else 0 */
#endif
  double DGRnormalized;         /*!< dust-to-gas ratio normalized to solar */
#endif
#if defined(GALSF_RESOLVEDISM_DUST) && defined(EXPERIMENTAL_DUST_HU_MODEL)
  double DustGrowthTimescaleGyr;  /*!< ISM growth time at n_H=1, T=100 K, Z'=1, a_eff=0.035 um (Hu+26 eq 4) */
  double DustGrowthCoulombFactor; /*!< area-weighted Coulomb enhancement D_eff (Hu+23: 10, Hu+26: 1) */
#endif
#ifdef SGCHEM
  double DeutAbund;             /*!< primordial deuterium abundance D/H by number */
  double InitialMetallicity;    /*!< initial metallicity in solar units */
#endif
#ifdef GALSF_RESOLVEDISM_ISOLATED_FB_TEST
  double TestStarMass;          /*!< Msun: convert ID=1..TestNumStars gas particles to stars of this mass at startup; SF disabled */
  double TestStarMass2;         /*!< optional mass for site ID=2 (0 -> use TestStarMass); staggered-lifetime tests */
  double TestStarMass3;         /*!< optional mass for site ID=3 (0 -> use TestStarMass) */
  int TestNumStars;             /*!< number of promotion sites (IDs 1..N); default 1; >1 enables clustered/subsequent-event tests */
  double TestSNTime0;           /*!< code time: if >0, FORCE star ID=k to explode at TestSNTime0+(k-1)*TestSNSpacing (clustered-SN test; bypasses lifetimes) */
  double TestSNSpacing;         /*!< code time between forced explosions (see TestSNTime0) */
  int TestFUVZero;              /*!< 1: zero ALL stellar radiation (UV/LW/NUV/OPT/Lyman) — quiescent-medium experiments (KO15 ladder) */
  double TestFixedQion;         /*!< >0: PIN the ionizing photon rate Q [phot/s] to this constant (no aging drift) + zero non-ionizing bands — clean StarBench PI ionization-front test (constant source vs Spitzer/HI); 0 = off (variable table Q) */
  double TestStarBenchIso;      /*!< >0: StarBench BENCHMARK-MODE thermodynamics (2026-07-31): neutral gas held isothermal at this T [K], ionized gas pinned at T_II, NO radiative losses in between — the thermal conditions the StarBench codes and Smith+21/Hu+17 tests actually assume. Full thermochemistry radiates the D-type driving work away at the ionized/neutral interface at high n (measured: ALL methods -50%% at n=100 with chemistry on), which the analytic references exclude by construction. 0 = off (full chemistry) */
  double TestFBNoGasUntilTime;  /*!< >0: FB weighting walks find no gas until this code time (no-gas event test) */
  double TestIaTime;            /*!< >0: site WD remnants (IDs 1..TestNumStars) explode as Type Ia at this code time (Ia yield test) */
  double TestMetalKickTime;     /*!< >0: once at this code time, gas cell ID 10 gains TestMetalKickMass of metals, unbooked (trace test) */
  double TestMetalKickMass;     /*!< code mass of that unbooked metal change */
  double TestStarInitAgeYr;     /*!< >0: back-date test-star birth time by this many years (B10 AGB test: star starts IN its late phase; evolution proceeds naturally); 0 = off */
  double TestFixedLbol;         /*!< >0: PIN bolometric luminosity [erg/s] constant, split UV/NUV/OPT, zero ionizing — clean radiation-pressure test (constant source vs momentum-driven shell); 0 = off */
  double TestFixedWindMdot;     /*!< >0: PIN the stellar wind mass-loss rate [Msun/yr] constant (bypasses tables+PMS delay) — clean Weaver-bubble test; 0 = off (table wind) */
  double TestFixedWindVel;      /*!< with TestFixedWindMdot: constant wind velocity [km/s]; L_w = 0.5*Mdot*v^2 known analytically for the Weaver comparison */
#endif
#ifdef RT_TREECOL_SHIELDINGLENGTH
  double ShieldingLength;       /*!< maximum distance for the tree column integration (physical) */
#endif
#ifdef GALSF_RESOLVEDISM_STOCHASTIC_IMF
  double MinMassIMF;            /*!< minimum mass for stochastic IMF sampling [Msun] */
  double MaxMassIMF;            /*!< maximum mass for stochastic IMF sampling [Msun] */
  double MassPerStarIMF;        /*!< mass budget per star particle for massive star probability [Msun] */
#endif
#ifdef GALSF_RESOLVEDISM_SF_INSTANT_CUTOFF
  double nHcutoffSF;            /*!< hydrogen number density above which SF is instant [cm^-3] */
#endif
#ifdef GALSF_RESOLVEDISM
  double FacSfThreshMJ;         /*!< factor for Jeans mass SF threshold: M_J < FacSfThreshMJ * DesNumNgb * M_particle */
#endif
#ifdef GALSF_RESOLVEDISM_INSTANT_SN
  double TimeInstantSN;         /*!< time before which all SNe are instant (code units) */
#endif
#ifdef GALSF_RESOLVEDISM_SAMPLE_IMF
  double IMFSampleStellarMassCut; /*!< minimum stellar mass to record in IMF sampling */
  double IMFSampleMinMass;        /*!< lower bound of IMF sampling [Msun]: 0.08 = full IMF, higher = truncated (LYRA-style) */
  double SFCooldownFreeFallFraction; /*!< per-cell SF cooldown after a spawn, in units of the cell's t_ff at spawn (0: off) */
  int RNGRealisation; /*!< Stella random-stream realisation (0: default streams) */
#endif
#ifdef GALSF_RESOLVEDISM_POPIII_STARS
  double PopIII_Zcrit_solar;    /*!< gas below this Z [Zsun] forms Pop III stars */
  double PopIII_nH_thresh;      /*!< Pop III SF: n_H threshold [cm^-3] */
  double PopIII_xH2_min;        /*!< Pop III SF: minimum n(H2)/n_H */
  double PopIII_Mreservoir;     /*!< Pop III SF: Jeans mass below this reservoir [Msun] */
  int PopIII_IMF_Type;          /*!< 0: characteristic-mass IMF, 1: log-flat */
  double PopIII_IMF_Mchar, PopIII_IMF_Mmin, PopIII_IMF_Mmax; /*!< Pop III IMF characteristic mass and range [Msun] */
#endif
#ifdef GALSF_RESOLVEDISM_STELLAR_TABLES
  char StellarTablesFile[256];  /*!< path to stellar_tables_unified.hdf5 */
  double MaxStellarTimestep;    /*!< hard cap on Type 4 timesteps [yr] */
#endif
#ifdef GALSF_RESOLVEDISM_PHOTOION
  double MaxPISearchRadius;     /*!< maximum PI search radius [kpc] */
#endif
/* ShieldingLength already declared above (line ~475) */

#if defined(COSMIC_RAY_FLUID) && !defined(GALSF_FB_FIRE_STELLAREVOLUTION) /* complement of the FIRE declaration; begrun registers it under COSMIC_RAY_FLUID */
  double CosmicRay_SNeFraction;   /*!< fraction of SN energy injected as CRs (typically 0.1) */
#if defined(COSMIC_RAY_FLUID) && defined(GALSF_RESOLVEDISM)
  double CosmicRayInitialAmbient_eVcm3, CosmicRayInitialCloud_eVcm3, CosmicRayInitialCloudThreshold_nH; /*!< Stella: initial CR energy density [eV cm^-3] below/above the nH threshold [cm^-3] on fresh starts */
#endif
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && defined(GALSF_RESOLVEDISM)
  double CosmicRay_ShockAccelEfficiency; /*!< Stella: fraction of the dissipated shock energy flux into CRs (default 0.1) */
#endif
#endif

  double MinEgySpec;		/*!< the minimum allowed temperature expressed as energy per unit mass */
#ifdef SPHAV_ARTIFICIAL_CONDUCTIVITY
  double ArtCondConstant;
#endif
#if defined(SINGLE_STAR_SINK_DYNAMICS) || defined(STARFORGE_GMC_TURBINIT) || defined(SNE_BROADCAST_TIMESTEP)
    double MeanGasParticleMass; /*!< the mean gas particle mass */
#endif
    double MinMassForParticleMerger; /*!< the minimum mass of a gas particle below which it will be merged into a neighbor */
    double MaxMassForParticleSplit; /*!< the maximum mass of a gas particle above which it will be split into a pair */

  /* some force counters  */
  long long TotNumOfForces;	/*!< counts total number of force computations  */
  long long NumForcesSinceLastDomainDecomp;	/*!< force updates since the last whole-tree BUILD (reset there -- historically at the decomposition, but the cadence it drives now requests a rebuild, so age-since-build is the meaningful quantity; name kept for restartfile layout). Past TreeDomainUpdateFrequency*TotNumPart the ladder condemns the tree. */

  /* various cosmological factors that are only a function of the current scale factor, and in Newtonian runs are set to 1 */
  double cf_atime, cf_a2inv, cf_a3inv, cf_hubble_a, cf_hubble_a2;

  /* system of units  */
  double UnitMass_in_g,		        /*!< factor to convert internal mass unit to grams/h */
         UnitVelocity_in_cm_per_s,	/*!< factor to convert intqernal velocity unit to cm/sec */
         UnitLength_in_cm,          /*!< factor to convert internal length unit to cm/h */
         G;                         /*!< Gravity-constant in internal units */

#ifdef MAGNETIC
  double UnitMagneticField_in_gauss; /*!< factor to convert internal magnetic field (B) unit to gauss (cgs) units */
#endif

  /* Cosmology */
  double Hubble_H0_CodeUnits;		/*!< Hubble-constant (unit-ed version: 100 km/s/Mpc) in internal units */
  double OmegaMatter,		/*!< matter density in units of the critical density (at z=0) */
    OmegaLambda,		/*!< vaccum energy density relative to crictical density (at z=0) */
    OmegaBaryon,		/*!< baryon density in units of the critical density (at z=0) */
    OmegaRadiation,     /*!< radiation [including all relativistic components] density in units of the critical density (at z=0) */
    HubbleParam;		/*!< little `h', i.e. Hubble constant in units of 100 km/s/Mpc.  Only needed to get absolute physical values for cooling physics */

  double BoxSize;		/*!< Boxsize in case periodic boundary conditions are used */


  /* Code options */
  int ComovingIntegrationOn;	/*!< flags that comoving integration is enabled */
  int ResubmitOn;		/*!< flags that automatic resubmission of job to queue system is enabled */
  int TypeOfOpeningCriterion;	/*!< determines tree cell-opening criterion: 0 for Barnes-Hut, 1 for relative criterion */
  int OutputListOn;		/*!< flags that output times are listed in a specified file */

  int HighestActiveTimeBin;
  int HighestOccupiedTimeBin;
  int LowestOccupiedTimeBin;	/*!< lowest occupied timebin over all tasks at the last sync point */

  /* parameters determining output frequency */
  int SnapshotFileCount;	/*!< number of snapshot that is written next */
  double TimeBetSnapshot,	/*!< simulation time interval between snapshot files */
    TimeOfFirstSnapshot,	/*!< simulation time of first snapshot files */
    CpuTimeBetRestartFile,	/*!< cpu-time between regularly generated restart files */
    TimeLastRestartFile,	/*!< cpu-time when last restart-file was written */
    TimeBetStatistics,		/*!< simulation time interval between computations of energy statistics */
    TimeLastStatistics;		/*!< simulation time when the energy statistics was computed the last time */
  integertime NumCurrentTiStep;		/*!< counts the number of system steps taken up to this point */
#ifdef RANDOMIZE_GRAVTREE
  long long RandomTreeDraws;		/*!< how many random tree offsets or frame shifts have been drawn: with the time, it names each draw, so decompositions at one time differ. Lives here so a restart resumes the same sequence. */
#endif
#ifdef RANDOMIZE_GRAVTREE_PERIODIC
  double RandomShift[3];		/*!< current random frame translation: coordinates are stored shifted by this (mod box) and un-shifted on output */
#endif

  /* Current time of the simulation, global step, and end of simulation */
  double Time,			/*!< current time of the simulation */
    TimeBegin,			/*!< time of initial conditions of the simulation */
    TimeStep,			/*!< difference between current times of previous and current timestep */
    TimeMax;			/*!< marks the point of time until the simulation is to be evolved */

  /* variables for organizing discrete timeline */
  double Timebase_interval;	/*!< factor to convert from floating point time interval to integer timeline */
  integertime Ti_Current;		/*!< current time on integer timeline */
  integertime Previous_Ti_Current;
  integertime Ti_nextoutput;		/*!< next output time on integer timeline */
  integertime Ti_lastoutput;

#ifdef PMGRID
  integertime PM_Ti_endstep, PM_Ti_begstep;
  double Asmth[2], Rcut[2];
  double Corner[2][3], UpperCorner[2][3], Xmintot[2][3], Xmaxtot[2][3];
  double TotalMeshSize[2];
#endif

  integertime Ti_nextlineofsight;
#ifdef OUTPUT_LINEOFSIGHT
  double TimeFirstLineOfSight;
#endif

  int    CPU_TimeBinCountMeasurements[TIMEBINS];
  double CPU_TimeBinMeasurements[TIMEBINS][NUMBER_OF_MEASUREMENTS_TO_RECORD];
  int LevelToTimeBin[GRAVCOSTLEVELS];

  /* variables that keep track of cumulative CPU consumption */
  double TimeLimitCPU;
  double CPU_Sum[CPU_PARTS];    /*!< sums wallclock time/CPU consumption in whole run */

  /* tree code opening criterion */
  double ErrTolTheta;		/*!< Barnes-Hut tree opening angle */
  double ErrTolForceAcc;	/*!< parameter for relative opening criterion in tree walk */

  /* adjusts accuracy of time-integration */
#ifdef TIDAL_TIMESTEP_CRITERION
  double TidalTimestepPrefac;    /*!< tidal timestep prefactor for non-gas particles (upstream calibration 0.10; 0.5 with SINGLE_STAR_TIMESTEPPING) */
  double TidalTimestepPrefacGas; /*!< tidal timestep prefactor for gas (upstream 0.5) */
#endif
#ifdef WAKEUP
  int WakeupTargetBin;           /*!< woken-cell bin: 0 = waker bin - log2(WAKEUP) (upstream), 1 = waker bin, 2 = highest active bin */
#endif
  double ErrTolIntAccuracy;	/*!< accuracy tolerance parameter \f$ \eta \f$ for timestep criterion. The timesteps is \f$ \Delta t = \sqrt{\frac{2 \eta eps}{a}} \f$ */
  double MinSizeTimestep,	/*!< minimum allowed timestep. Normally, the simulation terminates if the timestep determined by the timestep criteria falls below this limit. */
         MaxSizeTimestep;		/*!< maximum allowed timestep */
  double MaxRMSDisplacementFac;	/*!< this determines a global timestep criterion for cosmological simulations in comoving coordinates.  To this end, the code computes the rms velocity
				   of all particles, and limits the timestep such that the rms displacement is a fraction of the mean particle separation (determined from the particle mass and the cosmological parameters). This parameter specifies this fraction. */
  int MaxMemSize;
  double CourantFac;		/*!< Courant factor */

  /* frequency of tree reconstruction/domain decomposition */
  double TreeDomainUpdateFrequency;	/*!< controls frequency of domain decompositions  */
  double DomainFacWork;     /*!< adaptive load-balance weights: moving averages over the decomposition */
  double DomainFacWorkGas;  /*!<   history, kept in All so they survive a restart (resetting them shifts */
  double DomainFacLoad;     /*!<   the next domain split) */
#ifdef MHD_MODIFIED_GRADIENT
  double ActiveFractionForMGSweep;  /*!< minimum active gas fraction to trigger the global MG div(B) solve; on smaller timesteps the local CG correction is used instead */
  int Flag_SkipMGSolve;             /*!< per-timestep flag: 1 = skip MG global solve this step (use CG fallback), 0 = run MG */
#endif

  /* gravitational and hydrodynamical softening lengths (given in terms of an `equivalent' Plummer softening length) five groups of particles are supported 0=gas,1=halo,2=disk,3=bulge,4=stars */
    double MinGasKernelRadiusFractional; /*!< minimim allowed gas kernel length relative to force softening (what you actually set) */
    double MinKernelRadius;			/*!< minimum allowed gas kernel length */
    double MaxKernelRadius;           /*!< minimum allowed gas kernel length */

  double SofteningGas,		/*!< for type 0 */
    SofteningHalo,		/*!< for type 1 */
    SofteningDisk,		/*!< for type 2 */
    SofteningBulge,		/*!< for type 3 */
    SofteningStars,		/*!< for type 4 */
    SofteningBndry;		/*!< for type 5 */

  double SofteningGasMaxPhys,	/*!< for type 0 */
    SofteningHaloMaxPhys,	/*!< for type 1 */
    SofteningDiskMaxPhys,	/*!< for type 2 */
    SofteningBulgeMaxPhys,	/*!< for type 3 */
    SofteningStarsMaxPhys,	/*!< for type 4 */
    SofteningBndryMaxPhys;	/*!< for type 5 */

  double ForceSoftening[6];	/*!< current (comoving) gravitational softening lengths for each particle type -- multiplied by a factor 1/KERNEL_FAC_FROM_FORCESOFT_TO_PLUMMER to define the maximum kernel extent - at that scale the force is Newtonian */

  /*! If particle masses are all equal for one type, the corresponding entry in MassTable is set to this value, * allowing the size of the snapshot files to be reduced */
  double MassTable[6];

  /* some filenames */
  char InitCondFile[100],
    OutputDir[100],
    SnapshotFileBase[100],
    RestartFile[100], ResubmitCommand[100], OutputListFilename[100];

#ifdef COOL_GRACKLE
    char GrackleDataFile[100];
#endif
    /*! table with desired output times */
    double OutputListTimes[MAXLEN_OUTPUTLIST];
    char OutputListFlag[MAXLEN_OUTPUTLIST];
    int OutputListLength;		/*!< number of times stored in table of desired output times */

#ifdef TURB_DRIVING
    double TurbInjectedEnergy;
    double TurbDissipatedEnergy;
#if defined(TURB_DRIVING_SPECTRUMGRID)
    double TimeBetTurbSpectrum;
    double TimeNextTurbSpectrum;
    int FileNumberTurbSpectrum;
#endif
#ifdef TURB_DRIVING_TARGET_VRMS_REGION
    double TurbDriving_DrivingNormFactor; /* gain on the driving acceleration, set by the PID loop on ln(v_target/v_rms) */
    double TurbDriving_PID_Integral;      /* integral term, in units of ln(gain) */
    double TurbDriving_PID_Derivative;    /* low-pass filtered derivative term, in units of ln(gain) */
    double TurbDriving_PID_LastError;     /* error at the previous update */
    int TurbDriving_PID_Started;          /* 0 until the first measurement seeds the loop */
    double TurbDriving_PID_Kp, TurbDriving_PID_Ti, TurbDriving_PID_Td; /* gains; Ti, Td in units of TurbDrive_MaxWavelength/TurbDrive_ApproxRMSVturb */
#endif
#endif
    
#ifdef RADTRANSFER
    integertime Radiation_Ti_begstep;
    integertime Radiation_Ti_endstep;
#endif
#ifdef TRANSPORT_SUBCYCLE
    int Transport_Subcycle_N;               /*!< number of transport subcycles this step */
    double Transport_Subcycle_dt_fraction;   /*!< = 1.0/Transport_Subcycle_N, fraction of full dt per sub-step */
#endif
#ifdef RT_EVOLVE_INTENSITIES
    double Rad_Intensity_Direction[N_RT_INTENSITY_BINS][3];
#endif

#if (defined(SINGLE_STAR_FB_SNE) && defined(SINGLE_STAR_STARFORGE_PROTOSTELLAR_EVOLUTION)) || defined(SINGLE_STAR_FB_SNE_N_EJECTA_QUADRANT)
    double SN_Ejecta_Direction[SINGLE_STAR_FB_SNE_N_EJECTA][3];
#endif

#if defined(RT_CHEM_PHOTOION) && !(defined(GALSF_FB_FIRE_RT_HIIHEATING) || defined(GALSF))
    double IonizingLuminosityPerSolarMass_cgs;
    double star_Teff;
#endif

#ifdef RT_ISRF_BACKGROUND
    double InterstellarRadiationFieldStrength;
    double RadiationBackgroundRedshift;
#endif
#ifdef GHOSDT_G0_CR
    double Mgas0;     /*!< GHOSDT: total gas mass in the initial conditions */
    double FactorG0;  /*!< GHOSDT: ISRF and CR-rate scale factor, SFR(<30 Myr) / (Mgas0 / 4 Gyr) */
#endif
#ifdef RT_GREY_ABSORBER_TEST
    double GreyTest_Kappa_cgs; /* opacity of the grey test band [cm^2/g] */
    double GreyTest_Luminosity_Lsun; /* mean luminosity of each non-gas source in the grey band [Lsun] */
    double GreyTest_PulseAmplitude, GreyTest_PulsePeriod; /* L(t) = L0 (1 + A sin(2 pi t / period)), period in code time units */
#endif
#ifdef RT_LTE_GREY
    double LTE_Kappa_Abs_cgs, LTE_Kappa_Scat_cgs; /* absorption and scattering opacities [cm^2/g] at (LTE_Kappa_Rho0_cgs, LTE_Kappa_T0) */
    double LTE_Kappa_Abs_RhoExponent, LTE_Kappa_Abs_TExponent, LTE_Kappa_Scat_RhoExponent, LTE_Kappa_Scat_TExponent; /* kappa = kappa0 (rho/rho0)^a (T/T0)^b */
    double LTE_Kappa_Rho0_cgs, LTE_Kappa_T0; /* [g/cm^3], [K] */
    double LTE_MeanMolecularWeight; /* T = mu m_p (gamma-1) u / k_B */
    double LTE_HeatCapacity_Alpha_cgs; /* if > 0: gas energy density alpha T^4 [erg/cm^3/K^4] in place of the ideal gas, for T only */
#endif
#if defined(SINGLE_STAR_SINK_DYNAMICS) && (defined(RADTRANSFER) || defined(RT_USE_GRAVTREE))
    double StellarLuminosityFactor; /* multiplies the radiation single-star sinks emit into RT, all bands */
#endif
#ifdef RT_INFRARED
    double InitRadiationTemp;
#endif

#ifdef RT_LEBRON
    double PhotonMomentum_Coupled_Fraction;
#ifdef GALSF_FB_FIRE_RT_LONGRANGE
    double PhotonMomentum_fUV;
    double PhotonMomentum_fOPT;
#endif
#endif
#ifdef SINK_PHOTONMOMENTUM
    double Sink_Rad_MomentumFactor;
#endif

#ifdef GRAVITY_ANALYTIC_STRATIFIED_DISK
    double StratDisk_SigmaStar; /*!< stellar-disk surface density (code units) */
    double StratDisk_ZStar;     /*!< stellar-disk scale height */
    double StratDisk_RhoDM;     /*!< midplane dark-matter density */
    double StratDisk_R0;        /*!< galactocentric radius (sets the vertical scale of the halo term) */
#endif
#ifdef GRAIN_FLUID
#define GRAIN_PTYPES 8 /* default to allowed particle type for grains == 3, only, but can make this a more extended list as desired */
#ifdef GRAIN_RDI_TESTPROBLEM
#if(NUMDIMS==3)
#define GRAV_DIRECTION_RDI 2
#else
#define GRAV_DIRECTION_RDI 1
#endif
    double Grain_Charge_Parameter;
    double Dust_to_Gas_Mass_Ratio;
    double Vertical_Gravity_Strength;
    double Vertical_Grain_Accel;
    double Vertical_Grain_Accel_Angle;
#ifdef BOX_SHEARING
    double Pressure_Gradient_Accel;
#endif
#ifdef RT_OPACITY_FROM_EXPLICIT_GRAINS
    double Grain_Q_at_MaxGrainSize;
#endif
#endif // GRAIN_RDI_TESTPROBLEM
    double Grain_Internal_Density;
    double Grain_Size_Min;
    double Grain_Size_Max;
    double Grain_Size_Spectrum_Powerlaw;
#endif
#if defined(RT_OPACITY_FROM_EXPLICIT_GRAINS) && defined(RT_GENERIC_USER_FREQ)
    double Grain_Absorbed_Fraction_vs_Total_Extinction;
#endif

#ifdef PIC_MHD
    double PIC_Charge_to_Mass_Ratio;
#endif

#ifdef COSMIC_RAY_FLUID
    double CosmicRayDiffusionCoeff;
#endif

#ifdef STARS_INTEGRATED_BY_RUMI
  char   RumiConfigFile[256];            /*!< RUMI++ config file (integrator keys) */
  double RumiStarMaxTimestep;            /*!< cap on the common star step [code units], 0 = none */
  int    RumiNumThreads;                 /*!< Kokkos host threads per RUMI++ rank, 0 = Kokkos default */
  double RumiLengthUnitPc, RumiMassUnitMsun, RumiVelUnitKms; /*!< RUMI++ units in code units (0: pc, Msun, km/s); tests in G = 1 units map 1:1 */
  int    RumiNumRanks;                   /*!< tasks 0..RumiNumRanks-1 run RUMI++ (its distributed path), default 1 */
  int    RumiDeviceId;                   /*!< GPU of the RUMI++ task, -1 = Kokkos default */
  int    RumiPrintInterval;              /*!< star steps between RUMI++ energy/timer lines, 0 = off */
  int    RumiReplayDump;                 /*!< 1: write the first RUMI++ state, G and step for a standalone replay */
#endif

#ifdef KETJU_REGULARIZATION
  double KetjuRegionRadius;              /*!< physical radius of KETJU regions [code units] */
  double KetjuMinBHMass;                 /*!< minimum Type 5 stage-7 (BH/relic) mass to act as always-center [code units], 0=off */
  double KetjuMinStarMass;               /*!< minimum Type 5 stage<7 (star) mass to be a chain candidate [code units], 0=off */
  double KetjuIntegrationTolerance;      /*!< GBS relative tolerance (default 1e-9) */
  char   KetjuPNTerms[20];              /*!< PN term flags: "all","none","no_spin", or bitstring */
  int    KetjuEnableBHMergerKicks;       /*!< enable GW recoil kicks for BH mergers */
  int    KetjuUseStarStarSoftening;      /*!< keep softening between stars inside chain */
  double KetjuTimestepLimitingFactor;    /*!< radius factor for timestep limiting (default 100) */
  int    KetjuMaxStepCount;              /*!< max MSTAR integration steps before bail-out (default 100000, 0=off) */
  double KetjuExpandBinariesFactor;      /*!< expand tight binaries if period < factor*dt (default 0=off, typical 0.1) */
  double KetjuMinParticlesPerTask;       /*!< minimum particles per compute task for load balancing (default 10) */
  double KetjuRegionMotionCapFactor;     /*!< scales the region-step motion caps 0.1 r/v_CoM and r/(6 sigma); 0 = off */
  double KetjuTidalStepRes;              /*!< region-step floor res*P(1-e)^1.5 for tidally kicked members' binaries (0 = off) */
  double KetjuTidalErrorBudget;          /*!< per-step tidal kick energy mu|T|a v_p dt allowed, in units of the binary's |E| */
  int    KetjuSmoothTide;                /*!< 1: members feel the external tide inside MSTAR, the host kicks only the CoM */
  int    KetjuKeplerPairs;               /*!< 1: two-body regions without PN advance by an exact Kepler drift instead of MSTAR */
  double KetjuFlybyStepEta;              /*!< Type-4 stars outside regions: symmetrised fly-by pair step factor (0 = off) */
  int    KetjuEnableSDAR;                /*!< 1: adaptive multi-binary tidal-perturbation SDAR inside MSTAR (env KETJU_SDAR=0|1 overrides) */
  double KetjuSDARKref;                  /*!< SDAR target slowed tidal perturbation ratio gamma_sd <= KetjuSDARKref */
  double KetjuSDARC;                     /*!< SDAR c.o.m. orbital-timescale cap factor */
  int    KetjuTeamRowsMaxN;              /*!< largest N running all GBS rows inside one team (<= 0: 32 on host CPU, 96 on device) */
#endif

#ifdef GALSF		/* star formation and feedback sector */
  double CritOverDensity;
  double CritPhysDensity;
  double OverDensThresh;
  double PhysDensThresh;
  double MaxSfrTimescale;

#ifdef GALSF_EFFECTIVE_EQS
  double EgySpecSN;
  double FactorSN;
  double EgySpecCold;
  double FactorEVP;
  double FeedbackEnergy;
  double TempSupernova;
  double TempClouds;
  double FactorForSofterEQS;
#endif

#ifdef GALSF_FB_FIRE_RT_LOCALRP
  double RP_Local_Momentum_Renormalization;
#endif

#ifdef GALSF_SUBGRID_WINDS
#ifndef GALSF_SUBGRID_WIND_SCALING
#define GALSF_SUBGRID_WIND_SCALING 0 // default to constant-velocity winds //
#endif
  double WindEfficiency;
  double WindEnergyFraction;
  double WindFreeTravelMaxTimeFactor;  /* maximum free travel time in units of the Hubble time at the current simulation redshift */
  double WindFreeTravelDensFac;
#if (GALSF_SUBGRID_WIND_SCALING>0)
  double VariableWindVelFactor;  /* wind velocity in units of the halo escape velocity */
  double VariableWindSpecMomentum;  /* momentum available for wind per unit mass of stars formed, in internal velocity units */
#endif
#endif // GALSF_SUBGRID_WINDS //

#ifdef GALSF_FB_FIRE_STELLAREVOLUTION
    double SNe_Energy_Renormalization;
    double StellarMassLoss_Rate_Renormalization;
    double StellarMassLoss_Energy_Renormalization;
#if defined(COSMIC_RAY_FLUID) || defined(COSMIC_RAY_SUBGRID_LEBRON)
#define CR_DYNAMICAL_INJECTION_IN_SNE
    double CosmicRay_SNeFraction;
#endif
#endif


#ifdef GALSF_FB_FIRE_RT_HIIHEATING
    double HIIRegion_fLum_Coupled;
#endif
    
#ifdef GALSF_FB_FIRE_AGE_TRACERS
    double AgeTracerRateNormalization;              /* Determines Fraction of time to do age tracer deposition (with checks depending on time bin width for current star) */
#ifdef GALSF_FB_FIRE_AGE_TRACERS_CUSTOM
    double AgeTracerTimeBins[NUM_AGE_TRACERS+1];    /* Bin edges (left) for stellar age passive scalar tracers when using custom (uneven) bins the final value is the right edge of the final bin, hence a total size +1 the number of tracers */
    char   AgeTracerListFilename[100];              /* file name to read ages from (in Myr) as a single column */
#else
    double AgeTracerBinStart;                       /* left bin edge of first age tracers (Myr) - for log spaced bins */
    double AgeTracerBinEnd;                         /* right bin edge of last age tracer (Myr)  - for log spaced bins */
#endif
#endif

#endif // GALSF

#ifdef GALSF_LIMIT_FBTIMESTEPS_FROM_BELOW
    double Dt_Since_LastFBCalc_Gyr; // time since last feedback event occurred, needs to be set
    double Dt_Min_Between_FBCalc_Gyr; // minimum timestep to enforce between feedback calculations, for optimization
#endif
    
#if (defined(GALSF) && defined(METALS)) || defined(COOL_METAL_LINES_BY_SPECIES) || defined(GALSF_FB_FIRE_RT_LOCALRP) || defined(GALSF_FB_FIRE_RT_HIIHEATING) || defined(GALSF_FB_MECHANICAL) || defined(GALSF_FB_FIRE_RT_LONGRANGE) || defined(GALSF_FB_THERMAL)
#define INIT_STELLAR_METALS_AGES_DEFINED // convenience flag for later to know these variables exist
    double InitMetallicityinSolar;
    double InitStellarAgeinGyr;
#endif
    
#if defined(SINK_WIND_KICK) || defined(SINK_WIND_SPAWN)
    double Sink_accreted_fraction;
    double Sink_outflow_velocity;
#endif

#if defined(SINGLE_STAR_FB_JETS)
    double Sink_outflow_jetlaunchvelscaling; // scales the amount of accretion power going into jets, we eject (1-All.Sink_accreted_fraction) fraction of the accreted mass at this value times the Keplerian velocity at the protostellar radius. If set to 1 then the mass and power loading of the jets are both (1-All.Sink_accreted_fraction)
#endif

#if defined(SINK_COSMIC_RAYS)
    double Sink_CosmicRay_Injection_Efficiency;
#endif
    
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    double CosmicRay_Subgrid_Vstream_0;
    double CosmicRay_Subgrid_Kappa_0;
#endif

    
#if defined(RADTRANSFER) || defined(RT_USE_GRAVTREE)
    double RHD_bins_nu_min_ev[N_RT_FREQ_BINS]; /* minimum frequency of the radiation 'bin' in eV */
    double RHD_bins_nu_max_ev[N_RT_FREQ_BINS]; /* maximum frequency of the radiation 'bin' in eV */
#endif
    
#ifdef METALS
    double SolarAbundances[NUM_METAL_SPECIES];
#ifdef COOL_METAL_LINES_BY_SPECIES
    int SpeciesTableInUse;
#endif
#endif

    
#if defined(GALSF_ISMDUSTCHEM_MODEL)
    double Initial_ISMDustChem_Depletion; /* initial depletion for silicate dust species if defined */
    double Initial_ISMDustChem_SiliconToCarbonRatio; /* sets rough mass ratio between silicates are carbonaceous dust for given initial depletion */
    double ISMDustChem_AtomicMassTable[NUM_ISMDUSTCHEM_ELEMENTS]; /* atomic mass for each element in metallicity field */
    double ISMDustChem_SNeSputteringShutOffTime; /* amount of time to turn off thermal sputtering after SNe event to avoid double counting dust destruction */
    int ISMDustChem_SilicateMetallicityFieldIndexTable[GALSF_ISMDUSTCHEM_VAR_ELEM_IN_SILICATES]; /* index in metallicity field for elements which make up silicate dust (O, Mg, Si, and possibly Fe) */
    double ISMDustChem_SilicateNumberOfAtomsTable[GALSF_ISMDUSTCHEM_VAR_ELEM_IN_SILICATES]; /* number of O, Mg, Si, and possibly Fe in one formula unit of silicate dust */
    double ISMDustChem_EffectiveSilicateDustAtomicWeight; /* atomic weight of one formula unit of silicate dust, depends on which optional module you use */
    // Scaling arguements from parameter file used to adjust each dust process
    double ISMDustChem_SNeIIDustScaling;
    double ISMDustChem_SNeIaDustScaling;
    double ISMDustChem_AGBDustScaling;
    double ISMDustChem_DustAccretionScaling;
    double ISMDustChem_ThermalSputteringScaling;
    double ISMDustChem_AccretionTcutoffScaling;
    double ISMDustChem_SNeGasClearedOfDustScaling;
#if (GALSF_ISMDUSTCHEM_MODEL & 2)
    double ISMDustChem_SpeciesBulkDens[4]; /* condensed bulk density for silicates, carbonaceous, SiC, and metallic iron */
    int ISMDustChem_TrackedSpeciesIDTable[NUM_ISMDUSTCHEM_SPECIES]; /* contains unique ID numbers for each tracked dust species which correspond to their location in ISMDustChem_SpeciesFieldIndexTable. Returns -1 for untracked species  */
    int ISMDustChem_SpeciesFieldIndexTable[NUM_ISMDUSTCHEM_SPECIES_IDS]; /* index in dust species field for given dust species. Sparse table indexed by fixed species ID (0..NUM_ISMDUSTCHEM_SPECIES_IDS-1), returns the packed field slot or -1 if untracked. */
    int ISMDustChem_Sil_Index;
    int ISMDustChem_Carb_Index;
    int ISMDustChem_SiC_Index;
    int ISMDustChem_FreeIron_Index ;
    int ISMDustChem_ORes_Index;
    int ISMDustChem_InclIron_Index;
#endif
#if defined(GALSF_ISMDUSTCHEM_GRAINSIZEEVO)
    double UnitGrainNumber; /* factor to convert internal grain number unit to number of grains */
    double UnitGrainLength_in_cm; /* factor to convert internal grain length unit to cm */
    double ISMDustChem_SNeShatteringScaling;
    double ISMDustChem_SNeSputteringScaling;
    double ISMDustChem_ShatteringScaling;
    double ISMDustChem_CoagulationScaling;
    double ISMDustChem_VCoagScaling;
    double ISMDustChem_CoagDensityEnhancementScaling;
    double ISMDustChem_GrainVelocityScaling;
    double ISMDustChem_PhotodestructionScaling; /* dispersion of grain velocities in the ISM */
    double ISMDustChem_Grain_Size_Min;
    double ISMDustChem_Grain_Size_Max;
    double ISMDustChem_GrainBinSize; /* bin width of logarithmically spaced grain sizes */
    double ISMDustChem_GrainBinEdges[NUM_ISMDUSTCHEM_SIZE_BINS+1]; /* edges of each grain size bin */
    double ISMDustChem_GrainBinCenters[NUM_ISMDUSTCHEM_SIZE_BINS]; /* centers of each grain size bin in log space */
    double ISMDustChem_C_NiNj[NUM_ISMDUSTCHEM_SIZE_BINS][NUM_ISMDUSTCHEM_SIZE_BINS]; /* pre-computed coefficients for coagulation/shattering polynomial */
    double ISMDustChem_C_Njsi[NUM_ISMDUSTCHEM_SIZE_BINS][NUM_ISMDUSTCHEM_SIZE_BINS];
    double ISMDustChem_C_Nisj[NUM_ISMDUSTCHEM_SIZE_BINS][NUM_ISMDUSTCHEM_SIZE_BINS];
    double ISMDustChem_C_sisj[NUM_ISMDUSTCHEM_SIZE_BINS][NUM_ISMDUSTCHEM_SIZE_BINS];
#endif
#endif

    
#ifdef GR_TABULATED_COSMOLOGY
  double DarkEnergyConstantW;	/*!< fixed w for equation of state */
#if defined(GR_TABULATED_COSMOLOGY_W) || defined(GR_TABULATED_COSMOLOGY_G) || defined(GR_TABULATED_COSMOLOGY_H)
#ifndef GR_TABULATED_COSMOLOGY_W
#define GR_TABULATED_COSMOLOGY_W
#endif
  char TabulatedCosmologyFile[100];	/*!< tabulated parameters for expansion and/or gravity */
#ifdef GR_TABULATED_COSMOLOGY_G
  double Gini;
#endif
#endif
#endif

#ifdef SPHAV_CD10_VISCOSITY_SWITCH
  double ViscosityAMin;
  double ViscosityAMax;
#endif

#ifdef TURB_DIFFUSION
  double TurbDiffusion_Coefficient;
#ifdef TURB_DIFF_DYNAMIC
  double TurbDynamicDiffFac;
  int TurbDynamicDiffIterations;
  double TurbDynamicDiffSmoothing;
  double TurbDynamicDiffMax;
#endif
#endif

#if defined(CONDUCTION)
   double ConductionCoeff;	/*!< Thermal Conductivity */
#endif

#if defined(VISCOSITY)
   double ShearViscosityCoeff;
   double BulkViscosityCoeff;
#endif

#if defined(CONDUCTION_SPITZER) || defined(VISCOSITY_BRAGINSKII)
    double ElectronFreePathFactor;	/*!< Factor to get electron mean free path */
#endif

#ifdef MAGNETIC
#ifdef MHD_B_SET_IN_PARAMS
  double BiniX, BiniY, BiniZ;	/*!< Initial values for B */
#endif
#ifdef SPH_TP12_ARTIFICIAL_RESISTIVITY
  double ArtMagDispConst;	/*!< Sets the parameter \f$\alpha\f$ of the artificial magnetic disipation */
#endif
#ifdef DIVBCLEANING_DEDNER
  double FastestWaveSpeed;
  double FastestWaveDecay;
  double DivBcleanParabolicSigma;
  double DivBcleanHyperbolicSigma;
#endif
#endif /* MAGNETIC */

#if (defined(SINK_PARTICLES) || defined(GALSF_SUBGRID_WINDS)) && defined(FOF)
  double TimeNextOnTheFlyFoF;
  double TimeBetOnTheFlyFoF;
#endif
#if defined(FOF) && defined(SUBFIND_HBT)
  double TimeBetOnTheFlySubfind;   /* catalogue-only calls of the finders between snapshots (0: none); a factor in comoving runs, as TimeBetSnapshot */
  double TimeNextOnTheFlySubfind;
#endif

#ifdef SINK_PARTICLES
  double SinkAccretionFactor;	/*!< Rescale sink accretion rate normaliation */
  double SinkFeedbackFactor;	/*!< Rescale sink feedback normalization */
#ifdef SINGLE_STAR_SINK_DYNAMICS
  double SinkMergerMaxMass;         /*!< most massive sink another sink may absorb (code units); 0 = 10 x its Sink_Formation_Mass */
  double SinkMergerMaxRadiusFactor; /*!< sinks merge only inside this many sink radii */
#endif
  double SeedSinkMass;          /*!< Seed sink particle mass */
#if defined(SINK_SEED_FROM_FOF) || defined(SINK_SEED_FROM_LOCALGAS)
  double SeedSinkMassSigma;     /*!< Standard deviation of initial sink particle masses */
  double SeedSinkMinRedshift;   /*!< Minimum redshift where sink seeds are allowed */
#ifdef SINK_SEED_FROM_LOCALGAS
  double SeedSinkPerUnitMass;   /*!< Defines probability per unit mass of seed sink forming */
#endif
#endif
#ifdef SINK_ALPHADISK_ACCRETION
  double SeedReservoirMass;         /*!< Seed alpha disk mass */
#endif
#if defined(GALSF) && defined(SINGLE_STAR_SINK_DYNAMICS)
  MyIDType FreshSinkIDNext; /*!< lowest ID a sink may be given when its cell's ID is shared; above every such ID handed out so far */
#endif
#ifdef SINK_WIND_SPAWN
  double Sink_outflow_particlemass; /*!< target mass for feedback particles to be spawned */
  double Sink_outflow_temperature;
  MyIDType SpawnedWindCellID;
#ifdef SINGLE_STAR_FB_WINDS
  double Cell_Spawn_Mass_ratio_MS;  /*!< target mass for feedback particles to be spawned for main sequence winds in STARFORGE*/
#endif
#endif
#ifdef SINK_SEED_FROM_FOF
  double MinFoFMassForNewSeed;      /*!< Halo mass required before new seed is put in */
#endif
  double SinkNgbFactor;             /*!< Factor by which the gas neighbour count should be increased/decreased */
  double SinkMaxAccretionRadius;
  double SinkEddingtonFactor;	    /*!< Factor above Eddington */
  double SinkRadiativeEfficiency;   /*!< Radiative efficiency determined by the spin value, default value is 0.1 */
#endif

#if defined(EOS_TILLOTSON) || defined(EOS_ELASTIC)
  double Tillotson_EOS_params[7][12]; /*! < holds parameters for Tillotson EOS for solids */
#endif

#ifdef EOS_TABULATED
    char EosTable[100];
#endif

#ifdef EOS_ANEOS
#ifndef ANEOS_MAX_MATERIALS
#define ANEOS_MAX_MATERIALS 7
#endif
    int  AneosNumMaterials;                       /* number of ANEOS material tables to load */
    char AneosTableFiles[ANEOS_MAX_MATERIALS][256]; /* file paths for each material's SESAME table */
#endif
    
#ifdef SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM
    Vec3<double> SpecialParticle_Position_ForRefinement[SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM];
    double Mass_Accreted_By_SpecialParticle[SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM];
    double Mass_of_SpecialParticle[SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM];
#endif

#ifdef AGS_KERNELRADIUS_CALCULATION_IS_ACTIVE
  double AGS_DesNumNgb;
  double AGS_MaxNumNgbDeviation;
#endif

#ifdef DM_FUZZY
  double ScalarField_hbar_over_mass;
#endif

#ifdef TURB_DRIVING
  double TurbDriving_Global_DecayTime;
  double TurbDriving_Global_AccelerationPowerVariable;
  double TurbDriving_Global_DtTurbUpdates;
  double TurbDriving_Global_DrivingScaleKMinVar;
  double TurbDriving_Global_DrivingScaleKMaxVar;
  double TurbDriving_Global_SolenoidalFraction;
  int    TurbDriving_Global_DrivingSpectrumKey;
  int    TurbDriving_Global_DrivingRandomNumberKey;
#endif

#if defined(COOLING) && defined(COOL_GRACKLE)
    code_units GrackleUnits;
#endif

#if defined(SINK_WIND_SPAWN_SET_BFIELD_POLTOR)
  double Sink_spawn_injectionradius;
  double B_spawn_pol;
  double B_spawn_tor;
#endif
#ifdef SINK_WIND_SPAWN_SET_JET_PRECESSION
  double Sink_jet_precess_degree;
  double Sink_jet_precess_period;
#endif
}
All;


#ifdef EOS_ELASTIC
/* row of All.Tillotson_EOS_params holding a cell's shear modulus [10] and yield strength [11]: its own material under
   EOS_TILLOTSON (the named presets), otherwise row 0 (the parameterfile values), which every cell then shares */
static inline int elastic_material_row(int composition_type)
{
#ifdef EOS_TILLOTSON
    return composition_type;
#else
    (void)composition_type; return 0;
#endif
}
/* signal speed^2 added by the deviatoric stiffness: dS/dt = 2 mu (strain rate - trace/NUMDIMS) raises the longitudinal
   modulus by 2 (1 - 1/NUMDIMS) mu, i.e. c^2 by mu/rho in 2D and 4/3 mu/rho in 3D */
static inline double elastic_longitudinal_soundspeed2_excess(int composition_type, double rho)
{
    return 2.*(1.-1./NUMDIMS) * All.Tillotson_EOS_params[elastic_material_row(composition_type)][10] / rho;
}
#endif
#ifdef STARFORGE_GMC_TURBINIT
/* MakeCloud's default uniform-sphere ICs, which GravAccel_GMCTurbInit assumes: a cloud of radius
   STARFORGE_GMC_TURBINIT_CLOUD_RADIUS_IN_BOXSIZE * BoxSize at the box centre, holding this fraction of the gas mass */
constexpr double STARFORGE_GMC_TURBINIT_CLOUD_RADIUS_IN_BOXSIZE = 0.1;
constexpr double STARFORGE_GMC_TURBINIT_CLOUD_MASS_FRACTION = 0.808;
#endif


/* slots of the metal-origin labels (CellP.MetalMassFrom, per unit cell mass): 0-3 metals by the channel that ejected them last (SN, AGB, wind, Ia) */
#ifdef STELLA_ORIGIN_LABELS_THROUGH_STARS
#if !defined(GALSF_RESOLVEDISM_FB) || !defined(GALSF_RESOLVEDISM_SAMPLE_IMF) || !defined(GALSF_RESOLVEDISM_STELLAR_TABLES) || !defined(METALS)
#error "STELLA_ORIGIN_LABELS_THROUGH_STARS needs GALSF_RESOLVEDISM_FB, GALSF_RESOLVEDISM_SAMPLE_IMF, GALSF_RESOLVEDISM_STELLAR_TABLES and METALS"
#endif
#ifndef STELLA_RECYCLING_GENERATIONS
#define STELLA_RECYCLING_GENERATIONS 3
#endif
#if (STELLA_RECYCLING_GENERATIONS) < 1
#error "STELLA_RECYCLING_GENERATIONS must be at least 1"
#endif
#define N_METAL_ORIGIN_SLOTS (8 + (STELLA_RECYCLING_GENERATIONS)) /* 4-7 fresh yields by the channel that made them; 8.. mass fraction that has been inside a star at least 1, 2, ... times */
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
#error "STELLA_ORIGIN_LABELS_THROUGH_STARS: MFM only; the labels do not move with the MFV mass flux, and the MFV metal advection they would follow is itself not exact (STL-511)"
#endif
#if defined(TURB_DIFF_METALS) && !defined(METALS_EXACT_PAIRWISE_EXCHANGE)
#error "STELLA_ORIGIN_LABELS_THROUGH_STARS with TURB_DIFF_METALS needs METALS_EXACT_PAIRWISE_EXCHANGE (MFM): the labels diffuse only in that exchange (STL-512)"
#endif
#else
#define N_METAL_ORIGIN_SLOTS 4
#endif

#include "particle_data.h"
#include "cell_data.h"
#ifdef RT_TREECOL_GAS_TARGETS_ONLY
#define TREECOL_BINS(i) (CellP[i].ColumnDensityBins) /* tree column bins [species][bin] of gas cell i */
#elif defined(RT_USE_TREECOL_FOR_NH)
#define TREECOL_BINS(i) (P[i].ColumnDensityBins)
#endif

static_assert(std::is_trivially_copyable<particle_data>::value, "particle_data must be trivially copyable for MPI");
static_assert(std::is_trivially_copyable<gas_cell_data>::value, "gas_cell_data must be trivially copyable for MPI");




/* global state of system for checking conservation, etc. */
extern struct state_of_system
{
  double Mass,
    EnergyKin,
    EnergyPot,
    EnergyInt,
    EnergyTot,
    Momentum[4],
    AngMomentum[4],
    CenterOfMass[4],
    MassComp[6],
    EnergyKinComp[6],
    EnergyPotComp[6],
    EnergyIntComp[6],
    EnergyTotComp[6],
    MomentumComp[6][4],
    AngMomentumComp[6][4],
    CenterOfMassComp[6][4];
}
SysState, SysStateAtStart, SysStateAtEnd;


/* Various structures for communication during the gravity computation. */

extern struct data_index
{
  int Task;
  int Index;
  int IndexGet;
}
 *DataIndexTable;		/*!< the particles to be exported are grouped by task-number. This table allows the results to be disentangled again and to be assigned to the correct particle */


extern struct data_nodelist
{
  int NodeList[NODELISTLENGTH];
}
*DataNodeList;


extern struct gravdata_in
{
    int Type;
    Vec3<MyFloat> Pos;
    MyFloat Soft;
    MyFloat Mass;
#if defined(SINK_APPROACH_TIME_TRACKED) || defined(COMPUTE_JERK_IN_GRAVTREE) || defined(SINK_DYNFRICTION_FROMTREE)
    Vec3<MyFloat> Vel;
#endif
#if defined(SINK_DYNFRICTION_FROMTREE)
    MyFloat Sink_Mass;
#endif
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || defined(ADAPTIVE_GRAVSOFT_FORALL)
    MyFloat AGS_zeta;
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    SymmetricTensor2<MyScratchFloat> tidal_tensorps_prevstep;
#endif
#ifdef KETJU_REGULARIZATION
#ifdef KETJU_TYPE4_STARS
    double KetjuChainSphere[4]; /*!< chain bounding sphere of the target (tree opens nodes overlapping it) */
#endif
    MyIDType KetjuChainID;  /*!< shared chain ID for KETJU members — tree walk uses this to skip same-chain Type-5 neighbors in Min_Sink_Approach_Time/Freefall_time */
#endif
    MyFloat OldAcc;
    int NodeList[NODELISTLENGTH];
}
 *GravDataIn,			/*!< holds particle data to be exported to other processors */
 *GravDataGet;			/*!< holds particle data imported from other processors */


extern struct gravdata_out
{
    Vec3<MyDouble> Acc;
#ifdef TREE_SHORTRANGE_POT_FROM_FORCE_DIAG
    MyDouble TreePotForceCorr;
#endif
#ifdef RT_USE_TREECOL_FOR_NH
    MyDouble ColumnDensityBins[TREECOL_NSPECIES][RT_USE_TREECOL_FOR_NH];
#endif
#ifdef COUNT_MASS_IN_GRAVTREE
    MyDouble TreeMass;
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    MyDouble SubGrid_CosmicRayEnergyDensity;
#endif
#ifdef RT_OTVET
    SymmetricTensor2<MyDouble> ET[N_RT_FREQ_BINS];
#endif
#ifdef GALSF_FB_FIRE_RT_LONGRANGE
    MyDouble Rad_Flux_UV;
    MyDouble Rad_Flux_EUV;
#endif
#if defined(RT_USE_GRAVTREE_SAVE_RAD_ENERGY)
    MyDouble Rad_E_gamma[N_RT_FREQ_BINS];
#endif
#if defined(RT_USE_GRAVTREE_SAVE_RAD_FLUX)
    Vec3<MyDouble> Rad_Flux[N_RT_FREQ_BINS];
#endif
#ifdef CHIMES_STELLAR_FLUXES
    double Chimes_G0[CHIMES_LOCAL_UV_NBINS];
    double Chimes_fluxPhotIon[CHIMES_LOCAL_UV_NBINS];
#endif
#ifdef GALSF_RESOLVEDISM_G0_VARIABLE
    MyDouble UV_flux[NPIX];               /*!< HEALPix FUV flux per pixel, 6-13.6 eV (bins FUV_6_8EV + PHOTOELECTRIC) */
    MyDouble LW_flux[NPIX];               /*!< HEALPix LW flux per pixel, 11.2-13.6 eV (subset of FUV) */
#ifdef GALSF_RESOLVEDISM_NUV_VARIABLE
    MyDouble NUV_flux[NPIX];              /*!< HEALPix NUV flux per pixel, 3.4-8 eV (3.4-6 eV with GALSF_RESOLVEDISM_RADIATION_BANDS_DISJOINT) */
#endif
#ifdef GALSF_RESOLVEDISM_CELL_FLUX_6_8EV_TOTAL
    MyDouble F68_flux_tot;                /*!< 6-8 eV flux summed over pixels */
#endif
#ifdef GALSF_RESOLVEDISM_OPT_VARIABLE
    MyDouble OPT_flux[NPIX];              /*!< HEALPix optical+NIR flux per pixel, 0.4-3.4 eV */
#endif
#ifdef TREE_RAY
    MyFloat TreeRay_ShellUV[NPIX*TREE_RAY_NSHELL];   /*!< TreeRay: unattenuated per-(pixel,shell) source flux */
    MyFloat TreeRay_ShellLW[NPIX*TREE_RAY_NSHELL];
#ifdef GALSF_RESOLVEDISM_NUV_VARIABLE
    MyFloat TreeRay_ShellNUV[NPIX*TREE_RAY_NSHELL];
#endif
#ifdef GALSF_RESOLVEDISM_OPT_VARIABLE
    MyFloat TreeRay_ShellOPT[NPIX*TREE_RAY_NSHELL];
#endif
    MyFloat TreeRay_ShellCol[NPIX*TREE_RAY_NSHELL];  /*!< TreeRay: per-(pixel,shell) gas column contribution Sigma */
#ifdef TREE_RAY_PI
    MyFloat TreeRay_ShellIon[N_TRPI_BANDS*NPIX*TREE_RAY_NSHELL]; /*!< per-(band,pixel,shell) unattenuated ionizing flux */
    MyFloat TreeRay_ShellNH[NPIX*TREE_RAY_NSHELL];   /*!< per-(pixel,shell) neutral-H column contribution */
#ifdef TREERAY_PI_HE
    MyFloat TreeRay_ShellHeI[NPIX*TREE_RAY_NSHELL];  /*!< per-(pixel,shell) neutral-He column contribution */
    MyFloat TreeRay_ShellHeII[NPIX*TREE_RAY_NSHELL]; /*!< per-(pixel,shell) He+ column contribution */
#endif
#endif
#endif
#endif
#ifdef SINK_COMPTON_HEATING
    MyDouble Rad_Flux_AGN;
#endif
#ifdef SINK_SEED_FROM_LOCALGAS_TOTALMENCCRITERIA
    MyDouble MencInRcrit;
#endif
#ifdef EVALPOTENTIAL
    MyDouble Potential;
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
    SymmetricTensor2<MyScratchFloat> tidal_tensorps;
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    MyFloat tidal_zeta;
#endif
#endif
#ifdef COMPUTE_JERK_IN_GRAVTREE
    Vec3<MyDouble> GravJerk;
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
#ifdef SINK_APPROACH_TIME_TRACKED
    MyFloat Min_Sink_Freefall_time;    // minimum value of sqrt(R^3 / G(M_SINK + M_particle)) as calculated from the tree-walk
    MyFloat Min_Sink_Approach_Time; // smallest approach time t_a = |v_radial|/r
#ifdef SINGLE_STAR_FB_TIMESTEPLIMIT
    MyFloat Min_Sink_FeedbackTime; // minimum time for feedback to arrive from a star
#endif    
#endif
#endif
}
 *GravDataResult,		/*!< holds the partial results computed for imported particles. Note: We use GravDataResult = GravDataGet, such that the result replaces the imported data */
 *GravDataOut;			/*!< holds partial results received from other processors. This will overwrite the GravDataIn array */


extern struct potdata_out
{
  MyDouble Potential;
}
 *PotDataResult,		/*!< holds the partial results computed for imported particles. Note: We use GravDataResult = GravDataGet, such that the result replaces the imported data */
 *PotDataOut;			/*!< holds partial results received from other processors. This will overwrite the GravDataIn array */


extern struct info_block
{
  char label[4];
  char type[8];
  int ndim;
  int is_present[6];
}
*InfoBlock;



/* this structure needs to be defined here, because routines for feedback event rates, etc, are shared among files */
extern struct addFB_evaluate_data_in_
{
    Vec3<MyDouble> Pos, Vel; MyDouble Msne, unit_mom_SNe;
    MyFloat KernelRadius, V_i, SNe_v_ejecta;
#ifdef GALSF_FB_MECHANICAL
    MyFloat Area_weighted_sum[AREA_WEIGHTED_SUM_ELEMENTS];
#endif
#ifdef METALS
    MyDouble yields[NUM_METAL_SPECIES+NUM_ADDITIONAL_PASSIVESCALAR_SPECIES_FOR_YIELDS_AND_DIFFUSION];
#endif
    int NodeList[NODELISTLENGTH];
}
*addFB_evaluate_DataIn_, *addFB_evaluate_DataGet_;





/* Header for the standard file format */
extern struct io_header
{
  int npart[6];			    /*!< number of particles of each type in this file */
  double mass[6];           /*!< mass of particles of each type. If 0, then the masses are explicitly stored in the mass-block of the snapshot file, otherwise they are omitted */
  double time;			    /*!< time of snapshot file */
  double redshift;		    /*!< redshift of snapshot file */
  int flag_sfr;			    /*!< flags whether the simulation was including star formation */
  int flag_feedback;		/*!< flags whether feedback was included (obsolete) */
  unsigned int npartTotal[6];   /*!< total number of particles of each type in this snapshot. This can be different from npart if one is dealing with a multi-file snapshot. */
  int flag_cooling;		    /*!< flags whether cooling was included  */
  int num_files;		    /*!< number of files in multi-file snapshot */
  double BoxSize;		    /*!< box-size of simulation in case periodic boundaries were used */
  double OmegaMatter;       /*!< matter density in units of critical density */
  double OmegaLambda;		/*!< cosmological constant parameter */
  double HubbleParam;		/*!< Hubble parameter in units of 100 km/sec/Mpc */
  int flag_stellarage;		/*!< flags whether the file contains formation times of star particles */
  int flag_metals;		    /*!< flags whether the file contains metallicity values for gas and star particles */

  unsigned int npartTotalHighWord[6];   /*!< High word of the total number of particles of each type (needed to combine with npartTotal to allow >2^31 particles of a given type) */
  int flag_entropy_instead_u; /*!< flag here strictly for historical compatibility with unformatted binary files from GADGET-3 era formats, which expect this flag to exist. this does nothing in gizmo */
  int flag_doubleprecision; /*!< flags that snapshot contains double-precision instead of single precision */

  int flag_ic_info;             /*!< flag to inform whether IC files are generated with ordinary Zeldovich approximation,
                                     or whether they ocontains 2nd order lagrangian perturbation theory initial conditions.
                                     For snapshots files, the value informs whether the simulation was evolved from
                                     Zeldoch or 2lpt ICs. Encoding is as follows:
                                        FLAG_ZELDOVICH_ICS     (1)   - IC file based on Zeldovich
                                        FLAG_SECOND_ORDER_ICS  (2)   - Special IC-file containing 2lpt masses
                                        FLAG_EVOLVED_ZELDOVICH (3)   - snapshot evolved from Zeldovich ICs
                                        FLAG_EVOLVED_2LPT      (4)   - snapshot evolved from 2lpt ICs
                                        FLAG_NORMALICS_2LPT    (5)   - standard gadget file format with 2lpt ICs
                                     All other values, including 0 are interpreted as "don't know" for backwards compatability.
                                 */
  float lpt_scalingfactor;      /*!< scaling factor for 2lpt initial conditions */

  char fill[18];		        /*!< fills to 256 Bytes */
  char names[15][2];
}
header;				/*!< holds header for snapshot files */







enum iofields
{ IO_POS,
  IO_VEL,
  IO_ID,
  IO_CHILD_ID,
  IO_GENERATION_ID,
  IO_MASS,
  IO_U,
  IO_RHO,
  IO_NE,
  IO_NH,
  IO_KERNELRADIUS,
  IO_SFR,
  IO_AGE,
  IO_GRAINSIZE,
  IO_DUST_TO_GAS, 
  IO_GRAINTYPE,
  IO_HSMS,
  IO_Z,
  IO_DUSTCHEMZMET,
  IO_DUSTCHEMSPECIESMET,
  IO_ISMDUSTCHEMMOL,
  IO_MACHNUM,
  IO_DUSTCHEMGRAINBINNUMBERS,
  IO_DUSTCHEMGRAINBINMASS,
  IO_SINKMASS,
  IO_SINKMASSALPHA,
  IO_SINK_ANGMOM,
  IO_SINKMDOT,
  IO_SINKDUSTMASSACC,
  IO_R_PROTOSTAR,
  IO_MASS_D_PROTOSTAR,
  IO_ZAMS_MASS,
  IO_STAGE_PROTOSTAR,
  IO_AGE_PROTOSTAR,
  IO_LUM_SINGLESTAR,
  IO_SINKPROGS,
  IO_SINK_DIST,
  IO_ACRB,
  IO_SINKRAD,
  IO_SINK_FORM_MASS,
  IO_POT,
  IO_ACCEL,
  IO_HYDROACCEL,
  IO_HERMITE_POS,
  IO_HERMITE_VEL,
  IO_HII,
  IO_HeI,
  IO_HeII,
  IO_UNSPMASS,
  IO_UNSPJETMASS,
  IO_CRATE,
  IO_HRATE,
  IO_NHRATE,
  IO_HHRATE,
  IO_MCRATE,
  IO_DCRATE,
  IO_PHRATE,
  IO_DTENTR,
  IO_TSTP,
  IO_BFLD,
  IO_AMBIPOLAR,
  IO_OHMIC,
  IO_HALL,
  IO_IMF,
  IO_COSMICRAY_ENERGY,
  IO_COSMICRAY_KAPPA,
  IO_COSMICRAY_ALFVEN,
  IO_COSMICRAY_SLOPES,
  IO_DIVB,
  IO_ABVC,
  IO_AMDC,
  IO_PHI,
  IO_GRADPHI,
  IO_GRADRHO,
  IO_GRADVEL,
  IO_GRADMAG,
  IO_COOLRATE,
  IO_TIDALTENSORPS,
  IO_EOSTEMP,
  IO_EOSABAR,
  IO_EOSYE,
  IO_PRESSURE,
  IO_EOSCS,
  IO_EOS_STRESS_TENSOR,
  IO_CBE_MOMENTS,
  IO_EOSCOMP,
  IO_EOSPHASE,
  IO_PARTVEL,
  IO_RADGAMMA,
  IO_RAD_TEMP,
  IO_RAD_OPACITY,
  IO_DUST_TEMP,
  IO_RAD_ACCEL,
  IO_RAD_FLUX,
#ifdef FREEZE_HYDRO_FULL
  IO_FROZEN_RADMOM_FORCE,
  IO_FROZEN_RADMOM_INJECTION,
#endif
  IO_EDDINGTON_TENSOR,
  IO_VDIV,
  IO_VORT,
  IO_DELAYTIME,
  IO_SOFT,
  IO_AGS_HKERN,
  IO_AGS_RHO,
  IO_AGS_QPT,
  IO_AGS_PSI_RE,
  IO_AGS_PSI_IM,
  IO_AGS_ZETA,
  IO_VSTURB_DISS,
  IO_VSTURB_DRIVE,
  IO_grHI,
  IO_grHII,
  IO_grHM,
  IO_grHeI,
  IO_grHeII,
  IO_grHeIII,
  IO_grH2I,
  IO_grH2II,
  IO_grDI,
  IO_grDII,
  IO_grHDI,
  IO_OSTAR,
  IO_DTOSTAR,
  IO_STAR_EFFECTIVE_SIZE,
  IO_TURB_DYNAMIC_COEFF,
  IO_TURB_DIFF_COEFF,
  IO_DYNERROR,
  IO_DYNERRORDEFAULT,
  IO_CHIMES_ABUNDANCES,
  IO_CHIMES_MU,
  IO_CHIMES_REDUCED,
  IO_CHIMES_NH,
  IO_CHIMES_STAR_SIGMA,
  IO_CHIMES_FLUX_G0,
  IO_CHIMES_FLUX_ION,
  IO_DENS_AROUND_STAR,
  IO_DELAY_TIME_HII,
  IO_MOLECULARFRACTION,
  IO_SGCHEM_TRACABUND,
  IO_SGCHEM_DUSTTEMP,
  IO_SGCHEM_COOLRATES,
  IO_SGCHEM_SGCHEMRATES,
  IO_TREE_RAD_PROJECTION,
  IO_SAMPLE_IMF_MSTAR,
  IO_STOCHASTIC_IMF_MSTAR,
  IO_FORMATION_DENSITY,
  IO_SAMPLED_IMF,
  IO_BIRTH_METALLICITY,
  IO_ELEMENT_ABUNDANCE,
  IO_WIND_MASS_ACCUM,
  IO_WIND_MOMENTUM_ACCUM,
  IO_M_CURRENT_OLD,
  IO_M_DRAWN_IA,
  IO_LAST_WIND_LOG_AGE, /* log10 table age of a star's last wind injection (GALSF_RESOLVEDISM_SNAPSHOT_KEEPS_LAST_WIND_AGE) */
  IO_RESOLVEDISM_DUST,
  IO_RESOLVEDISM_G0,
  IO_RESOLVEDISM_G0_LW,
  IO_RESOLVEDISM_G0_ATTEN,   /* attenuated FUV = G0 x f_dust (M1 vs tree-column comparison) */
  IO_RESOLVEDISM_SHIELDFAC_DUST, /* dust shielding factor f_dust (=1 under M1) */
  IO_CHEM_PHOTORATES,  /* chemistry-side photorates and heating fields (OUTPUT_CHEM_PHOTORATES) */
  IO_RESOLVEDISM_G0_NUV,
  IO_RESOLVEDISM_G0_OPT,
  IO_RESOLVEDISM_CR_ZETA,
  IO_RESOLVEDISM_UV_LUM,
  IO_RESOLVEDISM_LW_LUM,
  IO_RESOLVEDISM_LYMAN_Q,
  IO_RESOLVEDISM_METAL_ORIGIN,
  IO_KETJU_FINAL_VEL,
  IO_KETJU_SPIN,
  IO_KETJU_REMNANT_TYPE,
  IO_POPIII_STAR,
  IO_SHOCKMACHNUM,
  IO_STAR_MODEL,
  IO_KETJU_CHAINID,
#ifdef STELLA_ORIGIN_LABELS_THROUGH_STARS
  IO_STELLA_STAR_BIRTH_METAL_ORIGIN, /* last: no earlier block number moves */
#endif
  IO_LASTENTRY			/* This should be kept - it signals the end of the list */
};


enum siofields
{ SIO_GLEN,
  SIO_GOFF,
  SIO_MTOT,
  SIO_GPOS,
  SIO_DELTA_MSUB,
  SIO_DELTA_RSUB,
  SIO_DELTA_DISPSUB,
  SIO_DELTA_MGASSUB,
  SIO_DELTA_MSTSUB,
  SIO_DELTA_TEMPSUB,
  SIO_DELTA_LXSUB,
  SIO_NCON,
  SIO_MCON,
  SIO_BGPOS,
  SIO_BGMTOP,
  SIO_BGRTOP,
  SIO_NSUB,
  SIO_FSUB,
  SIO_SLEN,
  SIO_SOFF,
  SIO_PFOF,
  SIO_MSUB,
  SIO_SPOS,
  SIO_SVEL,
  SIO_SCM,
  SIO_SPIN,
  SIO_DSUB,
  SIO_VMAX,
  SIO_RVMAX,
  SIO_RHMS,
  SIO_MBID,
  SIO_GRNR,
  SIO_SMST,
  SIO_SLUM,
  SIO_SLATT,
  SIO_SLOBS,
  SIO_HALODUST,
  SIO_SAGE,
  SIO_SZ,
  SIO_SSFR,
  SIO_PPOS,
  SIO_PVEL,
  SIO_PTYP,
  SIO_PMAS,
  SIO_PID,

  SIO_LASTENTRY
};


/* Variables for Tree */
/* Tree Node structure (note, the ALIGN(32) directive will effectively pad the structure size to a multiple of 32 bytes) */
extern ALIGN(32) struct NODE
{
  Vec3<MyFloat> center;		/*!< geometrical center of node */
  MyFloat len;			/*!< sidelength of treenode */

  union
  {
    int suns[8];		/*!< temporary pointers to daughter nodes */
    struct
    {
      Vec3<MyFloat> s;		/*!< center of mass of node */
      MyFloat mass;		/*!< mass of node */
      unsigned int bitflags;	/*!< flags certain node properties */
      int sibling;		/*!< this gives the next node in the walk in case the current node can be used */
      int nextnode;		/*!< this gives the next node in case the current node needs to be opened */
      int father;		/*!< this gives the parent node of each node (or -1 if we have the root node) */
    }
    d;
  }
  u;

    double GravCost;
    integertime Ti_current;
    long N_part;   /*!< number of particles+cells in the tree node */
    MyFloat maxsoft;        /*!< hold the maximum gravitational softening of particle in the node */
#ifdef RT_USE_TREECOL_FOR_NH
  MyFloat treecol_mass[TREECOL_NSPECIES]; /*!< column species masses in the node (TREECOL_GAS, _DUST, _H2, _CO) */
#endif
#ifdef GALSF_RESOLVEDISM_G0_VARIABLE
  MyFloat lum_s[3];             /*!< (6-13.6 eV FUV + LW)-weighted position sum, unnormalized: node flux is evaluated at this luminosity centroid; band luminosities are in stellar_lum[] */
#ifdef TREE_RAY_PI
  MyFloat ion_luminosity;       /*!< total ionizing (>13.6 eV) luminosity in tree node [erg/s]; band split by the global blackbody fractions at deposit */
  MyFloat neutral_h_mass;       /*!< neutral-H mass in tree node (PI-band absorber; (1-x_HII)*X_H*m summed over gas) */
#ifdef TREERAY_PI_HE
  MyFloat hei_mass;             /*!< neutral-He mass in node: Y*m - 4*(x_HeII+x_HeIII)*X_H*m */
  MyFloat heii_mass;            /*!< He+ mass in node: 4*x_HeII*X_H*m */
#endif
#endif
#endif
#ifdef RT_USE_GRAVTREE
  MyFloat stellar_lum[N_RT_FREQ_BINS]; /*!< luminosity in the node*/
#ifdef CHIMES_STELLAR_FLUXES
  double chimes_stellar_lum_G0[CHIMES_LOCAL_UV_NBINS];
  double chimes_stellar_lum_ion[CHIMES_LOCAL_UV_NBINS];
#endif
#endif

#ifdef RT_SEPARATELY_TRACK_LUMPOS
    Vec3<MyFloat> rt_source_lum_s; /*!< luminosity-weighted position of RT sources in the node */
#endif
#ifdef SINK_PHOTONMOMENTUM
    MyFloat sink_lum;		    /*!< luminosity of BHs in the node */
    Vec3<MyFloat> sink_lum_grad;	/*!< gradient vector for gas around sink (for angular dependence) */
#endif
    
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    MyFloat cr_injection;
#endif

#ifdef SINK_CALC_DISTANCES
  MyFloat sink_mass;      /*!< holds the sink mass in the node.  Used for calculating tree based dist to closest sink */
  Vec3<MyFloat> sink_pos;    /*!< holds the mass-weighted position of the the actual sink particles within the node */
#ifdef SINK_NODE_MOTION_TRACKED
    Vec3<MyFloat> sink_vel;    /*!< holds the mass-weighted avg. velocity of sink particles in the node */
#endif
#if defined(SPECIAL_POINT_MOTION)
    Vec3<MyFloat> sink_acc; /*!< holds the mass-weighted avg. acceleration of sink particles in the node */
#endif
#ifdef SINK_NODE_MOTION_TRACKED
  int N_SINK;             /*!< holds the number of sink particles in the node. Used for refinement/search criteria */
#endif
#if defined(SINGLE_STAR_TIMESTEPPING) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
    MyFloat MaxFeedbackVel;
#endif
#endif


#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    SymmetricTensor2<MyFloat> tidal_tensorps_prevstep;
#endif
#ifdef DM_SCALARFIELD_SCREENING
  Vec3<MyFloat> s_dm;
  MyFloat mass_dm;
#endif
}
 *Nodes_base,			/*!< points to the actual memory allocated for the nodes */
 *Nodes;			/*!< this is a pointer used to access the nodes which is shifted such that Nodes[All.MaxPart] gives the first allocated node */


#ifdef SINGLE_STAR_DIRECT_GRAVITY
/* every star in the simulation, replicated on every task, for the exact star-star sum in
   gravity/star_direct_gravity.cc. Rebuilt each time gravity is evaluated; sized O(N_star). */
extern struct star_direct_data
{
    Vec3<MyDouble> Pos;
    Vec3<MyFloat> Vel;
    MyFloat Mass;
    MyFloat Soft;
    unsigned long long Identity; /* star_direct_identity() */
#ifdef KETJU_REGULARIZATION
    MyIDType KetjuChainID; /* same-chain pairs within the region radius do not set dt_2body, as in the tree walk */
#endif
#ifdef STARS_HERMITE_DIRECT_GRAVITY
    MyFloat AGS_zeta; /* source zeta, so the pair force is the tree's (tree_pair_gravity_factors) */
#endif
}
 *StarDirect;
extern int N_StarDirect;
#endif


extern struct extNODE
{
  Vec3<MyDouble> dp;
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    Vec3<MyDouble> rt_source_lum_dp;
    Vec3<MyFloat> rt_source_lum_vs;
#endif
#ifdef DM_SCALARFIELD_SCREENING
  Vec3<MyDouble> dp_dm;
  Vec3<MyFloat> vs_dm;
#endif
#ifdef SINK_NODE_MOTION_TRACKED
  Vec3<MyDouble> sink_dp;   /*!< momentum change of the sinks in this node, applied to sink_vel on the next drift (mirrors dp/dp_dm) */
#endif
  Vec3<MyFloat> vs;
  MyFloat vmax;
  MyFloat hmax;			/*!< maximum gas kernel length in node. Only used for gas particles */
  MyFloat divVmax;
  integertime Ti_lastkicked;
  int Flag;
}
 *Extnodes, *Extnodes_base;



#endif  /* ALLVARS_H  - please do not put anything below this line */
