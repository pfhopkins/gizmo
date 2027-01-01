#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>
#include <cmath>
#include <algorithm>
#include <new>
#include <vector>
#include <set>

#include "../declarations/allvars.h"
#include "../core/proto.h"
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
#include "../core/transport_subcycle.h"
#endif
#include "domain_key_functions.h"
#include "oth_b0_census.h"
#if defined(OTH_P0_SCOREBOARD) && defined(OTH_B0_CENSUS)
#include <limits>
#include "../gravity/gpu_gravity_tree.h"
#endif
#include "../gravity/gpu_topology_build.h"
#include "../gravity/let_data.h"
#include "../gravity/gpu_let_pack.h"
#include "domain_cost_functions.h"
#include "gpu_domain_sort.h"
#include "gpu_domain.h"
#include "../galaxy_sf/single_star_record.h"
#include "../declarations/gpu_rng.h"
#include "../core/wakeup_sidecar.h"
#include "../system/gpu_particles_arena.h"
#include "../mesh/gpu_neighbor_list.h" /* gizmo_mark_kernel_radius_dirty_range */
#include "../gravity/gpu_peano_walk.h"
#include "../mesh/source_reach_map.h"   /* off from here to the next tree build */
#include "../mesh/mode_b_local_walker.h" /* invalidate host-DRAM Mode-B mirror before repartition */
#include "../mesh/ghost_writeback.h"

struct DomainExchangePrefetchInfo
{
    int gpu_survived;
    int gas_start;
    int gas_count;
    int other_start;
    int other_count;
    int device_written;   /* every received row was written by a device kernel: its pages are already in HBM */
    int stop_polled;      /* 1 iff domain_exchange_direct completed its collective status/stop allreduce cleanly */
    int sink_cr_polled;   /* 1 iff domain_exchange_direct folded SINK_CR pending vote into its post-status allreduce */
};

static void domain_exchange_with_prefetch(DomainExchangePrefetchInfo *prefetch_info);


/*! Announce that the local particle array was re-indexed: particles were
 *  exchanged between ranks and the remaining ones compacted, so a given slot
 *  in P[] generally holds a different particle than it did before.
 *
 *  Everything cached against local slot identity or ordering is therefore
 *  invalid: the supply pools keyed on membership/order, the ghost-exchange
 *  local tree, and the GPU spatial index (its tiles and pool reference slots
 *  by number). None of them can detect this on their own -- a redistribution
 *  can leave a rank's particle count unchanged, and it changes no particle's
 *  own properties, so counts and per-particle state both look untouched.
 *
 *  This lives here, at the point where the re-indexing happens, because
 *  callers cannot be relied on to follow every decomposition with the same
 *  bookkeeping: the initial decomposition, the restart path, FOF and SUBFIND
 *  all call it from outside the main loop, and a stale index there produced
 *  neighbour lists that silently omitted real neighbours.
 */
static void domain_particle_layout_changed(const char *reason, int particles_ordered, int skip_full_prefetch = 0)
{
    /* Epochs only: the neighbour indexes' memory was already returned at the entry
     * of the decomposition, so an index built before this point is never reused.
     * particles_ordered: this decomposition also left them in curve order. */
    particle_arena::layout_changed(reason);
    ghost_exchange_supply_identity_changed(reason);
    if(particles_ordered) {gpu_sidx_notify_owned_reordered();} else {gpu_sidx_notify_owned_changed();}
    gpu_leaf_mirror_note_slots_moved();
    if(!skip_full_prefetch) {gpu_particles_arena_prefetch_to_device();}
}


/*! \file domain.c
 *  \brief code for domain decomposition
 *
 *  This file contains the code for the domain decomposition of the
 *  simulation volume.  The domains are constructed from disjoint subsets
 *  of the leaves of a fiducial top-level tree that covers the full
 *  simulation volume. Domain boundaries hence run along tree-node
 *  divisions of a fiducial global BH tree. As a result of this method, the
 *  tree force are in principle strictly independent of the way the domains
 *  are cut. The domain decomposition can be carried out for an arbitrary
 *  number of CPUs. Individual domains are not cubical, but spatially
 *  coherent since the leaves are traversed in a Peano-Hilbert order and
 *  individual domains form segments along this order.  This also ensures
 *  that each domain has a small surface to volume ratio, which minimizes
 *  communication.
 */


/*!
 * This file was originally part of the GADGET3 code developed by
 * Volker Springel. The code has been modified
 * significantly by Phil Hopkins (phopkins@caltech.edu) for GIZMO; these
 * modifications do not change the most basic algorithmic choices in the domain
 * decomposion, but have optimized it in
 * some places, changed relative weighting factors for different levels in the
 * domain decomposition, and similar details. Also how some memory issues are
 * handled has been updated to reflect the newer more general parallelization
 * structures in GIZMO. Changed buffer structures. Many variable name changes,
 * and changes in how cells vs non-cell elements are treated and weighted
 * and assigned to memory. Removed extensive non-functional code not relevant
 * for GIZMO.
 */


/*! toGo[task*NTask + partner] gives the number of particles in task 'task'
 *  that have to go to task 'partner'
 */
static int *toGo, *toGoGas;
static int *toGet, *toGetGas;
static int *list_NumPart;
static int *list_N_gas;
static int *list_MaxPart;      /*!< every rank's particle capacity, gathered when the exchange has to be reworked */
static int *list_MaxPartGas;   /*!< every rank's gas-cell capacity, gathered alongside it */
static int *list_load;
static int *list_loadgas;
static double *list_work;
static double *list_workgas;
extern int old_MaxPart, new_MaxPart;
#define N_DOMAINDECOMP_QUEUES 4

/* The adaptive domain balance weights (All.DomainFacWork/WorkGas/Load) are updated after each
   decomposition from the measured imbalance, following the GADGET-4 approach of dynamically adjusting
   the relative importance of work vs memory balance. They live in All, not here: they are moving
   averages over the decomposition history, and a resume that reset them would split differently. */

static struct local_topnode_data
{
  peanokey Size;		/*!< number of Peano-Hilbert mesh-cells represented by top-level node */
  peanokey StartKey;		/*!< first Peano-Hilbert key in top-level node */
  long long Count;		/*!< counts the number of particles in this top-level node */
  double Cost;
  double GasCost;
  int Daughter;			/*!< index of first daughter cell (out of 8) of top-level node */
  int Leaf;			/*!< if the node is a leaf, this gives its number when all leaves are traversed in Peano-Hilbert order */
  int Parent;
  int PIndex;			/*!< first particle in node */
}
 *topNodes;			/*!< points to the root node of the top-level tree */

static struct peano_hilbert_data
{
  peanokey key;
  int index;
}
 *mp;
static_assert(sizeof(struct peano_hilbert_data) == sizeof(struct gpu_domain_key_slot)
              && offsetof(struct peano_hilbert_data, key) == offsetof(struct gpu_domain_key_slot, key)
              && offsetof(struct peano_hilbert_data, index) == offsetof(struct gpu_domain_key_slot, index),
              "the device key sort writes mp[] directly");

static int domain_insertnode(struct local_topnode_data *treeA, struct local_topnode_data *treeB, int noA, int noB);
static void domain_add_cost(struct local_topnode_data *treeA, int noA, long long count, double cost, double gascost);

/*! Walk the top tree to find the leaf node for a given Peano-Hilbert key, using bitwise operations instead of 128-bit division */
template <typename TopNodeT>
static inline int domain_toptree_leaf_T(peanokey key, const TopNodeT *tNodes)
{
    int no = 0;
    peanokey mask = ((peanokey)7) << (3 * (BITS_PER_DIMENSION - 1));
    int shift = 3 * (BITS_PER_DIMENSION - 1);
    while(tNodes[no].Daughter >= 0)
    {
        no = tNodes[no].Daughter + (int)((key & mask) >> shift);
        mask >>= 3;
        shift -= 3;
    }
    return tNodes[no].Leaf;
}

static inline int domain_toptree_leaf(peanokey key, const struct local_topnode_data *tNodes)
{
    return tNodes ? domain_toptree_leaf_T(key, tNodes) : domain_toptree_leaf_T(key, TopNodes);
}

static float *particle_total_cost;  /*!< per-particle total work, gravity and hydro each normalized to its global total (domain_compute_particle_costs) */
static float *particle_hydro_cost;  /*!< per-gas-cell hydro work weight (domain_compute_particle_costs) */
static float *domainWork;	/*!< a table that gives the total "work" due to the particles stored by each processor */
static float *domainWorkGas;	/*!< a table that gives the total "work" due to the particles stored by each processor */
static int *domainCount;	/*!< a table that gives the total number of particles held by each processor */
static int *domainCountGas;	/*!< a table that gives the total number of gas cells held by each processor */
static int domain_allocated_flag = 0;
/* domain_free_trick parks the outer layout and hands its arrays back untouched later, so the count
 * those arrays were sized with is parked with them and the automatic choice is suspended until they
 * are restored.  Without that, a nested decomposition could leave the run holding pointers of one
 * size and a count of another. */
static int domain_layout_parked = 0;
static int domain_parked_segments_per_rank = 0;
static int DomainMaxPartLocal, DomainMaxGasLocal;	/*!< domain local-particle assignment caps (all-type P, and gas): All.MaxPartAssignable*REDUC_FAC, the all-type one then reduced by predicted ghost headroom (prev-epoch ghost high-water * 1.3), never below half.  Rank-identical, and every consumer depends on that: domain_assign_load_or_work_balanced runs on every rank over globally-reduced inputs and would otherwise build DIFFERENT DomainTask[] maps on different ranks. */
/* What the most recent bound check found short, so the caller that gives up can explain itself.
 * The check reads counts that domain_sumCost has already reduced across all ranks, so these end up
 * holding the same values everywhere -- the agreement comes from those inputs, not from anything the
 * check itself does. */
static long long domain_bound_needed = 0;   /* a candidate's per-rank load: a sum of leaf counts, so it can pass INT_MAX */
static int domain_bound_limit = 0;
static double totgravcost, gravcost, totgascost, gascost;
static int domain_compute_particle_costs(void);
static uint64_t domain_flagged_export_bytes = 0;
static int domain_flagged_bytes_valid = 0;
/* The timebin a particle's recorded work is balanced under: the smallest bin it did that work on, or
   its current bin if that is smaller or it has not been active since the last decomposition. */
static inline int domain_work_bin(signed char min_work_bin, int current_bin)
{
    return domain_work_bin_core((int) min_work_bin, current_bin);
}
/* The three kinds of recorded work, each kept apart wherever it is attributed to a timebin by its own
   key: gravity (interactions walked, MinGravWorkBin), the stellar-feedback prior in gravity units
   (MinExtraWorkBin), and hydro (CellP[].HydroWorkEstimate, MinHydroWorkBin). Only the normalized total
   used for top-tree refinement and total-work balancing combines them (domain_compute_particle_costs). */
static double domain_stellar_prior_scale = 0; /*!< C, set by domain_compute_particle_costs for the decomposition in progress */
/* No work recorded anywhere yet (the decompositions before the first step): domain_compute_particle_costs then sets each
   particle's cost from the a-priori estimate instead (domain_a_priori_cost_multiplier), and the per-timebin attribution
   below uses that estimate in place of the recorded work. */
static int domain_no_work_recorded = 0;
/* A decomposition made by the step loop is made for the step about to run, whose active set is known; under
   DOMAIN_TIMEBINS=1 the recorded work only covers the steps since the previous decomposition (otherwise it is
   an exponentially decayed history), in which a gas cell that has not been active yet carries no hydro weight.
   So such a decomposition also costs its own step: one step's hydro weight for each currently active gas cell,
   in the costs it balances on and nowhere else (intentionally left at 1x physical step alongside the 0.1
   gravity floor so single coarse-bin prepay steps do not spike and restart invariance requires no extra state).
   The step is still recorded in the work history afterwards, as usual. Under DOMAIN_TIMEBINS the weight is
   attributed with the cell's recorded work, to its finest recorded bin or, with no history, its current one. */
static int domain_prepay_armed = 0;
void domain_arm_step_prepay(int on) {domain_prepay_armed = on;}
/* The costing inputs of the decomposition in progress, one record per particle (domain_cost_functions.h), gathered by
   the device from the particle records where they live (gpu_domain_particle_records) so the costing and histogram
   loops below read 32 host-local bytes per particle instead of crossing to device memory several times over.  NULL
   when the device declined: the dp_* accessors then read P[]/CellP[] directly, as they always did.  Valid from
   domain_compute_particle_costs to the export flagging (the flags change P[].Type); dropped there. */
static struct domain_particle_record *g_dprec = NULL;       /* armed view of g_dprec_buf, or NULL */
static struct domain_particle_record *g_dprec_buf = NULL;   /* host storage, kept between decompositions */
static size_t g_dprec_cap = 0;
static void domain_records_drop(void) {g_dprec = NULL;}
static void domain_records_release(void) {free(g_dprec_buf); g_dprec_buf = NULL; g_dprec_cap = 0; g_dprec = NULL;}
static double domain_a_priori_cost_multiplier(int i);
static void domain_records_gather(void);
/* Active GPU-resident light-decomp costing state (OTH-05): when set on a rank,
 * particle_total_cost[] / particle_hydro_cost[] / g_dprec are skipped on the host
 * and domain_init_timebin_costs() / domain_sumCost_ex(1) run directly on device. */
static int    g_domain_gpu_light_cost_active = 0;
static int    g_domain_gpu_light_host_touched = 0;
static int    g_domain_gpu_light_prepay = 0;
static uint64_t g_domain_gpu_light_active_mask = 0ULL;
static double g_domain_gpu_light_inv_grav = 0.0;
static double g_domain_gpu_light_inv_hydro = 0.0;
static double g_domain_gpu_light_subcycle_local = 0.0;
static inline int dp_type(int i) {return g_dprec ? (int) g_dprec[i].type : (int) P[i].Type;}
static inline int dp_timebin(int i) {return g_dprec ? (int) g_dprec[i].timebin : (int) P[i].TimeBin;}
static inline float dp_grav_work(int i) {return g_dprec ? g_dprec[i].grav_work : P[i].GravWork;}
static inline signed char dp_min_grav_bin(int i) {return g_dprec ? g_dprec[i].min_grav_bin : P[i].MinGravWorkBin;}
#if defined(GALSF) && !defined(CHIMES)
static inline float dp_extra_work(int i) {return g_dprec ? g_dprec[i].extra_work : P[i].ExtraWorkEstimate;}
static inline signed char dp_min_extra_bin(int i) {return g_dprec ? g_dprec[i].min_extra_bin : P[i].MinExtraWorkBin;}
#endif
/* gas cells only */
static inline float dp_hydro_work(int i) {return g_dprec ? g_dprec[i].hydro_work : CellP[i].HydroWorkEstimate;}
#if (DOMAIN_TIMEBINS == 1)
static inline signed char dp_min_hydro_bin(int i) {return g_dprec ? g_dprec[i].min_hydro_bin : CellP[i].MinHydroWorkBin;}
#endif
static inline double dp_gas_work_weight(int i) {return g_dprec ? g_dprec[i].gas_weight : domain_gas_work_weight_core(i, P, CellP);}
static inline unsigned char dp_cool_bucket(int i) {return g_dprec ? g_dprec[i].cool_bucket : ((P[i].Type == 0) ? CellP[i].CoolingEvalBucket : (unsigned char) 0xFF);}
#ifdef DOMAIN_COOLING_WORK_BALANCED
static inline double dp_cooling_raw_work(int i) {return (dp_type(i) == 0) ? domain_cooling_raw_work_from_bucket(dp_cool_bucket(i)) : 0.0;}
static inline int dp_cooling_hinted(int i) {return (dp_type(i) == 0) ? domain_cooling_hinted_core(dp_cool_bucket(i)) : 0;}
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
static inline double dp_subcycle_raw_work(int i) {return g_dprec ? fabs((double) g_dprec[i].subcycle_work) : domain_subcycle_raw_work_core(i, P, CellP);}
static inline double dp_subcycle_hifreq_raw_work(int i) {return g_dprec ? ((g_dprec[i].subcycle_work < 0.0f) ? -(double) g_dprec[i].subcycle_work : 0.0) : domain_subcycle_hifreq_raw_work_core(i, P, CellP);}
#endif
#ifdef SUBFIND
/* left out of a SUBFIND group decomposition */
static inline int dp_skip(int i) {return g_dprec ? (int) g_dprec[i].skip : (GrNr >= 0 && P[i].GrNr != GrNr);}
#endif
static inline double domain_gravity_work(int i) {return domain_no_work_recorded ? (double) particle_total_cost[i] : 0.1 + (double) dp_grav_work(i);}
static inline double domain_stellar_work(int i)
{
#if defined(GALSF) && !defined(CHIMES)
    return domain_no_work_recorded ? 0 : domain_stellar_prior_scale * (double) dp_extra_work(i);
#else
    return 0;
#endif
}
#if (DOMAIN_TIMEBINS == 1)
static inline double domain_hydro_bin_work(int i) {return domain_no_work_recorded ? 1.0 : (double) particle_hydro_cost[i];}
#endif
static inline int domain_stellar_work_bin(int i)
{
#if defined(GALSF) && !defined(CHIMES)
    return domain_work_bin(dp_min_extra_bin(i), dp_timebin(i));
#else
    return dp_timebin(i);
#endif
}
static long long totpartcount;
static int UseAllParticles;
static peanokey *PersistentKey = NULL; /*!< host key storage reused by lightweight repartition */
static int PersistentKeySize = 0;     /*!< allocated size of PersistentKey array */
static bool domain_keys_device_only = false;
static bool domain_keys_host_read = false;

static void domain_materialize_keys()
{
    if(!domain_keys_device_only) {return;}
    domain_keys_device_only = false;
    if(gpu_domain_copy_keys(Key, NumPart)) {return;}
    domain_keys_host_read = true;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, NumPart))
#endif
    for(int i = 0; i < NumPart; ++i) {Key[i] = domain_peano_key(i);}
}
static int LightRepartitionCount = 0; /*!< number of consecutive lightweight repartitions since last full decomposition */
static int ConsecutiveNonCand1Light = 0; /*!< consecutive light repartitions where incumbent cand1/prev_kept did not win */
#ifndef MAX_LIGHT_REPARTITIONS
#define MAX_LIGHT_REPARTITIONS 200    /*!< hard ceiling on consecutive lightweight repartitions; quality & fat-leaf guards trigger full decompositions earlier when needed */
#endif
#ifndef MAX_CONSECUTIVE_NON_CAND1_LIGHT
#define MAX_CONSECUTIVE_NON_CAND1_LIGHT 3 /*!< trigger a full decomposition after this many consecutive light calls fail incumbent cand1/prev_kept */
#endif
static void domain_sumCost_impl(int skip_walk_toptree, int reuse_device_hist);
static int domain_targeted_keep_owners_solve(int multipledomains,
                                             const std::vector<double> &seg, int n_quantities,
                                             const std::vector<double> &bound, const std::vector<double> &roundoff,
                                             const std::vector<int> &init_owner,
                                             const std::vector<int> &home_owner, const std::vector<double> &home_bytes,
                                             std::vector<int> &out_owner, int *fail_quantity = NULL,
                                             long long max_pair_evals_cap = 0);
static int domain_candidate_fits_bounds(const std::vector<double> &seg, int n_quantities,
                                        const std::vector<double> &bound, const std::vector<double> &roundoff,
                                        const std::vector<int> &cand_owner);
static int domain_candidate_fits_memory(int multipledomains, const std::vector<double> &seg, int n_quantities,
                                        const std::vector<int> &cand_owner);
/* A lightweight repartition keeps the top tree, so it cannot split a top leaf that carries too much of a balanced quantity.
   It gives way to a full decomposition, which refines the top tree with the work recorded so far, when all of these hold:
   a refinable leaf holds more than LIGHT_REPARTITION_LEAF_SHARE_LIMIT times the fair share 1/NTask; that leaf is what limits
   the assignment (its share is at least LIGHT_REPARTITION_LEAF_LIMITED_FRACTION of the largest share any task was given);
   and it is LIGHT_REPARTITION_LEAF_SHARE_GROWTH times larger than the largest leaf the last full decomposition left, so a
   leaf a full decomposition could not split does not trigger one on every call.  A full decomposition is expensive and
   slows much of the code for a while after it, and moderately concentrated work is normal where the active region is
   compact and moves -- a full decomposition splits that leaf, and the next active region shows up in another -- so the
   limits are set to catch only a leaf far beyond any assignment's reach. */
/* Minimum particle count below which COST-driven top-tree refinement is suppressed. At low
 * counts a node's cost is dominated by one/few particles whose work is NOT divisible by further
 * spatial splitting, so refining only wastes topnodes + downstream per-leaf work (Morton sort,
 * DomainNodeIndex, LET subtree headers, routing band checks) without improving load balance.
 * Count-driven refinement has its own low-count rule below. Internal constant, not a user parameter. */
static const int DOMAIN_COST_REFINE_MIN_COUNT = 16;
/* When the count limit falls below DOMAIN_TINY_COUNT_LIMIT particles per requested leaf (few particles per rank), the
 * count rules (over the limit, or holding most of the parent) chain nodes of a few particles -- a single particle, a
 * tight pair -- down to the finest key level, eight nodes a level, giving more top leaves than particles that every
 * decomposition, tree build and small-step neighbour search then carries; so does the cost rule of the pass after the
 * combine, which has no low-count floor. There, a node holding at most DOMAIN_TINY_MIN_SPLIT_COUNT particles is not
 * split by count, nor by cost after the combine (local cost refinement already needs DOMAIN_COST_REFINE_MIN_COUNT).
 * Applied only when the problem has more than DOMAIN_TINY_COUNT_LIMIT particles per domain segment: leaves then hold
 * about DOMAIN_TINY_MIN_SPLIT_COUNT particles or fewer (up to ~9 where the pass after the combine splits on rounded-down
 * estimates), so there are still more leaves than segments and the root splits. Internal constants, not user parameters. */
static const int DOMAIN_TINY_COUNT_LIMIT = 16;
static const int DOMAIN_TINY_MIN_SPLIT_COUNT = 8;
static long long g_domain_tiny_split_min = 0; /* set per top-tree build; 0 = rule off */
static inline int domain_tiny_rule_allows_split(long long count) {return (g_domain_tiny_split_min == 0) || (count > g_domain_tiny_split_min);}
#ifndef LIGHT_REPARTITION_LEAF_SHARE_LIMIT
/* An indivisible over-weighted top leaf (exceeding 4x fair rank share) serializes
   gravity tree walks, transport sub-steps, and active-bin barriers across all ranks;
   triggering a full top-tree rebuild at 4.0 splits hot galaxy cores promptly while
   LIGHT_REPARTITION_LEAF_LIMITED_FRACTION (0.85) and LIGHT_REPARTITION_LEAF_SHARE_GROWTH (2.0)
   prevent thrashing when a leaf is genuinely indivisible. Overridable at compile time. */
#define LIGHT_REPARTITION_LEAF_SHARE_LIMIT 4.0
#endif
#ifndef LIGHT_REPARTITION_LEAF_LIMITED_FRACTION
#define LIGHT_REPARTITION_LEAF_LIMITED_FRACTION 0.85
#endif
#ifndef LIGHT_REPARTITION_LEAF_SHARE_GROWTH
#define LIGHT_REPARTITION_LEAF_SHARE_GROWTH 2.0
#endif
static double domain_assigned_objective = -1;      /*!< largest share of a balanced quantity any task holds after the last work-balanced assignment, -1 if none */
static double domain_leaf_share_after_full = -1;   /*!< largest share of a balanced quantity in one refinable top leaf, after the last full decomposition */
static double domain_largest_refinable_leaf_share(void);
static void domain_light_free_work_arrays(void);
static int domain_light_keep_owners(int multipledomains, const int *prev_start, const int *prev_end, const int *prev_owner,
                                    const int *prev_leaf_owner, const int *fresh_start, const int *fresh_end);
static int domain_full_keep_owners(int multipledomains, const int *fresh_start, const int *fresh_end);
/* Share of a rank's particle (and gas-cell) capacity a domain assignment may fill, leaving room for what arrives before the next one. */
static const double DOMAIN_MEMORY_SAFETY_FRACTION = 0.9;
/* Device-preferred storage pays a full HBM migration of P/CellP per capacity change, so a growth
 * there takes this proportional headroom over the need (within the HBM budget for particle storage). */
static const double DOMAIN_DEVICE_CAPACITY_HEADROOM = 1.15;
#ifndef MAX_DOMAIN_CALLS_BETWEEN_PEANO_ORDERS
#define MAX_DOMAIN_CALLS_BETWEEN_PEANO_ORDERS 20 /*!< re-establish Peano-Hilbert order at most this far apart. The reorder moves nearly every element of P and CellP and is expensive, especially where those arrays are device-accessible, but particle exchange decays the ordering that the SFC tiles and the tree build rely on, so it cannot be dropped entirely */
#endif
static int DomainCallsSincePeanoOrder = MAX_DOMAIN_CALLS_BETWEEN_PEANO_ORDERS; /*!< domain decompositions, full or lightweight, since the last ordering. Starts at the interval so the first decomposition of a run always orders, including after a restart, which does not take the startup one */

/*! How much particle storage this rank should hold for the coming epoch.
 *
 *  Storage covers three things that are measured, not guessed: the local particles the
 *  decomposition is allowed to assign (world-uniform, so the assignment decisions stay uniform),
 *  the particles that may be created between decompositions, and the imported ghosts, which are
 *  the only strongly rank-dependent term and are taken from what this rank actually imported.
 *  The last term is a cushion for the amount by which the next epoch's worst import may exceed
 *  the one just observed; it scales with the particles per rank, since that is what sets the
 *  scale of the error, and not with how much memory the machine happens to have.
 *
 *  Growing is unconditional: too little storage stops the run, and the reactive growth at the
 *  ghost boundary can only rescue what it sees coming.  Releasing storage is deliberately
 *  reluctant -- it only happens when the saving is worth a migration by both a proportion and an
 *  absolute count, and never before an import has actually been observed, which is what keeps a
 *  fresh start and a restart from immediately discarding capacity they are about to want back. */
static int domain_target_particle_capacity(void)
{
    const double balanced      = (NTask > 0) ? ((double) All.TotNumPart / (double) NTask) : 0.0;
    const double append_margin = (1.0 - REDUC_FAC_FOR_MEMORY_IN_DOMAIN) * (double) All.MaxPartAssignable;
    const double safety        = DOMAIN_CAPACITY_SAFETY_FRACTION * balanced;

    /* What the coming epoch is expected to need, and what to hold if the capacity has to move.
     * The cushion belongs to the second and not the first, so it is headroom rather than an
     * offset: capacity is left alone while the need still fits inside it, and a need that has
     * grown past it is met with room to spare.  Making the capacity track the need exactly would
     * migrate every particle array each time the measured ghost import ticked up by one slot.
     * Demand that was REFUSED rather than met enters as its own floor, not as another term: the
     * splitting that refused it tests against this rank's STORAGE (NumPart + n + 1 >= REDUC * MaxPart),
     * which sits ABOVE the assignment cap whenever a ghost import has grown it, so adding the count
     * to a cap-based total can leave the total below the storage the refusal was measured against --
     * and then nothing grows, while the demand is answered on paper.  Expressed against the same
     * predicate it cannot do that. */
    double need_f = (double) All.MaxPartAssignable + append_margin
                    + (double) ghost_get_epoch_high_water();
    const int unmet_splits = gizmo_get_unmet_split_demand();
    if(unmet_splits > 0)
      {
        const double split_floor = ((double) NumPart + (double) unmet_splits + 1.0)
                                   / REDUC_FAC_FOR_MEMORY_IN_DOMAIN;
        if(split_floor > need_f) {need_f = split_floor;}
      }
    double target_f = need_f + safety;
    const size_t slot_bytes = sizeof(struct particle_data) + (All.MaxPartGas > 0 ? sizeof(struct gas_cell_data) : 0);
    const double device_slots = (double) gizmo_particle_storage_headroom_bytes() / (double) slot_bytes;
    target_f = std::max(target_f, std::min(DOMAIN_DEVICE_CAPACITY_HEADROOM * need_f, device_slots));

    int need   = (int) need_f;
    int target = (target_f >= (double) All.MaxPartExpandable) ? All.MaxPartExpandable : (int) target_f;
    if(target < All.MaxPartAssignable) {target = All.MaxPartAssignable;}   /* invariant I5 */
    if(need   > target)                {need   = target;}                  /* at the run's ceiling */
    /* Never ask for less storage than the particles already present.  Creation between
     * decompositions is bounded by the storage capacity rather than by the assignment cap, so a
     * burst of splits can leave more particles here than the cap alone would suggest. */
    if(target < NumPart)               {target = NumPart;}

    if(All.MaxPart < need) {return target;}

    /* Release only a worthwhile amount, and only once an import has actually been measured -- which
     * is also what stops a fresh start, or a restart holding a capacity the run already grew into,
     * from discarding storage it is about to want back. */
    if(ghost_get_epoch_high_water() <= 0) {return All.MaxPart;}
    const int slack = All.MaxPart - target;
    if(slack < (int) (DOMAIN_CAPACITY_SHRINK_FRACTION * (double) All.MaxPart)) {return All.MaxPart;}
    if(slack < (int) (DOMAIN_CAPACITY_SHRINK_MIN_FRAC * balanced))            {return All.MaxPart;}
    return target;
}

int domain_initial_particle_capacity(void)
{
    return domain_target_particle_capacity();
}

/*! Compute the domain local-particle assignment caps into DomainMaxPartLocal /
 *  DomainMaxGasLocal, both MaxPartAssignable*REDUC_FAC.  report is retained for the
 *  caller's benefit and prints nothing now that the caps are a plain fraction of the
 *  assignment ceiling.  Single source of truth for both callers.
 *
 *  These caps do NOT reserve room for imported ghosts.  They once did, subtracting the
 *  previous exchange's ghost count from the assignment ceiling, because ghosts and local
 *  particles were drawn from a single capacity and anything given away to one was taken
 *  from the other.  They are separate quantities now -- MaxPartAssignable bounds what the
 *  decomposition may assign, All.MaxPart is this rank's storage and covers the ghosts on
 *  top of it -- so subtracting the ghost count here charged for the same slots twice.  At
 *  a large import that double charge exceeded the whole assignment ceiling and drove the
 *  cap to its floor, and no decomposition could satisfy it: the ceiling had to be set
 *  several times larger than the run needed simply to survive its own reservation.
 *
 *  EVERY term here comes from All.MaxPartAssignable, never from this rank's All.MaxPart:
 *  the caps decide how work is DISTRIBUTED, and both callers feed them to comparisons whose
 *  outcome selects a collective path (domain_check_memory_bound gates a collective re-split
 *  on an already-reduced load, so the cap is the only term that could differ between ranks).
 *  Deriving any one of them from per-rank storage would let ranks disagree there.  The gas
 *  cap keys on whether gas STORAGE exists, not on All.TotN_gas, which falls as gas turns
 *  into stars; the two capacities are one quantity (see gizmo_set_gas_capacity_from_maxpart),
 *  so the gas cap is the same number whenever any gas exists. */
static void domain_compute_local_caps(int report)
{
    (void) report;
    DomainMaxGasLocal  = (All.MaxPartGas > 0) ? (int) (All.MaxPartAssignable * REDUC_FAC_FOR_MEMORY_IN_DOMAIN) : 0;
    DomainMaxPartLocal = (int) (All.MaxPartAssignable * REDUC_FAC_FOR_MEMORY_IN_DOMAIN);
}

/*! Number of tree nodes to allocate for the local gravity tree. The tree holds only the
 *  particles resident on this rank, so it is sized from the domain's local-particle
 *  assignment cap rather than All.MaxPart, which additionally covers imported ghosts.
 *  All.TreeAllocFactor (default 0.45, set in init.cc) is calibrated against a cap that carries the
 *  PartAllocFactor cushion, while a tree over N particles needs up to ~0.7*N nodes to be
 *  on the safe side, so the cushion is restored here as a 0.7/0.45 = 1.56 factor on the
 *  cap; the result is clamped to the assignment cap the storage was originally sized from,
 *  so this never allocates more than before. Undersizing is not an error (the TreeAllocFactor ratchet
 *  in force_treebuild recovers) but the ratchet is global and permanent, so the margin is
 *  set to avoid it rather than to squeeze the last few percent.
 *  Both inputs are rank-independent -- DomainMaxPartLocal and the clamp derive from
 *  All.MaxPartAssignable, and the ratchet moves All.TreeAllocFactor off a collective in
 *  force_treebuild -- so MaxNodes stays rank-uniform.  Clamping against this rank's own
 *  All.MaxPart instead would break that on its own, since storage may grow on one rank alone. */
static int domain_tree_maxnodes(void)
{
    double sizing_cap = (0.7 / TREE_ALLOC_FACTOR_START) * (double) DomainMaxPartLocal;   /* calibrated against the tree factor a run starts from */
    if(sizing_cap > (double) All.MaxPartAssignable) {sizing_cap = (double) All.MaxPartAssignable;}
    return (int) (All.TreeAllocFactor * sizing_cap) + NTopnodes;
}

#if (DOMAIN_TIMEBINS == 1)
/* Per-timebin cost tracking for Gadget-4-style domain decomposition.
   Instead of a single composite cost, we track gravity and hydro costs separately
   for each occupied timebin, then balance all timebins simultaneously during
   domain assignment. */
static int NumTimeBinsToBeBalanced;
static int ListOfTimeBinsToBeBalanced[TIMEBINS];
static double GravCostPerListedTimeBin[TIMEBINS];
static double GravCostNormFactors[TIMEBINS];
static double HydroCostPerListedTimeBin[TIMEBINS];
static double HydroCostNormFactors[TIMEBINS];
static double NormFactorLoad, NormFactorLoadGas;
static float *domainBinGravCost = NULL;  /* [NumTimeBinsToBeBalanced * NTopleaves] per-timebin gravity cost per leaf */
static float *domainBinHydroCost = NULL; /* [NumTimeBinsToBeBalanced * NTopleaves] per-timebin hydro cost per leaf */
static float *g_bin_cost_buf = NULL;     /* persistent contiguous backing for [domainBinGravCost | domainBinHydroCost] */
static size_t g_bin_cost_cap = 0;

/* Map each raw timebin b in [0, TIMEBINS) to the largest listed index k in [0, NumTimeBinsToBeBalanced)
 * such that ListOfTimeBinsToBeBalanced[k] >= b (or -1 if none). Because ListOfTimeBinsToBeBalanced[] is
 * strictly descending, a particle with work bin b contributes to every listed bin in [0, last_k[b]]. */
static inline void domain_build_timebin_last_k(int last_k[TIMEBINS])
{
    const int ntb = NumTimeBinsToBeBalanced;
    for(int b = 0; b < TIMEBINS; b++)
    {
        int lk = -1;
        for(int k = 0; k < ntb; k++)
        {
            if(ListOfTimeBinsToBeBalanced[k] >= b) {lk = k;}
        }
        last_k[b] = lk;
    }
}

static inline int domain_timebin_last_k_lookup(const int last_k[TIMEBINS], int b, int ntb)
{
    if(b >= 0 && b < TIMEBINS) {return last_k[b];}
    return (b < 0) ? (ntb - 1) : -1;
}

/*! Determine which timebins need to be individually balanced and compute their
 *  normalization factors. Follows Gadget-4's domain_init_sum_cost() and
 *  domain_find_total_cost(). */
void domain_init_timebin_costs(void)
{
    /* Determine which timebins to balance: all occupied timebins from
       HighestOccupiedTimeBin down to the lowest with particles */
    NumTimeBinsToBeBalanced = 0;
    long long tot_count[TIMEBINS], tot_count_gas[TIMEBINS];
    sumup_large_ints(TIMEBINS, TimeBinCount, tot_count);
    sumup_large_ints(TIMEBINS, TimeBinCountGas, tot_count_gas);

    /* Always include the highest occupied timebin: the work recorded on its steps is as real as the
       work on the steps of the bin that happens to be active at this decomposition */
    ListOfTimeBinsToBeBalanced[0] = All.HighestOccupiedTimeBin;
    NumTimeBinsToBeBalanced = 1;

    /* Add all lower timebins that have particles */
    for(int i = All.HighestOccupiedTimeBin - 1; i >= 0; i--)
    {
        if(tot_count[i] > 0 || tot_count_gas[i] > 0)
        {
            ListOfTimeBinsToBeBalanced[NumTimeBinsToBeBalanced] = i;
            NumTimeBinsToBeBalanced++;
        }
    }

    /* Compute global per-timebin cost totals and normalization factors.
       A particle on timebin b contributes to all listed timebins with bin >= b.
       Per-thread partials are merged in ascending thread ID order so the float
       normalization is deterministic for a given thread count. */
    const int ntb = NumTimeBinsToBeBalanced;
    for(int n = 0; n < ntb; n++)
    {
        GravCostPerListedTimeBin[n] = 0;
        HydroCostPerListedTimeBin[n] = 0;
    }

    int tb_nth = 1;
#ifdef _OPENMP
    if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, NumPart))
        {tb_nth = omp_get_max_threads();}
#endif
    const size_t tb_stride = (size_t) TIMEBINS;
    double *thr_grav = NULL;
    double *thr_hydro = NULL;

    int tb_n_actual = 1;
    int last_k_for_bin[TIMEBINS];
    domain_build_timebin_last_k(last_k_for_bin);
    int gpu_tb_done = 0;
    if(g_domain_gpu_light_cost_active && !domain_no_work_recorded)
    {
#ifdef SUBFIND
        const int tb_grnr = GrNr;
#else
        const int tb_grnr = -1;
#endif
        gpu_tb_done = gpu_domain_timebin_totals(NumPart, g_domain_gpu_light_prepay, tb_grnr,
                                                g_domain_gpu_light_active_mask,
                                                domain_stellar_prior_scale, ntb, last_k_for_bin,
                                                GravCostPerListedTimeBin, HydroCostPerListedTimeBin);
    }
    if(!gpu_tb_done)
    {
    const int use_direct_hydro = (g_domain_gpu_light_cost_active && !particle_hydro_cost);
    if(use_direct_hydro) {g_domain_gpu_light_host_touched = 1;}
    if(tb_nth > 1)
    {
        thr_grav = (double *) calloc((size_t) tb_nth * tb_stride, sizeof(double));
        thr_hydro = (double *) calloc((size_t) tb_nth * tb_stride, sizeof(double));
        if(thr_grav == NULL || thr_hydro == NULL)
        {
            free(thr_grav); free(thr_hydro);
            thr_grav = NULL; thr_hydro = NULL;
            tb_nth = 1;
        }
    }
#ifdef _OPENMP
    #pragma omp parallel num_threads(tb_nth) if(tb_nth > 1)
#endif
    {
#ifdef _OPENMP
        const int tid = (tb_nth > 1) ? omp_get_thread_num() : 0;
        #pragma omp single
        {tb_n_actual = (tb_nth > 1) ? omp_get_num_threads() : 1;}
#else
        const int tid = 0;
#endif
        double *my_grav  = (tb_nth > 1) ? (thr_grav  + (size_t) tid * tb_stride) : GravCostPerListedTimeBin;
        double *my_hydro = (tb_nth > 1) ? (thr_hydro + (size_t) tid * tb_stride) : HydroCostPerListedTimeBin;

#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for(int i = 0; i < NumPart; i++)
        {
#ifdef SUBFIND
            if(dp_skip(i)) {continue;}   /* the same particles domain_compute_particle_costs costed */
#endif
            const double grav_work = domain_gravity_work(i), stellar_work = domain_stellar_work(i);
            const int grav_bin = domain_work_bin(dp_min_grav_bin(i), dp_timebin(i));
            const int lg = domain_timebin_last_k_lookup(last_k_for_bin, grav_bin, ntb);
            if(lg >= 0) {my_grav[lg] += grav_work;}
            if(stellar_work > 0)
            {
                const int stellar_bin = domain_stellar_work_bin(i);
                const int ls = domain_timebin_last_k_lookup(last_k_for_bin, stellar_bin, ntb);
                if(ls >= 0) {my_grav[ls] += stellar_work;}
            }
            if(dp_type(i) == 0)
            {
                const int hydro_bin = domain_work_bin(dp_min_hydro_bin(i), dp_timebin(i));
                const int lh = domain_timebin_last_k_lookup(last_k_for_bin, hydro_bin, ntb);
                if(lh >= 0)
                {
                    double hw_bin = 0.0;
                    if(use_direct_hydro)
                    {
                        hw_bin = (double) CellP[i].HydroWorkEstimate;
                        if(g_domain_gpu_light_prepay && TimeBinActive[P[i].TimeBin])
                        {
                            hw_bin += domain_gas_work_weight_core(i, P, CellP);
                        }
                    }
                    else
                    {
                        hw_bin = domain_hydro_bin_work(i);
                    }
                    my_hydro[lh] += hw_bin;
                }
            }
        }
    }
    if(tb_nth > 1)
    {
        for(int tid = 0; tid < tb_n_actual; tid++)
        {
            const double *tg = thr_grav  + (size_t) tid * tb_stride;
            const double *th = thr_hydro + (size_t) tid * tb_stride;
            for(int n = 0; n < ntb; n++)
            {
                GravCostPerListedTimeBin[n] += tg[n];
                HydroCostPerListedTimeBin[n] += th[n];
            }
        }
    }
    }
    free(thr_grav);
    free(thr_hydro);
    /* Suffix sum from finest listed bin (ntb-1) up to coarsest (0): each particle's work
     * written at last_k[bin] propagates to every coarser listed bin k <= last_k[bin]. */
    for(int n = ntb - 2; n >= 0; n--)
    {
        GravCostPerListedTimeBin[n]  += GravCostPerListedTimeBin[n + 1];
        HydroCostPerListedTimeBin[n] += HydroCostPerListedTimeBin[n + 1];
    }

    double tb_pack[2 * TIMEBINS];
    for(int n = 0; n < ntb; n++)
    {
        tb_pack[n] = GravCostPerListedTimeBin[n];
        tb_pack[ntb + n] = HydroCostPerListedTimeBin[n];
    }
    MPI_Allreduce(MPI_IN_PLACE, tb_pack, 2 * ntb, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    for(int n = 0; n < ntb; n++)
    {
        GravCostPerListedTimeBin[n] = tb_pack[n];
        HydroCostPerListedTimeBin[n] = tb_pack[ntb + n];
    }

    /* Normalization: each timebin's total cost normalizes to ~1, so all timebins
       contribute equally to the composite cost used for tree splitting */
    for(int n = 0; n < NumTimeBinsToBeBalanced; n++)
    {
        GravCostNormFactors[n] = (GravCostPerListedTimeBin[n] > 0) ? 1.0 / GravCostPerListedTimeBin[n] : 0.0;
        HydroCostNormFactors[n] = (HydroCostPerListedTimeBin[n] > 0) ? 1.0 / HydroCostPerListedTimeBin[n] : 0.0;
    }

    /* Load normalization */
    NormFactorLoad = (totpartcount > 0) ? 1.0 / (double)totpartcount : 0.0;
    long long totgas = 0; for(int i = 0; i < 6; i++) {if(i == 0) totgas = Ntype[0];}
    NormFactorLoadGas = (totgas > 0) ? 1.0 / (double)totgas : 0.0;

    if(ThisTask == 0)
    {
        printf("DOMAIN_TIMEBINS: balancing %d timebins:", NumTimeBinsToBeBalanced);
        for(int n = 0; n < NumTimeBinsToBeBalanced; n++)
            printf(" [bin=%d grav=%.3g hydro=%.3g]", ListOfTimeBinsToBeBalanced[n],
                   GravCostPerListedTimeBin[n], HydroCostPerListedTimeBin[n]);
        printf("\n");
    }
}
#endif /* DOMAIN_TIMEBINS == 1 */

/* Select the coarsest populated timebin (>= 1% of total count, fallback largest non-empty)
 * as a scale-invariant frequency reference bin, storing counts into global_counts_out. */
static int domain_select_ref_bin_from_global(const long long tot_count[TIMEBINS], long long global_counts_out[TIMEBINS])
{
    long long tot = 0;
    for(int b = 0; b < TIMEBINS; b++) {
        global_counts_out[b] = tot_count[b];
        tot += tot_count[b];
    }
    if(tot <= 0) {return -1;}
    int ref_bin = -1;
    int max_nonempty = -1;
    for(int b = 0; b < TIMEBINS; b++)
    {
        if(tot_count[b] > 0)
        {
            max_nonempty = b;
            if(tot_count[b] * 100LL >= tot) {ref_bin = b;}
        }
    }
    return (ref_bin >= 0) ? ref_bin : max_nonempty;
}

#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) || defined(DOMAIN_COOLING_WORK_BALANCED)
static int GasWorkRefBin = -1;
static long long GasTimeBinCountGlobal[TIMEBINS];

static int domain_select_gas_ref_bin_from_global(const long long tot_count_gas[TIMEBINS])
{
    return domain_select_ref_bin_from_global(tot_count_gas, GasTimeBinCountGlobal);
}

static int domain_select_gas_ref_bin(void)
{
    long long tot_count_gas[TIMEBINS];
    sumup_large_ints(TIMEBINS, TimeBinCountGas, tot_count_gas);
    return domain_select_gas_ref_bin_from_global(tot_count_gas);
}
#endif

#if !(DOMAIN_TIMEBINS == 1)
static constexpr double GAS_BAND_ENTER_RAW_SHARE = 0.08;
static constexpr double GAS_BAND_ENTER_WTD_SHARE = 0.06;
static constexpr double GAS_BAND_STAY_RAW_SHARE  = 0.04;
static constexpr double GAS_BAND_STAY_WTD_SHARE  = 0.03;
static constexpr long long GAS_BAND_MIN_FINE_CELLS_PER_RANK = 64LL;

/* Shared hysteresis-gated cumulative timebin band selector for multi-band work quantities
 * (subcycle, cooling, and DOMAIN_TIMEBINS!=1 gravity). Uses bin_count_global[] for the fine-bin
 * granularity guard so small-N fine bins (e.g. a handful of BH/star particles) never create
 * indivisible top-leaf floors or cand1 thrash. */
static void domain_select_cumulative_bands(const double glob_raw[TIMEBINS], int ref_bin,
                                           const long long bin_count_global[TIMEBINS],
                                           int max_bands, bool raw_single_band,
                                           uint64_t *prev_mask, double *tot_wtd_out,
                                           double *norm_wtd_out, int *num_bands_out,
                                           int *band_max_bin, double *band_norm_factor,
                                           signed char *band_for_bin,
                                           bool use_freq_scale = true,
                                           double max_subthresh_cum_frac = 1.0)
{
    double tot_raw = 0.0, tot_wtd = 0.0;
    double wtd[TIMEBINS];
    for(int b = 0; b < TIMEBINS; b++)
    {
        tot_raw += glob_raw[b];
        wtd[b] = (glob_raw[b] > 0.0)
            ? (use_freq_scale ? (glob_raw[b] * domain_gas_freq_scale(b, ref_bin)) : glob_raw[b])
            : 0.0;
        tot_wtd += wtd[b];
    }
    *tot_wtd_out = tot_wtd;
    *norm_wtd_out = (tot_wtd > 0.0) ? (1.0 / tot_wtd) : 0.0;

    if(tot_raw <= 0.0 || tot_wtd <= 0.0)
    {
        *num_bands_out = 1;
        for(int b = 0; b < max_bands; b++)
        {
            band_max_bin[b] = TIMEBINS - 1;
            band_norm_factor[b] = 0.0;
        }
        for(int b = 0; b < TIMEBINS; b++) {band_for_bin[b] = 0;}
        *prev_mask = 0ULL;
        return;
    }

    int cands[TIMEBINS];
    double cand_share[TIMEBINS];
    int m = 0;
    const long long min_fine_cells = GAS_BAND_MIN_FINE_CELLS_PER_RANK * (long long)(NTask > 0 ? NTask : 1);
    double cum_raw_seen = 0.0;
    double cum_subthresh_raw = 0.0;
    for(int b = 0; b < TIMEBINS; b++)
    {
        if(glob_raw[b] <= 0.0) {continue;}
        cum_raw_seen += glob_raw[b];
        /* Granularity guard on both enter and stay: fine bins (< ref_bin) with too few
         * particles per rank create indivisible top-leaf floors and thrash cand1. */
        if(ref_bin >= 0 && b < ref_bin && bin_count_global != NULL && bin_count_global[b] < min_fine_cells)
        {
            cum_subthresh_raw += glob_raw[b];
            continue;
        }
        const bool was_active = (b < 64) && (((*prev_mask >> b) & 1ULL) != 0ULL);
        /* Reject cumulative fine-bin cuts whose work is still dominated by un-splittable
         * sub-threshold ultra-fine bins (e.g. a small cluster of sinks/dense-core particles
         * accumulating GravWork across hundreds of fine substeps inside 1-2 top leaves),
         * with a +5% stay hysteresis margin to prevent boundary flicker near the threshold. */
        const double subthresh_lim = was_active ? DMIN(1.0, max_subthresh_cum_frac + 0.05) : max_subthresh_cum_frac;
        if(ref_bin >= 0 && b < ref_bin && max_subthresh_cum_frac < 1.0
           && cum_subthresh_raw > subthresh_lim * cum_raw_seen)
        {
            continue;
        }
        const double r_sh = glob_raw[b] / tot_raw;
        const double w_sh = wtd[b] / tot_wtd;
        const bool keep = was_active
            ? (r_sh >= GAS_BAND_STAY_RAW_SHARE || w_sh >= GAS_BAND_STAY_WTD_SHARE)
            : (r_sh >= GAS_BAND_ENTER_RAW_SHARE || w_sh >= GAS_BAND_ENTER_WTD_SHARE);
        if(keep)
        {
            cands[m] = b;
            cand_share[m] = r_sh + w_sh;
            m++;
        }
    }
    while(m > max_bands)
    {
        int best_j = 0;
        double best_sum = cand_share[0] + cand_share[1];
        for(int j = 1; j < m - 1; j++)
        {
            const double s = cand_share[j] + cand_share[j + 1];
            if(s < best_sum) {best_sum = s; best_j = j;}
        }
        cand_share[best_j + 1] += cand_share[best_j];
        for(int j = best_j; j < m - 1; j++)
        {
            cands[j] = cands[j + 1];
            cand_share[j] = cand_share[j + 1];
        }
        m--;
    }
    uint64_t new_mask = 0ULL;
    for(int j = 0; j < m; j++) {if(cands[j] >= 0 && cands[j] < 64) {new_mask |= (1ULL << cands[j]);}}
    *prev_mask = new_mask;

    if(m <= 1)
    {
        *num_bands_out = 1;
        band_max_bin[0] = TIMEBINS - 1;
        band_norm_factor[0] = raw_single_band ? (1.0 / tot_raw) : (*norm_wtd_out);
        for(int b = 0; b < TIMEBINS; b++) {band_for_bin[b] = 0;}
    }
    else
    {
        *num_bands_out = m;
        for(int j = 0; j < m - 1; j++) {band_max_bin[j] = cands[j];}
        band_max_bin[m - 1] = TIMEBINS - 1;
        for(int tb = 0; tb < TIMEBINS; tb++)
        {
            int sb = m - 1;
            for(int j = 0; j < m; j++) {if(tb <= band_max_bin[j]) {sb = j; break;}}
            band_for_bin[tb] = (signed char) sb;
        }
        double cum_raw = 0.0;
        int cur_tb = 0;
        for(int j = 0; j < m; j++)
        {
            while(cur_tb <= band_max_bin[j] && cur_tb < TIMEBINS)
            {
                cum_raw += glob_raw[cur_tb];
                cur_tb++;
            }
            band_norm_factor[j] = (cum_raw > 0.0) ? (1.0 / cum_raw) : 0.0;
        }
    }
}
#endif

#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
static double SubcycleWorkTotal = 0.0;
static double SubcycleWorkNormFactor = 0.0;
static float *domainWorkSubcycle = NULL; /* [g_subcycle_bands_filled * NTopleaves] per-leaf normalized s>0 subcycle work */
static float *g_subcycle_cost_buf = NULL;
static size_t g_subcycle_cost_cap = 0;
static int    SubcycleWorkRefBin = -1;
static int    NumSubcycleBands = 1;
static int    g_subcycle_bands_filled = 1;
#if !(DOMAIN_TIMEBINS == 1)
static int         NumSubcycleTotalBands = 1;
static int         NumSubcycleHiBands = 0;
static int         g_subcycle_total_bands_filled = 1;
static int         SubcycleBandMaxBin[DOMAIN_MAX_SUBCYCLE_BANDS];
static double      SubcycleBandNormFactor[DOMAIN_MAX_SUBCYCLE_BANDS];
static signed char SubcycleBandForBin[TIMEBINS];
static signed char SubcycleHiBandForBin[TIMEBINS];
static uint64_t    g_prev_sub_band_mask = 0ULL;
static int         g_prev_sub_hi_active = 0;
static uint64_t    g_prev_sub_hi_band_mask = 0ULL;
static double      g_domain_gpu_light_sub_raw_by_bin[TIMEBINS];
static double      g_domain_gpu_light_sub_hi_raw_by_bin[TIMEBINS];
#endif

/* Single eligibility predicate for s>0 transport subcycle work across total, top-tree refinement, and leaf sums. */
static inline double domain_subcycle_work(int i)
{
    if(dp_type(i) != 0) {return 0.0;}
    const double w = dp_subcycle_raw_work(i);
    if(w <= 0.0) {return 0.0;}
    return w * domain_subcycle_freq_scale((int) dp_timebin(i), SubcycleWorkRefBin);
}

static void domain_init_subcycle_work_total(const double *pre_glob_pack = NULL)
{
#if !(DOMAIN_TIMEBINS == 1)
    double glob_pack[2 * TIMEBINS];
    if(pre_glob_pack)
    {
        memcpy(glob_pack, pre_glob_pack, sizeof(glob_pack));
    }
    else
    {
    double local_pack[2 * TIMEBINS];
    for(int b = 0; b < 2 * TIMEBINS; b++) {local_pack[b] = 0.0;}
    double *local_raw    = local_pack;
    double *local_hi_raw = local_pack + TIMEBINS;
    if(g_domain_gpu_light_cost_active)
    {
        for(int b = 0; b < TIMEBINS; b++)
        {
            local_raw[b]    = g_domain_gpu_light_sub_raw_by_bin[b];
            local_hi_raw[b] = g_domain_gpu_light_sub_hi_raw_by_bin[b];
        }
    }
    else
    {
#ifdef _OPENMP
        const int nth = omp_get_max_threads();
        if(nth > 1 && gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, NumPart))
        {
            std::vector<double> thr_raw((size_t) nth * 2 * (size_t) TIMEBINS, 0.0);
            #pragma omp parallel num_threads(nth)
            {
                const int tid = omp_get_thread_num();
                double *my_raw    = thr_raw.data() + (size_t) tid * 2 * (size_t) TIMEBINS;
                double *my_hi_raw = my_raw + TIMEBINS;
                #pragma omp for schedule(static)
                for(int i = 0; i < NumPart; i++)
                {
#ifdef SUBFIND
                    if(dp_skip(i)) {continue;}
#endif
                    if(dp_type(i) != 0) {continue;}
                    const int tb = (int) dp_timebin(i);
                    if(tb < 0 || tb >= TIMEBINS) {continue;}
                    const double w = dp_subcycle_raw_work(i);
                    if(w > 0.0)
                    {
                        my_raw[tb] += w;
                        const double whi = dp_subcycle_hifreq_raw_work(i);
                        if(whi > 0.0) {my_hi_raw[tb] += whi;}
                    }
                }
            }
            for(int t = 0; t < nth; t++)
            {
                const double *my_raw    = thr_raw.data() + (size_t) t * 2 * (size_t) TIMEBINS;
                const double *my_hi_raw = my_raw + TIMEBINS;
                for(int b = 0; b < TIMEBINS; b++)
                {
                    local_raw[b]    += my_raw[b];
                    local_hi_raw[b] += my_hi_raw[b];
                }
            }
        }
        else
#endif
        {
            for(int i = 0; i < NumPart; i++)
            {
#ifdef SUBFIND
                if(dp_skip(i)) {continue;}
#endif
                if(dp_type(i) != 0) {continue;}
                const int tb = (int) dp_timebin(i);
                if(tb < 0 || tb >= TIMEBINS) {continue;}
                const double w = dp_subcycle_raw_work(i);
                if(w > 0.0)
                {
                    local_raw[tb] += w;
                    const double whi = dp_subcycle_hifreq_raw_work(i);
                    if(whi > 0.0) {local_hi_raw[tb] += whi;}
                }
            }
        }
    }
    MPI_Allreduce(local_pack, glob_pack, 2 * TIMEBINS, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    }
    const double *glob_raw    = glob_pack;
    const double *glob_hi_raw = glob_pack + TIMEBINS;
    double tot_raw_sum = 0.0, hi_raw_sum = 0.0;
    for(int b = 0; b < TIMEBINS; b++)
    {
        tot_raw_sum += glob_raw[b];
        hi_raw_sum  += glob_hi_raw[b];
    }
#ifdef SUBFIND
    const bool persist_hyst = (GrNr < 0);
#else
    const bool persist_hyst = true;
#endif
    /* Stride-tier hysteresis: enter when high-frequency (stride == 1) cells represent [10%, 90%]
     * of total s>0 subcycle work, stay active over [5%, 95%] to prevent boundary thrash. */
    const bool was_hi_active = persist_hyst && (g_prev_sub_hi_active != 0);
    const bool hi_active = (TRANSPORT_SUBCYCLE >= 4) && (tot_raw_sum > 0.0) &&
        (was_hi_active ? (hi_raw_sum >= 0.05 * tot_raw_sum && hi_raw_sum <= 0.95 * tot_raw_sum)
                       : (hi_raw_sum >= 0.10 * tot_raw_sum && hi_raw_sum <= 0.90 * tot_raw_sum));

    uint64_t sub_mask = persist_hyst ? g_prev_sub_band_mask : 0ULL;
    domain_select_cumulative_bands(glob_raw, SubcycleWorkRefBin, GasTimeBinCountGlobal, DOMAIN_MAX_SUBCYCLE_TOTAL_BANDS,
                                   /*raw_single_band=*/hi_active, &sub_mask,
                                   &SubcycleWorkTotal, &SubcycleWorkNormFactor, &NumSubcycleTotalBands,
                                   SubcycleBandMaxBin, SubcycleBandNormFactor, SubcycleBandForBin);
    if(persist_hyst) {g_prev_sub_band_mask = sub_mask;}

    if(hi_active && SubcycleWorkTotal > 0.0 && SubcycleWorkNormFactor > 0.0)
    {
        uint64_t hi_mask = persist_hyst ? g_prev_sub_hi_band_mask : 0ULL;
        double hi_wtd_tot = 0.0, hi_wtd_norm = 0.0;
        domain_select_cumulative_bands(glob_hi_raw, SubcycleWorkRefBin, GasTimeBinCountGlobal, DOMAIN_MAX_SUBCYCLE_HIFREQ_BANDS,
                                       /*raw_single_band=*/true, &hi_mask,
                                       &hi_wtd_tot, &hi_wtd_norm, &NumSubcycleHiBands,
                                       SubcycleBandMaxBin + NumSubcycleTotalBands,
                                       SubcycleBandNormFactor + NumSubcycleTotalBands,
                                       SubcycleHiBandForBin);
        if(hi_wtd_tot > 0.0 && NumSubcycleHiBands > 0)
        {
            if(persist_hyst) {g_prev_sub_hi_active = 1; g_prev_sub_hi_band_mask = hi_mask;}
        }
        else
        {
            NumSubcycleHiBands = 0;
            for(int b = 0; b < TIMEBINS; b++) {SubcycleHiBandForBin[b] = -1;}
            if(NumSubcycleTotalBands == 1) {SubcycleBandNormFactor[0] = SubcycleWorkNormFactor;}
            if(persist_hyst) {g_prev_sub_hi_active = 0; g_prev_sub_hi_band_mask = 0ULL;}
        }
    }
    else
    {
        NumSubcycleHiBands = 0;
        for(int b = 0; b < TIMEBINS; b++) {SubcycleHiBandForBin[b] = -1;}
        if(persist_hyst) {g_prev_sub_hi_active = 0; g_prev_sub_hi_band_mask = 0ULL;}
    }
    NumSubcycleBands = NumSubcycleTotalBands + NumSubcycleHiBands;
#else
    (void) pre_glob_pack;
    NumSubcycleBands = 1;
    double local_sub = 0.0;
    if(g_domain_gpu_light_cost_active)
    {
        local_sub = g_domain_gpu_light_subcycle_local;
    }
    else
    {
        const int ref_bin = SubcycleWorkRefBin;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:local_sub) if(NumPart >= 4096)
#endif
        for(int i = 0; i < NumPart; i++)
        {
#ifdef SUBFIND
            if(dp_skip(i)) {continue;}
#endif
            if(dp_type(i) != 0) {continue;}
            const double w = dp_subcycle_raw_work(i);
            if(w > 0.0) {local_sub += w * domain_subcycle_freq_scale((int) dp_timebin(i), ref_bin);}
        }
    }
    double glob_sub = 0.0;
    MPI_Allreduce(&local_sub, &glob_sub, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    SubcycleWorkTotal = glob_sub;
    SubcycleWorkNormFactor = (SubcycleWorkTotal > 0.0) ? (1.0 / SubcycleWorkTotal) : 0.0;
#endif
}
#endif

#ifdef DOMAIN_COOLING_WORK_BALANCED
static int    CoolingWorkActive = 0;
static double CoolingWorkTotal = 0.0;
static double CoolingWorkNormFactor = 0.0;
static float *domainWorkCooling = NULL; /* [g_cooling_bands_filled * NTopleaves] per-leaf normalized cooling work */
static float *g_cooling_cost_buf = NULL;
static size_t g_cooling_cost_cap = 0;
static int    NumCoolingBands = 0;
static int    g_cooling_bands_filled = 0;
static int         CoolingBandMaxBin[DOMAIN_MAX_COOLING_BANDS];
static double      CoolingBandNormFactor[DOMAIN_MAX_COOLING_BANDS];
static signed char CoolingBandForBin[TIMEBINS];
static uint64_t    g_prev_cool_band_mask = 0ULL;
static int         g_prev_cool_active = 0;
static double      g_domain_gpu_light_cool_raw_by_bin[TIMEBINS];
static long long   g_domain_gpu_light_cool_hinted = 0LL;
static long long   g_domain_gpu_light_cool_gas = 0LL;

/* Frequency-weighted per-cell cooling work used for composite domainWork / top-tree refinement. */
static inline double domain_cooling_work(int i)
{
    if(dp_type(i) != 0) {return 0.0;}
    const double w = dp_cooling_raw_work(i);
    if(w <= 0.0) {return 0.0;}
    return w * domain_gas_freq_scale((int) dp_timebin(i), GasWorkRefBin);
}

static void domain_init_cooling_work_total(const double *pre_glob_buf = NULL)
{
    double glob_buf[TIMEBINS + 2];
    if(pre_glob_buf)
    {
        memcpy(glob_buf, pre_glob_buf, sizeof(glob_buf));
    }
    else
    {
    double local_buf[TIMEBINS + 2];
    for(int b = 0; b < TIMEBINS + 2; b++) {local_buf[b] = 0.0;}
    if(g_domain_gpu_light_cost_active)
    {
        for(int b = 0; b < TIMEBINS; b++) {local_buf[b] = g_domain_gpu_light_cool_raw_by_bin[b];}
        local_buf[TIMEBINS]     = (double) g_domain_gpu_light_cool_hinted;
        local_buf[TIMEBINS + 1] = (double) g_domain_gpu_light_cool_gas;
    }
    else
    {
        long long local_hinted = 0LL, local_gas = 0LL;
#ifdef _OPENMP
        const int nth = omp_get_max_threads();
        if(nth > 1 && gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, NumPart))
        {
            std::vector<double> thr_raw((size_t) nth * (size_t) TIMEBINS, 0.0);
            #pragma omp parallel num_threads(nth) reduction(+:local_hinted, local_gas)
            {
                const int tid = omp_get_thread_num();
                double *my_raw = thr_raw.data() + (size_t) tid * (size_t) TIMEBINS;
                #pragma omp for schedule(static)
                for(int i = 0; i < NumPart; i++)
                {
#ifdef SUBFIND
                    if(dp_skip(i)) {continue;}
#endif
                    if(dp_type(i) != 0) {continue;}
                    local_gas += 1LL;
                    local_hinted += (long long) dp_cooling_hinted(i);
                    const int tb = (int) dp_timebin(i);
                    if(tb < 0 || tb >= TIMEBINS) {continue;}
                    const double w = dp_cooling_raw_work(i);
                    if(w > 0.0) {my_raw[tb] += w;}
                }
            }
            for(int t = 0; t < nth; t++)
            {
                const double *my_raw = thr_raw.data() + (size_t) t * (size_t) TIMEBINS;
                for(int b = 0; b < TIMEBINS; b++) {local_buf[b] += my_raw[b];}
            }
        }
        else
#endif
        {
            for(int i = 0; i < NumPart; i++)
            {
#ifdef SUBFIND
                if(dp_skip(i)) {continue;}
#endif
                if(dp_type(i) != 0) {continue;}
                local_gas += 1LL;
                local_hinted += (long long) dp_cooling_hinted(i);
                const int tb = (int) dp_timebin(i);
                if(tb < 0 || tb >= TIMEBINS) {continue;}
                const double w = dp_cooling_raw_work(i);
                if(w > 0.0) {local_buf[tb] += w;}
            }
        }
        local_buf[TIMEBINS]     = (double) local_hinted;
        local_buf[TIMEBINS + 1] = (double) local_gas;
    }

    MPI_Allreduce(local_buf, glob_buf, TIMEBINS + 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    }
    const double glob_hinted = glob_buf[TIMEBINS];
    const double glob_gas    = glob_buf[TIMEBINS + 1];
#ifdef SUBFIND
    const bool persist_hyst = (GrNr < 0);
#else
    const bool persist_hyst = true;
#endif
    /* Coverage hysteresis: enter at >=25% hinted gas, stay active down to >=12.5% so cell spawn/reset jitter does not thrash. */
    const bool was_active = persist_hyst && (g_prev_cool_active != 0);
    const bool coverage_ok = (glob_gas > 0.0) &&
        (was_active ? (glob_hinted * 8.0 >= glob_gas) : (glob_hinted * 4.0 >= glob_gas));

    if(!coverage_ok)
    {
        CoolingWorkActive = 0;
        if(persist_hyst) {g_prev_cool_active = 0; g_prev_cool_band_mask = 0ULL;}
        CoolingWorkTotal = 0.0;
        CoolingWorkNormFactor = 0.0;
        NumCoolingBands = 0;
        for(int b = 0; b < DOMAIN_MAX_COOLING_BANDS; b++)
        {
            CoolingBandMaxBin[b] = TIMEBINS - 1;
            CoolingBandNormFactor[b] = 0.0;
        }
        for(int b = 0; b < TIMEBINS; b++) {CoolingBandForBin[b] = 0;}
        return;
    }

    uint64_t cool_mask = persist_hyst ? g_prev_cool_band_mask : 0ULL;
    domain_select_cumulative_bands(glob_buf, GasWorkRefBin, GasTimeBinCountGlobal, DOMAIN_MAX_COOLING_BANDS,
                                   /*raw_single_band=*/true, &cool_mask,
                                   &CoolingWorkTotal, &CoolingWorkNormFactor, &NumCoolingBands,
                                   CoolingBandMaxBin, CoolingBandNormFactor, CoolingBandForBin);
    if(CoolingWorkTotal > 0.0 && CoolingWorkNormFactor > 0.0 && NumCoolingBands > 0)
    {
        CoolingWorkActive = 1;
        if(persist_hyst) {g_prev_cool_active = 1; g_prev_cool_band_mask = cool_mask;}
    }
    else
    {
        CoolingWorkActive = 0;
        if(persist_hyst) {g_prev_cool_active = 0; g_prev_cool_band_mask = 0ULL;}
        NumCoolingBands = 0;
    }
}
#endif

#ifdef DOMAIN_GRAV_BANDS_BALANCED
static int       GravBandsActive = 0;
static int       GravWorkRefBin = -1;
static long long AllTimeBinCountGlobal[TIMEBINS];
static double    GravBandWorkTotal = 0.0;
static double    GravBandWorkNormFactor = 0.0;
static float    *domainWorkGravBins = NULL; /* [g_grav_bands_filled * NTopleaves] per-leaf normalized cumulative gravity work */
static float    *g_grav_band_cost_buf = NULL;
static size_t    g_grav_band_cost_cap = 0;
static int       NumGravBands = 0;
static double    g_last_fresh_grav_floor[DOMAIN_MAX_GRAV_BANDS] = {0.0};
static int       g_grav_bands_filled = 0;
static int         GravBandMaxBin[DOMAIN_MAX_GRAV_BANDS];
static double      GravBandNormFactor[DOMAIN_MAX_GRAV_BANDS];
static signed char GravBandForBin[TIMEBINS];
static uint64_t    g_prev_grav_band_mask = 0ULL;
static double      g_domain_gpu_light_grav_raw_by_bin[TIMEBINS];
#if defined(GALSF) && !defined(CHIMES)
static double      g_domain_gpu_light_extra_raw_by_bin[TIMEBINS];
#endif

static int domain_select_all_ref_bin_from_global(const long long tot_count[TIMEBINS])
{
    return domain_select_ref_bin_from_global(tot_count, AllTimeBinCountGlobal);
}

static int domain_select_all_ref_bin(void)
{
    long long tot_count[TIMEBINS];
    sumup_large_ints(TIMEBINS, TimeBinCount, tot_count);
    return domain_select_all_ref_bin_from_global(tot_count);
}

/* Cumulative gravity timebin bands for DOMAIN_TIMEBINS != 1 (uses exact domain_work_bin(MinGravWorkBin, TimeBin)
 * and domain_gravity_work + domain_stellar_work, with all-type AllTimeBinCountGlobal granularity guard).
 * Activates only when NumGravBands > 1 (uniform-timestep runs pay 0 extra bands). */
static void domain_init_grav_band_work_total(const double *pre_glob_pack = NULL)
{
#ifdef SUBFIND
    const bool persist_hyst = (GrNr < 0);
#else
    const bool persist_hyst = true;
#endif
    if(domain_no_work_recorded)
    {
        GravBandsActive = 0;
        for(int b = 0; b < DOMAIN_MAX_GRAV_BANDS; b++) {g_last_fresh_grav_floor[b] = 0.0;}
        if(persist_hyst) {g_prev_grav_band_mask = 0ULL;}
        GravBandWorkTotal = 0.0;
        GravBandWorkNormFactor = 0.0;
        NumGravBands = 0;
        for(int b = 0; b < DOMAIN_MAX_GRAV_BANDS; b++)
        {
            GravBandMaxBin[b] = TIMEBINS - 1;
            GravBandNormFactor[b] = 0.0;
        }
        for(int b = 0; b < TIMEBINS; b++) {GravBandForBin[b] = 0;}
        return;
    }

#if defined(GALSF) && !defined(CHIMES)
    constexpr int kGravPackBins = 2 * TIMEBINS;
#else
    constexpr int kGravPackBins = TIMEBINS;
#endif
    double glob_pack[kGravPackBins];
    if(pre_glob_pack)
    {
        memcpy(glob_pack, pre_glob_pack, sizeof(glob_pack));
    }
    else
    {
        double local_pack[kGravPackBins];
        for(int b = 0; b < kGravPackBins; b++) {local_pack[b] = 0.0;}
        if(g_domain_gpu_light_cost_active)
        {
            for(int b = 0; b < TIMEBINS; b++) {local_pack[b] = g_domain_gpu_light_grav_raw_by_bin[b];}
#if defined(GALSF) && !defined(CHIMES)
            for(int b = 0; b < TIMEBINS; b++) {local_pack[TIMEBINS + b] = g_domain_gpu_light_extra_raw_by_bin[b];}
#endif
        }
        else
        {
#ifdef _OPENMP
            const int nth = omp_get_max_threads();
            if(nth > 1 && gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, NumPart))
            {
                std::vector<double> thr_raw((size_t) nth * (size_t) kGravPackBins, 0.0);
                #pragma omp parallel num_threads(nth)
                {
                    const int tid = omp_get_thread_num();
                    double *my_raw = thr_raw.data() + (size_t) tid * (size_t) kGravPackBins;
                    #pragma omp for schedule(static)
                    for(int i = 0; i < NumPart; i++)
                    {
#ifdef SUBFIND
                        if(dp_skip(i)) {continue;}
#endif
                        const int tb = (int) dp_timebin(i);
                        const int gb = domain_work_bin(dp_min_grav_bin(i), tb);
                        if(gb >= 0 && gb < TIMEBINS) {my_raw[gb] += domain_gravity_work(i);}
#if defined(GALSF) && !defined(CHIMES)
                        const double ew = (double) dp_extra_work(i);
                        if(ew > 0.0)
                        {
                            const int eb = domain_stellar_work_bin(i);
                            if(eb >= 0 && eb < TIMEBINS) {my_raw[TIMEBINS + eb] += ew;}
                        }
#endif
                    }
                }
                for(int t = 0; t < nth; t++)
                {
                    const double *my_raw = thr_raw.data() + (size_t) t * (size_t) kGravPackBins;
                    for(int b = 0; b < kGravPackBins; b++) {local_pack[b] += my_raw[b];}
                }
            }
            else
#endif
            {
                for(int i = 0; i < NumPart; i++)
                {
#ifdef SUBFIND
                    if(dp_skip(i)) {continue;}
#endif
                    const int tb = (int) dp_timebin(i);
                    const int gb = domain_work_bin(dp_min_grav_bin(i), tb);
                    if(gb >= 0 && gb < TIMEBINS) {local_pack[gb] += domain_gravity_work(i);}
#if defined(GALSF) && !defined(CHIMES)
                    const double ew = (double) dp_extra_work(i);
                    if(ew > 0.0)
                    {
                        const int eb = domain_stellar_work_bin(i);
                        if(eb >= 0 && eb < TIMEBINS) {local_pack[TIMEBINS + eb] += ew;}
                    }
#endif
                }
            }
        }
        MPI_Allreduce(local_pack, glob_pack, kGravPackBins, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    }

    double glob_grav[TIMEBINS];
    for(int b = 0; b < TIMEBINS; b++)
    {
        glob_grav[b] = glob_pack[b];
#if defined(GALSF) && !defined(CHIMES)
        glob_grav[b] += domain_stellar_prior_scale * glob_pack[TIMEBINS + b];
#endif
    }

    uint64_t grav_mask = persist_hyst ? g_prev_grav_band_mask : 0ULL;
    /* Hold multi-band gravity constraints inactive on DOMAIN_TIMEBINS!=1 until zero-churn
     * keeping and gravity balancing decouple: extra hard gravity-band floors suppress
     * zero-churn skips and force repeated full treebuilds. */
    constexpr bool kEnableGravBands = false;
    if constexpr (kEnableGravBands)
    {
        /* GravWork already accumulates across steps, so pass ref_bin = GravWorkRefBin for the
         * fine-bin particle-count guard while selecting bands on raw accumulated work shares,
         * and cap sub-threshold ultra-fine contamination at 25% of cumulative band work so a
         * handful of tiny-bin sinks/core particles cannot create a 4x indivisible band-0 floor. */
        domain_select_cumulative_bands(glob_grav, GravWorkRefBin, AllTimeBinCountGlobal, DOMAIN_MAX_GRAV_BANDS,
                                       /*raw_single_band=*/true, &grav_mask,
                                       &GravBandWorkTotal, &GravBandWorkNormFactor, &NumGravBands,
                                       GravBandMaxBin, GravBandNormFactor, GravBandForBin,
                                       /*use_freq_scale=*/false,
                                       /*max_subthresh_cum_frac=*/0.25);
        if(GravBandWorkTotal > 0.0 && GravBandWorkNormFactor > 0.0 && NumGravBands > 1)
        {
            GravBandsActive = 1;
            if(persist_hyst) {g_prev_grav_band_mask = grav_mask;}
        }
        else
        {
            GravBandsActive = 0;
            for(int b = 0; b < DOMAIN_MAX_GRAV_BANDS; b++) {g_last_fresh_grav_floor[b] = 0.0;}
            if(persist_hyst) {g_prev_grav_band_mask = grav_mask;}
            NumGravBands = 0;
        }
    }
    else
    {
        GravBandsActive = 0;
        for(int b = 0; b < DOMAIN_MAX_GRAV_BANDS; b++) {
            g_last_fresh_grav_floor[b] = 0.0;
            GravBandMaxBin[b] = TIMEBINS - 1;
            GravBandNormFactor[b] = 0.0;
        }
        if(persist_hyst) {g_prev_grav_band_mask = 0ULL;}
        GravBandWorkTotal = 0.0;
        GravBandWorkNormFactor = 0.0;
        NumGravBands = 0;
        for(int b = 0; b < TIMEBINS; b++) {GravBandForBin[b] = 0;}
    }
}
#endif
static std::vector<double> g_last_fresh_task_share; /*!< per-quantity max task share (bq/tot_q) from last fresh baseline bounds */
static int g_last_fresh_task_nq = 0;
static int g_last_fresh_task_base_q = 0;
static int g_last_fresh_task_sub_q = 0;
static int g_last_fresh_task_cool_q = 0;
static int g_last_fresh_task_grav_q = 0;

/* Cached per-particle topleaf index populated by domain_sumCost() and consumed by Pass 4
 * flagging, domain_countToGo(), and domain_exchange() Pass 1 (avoiding 3 redundant O(NumPart)
 * top-tree walks). Invalidated as soon as domain_exchange() mutates P[]/Key[] or a decomposition exits. */
static int   *g_domain_particle_leaf = NULL;
static size_t g_domain_particle_leaf_cap = 0;
static int    g_domain_particle_leaf_n = 0;
static int    g_domain_particle_leaf_valid = 0;
static int    g_domain_particle_leaf_on_device = 0;
/* Rank-local per-topleaf [count | gas_count] snapshot from domain_sumCost() (before Allreduce),
 * reused by locality-preserving ownership scoring and seeding to avoid extra O(NumPart) scans. */
static int   *g_local_leaf_counts = NULL;
static size_t g_local_leaf_counts_cap = 0;
static int    g_local_leaf_counts_n = 0;
static int    g_local_leaf_counts_valid = 0;

static const double DOMAIN_KEEP_OWNERS_FAIR_SHARE_FLOOR = 1.02;
static const double DOMAIN_KEEP_OWNERS_INCUMBENT_FLOOR = 1.04;
#if !(DOMAIN_TIMEBINS == 1)
/* Dyadic decay factor (15/16, half-life ~10.7 decompositions) applied to per-particle work history
 * after production decompositions when DOMAIN_TIMEBINS != 1, preserving an unbiased time-averaged
 * multi-bin work rate while sharply reducing coarse-bin phase oscillation compared to hard resets. */
static constexpr float DOMAIN_WORK_HISTORY_DECAY = 0.9375f;
#endif
static unsigned long long domain_keep_owners_diag_calls = 0ULL;
static unsigned long long domain_keep_owners_diag_cand1 = 0ULL;
static unsigned long long cand1_fail_qty[7] = {}; /* grav, part, hydro, gas, subcycle, cool, mem */
static unsigned long long domain_keep_owners_diag_cand2 = 0ULL;
static unsigned long long domain_keep_owners_diag_cand2_hung_win = 0ULL;
static unsigned long long domain_keep_owners_diag_cand3 = 0ULL;
static unsigned long long domain_keep_owners_diag_fresh = 0ULL;
static unsigned long long domain_keep_owners_diag_prev_kept = 0ULL;
static unsigned long long domain_keep_owners_diag_cand2_infeas = 0ULL;
static unsigned long long domain_keep_owners_diag_cand2_move15 = 0ULL;
enum DomainKeepWinner {KeepFresh, KeepCand1, KeepCand2, KeepCand3, KeepCand1Repair, KeepCand2Polish, KeepCand2Snap};
static DomainKeepWinner domain_keep_owners_diag_last_winner = KeepFresh;
static int g_domain_keep_last_prev_kept = 0;
static unsigned long long domain_keep_owners_diag_cand2_snap = 0ULL;
static unsigned long long domain_keep_owners_diag_cand1_rep = 0ULL, domain_keep_owners_diag_cand2_pol = 0ULL;
struct DomainPhaseDiag {
    double prep = 0, cost = 0, toptree = 0, sumcost = 0, split = 0, exch = 0, post_ph = 0;
    double refine_s = 0, fresh_s = 0;
    double split_c1 = 0, split_c1_solve = 0, split_c2 = 0, split_c3 = 0, split_eval = 0, split_c1r = 0, split_c2p = 0;
    double exch_alloc = 0, exch_pack = 0, exch_comp = 0, exch_mpi = 0, exch_post = 0;
    double exch_mpi_post = 0, exch_mpi_wait = 0, credit_wait = 0;
    double gpu_encode = 0, gpu_decode = 0;
    double post_tree = 0, post_pref = 0, post_tb = 0, post_lay = 0;
    unsigned long long pin_hits = 0, pin_fallbacks = 0;
    unsigned long long direct_ok = 0, direct_rounds = 0, direct_bytes = 0, xpmem_bytes = 0;
    unsigned long long gpu_cost_ok = 0, gpu_sumcost_ok = 0, leaf_host_fb = 0, fast_cand1_ok = 0;
    int win_mb = 0;
    unsigned long long fb_dev = 0, fb_ord = 0, fb_win = 0, fb_park = 0, fb_r0 = 0, fb_reuse = 0;   /* direct declines; fallback packs reusing its order */
    double total_mig_mb = 0, cand1_mig_mb = 0, cand2_mig_mb = 0, cand1_rep_mig_mb = 0, cand2_pol_mig_mb = 0, cand2_snap_mig_mb = 0;
};
static DomainPhaseDiag g_domain_phase_diag;
static int g_domain_assign_stopped_early = 0;
static void domain_assign_load_or_work_balanced_impl(int mode, int multipledomains, double floor_stop_ratio);
static void domain_trim_sumcost_retained(int allow_leaf_free);

static void domain_free_aux_cost_arrays(void)
{
#if (DOMAIN_TIMEBINS == 1)
    /* Backed by persistent g_bin_cost_buf (trimmed below if above retention cap). */
    domainBinGravCost  = NULL;
    domainBinHydroCost = NULL;
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    /* Backed by persistent g_subcycle_cost_buf (trimmed below if above retention cap). */
    domainWorkSubcycle = NULL;
    g_subcycle_bands_filled = 1;
#if !(DOMAIN_TIMEBINS == 1)
    g_subcycle_total_bands_filled = 1;
#endif
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
    /* Backed by persistent g_cooling_cost_buf (trimmed below if above retention cap). */
    domainWorkCooling = NULL;
    g_cooling_bands_filled = 0;
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
    /* Backed by persistent g_grav_band_cost_buf (trimmed below if above retention cap). */
    domainWorkGravBins = NULL;
    g_grav_bands_filled = 0;
#endif
    domain_trim_sumcost_retained(/*allow_leaf_free=*/!g_domain_particle_leaf_valid);
    domain_records_drop();
}

static void domain_particle_leaf_invalidate(void)
{
    g_domain_particle_leaf_valid = 0;
    g_domain_particle_leaf_on_device = 0;
}

static void domain_ensure_host_particle_leaf(void)
{
    if(!g_domain_particle_leaf_on_device || g_domain_particle_leaf_valid) {return;}
    g_domain_particle_leaf_on_device = 0;
    if(NumPart <= 0) {return;}
    if((size_t) NumPart > g_domain_particle_leaf_cap)
    {
        int *nl = (int *) realloc(g_domain_particle_leaf, (size_t) NumPart * sizeof(int));
        if(nl) {g_domain_particle_leaf = nl; g_domain_particle_leaf_cap = (size_t) NumPart;}
        else   {free(g_domain_particle_leaf); g_domain_particle_leaf = NULL; g_domain_particle_leaf_cap = 0;}
    }
    if(g_domain_particle_leaf && (size_t) NumPart <= g_domain_particle_leaf_cap &&
       gpu_domain_copy_leaves_to_host(g_domain_particle_leaf, NumPart))
    {
        g_domain_particle_leaf_n = NumPart;
        g_domain_particle_leaf_valid = 1;
        g_domain_phase_diag.leaf_host_fb++;
        return;
    }
    domain_materialize_keys();
    g_domain_phase_diag.leaf_host_fb++;
}

static inline int domain_particle_leaf_cached(int k)
{
    if(g_domain_particle_leaf_valid && k < g_domain_particle_leaf_n)
    {
        const int leaf = g_domain_particle_leaf[k];
        if(leaf >= 0) {return leaf;}
    }
    return domain_toptree_leaf(Key[k], topNodes);
}

/* Hand the device each particle's destination task, DomainTask[domain_particle_leaf_cached(k)], built on the host from
 * host-local leaves and keys.  Only while the leaf cache is current (the first exchange round of a decomposition);
 * later rounds, and anything the device declines, run on the host. */
static int g_domain_dest_on_device = 0;   /* the device holds the destinations of the current slots (until domain_exchange moves them) */
static void domain_dest_forget(void) {g_domain_dest_on_device = 0; gpu_domain_dest_invalidate();}
static int domain_dest_to_device(int reuse)
{
    if(reuse && g_domain_dest_on_device) {return 1;}
    domain_dest_forget();
    if(!gpu_domain_takes(NumPart)) {return 0;}
    const bool have_leaf_dev  = (g_domain_particle_leaf_on_device && g_domain_particle_leaf_n == NumPart);
    const bool have_leaf_host = (g_domain_particle_leaf_valid && g_domain_particle_leaf && g_domain_particle_leaf_n == NumPart);
    if(!have_leaf_dev && !have_leaf_host) {return 0;}
    if(gpu_domain_dest_from_leaves(DomainTask, NTopleaves, NumPart)) {
        g_domain_dest_on_device = 1;
        return 1;
    }
    if(!have_leaf_host) {domain_ensure_host_particle_leaf();}
    std::vector<int> dest;
    try {dest.resize((size_t) NumPart);} catch(const std::bad_alloc &) {return 0;}
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, NumPart))
#endif
    for(int k = 0; k < NumPart; k++) {dest[(size_t) k] = DomainTask[domain_particle_leaf_cached(k)];}
    g_domain_dest_on_device = gpu_domain_set_dest(dest.data(), NumPart);
    return g_domain_dest_on_device;
}

/* Flag every particle whose top leaf another task owns (Type |= 32) and return the bytes they will take to send, for
 * domain_countToGo.  grnr: the SUBFIND group being decomposed, -1 for all particles.  The flags change P[].Type, so
 * the costing records stop describing the particles here. */
static uint64_t domain_flag_exports(int grnr, int *gpu_succeeded = NULL)
{
    domain_records_drop();
    if(gpu_succeeded) {*gpu_succeeded = 0;}
    const uint64_t p_bytes = (uint64_t)(sizeof(struct particle_data) + sizeof(peanokey));
    const uint64_t g_bytes = (uint64_t) sizeof(struct gas_cell_data);
    uint64_t flagged_bytes = 0;
    if(domain_dest_to_device(/*reuse=*/0) && gpu_domain_flag_exports(NumPart, ThisTask, grnr, p_bytes, g_bytes, &flagged_bytes))
    {
        if(gpu_succeeded) {*gpu_succeeded = 1;}
        return flagged_bytes;
    }
    domain_ensure_host_particle_leaf();
    flagged_bytes = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+: flagged_bytes) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, NumPart))
#endif
    for(int k = 0; k < NumPart; k++)
    {
#ifdef SUBFIND
        if(grnr >= 0 && P[k].GrNr != grnr) {continue;}
#endif
        if(DomainTask[domain_particle_leaf_cached(k)] != ThisTask)
        {
            P[k].Type |= 32;
            flagged_bytes += p_bytes + (((P[k].Type & 15) == 0) ? g_bytes : 0ULL);
        }
    }
    (void) grnr;
    return flagged_bytes;
}

/* top-tree leaves asked for per domain segment; below 1 a top tree could hold fewer leaves than segments */
static double domain_toptree_refinement_scale(void)
{
  const double scale = (double) DOMAIN_TOPTREE_REFINEMENT_SCALE;
  return (scale < 1.0) ? 1.0 : scale;
}

/* The floor on top-tree leaves asked for per rank: DOMAIN_MIN_TOPLEAVES_PER_RANK, lowered (never below
 * one) where the rank count alone would take the total request past DOMAIN_MAX_REQUESTED_TOPLEAVES. */
static double domain_min_toptree_leaves_per_rank(void)
{
  const double within_request = (double) DOMAIN_MAX_REQUESTED_TOPLEAVES / (double) NTask;
  double floor = (double) DOMAIN_MIN_TOPLEAVES_PER_RANK;
  if(floor > within_request) {floor = (within_request > 1.0) ? within_request : 1.0;}
  return floor;
}

/* the explicit user controls, applied after the automatic choice */
static int domain_segments_with_user_bounds(int segments)
{
  segments *= DOMAIN_SEGMENTS_SCALE;
  if(segments < DOMAIN_MIN_SEGMENTS_PER_RANK) {segments = DOMAIN_MIN_SEGMENTS_PER_RANK;}
  if(segments > DOMAIN_MAX_SEGMENTS_PER_RANK) {segments = DOMAIN_MAX_SEGMENTS_PER_RANK;}
  return segments;
}

/*! Choose how many contiguous Peano-Hilbert segments each rank is given.  The decomposition
 *  balances work by distributing these, so more of them balance more finely while costing extra
 *  top-tree refinement, an extra pseudo-particle all-gather apiece, and more spatially fragmented
 *  rank territory.  Holding a roughly fixed number of particles per segment is what keeps those in
 *  balance across problem sizes, until the top-tree leaves that asks for in total (segments x ranks x
 *  refinement scale) would pass DOMAIN_MAX_REQUESTED_TOPLEAVES; it cannot go below one segment per
 *  rank, so a very large rank count can still exceed it.  Chosen when the initial conditions are
 *  read and revisited at every full decomposition.  lowered_by_leaf_request (may be NULL) is set
 *  when that limit changed the outcome: fewer segments than without it, or a lowered leaf floor.
 */
int domain_segments_per_rank_for_particles(long long total_particles, int *lowered_by_leaf_request)
{
  const double ideal = (double) total_particles / ((double) DOMAIN_TARGET_PARTICLES_PER_SEGMENT * (double) NTask);
  int automatic = 1;
  while(automatic < DOMAIN_MAX_SEGMENTS_PER_RANK && (double) automatic * 1.5 < ideal) {automatic *= 2;}
  int segments = automatic;
  const double leaves_per_segment_everywhere = (double) NTask * domain_toptree_refinement_scale();
  while(segments > 1 && (double) segments * leaves_per_segment_everywhere > (double) DOMAIN_MAX_REQUESTED_TOPLEAVES) {segments /= 2;}
  const int chosen = domain_segments_with_user_bounds(segments);
  if(lowered_by_leaf_request)
    {
      *lowered_by_leaf_request = (chosen < domain_segments_with_user_bounds(automatic))
                                 || (domain_min_toptree_leaves_per_rank() < (double) DOMAIN_MIN_TOPLEAVES_PER_RANK);
    }
  return chosen;
}


#if defined(OTH_P0_SCOREBOARD) && defined(OTH_B0_CENSUS)
uint64_t oth_b0_counts[OTH_B0_COUNTERS] = {};
uint64_t oth_b0_domain_epoch = 0;

namespace {
enum B0LeafMask : uint16_t {
    B0_OBS = 1, B0_ELIGIBLE = 2, B0_CROSS = 4, B0_MIG = 8, B0_INSDEL = 16,
    B0_TYPE = 32, B0_SUPP = 64, B0_CERT = 128, B0_AMBIGUOUS = 256, B0_TIE = 512,
    B0_PERIODIC = 1024
};
constexpr int b0_leaf_limit = 1 << 20;
struct B0Attachment {
    OthB0Member member;
    double margin[3];
};
struct B0LeafRange {int leaf, start, count; bool reusable, light_clean;};
struct B0Snapshot {
    B0Attachment members[oth_b0_member_limit];
    B0LeafRange leaves[oth_b0_member_limit];
    int member_count = 0, leaf_count = 0;
    bool light_compared = false;
    uint64_t epoch = 0;
};
struct B0Census {
    B0Snapshot snapshots[2];
    OthB0Identity index[oth_b0_hash_size];
    OthB0Member current[oth_b0_member_limit];
    uint16_t masks[b0_leaf_limit];
    int touched[2 * oth_b0_member_limit];
    bool seen[oth_b0_member_limit];
    int prior = 0, current_count = 0;
    bool capture = false, capture_complete = true;
};
static_assert(sizeof(B0Census) < 8 * 1024 * 1024, "Bound the census host storage");
B0Census *b0 = nullptr;

bool b0_same_identity(const OthB0Member &a, const OthB0Member &b)
{
    return a.id == b.id && a.child == b.child;
}

bool b0_same_support(const OthB0Member &a, const OthB0Member &b)
{
    return a.kernel == b.kernel && a.soft == b.soft && a.ags_kernel == b.ags_kernel && a.ags_zeta == b.ags_zeta;
}

const B0LeafRange *b0_find_leaf(const B0Snapshot &snapshot, int leaf)
{
    const B0LeafRange *end = snapshot.leaves + snapshot.leaf_count;
    const B0LeafRange *range = std::lower_bound(snapshot.leaves, end, leaf,
        [](const B0LeafRange &range, int key) {return range.leaf < key;});
    return range != end && range->leaf == leaf ? range : nullptr;
}

uint16_t b0_motion(const B0Attachment &old, const OthB0Member &now)
{
    const bool attached = std::isfinite(old.margin[0]);
    uint16_t dirty = attached ? 0 : B0_CERT | B0_AMBIGUOUS;
#ifdef BOX_PERIODIC
    const double box[] = {boxSize_X, boxSize_Y, boxSize_Z};
#endif
    for(int d = 0; d < 3; d++)
    {
        const double move = std::nextafter(std::abs(now.pos[d] - old.member.pos[d]), INFINITY);
        if(!(old.margin[d] > move)) {dirty |= B0_CERT;}
        if(attached && !(old.margin[d] > 0.0)) {dirty |= B0_TIE | B0_AMBIGUOUS;}
#ifdef BOX_PERIODIC
        if(!(move < 0.5 * box[d])) {dirty |= B0_CERT | B0_PERIODIC | B0_AMBIGUOUS;}
#endif
    }
    if(old.member.leaf != now.leaf) {dirty |= B0_CERT;}
    return dirty;
}

void b0_capture_attachment(B0Attachment &old, int p, int leaf, int top)
{
    old = {oth_b0_read_member(P[p], leaf), {-INFINITY, -INFINITY, -INFINITY}};
    /* Peano depth gives the geometric top-cell size even if retained paths
     * inflated the node's force-opening length. */
    const peanokey key = domain_peano_key(p);
    int no = 0, depth = 0;
    while(TopNodes[no].Daughter >= 0 && depth < BITS_PER_DIMENSION)
    {
        ++depth;
        no = TopNodes[no].Daughter + (int) ((key >> (3 * (BITS_PER_DIMENSION - depth))) & 7);
    }
    if(TopNodes[no].Leaf != leaf) {return;}
    const double half = std::ldexp(DomainLen, -depth - 1);
    for(int d = 0; d < 3; d++)
    {
        const double pos = old.member.pos[d];
        const double fraction = domain_key_scaled_coordinate(pos, DomainCorner[d], DomainLen) - 1.0;
        const double in_cell = std::ldexp(fraction, depth);
        const double offset = in_cell - std::floor(in_cell);
        const double guard = 16 * std::numeric_limits<double>::epsilon() *
            (std::abs(pos) + std::abs(DomainCorner[d]) + DomainLen);
        old.margin[d] = std::nextafter(2 * half * std::min(offset, 1 - offset) - guard, -INFINITY);
    }
    /* Every split plane on the particle's attachment path must survive.
     * Using the same endpoints in the current periodic image is required. */
    int parent = Father[p];
    for(int level = 0; parent >= All.TreeNodeIndexBase && parent < All.TreeNodeIndexBase + Numnodestree
                        && level <= BITS_PER_DIMENSION; level++)
    {
        for(int d = 0; d < 3; d++)
        {
            const double pos = old.member.pos[d], center = Nodes[parent].center[d];
            const double guard = 8 * std::numeric_limits<double>::epsilon() * (std::abs(pos) + std::abs(center));
            old.margin[d] = std::min(old.margin[d], std::nextafter(std::abs(pos - center) - guard, -INFINITY));
        }
        if(parent == top) {return;}
        parent = Nodes[parent].u.d.father;
    }
    for(double &margin : old.margin) {margin = -INFINITY;}
}

void b0_geometry_reset()
{
    ++oth_b0_domain_epoch;
    if(!b0) {return;}
    B0Snapshot &old = b0->snapshots[b0->prior];
    if(!old.light_compared)
    {
        oth_b0_counts[OTH_B0_LEAVES_OBS] += old.leaf_count;
        oth_b0_counts[OTH_B0_DIRTY_UNION] += old.leaf_count;
        oth_b0_counts[OTH_B0_DIRTY_GEOM] += old.leaf_count;
    }
    old.leaf_count = old.member_count = 0;
    b0->capture = false;
}

void b0_insert_identity(MyIDType id, MyIDType child, int value)
{
    unsigned bucket = oth_b0_member_bucket(id, child);
    while(b0->index[bucket].old_index && (b0->index[bucket].id != id || b0->index[bucket].child != child))
    {
        bucket = (bucket + 1) & (oth_b0_hash_size - 1);
    }
    b0->index[bucket] = {id, child, b0->index[bucket].old_index ? -1 : value};
}

void b0_begin_light()
{
    if(!b0) {return;}
    B0Snapshot &old = b0->snapshots[b0->prior];
    b0->capture = !old.light_compared && old.epoch == oth_b0_domain_epoch && NTopleaves <= b0_leaf_limit;
    old.light_compared = true;
    b0->current_count = 0;
    b0->capture_complete = true;
    for(int j = 0; j < old.leaf_count; j++) {old.leaves[j].light_clean = false;}
    if(!b0->capture) {return;}
    memset(b0->index, 0, sizeof(b0->index));
    for(int k = 0; k < old.member_count; k++)
    {
        const OthB0Member &p = old.members[k].member;
        b0_insert_identity(p.id, p.child, k + 1);
    }
}

void b0_note_split_births(int first, int last)
{
    if(!b0 || !b0->capture) {return;}
    /* Merge/split appends its children before rearrange consumes Gas_split.
     * Keep the identity hash at most half full, including these new members. */
    const int room = oth_b0_member_limit - b0->snapshots[b0->prior].member_count;
    for(int p = first; p < last && p - first < room; p++)
    {
        b0_insert_identity(P[p].ID, P[p].ID_child_number, -2);
    }
}
void b0_finish_light()
{
    if(ThisTask == 0) {++oth_b0_counts[OTH_B0_LIGHT_BUILDS];}
    if(!b0 || !b0->capture) {return;}
    b0->capture = false;
    B0Snapshot &old = b0->snapshots[b0->prior];
    if(!b0->capture_complete)
    {
        oth_b0_counts[OTH_B0_UNCOVERED] += old.leaf_count;
        return;
    }
    int ntouched = 0;
    auto mark = [&](int leaf, uint16_t flags) {
        if(!b0->masks[leaf]) {b0->touched[ntouched++] = leaf;}
        b0->masks[leaf] |= B0_OBS | flags;
    };
    memset(b0->seen, 0, (size_t) old.member_count * sizeof(bool));
    for(int j = 0; j < old.leaf_count; j++) {mark(old.leaves[j].leaf, B0_ELIGIBLE);}
    for(int j = 0; j < b0->current_count; j++)
    {
        const OthB0Member &now = b0->current[j];
        const int k = oth_b0_find_member(b0->index, now.id, now.child);
        const uint16_t migration = DomainTask[now.leaf] != ThisTask ? B0_MIG : 0;
        if(k < 0)
        {
            /* An untracked identity may be a crosser from an unsampled leaf.
             * Its presence invalidates reuse without attributing a birth. */
            mark(now.leaf, migration | B0_CERT | (k == -3 ? B0_INSDEL : B0_AMBIGUOUS));
            continue;
        }
        uint16_t dirty = migration | b0_motion(old.members[k], now);
        const OthB0Member &before = old.members[k].member;
        if(b0->seen[k]) {dirty |= B0_AMBIGUOUS | B0_CERT;}
        b0->seen[k] = true;
        if(before.leaf != now.leaf && !migration) {dirty |= B0_CROSS;}
        if(before.type != now.type) {dirty |= B0_TYPE;}
        if(!b0_same_support(before, now)) {dirty |= B0_SUPP;}
        mark(before.leaf, dirty);
        mark(now.leaf, dirty);
    }
    for(int k = 0; k < old.member_count; k++)
    {
        if(!b0->seen[k])
        {
            const OthB0Member &before = old.members[k].member;
            const bool ambiguous = oth_b0_find_member(b0->index, before.id, before.child) == -2;
            mark(before.leaf, B0_CERT | (ambiguous ? B0_AMBIGUOUS : B0_INSDEL));
        }
    }
    for(int j = 0; j < old.leaf_count; j++)
    {
        B0LeafRange &leaf = old.leaves[j];
        leaf.light_clean = b0->masks[leaf.leaf] == (B0_OBS | B0_ELIGIBLE);
    }
    for(int j = 0; j < ntouched; j++)
    {
        const int leaf = b0->touched[j];
        const uint16_t mask = b0->masks[leaf];
        b0->masks[leaf] = 0;
        ++oth_b0_counts[OTH_B0_LEAVES_OBS];
        oth_b0_counts[OTH_B0_CERT_ELIGIBLE] += !!(mask & B0_ELIGIBLE);
        oth_b0_counts[OTH_B0_CERT_SURVIVE] += (mask & (B0_ELIGIBLE | B0_CERT)) == B0_ELIGIBLE;
        oth_b0_counts[OTH_B0_DIRTY_UNION] += !!(mask & ~(B0_OBS | B0_ELIGIBLE));
        oth_b0_counts[OTH_B0_DIRTY_CROSS] += !!(mask & B0_CROSS);
        oth_b0_counts[OTH_B0_DIRTY_MIG] += !!(mask & B0_MIG);
        oth_b0_counts[OTH_B0_DIRTY_INSDEL] += !!(mask & B0_INSDEL);
        oth_b0_counts[OTH_B0_DIRTY_TYPE] += !!(mask & B0_TYPE);
        oth_b0_counts[OTH_B0_DIRTY_SUPP] += !!(mask & B0_SUPP);
        oth_b0_counts[OTH_B0_DIRTY_CERT] += !!(mask & B0_CERT);
        oth_b0_counts[OTH_B0_AMBIGUOUS] += !!(mask & B0_AMBIGUOUS);
        oth_b0_counts[OTH_B0_TIES] += !!(mask & B0_TIE);
        oth_b0_counts[OTH_B0_PERIODIC] += !!(mask & B0_PERIODIC);
    }
}
}  // namespace

void oth_b0_tree_snapshot(bool whole_tree)
{
    if(!whole_tree)
    {
        if(b0) {b0->snapshots[b0->prior].leaf_count = b0->snapshots[b0->prior].member_count = 0;}
        return;
    }
    if(!b0) {b0 = new(std::nothrow) B0Census{};}
    if(!b0) {return;}
    /* Tree finalization has published AoS node geometry and the particle
     * geometry used to build it. Wait for managed-array writes before reading
     * Father[] and the sorted top-leaf ranges on the host. */
    gizmo_gpu_fence_device();
    const B0Snapshot &prior = b0->snapshots[b0->prior];
    b0->prior ^= 1;
    B0Snapshot &next = b0->snapshots[b0->prior];
    next.member_count = next.leaf_count = 0;
    next.light_compared = false;
    next.epoch = oth_b0_domain_epoch;
    const int *start = gpu_topology_build_topleaf_start();
    const int *count = gpu_topology_build_topleaf_count();
    const int *slots = gpu_topology_build_sorted_idx();
    if(!start || !count || !slots || !Father || !Nodes) {return;}
    const int nseg = All.DomainSegmentsPerRank;
    for(int s = ThisTask * nseg; s < (ThisTask + 1) * nseg; s++)
    {
        const int first = DomainStartList[s];
        for(int leaf = ((first + oth_b0_leaf_stride - 1) / oth_b0_leaf_stride) * oth_b0_leaf_stride;
            leaf <= DomainEndList[s]; leaf += oth_b0_leaf_stride)
        {
            const int n = count[leaf];
            if(n <= 0) {continue;}
            if(n > oth_b0_member_limit - next.member_count)
            {
                ++oth_b0_counts[OTH_B0_UNCOVERED];
                continue;
            }
            B0LeafRange range{leaf, next.member_count, n, false, true};
            const B0LeafRange *previous = prior.epoch == next.epoch ? b0_find_leaf(prior, leaf) : nullptr;
            range.reusable = previous && previous->light_clean && previous->count == n;
            for(int m = 0; m < n; m++)
            {
                const int particle = slots[start[leaf] + m];
                if(particle < 0 || particle >= NumPart)
                {
                    next.member_count = range.start;
                    range.count = 0;
                    ++oth_b0_counts[OTH_B0_UNCOVERED];
                    break;
                }
                B0Attachment &now = next.members[next.member_count++];
                b0_capture_attachment(now, particle, leaf, DomainNodeIndex[leaf]);
#ifdef SINK_WIND_SPAWN
                if(now.member.id == All.SpawnedWindCellID) {range.reusable = false;}
#endif
                if(range.reusable)
                {
                    const B0Attachment &old = prior.members[previous->start + m];
                    range.reusable = b0_same_identity(old.member, now.member) && old.member.type == now.member.type
                        && b0_same_support(old.member, now.member) && b0_motion(old, now.member) == 0;
                }
            }
            if(range.count) {next.leaves[next.leaf_count++] = range;}
        }
    }
    std::sort(next.leaves, next.leaves + next.leaf_count,
              [](const B0LeafRange &a, const B0LeafRange &b) {return a.leaf < b.leaf;});
}

bool oth_b0_let_leaf_eligible(int leaf)
{
    if(!b0) {return false;}
    const B0LeafRange *range = b0_find_leaf(b0->snapshots[b0->prior], leaf);
    return range && range->reusable;
}

const OthB0Identity *oth_b0_light_index()
{
    return b0 && b0->capture ? b0->index : nullptr;
}

void oth_b0_light_host_member(int p, int leaf)
{
    if(!b0 || !b0->capture || leaf < 0) {return;}
    if(!oth_b0_sample_leaf(leaf) && oth_b0_find_member(b0->index, P[p].ID, P[p].ID_child_number) == -1) {return;}
#ifdef _OPENMP
#pragma omp critical(oth_b0_capture)
#endif
    {
        if(b0->current_count < oth_b0_member_limit) {b0->current[b0->current_count++] = oth_b0_read_member(P[p], leaf);}
        else {b0->capture_complete = false;}
    }
}

void oth_b0_light_gpu_members(const OthB0Member *members, int count)
{
    if(!b0 || !b0->capture) {return;}
    b0->capture_complete = members && count >= 0 && count <= oth_b0_member_limit;
    if(b0->capture_complete)
    {
        b0->current_count = count;
        std::copy_n(members, count, b0->current);
    }
}

void oth_b0_print(const uint64_t *counts)
{
    static const char *const names[] = {
        "builds", "light_builds", "leaves_obs", "cert_survive", "dirty_union", "dirty_cross",
        "dirty_mig", "dirty_insdel", "dirty_type", "dirty_supp", "dirty_cert", "dirty_geom",
        "let_wire_bytes_total", "let_wire_bytes_sampled", "let_reusable_bytes", "let_delta_net_bytes", "coll_saved",
        "cert_eligible", "leaves_uncovered", "ambiguous", "cert_ties", "cert_periodic"
    };
    static_assert(sizeof(names) / sizeof(names[0]) == OTH_B0_COUNTERS, "Census counter names");
    printf("..oth_b0_census");
    for(int k = 0; k < OTH_B0_COUNTERS; k++) {printf(" %s=%llu", names[k], (unsigned long long) counts[k]);}
    const double sampled = (double) counts[OTH_B0_LET_WIRE_SAMPLED];
    printf(" let_reusable_fraction=%.17g let_delta_net_fraction=%.17g\n",
           sampled > 0 ? counts[OTH_B0_LET_REUSABLE] / sampled : 0.0,
           sampled > 0 ? counts[OTH_B0_LET_NET] / sampled : 0.0);
}
#endif

/*! This is the main routine for the domain decomposition.  It acts as a driver routine that allocates various temporary buffers, maps the
 *  particles back onto the periodic box if needed, and then does the domain decomposition, and a final Peano-Hilbert order of all particles as a tuning measure.
 *  With allow_peano_order_cadence set, the caller permits that final ordering to be taken on a cadence rather than on every call (see MAX_DOMAIN_CALLS_BETWEEN_PEANO_ORDERS);
 *  the routine-driven decompositions of the main loop set it, while startup, restart and group finding order every time. */
static int g_consecutive_zero_churn_light = 0;
static int g_domain_light_last_skipped_migration = 0;
int  domain_light_last_skipped_migration(void) {return g_domain_light_last_skipped_migration;}
void domain_light_clear_skipped_migration(void) {g_domain_light_last_skipped_migration = 0;}

void domain_Decomposition(int UseAllTimeBins, int SaveKeys, int do_particle_mergesplit_key, int allow_peano_order_cadence,
                          bool prefer_host_rearrange, bool preserve_work_history)
{
    g_domain_light_last_skipped_migration = 0;
    g_consecutive_zero_churn_light = 0;
#if defined(OTH_P0_SCOREBOARD) && defined(OTH_B0_CENSUS)
    b0_geometry_reset();
    (void) gpu_gravity_tree_ensure_host_aos("oth_b0_census_domain");
#endif
    const bool time_startup = (ThisTask == 0 && All.Ti_Current == 0);
    const double startup_begin = time_startup ? my_second() : 0;
    const DomainPhaseDiag startup_phases = time_startup ? g_domain_phase_diag : DomainPhaseDiag{};
    (void) ghost_require_no_live_pool_for_layout_change("domain_Decomposition");
#ifdef TRANSPORT_SUBCYCLE
    /* Fail-closed backstop: drain any deferred async wakeup writeback before domain layout changes. */
    ghost_writeback_finish_wakeup_prezeroed_gpu_async();
#endif
    particle_arena::layout_drain("domain_Decomposition");
    gizmo_exit_bad_stop_if_requested("domain:precondition");
    source_reach_map_invalidate();   /* the top-leaf layout is about to change */
    mode_b_host_tree_invalidate();
    int i, ret, retsum; size_t bytes, all_bytes; double t0, t1;
    
    /* call first -before- a merge-split, to be sure particles are in the correct order in the tree */
    // TO: we don't have to call this before merge_and_split particles()
    // Actually we shouldn't because there are tree-walks in merge_and_split_particles().
    //rearrange_particle_sequence();
    /* Close the measure_time chain BEFORE this bracket's own t0. The
     * cpu_chain_sync at the end of the bracket advances the clock to its
     * t1, so without this the interval preceding t0 is charged to nobody. */
    cpu_charge(CPU_DOMAIN, measure_time());
    const double child0_drift = CPU_ChildCharged;
    double t_drift_start = my_second(), t_mergesplit=0, t_rearrange=0, t_drift_loop=0, t_treefree=0, t_boxwrap=0, t_barrier=0;
    if((All.Ti_Current > All.TimeBegin)&&(do_particle_mergesplit_key==1))
    {
        LEDGER_STEP("pre_merge_split");
        merge_and_split_particles();
        LEDGER_STEP("post_merge_split");
    }
    /* Release kept neighbour indexes immediately after merge_and_split_particles (which can
     * reuse the standing gas SIDX) and unconditionally before rearrange/decomposition allocations. */
    gpu_step_sidx_invalidate_full();
    t_mergesplit = timediff(t_drift_start, my_second());
    double t_tmp = my_second();
    rearrange_particle_sequence(1, false, prefer_host_rearrange); /* must be called after merge_and_split_particles, and should always be called before new domains are built; the tree is freed below */
    t_rearrange = timediff(t_tmp, my_second());

    UseAllParticles = UseAllTimeBins;

    t_tmp = my_second();
    if(All.Ti_Current != 0) {
        drift_particles_batch(NULL, NumPart, All.Ti_Current);
    }
    gizmo_exit_bad_stop_if_requested("domain:drift");
    gizmo_mark_kernel_radius_dirty_range(0, NumPart);
    t_drift_loop = timediff(t_tmp, my_second());
    /* The merge/split, the reordering and the drift above are what this row is
     * named for.  What follows -- freeing the tree, resizing particle storage,
     * wrapping the box -- is decomposition work, so the row closes here rather
     * than swallowing it. */
    cpu_charge(CPU_DRIFT, cpu_minus_children(timediff(t_drift_start, my_second()), child0_drift));
    cpu_chain_sync(my_second());
    const double t_dom_rest = my_second();
    const double child0_dom_rest = CPU_ChildCharged;

    t_tmp = my_second();
    /* Logically retire the tree while retaining its SharedSpace buffers for the
     * immediate rebuild after decomposition; resize_particle_storage() below
     * physically releases any retained pool before migrating capacities. */
    force_tree_retire_for_repartition();
    domain_free();
    t_treefree = timediff(t_tmp, my_second());

    /* A restart that raised the particle capacity -- because the parameter file asked for it, or
     * because the run has grown since it started -- has been running on the writer's MaxPart so the
     * serialized tree payload stayed readable (see restart.cc).  The tree is freed just above, so
     * the new value can take effect now. */
    if(old_MaxPart) {All.MaxPart = new_MaxPart; old_MaxPart = 0;}   /* restores a capacity the storage
                                                                       was already allocated with, so it
                                                                       is not a capacity change */

    /* The one point in a step where the particle capacity may be raised or lowered freely: the tree
     * is down, no ghosts are imported, and the active list has not been rebuilt. */
    // This decomposition reconstructs the lists after exchange and ordering.
    step_discard_timebins_for_layout_change();
    const double capacity_begin = time_startup ? my_second() : 0;
    if(resize_particle_storage_at_domain_boundary(domain_target_particle_capacity()) == 0) {
        ghost_reset_epoch_high_water();   /* the window this decision consumed ends here */
        /* Refused splits are answered only if the capacity now in force could actually take them,
         * under the very predicate that refused them.  A capacity that did not move answers
         * nothing, so the demand survives to the next boundary rather than being forgotten here. */
        const int unmet_now = gizmo_get_unmet_split_demand();
        /* Written exactly as the refusal writes it, truncation included, and against the gas
         * capacity too: a test that is a fraction more generous than the one that refused would
         * clear a demand the next step still cannot meet. */
        const int room     = (int)(REDUC_FAC_FOR_MEMORY_IN_DOMAIN * All.MaxPart);
        const int room_gas = (All.MaxPartGas > 0) ? (int)(REDUC_FAC_FOR_MEMORY_IN_DOMAIN * All.MaxPartGas) : room;
        const int wanted   = NumPart + unmet_now + 1;
        if(unmet_now == 0 || (wanted < room && wanted < room_gas))
          {gizmo_reset_unmet_split_demand();}
    }

    const double capacity_s = time_startup ? timediff(capacity_begin, my_second()) : 0;

#ifdef RANDOMIZE_GRAVTREE_PERIODIC
    /* Draw the frame this decomposition will key against.  Here because the tree is down and no
       ghosts are imported, so nothing holds a coordinate that would be left behind, and because
       the wrapping and the keys that follow are what the moved coordinates have to reach.  Group
       finding runs decompositions of its own and passes UseAllTimeBins=1: those must not move the
       frame, since their catalogues do not go through the un-shift on output.  Group finding is
       translation-invariant anyway, so the frame in force serves it. */
    if(UseAllTimeBins == 0) {domain_apply_random_shift();}
#endif

#ifdef BOX_PERIODIC
    t_tmp = my_second();
    do_box_wrapping();		/* map the particles back onto the box */
    t_boxwrap = timediff(t_tmp, my_second());
#endif

    t_tmp = my_second();
    /* This poll is itself an all-rank reduction, so it synchronizes exactly like the barrier it
     * replaces and drains anything the storage resize above (or any earlier phase) asked to stop
     * for, without adding a collective to the step. */
    gizmo_exit_bad_stop_if_requested("domain:particle_capacity");
    t_barrier = timediff(t_tmp, my_second());
    const double t_drift_end = my_second();
    double t_drift_total = cpu_minus_children(timediff(t_dom_rest, t_drift_end), child0_dom_rest);
    cpu_charge(CPU_DOMAIN, t_drift_total);
    cpu_chain_sync(t_drift_end);
    if(ThisTask == 0) {
        printf("  domain_Decomp drift breakdown: mergesplit=%.4f rearrange=%.4f drift_loop=%.4f treefree=%.4f boxwrap=%.4f barrier=%.4f total=%.4f\n",
               t_mergesplit, t_rearrange, t_drift_loop, t_treefree, t_boxwrap, t_barrier, t_drift_total);
    }
    
    TreeReconstructFlag = 1;	/* ensures that new tree will be constructed */

    /* The particle load moves during a run, so revisit the granularity here -- the only point
     * where the old domain arrays are already freed and the new ones are not yet allocated, so the
     * count and the arrays it sizes can never disagree.  Suspended while a layout is parked, and
     * never reached by the lightweight repartition, which reuses the existing arrays. */
    if(!domain_layout_parked)
      {
        int lowered_by_leaf_request = 0;
        const int segments_wanted = domain_segments_per_rank_for_particles(All.TotNumPart, &lowered_by_leaf_request);
        if(segments_wanted != All.DomainSegmentsPerRank)
          {
            PRINT_STATUS(" ..domain segments per rank: %d -> %d (%lld particles over %d ranks%s)",
                         All.DomainSegmentsPerRank, segments_wanted, (long long) All.TotNumPart, NTask,
                         lowered_by_leaf_request ? "; top-leaf request lowered by DOMAIN_MAX_REQUESTED_TOPLEAVES" : "");
            All.DomainSegmentsPerRank = segments_wanted;
          }
      }

    PRINT_STATUS("Domain decomposition building... (presently allocated=%g MB)", AllocatedBytes / (1024.0 * 1024.0));
    t0 = my_second();

    do
    {
      domain_allocate();

      all_bytes = 0;

      Key = (peanokey *) mymalloc("domain_key", bytes = (sizeof(peanokey) * All.MaxPart));
      all_bytes += bytes;

      toGo = (int *) mymalloc("toGo", bytes = (sizeof(int) * NTask));
      all_bytes += bytes;
      toGoGas = (int *) mymalloc("toGoGas", bytes = (sizeof(int) * NTask));
      all_bytes += bytes;
      toGet = (int *) mymalloc("toGet", bytes = (sizeof(int) * NTask));
      all_bytes += bytes;
      toGetGas = (int *) mymalloc("toGetGas", bytes = (sizeof(int) * NTask));
      all_bytes += bytes;
      list_NumPart = (int *) mymalloc("list_NumPart", bytes = (sizeof(int) * NTask));
      all_bytes += bytes;
      list_N_gas = (int *) mymalloc("list_N_gas", bytes = (sizeof(int) * NTask));
      all_bytes += bytes;
      list_MaxPart = (int *) mymalloc("list_MaxPart", bytes = (sizeof(int) * NTask));
      all_bytes += bytes;
      list_MaxPartGas = (int *) mymalloc("list_MaxPartGas", bytes = (sizeof(int) * NTask));
      all_bytes += bytes;
      list_load = (int *) mymalloc("list_load", bytes = (sizeof(int) * NTask));
      all_bytes += bytes;
      list_loadgas = (int *) mymalloc("list_loadgas", bytes = (sizeof(int) * NTask));
      all_bytes += bytes;
      list_work = (double *) mymalloc("list_work", bytes = (sizeof(double) * NTask));
      all_bytes += bytes;
      list_workgas = (double *) mymalloc("list_workgas", bytes = (sizeof(double) * NTask));
      all_bytes += bytes;
      domainWork = (float *) mymalloc("domainWork", bytes = (MaxTopNodes * sizeof(float)));
      all_bytes += bytes;
      domainWorkGas = (float *) mymalloc("domainWorkGas", bytes = (MaxTopNodes * sizeof(float)));
      all_bytes += bytes;
      domainCount = (int *) mymalloc("domainCount", bytes = (MaxTopNodes * sizeof(int)));
      all_bytes += bytes;
      domainCountGas = (int *) mymalloc("domainCountGas", bytes = (MaxTopNodes * sizeof(int)));
      all_bytes += bytes;

      topNodes = (struct local_topnode_data *) mymalloc("topNodes", bytes =
							(MaxTopNodes * sizeof(struct local_topnode_data)));
      all_bytes += bytes;

	  PRINT_STATUS(" ..using %g MB of temporary storage for domain decomposition... (presently allocated=%g MB)",all_bytes / (1024.0 * 1024.0), AllocatedBytes / (1024.0 * 1024.0));

      domain_compute_local_caps(1);	/* sets DomainMaxPartLocal/DomainMaxGasLocal; reports the ghost-headroom reduction */

      report_memory_usage(&HighMark_domain, "DOMAIN");

      ret = domain_decompose();
        
      /* copy what we need for the topnodes */
      for(i = 0; i < NTopnodes; i++)
      {
          TopNodes[i].StartKey = topNodes[i].StartKey;
          TopNodes[i].Size = topNodes[i].Size;
          TopNodes[i].Daughter = topNodes[i].Daughter;
          TopNodes[i].Leaf = topNodes[i].Leaf;
      }
      gpu_peano_walk_mark_topnodes_dirty();
      gpu_domain_topnodes_invalidate();

      myfree(topNodes);
      topNodes = NULL;

      myfree(domainCountGas);
      myfree(domainCount);
      myfree(domainWorkGas);
      myfree(domainWork);
      myfree(list_workgas);
      myfree(list_work);
      myfree(list_loadgas);
      myfree(list_load);
      myfree(list_MaxPartGas);
      myfree(list_MaxPart);
      myfree(list_N_gas);
      myfree(list_NumPart);
      myfree(toGetGas);
      myfree(toGet);
      myfree(toGoGas);
      myfree(toGo);

      MPI_Allreduce(&ret, &retsum, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
      if(retsum)
      {
        myfree(Key);
        domain_free();

        if(ThisTask == 0) {printf("Increasing TopNodeAllocFactor=%g  ", All.TopNodeAllocFactor);}

        All.TopNodeAllocFactor *= 1.3;

        PRINT_STATUS("..new value=%g", All.TopNodeAllocFactor);
        double topnode_limit = 1000;
#if (NUMDIMS < 3)
        topnode_limit = 100000; /* 1D/2D problems need many more top nodes because the 3D Peano-Hilbert decomposition wastes refinement on degenerate dimensions */
#endif
        /* Symmetric (follows MPI_Allreduce(&ret,&retsum); All.TopNodeAllocFactor
         * grows identically on every rank). Key + domain are already freed above,
         * so a break would use-after-free below -- soft bad-stop + an immediate
         * all-rank poll drains here before any continuation on freed domain state. */
        if(All.TopNodeAllocFactor > topnode_limit) {printf("something seems to be going seriously wrong here. Stopping.\n"); fflush(stdout); endrun(90000010); gizmo_exit_bad_stop_if_requested("domain:topnode_alloc_factor");}
      }
    }
    while(retsum);

    t1 = my_second();
    const double startup_build_s = time_startup ? timediff(t0, t1) : 0;

    PRINT_STATUS(" ..domain decomposition done. (took %g sec)", timediff(t0, t1));
    domain_records_drop();
    domain_dest_forget();
    gpu_domain_retire_full();    /* retain bounded device scratch across decompositions, release large pinned send slabs */
    cpu_charge(CPU_DOMAIN, measure_time());

    /* Per-rank particle-type validation. A bad type must not continue into
     * peano_hilbert_order / topnode compaction / tree alloc below, so soft
     * bad-stop on the first offender and poll AFTER the loop -- all ranks call
     * the poll (one domain-phase Allreduce on the clean path). */
    int first_bad_type = NumPart;
    const int type_check_on_device = gpu_domain_first_bad_type(NumPart, &first_bad_type);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(min:first_bad_type) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, NumPart))
#endif
    for(i = 0; i < (type_check_on_device ? 0 : NumPart); i++) {
        if(P[i].Type > 5 || P[i].Type < 0) {
            if(i < first_bad_type) {first_bad_type = i;}
        }
    }
    if(first_bad_type < NumPart) {
        printf("task=%d:  P[i=%d].Type=%d\n", ThisTask, first_bad_type, P[first_bad_type].Type);
        endrun(90000011);
    }
    gizmo_exit_bad_stop_if_requested("domain:particle_type_check");

    const double startup_order_begin = time_startup ? my_second() : 0;
    int particles_ordered = 0, peano_on_host = 0;   /* peano_on_host: the reorder read/moved P[] on the host */
#ifdef SUBFIND
    if(GrNr < 0)			/* we don't do it when SUBFIND is executed for a certain group */
#endif
    /* Order the particles, or let this call ride the cadence. Passing over the reorder is safe: every
     * consumer of Key[] rebuilds it from P[].Pos before reading it, P/CellP/ChimesGasVars move together
     * or not at all, and the domain assignment is key-to-leaf and so independent of the order the
     * particles sit in. What the ordering buys is locality for the SFC tiles and the tree build, which
     * decays with particle exchange rather than with any one decomposition, so it is re-established on
     * a bounded interval of decompositions instead of on each one. */
    {
        if(!allow_peano_order_cadence || DomainCallsSincePeanoOrder >= MAX_DOMAIN_CALLS_BETWEEN_PEANO_ORDERS)
          {
            particles_ordered = peano_hilbert_order(&peano_on_host); DomainCallsSincePeanoOrder = 0;
            gizmo_exit_bad_stop_if_requested("domain:peano_order"); /* all ranks: drain a device reorder failure (-1) before the tree */
          }
        else
          {DomainCallsSincePeanoOrder++;}
    }
    const double startup_order_s = time_startup ? timediff(startup_order_begin, my_second()) : 0;
    cpu_charge(CPU_PEANO, measure_time());
    mg_free_kept_amg_hierarchy(1); /* every task is here: a reorder frees it before the tree is built */

  LightRepartitionCount = 0; /* reset counter: top tree is fresh */
  ConsecutiveNonCand1Light = 0;

  /* Reserve host key storage for the lightweight fallback. The next call recomputes all keys. */
  if(PersistentKeySize < All.MaxPart) {
      peanokey *next_key = (peanokey *) malloc((size_t) All.MaxPart * sizeof(peanokey));
      if(next_key) {
          if(PersistentKey) {free(PersistentKey);}
          PersistentKey = next_key;
          PersistentKeySize = All.MaxPart;
      }
  }

  myfree(Key);
  memmove(TopNodes + NTopnodes, DomainTask, NTopnodes * sizeof(int));
  TopNodes = (struct topnode_data *) myrealloc(TopNodes, bytes = (NTopnodes * sizeof(struct topnode_data) + NTopnodes * sizeof(int)));
  PRINT_STATUS(" ..freed %g MByte in top-level domain structure", (MaxTopNodes - NTopnodes) * sizeof(struct topnode_data) / (1024.0 * 1024.0));
  DomainTask = (int *) (TopNodes + NTopnodes);
  const double startup_tree_begin = time_startup ? my_second() : 0;
  force_treeallocate(domain_tree_maxnodes(), All.MaxPartExpandable, -1, (UseAllTimeBins == 0) ? force_tree_remembered_foreign_slots() : 0);   /* group finding gets none */
  gizmo_exit_bad_stop_if_requested("domain:treeallocate"); /* drain a tree-alloc UVM OOM (all-rank) before any tree use */
  const double startup_timebins_begin = time_startup ? my_second() : 0;
  wakeup_sidecar_invalidate();      /* particle slots changed; the device time-bin rebuild can refresh the sidecar */
  reconstruct_timebins(peano_on_host && !gizmo_particle_storage_is_device_resident());
  gpu_particles_arena_invalidate(); /* P[] reordered across ranks; arena stale */
  const double startup_publish_begin = time_startup ? my_second() : 0;
  domain_particle_layout_changed("domain_Decomposition", particles_ordered);
  step_timebin_layout_published();
  const double startup_publish_end = time_startup ? my_second() : 0;
  gpu_domain_retire_light();   /* post-exchange ordering and timebins can reuse scratch */
  report_memory_ledger_on_growth("post-domain");  /* memory peak (persistent + tree); collective; prints only on growth */
  if(time_startup)
    {
      const auto &d = g_domain_phase_diag;
      printf(" ..domain startup phases (rank 0, s): wall=%.4f entry=%.4f drift=%.4f capacity=%.4f stop_vote=%.4f "
             "build=%.4f [cost=%.4f top=%.4f sum=%.4f split=%.4f exch=%.4f] "
             "order=%.4f tree=%.4f timebins=%.4f publish_prefetch=%.4f ledger=%.4f direct_rounds=%llu\n",
             timediff(startup_begin, my_second()), timediff(startup_begin, t_drift_start),
             timediff(t_drift_start, t_drift_end) - timediff(t_dom_rest, t_drift_end),
             capacity_s, t_barrier, startup_build_s, d.cost - startup_phases.cost,
             d.toptree - startup_phases.toptree, d.sumcost - startup_phases.sumcost,
             d.split - startup_phases.split, d.exch - startup_phases.exch, startup_order_s,
             timediff(startup_tree_begin, startup_timebins_begin), timediff(startup_timebins_begin, startup_publish_begin),
             timediff(startup_publish_begin, startup_publish_end), timediff(startup_publish_end, my_second()),
             d.direct_rounds - startup_phases.direct_rounds);
    }
  DomainExtentOutgrownLocal = 0;   /* the extent was just re-measured around every particle */
#if (DOMAIN_TIMEBINS == 1)
  (void) preserve_work_history;
  if(UseAllTimeBins == 0) {domain_reset_work_history();}  /* group-finding decompositions do not consume it */
#else
  if(UseAllTimeBins == 0 && !preserve_work_history) {domain_reset_work_history(0, DOMAIN_WORK_HISTORY_DECAY);}
#endif
}


/*! Lightweight domain repartition: reuses the existing top-tree structure and Peano-Hilbert keys,
 *  recomputing particle costs, re-splitting, and exchanging particles that changed domain, while
 *  preserving periodic local Peano-Hilbert reordering on the MAX_DOMAIN_CALLS_BETWEEN_PEANO_ORDERS cadence.
 *  Skips top-tree building/combining and avoids expensive MPI tree combination. */
/*! do_particle_mergesplit_key carries the same meaning as in domain_Decomposition: whether this call
    is also the step's refinement pass.  It is 0 when the repartition is being used only to restore
    geometric particle ownership -- a tree rebuild whose particles have drifted into top-leaves owned
    by other tasks needs their ownership back, but must not refine the fluid a second time in the
    same step. */
/* Single-source-of-truth builder for GPU leaf-costing parameters shared by the segment cand1-first
 * fast path and domain_sumCost_impl(), guaranteeing identical kernel inputs across fast-path and fallback. */
static void domain_fill_gpu_sumcost_params(struct GpuDomainSumCostParams &sp,
                                           int nsub_alloc, int add_sub_to_wk,
                                           int ncool_alloc, int add_cool_to_wk,
                                           int ngrav_alloc,
                                           int ntb, const int *last_k_for_bin)
{
    sp = {};
    sp.n = NumPart;
    sp.n_topnodes = NTopnodes;
    sp.n_topleaves = NTopleaves;
    sp.prepay = g_domain_gpu_light_prepay;
#ifdef SUBFIND
    sp.grnr = GrNr;
#else
    sp.grnr = -1;
#endif
    sp.active_timebin_mask = g_domain_gpu_light_active_mask;
    sp.inv_grav_total = g_domain_gpu_light_inv_grav;
    sp.inv_hydro_total = g_domain_gpu_light_inv_hydro;
    sp.stellar_prior_scale = domain_stellar_prior_scale;
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    sp.subcycle_norm_factor = SubcycleWorkNormFactor;
    sp.subcycle_ref_bin = SubcycleWorkRefBin;
    sp.n_sub_bands = nsub_alloc;
#if !(DOMAIN_TIMEBINS == 1)
    sp.n_sub_total_bands = (nsub_alloc > 1) ? NumSubcycleTotalBands : nsub_alloc;
    sp.sub_band_for_bin = (nsub_alloc > 1) ? SubcycleBandForBin : NULL;
    sp.sub_hi_band_for_bin = (nsub_alloc > 1 && NumSubcycleHiBands > 0) ? SubcycleHiBandForBin : NULL;
    sp.add_subcycle_to_work = add_sub_to_wk;
#else
    (void) add_sub_to_wk;
    sp.n_sub_total_bands = nsub_alloc;
    sp.sub_band_for_bin = NULL;
    sp.sub_hi_band_for_bin = NULL;
    sp.add_subcycle_to_work = 0;
#endif
#else
    (void) nsub_alloc; (void) add_sub_to_wk;
    sp.subcycle_norm_factor = 0.0;
    sp.subcycle_ref_bin = -1;
    sp.n_sub_bands = 0;
    sp.n_sub_total_bands = 0;
    sp.sub_band_for_bin = NULL;
    sp.sub_hi_band_for_bin = NULL;
    sp.add_subcycle_to_work = 0;
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
    sp.cooling_norm_factor = (ncool_alloc > 0) ? CoolingWorkNormFactor : 0.0;
    sp.cooling_ref_bin = GasWorkRefBin;
    sp.n_cool_bands = ncool_alloc;
    sp.cool_band_for_bin = (ncool_alloc > 0) ? CoolingBandForBin : NULL;
    sp.add_cooling_to_work = add_cool_to_wk;
#else
    (void) ncool_alloc; (void) add_cool_to_wk;
    sp.cooling_norm_factor = 0.0;
    sp.cooling_ref_bin = -1;
    sp.n_cool_bands = 0;
    sp.cool_band_for_bin = NULL;
    sp.add_cooling_to_work = 0;
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
    sp.n_grav_bands = ngrav_alloc;
    sp.grav_band_for_bin = (ngrav_alloc > 0) ? GravBandForBin : NULL;
#else
    (void) ngrav_alloc;
    sp.n_grav_bands = 0;
    sp.grav_band_for_bin = NULL;
#endif
#if (DOMAIN_TIMEBINS == 1)
    sp.ntb = ntb;
    sp.last_k_for_bin = last_k_for_bin;
#else
    (void) ntb; (void) last_k_for_bin;
    sp.ntb = 0;
    sp.last_k_for_bin = NULL;
#endif
}

void domain_Decomposition_light(int UseAllTimeBins, int do_particle_mergesplit_key, bool preserve_work_history)
{
    /* fall back to full decomposition if persistent state is not available, or if
       too many consecutive lightweight repartitions have occurred (top tree may be stale);
       checked before the precondition poll so fallback does not run domain:precondition twice */
    /* Try transactional growth before the collective light-vs-full decision so a
       rank-local OOM can never split the MPI collective sequence or leave Key==NULL. */
    if(PersistentKeySize < All.MaxPart) {
        peanokey *next_key = (peanokey *) malloc((size_t) All.MaxPart * sizeof(peanokey));
        if(next_key) {
            if(PersistentKey) {free(PersistentKey);}
            PersistentKey = next_key;
            PersistentKeySize = All.MaxPart;
        }
    }
    constexpr int    kZeroChurnMaxConsec      = 6;
    constexpr double kZeroChurnIncumbentImbal = 1.07;
    constexpr double kZeroChurnMaxImbal       = 1.10;
    /* Drain layout guards BEFORE the fused entry collective so any live-pool violation
     * or deferred controlled stop is polled together with can_light and (when mergesplit
     * is skipped) the zero-churn maintenance vote in ONE MPI_Allreduce. */
    (void) ghost_require_no_live_pool_for_layout_change("domain_Decomposition_light");
    particle_arena::layout_drain("domain_Decomposition_light");
    gizmo_stop_poll_local_drains();
    const int pre_ms_numpart = NumPart;
    const uint64_t pre_ms_rearrange_epoch = let_unverified_rearrange_epoch();
    const int pre_ms_has_nominal_lens = gpu_topology_has_nominal_lens(pre_ms_numpart, Numnodestree, force_treebuild_generation());
    const bool will_run_mergesplit = ((All.Ti_Current > All.TimeBegin) && (do_particle_mergesplit_key == 1));
    int can_light_local = (PersistentKey && PersistentKeySize >= All.MaxPart
                           && domain_allocated_flag
                           && LightRepartitionCount < MAX_LIGHT_REPARTITIONS
                           && ConsecutiveNonCand1Light < MAX_CONSECUTIVE_NON_CAND1_LIGHT) ? 1 : 0;
    int zc_maint_pre = 1;
    if(!will_run_mergesplit) {
        const int kZeroChurnMaxMergeSplitOps = gpu_domain_device_storage_active() ? 65536 : 0;
        zc_maint_pre = (UseAllTimeBins == 0 && !preserve_work_history
                        && force_tree_global_topology_valid()
                        && pre_ms_rearrange_epoch == 0ULL
                        && pre_ms_has_nominal_lens
                        && (DomainCallsSincePeanoOrder + 1) < MAX_DOMAIN_CALLS_BETWEEN_PEANO_ORDERS
                        && g_consecutive_zero_churn_light < kZeroChurnMaxConsec
                        && merge_split_last_zc_eligible(kZeroChurnMaxMergeSplitOps)) ? 1 : 0;
#ifdef GALSF
        if(Stars_converted != 0) {zc_maint_pre = 0;}
#endif
#if defined(GRAIN_FLUID) && defined(GRAIN_FLUID_PROMOTION)
        if(Grains_promoted != 0) {zc_maint_pre = 0;}
#endif
#if defined(OTH_P0_SCOREBOARD) && defined(OTH_B0_CENSUS)
        zc_maint_pre = 0;
#endif
    }
    int entry_loc[3] = {can_light_local, (gizmo_controlled_stop_local_reason() == NULL) ? 1 : 0, zc_maint_pre};
    int entry_all[3] = {0, 0, 0};
    MPI_Allreduce(entry_loc, entry_all, 3, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if(entry_all[1] == 0) {
        gizmo_exit_bad_stop_if_requested("domain:precondition");
        return;
    }
    if(!entry_all[0]) {domain_Decomposition(UseAllTimeBins, 0, do_particle_mergesplit_key, 1, false, preserve_work_history); return;}
    g_domain_light_last_skipped_migration = 0;
    int i; double t0, t1;
    int light_host_touched_particles = 0;
    LightRepartitionCount++;
    DomainCallsSincePeanoOrder++; /* a repartition exchanges particles, so it decays the ordering just as a full decomposition does */

    /* Close the measure_time chain BEFORE this bracket's own t0. The
     * cpu_chain_sync at the end of the bracket advances the clock to its
     * t1, so without this the interval preceding t0 is charged to nobody. */
    cpu_charge(CPU_DOMAIN, measure_time());
    const double child0_light = CPU_ChildCharged;
    double t_light_start = my_second(), t_light_mergesplit=0, t_light_rearrange=0, t_light_drift=0, t_light_boxwrap=0;
#if defined(OTH_P0_SCOREBOARD) && defined(OTH_B0_CENSUS)
    b0_begin_light();
#endif
    if(will_run_mergesplit)
    {
#if defined(OTH_P0_SCOREBOARD) && defined(OTH_B0_CENSUS)
        const int pre_split_count = NumPart;
#endif
        LEDGER_STEP("pre_merge_split");
        merge_and_split_particles();
        LEDGER_STEP("post_merge_split");
#if defined(OTH_P0_SCOREBOARD) && defined(OTH_B0_CENSUS)
        b0_note_split_births(pre_split_count, NumPart + Gas_split);
#endif
    }
    t_light_mergesplit = timediff(t_light_start, my_second());
    double t_tmp_light = my_second();
    int rearrange_changed = 1;
    int zc_maintain_tree_all = 0;
    int zc_summary_ok = 0;
    ZcRearrangeSummary zc_summary;
    zc_summary.pre_ms_npart = pre_ms_numpart;
    if(!will_run_mergesplit)
    {
        zc_maintain_tree_all = entry_all[2];
    }
    else
    {
        const int kZeroChurnMaxMergeSplitOps = gpu_domain_device_storage_active() ? 65536 : 0;
        int zc_maint_loc = (UseAllTimeBins == 0 && !preserve_work_history
                            && force_tree_global_topology_valid()
                            && pre_ms_rearrange_epoch == 0ULL
                            && pre_ms_has_nominal_lens
                            && DomainCallsSincePeanoOrder < MAX_DOMAIN_CALLS_BETWEEN_PEANO_ORDERS
                            && g_consecutive_zero_churn_light < kZeroChurnMaxConsec
                            && merge_split_last_zc_eligible(kZeroChurnMaxMergeSplitOps)) ? 1 : 0;
#ifdef GALSF
        if(Stars_converted != 0) {zc_maint_loc = 0;}
#endif
#if defined(GRAIN_FLUID) && defined(GRAIN_FLUID_PROMOTION)
        if(Grains_promoted != 0) {zc_maint_loc = 0;}
#endif
#if defined(OTH_P0_SCOREBOARD) && defined(OTH_B0_CENSUS)
        zc_maint_loc = 0;
#endif
        MPI_Allreduce(&zc_maint_loc, &zc_maintain_tree_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    }
    if(zc_maintain_tree_all)
    {
        const int split_ins_ok = merge_split_insert_splits_into_tree(
            &zc_summary.split_parents, &zc_summary.split_daughters,
            &zc_summary.split_parent_nodes, &zc_summary.dirty_parents);
        rearrange_particle_sequence(0, false, false, &rearrange_changed, &zc_summary);
        zc_summary_ok = (split_ins_ok && zc_summary.ok) ? 1 : 0;
    }
    else
    {
        rearrange_particle_sequence(1, false, false, &rearrange_changed); /* must be called after merge_and_split_particles */
    }
    t_light_rearrange = timediff(t_tmp_light, my_second());
    UseAllParticles = UseAllTimeBins;

    double t_tmp2 = my_second();
    drift_particles_batch(NULL, NumPart, All.Ti_Current);
    gizmo_mark_kernel_radius_dirty_range(0, NumPart);
    t_light_drift = timediff(t_tmp2, my_second());

    long long n_wrapped_local = 0;
#ifdef BOX_PERIODIC
    t_tmp2 = my_second();
    if(gizmo_controlled_stop_local_reason() == NULL) {
        do_box_wrapping(true, &n_wrapped_local);
    }
    t_light_boxwrap = timediff(t_tmp2, my_second());
#endif

    const double t_light_end = my_second();
    double t_light_total = cpu_minus_children(timediff(t_light_start, t_light_end), child0_light);
    cpu_charge(CPU_DRIFT, t_light_total);
    cpu_chain_sync(t_light_end);
    PRINT_STATUS("  domain_light drift breakdown: mergesplit=%.4f rearrange=%.4f drift_loop=%.4f boxwrap=%.4f total=%.4f",
                 t_light_mergesplit, t_light_rearrange, t_light_drift, t_light_boxwrap, t_light_total);

    /* Grow PersistentKey BEFORE the fused extent+keys pass so any local realloc failure is
     * reduced alongside extent_outgrown, stop state, wrap flag, gas bin counts, and zc_inc_loc. */
    int key_grow_failed = 0;
    if(PersistentKeySize < All.MaxPart) {
        peanokey *next_key = (peanokey *) malloc((size_t) All.MaxPart * sizeof(peanokey));
        if(next_key) {
            if(PersistentKey) {free(PersistentKey);}
            PersistentKey = next_key;
            PersistentKeySize = All.MaxPart;
        } else {
            key_grow_failed = 1;
        }
    }

    int extent_outgrown_local = 0;
    bool fused_keys_built_device = false;
#if !(defined(OTH_P0_SCOREBOARD) && defined(OTH_B0_CENSUS))
    const bool allow_fused_dev_keys = (gizmo_controlled_stop_local_reason() == NULL) && !key_grow_failed
#ifdef SUBFIND
                                      && (GrNr < 0)
#endif
                                      ;
    if(allow_fused_dev_keys && gpu_domain_build_keys_and_check_extent(NumPart, &extent_outgrown_local))
    {
        fused_keys_built_device = (extent_outgrown_local == 0);
    }
    else
#endif
    if(gpu_domain_extent_outgrown(NumPart, &extent_outgrown_local)) {}   /* on the device, where the positions live */
    else if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, NumPart))
    {   /* on all threads: only whether any particle fails the test matters, so there is no early exit to keep */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:extent_outgrown_local)
#endif
        for(int k = 0; k < NumPart; k++)
        {
            if(position_outside_domain_extent(P[k].Pos[0], P[k].Pos[1], P[k].Pos[2], DomainCorner[0], DomainCorner[1], DomainCorner[2], DomainLen))
                {extent_outgrown_local = 1;}
        }
    }
    else
    {
        for(i = 0; i < NumPart; i++)
        {
            if(position_outside_domain_extent(P[i].Pos[0], P[i].Pos[1], P[i].Pos[2], DomainCorner[0], DomainCorner[1], DomainCorner[2], DomainLen))
                {extent_outgrown_local = 1; break;}
        }
    }

    static int g_consecutive_incumbent_bypass = 0;
    /* Fused post-drift/boxwrap collective: combines local async drains + stop poll,
     * extent/key-grow/wrap flags, pre-wrap zero-churn eligibility, and gas timebin counts. */
    gizmo_stop_poll_local_drains();
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) || defined(DOMAIN_COOLING_WORK_BALANCED)
    constexpr int kLightC3GasLen = TIMEBINS;
#else
    constexpr int kLightC3GasLen = 0;
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
    constexpr int kLightC3AllOff = 5 + kLightC3GasLen;
    constexpr int kLightC3AllLen = TIMEBINS;
#else
    constexpr int kLightC3AllLen = 0;
#endif
    constexpr int kLightC3Len = 5 + kLightC3GasLen + kLightC3AllLen;
    long long c3_pack[kLightC3Len];
    c3_pack[0] = (gizmo_controlled_stop_local_reason() != NULL) ? 1LL : 0LL;
    c3_pack[1] = extent_outgrown_local ? 1LL : 0LL;
    c3_pack[2] = key_grow_failed ? 1LL : 0LL;
    c3_pack[3] = (n_wrapped_local > 0) ? 1LL : 0LL;
#if !(defined(OTH_P0_SCOREBOARD) && defined(OTH_B0_CENSUS))
    const int zc_inc_loc_pre_wrap = (UseAllTimeBins == 0 && !preserve_work_history
                                     && force_tree_global_topology_valid()
                                     && DomainCallsSincePeanoOrder < MAX_DOMAIN_CALLS_BETWEEN_PEANO_ORDERS
                                     && g_consecutive_zero_churn_light < kZeroChurnMaxConsec
                                     && g_consecutive_incumbent_bypass < kZeroChurnMaxConsec
                                     && (!rearrange_changed || (zc_maintain_tree_all && zc_summary_ok))) ? 1 : 0;
    c3_pack[4] = zc_inc_loc_pre_wrap ? 0LL : 1LL;
#else
    c3_pack[4] = 1LL;
#endif
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) || defined(DOMAIN_COOLING_WORK_BALANCED)
    for(int b = 0; b < TIMEBINS; b++) {c3_pack[5 + b] = (long long) TimeBinCountGas[b];}
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
    for(int b = 0; b < TIMEBINS; b++) {c3_pack[kLightC3AllOff + b] = (long long) TimeBinCount[b];}
#endif
    MPI_Allreduce(MPI_IN_PLACE, c3_pack, kLightC3Len, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    if(c3_pack[0] > 0LL) {
        if(fused_keys_built_device) {gpu_domain_invalidate_keys();}
        gizmo_exit_bad_stop_if_requested("domain:light_boxwrap");
    }
    const int any_wrapped_global = (c3_pack[3] > 0LL) ? 1 : 0;
    const int zc_incumbent_elig_all_fused = (c3_pack[4] == 0LL && !any_wrapped_global) ? 1 : 0;
    if(c3_pack[1] > 0LL || c3_pack[2] > 0LL)
    {
        if(fused_keys_built_device) {gpu_domain_invalidate_keys();}
        if(rearrange_changed && zc_maintain_tree_all) {
            let_invalidate_direct_refresh();
            gpu_topology_forget_nominal_lens();
        }
        if(ThisTask == 0 && c3_pack[1] > 0LL) {printf("Domain: the particles have moved outside the bounds the domain was built on, so the Peano keys the lightweight repartition reuses are no longer valid there; forcing a full decomposition. If this fires often, widen the margin domain_findExtent() puts around the particles.\n"); fflush(stdout);}
        /* This call re-measures the extent and rebuilds the top tree from it.  Merging and
           splitting is skipped either way: if this call was asked for it, that pass already ran at
           the top of this routine and running it twice in one step would refine twice; if it was
           not, the caller does not want it at all. */
        domain_Decomposition(UseAllTimeBins, 0, 0, 1, false, preserve_work_history);
        return;
    }

    PRINT_STATUS("Domain decomposition (lightweight)...");
    t0 = my_second();
    double t_dl_k0 = t0, t_dl_keys = 0, t_dl_costs = 0, t_dl_sum = 0, t_dl_split = 0, t_dl_exch = 0;
    long long dl_togo_local = 0;

    /* Tree retirement & SRM/SIDX invalidation are deferred until after fast_cand1 so a
     * zero-churn light repartition (0 moved segments, <1% crossers, 0 wraps, 0 rearranges)
     * can skip domain_exchange and preserve the standing tree topology for an exact refit. */

    int multipledomains = All.DomainSegmentsPerRank;

    /* PersistentKey was already transactionally grown & collectively verified >= All.MaxPart above. */

    /* recompute keys for particles that may have drifted across cell boundaries */
    Key = PersistentKey; /* reuse persistent key storage directly */
    domain_keys_host_read = false;
    if(fused_keys_built_device)
    {
        domain_keys_device_only = true;
    }
    else
    {
#if defined(OTH_P0_SCOREBOARD) && defined(OTH_B0_CENSUS)
    if(!gpu_domain_peano_keys(Key, NumPart))
#else
#ifdef SUBFIND
    const bool keys_ready = (GrNr < 0) ? (domain_keys_device_only = gpu_domain_build_keys(NumPart))
                                        : gpu_domain_peano_keys(Key, NumPart);
#else
    const bool keys_ready = (domain_keys_device_only = gpu_domain_build_keys(NumPart));
#endif
    if(!keys_ready)
#endif
    {
        light_host_touched_particles = 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, NumPart))
#endif
        for(int k = 0; k < NumPart; k++)
        {
            Key[k] = domain_peano_key(k);
        }
    }
    }

    /* Lightweight repartition keeps the existing global TopNodes untouched: domain_toptree_leaf()
       walks the compact persistent TopNodes directly when topNodes == NULL, avoiding a ~37 MB
       topNodes_light allocation/copy/free on every light step and halving top-tree cache footprint. */
    topNodes = NULL;

    /* recompute per-particle costs (GPU-resident light path skips host particle_total_cost/hydro_cost & D2H records) */
    t_dl_keys = timediff(t_dl_k0, my_second());
    double t_dl_c0 = my_second();
    for(i = 0; i < 6; i++) {NtypeLocal[i] = 0;}
    g_domain_gpu_light_cost_active = 0;
    g_domain_gpu_light_host_touched = 0;
    g_domain_gpu_light_subcycle_local = 0.0;
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) || defined(DOMAIN_COOLING_WORK_BALANCED)
    GasWorkRefBin = domain_select_gas_ref_bin_from_global(c3_pack + 5);
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    SubcycleWorkRefBin = GasWorkRefBin;
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
    GravWorkRefBin = domain_select_all_ref_bin_from_global(c3_pack + kLightC3AllOff);
#endif
    particle_total_cost = NULL;
    particle_hydro_cost = NULL;
    const int n_segments_light = multipledomains * NTask;
    std::vector<int> fast_prev_start, fast_prev_end, fast_prev_owner;
    int fast_geom_all = 0;
    {
        const int prepay = domain_prepay_armed && !UseAllParticles;
        uint64_t active_mask = 0ULL;
        for(int b = 0; b < TIMEBINS && b < 64; b++) {if(TimeBinActive[b]) {active_mask |= (1ULL << b);}}
        struct GpuDomainCostTotals ct = {};
        int gpu_tot_ok = 0;
#if !(defined(OTH_P0_SCOREBOARD) && defined(OTH_B0_CENSUS))
        int ntb_pre = 0;
#if (DOMAIN_TIMEBINS == 1)
        for(int b = 0; b < TIMEBINS; b++) {if(TimeBinActive[b]) {ntb_pre++;}}
#endif
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && !(DOMAIN_TIMEBINS == 1)
        const int has_sub_pre = DOMAIN_MAX_SUBCYCLE_BANDS;
#elif defined(TRANSPORT_SUBCYCLE_CELL_LEVELS)
        const int has_sub_pre = 1;
#else
        const int has_sub_pre = 0;
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
        const int has_cool_pre = DOMAIN_MAX_COOLING_BANDS;
#else
        const int has_cool_pre = 0;
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
        const int has_grav_pre = DOMAIN_MAX_GRAV_BANDS;
#else
        const int has_grav_pre = 0;
#endif
#ifdef SUBFIND
        if(domain_keys_device_only && GrNr < 0
           && gpu_domain_sumcost_fits(NumPart, NTopnodes, NTopleaves, ntb_pre, has_sub_pre, has_cool_pre, has_grav_pre))
#else
        if(domain_keys_device_only
           && gpu_domain_sumcost_fits(NumPart, NTopnodes, NTopleaves, ntb_pre, has_sub_pre, has_cool_pre, has_grav_pre))
#endif
        {
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
            const int sub_ref = SubcycleWorkRefBin;
#else
            const int sub_ref = -1;
#endif
            gpu_tot_ok = gpu_domain_cost_totals(NumPart, prepay, -1, active_mask, sub_ref, &ct);
        }
#endif
        /* Pre-validate segment geometry BEFORE light_pack Allreduce so fast_eligible
         * folds into light_pack (zero extra collective). Global flags (domain_no_work_recorded,
         * g_domain_gpu_light_cost_active) are combined AFTER light_pack reduction. */
        int fast_geom_ok = (NTask > 1 && !UseAllParticles && NTopleaves > 0 && n_segments_light > 0) ? 1 : 0;
#ifdef SUBFIND
        if(GrNr >= 0) {fast_geom_ok = 0;}
#endif
#if defined(OTH_P0_SCOREBOARD) && defined(OTH_B0_CENSUS)
        fast_geom_ok = 0;
#endif
        if(fast_geom_ok)
        {
            try
            {
                fast_prev_start.resize((size_t) n_segments_light);
                fast_prev_end.resize((size_t) n_segments_light);
                fast_prev_owner.resize((size_t) n_segments_light);
                std::vector<int> per_task_chk((size_t) NTask, 0);
                std::vector<unsigned char> leaf_cov((size_t) NTopleaves, 0);
                int covered = 0;
                for(int s = 0; s < n_segments_light && fast_geom_ok; s++)
                {
                    const int lo = DomainStartList[s];
                    const int hi = DomainEndList[s];
                    if(lo < 0 || hi < lo || hi >= NTopleaves) {fast_geom_ok = 0; break;}
                    const int ow = DomainTask[lo];
                    if(ow < 0 || ow >= NTask) {fast_geom_ok = 0; break;}
                    per_task_chk[(size_t) ow]++;
                    fast_prev_start[(size_t) s] = lo;
                    fast_prev_end[(size_t) s]   = hi;
                    fast_prev_owner[(size_t) s] = ow;
                    for(int lf = lo; lf <= hi; lf++)
                    {
                        if(leaf_cov[(size_t) lf] || DomainTask[lf] != ow) {fast_geom_ok = 0; break;}
                        leaf_cov[(size_t) lf] = 1;
                        covered++;
                    }
                }
                if(fast_geom_ok && covered != NTopleaves) {fast_geom_ok = 0;}
                for(int t = 0; t < NTask && fast_geom_ok; t++)
                {
                    if(per_task_chk[(size_t) t] != multipledomains) {fast_geom_ok = 0;}
                }
            }
            catch(const std::bad_alloc &)
            {
                fast_geom_ok = 0;
            }
        }
        /* Fuse gpu_tot_ok + sums[5] + extra_all + NtypeLocal[6] + fast_geom_ok + optional
         * subcycle/cooling/grav bin totals into ONE stack-allocated MPI_Allreduce(MPI_DOUBLE, MPI_SUM). */
        constexpr int kLightFastGeomIdx = 13;
        constexpr int kLightBase = 14;
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && !(DOMAIN_TIMEBINS == 1)
        constexpr int kLightSubOff = kLightBase;
        constexpr int kLightSubLen = 2 * TIMEBINS;
#else
        constexpr int kLightSubOff = kLightBase;
        constexpr int kLightSubLen = 0;
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
        constexpr int kLightCoolOff = kLightSubOff + kLightSubLen;
        constexpr int kLightCoolLen = TIMEBINS + 2;
#else
        constexpr int kLightCoolOff = kLightSubOff + kLightSubLen;
        constexpr int kLightCoolLen = 0;
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
        constexpr int kLightGravOff = kLightCoolOff + kLightCoolLen;
#if defined(GALSF) && !defined(CHIMES)
        constexpr int kLightGravLen = 2 * TIMEBINS;
#else
        constexpr int kLightGravLen = TIMEBINS;
#endif
#else
        constexpr int kLightGravOff = kLightCoolOff + kLightCoolLen;
        constexpr int kLightGravLen = 0;
#endif
        constexpr int kLightPackLen = kLightGravOff + kLightGravLen;
        double light_pack[kLightPackLen];
        for(int j = 0; j < kLightPackLen; j++) {light_pack[j] = 0.0;}
        light_pack[kLightFastGeomIdx] = fast_geom_ok ? 1.0 : 0.0;
        if(gpu_tot_ok)
        {
            light_pack[0] = 1.0;
            for(int j = 0; j < 5; j++) {light_pack[1 + j] = ct.sums[j];}
            light_pack[6] = ct.extra_all;
            for(int t = 0; t < 6; t++) {light_pack[7 + t] = (double) ct.ntype[t];}
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && !(DOMAIN_TIMEBINS == 1)
            for(int b = 0; b < TIMEBINS; b++)
            {
                light_pack[kLightSubOff + b]            = ct.subcycle_raw_by_bin[b];
                light_pack[kLightSubOff + TIMEBINS + b] = ct.subcycle_hifreq_raw_by_bin[b];
            }
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
            for(int b = 0; b < TIMEBINS; b++) {light_pack[kLightCoolOff + b] = ct.cooling_raw_by_bin[b];}
            light_pack[kLightCoolOff + TIMEBINS]     = (double) ct.cooling_hinted_count;
            light_pack[kLightCoolOff + TIMEBINS + 1] = (double) ct.cooling_gas_count;
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
            for(int b = 0; b < TIMEBINS; b++) {light_pack[kLightGravOff + b] = ct.grav_raw_by_bin[b];}
#if defined(GALSF) && !defined(CHIMES)
            for(int b = 0; b < TIMEBINS; b++) {light_pack[kLightGravOff + TIMEBINS + b] = ct.extra_raw_by_bin[b];}
#endif
#endif
        }
        MPI_Allreduce(MPI_IN_PLACE, light_pack, kLightPackLen, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        fast_geom_all = (llround(light_pack[kLightFastGeomIdx]) == NTask) ? 1 : 0;
        const int gpu_tot_all_ok = (llround(light_pack[0]) == NTask) ? 1 : 0;
        int light_fused_glob_ready = 0;
        if(gpu_tot_all_ok)
        {
            const double *sums = light_pack + 1;
            const double extra_all_sum = light_pack[6];
            if(sums[4] > 0.0)
            {
                domain_no_work_recorded = 0;
                domain_stellar_prior_scale = (sums[1] > 0.0) ? sums[0] / sums[1] : 0.0;
                const double grav_total = sums[2] + domain_stellar_prior_scale * sums[1];
                const double inv_grav_total  = (grav_total > 0.0) ? 1.0 / grav_total : 0.0;
                const double inv_hydro_total = (sums[3] > 0.0)    ? 1.0 / sums[3]    : 0.0;
                gravcost = (ct.sums[2] + domain_stellar_prior_scale * ct.extra_all) * inv_grav_total
                         + ct.sums[3] * inv_hydro_total;
                gascost  = ct.sums[3];
                totgravcost = (sums[2] + domain_stellar_prior_scale * extra_all_sum) * inv_grav_total
                            + sums[3] * inv_hydro_total;
                totgascost  = sums[3];
                for(int t = 0; t < 6; t++)
                {
                    NtypeLocal[t] = ct.ntype[t];
                    Ntype[t]      = llround(light_pack[7 + t]);
                }
                g_domain_gpu_light_cost_active    = 1;
                g_domain_gpu_light_prepay         = prepay;
                g_domain_gpu_light_active_mask    = active_mask;
                g_domain_gpu_light_inv_grav       = inv_grav_total;
                g_domain_gpu_light_inv_hydro      = inv_hydro_total;
                g_domain_gpu_light_subcycle_local = ct.subcycle_total;
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && !(DOMAIN_TIMEBINS == 1)
                for(int b = 0; b < TIMEBINS; b++)
                {
                    g_domain_gpu_light_sub_raw_by_bin[b]    = ct.subcycle_raw_by_bin[b];
                    g_domain_gpu_light_sub_hi_raw_by_bin[b] = ct.subcycle_hifreq_raw_by_bin[b];
                }
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
                for(int b = 0; b < TIMEBINS; b++) {g_domain_gpu_light_cool_raw_by_bin[b] = ct.cooling_raw_by_bin[b];}
                g_domain_gpu_light_cool_hinted = ct.cooling_hinted_count;
                g_domain_gpu_light_cool_gas    = ct.cooling_gas_count;
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
                for(int b = 0; b < TIMEBINS; b++) {g_domain_gpu_light_grav_raw_by_bin[b] = ct.grav_raw_by_bin[b];}
#if defined(GALSF) && !defined(CHIMES)
                for(int b = 0; b < TIMEBINS; b++) {g_domain_gpu_light_extra_raw_by_bin[b] = ct.extra_raw_by_bin[b];}
#endif
#endif
                light_fused_glob_ready = 1;
                g_domain_phase_diag.gpu_cost_ok++;
            }
            else
            {
                /* Step-0 a-priori path (rare): fall back cleanly to host costing without double-reducing sums[5]. */
                particle_total_cost = (float *) mymalloc("particle_total_cost", NumPart * sizeof(float));
                particle_hydro_cost = (float *) mymalloc("particle_hydro_cost", NumPart * sizeof(float));
                domain_no_work_recorded = 1;
                g_last_fresh_task_share.clear();
                g_last_fresh_task_nq = 0;
                domain_stellar_prior_scale = 0;
                if(ThisTask == 0) {PRINT_STATUS(" ..no work recorded yet: costs from the a-priori estimate");}
                gravcost = gascost = 0;
                domain_records_gather();
                for(int n_ = 0; n_ < NumPart; n_++)
                {
                    NtypeLocal[dp_type(n_)]++;
                    const double total = (1.0 + domain_a_priori_cost_multiplier(n_)) * 0.1;
                    const double hydro = (dp_type(n_) == 0 && (TimeBinActive[dp_timebin(n_)] || UseAllParticles)) ? 0.1 : 0.0;
                    particle_total_cost[n_] = (float) total;
                    particle_hydro_cost[n_] = (float) hydro;
                    gravcost += total;
                    gascost  += hydro;
                }
                if(!g_dprec) {light_host_touched_particles = 1;}
            }
        }
        else
        {
            particle_total_cost = (float *) mymalloc("particle_total_cost", NumPart * sizeof(float));
            particle_hydro_cost = (float *) mymalloc("particle_hydro_cost", NumPart * sizeof(float));
            if(!domain_compute_particle_costs()) {light_host_touched_particles = 1;}
        }
    if(!light_fused_glob_ready)
    {
        sumup_large_ints(6, NtypeLocal, Ntype);
        double loc_cg[2] = {gravcost, gascost}, glob_cg[2] = {0.0, 0.0};
        MPI_Allreduce(loc_cg, glob_cg, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        totgravcost = glob_cg[0];
        totgascost  = glob_cg[1];
    }
    for(i = 0, totpartcount = 0; i < 6; i++) {totpartcount += Ntype[i];}

#if (DOMAIN_TIMEBINS == 1)
    domain_init_timebin_costs();
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
#if !(DOMAIN_TIMEBINS == 1)
    domain_init_subcycle_work_total(light_fused_glob_ready ? (light_pack + kLightSubOff) : NULL);
#else
    domain_init_subcycle_work_total();
#endif
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
    domain_init_cooling_work_total(light_fused_glob_ready ? (light_pack + kLightCoolOff) : NULL);
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
    domain_init_grav_band_work_total(light_fused_glob_ready ? (light_pack + kLightGravOff) : NULL);
#endif
    }

    /* allocate work/count and list arrays in exact LIFO order matching domain_light_free_work_arrays() */
    domainWork = (float *) mymalloc("domainWork", NTopnodes * sizeof(float));
    domainWorkGas = (float *) mymalloc("domainWorkGas", NTopnodes * sizeof(float));
    domainCount = (int *) mymalloc("domainCount", NTopnodes * sizeof(int));
    domainCountGas = (int *) mymalloc("domainCountGas", NTopnodes * sizeof(int));

    toGo = (int *) mymalloc("toGo", NTask * sizeof(int));
    toGoGas = (int *) mymalloc("toGoGas", NTask * sizeof(int));
    toGet = (int *) mymalloc("toGet", NTask * sizeof(int));
    toGetGas = (int *) mymalloc("toGetGas", NTask * sizeof(int));
    list_NumPart = (int *) mymalloc("list_NumPart", NTask * sizeof(int));
    list_N_gas = (int *) mymalloc("list_N_gas", NTask * sizeof(int));
    list_MaxPart = (int *) mymalloc("list_MaxPart", NTask * sizeof(int));
    list_MaxPartGas = (int *) mymalloc("list_MaxPartGas", NTask * sizeof(int));
    list_load = (int *) mymalloc("list_load", NTask * sizeof(int));
    list_loadgas = (int *) mymalloc("list_loadgas", NTask * sizeof(int));
    list_work = (double *) mymalloc("list_work", NTask * sizeof(double));
    list_workgas = (double *) mymalloc("list_workgas", NTask * sizeof(double));

    domain_compute_local_caps(0);	/* light repartition: same caps, silent (matches historical no-report here) */

    t_dl_costs = timediff(t_dl_c0, my_second());
    double t_dl_s0 = my_second();
    double t_dl_p0 = t_dl_s0;
    int kept_owners = 0;
    int fast_cand1_accepted = 0;
    int fast_moved_segments = -1;
    double fast_max_qty_imbal = 999.0;
    int gpu_leaves_dev_ok = 0;
    int zc_pre_fail_folded_valid = 0;
    int zc_pre_fail_folded_bits = 0;
    domain_keep_owners_diag_last_winner = KeepFresh;
    g_domain_keep_last_prev_kept = 0;

    /* Segment-granularity cand1-first fast path (works on both DOMAIN_TIMEBINS==0 and
     * DOMAIN_TIMEBINS==1 FIRE-3 deep-hierarchy builds): accumulate leaf histograms on device
     * once, reduce leaves -> segments via chunked Q_CHUNK=16 teams, prove give_way_to_full==0
     * via conservative segment upper bound (0.99 * 4.0 / NTask), and accept cand1 immediately
     * when feasible, memory-safe, and byte-bounded (<= 2% total bytes moved). Any decline
     * reuses the already-populated device leaf histograms in domain_sumCost_impl(). */
    {
        const int fast_eligible_all = (fast_geom_all && NTask > 1 && !UseAllParticles
                                       && !domain_no_work_recorded && NTopleaves > 0
                                       && n_segments_light > 0 && g_domain_gpu_light_cost_active) ? 1 : 0;
        if(fast_eligible_all)
        {
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
            const int nsub_fast = (NumSubcycleBands > 1) ? NumSubcycleBands : 1;
            const int add_sub_fast = (nsub_fast > 0 && SubcycleWorkNormFactor > 0.0) ? 1 : 0;
#else
            const int nsub_fast = 0;
            const int add_sub_fast = 0;
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
            const int ncool_fast = (CoolingWorkActive && NumCoolingBands > 0) ? NumCoolingBands : 0;
            const int add_cool_fast = (ncool_fast > 0 && CoolingWorkNormFactor > 0.0) ? 1 : 0;
#else
            const int ncool_fast = 0;
            const int add_cool_fast = 0;
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
            const int ngrav_fast = (GravBandsActive && NumGravBands > 1) ? NumGravBands : 0;
#else
            const int ngrav_fast = 0;
#endif
#if (DOMAIN_TIMEBINS == 1)
            const int ntb_fast = NumTimeBinsToBeBalanced;
            int last_k_fast[TIMEBINS];
            domain_build_timebin_last_k(last_k_fast);
#else
            const int ntb_fast = 0;
            const int *last_k_fast = NULL;
#endif
            struct GpuDomainSumCostParams sp;
            domain_fill_gpu_sumcost_params(sp, nsub_fast, add_sub_fast, ncool_fast, add_cool_fast, ngrav_fast, ntb_fast, last_k_fast);
            const int n_q_raw = 4 + nsub_fast + ncool_fast + ngrav_fast + 2 * ntb_fast;
            const size_t seg_raw_len = (size_t) n_segments_light * (size_t) n_q_raw + 1u;
            static std::vector<double> seg_raw;
            int seg_gpu_ok = 0;
            /* Defer the device fence in leaves_device so reduce_to_segments chains on the
             * same execution space stream and completes both passes in a single fence. */
            gpu_leaves_dev_ok = gpu_domain_sumcost_leaves_device(&sp, /*defer_fence=*/true);
            try
            {
                /* Append 1 sentinel slot (seg_gpu_ok ? 0.0 : 1.0) so seg_gpu_all_ok and seg_raw
                 * reduce in a single hierarchical multi-NIC collective with persistent buffer. */
                seg_raw.assign(seg_raw_len, 0.0);
                if(gpu_leaves_dev_ok)
                {
                    seg_gpu_ok = gpu_domain_sumcost_reduce_to_segments(
                        NTopleaves, n_segments_light,
                        fast_prev_start.data(), fast_prev_end.data(),
                        nsub_fast, ncool_fast, ngrav_fast, seg_raw.data(), ntb_fast);
                }
            }
            catch(const std::bad_alloc &)
            {
                seg_gpu_ok = 0;
            }
            if(seg_raw.size() != seg_raw_len)
            {
                gizmo_fatal_fast_exit(90032010, "domain_Decomposition_light: host OOM allocating seg_raw reduction buffer");
            }
            if(!seg_gpu_ok)
            {
                std::fill(seg_raw.begin(), seg_raw.end(), 0.0);
                seg_raw.back() = 1.0;
            }
            gizmo_mpi_allreduce_sum_hier_double_inplace(seg_raw.data(), seg_raw_len);
            const int seg_gpu_all_ok = (seg_raw.back() == 0.0) ? 1 : 0;
            if(seg_gpu_all_ok)
            {
                t_dl_sum = timediff(t_dl_s0, my_second());
                t_dl_p0 = my_second();
                const double fast_c1_t0 = (ThisTask == 0) ? t_dl_p0 : 0.0;

                /* Linear cumulative band prefix-sums & normalizations commute identically with leaf->segment sum. */
                for(int s = 0; s < n_segments_light; s++)
                {
                    double *row = seg_raw.data() + (size_t) s * (size_t) n_q_raw;
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
#if !(DOMAIN_TIMEBINS == 1)
                    if(nsub_fast > 1 && SubcycleWorkNormFactor > 0.0)
                    {
                        double acc = 0.0;
                        for(int b = 0; b < NumSubcycleTotalBands; b++)
                        {
                            acc += row[4 + b];
                            row[4 + b] = SubcycleBandNormFactor[b] * acc;
                        }
                        if(NumSubcycleHiBands > 0)
                        {
                            double acc_hi = 0.0;
                            for(int hb = 0; hb < NumSubcycleHiBands; hb++)
                            {
                                const int b = NumSubcycleTotalBands + hb;
                                acc_hi += row[4 + b];
                                row[4 + b] = SubcycleBandNormFactor[b] * acc_hi;
                            }
                        }
                    }
                    else
#endif
                    if(nsub_fast == 1 && SubcycleWorkNormFactor > 0.0)
                    {
                        row[0] += row[4];
                    }
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
                    if(ncool_fast > 0)
                    {
                        double acc_c = 0.0;
                        for(int b = 0; b < ncool_fast; b++)
                        {
                            acc_c += row[4 + nsub_fast + b];
                            row[4 + nsub_fast + b] = CoolingBandNormFactor[b] * acc_c;
                        }
                    }
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
                    if(ngrav_fast > 0)
                    {
                        double acc_g = 0.0;
                        for(int b = 0; b < ngrav_fast; b++)
                        {
                            acc_g += row[4 + nsub_fast + ncool_fast + b];
                            row[4 + nsub_fast + ncool_fast + b] = GravBandNormFactor[b] * acc_g;
                        }
                    }
#endif
#if (DOMAIN_TIMEBINS == 1)
                    if(ntb_fast > 0)
                    {
                        /* Exact linear suffix sum + per-bin normalization matching domain_sumCost_impl(). */
                        const int tb_off = 4 + nsub_fast + ncool_fast + ngrav_fast;
                        double acc_g = 0.0, acc_h = 0.0, wk_sum = 0.0;
                        for(int k = ntb_fast - 1; k >= 0; k--)
                        {
                            acc_g += row[tb_off + k];
                            acc_h += row[tb_off + ntb_fast + k];
                            const double gn = GravCostNormFactors[k] * acc_g;
                            const double hn = HydroCostNormFactors[k] * acc_h;
                            row[tb_off + k]            = gn;
                            row[tb_off + ntb_fast + k] = hn;
                            wk_sum += gn + hn;
                        }
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
                        if(nsub_fast == 1 && SubcycleWorkNormFactor > 0.0) {wk_sum += row[4];}
#endif
                        row[0] = wk_sum;
                    }
#endif
                }

#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
                const int has_sub_fast = (SubcycleWorkTotal > 0.0) ? nsub_fast : 0;
#else
                const int has_sub_fast = 0;
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
                const int has_cool_fast = (CoolingWorkActive && CoolingWorkTotal > 0.0) ? ncool_fast : 0;
#else
                const int has_cool_fast = 0;
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
                const int has_grav_fast = (GravBandsActive && GravBandWorkTotal > 0.0) ? ngrav_fast : 0;
#else
                const int has_grav_fast = 0;
#endif
                const int base_q_fast = 4 + 2 * ntb_fast;
                const int n_q_fast = base_q_fast + has_sub_fast + has_cool_fast + has_grav_fast;
                int fast_cand1_from_incumbent = 0;
                const int zc_incumbent_elig_all = zc_incumbent_elig_all_fused;
                int fast_solve_ok = 1;
                std::vector<double> fast_seg_tbl, fast_bound, fast_roundoff, fast_prev_bytes, fast_floor_q;
                std::vector<int> fast_cand1_owner, per_task_inst;
                double fast_c1_solve_s = 0.0;
                try
                {
                    per_task_inst.assign((size_t) NTask, 0);
                    fast_seg_tbl.resize((size_t) n_segments_light * (size_t) n_q_fast, 0.0);
                    const int tb_raw_off = 4 + nsub_fast + ncool_fast + ngrav_fast;
                    for(int s = 0; s < n_segments_light; s++)
                    {
                        const double *src = seg_raw.data() + (size_t) s * (size_t) n_q_raw;
                        double *dst = fast_seg_tbl.data() + (size_t) s * (size_t) n_q_fast;
                        for(int q = 0; q < 4; q++) {dst[q] = src[q];}
                        /* Column order matches domain_keep_owners_num_quantities(): [base 4 | 2*ntb | sub | cool | grav]. */
                        for(int k = 0; k < 2 * ntb_fast; k++) {dst[4 + k] = src[tb_raw_off + k];}
                        for(int b = 0; b < has_sub_fast; b++) {dst[base_q_fast + b] = src[4 + b];}
                        for(int b = 0; b < has_cool_fast; b++) {dst[base_q_fast + has_sub_fast + b] = src[4 + nsub_fast + b];}
                        for(int b = 0; b < has_grav_fast; b++) {dst[base_q_fast + has_sub_fast + has_cool_fast + b] = src[4 + nsub_fast + ncool_fast + b];}
                    }
                    std::vector<double> tot_q((size_t) n_q_fast, 0.0);
                    for(int s = 0; s < n_segments_light; s++)
                    {
                        const double *row = fast_seg_tbl.data() + (size_t) s * (size_t) n_q_fast;
                        for(int q = 0; q < n_q_fast; q++) {tot_q[(size_t) q] += row[q];}
                    }
                    /* Exact conservative upper bound on domain_largest_refinable_leaf_share():
                     * every refinable leaf (count > DOMAIN_COST_REFINE_MIN_COUNT) sits inside a segment
                     * whose count > DOMAIN_COST_REFINE_MIN_COUNT and whose share >= leaf share.
                     * Non-GravBand columns (q < grav_q_start) keep strict fair-share (tot_q/NTask) and
                     * seg_share_limit. GravBand columns (q >= grav_q_start) cap any floor elevation at
                     * min(max_seg_q, 1.05 * g_last_fresh_grav_floor[b] * tot_q) (or single-leaf segment)
                     * and decline fast_cand1 if any refinable segment exceeds max(seg_share_limit, 1.10 * fresh_floor). */
                    const int grav_q_start = base_q_fast + has_sub_fast + has_cool_fast;
                    const bool have_fresh_task = (g_last_fresh_task_share.size() == (size_t) n_q_fast
                                                  && g_last_fresh_task_nq == n_q_fast
                                                  && g_last_fresh_task_base_q == base_q_fast
                                                  && g_last_fresh_task_sub_q == has_sub_fast
                                                  && g_last_fresh_task_cool_q == has_cool_fast
                                                  && g_last_fresh_task_grav_q == has_grav_fast);
                    fast_floor_q.assign((size_t) n_q_fast, 0.0);
                    std::vector<double> max_seg_q((size_t) n_q_fast, 0.0);
                    std::vector<double> max_single_leaf_q((size_t) n_q_fast, 0.0);
                    for(int q = 0; q < n_q_fast; q++) {fast_floor_q[(size_t) q] = tot_q[(size_t) q] / (double) NTask;}
                    const double seg_share_limit = 0.99 * (LIGHT_REPARTITION_LEAF_SHARE_LIMIT / (double) NTask);
                    int seg_share_ok = 1;
                    for(int s = 0; s < n_segments_light; s++)
                    {
                        const double *row = fast_seg_tbl.data() + (size_t) s * (size_t) n_q_fast;
                        const bool single_leaf = (fast_prev_start[(size_t) s] == fast_prev_end[(size_t) s]);
                        for(int q = grav_q_start; q < n_q_fast; q++)
                        {
                            if(row[q] > max_seg_q[(size_t) q]) {max_seg_q[(size_t) q] = row[q];}
                            if(single_leaf && row[q] > max_single_leaf_q[(size_t) q]) {max_single_leaf_q[(size_t) q] = row[q];}
                        }
                        if(row[1] <= (double) DOMAIN_COST_REFINE_MIN_COUNT) {continue;}
                        for(int q = 0; q < n_q_fast; q++)
                        {
                            if(tot_q[(size_t) q] <= 0.0) {continue;}
                            const double sh = row[q] / tot_q[(size_t) q];
                            double lim = seg_share_limit;
#ifdef DOMAIN_GRAV_BANDS_BALANCED
                            if(q >= grav_q_start)
                            {
                                const int gb = q - grav_q_start;
                                const double fresh_fl = (gb >= 0 && gb < DOMAIN_MAX_GRAV_BANDS) ? g_last_fresh_grav_floor[gb] : 0.0;
                                const double fresh_tf = have_fresh_task ? g_last_fresh_task_share[(size_t) q] : 0.0;
                                const double ref_fl = DMAX(fresh_fl, fresh_tf);
                                if(ref_fl > 0.0 && 1.25 * ref_fl > lim) {lim = 1.25 * ref_fl;}
                            }
#endif
                            if(sh > lim) {seg_share_ok = 0;}
                        }
                    }
                    for(int q = 0; q < grav_q_start; q++)
                    {
                        if(have_fresh_task && g_last_fresh_task_share[(size_t) q] > 0.0 && tot_q[(size_t) q] > 0.0)
                        {
                            const double floor_q = fast_floor_q[(size_t) q];
                            const double fresh_t = DMIN(1.10 * floor_q, g_last_fresh_task_share[(size_t) q] * tot_q[(size_t) q]);
                            if(fresh_t > fast_floor_q[(size_t) q]) {fast_floor_q[(size_t) q] = fresh_t;}
                        }
                    }
                    for(int q = grav_q_start; q < n_q_fast; q++)
                    {
                        double fl = fast_floor_q[(size_t) q];
                        if(max_single_leaf_q[(size_t) q] > fl) {fl = max_single_leaf_q[(size_t) q];}
#ifdef DOMAIN_GRAV_BANDS_BALANCED
                        const int gb = q - grav_q_start;
                        const double fresh_fl = (gb >= 0 && gb < DOMAIN_MAX_GRAV_BANDS) ? g_last_fresh_grav_floor[gb] : 0.0;
                        if(fresh_fl > 0.0 && tot_q[(size_t) q] > 0.0)
                        {
                            const double cap_fl = DMIN(max_seg_q[(size_t) q], 1.10 * fresh_fl * tot_q[(size_t) q]);
                            if(cap_fl > fl) {fl = cap_fl;}
                        }
#endif
                        if(have_fresh_task && g_last_fresh_task_share[(size_t) q] > 0.0 && tot_q[(size_t) q] > 0.0)
                        {
                            const double max_allowed = 1.35 * DMAX(tot_q[(size_t) q] / (double) NTask, max_seg_q[(size_t) q]);
                            const double fresh_t = DMIN(max_allowed, g_last_fresh_task_share[(size_t) q] * tot_q[(size_t) q]);
                            if(fresh_t > fl) {fl = fresh_t;}
                        }
                        fast_floor_q[(size_t) q] = fl;
                    }
                    if(seg_share_ok)
                    {
                        if(zc_incumbent_elig_all)
                        {
                            double inc_max_imbal = 1.0;
                            std::vector<double> inc_th((size_t) NTask, 0.0);
                            for(int q = 0; q < n_q_fast; q++)
                            {
                                if(fast_floor_q[(size_t) q] <= 0.0) {continue;}
                                std::fill(inc_th.begin(), inc_th.end(), 0.0);
                                for(int s = 0; s < n_segments_light; s++)
                                {
                                    inc_th[(size_t) fast_prev_owner[(size_t) s]] +=
                                        fast_seg_tbl[(size_t) s * (size_t) n_q_fast + (size_t) q];
                                }
                                double mx = 0.0;
                                for(int t = 0; t < NTask; t++) {if(inc_th[(size_t) t] > mx) {mx = inc_th[(size_t) t];}}
                                const double ratio = mx / fast_floor_q[(size_t) q];
                                if(ratio > inc_max_imbal) {inc_max_imbal = ratio;}
                            }
                            if(inc_max_imbal <= kZeroChurnIncumbentImbal
                               && domain_candidate_fits_memory(multipledomains, fast_seg_tbl, n_q_fast, fast_prev_owner))
                            {
                                fast_cand1_owner = fast_prev_owner;
                                fast_cand1_accepted = 1;
                                fast_cand1_from_incumbent = 1;
                                fast_moved_segments = 0;
                                fast_max_qty_imbal = inc_max_imbal;
                            }
                        }
                        if(!fast_cand1_accepted)
                        {
                        fast_bound.resize((size_t) n_q_fast, 0.0);
                        fast_roundoff.resize((size_t) n_q_fast, 0.0);
                        for(int q = 0; q < n_q_fast; q++)
                        {
                            const double fair_q = fast_floor_q[(size_t) q];
                            double b_tol = fair_q * DOMAIN_KEEP_OWNERS_INCUMBENT_FLOOR;
                            if(q == 1 && b_tol > (double) DomainMaxPartLocal) {b_tol = (double) DomainMaxPartLocal;}
                            if(q == 3 && b_tol > (double) DomainMaxGasLocal)  {b_tol = (double) DomainMaxGasLocal;}
                            fast_bound[(size_t) q]    = b_tol;
                            fast_roundoff[(size_t) q] = 1.0e-9 * b_tol + 1.0e-12 * tot_q[(size_t) q];
                        }
                        int single_seg_fail = 0;
                        for(int s = 0; s < n_segments_light && !single_seg_fail; s++)
                        {
                            const double *row = fast_seg_tbl.data() + (size_t) s * (size_t) n_q_fast;
                            for(int q = 0; q < n_q_fast; q++)
                            {
                                if(fast_bound[(size_t) q] > 0.0 && row[q] > fast_bound[(size_t) q] + fast_roundoff[(size_t) q])
                                {
                                    single_seg_fail = 1;
                                    break;
                                }
                            }
                        }
                        if(!single_seg_fail)
                        {
                            const double p_bytes = (double)(sizeof(struct particle_data) + sizeof(peanokey));
                            const double g_bytes = (double) sizeof(struct gas_cell_data);
                            fast_prev_bytes.resize((size_t) n_segments_light, 0.0);
                            double total_seg_bytes = 0.0;
                            for(int s = 0; s < n_segments_light; s++)
                            {
                                const double *row = fast_seg_tbl.data() + (size_t) s * (size_t) n_q_fast;
                                const double b = row[1] * p_bytes + row[3] * g_bytes;
                                fast_prev_bytes[(size_t) s] = b;
                                total_seg_bytes += b;
                            }
                            const double c1_s0 = (ThisTask == 0) ? my_second() : 0.0;
                            const int c1_ok = domain_targeted_keep_owners_solve(
                                multipledomains, fast_seg_tbl, n_q_fast,
                                fast_bound, fast_roundoff,
                                fast_prev_owner, fast_prev_owner, fast_prev_bytes, fast_cand1_owner);
                            if(ThisTask == 0) {fast_c1_solve_s = timediff(c1_s0, my_second());}
                            if(c1_ok
                               && domain_candidate_fits_bounds(fast_seg_tbl, n_q_fast, fast_bound, fast_roundoff, fast_cand1_owner)
                               && domain_candidate_fits_memory(multipledomains, fast_seg_tbl, n_q_fast, fast_cand1_owner))
                            {
                                int moved_segments = 0;
                                double moved_seg_bytes = 0.0;
                                for(int s = 0; s < n_segments_light; s++)
                                {
                                    if(fast_cand1_owner[(size_t) s] != fast_prev_owner[(size_t) s])
                                    {
                                        moved_segments++;
                                        moved_seg_bytes += fast_prev_bytes[(size_t) s];
                                    }
                                }
                                if(moved_segments == 0 || (total_seg_bytes > 0.0 && moved_seg_bytes <= 0.02 * total_seg_bytes))
                                {
                                    fast_cand1_accepted = 1;
                                    fast_moved_segments = moved_segments;
                                }
                            }
                        }
                        }
                    }
                }
                catch(const std::bad_alloc &)
                {
                    fast_solve_ok = 0;
                    fast_cand1_accepted = 0;
                }
                /* Compute rank-0 imbalance check BEFORE the BOR collective when locally accepted
                 * with zero moved segments so bit 7 folds into fold_loc (eliminating MPI_Bcast). */
                if(ThisTask == 0 && fast_solve_ok && fast_cand1_accepted && fast_moved_segments == 0)
                {
                    double mx_all = 1.0;
                    try
                    {
                        std::vector<double> th((size_t) NTask, 0.0);
                        for(int q = 0; q < n_q_fast; q++)
                        {
                            std::fill(th.begin(), th.end(), 0.0);
                            double tot = 0.0;
                            for(int s = 0; s < n_segments_light; s++)
                            {
                                const double val = fast_seg_tbl[(size_t) s * (size_t) n_q_fast + (size_t) q];
                                tot += val;
                                th[(size_t) fast_cand1_owner[(size_t) s]] += val;
                            }
                            const double floor_eval = ((size_t) q < fast_floor_q.size() && fast_floor_q[(size_t) q] > 0.0)
                                ? fast_floor_q[(size_t) q] : (tot / (double) NTask);
                            if(floor_eval <= 0.0) {continue;}
                            double mx = 0.0;
                            for(int t = 0; t < NTask; t++) {if(th[(size_t) t] > mx) {mx = th[(size_t) t];}}
                            const double ratio = mx / floor_eval;
                            if(ratio > mx_all) {mx_all = ratio;}
                        }
                        fast_max_qty_imbal = mx_all;
                    }
                    catch(const std::bad_alloc &) {fast_max_qty_imbal = 999.0;}
                }
                /* Fold fast_accept_loc and ALL zc_pre_fail bits (bits 1..7) into one BOR
                 * collective so the zero-churn gate below needs ZERO extra collectives. */
                int fold_loc = (!(fast_solve_ok && fast_cand1_accepted)) ? (1 << 8) : 0;
                if(UseAllTimeBins != 0 || preserve_work_history)                        {fold_loc |= (1 << 1);}
                if(rearrange_changed && !(zc_maintain_tree_all && zc_summary_ok))       {fold_loc |= (1 << 2);}
                if(any_wrapped_global)                                                  {fold_loc |= (1 << 3);}
                if(!force_tree_global_topology_valid())                                 {fold_loc |= (1 << 4);}
                if(DomainCallsSincePeanoOrder >= MAX_DOMAIN_CALLS_BETWEEN_PEANO_ORDERS) {fold_loc |= (1 << 5);}
                if(g_consecutive_zero_churn_light >= kZeroChurnMaxConsec)               {fold_loc |= (1 << 6);}
                if(ThisTask == 0 && fast_solve_ok && fast_cand1_accepted && fast_moved_segments == 0
                   && !(fast_max_qty_imbal < kZeroChurnMaxImbal))                       {fold_loc |= (1 << 7);}
                int fold_glob = 0;
                MPI_Allreduce(&fold_loc, &fold_glob, 1, MPI_INT, MPI_BOR, MPI_COMM_WORLD);
                fast_cand1_accepted = ((fold_glob & (1 << 8)) == 0) ? 1 : 0;
                zc_pre_fail_folded_valid = 1;
                zc_pre_fail_folded_bits  = (fold_glob & 0xFE);
                if(fast_cand1_accepted && fast_cand1_from_incumbent) {g_consecutive_incumbent_bypass++;}
                else {g_consecutive_incumbent_bypass = 0;}

                if(fast_cand1_accepted)
                {
                    std::fill(per_task_inst.begin(), per_task_inst.end(), 0);
                    for(int t = 0; t < NTask; t++)
                    {
                        list_load[t] = 0; list_loadgas[t] = 0;
                        list_work[t] = 0.0; list_workgas[t] = 0.0;
                    }
                    for(int s = 0; s < n_segments_light; s++)
                    {
                        const int t = fast_cand1_owner[(size_t) s];
                        const int k = t * multipledomains + per_task_inst[(size_t) t]++;
                        DomainStartList[k] = fast_prev_start[(size_t) s];
                        DomainEndList[k]   = fast_prev_end[(size_t) s];
                        const double *row = fast_seg_tbl.data() + (size_t) s * (size_t) n_q_fast;
                        list_work[t]    += row[0];
                        list_load[t]    += (int) llround(row[1]);
                        list_workgas[t] += row[2];
                        list_loadgas[t] += (int) llround(row[3]);
                    }
                    if(fast_moved_segments != 0)
                    {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, NTask))
#endif
                        for(int s = 0; s < n_segments_light; s++)
                        {
                            const int t = fast_cand1_owner[(size_t) s];
                            for(int lf = fast_prev_start[(size_t) s]; lf <= fast_prev_end[(size_t) s]; lf++) {DomainTask[lf] = t;}
                        }
                        gpu_peano_walk_mark_domain_task_dirty();
                    }

                    g_domain_particle_leaf_n = NumPart;
                    g_domain_particle_leaf_on_device = 1;
                    g_local_leaf_counts_valid = 0;
                    g_domain_phase_diag.gpu_sumcost_ok++;
                    g_domain_phase_diag.fast_cand1_ok++;
                    g_domain_phase_diag.sumcost += t_dl_sum;
                    if(ThisTask == 0)
                    {
                        g_domain_phase_diag.split_c1 += timediff(fast_c1_t0, my_second());
                        g_domain_phase_diag.split_c1_solve += fast_c1_solve_s;
                    }
                    domain_keep_owners_diag_calls++;
                    domain_keep_owners_diag_cand1++;
                    domain_keep_owners_diag_last_winner = KeepCand1;
                    g_domain_keep_last_prev_kept = 0;
                    ConsecutiveNonCand1Light = 0;
                    kept_owners = 1;

                    if(ThisTask == 0 && (domain_keep_owners_diag_calls % 20ULL) == 0ULL)
                    {
                        double qty_imbal[6] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
                        try
                        {
                            std::vector<double> th((size_t) NTask, 0.0);
                            for(int q = 0; q < n_q_fast; q++)
                            {
                                std::fill(th.begin(), th.end(), 0.0);
                                double tot = 0.0;
                                for(int s = 0; s < n_segments_light; s++)
                                {
                                    const double val = fast_seg_tbl[(size_t) s * (size_t) n_q_fast + (size_t) q];
                                    tot += val;
                                    th[(size_t) fast_cand1_owner[(size_t) s]] += val;
                                }
                                if(tot <= 0.0) {continue;}
                                double mx = 0.0;
                                for(int t = 0; t < NTask; t++) {if(th[(size_t) t] > mx) {mx = th[(size_t) t];}}
                                const double ratio = mx / (tot / (double) NTask);
                                int slot = q;
                                if(has_grav_fast > 0 && q >= base_q_fast + has_sub_fast + has_cool_fast) {slot = 0;}
                                else if(has_cool_fast > 0 && q >= base_q_fast + has_sub_fast) {slot = 5;}
                                else if(has_sub_fast > 0 && q >= base_q_fast) {slot = 4;}
                                else if(ntb_fast > 0 && q >= 4) {slot = (q < 4 + ntb_fast) ? 0 : 2;}
                                if(ratio > qty_imbal[slot]) {qty_imbal[slot] = ratio;}
                            }
                        }
                        catch(const std::bad_alloc &) {}
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
                        double max_sub_seg = 0.0;
                        for(int s = 0; s < n_segments_light; s++)
                        {
                            for(int b = 0; b < has_sub_fast; b++)
                            {
                                const double v = fast_seg_tbl[(size_t) s * (size_t) n_q_fast + (size_t)(base_q_fast + b)];
                                if(v > max_sub_seg) {max_sub_seg = v;}
                            }
                        }
                        char sub_band_diag[80];
                        sub_band_diag[0] = '\0';
#if !(DOMAIN_TIMEBINS == 1)
                        if(has_sub_fast > 1)
                        {
                            int pos = snprintf(sub_band_diag, sizeof(sub_band_diag), " sub_cuts=(");
                            for(int b = 0; b < NumSubcycleTotalBands && pos < (int) sizeof(sub_band_diag) - 1; b++)
                            {
                                pos += snprintf(sub_band_diag + pos, sizeof(sub_band_diag) - (size_t) pos, "%s%d", b ? "," : "", SubcycleBandMaxBin[b]);
                            }
                            if(NumSubcycleHiBands > 0 && pos < (int) sizeof(sub_band_diag) - 1)
                            {
                                pos += snprintf(sub_band_diag + pos, sizeof(sub_band_diag) - (size_t) pos, "|");
                                for(int hb = 0; hb < NumSubcycleHiBands && pos < (int) sizeof(sub_band_diag) - 1; hb++)
                                {
                                    pos += snprintf(sub_band_diag + pos, sizeof(sub_band_diag) - (size_t) pos, "%s%d", hb ? "," : "", SubcycleBandMaxBin[NumSubcycleTotalBands + hb]);
                                }
                            }
                            if(pos < (int) sizeof(sub_band_diag) - 1) {snprintf(sub_band_diag + pos, sizeof(sub_band_diag) - (size_t) pos, ")");}
                        }
#endif
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
                        double max_cool_seg = 0.0;
                        for(int s = 0; s < n_segments_light; s++)
                        {
                            for(int b = 0; b < has_cool_fast; b++)
                            {
                                const double v = fast_seg_tbl[(size_t) s * (size_t) n_q_fast + (size_t)(base_q_fast + has_sub_fast + b)];
                                if(v > max_cool_seg) {max_cool_seg = v;}
                            }
                        }
                        char cool_band_diag[64];
                        cool_band_diag[0] = '\0';
                        if(has_cool_fast > 0)
                        {
                            int pos = snprintf(cool_band_diag, sizeof(cool_band_diag), " cool_cuts=(");
                            for(int b = 0; b < has_cool_fast && pos < (int) sizeof(cool_band_diag) - 1; b++)
                            {
                                pos += snprintf(cool_band_diag + pos, sizeof(cool_band_diag) - (size_t) pos, "%s%d", b ? "," : "", CoolingBandMaxBin[b]);
                            }
                            if(pos < (int) sizeof(cool_band_diag) - 1) {snprintf(cool_band_diag + pos, sizeof(cool_band_diag) - (size_t) pos, ")");}
                        }
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
                        double max_grav_seg = 0.0;
                        for(int s = 0; s < n_segments_light; s++)
                        {
                            for(int b = 0; b < has_grav_fast; b++)
                            {
                                const double v = fast_seg_tbl[(size_t) s * (size_t) n_q_fast + (size_t)(base_q_fast + has_sub_fast + has_cool_fast + b)];
                                if(v > max_grav_seg) {max_grav_seg = v;}
                            }
                        }
                        char grav_band_diag[64];
                        grav_band_diag[0] = '\0';
                        if(has_grav_fast > 0)
                        {
                            int pos = snprintf(grav_band_diag, sizeof(grav_band_diag), " grav_cuts=(");
                            for(int b = 0; b < has_grav_fast && pos < (int) sizeof(grav_band_diag) - 1; b++)
                            {
                                pos += snprintf(grav_band_diag + pos, sizeof(grav_band_diag) - (size_t) pos, "%s%d", b ? "," : "", GravBandMaxBin[b]);
                            }
                            if(pos < (int) sizeof(grav_band_diag) - 1) {snprintf(grav_band_diag + pos, sizeof(grav_band_diag) - (size_t) pos, ")");}
                        }
#endif
                        printf("..domain_keep (rank0, cum): calls=%llu cand1=%llu cand2=%llu cand2_hung_win=%llu cand3=%llu fresh=%llu prev_kept=%llu"
                               " cand1_rep=%llu cand2_pol=%llu cand2_snap=%llu fast_c1=%llu"
                               " prep=%.3f cost=%.3f toptree=%.3f sumcost=%.3f split=%.3f exch=%.3f post_ph=%.3f cand2_infeas=%llu cand2_move15=%llu"
                               " total_mig_MB=%.3f cand1_mig_MB=%.3f cand2_mig_MB=%.3f cand1_rep_mig_MB=%.3f cand2_pol_mig_MB=%.3f cand2_snap_mig_MB=%.3f"
                               " cand1_fail_qty=(grav=%llu,part=%llu,hydro=%llu,gas=%llu,subcycle=%llu,cool=%llu,mem=%llu)"
                               " imbal=(grav=%.3f,part=%.3f,hydro=%.3f,gas=%.3f,sub=%.3f,cool=%.3f)"
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
                               " sub_ref=%d sub_K=%d sub_max_seg=%.4f%s"
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
                               " cool_act=%d cool_K=%d cool_max_seg=%.4f%s"
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
                               " grav_act=%d grav_K=%d grav_max_seg=%.4f%s"
#endif
                               "\n",
                               domain_keep_owners_diag_calls, domain_keep_owners_diag_cand1,
                               domain_keep_owners_diag_cand2, domain_keep_owners_diag_cand2_hung_win, domain_keep_owners_diag_cand3,
                               domain_keep_owners_diag_fresh, domain_keep_owners_diag_prev_kept,
                               domain_keep_owners_diag_cand1_rep, domain_keep_owners_diag_cand2_pol, domain_keep_owners_diag_cand2_snap,
                               g_domain_phase_diag.fast_cand1_ok,
                               g_domain_phase_diag.prep, g_domain_phase_diag.cost, g_domain_phase_diag.toptree,
                               g_domain_phase_diag.sumcost, g_domain_phase_diag.split, g_domain_phase_diag.exch,
                               g_domain_phase_diag.post_ph, domain_keep_owners_diag_cand2_infeas,
                               domain_keep_owners_diag_cand2_move15, g_domain_phase_diag.total_mig_mb,
                               g_domain_phase_diag.cand1_mig_mb,
                               g_domain_phase_diag.cand2_mig_mb, g_domain_phase_diag.cand1_rep_mig_mb,
                               g_domain_phase_diag.cand2_pol_mig_mb, g_domain_phase_diag.cand2_snap_mig_mb,
                               cand1_fail_qty[0], cand1_fail_qty[1], cand1_fail_qty[2], cand1_fail_qty[3],
                               cand1_fail_qty[4], cand1_fail_qty[5], cand1_fail_qty[6],
                               qty_imbal[0], qty_imbal[1], qty_imbal[2], qty_imbal[3], qty_imbal[4], qty_imbal[5]
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
                               , SubcycleWorkRefBin, has_sub_fast, max_sub_seg, sub_band_diag
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
                               , CoolingWorkActive, has_cool_fast, max_cool_seg, cool_band_diag
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
                               , GravBandsActive, has_grav_fast, max_grav_seg, grav_band_diag
#endif
                        );
                        printf("..domain_exch split (rank0, cum s): alloc=%.3f pack=%.3f comp=%.3f mpi=%.3f post=%.3f pin_ok=%llu pin_fb=%llu direct_ok=%llu direct_rounds=%llu win_mb=%d direct_GB=%.3f xpmem_GB=%.3f"
                               " fb_dev=%llu fb_ord=%llu fb_win=%llu fb_park=%llu fb_r0=%llu fb_reuse=%llu"
                               " | post_tree=%.3f post_pref=%.3f post_tb=%.3f post_lay=%.3f"
                               " | split_c1=%.3f split_c1_solve=%.3f split_c2=%.3f split_c3=%.3f split_eval=%.3f split_c1r=%.3f split_c2p=%.3f"
                               " | refine_s=%.3f fresh_s=%.3f"
                               " | exch_post=%.3f exch_wait=%.3f credit_wait=%.3f gpu_encode=%.3f gpu_decode=%.3f"
                               " | gpu_cost_ok=%llu gpu_sumcost_ok=%llu leaf_host_fb=%llu\n",
                               g_domain_phase_diag.exch_alloc, g_domain_phase_diag.exch_pack, g_domain_phase_diag.exch_comp,
                               g_domain_phase_diag.exch_mpi, g_domain_phase_diag.exch_post, g_domain_phase_diag.pin_hits,
                               g_domain_phase_diag.pin_fallbacks, g_domain_phase_diag.direct_ok, g_domain_phase_diag.direct_rounds,
                               g_domain_phase_diag.win_mb, g_domain_phase_diag.direct_bytes / 1.0e9,
                               g_domain_phase_diag.xpmem_bytes / 1.0e9, g_domain_phase_diag.fb_dev, g_domain_phase_diag.fb_ord,
                               g_domain_phase_diag.fb_win, g_domain_phase_diag.fb_park, g_domain_phase_diag.fb_r0,
                               g_domain_phase_diag.fb_reuse, g_domain_phase_diag.post_tree, g_domain_phase_diag.post_pref,
                               g_domain_phase_diag.post_tb, g_domain_phase_diag.post_lay,
                               g_domain_phase_diag.split_c1, g_domain_phase_diag.split_c1_solve,
                               g_domain_phase_diag.split_c2, g_domain_phase_diag.split_c3, g_domain_phase_diag.split_eval,
                               g_domain_phase_diag.split_c1r, g_domain_phase_diag.split_c2p,
                               g_domain_phase_diag.refine_s, g_domain_phase_diag.fresh_s,
                               g_domain_phase_diag.exch_mpi_post, g_domain_phase_diag.exch_mpi_wait, g_domain_phase_diag.credit_wait,
                               g_domain_phase_diag.gpu_encode, g_domain_phase_diag.gpu_decode,
                               g_domain_phase_diag.gpu_cost_ok, g_domain_phase_diag.gpu_sumcost_ok, g_domain_phase_diag.leaf_host_fb);
                    }
                    domain_free_aux_cost_arrays();
                }
            }
        }
    }

    if(!fast_cand1_accepted)
    {
    /* recompute costs per top-tree leaf (reusing device leaf histograms if already accumulated above) */
    domain_sumCost_impl(/*skip_walk_toptree=*/1, /*reuse_device_hist=*/gpu_leaves_dev_ok);
    if(g_domain_gpu_light_host_touched) {light_host_touched_particles = 1;}
    t_dl_sum = timediff(t_dl_s0, my_second());
    t_dl_p0 = my_second();

    /* Snapshot current segments and owners on the host heap with collective admission (never touches
     * the Base arena and never hard-exits on memory pressure; if any rank lacks the per-leaf count
     * snapshot or fails allocation, all skip locality and immediately release scratch capacity). */
    std::vector<int> prev_start, prev_end, prev_owner, fresh_start, fresh_end, prev_leaf_owner;
    auto release_light_snaps = [&]() {
        std::vector<int>().swap(prev_start);
        std::vector<int>().swap(prev_end);
        std::vector<int>().swap(prev_owner);
        std::vector<int>().swap(fresh_start);
        std::vector<int>().swap(fresh_end);
        std::vector<int>().swap(prev_leaf_owner);
    };
    int light_snap_ok = (g_local_leaf_counts_valid && g_local_leaf_counts && g_local_leaf_counts_n == NTopleaves) ? 1 : 0;
    if(light_snap_ok)
    {
        try
        {
            prev_start.resize((size_t) n_segments_light);
            prev_end.resize((size_t) n_segments_light);
            prev_owner.resize((size_t) n_segments_light);
            fresh_start.resize((size_t) n_segments_light);
            fresh_end.resize((size_t) n_segments_light);
            prev_leaf_owner.resize((size_t) NTopleaves);
            for(int s = 0; s < n_segments_light; s++)
            {
                prev_start[(size_t) s] = DomainStartList[s];
                prev_end[(size_t) s]   = DomainEndList[s];
                prev_owner[(size_t) s] = DomainTask[DomainStartList[s]];
            }
            std::copy(DomainTask, DomainTask + NTopleaves, prev_leaf_owner.begin());
        }
        catch(const std::bad_alloc &)
        {
            light_snap_ok = 0;
            release_light_snaps();
        }
    }
    int light_snap_all = 0;
    MPI_Allreduce(&light_snap_ok, &light_snap_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if(!light_snap_all) {release_light_snaps();}

    /* re-split and re-assign */
    const double pre_leaf_share = (!UseAllParticles) ? domain_largest_refinable_leaf_share() : 0.0;
    const double light_floor_stop = (light_snap_all && (UseAllParticles || pre_leaf_share <= LIGHT_REPARTITION_LEAF_SHARE_LIMIT / NTask))
                                  ? DOMAIN_KEEP_OWNERS_FAIR_SHARE_FLOOR : 0.0;
    int used_mode = 1, stopped_early = 0;
    domain_findSplit_work_balanced(multipledomains * NTask, NTopleaves);
    if(light_snap_all)
    {
        std::copy(DomainStartList, DomainStartList + n_segments_light, fresh_start.begin());
        std::copy(DomainEndList, DomainEndList + n_segments_light, fresh_end.begin());
    }
    domain_assign_load_or_work_balanced_impl(1, multipledomains, light_floor_stop);
    stopped_early = g_domain_assign_stopped_early;

    int status = domain_check_memory_bound(multipledomains);
    if(status != 0 && stopped_early)
    {
        /* Restore original split order before re-running full polish so tie-breaking matches
         * the un-shortcutted work-balanced assignment before deciding on memory bounds. */
        if(light_snap_all)
        {
            std::copy(fresh_start.begin(), fresh_start.end(), DomainStartList);
            std::copy(fresh_end.begin(), fresh_end.end(), DomainEndList);
        }
        domain_assign_load_or_work_balanced_impl(1, multipledomains, 0.0);
        stopped_early = 0;
        status = domain_check_memory_bound(multipledomains);
    }
    if(status != 0)
    {
        used_mode = 0;
        domain_findSplit_load_balanced(multipledomains * NTask, NTopleaves);
        if(light_snap_all)
        {
            std::copy(DomainStartList, DomainStartList + n_segments_light, fresh_start.begin());
            std::copy(DomainEndList, DomainEndList + n_segments_light, fresh_end.begin());
        }
        domain_assign_load_or_work_balanced_impl(0, multipledomains, light_floor_stop);
        stopped_early = g_domain_assign_stopped_early;
        status = domain_check_memory_bound(multipledomains);
        if(status != 0 && stopped_early)
        {
            if(light_snap_all)
            {
                std::copy(fresh_start.begin(), fresh_start.end(), DomainStartList);
                std::copy(fresh_end.begin(), fresh_end.end(), DomainEndList);
            }
            domain_assign_load_or_work_balanced_impl(0, multipledomains, 0.0);
            stopped_early = 0;
            status = domain_check_memory_bound(multipledomains);
        }
        if(status != 0) {if(ThisTask == 0) {printf("Lightweight repartition: memory bound violated.\n");}}
    }
    /* every input is reduced across ranks and the assignment is identical on all of them, so all take the same branch */
    int give_way_to_full = (status != 0) ? 1 : 0;
    double leaf_share = 0;
    if(status == 0 && !UseAllParticles && domain_assigned_objective > 0)
    {
        leaf_share = pre_leaf_share;
        give_way_to_full = (leaf_share > LIGHT_REPARTITION_LEAF_SHARE_LIMIT / NTask)
                        && (leaf_share >= LIGHT_REPARTITION_LEAF_LIMITED_FRACTION * domain_assigned_objective)
                        && (leaf_share > LIGHT_REPARTITION_LEAF_SHARE_GROWTH * domain_leaf_share_after_full);
    }

    /* The fresh assignment above (whether work-balanced or load-balanced retry) sets the balance to meet;
       keep particles resident where possible (trying both the existing segment boundaries and locality-seeded
       ownership on the fresh split, installing whichever migrates strictly fewer actual bytes while meeting
       every per-quantity bound [with the 2% fair-share floor] and both strict memory caps). */
    if(status == 0 && !give_way_to_full && light_snap_all)
    {
        kept_owners = domain_light_keep_owners(multipledomains, prev_start.data(), prev_end.data(),
                                               prev_owner.data(), prev_leaf_owner.data(),
                                               fresh_start.data(), fresh_end.data());
    }
    /* If keep-owners declined and the fresh split stopped early at the fair-share floor,
     * restore the saved split order, run full polish, and verify memory bounds (honoring the
     * load-balanced fallback if needed) before installing the fresh split. */
    if(status == 0 && !give_way_to_full && !kept_owners && stopped_early)
    {
        if(light_snap_all)
        {
            std::copy(fresh_start.begin(), fresh_start.end(), DomainStartList);
            std::copy(fresh_end.begin(), fresh_end.end(), DomainEndList);
        }
        domain_assign_load_or_work_balanced_impl(used_mode, multipledomains, 0.0);
        status = domain_check_memory_bound(multipledomains);
        if(status != 0 && used_mode == 1)
        {
            domain_findSplit_load_balanced(multipledomains * NTask, NTopleaves);
            domain_assign_load_or_work_balanced_impl(0, multipledomains, 0.0);
            status = domain_check_memory_bound(multipledomains);
            if(status != 0) {if(ThisTask == 0) {printf("Lightweight repartition: memory bound violated.\n");}}
        }
        if(status != 0) {give_way_to_full = 1;}
    }
    release_light_snaps();

    /* Freed only after the memory-bound retry and domain_light_keep_owners above, both of which read these arrays. */
    domain_free_aux_cost_arrays();
    if(give_way_to_full)
    {
        if(rearrange_changed && zc_maintain_tree_all) {
            let_invalidate_direct_refresh();
            gpu_topology_forget_nominal_lens();
        }
        if(ThisTask == 0)
        {
            if(status != 0)
                {printf("Domain: lightweight repartition exceeded memory bounds; rebuilding the top tree with a full decomposition.\n");}
            else
                {printf("Domain: one top leaf holds %g of a balanced quantity (fair share %g, largest task share %g, %g after the last full decomposition), which a lightweight repartition cannot split. Rebuilding the top tree with a full decomposition.\n",
                        leaf_share, 1.0 / NTask, domain_assigned_objective, domain_leaf_share_after_full);}
        }
        domain_particle_leaf_invalidate();
        g_local_leaf_counts_valid = 0;
        domain_trim_sumcost_retained(/*allow_leaf_free=*/1);
        domain_light_free_work_arrays();
        domain_keys_device_only = false;
        Key = NULL;
        /* merge/split already ran at the top of this call */
        domain_Decomposition(UseAllTimeBins, 0, 0, 1, false, preserve_work_history);
        return;
    }
    if(g_domain_keep_last_prev_kept || domain_keep_owners_diag_last_winner == KeepCand1 || domain_keep_owners_diag_last_winner == KeepCand1Repair)
        {ConsecutiveNonCand1Light = 0;}
    else
        {ConsecutiveNonCand1Light++;}
    } /* !fast_cand1_accepted */

#if !(defined(OTH_P0_SCOREBOARD) && defined(OTH_B0_CENSUS))
    /* Zero-churn migration skip gate: when fast_cand1 kept every segment with its
     * existing owner, no particles wrapped/rearranged, imbalance stays within the
     * tolerance ceiling, and read-only retained-attachment verification confirms
     * crossers are bounded with 0 unrecoverable/out-of-extent particles, skip
     * domain_exchange + tree retirement so gravity_tree() can run an exact in-place
     * device tree refit + foreign LET moment refresh on the intact topology. */
    {
        constexpr double kZeroChurnMaxCrossedFrac = 0.01;
        int zc_pre_fail_glob = 0;
        if(zc_pre_fail_folded_valid)
        {
            /* Bits 1..7 were already reduced across all ranks in the fast_accept BOR.
             * Mask bit 7 when bit 0 fails so zc_diag_pre_bits[7] matches legacy semantics. */
            zc_pre_fail_glob = zc_pre_fail_folded_bits;
            if(!fast_cand1_accepted || fast_moved_segments != 0) {
                zc_pre_fail_glob = (zc_pre_fail_glob & ~(1 << 7)) | (1 << 0);
            }
        }
        else
        {
            int zc_pre_fail = 0;
            if(!fast_cand1_accepted || fast_moved_segments != 0)                                     {zc_pre_fail |= (1 << 0);}
            if(UseAllTimeBins != 0 || preserve_work_history)                                         {zc_pre_fail |= (1 << 1);}
            if(rearrange_changed && !(zc_maintain_tree_all && zc_summary_ok))                        {zc_pre_fail |= (1 << 2);}
            if(any_wrapped_global)                                                                   {zc_pre_fail |= (1 << 3);}
            if(!force_tree_global_topology_valid())                                                  {zc_pre_fail |= (1 << 4);}
            if(DomainCallsSincePeanoOrder >= MAX_DOMAIN_CALLS_BETWEEN_PEANO_ORDERS)                  {zc_pre_fail |= (1 << 5);}
            if(g_consecutive_zero_churn_light >= kZeroChurnMaxConsec)                                {zc_pre_fail |= (1 << 6);}
            if(ThisTask == 0 && !(fast_max_qty_imbal < kZeroChurnMaxImbal))                          {zc_pre_fail |= (1 << 7);}
            MPI_Allreduce(&zc_pre_fail, &zc_pre_fail_glob, 1, MPI_INT, MPI_BOR, MPI_COMM_WORLD);
        }
        static int zc_diag_calls = 0, zc_diag_accepts = 0, zc_diag_pre_bits[8] = {0}, zc_diag_post_fail = 0;
        static int zc_diag_post_bits[5] = {0}, zc_diag_let_why[5] = {0};
        zc_diag_calls++;
        for(int b = 0; b < 8; ++b) {if(zc_pre_fail_glob & (1 << b)) {zc_diag_pre_bits[b]++;}}
        const int zc_pre_all = (zc_pre_fail_glob == 0) ? 1 : 0;
        if(zc_pre_all)
        {
            long n_crossed = 0, n_unrec = 0, n_out = 0;
            const int chk_rc = gpu_topology_check_retained_attachment(NumPart, 1, &n_crossed, &n_unrec, &n_out);
            int let_remap_ok = 1;
            int leaf_dirty = 0;
            if(rearrange_changed && zc_maintain_tree_all && NTask > 1)
            {
                leaf_dirty = 1;
                const int ver_ok = gpu_let_refresh_direct_verify_rearrange(
                    zc_summary.orig_keys.empty() ? NULL : zc_summary.orig_keys.data(),
                    zc_summary.final_vals.empty() ? NULL : zc_summary.final_vals.data(),
                    (int) zc_summary.orig_keys.size(),
                    zc_summary.split_parents.empty() ? NULL : zc_summary.split_parents.data(),
                    (int) zc_summary.split_parents.size(),
                    zc_summary.split_parent_nodes.empty() ? NULL : zc_summary.split_parent_nodes.data(),
                    (int) zc_summary.split_parent_nodes.size(),
                    zc_summary.dirty_parents.empty() ? NULL : zc_summary.dirty_parents.data(),
                    (int) zc_summary.dirty_parents.size(),
                    zc_summary.elim_head_keys.empty() ? NULL : zc_summary.elim_head_keys.data(),
                    zc_summary.elim_head_vals.empty() ? NULL : zc_summary.elim_head_vals.data(),
                    (int) zc_summary.elim_head_keys.size(),
                    &leaf_dirty);
                if(!ver_ok || leaf_dirty != 0) {let_remap_ok = 0;}
            }
            int zc_post_fail_loc = 0;
            if(chk_rc != 0)                                                                      {zc_post_fail_loc |= (1 << 0);}
            if(n_unrec != 0)                                                                     {zc_post_fail_loc |= (1 << 1);}
            if(n_out != 0)                                                                       {zc_post_fail_loc |= (1 << 2);}
            if(!let_remap_ok)                                                                    {zc_post_fail_loc |= (1 << 3);}
            if(NumPart > 0 && !((double) n_crossed < kZeroChurnMaxCrossedFrac * (double) NumPart)) {zc_post_fail_loc |= (1 << 4);}
            if(!let_remap_ok) {zc_post_fail_loc |= ((leaf_dirty & 0x1F) << 8);}
            int zc_post_fail_glob = 0;
            MPI_Allreduce(&zc_post_fail_loc, &zc_post_fail_glob, 1, MPI_INT, MPI_BOR, MPI_COMM_WORLD);
            const int let_remap_all = ((zc_post_fail_glob & (1 << 3)) == 0) ? 1 : 0;
            if(!let_remap_all) {
                zc_diag_post_bits[3]++;
                const int why_glob = (zc_post_fail_glob >> 8) & 0x1F;
                for(int r = 0; r < 5; ++r) {if(why_glob & (1 << r)) {zc_diag_let_why[r]++;}}
            }
            /* Local tree refit + fresh LET does not require direct LET selection remap;
             * only retained-attachment / crosser failures veto the zero-churn migration skip. */
            const int zc_all_ok = ((zc_post_fail_glob & ~((1 << 3) | (0x1F << 8))) == 0) ? 1 : 0;
            if(zc_all_ok)
            {
                if(rearrange_changed && zc_maintain_tree_all)
                {
                    const int nom_ok = gpu_topology_note_nominal_len_rearrange(NumPart, force_treebuild_generation());
                    if(nom_ok)
                    {
                        if(let_remap_all && NTask > 1)
                        {
                            const int apply_ok = gpu_let_refresh_direct_apply_remap(
                                zc_summary.orig_keys.empty() ? NULL : zc_summary.orig_keys.data(),
                                zc_summary.final_vals.empty() ? NULL : zc_summary.final_vals.data(),
                                (int) zc_summary.orig_keys.size(),
                                zc_summary.split_parents.empty() ? NULL : zc_summary.split_parents.data(),
                                zc_summary.split_daughters.empty() ? NULL : zc_summary.split_daughters.data(),
                                (int) zc_summary.split_parents.size(),
                                zc_summary.split_parent_nodes.empty() ? NULL : zc_summary.split_parent_nodes.data(),
                                (int) zc_summary.split_parent_nodes.size(),
                                zc_summary.elim_head_keys.empty() ? NULL : zc_summary.elim_head_keys.data(),
                                zc_summary.elim_head_vals.empty() ? NULL : zc_summary.elim_head_vals.data(),
                                (int) zc_summary.elim_head_keys.size(),
                                NumPart);
                            if(apply_ok) {let_note_zc_rearrange_verified();}
                            else {let_invalidate_direct_refresh();}
                        }
                        else if(NTask > 1)
                        {
                            /* Keep nominal_lens intact so force_tree_try_refit_device() runs
                             * local GPU tree refit + fresh GPU LET on the standing tree. */
                            let_invalidate_direct_refresh();
                        }
                        else
                        {
                            let_note_zc_rearrange_verified();
                        }
                    }
                    else
                    {
                        let_invalidate_direct_refresh();
                        gpu_topology_forget_nominal_lens();
                    }
                }
                else if(!rearrange_changed && zc_maintain_tree_all && pre_ms_has_nominal_lens
                        && NumPart == pre_ms_numpart
                        && !gpu_topology_has_nominal_lens(NumPart, Numnodestree, force_treebuild_generation()))
                {
                    (void) gpu_topology_note_nominal_len_rearrange(NumPart, force_treebuild_generation());
                }
                t_dl_split = timediff(t_dl_p0, my_second());
                g_domain_phase_diag.prep += t_dl_keys;
                g_domain_phase_diag.cost += t_dl_costs;
                g_domain_phase_diag.split += t_dl_split;
                domain_keep_owners_diag_last_winner = KeepFresh;
                domain_light_free_work_arrays();
                domain_particle_leaf_invalidate();
                g_local_leaf_counts_valid = 0;
                domain_trim_sumcost_retained(/*allow_leaf_free=*/1);
                domain_dest_forget();
                gpu_domain_retire_light();
                domain_keys_device_only = false;
                Key = NULL;
                if(DomainCallsSincePeanoOrder > 0) {DomainCallsSincePeanoOrder--;}
                g_consecutive_zero_churn_light++;
                g_domain_light_last_skipped_migration = 1;
#if (DOMAIN_TIMEBINS == 1)
                domain_reset_work_history();
#else
                domain_reset_work_history(0, DOMAIN_WORK_HISTORY_DECAY);
#endif
                t1 = my_second();
                zc_diag_accepts++;
                PRINT_STATUS(" ..lightweight domain zero-churn skip (took %g sec; keys=%.3f costs=%.3f sum=%.3f split=%.3f crossed0=%ld/%d imbal=%.3f consec=%d)",
                             timediff(t0, t1), t_dl_keys, t_dl_costs, t_dl_sum, t_dl_split,
                             n_crossed, NumPart, fast_max_qty_imbal, g_consecutive_zero_churn_light);
                if(ThisTask == 0 && (zc_diag_calls % 40 == 0)) {
                    printf("..zc_diag (cum=%d, acc=%d, post_fail=%d [chk=%d unrec=%d out=%d let=%d crossed=%d] let_why[inv=%d sp2=%d bkt=%d rlf=%d err=%d]): pre_fail[fast_c1=%d alltb=%d rearr=%d wrap=%d topo=%d peano=%d consec=%d imbal=%d]\n",
                           zc_diag_calls, zc_diag_accepts, zc_diag_post_fail,
                           zc_diag_post_bits[0], zc_diag_post_bits[1], zc_diag_post_bits[2],
                           zc_diag_post_bits[3], zc_diag_post_bits[4],
                           zc_diag_let_why[0], zc_diag_let_why[1], zc_diag_let_why[2],
                           zc_diag_let_why[3], zc_diag_let_why[4],
                           zc_diag_pre_bits[0], zc_diag_pre_bits[1], zc_diag_pre_bits[2], zc_diag_pre_bits[3],
                           zc_diag_pre_bits[4], zc_diag_pre_bits[5], zc_diag_pre_bits[6], zc_diag_pre_bits[7]);
                }
                cpu_charge(CPU_DOMAIN, measure_time());
                return;
            }
            zc_diag_post_fail++;
            for(int b = 0; b < 5; ++b) {if(b != 3 && (zc_post_fail_glob & (1 << b))) {zc_diag_post_bits[b]++;}}
        }
        if(ThisTask == 0 && (zc_diag_calls % 40 == 0)) {
            printf("..zc_diag (cum=%d, acc=%d, post_fail=%d [chk=%d unrec=%d out=%d let=%d crossed=%d] let_why[inv=%d sp2=%d bkt=%d rlf=%d err=%d]): pre_fail[fast_c1=%d alltb=%d rearr=%d wrap=%d topo=%d peano=%d consec=%d imbal=%d]\n",
                   zc_diag_calls, zc_diag_accepts, zc_diag_post_fail,
                   zc_diag_post_bits[0], zc_diag_post_bits[1], zc_diag_post_bits[2],
                   zc_diag_post_bits[3], zc_diag_post_bits[4],
                   zc_diag_let_why[0], zc_diag_let_why[1], zc_diag_let_why[2],
                   zc_diag_let_why[3], zc_diag_let_why[4],
                   zc_diag_pre_bits[0], zc_diag_pre_bits[1], zc_diag_pre_bits[2], zc_diag_pre_bits[3],
                   zc_diag_pre_bits[4], zc_diag_pre_bits[5], zc_diag_pre_bits[6], zc_diag_pre_bits[7]);
        }
    }
#endif

    if(rearrange_changed && zc_maintain_tree_all) {
        let_invalidate_direct_refresh();
        gpu_topology_forget_nominal_lens();
    }
    /* Migration is proceeding: retire GPU/topology buffers now while deferring the
     * LIFO myfree(TopNodeNodeIndex/DomainNodeIndex) until domain_light_free_work_arrays()
     * pops the light-decomp work arrays allocated above them. */
    g_consecutive_zero_churn_light = 0;
    source_reach_map_invalidate();
    mode_b_host_tree_invalidate();
    gpu_step_sidx_invalidate_full();
    force_tree_retire_for_repartition_defer_indices();
    TreeReconstructFlag = 1;

    /* flag particles that need to move and accumulate exact export bytes for domain_countToGo() */
    t_dl_split = timediff(t_dl_p0, my_second());
    double t_dl_e0 = my_second();
    int flag_exports_on_device = 0;
    size_t precounted_first_limit = 0;
#if defined(OTH_P0_SCOREBOARD) && defined(OTH_B0_CENSUS)
    b0_finish_light();
#endif
    const size_t exchange_overhead = NTask * (24 * sizeof(int) + 16 * sizeof(MPI_Request));
    const size_t exchange_min_package = sizeof(struct particle_data) + sizeof(struct gas_cell_data) + sizeof(peanokey);
    {
        const size_t first_limit = (FreeBytes > exchange_overhead + exchange_min_package)
                                   ? (FreeBytes - exchange_overhead) : exchange_min_package;
        const uint64_t p_bytes = (uint64_t)(sizeof(struct particle_data) + sizeof(peanokey));
        const uint64_t g_bytes = (uint64_t) sizeof(struct gas_cell_data);
        const uint64_t max_b16 = (first_limit > exchange_min_package) ? (uint64_t)(first_limit - exchange_min_package) : 0ULL;
        const bool have_leaf_dev = (g_domain_particle_leaf_on_device && g_domain_particle_leaf_n == NumPart);
        uint64_t fused_bytes = 0;
        int fused_rc = 0;
        if(have_leaf_dev)
        {
            domain_records_drop();
            domain_dest_forget();
            fused_rc = gpu_domain_dest_flag_and_count_togo(
                DomainTask, NTopleaves, NumPart, ThisTask, NTask, /*grnr=*/-1,
                p_bytes, g_bytes, max_b16, &fused_bytes, toGo, toGoGas);
        }
        if(fused_rc == 1 || fused_rc == 2)
        {
            g_domain_dest_on_device = 1;
            flag_exports_on_device = 1;
            domain_flagged_export_bytes = fused_bytes;
            precounted_first_limit = (fused_rc == 1) ? first_limit : 0;
        }
        else
        {
            domain_flagged_export_bytes = domain_flag_exports(/*grnr=*/-1, &flag_exports_on_device);
        }
    }
    if(!flag_exports_on_device) {light_host_touched_particles = 1;}
    domain_flagged_bytes_valid = 1;
    g_domain_phase_diag.total_mig_mb += (double) domain_flagged_export_bytes / 1.0e6;
    const double migrated_mb = (double) domain_flagged_export_bytes / 1.0e6;
    if(domain_keep_owners_diag_last_winner == KeepCand1) {g_domain_phase_diag.cand1_mig_mb += migrated_mb;}
    if(domain_keep_owners_diag_last_winner == KeepCand2) {g_domain_phase_diag.cand2_mig_mb += migrated_mb;}
    if(domain_keep_owners_diag_last_winner == KeepCand1Repair) {g_domain_phase_diag.cand1_rep_mig_mb += migrated_mb;}
    if(domain_keep_owners_diag_last_winner == KeepCand2Polish) {g_domain_phase_diag.cand2_pol_mig_mb += migrated_mb;}
    if(domain_keep_owners_diag_last_winner == KeepCand2Snap) {g_domain_phase_diag.cand2_snap_mig_mb += migrated_mb;}
    domain_keep_owners_diag_last_winner = KeepFresh;

    /* exchange particles */
    int ret; size_t exchange_limit;
    DomainExchangePrefetchInfo exch_info = {0, 0, 0, 0, 0, 0};
    int exchange_gpu_survived = 1, exchange_device_written = 1;
    do
    {
        /* arena-capacity guard. FreeBytes is size_t, so the old `FreeBytes - overhead`
         * underflowed (never <=0) when the arena was too small -- a dead check that let
         * exchange-OOM fall through to the rank-divergent allocator. Guard explicitly and
         * request a graceful symmetric stop (drained at the all-rank poll below). */
        if(FreeBytes <= exchange_overhead + exchange_min_package) {
            printf("task=%d: domain exchange arena exhausted (FreeBytes=%g MB)\n", ThisTask, FreeBytes / (1024.0 * 1024.0));
            endrun(90000012);
            exchange_limit = exchange_min_package;   /* avoid size_t underflow; poll below exits before use */
        } else {
            exchange_limit = FreeBytes - exchange_overhead;
        }
        int post_cap_checked = 0;
        ret = domain_countToGo(exchange_limit, precounted_first_limit, &post_cap_checked);
        precounted_first_limit = 0;
        /* predicted post-exchange occupancy from the toGo/toGet just computed -- guard
         * BEFORE domain_exchange() receives into P[]/CellP[] so an overflow never overruns
         * the arrays (per-rank condition, drained at the all-rank poll). */
        {
            int n; long long ng_out = 0, ng_in = 0, gas_out = 0, gas_in = 0;
            for(n = 0; n < NTask; n++) {ng_out += toGo[n]; ng_in += toGet[n]; gas_out += toGoGas[n]; gas_in += toGetGas[n];}
            dl_togo_local += ng_out;
            if(!post_cap_checked) {
                if((long long)NumPart - ng_out + ng_in > All.MaxPart)    {endrun(90000015);}
                if((long long)N_gas   - gas_out + gas_in > All.MaxPartGas) {endrun(90000016);}
            }
        }
        if(!post_cap_checked) {
            gizmo_exit_bad_stop_if_requested("domain:exchange_capacity");
        }
        DomainExchangePrefetchInfo pass_info = {0, 0, 0, 0, 0, 0, 0, 0};
        domain_exchange_with_prefetch(&pass_info);
#if defined(SINK_CR_INJECTION_AT_TERMINATION)
        if(!pass_info.sink_cr_polled)
        {
            int loc_sc = transport_substep_get_sink_cr_injection_pending(), glob_sc = 0;
            MPI_Allreduce(&loc_sc, &glob_sc, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
            if(glob_sc) {transport_substep_note_sink_cr_injection_pending();}
        }
#endif
        light_host_touched_particles |= domain_keys_host_read;
        /* Prefetch host-written ranges per pass immediately so a subsequent zero-traffic pass
         * cannot overwrite the range bounds before post-exchange prefetch runs. */
        if(!light_host_touched_particles && pass_info.gpu_survived && !pass_info.device_written &&
           (pass_info.gas_count > 0 || pass_info.other_count > 0))
        {
            const double p_t0 = my_second();
            gpu_particles_arena_prefetch_ranges_both(pass_info.gas_start, pass_info.gas_count,
                                                     pass_info.gas_start, pass_info.gas_count,
                                                     pass_info.other_start, pass_info.other_count);
            g_domain_phase_diag.post_pref += timediff(p_t0, my_second());
            pass_info.device_written = 1;
        }
        exchange_gpu_survived = exchange_gpu_survived && pass_info.gpu_survived;
        exchange_device_written = exchange_device_written && pass_info.device_written;
        exch_info = pass_info;
        if(!pass_info.stop_polled) {gizmo_exit_bad_stop_if_requested("domain:exchange");}
    }
    while(ret > 0);
    exch_info.gpu_survived = exchange_gpu_survived;
    exch_info.device_written = exchange_device_written;

    domain_light_free_work_arrays();
    force_tree_pop_retired_toptree_indices();
    domain_particle_leaf_invalidate();
    g_local_leaf_counts_valid = 0;
    domain_trim_sumcost_retained(/*allow_leaf_free=*/1);
    domain_dest_forget();
    gpu_domain_retire_light();   /* retain bounded device scratch for the next light repartition */

    t_dl_exch = timediff(t_dl_e0, my_second());
    g_domain_phase_diag.prep += t_dl_keys;
    g_domain_phase_diag.cost += t_dl_costs;
    g_domain_phase_diag.split += t_dl_split;
    const double light_post_t0 = my_second();
    t1 = my_second();
    PRINT_STATUS(" ..lightweight domain repartition done. (took %g sec%s; keys=%.3f costs=%.3f sum=%.3f split=%.3f exch=%.3f toGo0=%lld/%d)",
                 timediff(t0, t1), kept_owners ? "; segments kept with their owners" : "",
                 t_dl_keys, t_dl_costs, t_dl_sum, t_dl_split, t_dl_exch, dl_togo_local, NumPart);
    cpu_charge(CPU_DOMAIN, measure_time());

    /* Host keys, when needed, alias PersistentKey. The next decomposition rebuilds them. */
    domain_keys_device_only = false;
    Key = NULL; /* detach alias after exchange */

    /* Preserve the 20-call Peano-Hilbert locality reorder cadence even as MAX_LIGHT_REPARTITIONS
     * scales up: reorders local P[]/CellP[] on device without rebuilding the global top tree. */
    int particles_ordered = 0, peano_on_host = 0;
#ifdef SUBFIND
    if(GrNr < 0)
#endif
    {
        if(DomainCallsSincePeanoOrder >= MAX_DOMAIN_CALLS_BETWEEN_PEANO_ORDERS)
        {
            if(gpu_domain_build_keys(NumPart))
            {
                Key = NULL; /* resident in device g_keys; peano_hilbert_order reads g_keys directly on GPU */
            }
            else
            {
                Key = PersistentKey;
                light_host_touched_particles = 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, NumPart))
#endif
                for(int k = 0; k < NumPart; k++) {Key[k] = domain_peano_key(k);}
            }
            particles_ordered = peano_hilbert_order(&peano_on_host);
            DomainCallsSincePeanoOrder = 0;
            gizmo_exit_bad_stop_if_requested("domain:peano_order_light");
            if(peano_on_host) {light_host_touched_particles = 1;}
            cpu_charge(CPU_PEANO, measure_time());
            mg_free_kept_amg_hierarchy(1);
            Key = NULL;
        }
    }

    double post_phase_t0 = my_second();
    force_treeallocate(domain_tree_maxnodes(), All.MaxPartExpandable, -1, (UseAllTimeBins == 0) ? force_tree_remembered_foreign_slots() : 0);   /* group finding gets none */
    g_domain_phase_diag.post_tree += timediff(post_phase_t0, my_second());
    post_phase_t0 = my_second();
    /* Rows a host receive wrote can sit in host pages: move them in one batch rather than fault them
     * over. Rows the direct exchange decoded were written by the device, so their pages are in HBM. */
    if(!light_host_touched_particles && exch_info.gpu_survived && !exch_info.device_written)
    {
        gpu_particles_arena_prefetch_ranges_both(exch_info.gas_start, exch_info.gas_count,
                                                  exch_info.gas_start, exch_info.gas_count,
                                                  exch_info.other_start, exch_info.other_count);
    }
    g_domain_phase_diag.post_pref += timediff(post_phase_t0, my_second());
    post_phase_t0 = my_second();
    wakeup_sidecar_invalidate();   /* particle slots changed; the device time-bin rebuild can refresh the sidecar */
    int mem_ledger_grew_any = 0;
    /* Fuses force_treeallocate stop poll + NumForceUpdate sum + optional OUTPUT_ADDITIONAL_RUNINFO
     * memory-ledger pigeonhole growth hint into ONE collective MPI_Allreduce. */
    reconstruct_timebins_and_poll(peano_on_host && !gizmo_particle_storage_is_device_resident(), true, &mem_ledger_grew_any);
    g_domain_phase_diag.post_tb += timediff(post_phase_t0, my_second());
    post_phase_t0 = my_second();
    domain_particle_layout_changed("domain_Decomposition_light", particles_ordered, (!light_host_touched_particles && exch_info.gpu_survived) ? 1 : 0);
    step_timebin_layout_published();
    g_domain_phase_diag.post_lay += timediff(post_phase_t0, my_second());
    gpu_domain_retire_light();   /* timebin reconstruction can reuse scratch */
#ifdef OUTPUT_ADDITIONAL_RUNINFO
    if(mem_ledger_grew_any) {report_memory_ledger_on_growth("post-domain-light");}
#endif
#if (DOMAIN_TIMEBINS == 1)
    (void) preserve_work_history;
    if(UseAllTimeBins == 0) {domain_reset_work_history();}
#else
    if(UseAllTimeBins == 0 && !preserve_work_history) {domain_reset_work_history(0, DOMAIN_WORK_HISTORY_DECAY);}
#endif
    g_domain_phase_diag.post_ph += timediff(light_post_t0, my_second());
}


/* One rank's worst holding relative to its bound in the targeted locality solver, ordered worst first:
   the larger excess, then the lower quantity, then the lower rank. */
struct keep_owners_rank {double excess; int quantity, task;};
static bool keep_owners_rank_worse(const keep_owners_rank &a, const keep_owners_rank &b)
{
    return (a.excess > b.excess) || (a.excess == b.excess && (a.quantity < b.quantity || (a.quantity == b.quantity && a.task < b.task)));
}

/* Number of balanced quantities active in the current decomposition (matches domain_assign_load_or_work_balanced). */
static int domain_keep_owners_num_quantities(int *has_subcycle_out, int *has_cooling_out, int *has_grav_out,
                                             int *base_quantities_out)
{
#if (DOMAIN_TIMEBINS == 1)
    const int base_quantities = 4 + 2 * NumTimeBinsToBeBalanced;
#else
    const int base_quantities = 4;
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    const int has_subcycle = (domainWorkSubcycle != NULL && SubcycleWorkTotal > 0.0) ? g_subcycle_bands_filled : 0;
#else
    const int has_subcycle = 0;
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
    const int has_cooling = (domainWorkCooling != NULL && CoolingWorkActive && CoolingWorkTotal > 0.0) ? g_cooling_bands_filled : 0;
#else
    const int has_cooling = 0;
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
    const int has_grav = (domainWorkGravBins != NULL && GravBandsActive && GravBandWorkTotal > 0.0) ? g_grav_bands_filled : 0;
#else
    const int has_grav = 0;
#endif
    if(has_subcycle_out) {*has_subcycle_out = has_subcycle;}
    if(has_cooling_out) {*has_cooling_out = has_cooling;}
    if(has_grav_out) {*has_grav_out = has_grav;}
    if(base_quantities_out) {*base_quantities_out = base_quantities;}
    return base_quantities + has_subcycle + has_cooling + has_grav;
}

/* Minimum fair-share ceiling (2%) for locality-preserving ownership bounds: never loosens any quantity whose
 * fresh baseline maximum is already >2% above fair share (exact bq preserved on imbalanced bottlenecks such as
 * DOMAIN_TIMEBINS=1 gravity bins), while allowing sub-2% needle-point bounds to absorb 0.5-2% drift so
 * multi-quantity over-fitting does not reject 90%+ resident maps and trigger a full-box particle shuffle.
 * Memory caps (DomainMaxPartLocal / DomainMaxGasLocal) remain strict hard bounds. */
/* Exact-floor constant declared above domain_Decomposition_light. */

/* Single-source-of-truth selector mapping balanced quantity index `q` to its per-leaf array. */
static inline void domain_keep_owners_select_array(int q, int base_quantities, int has_subcycle, int has_cooling,
                                                   int has_grav, const float **farr_out, const int **iarr_out)
{
    const float *farr = NULL;
    const int   *iarr = NULL;
    if(q == 0)      {farr = domainWork;}
    else if(q == 1) {iarr = domainCount;}
    else if(q == 2) {farr = domainWorkGas;}
    else if(q == 3) {iarr = domainCountGas;}
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    else if(has_subcycle > 0 && q >= base_quantities && q < base_quantities + has_subcycle)
    {
        const int sb = q - base_quantities;
        farr = domainWorkSubcycle + (size_t) sb * (size_t) NTopleaves;
    }
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
    else if(has_cooling > 0 && q >= base_quantities + has_subcycle && q < base_quantities + has_subcycle + has_cooling)
    {
        const int cb = q - (base_quantities + has_subcycle);
        farr = domainWorkCooling + (size_t) cb * (size_t) NTopleaves;
    }
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
    else if(has_grav > 0 && q >= base_quantities + has_subcycle + has_cooling && q < base_quantities + has_subcycle + has_cooling + has_grav)
    {
        const int gb = q - (base_quantities + has_subcycle + has_cooling);
        farr = domainWorkGravBins + (size_t) gb * (size_t) NTopleaves;
    }
#endif
#if (DOMAIN_TIMEBINS == 1)
    else {
        const int k = (q - 4) % NumTimeBinsToBeBalanced;
        farr = (q - 4 < NumTimeBinsToBeBalanced)
             ? (domainBinGravCost  + (size_t) k * (size_t) NTopleaves)
             : (domainBinHydroCost + (size_t) k * (size_t) NTopleaves);
    }
#endif
    (void) base_quantities; (void) has_subcycle; (void) has_cooling; (void) has_grav;
    *farr_out = farr;
    *iarr_out = iarr;
}

/* Compute per-quantity bounds (`bound[q] = max(bq, fair_q * DOMAIN_KEEP_OWNERS_FAIR_SHARE_FLOOR)`, clamped to
 * memory caps) and roundoff allowances (`roundoff[q]`) from the currently installed baseline `DomainTask[]`.
 * Every rank reads identical globally reduced leaf arrays. */
static void domain_keep_owners_baseline_bounds(int n_quantities, int base_quantities, int has_subcycle, int has_cooling,
                                               int has_grav, double fair_share_floor, std::vector<double> &bound,
                                               std::vector<double> &roundoff, bool record_fresh_share = false)
{
    bound.assign((size_t) n_quantities, 0.0);
    roundoff.assign((size_t) n_quantities, 0.0);
    int nblk = 1;
#ifdef _OPENMP
    const int threaded = gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long) n_quantities * (long long) NTopleaves);
    if(threaded && n_quantities > 1) {nblk = omp_get_max_threads();}
#endif
    if(nblk < 1) {nblk = 1;}
    if(nblk > n_quantities && n_quantities > 0) {nblk = n_quantities;}
    std::vector<double> thr_hold((size_t) nblk * (size_t) NTask, 0.0);
    std::vector<double> fresh_share((size_t) n_quantities, 0.0);

#ifdef _OPENMP
#pragma omp parallel num_threads(nblk) if(threaded && nblk > 1)
#endif
    {
#ifdef _OPENMP
        const int tid = (threaded && nblk > 1) ? omp_get_thread_num() : 0;
#else
        const int tid = 0;
#endif
        double *task_hold = thr_hold.data() + (size_t) tid * (size_t) NTask;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for(int q = 0; q < n_quantities; q++)
        {
            const float *farr = NULL;
            const int   *iarr = NULL;
            domain_keep_owners_select_array(q, base_quantities, has_subcycle, has_cooling, has_grav, &farr, &iarr);
            std::fill(task_hold, task_hold + NTask, 0.0);
            double tot_q = 0.0;
            if(farr)
            {
                for(int leaf = 0; leaf < NTopleaves; leaf++)
                {
                    const double v = (double) farr[leaf];
                    tot_q += v;
                    task_hold[(size_t) DomainTask[leaf]] += v;
                }
            }
            else if(iarr)
            {
                for(int leaf = 0; leaf < NTopleaves; leaf++)
                {
                    const double v = (double) iarr[leaf];
                    tot_q += v;
                    task_hold[(size_t) DomainTask[leaf]] += v;
                }
            }
            double bq = 0.0;
            for(int t = 0; t < NTask; t++) {if(task_hold[(size_t) t] > bq) {bq = task_hold[(size_t) t];}}
            fresh_share[(size_t) q] = (tot_q > 0.0) ? (bq / tot_q) : 0.0;
            const double fair_q = (NTask > 0) ? (tot_q / (double) NTask) : tot_q;
            double b_tol = DMAX(bq, fair_q * fair_share_floor);
            if(q == 1 && (double) DomainMaxPartLocal > bq && b_tol > (double) DomainMaxPartLocal) {b_tol = (double) DomainMaxPartLocal;}
            if(q == 3 && (double) DomainMaxGasLocal  > bq && b_tol > (double) DomainMaxGasLocal)  {b_tol = (double) DomainMaxGasLocal;}
            bound[(size_t) q] = b_tol;
            roundoff[(size_t) q] = 1.0e-9 * b_tol + 1.0e-12 * tot_q;
        }
    }
#ifdef SUBFIND
    const bool record_fresh = (GrNr < 0) && record_fresh_share;
#else
    const bool record_fresh = record_fresh_share;
#endif
    if(record_fresh)
    {
        g_last_fresh_task_share = std::move(fresh_share);
        g_last_fresh_task_nq = n_quantities;
        g_last_fresh_task_base_q = base_quantities;
        g_last_fresh_task_sub_q = has_subcycle;
        g_last_fresh_task_cool_q = has_cooling;
        g_last_fresh_task_grav_q = has_grav;
    }
}

/* Fill per-segment quantity table `seg[s * n_quantities + q]` for segments `[seg_start[s], seg_end[s]]`. */
static void domain_keep_owners_fill_seg_table(int n_segments, const int *seg_start, const int *seg_end,
                                              int n_quantities, int base_quantities, int has_subcycle, int has_cooling,
                                              int has_grav, std::vector<double> &seg)
{
    seg.assign((size_t) n_segments * (size_t) n_quantities, 0.0);
#ifdef _OPENMP
    const int threaded = gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long) n_quantities * (long long) NTopleaves);
#pragma omp parallel for schedule(static) if(threaded && n_quantities > 1)
#endif
    for(int q = 0; q < n_quantities; q++)
    {
        const float *farr = NULL;
        const int   *iarr = NULL;
        domain_keep_owners_select_array(q, base_quantities, has_subcycle, has_cooling, has_grav, &farr, &iarr);
        if(farr)
        {
            for(int s = 0; s < n_segments; s++)
            {
                double sum = 0.0;
                for(int leaf = seg_start[s]; leaf <= seg_end[s]; leaf++) {sum += (double) farr[leaf];}
                seg[(size_t) s * (size_t) n_quantities + (size_t) q] = sum;
            }
        }
        else if(iarr)
        {
            for(int s = 0; s < n_segments; s++)
            {
                double sum = 0.0;
                for(int leaf = seg_start[s]; leaf <= seg_end[s]; leaf++) {sum += (double) iarr[leaf];}
                seg[(size_t) s * (size_t) n_quantities + (size_t) q] = sum;
            }
        }
    }
}

struct DomainOwnerPrefs {
    struct Entry {int owner; long long bytes;};
    Entry entries[4] = {{-1, 0}, {-1, 0}, {-1, 0}, {-1, 0}};
    Entry *overlap = nullptr;
    int overlap_size = 0;

    void insert(int owner, long long bytes)
    {
        overlap[overlap_size++] = {owner, bytes};
        for(auto &e : entries)
        {
            if(bytes > e.bytes || (bytes == e.bytes && owner < e.owner))
            {
                std::swap(owner, e.owner);
                std::swap(bytes, e.bytes);
            }
        }
    }

    long long bytes_on(int owner) const
    {
        for(int i = 0; i < overlap_size; i++) {if(overlap[i].owner == owner) {return overlap[i].bytes;}}
        return 0;
    }
};

/* Build a deterministic balanced initial segment->rank assignment (every rank gets exactly `multipledomains`
 * segments) seeded from preferred resident owners `(pref_owner[s], pref_bytes[s])`. Segments that fit their
 * preferred owner's slot count and memory cap stay home; overflow segments are placed greedily by probing a
 * deterministic window of up to 64 open ranks (falling back to the lowest-score open rank if none fits the cap,
 * leaving feasibility repair to the swap solver and memory-cap check). Returns 1 if a complete seed was formed,
 * 0 if no open rank remained. */
static int domain_seed_owners_from_prefs(int multipledomains, const std::vector<double> &seg, int n_quantities,
                                         const std::vector<double> &bound, const std::vector<double> &roundoff,
                                         const std::vector<int> &pref_owner, const std::vector<double> &pref_bytes,
                                         std::vector<int> &out_owner, const std::vector<DomainOwnerPrefs> *prefs = nullptr)
{
    const int n_segments = multipledomains * NTask;
    out_owner.assign((size_t) n_segments, -1);
    std::vector<int> order((size_t) n_segments);
    for(int s = 0; s < n_segments; s++) {order[(size_t) s] = s;}
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if(pref_bytes[(size_t) a] != pref_bytes[(size_t) b]) {return pref_bytes[(size_t) a] > pref_bytes[(size_t) b];}
        return a < b;
    });

    const double cap_particles = DOMAIN_MEMORY_SAFETY_FRACTION * DomainMaxPartLocal;
    const double cap_gas       = DOMAIN_MEMORY_SAFETY_FRACTION * DomainMaxGasLocal;
    std::vector<int> per_task((size_t) NTask, 0);
    /* Track ALL balanced quantities (work, load, gas work, gas load, per-timebin grav/hydro, subcycle)
     * so overflow placement minimizes the true max normalized excess instead of only (work, load, gas). */
    std::vector<double> t_held((size_t) NTask * (size_t) n_quantities, 0.0);
    std::vector<double> inv_lim((size_t) n_quantities, 0.0);
    for(int q = 0; q < n_quantities; q++)
    {
        const double lim = bound[(size_t) q] + roundoff[(size_t) q];
        inv_lim[(size_t) q] = (lim > 0.0) ? (1.0 / lim) : 0.0;
    }

    auto try_seat = [&](int s, int t) {
        if(t < 0 || t >= NTask || per_task[t] >= multipledomains) {return false;}
        const double *srow = &seg[(size_t) s * n_quantities];
        double *hrow = &t_held[(size_t) t * n_quantities];
        if(hrow[1] + srow[1] > cap_particles || hrow[3] + srow[3] > cap_gas) {return false;}
        for(int q = 0; q < n_quantities; q++)
        {
            const double lim = bound[q] + roundoff[q];
            if(lim > 0.0 && hrow[q] + srow[q] > lim) {return false;}
        }
        out_owner[s] = t;
        per_task[t]++;
        for(int q = 0; q < n_quantities; q++) {hrow[q] += srow[q];}
        return true;
    };

    std::vector<int> overflow;
    overflow.reserve((size_t) n_segments);
    for(int s : order)
    {
        if(!try_seat(s, pref_owner[s])) {overflow.push_back(s);}
    }
    /* Give all first choices a chance before seating alternate owners. */
    if(prefs)
    {
        size_t pending = 0;
        for(int s : overflow)
        {
            const auto &entries = (*prefs)[s].entries;
            for(size_t i = 1; i < sizeof(entries) / sizeof(entries[0]); i++)
            {
                if(entries[i].owner < 0 || try_seat(s, entries[i].owner)) {break;}
            }
            if(out_owner[s] < 0) {overflow[pending++] = s;}
        }
        overflow.resize(pending);
    }

    if(!overflow.empty())
    {
        std::vector<double> seg_heavy((size_t) n_segments, 0.0);
        for(int s : overflow)
        {
            const double *srow = &seg[(size_t) s * (size_t) n_quantities];
            double mx = 0.0;
            for(int q = 0; q < n_quantities; q++)
            {
                const double v = srow[q] * inv_lim[(size_t) q];
                if(v > mx) {mx = v;}
            }
            seg_heavy[(size_t) s] = mx;
        }
        std::sort(overflow.begin(), overflow.end(), [&](int a, int b) {
            if(seg_heavy[(size_t) a] != seg_heavy[(size_t) b]) {return seg_heavy[(size_t) a] > seg_heavy[(size_t) b];}
            return a < b;
        });
        /* Flat L1-resident indexed binary min-heap of open ranks ordered by ascending (key, task),
         * bit-identical to std::set<std::pair<double, int>> with zero per-node heap allocations. */
        struct IndexedTaskMinHeap {
            std::vector<int> heap;
            std::vector<int> pos;
            std::vector<double> key;
            int sz = 0;
            void init(int ntask) {
                heap.resize((size_t) ntask);
                pos.assign((size_t) ntask, -1);
                key.assign((size_t) ntask, 0.0);
                sz = 0;
            }
            inline bool less_task(int a, int b) const {
                const double ka = key[(size_t) a], kb = key[(size_t) b];
                return (ka < kb) || (ka == kb && a < b);
            }
            inline void sift_up(int i) {
                const int t = heap[(size_t) i];
                while(i > 0) {
                    const int p = (i - 1) >> 1;
                    if(!less_task(t, heap[(size_t) p])) {break;}
                    heap[(size_t) i] = heap[(size_t) p];
                    pos[(size_t) heap[(size_t) i]] = i;
                    i = p;
                }
                heap[(size_t) i] = t;
                pos[(size_t) t] = i;
            }
            inline void sift_down(int i) {
                const int t = heap[(size_t) i];
                while(true) {
                    const int l = (i << 1) + 1;
                    if(l >= sz) {break;}
                    const int r = l + 1;
                    const int c = (r < sz && less_task(heap[(size_t) r], heap[(size_t) l])) ? r : l;
                    if(!less_task(heap[(size_t) c], t)) {break;}
                    heap[(size_t) i] = heap[(size_t) c];
                    pos[(size_t) heap[(size_t) i]] = i;
                    i = c;
                }
                heap[(size_t) i] = t;
                pos[(size_t) t] = i;
            }
            inline void push(int t, double val) {
                key[(size_t) t] = val;
                const int i = sz++;
                heap[(size_t) i] = t;
                pos[(size_t) t] = i;
                sift_up(i);
            }
            inline void update(int t, double val) {
                const int i = pos[(size_t) t];
                if(i < 0) {return;}
                const double old = key[(size_t) t];
                key[(size_t) t] = val;
                if(val < old) {sift_up(i);}
                else if(val > old) {sift_down(i);}
            }
            inline void erase(int t) {
                const int i = pos[(size_t) t];
                if(i < 0) {return;}
                const int last = heap[(size_t) --sz];
                pos[(size_t) t] = -1;
                if(i < sz) {
                    heap[(size_t) i] = last;
                    pos[(size_t) last] = i;
                    sift_up(i);
                    sift_down(i);
                }
            }
            /* Read-only top-k extraction in exact ascending (key, task) order via a fixed stack frontier. */
            inline int top_k(int k_max, int *out) const {
                if(sz <= 0 || k_max <= 0) {return 0;}
                constexpr int MAX_TOP_K = 64;
                int lim = (k_max < sz) ? k_max : sz;
                if(lim > MAX_TOP_K) {lim = MAX_TOP_K;}
                int f_idx[MAX_TOP_K + 1];
                int f_sz = 1;
                f_idx[0] = 0;
                int n_out = 0;
                auto f_push = [&](int hi) {
                    int fi = f_sz++;
                    while(fi > 0) {
                        const int fp = (fi - 1) >> 1;
                        if(!less_task(heap[(size_t) hi], heap[(size_t) f_idx[fp]])) {break;}
                        f_idx[fi] = f_idx[fp];
                        fi = fp;
                    }
                    f_idx[fi] = hi;
                };
                while(n_out < lim && f_sz > 0) {
                    const int best_hi = f_idx[0];
                    const int last_hi = f_idx[--f_sz];
                    if(f_sz > 0) {
                        int fi = 0;
                        while(true) {
                            const int fl = (fi << 1) + 1;
                            if(fl >= f_sz) {break;}
                            const int fr = fl + 1;
                            const int fc = (fr < f_sz && less_task(heap[(size_t) f_idx[fr]], heap[(size_t) f_idx[fl]])) ? fr : fl;
                            if(!less_task(heap[(size_t) f_idx[fc]], heap[(size_t) last_hi])) {break;}
                            f_idx[fi] = f_idx[fc];
                            fi = fc;
                        }
                        f_idx[fi] = last_hi;
                    }
                    out[n_out++] = heap[(size_t) best_hi];
                    if(n_out < lim) {
                        const int cl = (best_hi << 1) + 1;
                        if(cl < sz) {f_push(cl);}
                        if(cl + 1 < sz) {f_push(cl + 1);}
                    }
                }
                return n_out;
            }
        };

        IndexedTaskMinHeap open_by_score;
        open_by_score.init(NTask);
        std::vector<IndexedTaskMinHeap> open_by_qty((size_t) n_quantities);
        for(int q = 0; q < n_quantities; q++)
        {
            if(inv_lim[(size_t) q] > 0.0) {open_by_qty[(size_t) q].init(NTask);}
        }
        auto compute_task_score = [&](int t) -> double {
            const double *hrow = &t_held[(size_t) t * (size_t) n_quantities];
            double sc = 0.0;
            for(int q = 0; q < n_quantities; q++)
            {
                if(inv_lim[(size_t) q] <= 0.0) {continue;}
                const double v = hrow[q] * inv_lim[(size_t) q];
                if(v > sc) {sc = v;}
            }
            return sc;
        };
        for(int t = 0; t < NTask; t++)
        {
            if(per_task[(size_t) t] < multipledomains)
            {
                open_by_score.push(t, compute_task_score(t));
                const double *hrow = &t_held[(size_t) t * (size_t) n_quantities];
                for(int q = 0; q < n_quantities; q++)
                {
                    if(inv_lim[(size_t) q] > 0.0) {open_by_qty[(size_t) q].push(t, hrow[q]);}
                }
            }
        }
        constexpr int K_PROBE_QTY   = 32;
        constexpr int K_PROBE_SCORE = 32;
        int cand_tasks[K_PROBE_QTY + K_PROBE_SCORE];
        int score_probe[K_PROBE_SCORE];
        for(size_t oi = 0; oi < overflow.size(); oi++)
        {
            const int s = overflow[oi];
            if(open_by_score.sz == 0) {return 0;}
            const double *srow = &seg[(size_t) s * (size_t) n_quantities];
            const double sl = srow[1];
            const double sg = srow[3];
            int q_dom = -1;
            double v_dom = -1.0;
            for(int q = 0; q < n_quantities; q++)
            {
                if(inv_lim[(size_t) q] <= 0.0) {continue;}
                const double v = srow[q] * inv_lim[(size_t) q];
                if(v > v_dom) {v_dom = v; q_dom = q;}
            }
            int n_cand = 0;
            if(q_dom >= 0)
            {
                n_cand = open_by_qty[(size_t) q_dom].top_k(K_PROBE_QTY, cand_tasks);
            }
            {
                const int n_sc = open_by_score.top_k(K_PROBE_SCORE, score_probe);
                for(int j = 0; j < n_sc; j++)
                {
                    const int t = score_probe[j];
                    int dup = 0;
                    for(int i = 0; i < n_cand; i++) {if(cand_tasks[i] == t) {dup = 1; break;}}
                    if(!dup) {cand_tasks[n_cand++] = t;}
                }
            }
            int best_fit = -1, best_any = -1;
            double score_fit = 1.0e30, score_any = 1.0e30;
            for(int ci = 0; ci < n_cand; ci++)
            {
                const int t = cand_tasks[ci];
                const double *hrow = &t_held[(size_t) t * (size_t) n_quantities];
                double sc = 0.0;
                for(int q = 0; q < n_quantities; q++)
                {
                    if(inv_lim[(size_t) q] <= 0.0) {continue;}
                    const double r_after = (hrow[q] + srow[q]) * inv_lim[(size_t) q];
                    if(r_after > sc) {sc = r_after;}
                }
                const int fits = (hrow[1] + sl <= cap_particles && hrow[3] + sg <= cap_gas) ? 1 : 0;
                if(fits && (best_fit < 0 || sc < score_fit || (sc == score_fit && t < best_fit)))
                {
                    best_fit = t; score_fit = sc;
                }
                if(best_any < 0 || sc < score_any || (sc == score_any && t < best_any))
                {
                    best_any = t; score_any = sc;
                }
            }
            const int chosen = (best_fit >= 0) ? best_fit : best_any;
            double *hrow = &t_held[(size_t) chosen * (size_t) n_quantities];
            out_owner[(size_t) s] = chosen;
            per_task[(size_t) chosen]++;
            for(int q = 0; q < n_quantities; q++) {hrow[q] += srow[q];}
            if(per_task[(size_t) chosen] < multipledomains)
            {
                open_by_score.update(chosen, compute_task_score(chosen));
                for(int q = 0; q < n_quantities; q++)
                {
                    if(inv_lim[(size_t) q] > 0.0) {open_by_qty[(size_t) q].update(chosen, hrow[q]);}
                }
            }
            else
            {
                open_by_score.erase(chosen);
                for(int q = 0; q < n_quantities; q++)
                {
                    if(inv_lim[(size_t) q] > 0.0) {open_by_qty[(size_t) q].erase(chosen);}
                }
            }
        }
    }
    return 1;
}

/* Deterministic, targeted multi-objective swap solver: starting from `init_owner` (where every rank holds
 * `multipledomains` segments), swaps whole segments off the worst-excess rank until every balanced quantity on
 * every rank satisfies `held[t][q] <= bound[q] + roundoff[q]` (excess <= 1.0) while respecting both memory caps.
 * Uses lexicographic worst-rank descent (`max(r1, r2) < old_r1 * (1 - 1e-12)`) so multi-rank ties at the global
 * maximum never block progress, prefers swaps with lower marginal byte migration relative to `(home_owner, home_bytes)`,
 * and bounds total pair evaluations strictly. Purely rank-uniform over globally reduced inputs; returns 1 on success
 * (`out_owner` filled), 0 otherwise. */
static int domain_targeted_keep_owners_solve(int multipledomains,
                                             const std::vector<double> &seg, int n_quantities,
                                             const std::vector<double> &bound, const std::vector<double> &roundoff,
                                             const std::vector<int> &init_owner,
                                             const std::vector<int> &home_owner, const std::vector<double> &home_bytes,
                                             std::vector<int> &out_owner, int *fail_quantity,
                                             long long max_pair_evals_cap)
{
    const int n_segments = multipledomains * NTask;
    if((int) init_owner.size() != n_segments) {return 0;}
    std::vector<int> per_task((size_t) NTask, 0);
    for(int s = 0; s < n_segments; s++)
    {
        if(init_owner[(size_t) s] < 0 || init_owner[(size_t) s] >= NTask) {return 0;}
        per_task[(size_t) init_owner[(size_t) s]]++;
    }
    for(int t = 0; t < NTask; t++) {if(per_task[(size_t) t] != multipledomains) {return 0;}}

    std::vector<double> held((size_t) NTask * (size_t) n_quantities, 0.0);
    std::vector<int> owner(init_owner);
    std::vector<int> segments_of((size_t) n_segments, 0);
    std::vector<int> slot((size_t) n_segments, 0);
    std::fill(per_task.begin(), per_task.end(), 0);

    const double p_bytes = (double)(sizeof(struct particle_data) + sizeof(peanokey));
    const double g_bytes = (double) sizeof(struct gas_cell_data);
    std::vector<double> seg_bytes((size_t) n_segments, 0.0);
    double sum_seg_bytes = 0.0;
    for(int s = 0; s < n_segments; s++)
    {
        const int t = owner[(size_t) s];
        slot[(size_t) s] = per_task[(size_t) t]++;
        segments_of[(size_t) t * (size_t) multipledomains + (size_t) slot[(size_t) s]] = s;
        for(int q = 0; q < n_quantities; q++)
        {
            held[(size_t) t * (size_t) n_quantities + (size_t) q] += seg[(size_t) s * (size_t) n_quantities + (size_t) q];
        }
        const double b = seg[(size_t) s * (size_t) n_quantities + 1] * p_bytes + seg[(size_t) s * (size_t) n_quantities + 3] * g_bytes;
        seg_bytes[(size_t) s] = b;
        sum_seg_bytes += b;
    }
    const double avg_seg_bytes = (n_segments > 0 && sum_seg_bytes > 0.0) ? (sum_seg_bytes / (double) n_segments) : 1.0;

    std::vector<double> rank_excess((size_t) NTask, 0.0);
    std::vector<int> rank_quantity((size_t) NTask, -1);
    auto excess_of = [&](int t, int &q_out) -> double {
        double w = 0.0; q_out = -1;
        const double *ht = &held[(size_t) t * (size_t) n_quantities];
        for(int q = 0; q < n_quantities; q++)
        {
            if(bound[(size_t) q] <= 0.0) {continue;}
            const double r = (ht[q] - roundoff[(size_t) q]) / bound[(size_t) q];
            if(r > w) {w = r; q_out = q;}
        }
        return w;
    };
    /* Flat indexed binary max-heap for worst-rank tracking (exact keep_owners_rank_worse ordering,
     * zero dynamic allocations per swap). */
    std::vector<keep_owners_rank> ranked_heap;
    std::vector<int> ranked_pos((size_t) NTask, -1);
    ranked_heap.reserve((size_t) NTask);
    auto ranked_swap = [&](int i, int j) {
        keep_owners_rank tmp = ranked_heap[(size_t) i];
        ranked_heap[(size_t) i] = ranked_heap[(size_t) j];
        ranked_heap[(size_t) j] = tmp;
        ranked_pos[(size_t) ranked_heap[(size_t) i].task] = i;
        ranked_pos[(size_t) ranked_heap[(size_t) j].task] = j;
    };
    auto ranked_sift_up = [&](int i) {
        while(i > 0)
        {
            const int p = (i - 1) >> 1;
            if(!keep_owners_rank_worse(ranked_heap[(size_t) i], ranked_heap[(size_t) p])) {break;}
            ranked_swap(i, p);
            i = p;
        }
    };
    auto ranked_sift_down = [&](int i) {
        const int sz = (int) ranked_heap.size();
        for(;;)
        {
            const int l = (i << 1) + 1;
            if(l >= sz) {break;}
            const int best = (l + 1 < sz && keep_owners_rank_worse(ranked_heap[(size_t) (l + 1)], ranked_heap[(size_t) l])) ? (l + 1) : l;
            if(!keep_owners_rank_worse(ranked_heap[(size_t) best], ranked_heap[(size_t) i])) {break;}
            ranked_swap(i, best);
            i = best;
        }
    };
    auto set_rank_excess = [&](int t, double r, int q) {
        rank_excess[(size_t) t] = r;
        rank_quantity[(size_t) t] = q;
        const int cur = ranked_pos[(size_t) t];
        if(q < 0)
        {
            if(cur >= 0)
            {
                const int last = (int) ranked_heap.size() - 1;
                ranked_pos[(size_t) t] = -1;
                if(cur != last)
                {
                    const int moved_t = ranked_heap[(size_t) last].task;
                    ranked_heap[(size_t) cur] = ranked_heap[(size_t) last];
                    ranked_pos[(size_t) moved_t] = cur;
                    ranked_heap.pop_back();
                    ranked_sift_up(cur);
                    ranked_sift_down(ranked_pos[(size_t) moved_t]);
                }
                else
                {
                    ranked_heap.pop_back();
                }
            }
            return;
        }
        const keep_owners_rank rec{r, q, t};
        if(cur >= 0)
        {
            ranked_heap[(size_t) cur] = rec;
            ranked_sift_up(cur);
            ranked_sift_down(ranked_pos[(size_t) t]);
        }
        else
        {
            const int idx = (int) ranked_heap.size();
            ranked_heap.push_back(rec);
            ranked_pos[(size_t) t] = idx;
            ranked_sift_up(idx);
        }
    };
    for(int t = 0; t < NTask; t++) {int q; const double r = excess_of(t, q); set_rank_excess(t, r, q);}
    double excess = 0.0; int q_worst = -1, t_worst = -1;
    if(!ranked_heap.empty()) {excess = ranked_heap[0].excess; q_worst = ranked_heap[0].quantity; t_worst = ranked_heap[0].task;}

    const double cap_particles = DOMAIN_MEMORY_SAFETY_FRACTION * DomainMaxPartLocal;
    const double cap_gas       = DOMAIN_MEMORY_SAFETY_FRACTION * DomainMaxGasLocal;
    int n_over = 0;
    for(int t = 0; t < NTask; t++) {if(rank_excess[(size_t) t] > 1.0) {n_over++;}}
    long long max_pair_evals = 400000LL;
    const long long scaled_evals = (long long) (n_over > 0 ? n_over : 1) * 4096LL;
    if(scaled_evals > max_pair_evals) {max_pair_evals = scaled_evals;}
    if(max_pair_evals > 8000000LL) {max_pair_evals = 8000000LL;}
    if(max_pair_evals_cap > 0 && max_pair_evals > max_pair_evals_cap) {max_pair_evals = max_pair_evals_cap;}
    int max_swaps = (4 * n_segments < 16384) ? (4 * n_segments) : 16384;
    if(16 * NTask < max_swaps) {max_swaps = 16 * NTask;}
    long long pair_evals = 0;
    int swaps = 0;

    std::vector<int> cand_s1;
    cand_s1.reserve(16);
    /* Lazy flat indexed binary min-heaps per quantity (ascending by held[t][q], ties by lower rank):
     * O(log NTask) in-place updates with zero dynamic allocations per swap, and O(K log K) exact
     * lowest-K partner extraction matching std::set traversal order bit-for-bit. */
    struct QtyMinHeap {
        std::vector<std::pair<double, int>> h;
        std::vector<int> pos;
        static inline bool less(const std::pair<double, int> &a, const std::pair<double, int> &b)
        {
            return (a.first != b.first) ? (a.first < b.first) : (a.second < b.second);
        }
        inline bool empty() const {return h.empty();}
        inline void swap_idx(int i, int j)
        {
            std::pair<double, int> tmp = h[(size_t) i];
            h[(size_t) i] = h[(size_t) j];
            h[(size_t) j] = tmp;
            pos[(size_t) h[(size_t) i].second] = i;
            pos[(size_t) h[(size_t) j].second] = j;
        }
        inline void sift_up(int i)
        {
            while(i > 0)
            {
                const int p = (i - 1) >> 1;
                if(!less(h[(size_t) i], h[(size_t) p])) {break;}
                swap_idx(i, p);
                i = p;
            }
        }
        inline void sift_down(int i)
        {
            const int sz = (int) h.size();
            for(;;)
            {
                const int l = (i << 1) + 1;
                if(l >= sz) {break;}
                const int best = (l + 1 < sz && less(h[(size_t) (l + 1)], h[(size_t) l])) ? (l + 1) : l;
                if(!less(h[(size_t) best], h[(size_t) i])) {break;}
                swap_idx(i, best);
                i = best;
            }
        }
        void build(int nt, const std::vector<double> &held_arr, int nq, int q)
        {
            h.resize((size_t) nt);
            pos.resize((size_t) nt);
            for(int t = 0; t < nt; t++)
            {
                h[(size_t) t] = std::make_pair(held_arr[(size_t) t * (size_t) nq + (size_t) q], t);
                pos[(size_t) t] = t;
            }
            for(int i = (nt >> 1) - 1; i >= 0; i--) {sift_down(i);}
        }
        inline void update(int t, double val)
        {
            const int idx = pos[(size_t) t];
            h[(size_t) idx].first = val;
            sift_up(idx);
            sift_down(pos[(size_t) t]);
        }
        /* Extract up to max_k <= 64 tasks != skip_task in exact ascending (val, task) order.
         * Written without nested capture lambdas and marked noinline to avoid nvc++ 26.9 AArch64
         * scalar-replacement miscompilation of cand[0]/csz when inlined into domain_targeted_keep_owners_solve. */
#if defined(__GNUC__) || defined(__clang__) || defined(__NVCOMPILER)
        __attribute__((noinline))
#endif
        int extract_lowest(int max_k, int use_limit, double limit_val, int skip_task, int *out_tasks) const
        {
            const int sz = (int) h.size();
            if(sz <= 0 || max_k <= 0) {return 0;}
            int cand[160];
            int csz = 0;
            cand[csz++] = 0;
            int n_out = 0;
            while(csz > 0 && n_out < max_k)
            {
                const int idx = cand[0];
                --csz;
                if(csz > 0)
                {
                    cand[0] = cand[csz];
                    int i = 0;
                    for(;;)
                    {
                        const int l = (i << 1) + 1;
                        if(l >= csz) {break;}
                        const int best = (l + 1 < csz && less(h[(size_t) cand[l + 1]], h[(size_t) cand[l]])) ? (l + 1) : l;
                        if(!less(h[(size_t) cand[best]], h[(size_t) cand[i]])) {break;}
                        const int tmp = cand[i]; cand[i] = cand[best]; cand[best] = tmp;
                        i = best;
                    }
                }
                const auto &kv = h[(size_t) idx];
                if(use_limit && kv.first >= limit_val) {break;}
                if(kv.second != skip_task) {out_tasks[n_out++] = kv.second;}
                const int children[2] = {(idx << 1) + 1, (idx << 1) + 2};
                for(int c = 0; c < 2; c++)
                {
                    const int hidx = children[c];
                    if(hidx >= sz) {break;}
                    int i = csz++;
                    cand[i] = hidx;
                    while(i > 0)
                    {
                        const int p = (i - 1) >> 1;
                        if(!less(h[(size_t) cand[i]], h[(size_t) cand[p]])) {break;}
                        const int tmp = cand[i]; cand[i] = cand[p]; cand[p] = tmp;
                        i = p;
                    }
                }
            }
            return n_out;
        }
    };
    std::vector<QtyMinHeap> by_qty((size_t) n_quantities);
    auto ensure_by_qty = [&](int q) -> const QtyMinHeap & {
        auto &s = by_qty[(size_t) q];
        if(s.empty()) {s.build(NTask, held, n_quantities, q);}
        return s;
    };

    auto eval_pair = [&](int t1, int s1, int t2, int s2, double thresh,
                         double &r1_out, int &q1_out, double &r2_out, int &q2_out) -> int {
        const double *s1_vec = &seg[(size_t) s1 * (size_t) n_quantities];
        const double *s2_vec = &seg[(size_t) s2 * (size_t) n_quantities];
        const double *h1     = &held[(size_t) t1 * (size_t) n_quantities];
        const double *h2     = &held[(size_t) t2 * (size_t) n_quantities];
        const double n1 = h1[1] - s1_vec[1] + s2_vec[1];
        const double n2 = h2[1] - s2_vec[1] + s1_vec[1];
        const double g1 = h1[3] - s1_vec[3] + s2_vec[3];
        const double g2 = h2[3] - s2_vec[3] + s1_vec[3];
        if((n1 > cap_particles && n1 > h1[1]) || (n2 > cap_particles && n2 > h2[1])
           || (g1 > cap_gas && g1 > h1[3]) || (g2 > cap_gas && g2 > h2[3])) {return 0;}
        double r1 = 0.0, r2 = 0.0;
        int q1 = -1, q2 = -1;
        for(int q = 0; q < n_quantities; q++)
        {
            if(bound[(size_t) q] <= 0.0) {continue;}
            const double d = s2_vec[q] - s1_vec[q];
            const double v1 = (h1[q] + d - roundoff[(size_t) q]) / bound[(size_t) q];
            if(v1 >= thresh) {return 0;}
            if(v1 > r1) {r1 = v1; q1 = q;}
            const double v2 = (h2[q] - d - roundoff[(size_t) q]) / bound[(size_t) q];
            if(v2 >= thresh) {return 0;}
            if(v2 > r2) {r2 = v2; q2 = q;}
        }
        r1_out = r1; q1_out = q1; r2_out = r2; q2_out = q2;
        return 1;
    };

    auto pair_score = [&](int t1, int s1, int t2, int s2, double old_r1, double r1, double r2, double &mig_delta_out) -> double {
        const double mx = (r1 > r2) ? r1 : r2;
        const double drop = old_r1 - mx;
        double mig_delta = 0.0;
        if(home_owner[(size_t) s1] == t1)      {mig_delta += home_bytes[(size_t) s1];}
        else if(home_owner[(size_t) s1] == t2) {mig_delta -= home_bytes[(size_t) s1];}
        if(home_owner[(size_t) s2] == t2)      {mig_delta += home_bytes[(size_t) s2];}
        else if(home_owner[(size_t) s2] == t1) {mig_delta -= home_bytes[(size_t) s2];}
        mig_delta_out = mig_delta;
        const double mig_pen = (mig_delta > 0.0) ? (mig_delta / avg_seg_bytes) : 0.0;
        double sc = drop / (1.0 + 0.5 * mig_pen);
        if(r1 <= 1.0 && r2 <= 1.0) {sc *= 2.0;}
        return sc;
    };

    while(excess > 1.0 && q_worst >= 0 && swaps < max_swaps && pair_evals < max_pair_evals)
    {
        const int t1 = t_worst;
        const int qw = q_worst;
        const double old_r1 = rank_excess[(size_t) t1];
        const double thresh = old_r1 * (1.0 - 1.0e-12);
        const double h1_qw  = held[(size_t) t1 * (size_t) n_quantities + (size_t) qw];

        /* 1. Select up to K1=16 segments on t1 with seg[s1][qw] > 0: top-8 by qw + top-8 by qw/bytes. */
        cand_s1.clear();
        struct SegKey { double val; int seg; };
        SegKey top_q[8], top_eff[8];
        int n_tq = 0, n_te = 0;
        double max_s1_q = 0.0;
        const int *t1_segs = &segments_of[(size_t) t1 * (size_t) multipledomains];
        for(int k = 0; k < multipledomains; k++)
        {
            const int s = t1_segs[k];
            const double vq = seg[(size_t) s * (size_t) n_quantities + (size_t) qw];
            if(vq <= 0.0) {continue;}
            if(vq > max_s1_q) {max_s1_q = vq;}
            /* Insert into top_q (descending by val, ties lower seg) */
            if(n_tq < 8 || vq > top_q[n_tq - 1].val || (vq == top_q[n_tq - 1].val && s < top_q[n_tq - 1].seg))
            {
                int pos = (n_tq < 8) ? n_tq++ : 7;
                while(pos > 0 && (vq > top_q[pos - 1].val || (vq == top_q[pos - 1].val && s < top_q[pos - 1].seg)))
                {
                    top_q[pos] = top_q[pos - 1]; pos--;
                }
                top_q[pos] = {vq, s};
            }
            const double eff = vq / (seg_bytes[(size_t) s] + 1.0);
            if(n_te < 8 || eff > top_eff[n_te - 1].val || (eff == top_eff[n_te - 1].val && s < top_eff[n_te - 1].seg))
            {
                int pos = (n_te < 8) ? n_te++ : 7;
                while(pos > 0 && (eff > top_eff[pos - 1].val || (eff == top_eff[pos - 1].val && s < top_eff[pos - 1].seg)))
                {
                    top_eff[pos] = top_eff[pos - 1]; pos--;
                }
                top_eff[pos] = {eff, s};
            }
        }
        for(int i = 0; i < n_tq; i++) {cand_s1.push_back(top_q[i].seg);}
        for(int i = 0; i < n_te; i++)
        {
            int dup = 0;
            for(int x : cand_s1) {if(x == top_eff[i].seg) {dup = 1; break;}}
            if(!dup) {cand_s1.push_back(top_eff[i].seg);}
        }
        if(cand_s1.empty()) {break;}

        /* 2. Select up to K2=16 partner ranks t2 != t1 with lowest held[t2][qw] (< h1_qw) in O(K2 log K2). */
        const auto &qty_ranks = ensure_by_qty(qw);
        const int K2 = 16;
        int low_t[16];
        const int n_lt = qty_ranks.extract_lowest(K2, 1, h1_qw, t1, low_t);
        if(n_lt == 0) {break;}

        struct Swap {
            int s1 = -1, t2 = -1, s2 = -1, q1 = -1, q2 = -1;
            double r1 = 0.0, r2 = 0.0, score = -1.0, migration = 1.0e300;

            bool beats(const Swap &other) const
            {
                return s1 >= 0 && (other.s1 < 0 || score > other.score ||
                       (score == other.score && (s1 < other.s1 ||
                        (s1 == other.s1 && (t2 < other.t2 || (t2 == other.t2 && s2 < other.s2))))));
            }

            bool finishes() const {return s1 >= 0 && r1 <= 1.0 && r2 <= 1.0 && migration <= 0.0;}
        };
        Swap best;

        /* A partner's candidate list and scores only read this swap's state. */
        auto evaluate_partner = [&](int ti, long long budget, Swap &winner) {
            const int t2 = low_t[ti];
            const int *t2_segs = &segments_of[(size_t) t2 * (size_t) multipledomains];
            SegKey low_q2[4], low_b2[4];
            int n_lq2 = 0, n_lb2 = 0;
            for(int k = 0; k < multipledomains; k++)
            {
                const int s = t2_segs[k];
                const double vq = seg[(size_t) s * (size_t) n_quantities + (size_t) qw];
                if(vq >= max_s1_q) {continue;}
                if(n_lq2 < 4 || vq < low_q2[n_lq2 - 1].val || (vq == low_q2[n_lq2 - 1].val && s < low_q2[n_lq2 - 1].seg))
                {
                    int pos = (n_lq2 < 4) ? n_lq2++ : 3;
                    while(pos > 0 && (vq < low_q2[pos - 1].val || (vq == low_q2[pos - 1].val && s < low_q2[pos - 1].seg)))
                    {
                        low_q2[pos] = low_q2[pos - 1]; pos--;
                    }
                    low_q2[pos] = {vq, s};
                }
                if(vq < 0.5 * max_s1_q)
                {
                    const double sb = seg_bytes[(size_t) s];
                    if(n_lb2 < 4 || sb < low_b2[n_lb2 - 1].val || (sb == low_b2[n_lb2 - 1].val && s < low_b2[n_lb2 - 1].seg))
                    {
                        int pos = (n_lb2 < 4) ? n_lb2++ : 3;
                        while(pos > 0 && (sb < low_b2[pos - 1].val || (sb == low_b2[pos - 1].val && s < low_b2[pos - 1].seg)))
                        {
                            low_b2[pos] = low_b2[pos - 1]; pos--;
                        }
                        low_b2[pos] = {sb, s};
                    }
                }
            }
            int cand_s2[8], n_s2 = 0;
            for(int i = 0; i < n_lq2; i++) {cand_s2[n_s2++] = low_q2[i].seg;}
            for(int i = 0; i < n_lb2; i++)
            {
                int dup = 0;
                for(int j = 0; j < n_s2; j++) {if(cand_s2[j] == low_b2[i].seg) {dup = 1; break;}}
                if(!dup) {cand_s2[n_s2++] = low_b2[i].seg;}
            }
            long long evaluated = 0;
            for(int s1 : cand_s1)
            {
                const double s1_q = seg[(size_t) s1 * (size_t) n_quantities + (size_t) qw];
                for(int j = 0; j < n_s2 && evaluated < budget; ++j)
                {
                    const int s2 = cand_s2[j];
                    if(s1_q <= seg[(size_t) s2 * (size_t) n_quantities + (size_t) qw]) {continue;}
                    ++evaluated;
                    Swap candidate{s1, t2, s2};
                    if(!eval_pair(t1, s1, t2, s2, thresh, candidate.r1, candidate.q1, candidate.r2, candidate.q2)) {continue;}
                    candidate.score = pair_score(t1, s1, t2, s2, old_r1, candidate.r1, candidate.r2, candidate.migration);
                    if(candidate.beats(winner)) {winner = candidate;}
                }
            }
            return evaluated;
        };

        /* Replay the serial partner order, including its early exit and evaluation
         * accounting. Near the global pair cap the serial loop can cut a partner short. */
#ifdef _OPENMP
        const long long pairs_per_partner = (long long) cand_s1.size() * std::min(8, multipledomains);
        if(fail_quantity && n_lt > 1 && !omp_in_parallel() && omp_get_max_threads() > 1 &&
           max_pair_evals - pair_evals >= n_lt * pairs_per_partner &&
           gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, n_lt * pairs_per_partner * n_quantities))
        {
            Swap winners[K2];
            long long evaluated[K2];
#pragma omp parallel for schedule(static) num_threads(std::min(n_lt, omp_get_max_threads()))
            for(int ti = 0; ti < n_lt; ++ti)
            {
                evaluated[ti] = evaluate_partner(ti, pairs_per_partner, winners[ti]);
            }
            for(int ti = 0; ti < n_lt; ++ti)
            {
                pair_evals += evaluated[ti];
                if(winners[ti].beats(best)) {best = winners[ti];}
                if(best.finishes()) {break;}
            }
        }
        else
#endif
        {
            for(int ti = 0; ti < n_lt && pair_evals < max_pair_evals; ++ti)
            {
                pair_evals += evaluate_partner(ti, max_pair_evals - pair_evals, best);
                if(best.finishes()) {break;}
            }
        }

        /* 4. Wider bounded fallback if the compact (16x16x8) window found no improving swap. */
        if(best.s1 < 0 && pair_evals < max_pair_evals)
        {
            const int K2_wide = 64;
            int wide_t[64];
            const int n_wt = qty_ranks.extract_lowest(K2_wide, 1, h1_qw, t1, wide_t);
            for(int ti = 0; ti < n_wt && best.s1 < 0 && pair_evals < max_pair_evals; ti++)
            {
                const int t2 = wide_t[ti];
                const int *t2_segs = &segments_of[(size_t) t2 * (size_t) multipledomains];
                SegKey low_q2[4];
                int n_lq2 = 0;
                for(int k = 0; k < multipledomains; k++)
                {
                    const int s = t2_segs[k];
                    const double vq = seg[(size_t) s * (size_t) n_quantities + (size_t) qw];
                    if(vq >= max_s1_q) {continue;}
                    if(n_lq2 < 4 || vq < low_q2[n_lq2 - 1].val || (vq == low_q2[n_lq2 - 1].val && s < low_q2[n_lq2 - 1].seg))
                    {
                        int pos = (n_lq2 < 4) ? n_lq2++ : 3;
                        while(pos > 0 && (vq < low_q2[pos - 1].val || (vq == low_q2[pos - 1].val && s < low_q2[pos - 1].seg)))
                        {
                            low_q2[pos] = low_q2[pos - 1]; pos--;
                        }
                        low_q2[pos] = {vq, s};
                    }
                }
                for(int k1 = 0; k1 < multipledomains && best.s1 < 0 && pair_evals < max_pair_evals; k1++)
                {
                    const int s1 = t1_segs[k1];
                    const double s1_q = seg[(size_t) s1 * (size_t) n_quantities + (size_t) qw];
                    if(s1_q <= 0.0) {continue;}
                    for(int i2 = 0; i2 < n_lq2 && pair_evals < max_pair_evals; i2++)
                    {
                        const int s2 = low_q2[i2].seg;
                        if(s1_q <= seg[(size_t) s2 * (size_t) n_quantities + (size_t) qw]) {continue;}
                        double r1 = 0.0, r2 = 0.0;
                        int q1 = -1, q2 = -1;
                        ++pair_evals;
                        if(eval_pair(t1, s1, t2, s2, thresh, r1, q1, r2, q2))
                        {
                            best.s1 = s1; best.t2 = t2; best.s2 = s2;
                            best.r1 = r1; best.q1 = q1; best.r2 = r2; best.q2 = q2;
                            break;
                        }
                    }
                }
            }
        }

        if(best.s1 < 0) {break;}

        /* Apply the winning swap and update ranked excess state. */
        const double *s1_vec = &seg[(size_t) best.s1 * (size_t) n_quantities];
        const double *s2_vec = &seg[(size_t) best.s2 * (size_t) n_quantities];
        double *h1 = &held[(size_t) t1 * (size_t) n_quantities];
        double *h2 = &held[(size_t) best.t2 * (size_t) n_quantities];
        for(int q = 0; q < n_quantities; q++)
        {
            const double d = s2_vec[q] - s1_vec[q];
            if(d == 0.0) {continue;}
            h1[q] += d; h2[q] -= d;
            auto &sq = by_qty[(size_t) q];
            if(!sq.empty())
            {
                sq.update(t1, h1[q]);
                sq.update(best.t2, h2[q]);
            }
        }
        const int k1 = slot[(size_t) best.s1], k2 = slot[(size_t) best.s2];
        segments_of[(size_t) t1 * (size_t) multipledomains + (size_t) k1] = best.s2;
        segments_of[(size_t) best.t2 * (size_t) multipledomains + (size_t) k2] = best.s1;
        slot[(size_t) best.s2] = k1; slot[(size_t) best.s1] = k2;
        owner[(size_t) best.s1] = best.t2; owner[(size_t) best.s2] = t1;
        set_rank_excess(t1, best.r1, best.q1);
        set_rank_excess(best.t2, best.r2, best.q2);
        if(!ranked_heap.empty()) {excess = ranked_heap[0].excess; q_worst = ranked_heap[0].quantity; t_worst = ranked_heap[0].task;}
        else {excess = 0.0; q_worst = -1; t_worst = -1;}
        swaps++;
    }

    /* Resident-seeded top-0 swap polish fallback: if the narrow steepest-descent loop above
     * stalled on multi-rank plateaus with excess > 1.0, run a deterministic top-0 swap polish
     * starting from the already-mostly-resident `owner` map and stopping the instant every
     * quantity on every rank satisfies `excess <= 1.0`. Preserves exact bounds (1.02 floor)
     * and both strict memory caps while avoiding 70-95% fallback shuffles. */
    if(excess > 1.0 && NTask > 1 && n_segments > multipledomains)
    {
        unsigned long long rng_state = 0x9e3779b97f4a7c15ULL ^ (unsigned long long) n_segments
                                       ^ ((unsigned long long) NTask << 17);
        auto next_rand = [&]() -> unsigned long long {
            unsigned long long z = (rng_state += 0x9e3779b97f4a7c15ULL);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            return z ^ (z >> 31);
        };
        const long long max_polish_iters = ((long long) n_segments * 64LL < 131072LL)
                                         ? ((long long) n_segments * 64LL) : 131072LL;
        const long long max_polish_stale = ((long long) n_segments * 16LL < 16384LL)
                                         ? ((long long) n_segments * 16LL) : 16384LL;
        long long stale = 0;
        for(long long iter = 0; iter < max_polish_iters && excess > 1.0 && stale < max_polish_stale; iter++)
        {
            stale++;
            const int t1 = t_worst;
            const int qw = q_worst;
            if(t1 < 0 || qw < 0) {break;}
            const int *t1_segs = &segments_of[(size_t) t1 * (size_t) multipledomains];
            const int s1 = t1_segs[(int) (next_rand() % (unsigned long long) multipledomains)];
            int s2 = -1, t2 = -1;
            if((iter & 1LL) == 0LL)
            {
                /* Targeted half: pick from one of the 16 lowest-loaded ranks on qw. */
                const auto &sq = ensure_by_qty(qw);
                const int pick_k = (int) (next_rand() % (unsigned long long) ((NTask < 16) ? NTask : 16));
                int low16[16];
                const int n_low16 = sq.extract_lowest(pick_k + 1, 0, 0.0, t1, low16);
                if(pick_k < n_low16) {t2 = low16[pick_k];}
                if(t2 >= 0)
                {
                    const int *t2_segs = &segments_of[(size_t) t2 * (size_t) multipledomains];
                    s2 = t2_segs[(int) (next_rand() % (unsigned long long) multipledomains)];
                }
            }
            if(t2 < 0 || s2 < 0)
            {
                s2 = (int) (next_rand() % (unsigned long long) n_segments);
                t2 = owner[(size_t) s2];
            }
            if(t1 == t2) {continue;}

            const double *s1_vec = &seg[(size_t) s1 * (size_t) n_quantities];
            const double *s2_vec = &seg[(size_t) s2 * (size_t) n_quantities];
            const double *h1 = &held[(size_t) t1 * (size_t) n_quantities];
            const double *h2 = &held[(size_t) t2 * (size_t) n_quantities];
            const double l1 = h1[1] + (s2_vec[1] - s1_vec[1]), g1 = h1[3] + (s2_vec[3] - s1_vec[3]);
            const double l2 = h2[1] + (s1_vec[1] - s2_vec[1]), g2 = h2[3] + (s1_vec[3] - s2_vec[3]);
            if(l1 > cap_particles || g1 > cap_gas || l2 > cap_particles || g2 > cap_gas) {continue;}

            double r1 = 0.0, r2 = 0.0;
            int q1 = -1, q2 = -1;
            for(int q = 0; q < n_quantities; q++)
            {
                if(bound[(size_t) q] <= 0.0) {continue;}
                const double d = s2_vec[q] - s1_vec[q];
                const double v1 = (h1[q] + d - roundoff[(size_t) q]) / bound[(size_t) q];
                const double v2 = (h2[q] - d - roundoff[(size_t) q]) / bound[(size_t) q];
                if(v1 > r1) {r1 = v1; q1 = q;}
                if(v2 > r2) {r2 = v2; q2 = q;}
            }
            const double old_r1 = rank_excess[(size_t) t1];
            const double old_r2 = rank_excess[(size_t) t2];
            const double new_mx = (r1 > r2) ? r1 : r2;
            const double old_mx = (old_r1 > old_r2) ? old_r1 : old_r2;
            const int accept = (new_mx < old_mx * (1.0 - 1.0e-12))
                || (new_mx <= old_mx && (r1 + r2) < (old_r1 + old_r2) - 1.0e-12);
            if(!accept) {continue;}

            double *h1w = &held[(size_t) t1 * (size_t) n_quantities];
            double *h2w = &held[(size_t) t2 * (size_t) n_quantities];
            for(int q = 0; q < n_quantities; q++)
            {
                const double d = s2_vec[q] - s1_vec[q];
                if(d == 0.0) {continue;}
                h1w[q] += d; h2w[q] -= d;
                auto &sq = by_qty[(size_t) q];
                if(!sq.empty())
                {
                    sq.update(t1, h1w[q]);
                    sq.update(t2, h2w[q]);
                }
            }
            const int k1 = slot[(size_t) s1], k2 = slot[(size_t) s2];
            segments_of[(size_t) t1 * (size_t) multipledomains + (size_t) k1] = s2;
            segments_of[(size_t) t2 * (size_t) multipledomains + (size_t) k2] = s1;
            slot[(size_t) s2] = k1; slot[(size_t) s1] = k2;
            owner[(size_t) s1] = t2; owner[(size_t) s2] = t1;
            set_rank_excess(t1, r1, q1);
            set_rank_excess(t2, r2, q2);
            if(!ranked_heap.empty()) {excess = ranked_heap[0].excess; q_worst = ranked_heap[0].quantity; t_worst = ranked_heap[0].task;}
            else {excess = 0.0; q_worst = -1; t_worst = -1;}
            stale = 0;
        }
    }

    if(excess <= 1.0)
    {
        out_owner.swap(owner);
        return 1;
    }
    if(fail_quantity) {*fail_quantity = q_worst;}
    return 0;
}

/* Flat rank slots let a pair or cycle replace one segment per participating rank. The
 * search sums rank loads from the same segment table used for final verification. */
struct DomainSegmentOwners {
    int slots_per_rank, quantities;
    const std::vector<double> &segments;
    std::vector<double> held;
    std::vector<int> segment_at, slot_of, owner;

    DomainSegmentOwners(int slots, int nq, const std::vector<double> &seg, const std::vector<int> &init)
        : slots_per_rank(slots), quantities(nq), segments(seg), held((size_t) NTask * nq, 0.0),
          segment_at(init.size()), slot_of(init.size()), owner(init)
    {
        std::vector<int> used((size_t) NTask, 0);
        for(int s = 0; s < (int) init.size(); s++)
        {
            const int t = owner[s], slot = t * slots_per_rank + used[t]++;
            segment_at[slot] = s;
            slot_of[s] = slot;
            double *load = held.data() + (size_t) t * quantities;
            for(int q = 0; q < quantities; q++) {load[q] += row(s)[q];}
        }
    }

    const double *row(int s) const {return segments.data() + (size_t) s * quantities;}
    const double *load(int t) const {return held.data() + (size_t) t * quantities;}

    void rotate(const int *slots, int count)
    {
        int outgoing[3];
        for(int i = 0; i < count; i++) {outgoing[i] = segment_at[slots[i]];}
        for(int i = 0; i < count; i++)
        {
            const int incoming = outgoing[(i + count - 1) % count];
            const int t = slots[i] / slots_per_rank;
            segment_at[slots[i]] = incoming;
            slot_of[incoming] = slots[i];
            owner[incoming] = t;

            /* Each participating rank has exactly one changed slot. */
            double *h = held.data() + (size_t) t * quantities;
            std::fill_n(h, quantities, 0.0);
            const int first = t * slots_per_rank;
            for(int k = first; k < first + slots_per_rank; k++)
            {
                const double *seg = row(segment_at[k]);
                for(int q = 0; q < quantities; q++) {h[q] += seg[q];}
            }
        }
    }
};

static double domain_segment_limit(int q, double bound, double roundoff)
{
    if(q == 1) {return std::min(bound, (double) DomainMaxPartLocal);}
    if(q == 3) {return std::min(bound, (double) DomainMaxGasLocal);}
    return bound + roundoff;
}

static std::vector<double> domain_segment_search_limits(const std::vector<double> &bound,
                                                        const std::vector<double> &roundoff)
{
    std::vector<double> limit(bound.size());
    for(int q = 0; q < (int) limit.size(); q++) {limit[q] = domain_segment_limit(q, bound[q], roundoff[q]);}
    return limit;
}

constexpr int DOMAIN_BYTE_SEARCH_PROPOSALS = 4096;

/* A fixed-size, ordered shortlist. Secondary scores are used for ties, followed by slot or rank ID. */
template<int K> struct DomainSearchShortlist {
    struct Entry {double score, secondary; int id;};
    Entry entries[K];
    int size = 0;

    void insert(double score, double secondary, int id)
    {
        int i = size;
        while(i > 0)
        {
            const Entry &prev = entries[i - 1];
            if(prev.score < score || (prev.score == score &&
               (prev.secondary < secondary || (prev.secondary == secondary && prev.id < id)))) {break;}
            if(i < K) {entries[i] = prev;}
            i--;
        }
        if(i < K)
        {
            entries[i] = {score, secondary, id};
            if(size < K) {size++;}
        }
    }
};

/* Start from the incumbent's exact slots. Search in order of full feasibility, then
 * marginal migration bytes. A partial repair may only reduce summed normalized excess. */
static bool domain_repair_keep_owners_cycles(int multipledomains, const std::vector<double> &seg, int nq,
                                            const std::vector<double> &bound, const std::vector<double> &roundoff,
                                            const std::vector<int> &old_owner, const std::vector<double> &bytes,
                                            std::vector<int> &out_owner)
{
    const auto limit = domain_segment_search_limits(bound, roundoff);
    const int n_segments = (int) old_owner.size();
    for(int s = 0; s < n_segments; s++)
        for(int q = 0; q < nq; q++)
            if(seg[(size_t) s * nq + q] > limit[q]) {return false;}

    DomainSegmentOwners state(multipledomains, nq, seg, old_owner);
    std::vector<double> inv_limit((size_t) nq);
    for(int q = 0; q < nq; q++) {inv_limit[q] = 1.0 / std::max(limit[q], 1.0e-30);}
    std::vector<double> rank_overload((size_t) NTask);
    int proposals = 0;
    constexpr int max_iterations = 16;
    for(int iter = 0; iter <= max_iterations; iter++)
    {
        double worst = 0.0;
        int a = -1, qw = -1;
        for(int t = 0; t < NTask; t++)
        {
            const double *held = state.load(t);
            double total = 0.0;
            for(int q = 0; q < nq; q++)
            {
                const double excess = std::max(0.0, held[q] - limit[q]) * inv_limit[q];
                total += excess;
                if(excess > worst) {worst = excess; a = t; qw = q;}
            }
            rank_overload[t] = total;
        }
        if(a < 0)
        {
            if(iter == 0) {return false;} /* The unchanged incumbent is already a candidate. */
            out_owner.swap(state.owner);
            return true;
        }
        if(iter == max_iterations || proposals == DOMAIN_BYTE_SEARCH_PROPOSALS) {break;}

        DomainSearchShortlist<6> outgoing;
        for(int k = a * multipledomains; k < (a + 1) * multipledomains; k++)
        {
            const int s = state.segment_at[k];
            const double removed = std::min(state.load(a)[qw] - limit[qw], state.row(s)[qw]);
            if(removed > 0.0) {outgoing.insert(-removed / std::max(1.0, bytes[s]), bytes[s], k);}
        }

        /* Cache the partner and return shortlists once, so the cycle search can reuse them. */
        struct Partner {
            DomainSearchShortlist<3> pair_returns;
            DomainSearchShortlist<2> cycle_outgoing, cycle_returns;
        };
        Partner partners[6][6];
        int partner_count[6] = {};
        int best_slots[3], best_count = 0;
        bool best_feasible = false;
        double best_bytes = 0.0, best_reduction = 0.0;
        auto score = [&](const int *slots, int count) {
            proposals++;
            double before = 0.0, after = 0.0, migration = 0.0;
            for(int i = 0; i < count; i++)
            {
                const int t = slots[i] / multipledomains;
                const int dst = slots[(i + 1) % count] / multipledomains;
                const int s = state.segment_at[slots[i]];
                const double *remove = state.row(s), *held = state.load(t);
                const double *add = state.row(state.segment_at[slots[(i + count - 1) % count]]);
                if(held[1] - remove[1] + add[1] > DomainMaxPartLocal ||
                   held[3] - remove[3] + add[3] > DomainMaxGasLocal) {return;}
                double excess = 0.0;
                for(int q = 0; q < nq; q++)
                {
                    excess += std::max(0.0, held[q] - remove[q] + add[q] - limit[q]) * inv_limit[q];
                }
                if(excess > 0.0 && rank_overload[t] == 0.0) {return;}
                before += rank_overload[t];
                after += excess;
                migration += bytes[s] * ((old_owner[s] != dst) - (old_owner[s] != t));
            }
            if(after >= before) {return;}
            const bool feasible = after == 0.0;
            const double reduction = before - after;
            if(best_count && (feasible < best_feasible ||
               (feasible == best_feasible && (migration > best_bytes ||
                (migration == best_bytes && reduction <= best_reduction))))) {return;}
            std::copy(slots, slots + count, best_slots);
            best_count = count;
            best_feasible = feasible;
            best_bytes = migration;
            best_reduction = reduction;
        };

        for(int i = 0; i < outgoing.size && proposals < DOMAIN_BYTE_SEARCH_PROPOSALS; i++)
        {
            const int slot = outgoing.entries[i].id;
            const double *incoming = state.row(state.segment_at[slot]);
            DomainSearchShortlist<6> ranks;
            for(int t = 0; t < NTask; t++)
            {
                if(t == a) {continue;}
                double tightest = 0.0, total = 0.0;
                const double *held = state.load(t);
                for(int q = 0; q < nq; q++)
                {
                    if(limit[q] == 0.0) {continue;}
                    const double pressure = (held[q] + incoming[q]) * inv_limit[q];
                    tightest = std::max(tightest, pressure);
                    total += pressure;
                }
                ranks.insert(tightest, total, t);
            }
            partner_count[i] = ranks.size;
            for(int j = 0; j < ranks.size && proposals < DOMAIN_BYTE_SEARCH_PROPOSALS; j++)
            {
                Partner &p = partners[i][j];
                const int t = ranks.entries[j].id;
                const double *held = state.load(t);
                const double *held_a = state.load(a);
                for(int k = t * multipledomains; k < (t + 1) * multipledomains; k++)
                {
                    const int s = state.segment_at[k];
                    const double *ret = state.row(s);
                    double excess_a = 0.0, excess_b = 0.0;
                    for(int q = 0; q < nq; q++)
                    {
                        const double a_after = held_a[q] - incoming[q] + ret[q];
                        const double b_after = held[q] - ret[q] + incoming[q];
                        excess_a += std::max(0.0, a_after - limit[q]) * inv_limit[q];
                        excess_b += std::max(0.0, b_after - limit[q]) * inv_limit[q];
                    }
                    /* A cycle can use a segment that complements one side of the pair.
                     * Keep those options even if the two-rank score is poor. */
                    p.pair_returns.insert(excess_a + excess_b, bytes[s], k);
                    p.cycle_outgoing.insert(excess_b, bytes[s], k);
                    p.cycle_returns.insert(excess_a, bytes[s], k);
                }
                for(int k = 0; k < p.pair_returns.size && proposals < DOMAIN_BYTE_SEARCH_PROPOSALS; k++)
                {
                    const int pair[] = {slot, p.pair_returns.entries[k].id};
                    score(pair, 2);
                }
            }
        }
        if(!best_feasible)
        {
            for(int i = 0; i < outgoing.size && proposals < DOMAIN_BYTE_SEARCH_PROPOSALS; i++)
                for(int b = 0; b < partner_count[i] && proposals < DOMAIN_BYTE_SEARCH_PROPOSALS; b++)
                    for(int c = 0; c < partner_count[i] && proposals < DOMAIN_BYTE_SEARCH_PROPOSALS; c++)
                    {
                        if(b == c) {continue;}
                        const auto &from_b = partners[i][b].cycle_outgoing;
                        const auto &from_c = partners[i][c].cycle_returns;
                        for(int j = 0; j < from_b.size && proposals < DOMAIN_BYTE_SEARCH_PROPOSALS; j++)
                            for(int k = 0; k < from_c.size && proposals < DOMAIN_BYTE_SEARCH_PROPOSALS; k++)
                            {
                                const int cycle[] = {outgoing.entries[i].id, from_b.entries[j].id, from_c.entries[k].id};
                                score(cycle, 3);
                            }
                    }
        }
        if(best_count == 0) {break;}
        state.rotate(best_slots, best_count);
    }
    return false;
}

static bool domain_polish_fresh_overlap_bytes(int multipledomains, const std::vector<double> &seg, int nq,
                                              const std::vector<double> &bound, const std::vector<double> &roundoff,
                                              const std::vector<DomainOwnerPrefs> &prefs, const std::vector<int> &init,
                                              std::vector<int> &out_owner)
{
    const auto limit = domain_segment_search_limits(bound, roundoff);
    DomainSegmentOwners state(multipledomains, nq, seg, init);
    bool changed = false;
    int proposals = 0;
    for(int s = 0; s < (int) init.size() && proposals < DOMAIN_BYTE_SEARCH_PROPOSALS; s++)
    {
        const int a = state.owner[s];
        const long long retained = prefs[s].bytes_on(a);
        if(prefs[s].entries[0].bytes <= retained) {continue;}
        const double *held_a = state.load(a), *remove = state.row(s);
        int best_slot = -1;
        long long best_gain = 0;
        for(const auto &pref : prefs[s].entries)
        {
            if(pref.bytes <= retained || proposals == DOMAIN_BYTE_SEARCH_PROPOSALS) {break;}
            const int b = pref.owner;
            const double *held_b = state.load(b);
            const int probes = std::min(multipledomains, 8);
            for(int k = 0; k < probes && proposals < DOMAIN_BYTE_SEARCH_PROPOSALS; k++)
            {
                /* Spread the bounded probes over the bundle and vary their offset by segment. */
                const int slot = b * multipledomains + (s % multipledomains + k * multipledomains / probes) % multipledomains;
                const int u = state.segment_at[slot];
                proposals++;
                const long long gain = (pref.bytes - retained) + (prefs[u].bytes_on(a) - prefs[u].bytes_on(b));
                if(gain <= best_gain) {continue;}
                const double *add = state.row(u);
                int q = 0;
                for(; q < nq; q++)
                {
                    if(held_a[q] - remove[q] + add[q] > limit[q] || held_b[q] - add[q] + remove[q] > limit[q]) {break;}
                }
                if(q == nq) {best_gain = gain; best_slot = slot;}
            }
        }
        if(best_slot >= 0)
        {
            const int pair[] = {state.slot_of[s], best_slot};
            state.rotate(pair, 2);
            changed = true;
        }
    }
    if(changed) {out_owner.swap(state.owner);}
    return changed;
}

/* Compute exact global export bytes from the pre-reduced local leaf counts without
 * rescanning particles. Pack live maps for the leaf loop, keeping the fixed result indices. */
constexpr int DOMAIN_EXPORT_MAPS = 10;
static void domain_measure_export_bytes_multi(int n_maps, const int *const *maps, unsigned long long *global_bytes_out)
{
    const unsigned long long p_bytes = sizeof(struct particle_data) + sizeof(peanokey);
    const unsigned long long g_bytes = sizeof(struct gas_cell_data);
    const int *active_maps[DOMAIN_EXPORT_MAPS];
    int indices[DOMAIN_EXPORT_MAPS], n_active = 0;
    for(int m = 0; m < n_maps; m++)
    {
        if(maps[m])
        {
            active_maps[n_active] = maps[m];
            indices[n_active++] = m;
        }
    }
    const int *lc_part = g_local_leaf_counts;
    const int *lc_gas = g_local_leaf_counts + (size_t) NTopleaves;
    unsigned long long local_bytes[DOMAIN_EXPORT_MAPS] = {};
#ifdef _OPENMP
#pragma omp parallel if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, NTopleaves)) reduction(+:local_bytes[:DOMAIN_EXPORT_MAPS])
#endif
    {
        unsigned long long sums[DOMAIN_EXPORT_MAPS] = {};
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for(int leaf = 0; leaf < NTopleaves; leaf++)
        {
            const unsigned long long bytes = (unsigned long long) lc_part[leaf] * p_bytes
                                           + (unsigned long long) lc_gas[leaf] * g_bytes;
            if(bytes == 0) {continue;}
            for(int m = 0; m < n_active; m++)
            {
                if(active_maps[m][leaf] != ThisTask) {sums[m] += bytes;}
            }
        }
        for(int m = 0; m < n_active; m++) {local_bytes[indices[m]] += sums[m];}
    }
    MPI_Allreduce(local_bytes, global_bytes_out, n_maps, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
}

/* Shortest augmenting path Hungarian algorithm on a square bundle-by-rank matrix.
 * Strict comparisons retain the first predecessor and rank encountered on ties. */
static bool domain_exact_bundle_relabel(int n_tasks, const std::vector<double> &overlap,
                                        const std::vector<unsigned char> &allowed,
                                        std::vector<int> &bundle_to_rank)
{
    if(n_tasks < 1 || n_tasks > 512) {return false;}
    const size_t matrix_size = (size_t) n_tasks * n_tasks;
    if(overlap.size() != matrix_size || allowed.size() != matrix_size) {return false;}

    std::vector<double> bundle_potential(n_tasks + 1, 0.0), rank_potential(n_tasks + 1, 0.0);
    std::vector<double> slack(n_tasks + 1);
    std::vector<int> matched_bundle(n_tasks + 1, 0), predecessor(n_tasks + 1);
    std::vector<unsigned char> visited(n_tasks + 1), needs_augment(n_tasks + 1, 1);
    /* Initialize feasible duals and match any free row maximum. Only unmatched
     * bundles need a search, including when several rows tie at zero overlap. */
    for(int bundle = 1; bundle <= n_tasks; bundle++)
    {
        const size_t offset = (size_t) (bundle - 1) * n_tasks;
        double best = -HUGE_VAL, best_free = -HUGE_VAL;
        int free_rank = 0;
        for(int rank = 1; rank <= n_tasks; rank++)
        {
            const size_t entry = offset + rank - 1;
            if(!allowed[entry]) {continue;}
            const double weight = overlap[entry];
            if(weight > best) {best = weight;}
            if(matched_bundle[rank] == 0 && weight > best_free) {best_free = weight; free_rank = rank;}
        }
        if(best == -HUGE_VAL) {return false;}
        bundle_potential[bundle] = -best;
        if(free_rank != 0 && best_free == best)
        {
            matched_bundle[free_rank] = bundle;
            needs_augment[bundle] = 0;
        }
    }
    for(int bundle = 1; bundle <= n_tasks; bundle++)
    {
        if(!needs_augment[bundle]) {continue;}
        matched_bundle[0] = bundle;
        std::fill(slack.begin(), slack.end(), HUGE_VAL);
        std::fill(visited.begin(), visited.end(), 0);
        int rank = 0;
        do
        {
            visited[rank] = 1;
            const int row = matched_bundle[rank];
            const size_t offset = (size_t) (row - 1) * n_tasks;
            const double row_potential = bundle_potential[row];
            double delta = HUGE_VAL;
            int next_rank = 0;
            for(int r = 1; r <= n_tasks; r++)
            {
                if(visited[r]) {continue;}
                const size_t entry = offset + r - 1;
                const double weight = allowed[entry] ? overlap[entry] : -1.0e30;
                const double reduced = -weight - row_potential - rank_potential[r];
                if(slack[r] > reduced) {slack[r] = reduced; predecessor[r] = rank;}
                if(delta > slack[r]) {delta = slack[r]; next_rank = r;}
            }
            if(next_rank == 0) {return false;}
            for(int r = 0; r <= n_tasks; r++)
            {
                if(visited[r]) {bundle_potential[matched_bundle[r]] += delta; rank_potential[r] -= delta;}
                else {slack[r] -= delta;}
            }
            rank = next_rank;
        } while(matched_bundle[rank] != 0);

        do
        {
            const int previous_rank = predecessor[rank];
            matched_bundle[rank] = matched_bundle[previous_rank];
            rank = previous_rank;
        } while(rank != 0);
    }

    std::vector<int> permutation(n_tasks, -1);
    for(int rank = 0; rank < n_tasks; rank++)
    {
        const int bundle = matched_bundle[rank + 1] - 1;
        if(bundle < 0 || bundle >= n_tasks || permutation[bundle] >= 0 ||
           !allowed[(size_t) bundle * n_tasks + rank]) {return false;}
        permutation[bundle] = rank;
    }
    bundle_to_rank.swap(permutation);
    return true;
}

/* Sparse fallback orders positive overlaps by decreasing byte count, then bundle and rank. */
struct DomainRelabelEdge { double weight; int bundle; int rank; };
static void domain_greedy_bundle_relabel(std::vector<DomainRelabelEdge> &edges, std::vector<int> &perm)
{
    std::sort(edges.begin(), edges.end(), [](const DomainRelabelEdge &a, const DomainRelabelEdge &b) {
        if(a.weight != b.weight) {return a.weight > b.weight;}
        if(a.bundle != b.bundle) {return a.bundle < b.bundle;}
        return a.rank < b.rank;
    });
    perm.assign((size_t) NTask, -1);
    std::vector<unsigned char> used((size_t) NTask, 0);
    for(const DomainRelabelEdge &edge : edges)
    {
        if(perm[edge.bundle] < 0 && !used[edge.rank])
        {
            perm[edge.bundle] = edge.rank;
            used[edge.rank] = 1;
        }
    }
    int next_free = 0;
    for(int bundle = 0; bundle < NTask; bundle++)
    {
        if(perm[bundle] >= 0) {continue;}
        while(used[next_free]) {next_free++;}
        perm[bundle] = next_free;
        used[next_free] = 1;
    }
}

/* Verify that installing `(seg_start, seg_end, cand_owner)` satisfies `domain_check_memory_bound(multipledomains)`.
 * Does not mutate live domain arrays. Returns 1 if it fits both particle and gas caps on every rank. */
static int domain_candidate_fits_memory(int multipledomains, const std::vector<double> &seg, int n_quantities,
                                        const std::vector<int> &cand_owner)
{
    const int n_segments = multipledomains * NTask;
    std::vector<long long> t_load((size_t) NTask, 0), t_gas((size_t) NTask, 0);
    for(int s = 0; s < n_segments; s++)
    {
        const int t = cand_owner[(size_t) s];
        t_load[(size_t) t] += (long long) llround(seg[(size_t) s * (size_t) n_quantities + 1]);
        t_gas[(size_t) t]  += (long long) llround(seg[(size_t) s * (size_t) n_quantities + 3]);
    }
    for(int t = 0; t < NTask; t++)
    {
        if(t_load[(size_t) t] > (long long) DomainMaxPartLocal || t_gas[(size_t) t] > (long long) DomainMaxGasLocal) {return 0;}
    }
    return 1;
}

/* Keep all segments of each input bundle together. Build rows in fixed segment and leaf
 * order from globally reduced counts. The caps are identical for every destination rank. */
static bool domain_build_relabel_candidate(int multipledomains, const int *start, const int *end,
                                            const int *prev_leaf_owner, const std::vector<double> &seg,
                                            int n_quantities, const std::vector<int> &bundle_owner,
                                            std::vector<int> &out_owner, std::vector<int> &out_map,
                                            bool *out_used_hungarian = nullptr)
{
    if(NTask <= 1 || !prev_leaf_owner) {return false;}
    const int n_segments = multipledomains * NTask;
    const bool use_exact = NTask <= 512;
    const size_t matrix_size = use_exact ? (size_t) NTask * NTask : 0;
    std::vector<double> overlap(matrix_size, 0.0);
    std::vector<unsigned char> allowed(matrix_size, 0);
    std::vector<DomainRelabelEdge> edges;
    std::vector<std::vector<int>> segments_by_bundle((size_t) NTask);
    for(int s = 0; s < n_segments; s++)
    {
        const int bundle = bundle_owner[s];
        if(bundle < 0 || bundle >= NTask) {return false;}
        segments_by_bundle[bundle].push_back(s);
    }

    const double p_bytes = (double)(sizeof(struct particle_data) + sizeof(peanokey));
    const double g_bytes = (double) sizeof(struct gas_cell_data);
    std::vector<double> sparse_row(use_exact ? 0 : NTask, 0.0);
    std::vector<int> touched;
    for(int bundle = 0; bundle < NTask; bundle++)
    {
        const size_t offset = (size_t) bundle * NTask;
        double *row = use_exact ? overlap.data() + offset : sparse_row.data();
        long long particles = 0, gas = 0;
        for(int s : segments_by_bundle[bundle])
        {
            const double *load = seg.data() + (size_t) s * n_quantities;
            particles += llround(load[1]);
            gas += llround(load[3]);
            for(int leaf = start[s]; leaf <= end[s]; leaf++)
            {
                const int rank = prev_leaf_owner[leaf];
                if(rank < 0 || rank >= NTask) {continue;}
                const double bytes = domainCount[leaf] * p_bytes + domainCountGas[leaf] * g_bytes;
                if(bytes <= 0.0) {continue;}
                if(!use_exact && row[rank] == 0.0) {touched.push_back(rank);}
                row[rank] += bytes;
            }
        }
        if(use_exact)
        {
            const unsigned char fits = particles <= DomainMaxPartLocal && gas <= DomainMaxGasLocal;
            std::fill_n(allowed.data() + offset, NTask, fits);
        }
        else
        {
            for(int rank : touched)
            {
                edges.push_back({row[rank], bundle, rank});
                row[rank] = 0.0;
            }
            touched.clear();
        }
    }

    std::vector<int> permutation;
    const bool used_hungarian = domain_exact_bundle_relabel(NTask, overlap, allowed, permutation);
    if(!used_hungarian)
    {
        if(use_exact)
        {
            for(int bundle = 0; bundle < NTask; bundle++)
                for(int rank = 0; rank < NTask; rank++)
                {
                    const size_t entry = (size_t) bundle * NTask + rank;
                    if(allowed[entry] && overlap[entry] > 0.0) {edges.push_back({overlap[entry], bundle, rank});}
                }
        }
        if(edges.empty()) {return false;}
        domain_greedy_bundle_relabel(edges, permutation);
    }

    std::vector<int> owner((size_t) n_segments);
    bool changed = false;
    for(int s = 0; s < n_segments; s++)
    {
        owner[s] = permutation[bundle_owner[s]];
        changed |= owner[s] != bundle_owner[s];
    }
    if(!changed || !domain_candidate_fits_memory(multipledomains, seg, n_quantities, owner)) {return false;}

    out_map.resize((size_t) NTopleaves);
    for(int s = 0; s < n_segments; s++)
        std::fill(out_map.data() + start[s], out_map.data() + end[s] + 1, owner[s]);
    out_owner.swap(owner);
    if(out_used_hungarian) {*out_used_hungarian = used_hungarian;}
    return true;
}

/* Verify every balanced quantity against the supplied globally identical bounds. */
static int domain_candidate_fits_bounds(const std::vector<double> &seg, int n_quantities,
                                        const std::vector<double> &bound, const std::vector<double> &roundoff,
                                        const std::vector<int> &cand_owner)
{
    const int n_segments = (int) cand_owner.size();
    if((int) seg.size() != n_segments * n_quantities || (int) bound.size() != n_quantities ||
       (int) roundoff.size() != n_quantities) {return 0;}
    std::vector<double> held((size_t) NTask * (size_t) n_quantities, 0.0);
    for(int s = 0; s < n_segments; s++)
    {
        const int t = cand_owner[(size_t) s];
        if(t < 0 || t >= NTask) {return 0;}
        for(int q = 0; q < n_quantities; q++)
        {
            held[(size_t) t * (size_t) n_quantities + (size_t) q] +=
                seg[(size_t) s * (size_t) n_quantities + (size_t) q];
        }
    }
    for(int t = 0; t < NTask; t++)
        for(int q = 0; q < n_quantities; q++)
            if(held[(size_t) t * n_quantities + q] > domain_segment_limit(q, bound[q], roundoff[q])) {return 0;}
    return 1;
}

/* Validate the completed search map using fresh sums, then expand and verify its coverage. */
static void domain_build_verified_segment_map(int multipledomains, const int *start, const int *end,
                                              const std::vector<double> &seg, int nq,
                                              const std::vector<double> &bound, const std::vector<double> &roundoff,
                                              const std::vector<int> &owner, std::vector<int> &map)
{
    const int n_segments = multipledomains * NTask;
    if((int) owner.size() != n_segments) {return;}
    std::vector<int> counts((size_t) NTask, 0);
    for(int t : owner)
    {
        if(t < 0 || t >= NTask || ++counts[t] > multipledomains) {return;}
    }
    if(!domain_candidate_fits_bounds(seg, nq, bound, roundoff, owner) ||
       !domain_candidate_fits_memory(multipledomains, seg, nq, owner)) {return;}
    map.assign((size_t) NTopleaves, -1);
    int covered = 0;
    for(int s = 0; s < n_segments; s++)
    {
        if(start[s] < 0 || end[s] < start[s] || end[s] >= NTopleaves) {map.clear(); return;}
        for(int leaf = start[s]; leaf <= end[s]; leaf++)
        {
            if(map[leaf] >= 0) {map.clear(); return;}
            map[leaf] = owner[s];
            covered++;
        }
    }
    if(covered != NTopleaves) {map.clear();}
}

/* Maximum normalized excess over all active balanced quantities for a leaf-owner map.
 * Keep this selector in lockstep with the quantities used by the lightweight assignment. */
static double domain_candidate_max_imbalance(const int *leaf_owner, int n_quantities,
                                             int base_quantities, int has_subcycle, int has_cooling, int has_grav)
{
    double max_imbalance = 0.0;
    std::vector<double> task_hold_all((size_t) n_quantities * (size_t) NTask, 0.0);
    std::vector<double> quantity_imbalance((size_t) n_quantities, 0.0);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long) n_quantities * NTopleaves))
#endif
    for(int q = 0; q < n_quantities; q++)
    {
        double *task_hold = task_hold_all.data() + (size_t) q * (size_t) NTask;
        const float *farr = NULL;
        const int   *iarr = NULL;
        domain_keep_owners_select_array(q, base_quantities, has_subcycle, has_cooling, has_grav, &farr, &iarr);
        double total = 0.0;
        for(int leaf = 0; leaf < NTopleaves; leaf++)
        {
            const int owner = leaf_owner[leaf];
            if(owner < 0 || owner >= NTask) {continue;}
            const double value = farr ? (double) farr[leaf] : (iarr ? (double) iarr[leaf] : 0.0);
            total += value;
            task_hold[owner] += value;
        }
        if(total <= 0.0 || NTask <= 0) {continue;}
        const double mean = total / (double) NTask;
        double max_rank = 0.0;
        for(int t = 0; t < NTask; t++) {if(task_hold[t] > max_rank) {max_rank = task_hold[t];}}
        const double excess = max_rank / mean - 1.0;
        if(excess > quantity_imbalance[(size_t) q]) {quantity_imbalance[(size_t) q] = excess;}
    }
    for(int q = 0; q < n_quantities; q++) {if(quantity_imbalance[(size_t) q] > max_imbalance) {max_imbalance = quantity_imbalance[(size_t) q];}}
    return (max_imbalance > 0.0) ? max_imbalance : 0.0;
}

/* Install a verified candidate `(seg_start, seg_end, cand_owner)` into DomainStartList, DomainEndList,
 * DomainTask, and list_{load,loadgas,work,workgas}, re-verifying `domain_check_memory_bound` with exact rollback.
 * Collectively admits all rollback scratch on the host heap before mutating any domain state (never touches
 * the Base arena and never diverges across ranks on bad_alloc). */
static int domain_install_verified_candidate(int multipledomains, const int *seg_start, const int *seg_end,
                                             const std::vector<int> &cand_owner, int warn_on_fail)
{
    const int n_segments = multipledomains * NTask;
    std::vector<int> fresh_start, fresh_end, fresh_task, fresh_load, fresh_loadgas, per_task;
    std::vector<double> fresh_work, fresh_workgas;
    int inst_ok = 1;
    try
    {
        fresh_start.assign(DomainStartList, DomainStartList + n_segments);
        fresh_end.assign(DomainEndList, DomainEndList + n_segments);
        fresh_task.assign(DomainTask, DomainTask + NTopleaves);
        fresh_load.assign(list_load, list_load + NTask);
        fresh_loadgas.assign(list_loadgas, list_loadgas + NTask);
        fresh_work.assign(list_work, list_work + NTask);
        fresh_workgas.assign(list_workgas, list_workgas + NTask);
        per_task.assign((size_t) NTask, 0);
    }
    catch(const std::bad_alloc &)
    {
        inst_ok = 0;
    }
    int inst_all = 0;
    MPI_Allreduce(&inst_ok, &inst_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if(!inst_all) {return 0;}

    const long long fresh_bound_needed = domain_bound_needed;
    const int fresh_bound_limit = domain_bound_limit;

    for(int s = 0; s < n_segments; s++)
    {
        const int t = cand_owner[(size_t) s], k = t * multipledomains + per_task[(size_t) t]++;
        DomainStartList[k] = seg_start[s];
        DomainEndList[k]   = seg_end[s];
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, NTask))
#endif
    for(int s = 0; s < n_segments; s++)
    {
        const int t = cand_owner[(size_t) s];
        for(int leaf = seg_start[s]; leaf <= seg_end[s]; leaf++) {DomainTask[leaf] = t;}
    }
    gpu_peano_walk_mark_domain_task_dirty();
    int installed = 1;
    if(domain_check_memory_bound(multipledomains) != 0)
    {
        std::copy(fresh_start.begin(), fresh_start.end(), DomainStartList);
        std::copy(fresh_end.begin(), fresh_end.end(), DomainEndList);
        std::copy(fresh_task.begin(), fresh_task.end(), DomainTask);
        gpu_peano_walk_mark_domain_task_dirty();
        std::copy(fresh_load.begin(), fresh_load.end(), list_load);
        std::copy(fresh_loadgas.begin(), fresh_loadgas.end(), list_loadgas);
        std::copy(fresh_work.begin(), fresh_work.end(), list_work);
        std::copy(fresh_workgas.begin(), fresh_workgas.end(), list_workgas);
        domain_bound_needed = fresh_bound_needed;
        domain_bound_limit  = fresh_bound_limit;
        installed = 0;
        if(warn_on_fail && ThisTask == 0)
        {
            printf("Lightweight repartition: keeping the segments with their owners would exceed that memory bound, so the fresh assignment stands.\n");
        }
    }
    return installed;
}

/* Adaptive weights are updated after each decomposition from measured imbalance.
 * When cumulative gravity bands are active (DOMAIN_GRAV_BANDS_BALANCED), blend 25% of
 * normalized max_b(domainWorkGravBins[b][leaf]) into the Peano segment split weights
 * so fine gravity bands are split across enough segments to balance cleanly alongside
 * subcycle and cooling bands (zero change when gravity bands are inactive). */
static void domain_work_split_factors(int ndomain, double &fac_work, double &fac_load,
                                      double &fac_workgas, double &fac_grav_band, int &n_grav_split)
{
    double work = 0.0, load = 0.0, workgas = 0.0;
    for(int leaf = 0; leaf < ndomain; leaf++)
    {
        work += domainWork[leaf];
        load += domainCount[leaf];
        workgas += domainWorkGas[leaf];
    }
    const double total = All.DomainFacWork + All.DomainFacLoad + All.DomainFacWorkGas;
    if(workgas <= 0)
    {
        /* Redistribute the gas weight to gravity and load when there is no gas work. */
        fac_work = (All.DomainFacWork + 0.5 * All.DomainFacWorkGas) / (total * work);
        fac_load = (All.DomainFacLoad + 0.5 * All.DomainFacWorkGas) / (total * load);
        fac_workgas = 0.0;
    }
    else
    {
        fac_work = All.DomainFacWork / (total * work);
        fac_load = All.DomainFacLoad / (total * load);
        fac_workgas = All.DomainFacWorkGas / (total * workgas);
    }
    fac_grav_band = 0.0;
    n_grav_split = 0;
#ifdef DOMAIN_GRAV_BANDS_BALANCED
    if(domainWorkGravBins != NULL && GravBandsActive && GravBandWorkTotal > 0.0 && g_grav_bands_filled > 1)
    {
        const int ng = g_grav_bands_filled;
        double grav_max_sum = 0.0;
        for(int leaf = 0; leaf < ndomain; leaf++)
        {
            double mv = 0.0;
            for(int b = 0; b < ng; b++)
            {
                const double v = (double) domainWorkGravBins[(size_t) b * (size_t) ndomain + (size_t) leaf];
                if(v > mv) {mv = v;}
            }
            grav_max_sum += mv;
        }
        if(grav_max_sum > 0.0)
        {
            constexpr double kGravBandSplitShare = 0.25;
            fac_work    *= (1.0 - kGravBandSplitShare);
            fac_load    *= (1.0 - kGravBandSplitShare);
            fac_workgas *= (1.0 - kGravBandSplitShare);
            fac_grav_band = kGravBandSplitShare / grav_max_sum;
            n_grav_split = ng;
        }
    }
#endif
}

static inline double domain_leaf_split_weight(int leaf, int ndomain,
                                              double fac_work, double fac_load, double fac_workgas,
                                              double fac_grav_band, int n_grav_split)
{
    double w = fac_work * domainWork[leaf] + fac_load * domainCount[leaf] + fac_workgas * domainWorkGas[leaf];
#ifdef DOMAIN_GRAV_BANDS_BALANCED
    if(n_grav_split > 0)
    {
        double mv = 0.0;
        for(int b = 0; b < n_grav_split; b++)
        {
            const double v = (double) domainWorkGravBins[(size_t) b * (size_t) ndomain + (size_t) leaf];
            if(v > mv) {mv = v;}
        }
        w += fac_grav_band * mv;
    }
#else
    (void) ndomain; (void) fac_grav_band; (void) n_grav_split;
#endif
    return w;
}

/* Build a fresh global split in Peano order. Cut positions and owner-run ends
 * are exclusive, matching the prefix indices. Only the output ranges are inclusive. */
static void domain_findSplit_work_balanced_snapped(int ncpu, int ndomain, const int *prev_owner,
                                                 std::vector<int> &out_start, std::vector<int> &out_end)
{
    if(ncpu <= 0 || ncpu > ndomain || !prev_owner) {return;}
    double fac_work, fac_load, fac_workgas, fac_grav_band;
    int n_grav_split;
    domain_work_split_factors(ndomain, fac_work, fac_load, fac_workgas, fac_grav_band, n_grav_split);
    if(!std::isfinite(fac_work) || !std::isfinite(fac_load) || !std::isfinite(fac_workgas) || !std::isfinite(fac_grav_band)) {return;}

    const long long p_bytes = sizeof(struct particle_data) + sizeof(peanokey);
    const long long g_bytes = sizeof(struct gas_cell_data);
    std::vector<double> cum_w((size_t) ndomain + 1, 0.0);
    std::vector<long long> cum_b((size_t) ndomain + 1, 0);
    std::vector<int> run_ends;
    for(int leaf = 0; leaf < ndomain; leaf++)
    {
        cum_w[leaf + 1] = cum_w[leaf] + domain_leaf_split_weight(leaf, ndomain, fac_work, fac_load, fac_workgas, fac_grav_band, n_grav_split);
        cum_b[leaf + 1] = cum_b[leaf] + p_bytes * domainCount[leaf] + g_bytes * domainCountGas[leaf];
        if(leaf + 1 == ndomain || prev_owner[leaf] != prev_owner[leaf + 1]) {run_ends.push_back(leaf + 1);}
    }

    out_start.resize(ncpu);
    out_end.resize(ncpu);
    std::vector<long long> owner_bytes((size_t) NTask, 0);
    std::vector<int> owner_segment((size_t) NTask, -1);
    const double workavg = 1.0 / ncpu;
    int start = 0, nominal = 1;
    size_t first_run = 0, window_run = 0;
    for(int i = 0; i < ncpu - 1; i++)
    {
        const double target = (i + 1) * workavg;
        const int max_cut = ndomain - (ncpu - i - 1);
        nominal = std::max(nominal, start + 1);
        while(nominal < max_cut && cum_w[nominal] < target) {nominal++;}

        const double lo = std::max(cum_w[start] + 0.30 * workavg, target - 0.45 * workavg);
        const double hi = std::min(cum_w[start] + 1.50 * workavg, target + 0.45 * workavg);
        while(run_ends[first_run] <= start) {first_run++;}
        window_run = std::max(window_run, first_run);
        while(run_ends[window_run] <= max_cut && cum_w[run_ends[window_run]] < lo) {window_run++;}

        int cut = nominal;
        if(run_ends[window_run] <= max_cut && cum_w[run_ends[window_run]] <= hi)
        {
            if(window_run == first_run)
            {
                /* The first run end yields a wholly single-owner segment. */
                cut = run_ends[window_run];
            }
            else
            {
                /* The work windows are disjoint and advance along the Peano curve.
                 * Accumulate overlap by run to break distance ties by retained-byte fraction. */
                long long dominant_bytes = 0;
                double best_distance = HUGE_VAL, best_fraction = 0.0;
                int run_start = start;
                for(size_t r = first_run; run_ends[r] <= max_cut && cum_w[run_ends[r]] <= hi; r++)
                {
                    const int run_end = run_ends[r], owner = prev_owner[run_start];
                    if(owner >= 0 && owner < NTask)
                    {
                        if(owner_segment[owner] != i)
                        {
                            owner_segment[owner] = i;
                            owner_bytes[owner] = 0;
                        }
                        owner_bytes[owner] += cum_b[run_end] - cum_b[run_start];
                        dominant_bytes = std::max(dominant_bytes, owner_bytes[owner]);
                    }
                    run_start = run_end;
                    if(r < window_run) {continue;}

                    const double distance = std::abs(cum_w[run_end] - target);
                    const long long bytes = cum_b[run_end] - cum_b[start];
                    const double fraction = bytes > 0 ? (double) dominant_bytes / bytes : 1.0;
                    if(distance < best_distance || (distance == best_distance && fraction > best_fraction))
                    {
                        cut = run_end;
                        best_distance = distance;
                        best_fraction = fraction;
                    }
                }
            }
        }
        out_start[i] = start;
        out_end[i] = cut - 1;
        start = cut;
    }
    out_start[ncpu - 1] = start;
    out_end[ncpu - 1] = ndomain - 1;
}

/* Lightweight repartition locality preservation: tries (1) targeted swaps on the previous boundaries,
 * (2) locality-seeded ownership on the fresh and boundary-snapped splits, and
 * (3) bundle relabeling of the baseline fresh split. Candidate 1 and incumbent retention use the 4% band;
 * fresh candidates retain the 2% fair-share floor. Every candidate keeps both strict memory caps. Candidate export bytes are
 * measured from `g_local_leaf_counts` in O(NTopleaves) and reduced collectively so only a candidate that
 * migrates strictly fewer real bytes than the baseline wins. Returns 1 if installed. */
static int domain_light_keep_owners(int multipledomains, const int *prev_start, const int *prev_end, const int *prev_owner,
                                    const int *prev_leaf_owner, const int *fresh_start, const int *fresh_end)
{
    if(NTask <= 1) {return 0;}
#ifdef SUBFIND
    if(GrNr >= 0) {return 0;}
#endif
    const int n_segments = multipledomains * NTask;
    int has_subcycle = 0, has_cooling = 0, has_grav = 0, base_quantities = 4;
    const int n_quantities = domain_keep_owners_num_quantities(&has_subcycle, &has_cooling, &has_grav, &base_quantities);
    domain_keep_owners_diag_calls++;
    auto report_domain_keep_diag = [&](DomainKeepWinner winner, int prev_kept) {
        domain_keep_owners_diag_last_winner = winner;
        g_domain_keep_last_prev_kept = prev_kept;
        if(prev_kept) {domain_keep_owners_diag_prev_kept++;}
        else if(winner == KeepCand1) {domain_keep_owners_diag_cand1++;}
        else if(winner == KeepCand2) {domain_keep_owners_diag_cand2++;}
        else if(winner == KeepCand3) {domain_keep_owners_diag_cand3++;}
        else if(winner == KeepCand1Repair) {domain_keep_owners_diag_cand1_rep++;}
        else if(winner == KeepCand2Polish) {domain_keep_owners_diag_cand2_pol++;}
        else if(winner == KeepCand2Snap) {domain_keep_owners_diag_cand2_snap++;}
        else {domain_keep_owners_diag_fresh++;}
        if(ThisTask == 0 && (domain_keep_owners_diag_calls % 20ULL) == 0ULL)
        {
            double qty_imbal[6] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0}; /* grav, part, hydro, gas, sub_max, cool_max */
            if(NTopleaves > 0 && NTask > 0)
            {
                try
                {
                    std::vector<double> th((size_t) NTask, 0.0);
                    for(int q = 0; q < n_quantities; q++)
                    {
                        const float *farr = NULL;
                        const int   *iarr = NULL;
                        domain_keep_owners_select_array(q, base_quantities, has_subcycle, has_cooling, has_grav, &farr, &iarr);
                        std::fill(th.begin(), th.end(), 0.0);
                        double tot_q = 0.0;
                        for(int lf = 0; lf < NTopleaves; lf++)
                        {
                            const int ow = DomainTask[lf];
                            if(ow < 0 || ow >= NTask) {continue;}
                            const double val = farr ? (double) farr[lf] : (iarr ? (double) iarr[lf] : 0.0);
                            tot_q += val;
                            th[(size_t) ow] += val;
                        }
                        if(tot_q <= 0.0) {continue;}
                        double mx = 0.0;
                        for(int t = 0; t < NTask; t++) {if(th[(size_t) t] > mx) {mx = th[(size_t) t];}}
                        const double ratio = mx / (tot_q / (double) NTask);
                        int slot = q;
                        if(has_grav > 0 && q >= base_quantities + has_subcycle + has_cooling) {slot = 0;}
                        else if(has_cooling > 0 && q >= base_quantities + has_subcycle) {slot = 5;}
                        else if(has_subcycle > 0 && q >= base_quantities) {slot = 4;}
                        else if(q >= 4) {slot = (q < 4 + (base_quantities - 4) / 2) ? 0 : 2;}
                        if(ratio > qty_imbal[slot]) {qty_imbal[slot] = ratio;}
                    }
                }
                catch(const std::bad_alloc &) {}
            }
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
            double max_sub_leaf = 0.0;
            if(domainWorkSubcycle != NULL && SubcycleWorkNormFactor > 0.0)
            {
                const size_t sub_elems_diag = (size_t) g_subcycle_bands_filled * (size_t) NTopleaves;
                for(size_t idx = 0; idx < sub_elems_diag; idx++)
                {
                    if((double) domainWorkSubcycle[idx] > max_sub_leaf) {max_sub_leaf = (double) domainWorkSubcycle[idx];}
                }
            }
#if !(DOMAIN_TIMEBINS == 1)
            char sub_band_diag[80];
            sub_band_diag[0] = '\0';
            if(domainWorkSubcycle != NULL && SubcycleWorkNormFactor > 0.0 && g_subcycle_bands_filled > 1)
            {
                int pos = snprintf(sub_band_diag, sizeof(sub_band_diag), " sub_cuts=(");
                const int n_tot_b = g_subcycle_total_bands_filled;
                for(int b = 0; b < n_tot_b && b < g_subcycle_bands_filled && pos < (int) sizeof(sub_band_diag) - 1; b++)
                {
                    pos += snprintf(sub_band_diag + pos, sizeof(sub_band_diag) - (size_t) pos, "%s%d", b ? "," : "", SubcycleBandMaxBin[b]);
                }
                if(g_subcycle_bands_filled > n_tot_b && pos < (int) sizeof(sub_band_diag) - 1)
                {
                    pos += snprintf(sub_band_diag + pos, sizeof(sub_band_diag) - (size_t) pos, "|");
                    for(int b = n_tot_b; b < g_subcycle_bands_filled && pos < (int) sizeof(sub_band_diag) - 1; b++)
                    {
                        pos += snprintf(sub_band_diag + pos, sizeof(sub_band_diag) - (size_t) pos, "%s%d", (b > n_tot_b) ? "," : "", SubcycleBandMaxBin[b]);
                    }
                }
                if(pos < (int) sizeof(sub_band_diag) - 1) {snprintf(sub_band_diag + pos, sizeof(sub_band_diag) - (size_t) pos, ")");}
            }
#endif
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
            double max_cool_leaf = 0.0;
            if(domainWorkCooling != NULL && CoolingWorkActive && g_cooling_bands_filled > 0)
            {
                const size_t cool_elems_diag = (size_t) g_cooling_bands_filled * (size_t) NTopleaves;
                for(size_t idx = 0; idx < cool_elems_diag; idx++)
                {
                    if((double) domainWorkCooling[idx] > max_cool_leaf) {max_cool_leaf = (double) domainWorkCooling[idx];}
                }
            }
            char cool_band_diag[64];
            cool_band_diag[0] = '\0';
            if(domainWorkCooling != NULL && CoolingWorkActive && g_cooling_bands_filled > 0)
            {
                int pos = snprintf(cool_band_diag, sizeof(cool_band_diag), " cool_cuts=(");
                for(int b = 0; b < g_cooling_bands_filled && pos < (int) sizeof(cool_band_diag) - 1; b++)
                {
                    pos += snprintf(cool_band_diag + pos, sizeof(cool_band_diag) - (size_t) pos, "%s%d", b ? "," : "", CoolingBandMaxBin[b]);
                }
                if(pos < (int) sizeof(cool_band_diag) - 1) {snprintf(cool_band_diag + pos, sizeof(cool_band_diag) - (size_t) pos, ")");}
            }
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
            double max_grav_leaf = 0.0;
            if(domainWorkGravBins != NULL && GravBandsActive && g_grav_bands_filled > 0)
            {
                const size_t grav_elems_diag = (size_t) g_grav_bands_filled * (size_t) NTopleaves;
                for(size_t idx = 0; idx < grav_elems_diag; idx++)
                {
                    if((double) domainWorkGravBins[idx] > max_grav_leaf) {max_grav_leaf = (double) domainWorkGravBins[idx];}
                }
            }
            char grav_band_diag[64];
            grav_band_diag[0] = '\0';
            if(domainWorkGravBins != NULL && GravBandsActive && g_grav_bands_filled > 0)
            {
                int pos = snprintf(grav_band_diag, sizeof(grav_band_diag), " grav_cuts=(");
                for(int b = 0; b < g_grav_bands_filled && pos < (int) sizeof(grav_band_diag) - 1; b++)
                {
                    pos += snprintf(grav_band_diag + pos, sizeof(grav_band_diag) - (size_t) pos, "%s%d", b ? "," : "", GravBandMaxBin[b]);
                }
                if(pos < (int) sizeof(grav_band_diag) - 1) {snprintf(grav_band_diag + pos, sizeof(grav_band_diag) - (size_t) pos, ")");}
            }
#endif
            printf("..domain_keep (rank0, cum): calls=%llu cand1=%llu cand2=%llu cand2_hung_win=%llu cand3=%llu fresh=%llu prev_kept=%llu"
                   " cand1_rep=%llu cand2_pol=%llu cand2_snap=%llu"
                   " prep=%.3f cost=%.3f toptree=%.3f sumcost=%.3f split=%.3f exch=%.3f post_ph=%.3f cand2_infeas=%llu cand2_move15=%llu"
                   " total_mig_MB=%.3f cand1_mig_MB=%.3f cand2_mig_MB=%.3f cand1_rep_mig_MB=%.3f cand2_pol_mig_MB=%.3f cand2_snap_mig_MB=%.3f"
                   " cand1_fail_qty=(grav=%llu,part=%llu,hydro=%llu,gas=%llu,subcycle=%llu,cool=%llu,mem=%llu)"
                   " imbal=(grav=%.3f,part=%.3f,hydro=%.3f,gas=%.3f,sub=%.3f,cool=%.3f)"
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
                   " sub_ref=%d sub_K=%d sub_max_leaf=%.4f"
#if !(DOMAIN_TIMEBINS == 1)
                   "%s"
#endif
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
                   " cool_act=%d cool_K=%d cool_max_leaf=%.4f%s"
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
                   " grav_act=%d grav_K=%d grav_max_leaf=%.4f%s"
#endif
                   "\n",
                   domain_keep_owners_diag_calls, domain_keep_owners_diag_cand1,
                   domain_keep_owners_diag_cand2, domain_keep_owners_diag_cand2_hung_win, domain_keep_owners_diag_cand3,
                   domain_keep_owners_diag_fresh, domain_keep_owners_diag_prev_kept,
                   domain_keep_owners_diag_cand1_rep, domain_keep_owners_diag_cand2_pol, domain_keep_owners_diag_cand2_snap,
                   g_domain_phase_diag.prep, g_domain_phase_diag.cost, g_domain_phase_diag.toptree,
                   g_domain_phase_diag.sumcost, g_domain_phase_diag.split, g_domain_phase_diag.exch,
                   g_domain_phase_diag.post_ph, domain_keep_owners_diag_cand2_infeas,
                   domain_keep_owners_diag_cand2_move15, g_domain_phase_diag.total_mig_mb,
                   g_domain_phase_diag.cand1_mig_mb,
                   g_domain_phase_diag.cand2_mig_mb, g_domain_phase_diag.cand1_rep_mig_mb,
                   g_domain_phase_diag.cand2_pol_mig_mb, g_domain_phase_diag.cand2_snap_mig_mb,
                   cand1_fail_qty[0], cand1_fail_qty[1], cand1_fail_qty[2], cand1_fail_qty[3],
                   cand1_fail_qty[4], cand1_fail_qty[5], cand1_fail_qty[6],
                   qty_imbal[0], qty_imbal[1], qty_imbal[2], qty_imbal[3], qty_imbal[4], qty_imbal[5]
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
                   , SubcycleWorkRefBin, g_subcycle_bands_filled, max_sub_leaf
#if !(DOMAIN_TIMEBINS == 1)
                   , sub_band_diag
#endif
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
                   , CoolingWorkActive, g_cooling_bands_filled, max_cool_leaf, cool_band_diag
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
                   , GravBandsActive, g_grav_bands_filled, max_grav_leaf, grav_band_diag
#endif
            );
            printf("..domain_exch split (rank0, cum s): alloc=%.3f pack=%.3f comp=%.3f mpi=%.3f post=%.3f pin_ok=%llu pin_fb=%llu direct_ok=%llu direct_rounds=%llu win_mb=%d direct_GB=%.3f xpmem_GB=%.3f"
                   " fb_dev=%llu fb_ord=%llu fb_win=%llu fb_park=%llu fb_r0=%llu fb_reuse=%llu"
                   " | post_tree=%.3f post_pref=%.3f post_tb=%.3f post_lay=%.3f"
                   " | split_c1=%.3f split_c1_solve=%.3f split_c2=%.3f split_c3=%.3f split_eval=%.3f split_c1r=%.3f split_c2p=%.3f"
                   " | refine_s=%.3f fresh_s=%.3f"
                   " | exch_post=%.3f exch_wait=%.3f credit_wait=%.3f gpu_encode=%.3f gpu_decode=%.3f"
                   " | gpu_cost_ok=%llu gpu_sumcost_ok=%llu leaf_host_fb=%llu\n",
                   g_domain_phase_diag.exch_alloc, g_domain_phase_diag.exch_pack, g_domain_phase_diag.exch_comp,
                   g_domain_phase_diag.exch_mpi, g_domain_phase_diag.exch_post, g_domain_phase_diag.pin_hits,
                   g_domain_phase_diag.pin_fallbacks, g_domain_phase_diag.direct_ok, g_domain_phase_diag.direct_rounds,
                   g_domain_phase_diag.win_mb, g_domain_phase_diag.direct_bytes / 1.0e9,
                   g_domain_phase_diag.xpmem_bytes / 1.0e9, g_domain_phase_diag.fb_dev, g_domain_phase_diag.fb_ord,
                   g_domain_phase_diag.fb_win, g_domain_phase_diag.fb_park, g_domain_phase_diag.fb_r0,
                   g_domain_phase_diag.fb_reuse, g_domain_phase_diag.post_tree, g_domain_phase_diag.post_pref,
                   g_domain_phase_diag.post_tb, g_domain_phase_diag.post_lay,
                   g_domain_phase_diag.split_c1, g_domain_phase_diag.split_c1_solve,
                   g_domain_phase_diag.split_c2, g_domain_phase_diag.split_c3, g_domain_phase_diag.split_eval,
                   g_domain_phase_diag.split_c1r, g_domain_phase_diag.split_c2p,
                   g_domain_phase_diag.refine_s, g_domain_phase_diag.fresh_s,
                   g_domain_phase_diag.exch_mpi_post, g_domain_phase_diag.exch_mpi_wait, g_domain_phase_diag.credit_wait,
                   g_domain_phase_diag.gpu_encode, g_domain_phase_diag.gpu_decode,
                   g_domain_phase_diag.gpu_cost_ok, g_domain_phase_diag.gpu_sumcost_ok, g_domain_phase_diag.leaf_host_fb);
        }
    };

    /* Validate prev_owner gives every rank multipledomains segments. */
    int prev_valid = 1;
    int current_memory_safe = 0;
    std::vector<int> per_task;
    std::vector<double> bound, roundoff, incumbent_bound, incumbent_roundoff, seg_tbl, prev_bytes;
    std::vector<int> prev_owner_vec, cand1_owner, cand2_owner, cand3_owner;
    std::vector<int> cand1_map, cand2_map, cand3_map;
    std::vector<int> cand1_rep_owner, cand1_rep_map, cand2_pol_owner, cand2_pol_map;
    std::vector<int> cand2_relabel_owner, cand2_relabel_map;
    std::vector<int> snapped_start, snapped_end, cand2_snap_owner, cand2_snap_map;
    bool cand2_used_hungarian = false;
    const bool time_split = ThisTask == 0;
    int alloc_ok = (g_local_leaf_counts_valid && g_local_leaf_counts && g_local_leaf_counts_n == NTopleaves) ? 1 : 0;
    if(alloc_ok)
    {
        const double c1_t0 = time_split ? my_second() : 0.0;
        try
        {
            per_task.assign((size_t) NTask, 0);
            for(int s = 0; s < n_segments; s++)
            {
                if(prev_owner[s] < 0 || prev_owner[s] >= NTask) {prev_valid = 0; break;}
                per_task[(size_t) prev_owner[s]]++;
            }
            for(int t = 0; t < NTask && prev_valid; t++) {if(per_task[(size_t) t] != multipledomains) {prev_valid = 0;}}
            if(prev_valid && prev_leaf_owner != NULL)
            {
                for(int leaf = 0; leaf < NTopleaves; leaf++)
                {
                    if(prev_leaf_owner[leaf] < 0 || prev_leaf_owner[leaf] >= NTask) {prev_valid = 0; break;}
                }
            }

            domain_keep_owners_baseline_bounds(n_quantities, base_quantities, has_subcycle, has_cooling, has_grav,
                                               DOMAIN_KEEP_OWNERS_FAIR_SHARE_FLOOR, bound, roundoff, /*record_fresh_share=*/true);
            domain_keep_owners_baseline_bounds(n_quantities, base_quantities, has_subcycle, has_cooling, has_grav,
                                               DOMAIN_KEEP_OWNERS_INCUMBENT_FLOOR, incumbent_bound, incumbent_roundoff);

            const long long p_bytes = sizeof(struct particle_data) + sizeof(peanokey);
            const long long g_bytes = sizeof(struct gas_cell_data);
            int have_cand1 = 0;

            /* Candidate 1: previous segment boundaries, targeted swaps from prev_owner. */
            if(prev_valid)
            {
                domain_keep_owners_fill_seg_table(n_segments, prev_start, prev_end, n_quantities, base_quantities, has_subcycle, has_cooling, has_grav, seg_tbl);
                prev_owner_vec.assign(prev_owner, prev_owner + n_segments);
                current_memory_safe = domain_candidate_fits_memory(multipledomains, seg_tbl, n_quantities, prev_owner_vec);
                prev_bytes.resize((size_t) n_segments);
                for(int s = 0; s < n_segments; s++)
                {
                    prev_bytes[(size_t) s] = seg_tbl[(size_t) s * (size_t) n_quantities + 1] * p_bytes
                                           + seg_tbl[(size_t) s * (size_t) n_quantities + 3] * g_bytes;
                }
                const int prev_bounds_ok = domain_candidate_fits_bounds(seg_tbl, n_quantities,
                                                                         incumbent_bound, incumbent_roundoff,
                                                                         prev_owner_vec);
                /* Fast infeasibility pre-check: if any single frozen segment already violates
                 * incumbent_bound + incumbent_roundoff, no whole-segment swap can fix it; skip
                 * the 400k-eval frozen solver and go straight to Cand2/fresh. */
                int single_seg_fail_q = -1;
                for(int s = 0; s < n_segments && single_seg_fail_q < 0; s++)
                {
                    const double *row = &seg_tbl[(size_t) s * (size_t) n_quantities];
                    for(int q = 0; q < n_quantities; q++)
                    {
                        if(incumbent_bound[(size_t) q] > 0.0 && row[q] > incumbent_bound[(size_t) q] + incumbent_roundoff[(size_t) q])
                        {
                            single_seg_fail_q = q;
                            break;
                        }
                    }
                }
                int fail_quantity = single_seg_fail_q;
                int c1_ok = 0;
                if(single_seg_fail_q < 0)
                {
                    const double c1_solve_t0 = time_split ? my_second() : 0.0;
                    c1_ok = domain_targeted_keep_owners_solve(multipledomains, seg_tbl, n_quantities,
                                                              incumbent_bound, incumbent_roundoff,
                                                              prev_owner_vec, prev_owner_vec, prev_bytes, cand1_owner, &fail_quantity);
                    if(time_split) {g_domain_phase_diag.split_c1_solve += timediff(c1_solve_t0, my_second());}
                }
                if(c1_ok && domain_candidate_fits_memory(multipledomains, seg_tbl, n_quantities, cand1_owner))
                {
                    cand1_map.resize((size_t) NTopleaves);
                    for(int s = 0; s < n_segments; s++)
                    {
                        const int t = cand1_owner[(size_t) s];
                        for(int leaf = prev_start[s]; leaf <= prev_end[s]; leaf++) {cand1_map[(size_t) leaf] = t;}
                    }
                    have_cand1 = 1;
                }
                else if(ThisTask == 0)
                {
                    if(c1_ok) {cand1_fail_qty[6]++;}
                    else if(fail_quantity >= 0)
                    {
                        /* Fold time-bin, subcycle, cooling, and gravity-band costs into their diagnostic category. */
                        int qty = fail_quantity;
                        if(has_grav > 0 && qty >= base_quantities + has_subcycle + has_cooling) {qty = 0;}
                        else if(has_cooling > 0 && qty >= base_quantities + has_subcycle) {qty = 5;}
                        else if(has_subcycle > 0 && qty >= base_quantities) {qty = 4;}
                        else if(qty >= 4) {qty = qty < 4 + (base_quantities - 4) / 2 ? 0 : 2;}
                        cand1_fail_qty[qty]++;
                    }
                }
                if(!have_cand1)
                {
                    const double repair_t0 = time_split ? my_second() : 0.0;
                    if(domain_repair_keep_owners_cycles(multipledomains, seg_tbl, n_quantities,
                                                       incumbent_bound, incumbent_roundoff, prev_owner_vec, prev_bytes,
                                                       cand1_rep_owner))
                    {
                        domain_build_verified_segment_map(multipledomains, prev_start, prev_end, seg_tbl, n_quantities,
                                                          incumbent_bound, incumbent_roundoff, cand1_rep_owner, cand1_rep_map);
                    }
                    if(time_split) {g_domain_phase_diag.split_c1r += timediff(repair_t0, my_second());}
                }
                current_memory_safe = current_memory_safe && prev_bounds_ok;
                /* Release Candidate 1 segment table before fresh so only one table is live. */
                std::vector<double>().swap(seg_tbl);
            }

            int moved_segments = 0;
            if(have_cand1)
            {
                for(int s = 0; s < n_segments; s++) {if(cand1_owner[s] != prev_owner[s]) {moved_segments++;}}
            }
            const bool cand1_moved15 = 20LL * moved_segments > 3LL * n_segments;
            const bool run_fresh_candidates = (!have_cand1 || cand1_moved15);
            if(time_split) {g_domain_phase_diag.split_c1 += timediff(c1_t0, my_second());}
            /* Candidate 2: fresh segment boundaries seeded from previous leaf ownership (zero extra MPI).
             * Run when Candidate 1 failed or swapped >15% of segments. */
            if(cand1_moved15) {domain_keep_owners_diag_cand2_move15++;}
            /* Build the shared fresh segment table with full OpenMP width. Then solve the
             * locality-seeded cuts in one section and relabel baseline bundles in the other.
             * Their elapsed timers can overlap. */
            if(run_fresh_candidates && prev_leaf_owner)
            {
                domain_keep_owners_fill_seg_table(n_segments, fresh_start, fresh_end, n_quantities, base_quantities, has_subcycle, has_cooling, has_grav, seg_tbl);
                int c2_alloc_bad = 0, c3_alloc_bad = 0;
                const auto section_time = []() {
#ifdef _OPENMP
                    /* my_second() calls MPI_Wtime. Keep MPI calls on the main thread. */
                    if(omp_get_thread_num() != 0) {return omp_get_wtime();}
#endif
                    return my_second();
                };
                const auto solve_fresh = [&](const int *start, const int *end, const std::vector<double> &table,
                                             std::vector<int> &owner, std::vector<int> &pol_owner, std::vector<int> &pol_map) {
                    std::vector<int> pref_owner((size_t) n_segments, -1), init_fresh_owner;
                    std::vector<double> pref_bytes((size_t) n_segments, 0.0);
                    /* Each segment needs at most one sparse entry per leaf in its own range. */
                    std::vector<DomainOwnerPrefs::Entry> overlap((size_t) NTopleaves);
                    std::vector<DomainOwnerPrefs> prefs((size_t) n_segments);
#ifdef _OPENMP
                    const int c2_threads = omp_get_max_threads();
                    std::vector<long long> rank_acc((size_t) c2_threads * (size_t) NTask, 0);
                    std::vector<int> touched((size_t) c2_threads * (size_t) NTask, 0);
                    std::vector<int> touched_count((size_t) c2_threads, 0);
#else
                    std::vector<long long> rank_acc((size_t) NTask, 0);
                    std::vector<int> touched((size_t) NTask, 0);
                    int touched_count = 0;
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, NTopleaves))
#endif
                    for(int s = 0; s < n_segments; s++)
                    {
#ifdef _OPENMP
                        const int tid = omp_get_thread_num();
                        long long *rank_acc_local = rank_acc.data() + (size_t) tid * (size_t) NTask;
                        int *touched_local = touched.data() + (size_t) tid * (size_t) NTask;
                        int &n_touched = touched_count[(size_t) tid];
                        n_touched = 0;
#else
                        long long *rank_acc_local = rank_acc.data();
                        int *touched_local = touched.data();
                        int &n_touched = touched_count;
                        n_touched = 0;
#endif
                        for(int leaf = start[s]; leaf <= end[s]; leaf++)
                        {
                            const int r = prev_leaf_owner[leaf];
                            if(r < 0 || r >= NTask) {continue;}
                            const long long b = domainCount[leaf] * p_bytes + domainCountGas[leaf] * g_bytes;
                            if(b <= 0) {continue;}
                            if(rank_acc_local[r] == 0) {touched_local[n_touched++] = r;}
                            rank_acc_local[r] += b;
                        }
                        auto &row = prefs[s];
                        row.overlap = overlap.data() + start[s];
                        for(int j = 0; j < n_touched; j++)
                        {
                            const int r = touched_local[j];
                            const long long b = rank_acc_local[r];
                            rank_acc_local[r] = 0;
                            row.insert(r, b);
                        }
                        pref_owner[s] = row.entries[0].owner;
                        pref_bytes[s] = row.entries[0].bytes;
                    }
                    int c2_ok = 0;
                    if(domain_seed_owners_from_prefs(multipledomains, table, n_quantities, bound, roundoff, pref_owner, pref_bytes, init_fresh_owner, &prefs))
                    {
                        c2_ok = domain_targeted_keep_owners_solve(multipledomains, table, n_quantities, bound, roundoff,
                                                                  init_fresh_owner, pref_owner, pref_bytes, owner);
                    }
                    if(!c2_ok || !domain_candidate_fits_memory(multipledomains, table, n_quantities, owner)) {return false;}
                    const double polish_t0 = time_split ? section_time() : 0.0;
                    if(domain_polish_fresh_overlap_bytes(multipledomains, table, n_quantities, bound, roundoff,
                                                         prefs, owner, pol_owner))
                    {
                        domain_build_verified_segment_map(multipledomains, start, end, table, n_quantities,
                                                          bound, roundoff, pol_owner, pol_map);
                    }
                    if(time_split) {g_domain_phase_diag.split_c2p += timediff(polish_t0, section_time());}
                    return true;
                };
#ifdef _OPENMP
#pragma omp parallel sections num_threads(2) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, n_segments))
#endif
                {
#ifdef _OPENMP
#pragma omp section
#endif
                    {
                        const double c2_t0 = time_split ? section_time() : 0.0;
                        try
                        {
                            if(prev_valid)
                            {
                                domain_findSplit_work_balanced_snapped(n_segments, NTopleaves, prev_leaf_owner, snapped_start, snapped_end);
                                if(!snapped_start.empty())
                                {
                                    std::vector<double> snapped_table;
                                    std::vector<int> polished_owner;
                                    domain_keep_owners_fill_seg_table(n_segments, snapped_start.data(), snapped_end.data(),
                                                                      n_quantities, base_quantities, has_subcycle, has_cooling, has_grav, snapped_table);
                                    if(solve_fresh(snapped_start.data(), snapped_end.data(), snapped_table,
                                                   cand2_snap_owner, polished_owner, cand2_snap_map))
                                    {
                                        if(!cand2_snap_map.empty()) {cand2_snap_owner.swap(polished_owner);}
                                        else
                                        {
                                            domain_build_verified_segment_map(multipledomains, snapped_start.data(), snapped_end.data(),
                                                                              snapped_table, n_quantities, bound, roundoff,
                                                                              cand2_snap_owner, cand2_snap_map);
                                        }
                                    }
                                }
                            }
                            /* Only run the unsnapped global fresh solver as the feasibility fallback
                             * when no previous owner map exists or Cand2Snapped did not produce a
                             * verified map, avoiding doubling split_c2 host OMP work when snapped
                             * cuts already dominate. */
                            if(cand2_snap_map.empty() &&
                               solve_fresh(fresh_start, fresh_end, seg_tbl, cand2_owner, cand2_pol_owner, cand2_pol_map))
                            {
                                cand2_map.resize((size_t) NTopleaves);
                                for(int s = 0; s < n_segments; s++)
                                {
                                    const int t = cand2_owner[(size_t) s];
                                    for(int leaf = fresh_start[s]; leaf <= fresh_end[s]; leaf++) {cand2_map[(size_t) leaf] = t;}
                                }
                                domain_build_relabel_candidate(multipledomains, fresh_start, fresh_end,
                                                               prev_leaf_owner, seg_tbl, n_quantities, cand2_owner,
                                                               cand2_relabel_owner, cand2_relabel_map, &cand2_used_hungarian);
                            }
                        }
                        catch(const std::bad_alloc &)
                        {
                            c2_alloc_bad = 1;
                            cand2_map.clear();
                            cand2_snap_map.clear();
                        }
                        if(time_split) {g_domain_phase_diag.split_c2 += timediff(c2_t0, section_time());}
                    }
#ifdef _OPENMP
#pragma omp section
#endif
                    {
                        const double c3_t0 = time_split ? section_time() : 0.0;
                        try
                        {
                            std::vector<int> baseline_owner((size_t) n_segments);
                            for(int s = 0; s < n_segments; s++) {baseline_owner[s] = DomainTask[fresh_start[s]];}
                            domain_build_relabel_candidate(multipledomains, fresh_start, fresh_end,
                                                           prev_leaf_owner, seg_tbl, n_quantities, baseline_owner,
                                                           cand3_owner, cand3_map);
                        }
                        catch(const std::bad_alloc &)
                        {
                            c3_alloc_bad = 1;
                            cand3_map.clear();
                        }
                        if(time_split) {g_domain_phase_diag.split_c3 += timediff(c3_t0, section_time());}
                    }
                }
                std::vector<double>().swap(seg_tbl);
                if(c2_alloc_bad || c3_alloc_bad) {alloc_ok = 0;}
                if(cand2_map.empty() && cand2_snap_map.empty()) {domain_keep_owners_diag_cand2_infeas++;}
            }
        }
        catch(const std::bad_alloc &)
        {
            alloc_ok = 0;
        }
    }

    int all_ok = 0;
    MPI_Allreduce(&alloc_ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if(!all_ok) {report_domain_keep_diag(KeepFresh, 0); return 0;}

    const int has1 = !cand1_map.empty() ? 1 : 0;
    const int has2 = !cand2_map.empty() ? 1 : 0;
    const int has3 = !cand3_map.empty() ? 1 : 0;
    const int has_prev = (prev_valid && current_memory_safe && prev_leaf_owner != NULL) ? 1 : 0;
    if(!has1 && !has2 && !has3 && !has_prev && cand1_rep_map.empty() && cand2_snap_map.empty())
    {
        report_domain_keep_diag(KeepFresh, 0);
        return 0;
    }

    const double eval_t0 = time_split ? my_second() : 0.0;

    /* Measure all fresh variants together because
     * the previous-owner overlap only approximates current residence. */
    enum {FreshMap, Cand1Map, Cand2Map, Cand2RelabelMap, Cand3Map, PrevMap, Cand1RepairMap, Cand2PolishMap, Cand2SnapMap, MapCount};
    static_assert(MapCount <= DOMAIN_EXPORT_MAPS, "export map capacity");
    const int *maps[MapCount] = {
        DomainTask,
        has1 ? cand1_map.data() : NULL,
        has2 ? cand2_map.data() : NULL,
        cand2_relabel_map.empty() ? NULL : cand2_relabel_map.data(),
        has3 ? cand3_map.data() : NULL,
        has_prev ? prev_leaf_owner : NULL,
        cand1_rep_map.empty() ? NULL : cand1_rep_map.data(),
        cand2_pol_map.empty() ? NULL : cand2_pol_map.data(),
        cand2_snap_map.empty() ? NULL : cand2_snap_map.data()
    };
    unsigned long long gbytes[MapCount] = {};
    domain_measure_export_bytes_multi(MapCount, maps, gbytes);

    auto winner_map_index = FreshMap;
    for(const auto candidate : {Cand1Map, Cand2Map, Cand2RelabelMap, Cand3Map, Cand1RepairMap, Cand2PolishMap, Cand2SnapMap})
    {
        if(maps[candidate] && gbytes[candidate] < gbytes[winner_map_index]) {winner_map_index = candidate;}
    }

    /* Migration-cost hysteresis: retaining the previous step's assignment is allowed only after the
     * exact incumbent-band and strict memory checks above. */
    int prev_kept = 0;
    if(has_prev && gbytes[PrevMap] < gbytes[winner_map_index])
    {
        const unsigned long long local_particle_bytes = (unsigned long long) NumPart * (unsigned long long)(sizeof(struct particle_data) + sizeof(peanokey))
                                                      + (unsigned long long) N_gas * (unsigned long long) sizeof(struct gas_cell_data);
        unsigned long long total_particle_bytes = 0ULL;
        MPI_Allreduce(&local_particle_bytes, &total_particle_bytes, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        const double prev_imbalance = domain_candidate_max_imbalance(prev_leaf_owner, n_quantities, base_quantities, has_subcycle, has_cooling, has_grav);
        const double winner_imbalance = domain_candidate_max_imbalance(maps[winner_map_index], n_quantities, base_quantities, has_subcycle, has_cooling, has_grav);
        const double extra_moved_frac = (total_particle_bytes > 0ULL) ? (double)(gbytes[winner_map_index] - gbytes[PrevMap]) / (double) total_particle_bytes : 0.0;
        const double required_improvement = std::max(0.02, 0.25 * extra_moved_frac);
        if((prev_imbalance - winner_imbalance) < required_improvement)
        {
            prev_kept = domain_install_verified_candidate(multipledomains, prev_start, prev_end, prev_owner_vec, 0);
        }
    }

    DomainKeepWinner winner = KeepFresh;
    if(!prev_kept)
    {
        if(winner_map_index == Cand1Map || winner_map_index == Cand1RepairMap)
        {
            const bool repaired = winner_map_index == Cand1RepairMap;
            const auto &owner = repaired ? cand1_rep_owner : cand1_owner;
            if(domain_install_verified_candidate(multipledomains, prev_start, prev_end, owner, 1))
            {
                winner = repaired ? KeepCand1Repair : KeepCand1;
            }
        }
        else if(winner_map_index == Cand2SnapMap)
        {
            if(domain_install_verified_candidate(multipledomains, snapped_start.data(), snapped_end.data(), cand2_snap_owner, 0))
            {
                winner = KeepCand2Snap;
            }
        }
        else if(winner_map_index != FreshMap)
        {
            const bool relabeled = winner_map_index == Cand2RelabelMap;
            const bool polished = winner_map_index == Cand2PolishMap;
            const bool cand3 = winner_map_index == Cand3Map;
            const auto &owner = cand3 ? cand3_owner : polished ? cand2_pol_owner : relabeled ? cand2_relabel_owner : cand2_owner;
            if(domain_install_verified_candidate(multipledomains, fresh_start, fresh_end, owner, 0))
            {
                winner = cand3 ? KeepCand3 : polished ? KeepCand2Polish : KeepCand2;
                if(time_split && relabeled && cand2_used_hungarian) {domain_keep_owners_diag_cand2_hung_win++;}
            }
        }
    }
    if(time_split) {g_domain_phase_diag.split_eval += timediff(eval_t0, my_second());}
    report_domain_keep_diag(winner, prev_kept);
    return prev_kept || winner != KeepFresh;
}

/* Full-decomposition locality preservation: gathers each fresh segment's dominant resident owner via one
 * collective MPI_DOUBLE_INT/MPI_MAXLOC over `g_local_leaf_counts` in O(NTopleaves) (never rescans P[]),
 * seeds ownership from those resident ranks, and runs the same targeted swap solver against the baseline bounds
 * (with `DOMAIN_KEEP_OWNERS_FAIR_SHARE_FLOOR` + roundoff). Installs only if every bound and strict memory cap
 * is satisfied and real export bytes drop. */
static int domain_full_keep_owners(int multipledomains, const int *fresh_start, const int *fresh_end)
{
    if(NTask <= 1) {return 0;}
#ifdef SUBFIND
    if(GrNr >= 0) {return 0;}
#endif
    const int n_segments = multipledomains * NTask;
    int has_subcycle = 0, has_cooling = 0, has_grav = 0, base_quantities = 4;
    const int n_quantities = domain_keep_owners_num_quantities(&has_subcycle, &has_cooling, &has_grav, &base_quantities);

    struct DomainSegMaxLoc { double val; int rank; };
    std::vector<DomainSegMaxLoc> loc_ml, glob_ml;
    int prep_ok = (g_local_leaf_counts_valid && g_local_leaf_counts && g_local_leaf_counts_n == NTopleaves) ? 1 : 0;
    if(prep_ok)
    {
        try
        {
            loc_ml.resize((size_t) n_segments);
            glob_ml.resize((size_t) n_segments);
        }
        catch(const std::bad_alloc &)
        {
            prep_ok = 0;
        }
    }
    int prep_all = 0;
    MPI_Allreduce(&prep_ok, &prep_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if(!prep_all) {return 0;}

    const uint64_t p_bytes = (uint64_t)(sizeof(struct particle_data) + sizeof(peanokey));
    const uint64_t g_bytes = (uint64_t) sizeof(struct gas_cell_data);
    const uint64_t max_exact_dbl = (1ULL << 53);
    const int *lc_part = g_local_leaf_counts;
    const int *lc_gas  = g_local_leaf_counts + (size_t) NTopleaves;
    for(int s = 0; s < n_segments; s++)
    {
        uint64_t sb = 0ULL;
        for(int leaf = fresh_start[s]; leaf <= fresh_end[s]; leaf++)
        {
            sb += (uint64_t) lc_part[leaf] * p_bytes + (uint64_t) lc_gas[leaf] * g_bytes;
        }
        const uint64_t b = (sb <= max_exact_dbl) ? sb : max_exact_dbl;
        loc_ml[(size_t) s].val  = (double) b;
        loc_ml[(size_t) s].rank = ThisTask;
    }
    MPI_Allreduce(loc_ml.data(), glob_ml.data(), n_segments, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD);
    std::vector<DomainSegMaxLoc>().swap(loc_ml);

    std::vector<double> bound, roundoff, seg_fresh, pref_bytes;
    std::vector<int> pref_owner, init_owner, cand_owner, cand_map, relabel_owner, relabel_map;
    int solve_ok = 1;
    try
    {
        pref_owner.assign((size_t) n_segments, -1);
        pref_bytes.assign((size_t) n_segments, 0.0);
        double total_pref = 0.0;
        for(int s = 0; s < n_segments; s++)
        {
            if(glob_ml[(size_t) s].val > 0.0)
            {
                pref_owner[(size_t) s] = glob_ml[(size_t) s].rank;
                pref_bytes[(size_t) s] = glob_ml[(size_t) s].val;
                total_pref += glob_ml[(size_t) s].val;
            }
        }
        std::vector<DomainSegMaxLoc>().swap(glob_ml);
        if(total_pref > 0.0)
        {
            domain_keep_owners_baseline_bounds(n_quantities, base_quantities, has_subcycle, has_cooling, has_grav,
                                               DOMAIN_KEEP_OWNERS_FAIR_SHARE_FLOOR, bound, roundoff, /*record_fresh_share=*/true);
            domain_keep_owners_fill_seg_table(n_segments, fresh_start, fresh_end, n_quantities, base_quantities, has_subcycle, has_cooling, has_grav, seg_fresh);
            int cf_ok = 0;
            if(domain_seed_owners_from_prefs(multipledomains, seg_fresh, n_quantities, bound, roundoff, pref_owner, pref_bytes, init_owner))
            {
                cf_ok = domain_targeted_keep_owners_solve(multipledomains, seg_fresh, n_quantities, bound, roundoff,
                                                          init_owner, pref_owner, pref_bytes, cand_owner);
            }
            if(cf_ok && domain_candidate_fits_memory(multipledomains, seg_fresh, n_quantities, cand_owner))
            {
                cand_map.resize((size_t) NTopleaves);
                for(int s = 0; s < n_segments; s++)
                {
                    const int t = cand_owner[(size_t) s];
                    for(int leaf = fresh_start[s]; leaf <= fresh_end[s]; leaf++) {cand_map[(size_t) leaf] = t;}
                }
            }
            std::vector<double>().swap(seg_fresh);

            /* Fallback candidate: greedy rank-ID bijection of the fresh baseline using the
             * resident segment owners gathered above (0% load-balance change, zero extra MPI). */
            {
                std::vector<std::vector<int>> task_segs((size_t) NTask);
                bool valid_baseline = true;
                for(int s = 0; s < n_segments; s++)
                {
                    const int ft = DomainTask[fresh_start[s]];
                    if(ft >= 0 && ft < NTask) {task_segs[(size_t) ft].push_back(s);}
                    else {valid_baseline = false;}
                }
                std::vector<double> r_acc((size_t) NTask, 0.0);
                std::vector<int> touched;
                touched.reserve(32);
                std::vector<DomainRelabelEdge> edges;
                edges.reserve((size_t) NTask * 4);
                for(int ft = 0; ft < NTask; ft++)
                {
                    touched.clear();
                    for(int s : task_segs[(size_t) ft])
                    {
                        const int pr = pref_owner[(size_t) s];
                        const double b = pref_bytes[(size_t) s];
                        if(pr < 0 || pr >= NTask || b <= 0.0) {continue;}
                        if(r_acc[(size_t) pr] == 0.0) {touched.push_back(pr);}
                        r_acc[(size_t) pr] += b;
                    }
                    for(int pr : touched)
                    {
                        edges.push_back(DomainRelabelEdge{r_acc[(size_t) pr], ft, pr});
                        r_acc[(size_t) pr] = 0.0;
                    }
                }
                if(valid_baseline && !edges.empty())
                {
                    std::vector<int> permutation;
                    domain_greedy_bundle_relabel(edges, permutation);
                    for(int t = 0; t < NTask; t++)
                    {
                        if(permutation[t] == t) {continue;}
                        relabel_owner.resize((size_t) n_segments);
                        relabel_map.resize((size_t) NTopleaves);
                        for(int s = 0; s < n_segments; s++)
                        {
                            const int owner = permutation[DomainTask[fresh_start[s]]];
                            relabel_owner[s] = owner;
                            std::fill(relabel_map.data() + fresh_start[s], relabel_map.data() + fresh_end[s] + 1, owner);
                        }
                        break;
                    }
                }
            }
        }
    }
    catch(const std::bad_alloc &)
    {
        solve_ok = 0;
    }
    std::vector<DomainSegMaxLoc>().swap(glob_ml);
    std::vector<double>().swap(seg_fresh);
    std::vector<double>().swap(bound);
    std::vector<double>().swap(roundoff);
    std::vector<double>().swap(pref_bytes);
    std::vector<int>().swap(pref_owner);
    std::vector<int>().swap(init_owner);

    int solve_all = 0;
    MPI_Allreduce(&solve_ok, &solve_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    const int has_cand = !cand_map.empty() ? 1 : 0;
    const int has_relabel = !relabel_map.empty() ? 1 : 0;
    if(!solve_all || (!has_cand && !has_relabel)) {return 0;}

    const int *maps[3] = {DomainTask, has_cand ? cand_map.data() : NULL, has_relabel ? relabel_map.data() : NULL};
    unsigned long long gbytes[3] = {0ULL, 0ULL, 0ULL};
    domain_measure_export_bytes_multi(3, maps, gbytes);
    int winner = 0;
    unsigned long long best_bytes = gbytes[0];
    if(has_cand && gbytes[1] < best_bytes) {winner = 1; best_bytes = gbytes[1];}
    if(has_relabel && gbytes[2] < best_bytes) {winner = 2; best_bytes = gbytes[2];}
    if(winner == 1) {return domain_install_verified_candidate(multipledomains, fresh_start, fresh_end, cand_owner, 0);}
    if(winner == 2) {return domain_install_verified_candidate(multipledomains, fresh_start, fresh_end, relabel_owner, 0);}
    return 0;
}

/* Free what a lightweight repartition allocated for its split and assignment, in LIFO order. */
static void domain_light_free_work_arrays(void)
{
    myfree(list_workgas); myfree(list_work); myfree(list_loadgas); myfree(list_load);
    myfree(list_MaxPartGas); myfree(list_MaxPart);
    myfree(list_N_gas); myfree(list_NumPart);
    myfree(toGetGas); myfree(toGet); myfree(toGoGas); myfree(toGo);
    myfree(domainCountGas); myfree(domainCount); myfree(domainWorkGas); myfree(domainWork);
    if(particle_hydro_cost) {myfree(particle_hydro_cost); particle_hydro_cost = NULL;}
    if(particle_total_cost) {myfree(particle_total_cost); particle_total_cost = NULL;}
    g_domain_gpu_light_cost_active = 0;
    domain_records_drop();
}

/* The largest share of any balanced quantity (work, particles, gas work, gas cells, and with DOMAIN_TIMEBINS=1 the work of
   each balanced timebin) held by one top leaf that cost-driven refinement could still split, i.e. one holding more than
   DOMAIN_COST_REFINE_MIN_COUNT particles. No assignment of whole leaves can give any task less than this. Reads the
   per-leaf totals domain_sumCost has reduced across ranks, so every rank gets the same answer. */
static double domain_largest_refinable_leaf_share(void)
{
    double tot_work = 0, tot_count = 0, tot_workgas = 0, tot_countgas = 0;
    for(int l = 0; l < NTopleaves; l++) {tot_work += domainWork[l]; tot_count += domainCount[l]; tot_workgas += domainWorkGas[l]; tot_countgas += domainCountGas[l];}
    double largest = 0;
    for(int l = 0; l < NTopleaves; l++)
    {
        if(domainCount[l] <= DOMAIN_COST_REFINE_MIN_COUNT) {continue;}
        double f;
        f = (tot_work > 0) ? domainWork[l] / tot_work : 0; if(f > largest) {largest = f;}
        f = (tot_count > 0) ? domainCount[l] / tot_count : 0; if(f > largest) {largest = f;}
        f = (tot_workgas > 0) ? domainWorkGas[l] / tot_workgas : 0; if(f > largest) {largest = f;}
        f = (tot_countgas > 0) ? domainCountGas[l] / tot_countgas : 0; if(f > largest) {largest = f;}
#if (DOMAIN_TIMEBINS == 1)
        for(int k = 0; k < NumTimeBinsToBeBalanced; k++)   /* each balanced timebin's per-leaf costs are already normalized to its total */
        {
            if(domainBinGravCost[k * NTopleaves + l] > largest) {largest = domainBinGravCost[k * NTopleaves + l];}
            if(domainBinHydroCost[k * NTopleaves + l] > largest) {largest = domainBinHydroCost[k * NTopleaves + l];}
        }
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
        if(domainWorkSubcycle != NULL && SubcycleWorkTotal > 0.0)
        {
            for(int b = 0; b < g_subcycle_bands_filled; b++)
            {
                const float v = domainWorkSubcycle[(size_t) b * (size_t) NTopleaves + (size_t) l];
                if(v > largest) {largest = v;}
            }
        }
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
        if(domainWorkCooling != NULL && CoolingWorkActive && CoolingWorkTotal > 0.0)
        {
            for(int b = 0; b < g_cooling_bands_filled; b++)
            {
                const float v = domainWorkCooling[(size_t) b * (size_t) NTopleaves + (size_t) l];
                if(v > largest) {largest = v;}
            }
        }
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
        if(domainWorkGravBins != NULL && GravBandsActive && GravBandWorkTotal > 0.0)
        {
            for(int b = 0; b < g_grav_bands_filled; b++)
            {
                const float v = domainWorkGravBins[(size_t) b * (size_t) NTopleaves + (size_t) l];
                if(v > largest) {largest = v;}
            }
        }
#endif
    }
    return largest;
}


/*! This function allocates all the stuff that will be required for the tree-construction/walk later on */
void domain_allocate(void)
{
  size_t bytes, all_bytes = 0;

  /* Sized from the assignment cap, not this rank's storage: the top tree is refined by a computation
   * every rank runs over the same globally-shared counts, and this bound decides where that
   * refinement stops (domain_insertnode and the tree-import/merge paths all test against it).  A
   * rank-dependent bound would let ranks build DIFFERENT top trees, and every particle's destination
   * is read off that tree. Floor against the rank-uniform top-leaf refinement target so high-rank
   * runs do not hit repeated "Can't combine trees due to lack of storage" retries. */
  long long max_top = (long long) (All.TopNodeAllocFactor * All.MaxPartAssignable + 1);
  if(NTask >= 16 && All.MaxPartAssignable > 0)
  {
      double leaves_per_rank = domain_toptree_refinement_scale() * (double) All.DomainSegmentsPerRank;
      const double min_leaves_per_rank = domain_min_toptree_leaves_per_rank();
      if(leaves_per_rank < min_leaves_per_rank) {leaves_per_rank = min_leaves_per_rank;}
      const double target_top_leaves = leaves_per_rank * (double) NTask;
      long long leaf_floor = (long long) ceil(2.5 * (8.0 / 7.0) * target_top_leaves) + 8LL;
      const long long cap_floor = (long long) All.MaxPartAssignable * 2LL;
      if(leaf_floor > cap_floor) {leaf_floor = cap_floor;}
      if(leaf_floor > (long long) INT_MAX) {leaf_floor = (long long) INT_MAX;}
      if(leaf_floor > max_top) {max_top = leaf_floor;}
  }
  if(max_top > (long long) INT_MAX) {max_top = (long long) INT_MAX;}
  MaxTopNodes = (int) max_top;

  DomainStartList = (int *) mymalloc("DomainStartList", bytes = (NTask * All.DomainSegmentsPerRank * sizeof(int)));
  all_bytes += bytes;

  DomainEndList = (int *) mymalloc("DomainEndList", bytes = (NTask * All.DomainSegmentsPerRank * sizeof(int)));
  all_bytes += bytes;

  TopNodes = (struct topnode_data *) mymalloc("TopNodes", bytes = (MaxTopNodes * sizeof(struct topnode_data) + MaxTopNodes * sizeof(int)));
  all_bytes += bytes;

  DomainTask = (int *) (TopNodes + MaxTopNodes);

  PRINT_STATUS(" ..allocated %g MByte for top-level domain structure", all_bytes / (1024.0 * 1024.0));

  domain_allocated_flag = 1;
}

void domain_free(void)
{
  if(domain_allocated_flag)
    {
      myfree(TopNodes);
      myfree(DomainEndList);
      myfree(DomainStartList);
      domain_allocated_flag = 0;
    }
}

static struct topnode_data *save_TopNodes;
static int *save_DomainStartList, *save_DomainEndList;

void domain_free_trick(int segments_per_rank_while_parked)
{
  if(domain_allocated_flag)
    {
      save_TopNodes = TopNodes;
      save_DomainEndList = DomainEndList;
      save_DomainStartList = DomainStartList;
      gpu_peano_walk_mark_all_dirty();
      domain_allocated_flag = 0;
      domain_layout_parked = 1;
      domain_parked_segments_per_rank = All.DomainSegmentsPerRank;
      /* What the nested decomposition builds is sized for the population the caller is about to
       * decompose -- for one group of a group-finding pass, far smaller than the whole run. */
      All.DomainSegmentsPerRank = segments_per_rank_while_parked;
    }
  else
    {endrun(90000013); return;} /* not allocated: soft bad-stop + return (void fn, MPI-free, symmetric invariant); drains at the next domain poll */
}

void domain_allocate_trick(void)
{
  domain_allocated_flag = 1;
  TopNodes = save_TopNodes;
  DomainEndList = save_DomainEndList;
  DomainStartList = save_DomainStartList;
  gpu_peano_walk_mark_all_dirty();
  gpu_domain_topnodes_invalidate();
  /* The count goes back with the arrays it sized; restoring one without the other is what would
   * corrupt them.  Only a count that was really parked: domain_free_trick leaves the saved value
   * alone when it finds nothing allocated, and installing that would zero the live count. */
  if(domain_layout_parked)
    {
      All.DomainSegmentsPerRank = domain_parked_segments_per_rank;
      domain_layout_parked = 0;
    }
}


/* this function determines how particle work-costs are 'weighted' for load-balancing. if you 
    have additional, expensive physics which only apply to a subset of particles, it may be worth 
    up-weighting those particles here, so the code knows to try and spread them around. otherwise, 
    they may end up all bunched onto the same processor */
/* Hydro work weight of one active step of a gas cell: cells with more neighbours cost more, and the
   physics modules whose cost is dominated by dense gas weight it further. An estimate, summed over the
   cell's active steps into CellP[].HydroWorkEstimate.  One definition for host and device: domain_cost_functions.h. */
static double domain_gas_work_weight(int i) {return domain_gas_work_weight_core(i, P, CellP);}

#if defined(GALSF) && !defined(CHIMES)
/* Provisional prior for the feedback work of a star particle, per active step: every star-particle type
   is weighted, young ones (active feedback sources) most. Zero for anything else. Not used with CHIMES,
   where the chemistry dominates the cost. Summed over active steps into P[].ExtraWorkEstimate. */
static double domain_star_age_work_weight(int i)
{
    if(is_galsf_stellar_candidate_type(P[i].Type, All.ComovingIntegrationOn) && (P[i].Mass>0))
    {
        double star_age = evaluate_stellar_age_Gyr(i);
        if(star_age>0.1) {return 3.125;} else {if(star_age>0.035) {return 5.;} else {return 10.;}}
    }
    return 0;
}
#endif

/* Clear one particle's work history: a particle with no parent to inherit from starts here. */
void domain_clear_work_history(int i)
{
    domain_clear_work_history_core(i, P, CellP);
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    if(P[i].Type == 0) {
        CellP[i].LastSubcycleWork = (unsigned char) 0xFF;
#ifdef RT_INFRARED
        CellP[i].KickStiffnessHint = (unsigned char) 0xFF;
#endif
    }
#endif
}

/* Clear or exponentially decay per-particle work history after a production decomposition (or hard-clear
 * at startup when decay <= 0). Calls domain_*_work_history_core directly so persistent CellP[].LastSubcycleWork
 * survives domain decompositions across coarse timebins. */
void domain_reset_work_history(int prefer_host, float decay)
{
    if(!prefer_host && gpu_domain_reset_work_history(NumPart, decay)) {return;}
    if(decay > 0.0f)
    {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for(int i = 0; i < NumPart; i++) {domain_decay_work_history_core(i, P, CellP, decay);}
        return;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for(int i = 0; i < NumPart; i++) {domain_clear_work_history_core(i, P, CellP);}
}

/* One completed active step of particle i, as work for the next domain decomposition: a gas cell's
   hydro work estimate, a star's feedback prior. Called once per active particle per step, when its
   next timestep is assigned. Gravity records its own work when a walk commits. A star formed this step
   is still on the active list here (spawned stars are appended to it, converted cells stay on it), and
   this runs before the next decomposition, so its first call is the one prior weight a new star carries. */
void domain_record_step_work(int i)
{
    if(P[i].Type == 0)
    {
        CellP[i].HydroWorkEstimate += (float) domain_gas_work_weight(i);
        CellP[i].MinHydroWorkBin = min_work_bin(CellP[i].MinHydroWorkBin, (signed char) P[i].TimeBin);
    }
#if defined(GALSF) && !defined(CHIMES)
    else
    {
        const double weight = domain_star_age_work_weight(i);
        if(weight > 0) {P[i].ExtraWorkEstimate += (float) weight; P[i].MinExtraWorkBin = min_work_bin(P[i].MinExtraWorkBin, (signed char) P[i].TimeBin);}
    }
#endif
}

/* Particle i merges into j, which survives and walks once: j keeps the larger history (these predict
   the next interval's work, they are not conserved) and the smaller timebin it was done on. */
void domain_merge_work_history(int i, int j)
{
    if(P[i].GravWork > P[j].GravWork) {P[j].GravWork = P[i].GravWork;}
    P[j].MinGravWorkBin = min_work_bin(P[j].MinGravWorkBin, P[i].MinGravWorkBin);
#if defined(GALSF) && !defined(CHIMES)
    if(P[i].ExtraWorkEstimate > P[j].ExtraWorkEstimate) {P[j].ExtraWorkEstimate = P[i].ExtraWorkEstimate;}
    P[j].MinExtraWorkBin = min_work_bin(P[j].MinExtraWorkBin, P[i].MinExtraWorkBin);
#endif
    if(P[i].Type == 0 && P[j].Type == 0)
    {
        if(CellP[i].HydroWorkEstimate > CellP[j].HydroWorkEstimate) {CellP[j].HydroWorkEstimate = CellP[i].HydroWorkEstimate;}
        CellP[j].MinHydroWorkBin = min_work_bin(CellP[j].MinHydroWorkBin, CellP[i].MinHydroWorkBin);
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
        const unsigned char li = CellP[i].LastSubcycleWork;
        const unsigned char lj = CellP[j].LastSubcycleWork;
        if(li != (unsigned char) 0xFF && (lj == (unsigned char) 0xFF || li > lj)) {CellP[j].LastSubcycleWork = li;}
#ifdef RT_INFRARED
        const unsigned char ki = CellP[i].KickStiffnessHint;
        const unsigned char kj = CellP[j].KickStiffnessHint;
        if(ki != (unsigned char) 0xFF && (kj == (unsigned char) 0xFF || ki > kj)) {CellP[j].KickStiffnessHint = ki;}
#endif
#endif
    }
}

/* Per-particle domain costs from the recorded work history (per-interval under DOMAIN_TIMEBINS=1,
   exponentially decayed across production decompositions otherwise).
   Gravity work of a particle is the interactions its walks evaluated, plus the stellar-feedback prior
   converted to the same units by a provisional factor taken from the history,
   C = sum(w * GravWork) / sum(ExtraWorkEstimate) over stars, w being each star's current age weight.
   C is only roughly the interactions per star step: a step whose walk was skipped adds to the
   denominator and not the numerator, a star whose age weight changed during the interval is weighted
   by its current one, and a star formed during the interval brings its gas cell's walks into the
   numerator but only its own steps into the denominator. The 0.1 floor keeps a particle that never walked
   from costing nothing. Hydro work of a gas cell is its hydro work estimate (plus, in a step-loop decomposition, one step's
   weight if it is active now: domain_prepay_armed).
   particle_total_cost -- the work queue and the cost-driven top-tree refinement -- is the sum of the
   two, each normalized to its global total, the same construction normalized_load uses, so a region
   heavy in either kind of work is refined and spread. particle_hydro_cost -- the gas-work queue -- is
   the hydro work alone. Frequency is in all of these: a particle on a short timestep was active more
   often, so no per-timebin weighting is applied. Also fills NtypeLocal and the two local totals. */
/* The a-priori estimate of a particle's work relative to a bare gravity target, used before any work has been recorded:
   a gas cell's per-step hydro weight, a star particle's age weight, nothing for anything else. */
static double domain_a_priori_cost_multiplier(int i)
{
    const int type = dp_type(i);
    if(type == 0) {return dp_gas_work_weight(i);}
#if defined(GALSF) && !defined(CHIMES)
    /* the age weight is read from the particle (its cosmological age is evaluated on the host only), so only candidates are */
    return is_galsf_stellar_candidate_type(type, All.ComovingIntegrationOn) ? domain_star_age_work_weight(i) : 0;
#else
    return 0;
#endif
}

/* Gather the costing records of the decomposition in progress on the device (g_dprec), or leave the accessors on
   P[]/CellP[] where it declines.  Either way the loops that read them compute the same bits. */
static void domain_records_gather(void)
{
    domain_records_drop();
    if(!gpu_domain_takes(NumPart)) {return;}
    if((size_t) NumPart > g_dprec_cap)
    {
        domain_records_release();
        g_dprec_buf = (struct domain_particle_record *) malloc((size_t) NumPart * sizeof(struct domain_particle_record));
        if(!g_dprec_buf) {return;}
        g_dprec_cap = (size_t) NumPart;
    }
#ifdef SUBFIND
    const int grnr = GrNr;
#else
    const int grnr = -1;
#endif
    if(gpu_domain_particle_records(g_dprec_buf, NumPart, grnr)) {g_dprec = g_dprec_buf;}   /* armed only once complete */
}

static int domain_compute_particle_costs(void)
{
    /* global sums: [0] sum(w * GravWork) over stars, [1] sum(ExtraWorkEstimate), [2] sum(0.1 + GravWork), [3] sum(hydro),
       [4] all recorded work. Per-thread partials are merged in ascending thread ID order
       so float sums remain deterministic for a given thread count. */
    domain_records_gather();
    double sums[5] = {0, 0, 0, 0, 0};
    domain_no_work_recorded = 0;
    const int prepay = domain_prepay_armed && !UseAllParticles;   /* step-loop decompositions only */

    int nth = 1;
#ifdef _OPENMP
    if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, NumPart)) {nth = omp_get_max_threads();}
#endif
    struct CostPartial { double sums[5]; double gc; double hc; int nt[6]; };
    struct CostPartial *partials = (nth > 1) ? (struct CostPartial *) calloc((size_t) nth, sizeof(struct CostPartial)) : NULL;
    if(partials == NULL) {nth = 1;}

    int n_actual = 1;
#ifdef _OPENMP
    #pragma omp parallel num_threads(nth) if(nth > 1)
    {
        const int tid = (nth > 1) ? omp_get_thread_num() : 0;
        #pragma omp single
        {n_actual = (nth > 1) ? omp_get_num_threads() : 1;}
        double s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0;
        #pragma omp for schedule(static)
        for(int i = 0; i < NumPart; i++)
        {
#ifdef SUBFIND
            if(dp_skip(i)) {continue;}
#endif
            s2 += domain_gravity_work(i);
            s4 += (double) dp_grav_work(i);
#if defined(GALSF) && !defined(CHIMES)
            s4 += (double) dp_extra_work(i);
#endif
            if(dp_type(i) == 0) {s4 += (double) dp_hydro_work(i);}
            if(dp_type(i) == 0) {s3 += (double) dp_hydro_work(i);}
            if(prepay && dp_type(i) == 0 && TimeBinActive[dp_timebin(i)]) {s3 += dp_gas_work_weight(i);}
#if defined(GALSF) && !defined(CHIMES)
            if(dp_extra_work(i) > 0) {s0 += domain_star_age_work_weight(i) * (double) dp_grav_work(i); s1 += (double) dp_extra_work(i);}
#endif
        }
        if(nth > 1)
        {
            partials[tid].sums[0] = s0; partials[tid].sums[1] = s1;
            partials[tid].sums[2] = s2; partials[tid].sums[3] = s3; partials[tid].sums[4] = s4;
        }
        else
        {
            sums[0] = s0; sums[1] = s1; sums[2] = s2; sums[3] = s3; sums[4] = s4;
        }
    }
#else
    for(int i = 0; i < NumPart; i++)
    {
#ifdef SUBFIND
        if(dp_skip(i)) {continue;}
#endif
        sums[2] += domain_gravity_work(i);
        sums[4] += (double) dp_grav_work(i);
#if defined(GALSF) && !defined(CHIMES)
        sums[4] += (double) dp_extra_work(i);
#endif
        if(dp_type(i) == 0) {sums[4] += (double) dp_hydro_work(i);}
        if(dp_type(i) == 0) {sums[3] += (double) dp_hydro_work(i);}
        if(prepay && dp_type(i) == 0 && TimeBinActive[dp_timebin(i)]) {sums[3] += dp_gas_work_weight(i);}
#if defined(GALSF) && !defined(CHIMES)
        if(dp_extra_work(i) > 0) {sums[0] += domain_star_age_work_weight(i) * (double) dp_grav_work(i); sums[1] += (double) dp_extra_work(i);}
#endif
    }
#endif
    if(nth > 1)
    {
        for(int tid = 0; tid < n_actual; tid++)
        {
            for(int k = 0; k < 5; k++) {sums[k] += partials[tid].sums[k];}
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, sums, 5, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    if(sums[4] <= 0)
    {
        /* Nothing has been recorded yet: weight each particle by the a-priori estimate of its work, (1 + multiplier) times
           the bare gravity floor, and count active gas cells at that floor for the gas queue. */
        domain_no_work_recorded = 1;
        g_last_fresh_task_share.clear();
        g_last_fresh_task_nq = 0;
        domain_stellar_prior_scale = 0;
        if(ThisTask == 0) {PRINT_STATUS(" ..no work recorded yet: costs from the a-priori estimate");}
        gravcost = gascost = 0;
        if(nth > 1) {memset(partials, 0, (size_t) nth * sizeof(struct CostPartial));}
        n_actual = 1;
#ifdef _OPENMP
        #pragma omp parallel num_threads(nth) if(nth > 1)
        {
            const int tid = (nth > 1) ? omp_get_thread_num() : 0;
            #pragma omp single
            {n_actual = (nth > 1) ? omp_get_num_threads() : 1;}
            double gc = 0, hc = 0;
            int nt[6] = {0, 0, 0, 0, 0, 0};
            #pragma omp for schedule(static)
            for(int i = 0; i < NumPart; i++)
            {
#ifdef SUBFIND
                if(dp_skip(i)) {continue;}
#endif
                nt[dp_type(i)]++;
                const double total = (1 + domain_a_priori_cost_multiplier(i)) * 0.1;
                const double hydro = (dp_type(i) == 0 && (TimeBinActive[dp_timebin(i)] || UseAllParticles)) ? 0.1 : 0;
                particle_total_cost[i] = (float) total;
                particle_hydro_cost[i] = (float) hydro;
                gc += total;
                hc += hydro;
            }
            if(nth > 1)
            {
                partials[tid].gc = gc; partials[tid].hc = hc;
                for(int t = 0; t < 6; t++) {partials[tid].nt[t] = nt[t];}
            }
            else
            {
                gravcost = gc; gascost = hc;
                for(int t = 0; t < 6; t++) {NtypeLocal[t] += nt[t];}
            }
        }
#else
        for(int i = 0; i < NumPart; i++)
        {
#ifdef SUBFIND
            if(dp_skip(i)) {continue;}
#endif
            NtypeLocal[dp_type(i)]++;
            const double total = (1 + domain_a_priori_cost_multiplier(i)) * 0.1;
            const double hydro = (dp_type(i) == 0 && (TimeBinActive[dp_timebin(i)] || UseAllParticles)) ? 0.1 : 0;
            particle_total_cost[i] = (float) total;
            particle_hydro_cost[i] = (float) hydro;
            gravcost += total;
            gascost += hydro;
        }
#endif
        if(nth > 1)
        {
            for(int tid = 0; tid < n_actual; tid++)
            {
                gravcost += partials[tid].gc;
                gascost  += partials[tid].hc;
                for(int t = 0; t < 6; t++) {NtypeLocal[t] += partials[tid].nt[t];}
            }
        }
        free(partials);
        return g_dprec != NULL;
    }
    domain_stellar_prior_scale = (sums[1] > 0) ? sums[0] / sums[1] : 0;
    const double grav_total = sums[2] + domain_stellar_prior_scale * sums[1];
    const double inv_grav_total = (grav_total > 0) ? 1.0 / grav_total : 0, inv_hydro_total = (sums[3] > 0) ? 1.0 / sums[3] : 0;
    gravcost = gascost = 0;
    if(nth > 1) {memset(partials, 0, (size_t) nth * sizeof(struct CostPartial));}
    n_actual = 1;
#ifdef _OPENMP
    #pragma omp parallel num_threads(nth) if(nth > 1)
    {
        const int tid = (nth > 1) ? omp_get_thread_num() : 0;
        #pragma omp single
        {n_actual = (nth > 1) ? omp_get_num_threads() : 1;}
        double gc = 0, hc = 0;
        int nt[6] = {0, 0, 0, 0, 0, 0};
        #pragma omp for schedule(static)
        for(int i = 0; i < NumPart; i++)
        {
#ifdef SUBFIND
            if(dp_skip(i)) {continue;}
#endif
            nt[dp_type(i)]++;
            const double grav = domain_gravity_work(i) + domain_stellar_work(i);
            double hydro = (dp_type(i) == 0) ? (double) dp_hydro_work(i) : 0;
            if(prepay && dp_type(i) == 0 && TimeBinActive[dp_timebin(i)]) {hydro += dp_gas_work_weight(i);}
            const double total = grav * inv_grav_total + hydro * inv_hydro_total;
            particle_total_cost[i] = (float) total;
            particle_hydro_cost[i] = (float) hydro;
            gc += total;
            hc += hydro;
        }
        if(nth > 1)
        {
            partials[tid].gc = gc; partials[tid].hc = hc;
            for(int t = 0; t < 6; t++) {partials[tid].nt[t] = nt[t];}
        }
        else
        {
            gravcost = gc; gascost = hc;
            for(int t = 0; t < 6; t++) {NtypeLocal[t] += nt[t];}
        }
    }
#else
    for(int i = 0; i < NumPart; i++)
    {
#ifdef SUBFIND
        if(dp_skip(i)) {continue;}
#endif
        NtypeLocal[dp_type(i)]++;
        const double grav = domain_gravity_work(i) + domain_stellar_work(i);
        double hydro = (dp_type(i) == 0) ? (double) dp_hydro_work(i) : 0;
        if(prepay && dp_type(i) == 0 && TimeBinActive[dp_timebin(i)]) {hydro += dp_gas_work_weight(i);}
        const double total = grav * inv_grav_total + hydro * inv_hydro_total;
        particle_total_cost[i] = (float) total;
        particle_hydro_cost[i] = (float) hydro;
        gravcost += total;
        gascost += hydro;
    }
#endif
    if(nth > 1)
    {
        for(int tid = 0; tid < n_actual; tid++)
        {
            gravcost += partials[tid].gc;
            gascost  += partials[tid].hc;
            for(int t = 0; t < 6; t++) {NtypeLocal[t] += partials[tid].nt[t];}
        }
    }
    free(partials);
    return g_dprec != NULL;
}


/*! Update the adaptive domain balance weights based on measured imbalance from the
 *  current decomposition. Weights are shifted toward the metric with the worst imbalance,
 *  following the GADGET-4 approach. Uses exponential moving average with smoothing factor alpha. */
void domain_update_adaptive_weights(void)
{
    double alpha = 0.3; /* smoothing factor: 0 = keep old weights, 1 = fully replace */
    double imbal_work = 0, imbal_load = 0, imbal_workgas = 0;
    double sumwork = 0, sumload = 0, sumworkgas = 0;
    double maxwork = 0, maxloadd = 0, maxworkgas = 0;

    for(int i = 0; i < NTask; i++) {
        sumwork += list_work[i];
        sumload += list_load[i];
        sumworkgas += list_workgas[i];
        if(list_work[i] > maxwork) maxwork = list_work[i];
        if(list_load[i] > maxloadd) maxloadd = list_load[i];
        if(list_workgas[i] > maxworkgas) maxworkgas = list_workgas[i];
    }

    /* imbalance = max/avg - 1: 0 = perfect, higher = worse */
    if(sumwork > 0) imbal_work = maxwork / (sumwork / NTask) - 1.0;
    if(sumload > 0) imbal_load = maxloadd / (sumload / NTask) - 1.0;
    if(sumworkgas > 0) imbal_workgas = maxworkgas / (sumworkgas / NTask) - 1.0;

    /* target weights proportional to measured imbalance (shift attention to worst-balanced metric) */
    double eps = 0.05; /* minimum weight floor to prevent any metric from being totally ignored */
    double target_work = DMAX(imbal_work, eps);
    double target_load = DMAX(imbal_load, eps);
    double target_workgas = (sumworkgas > 0) ? DMAX(imbal_workgas, eps) : 0.0;

    double target_total = target_work + target_load + target_workgas;
    target_work /= target_total;
    target_load /= target_total;
    target_workgas /= target_total;

    /* exponential moving average update */
    All.DomainFacWork = (1.0 - alpha) * All.DomainFacWork + alpha * target_work;
    All.DomainFacLoad = (1.0 - alpha) * All.DomainFacLoad + alpha * target_load;
    All.DomainFacWorkGas = (1.0 - alpha) * All.DomainFacWorkGas + alpha * target_workgas;

    /* ensure minimum floor */
    if(All.DomainFacWork < eps) All.DomainFacWork = eps;
    if(All.DomainFacLoad < eps) All.DomainFacLoad = eps;

    if(ThisTask == 0) {
        printf("Domain adaptive weights: work=%.3f  load=%.3f  workgas=%.3f  (imbalance: work=%.3f load=%.3f gas=%.3f)\n",
               All.DomainFacWork, All.DomainFacLoad, All.DomainFacWorkGas, imbal_work, imbal_load, imbal_workgas);
    }
}


/*! This function carries out the actual domain decomposition for all
 *  particle types. It will try to balance the work-load for each domain,
 *  as estimated from the work recorded since the last decomposition (domain_compute_particle_costs).  The decomposition will
 *  respect the maximum allowed memory-imbalance given by the value of
 *  PartAllocFactor.
 */
int domain_decompose(void)
{
    const double domain_prep_t0 = my_second();
    int i, status;
    long long sumtogo, sumload, sumloadgas;
    int maxload, maxloadgas, multipledomains = All.DomainSegmentsPerRank;
    double sumwork, maxwork, sumworkgas, maxworkgas;

    for(i = 0; i < 6; i++) {NtypeLocal[i] = 0;}

    g_domain_phase_diag.prep += timediff(domain_prep_t0, my_second());
    const double domain_cost_t0 = my_second();
    /* compute and cache per-particle costs once, reused in domain_check_for_local_refine and domain_sumCost */
    particle_total_cost = (float *) mymalloc("particle_total_cost", NumPart * sizeof(float));
    particle_hydro_cost = (float *) mymalloc("particle_hydro_cost", NumPart * sizeof(float));
    domain_compute_particle_costs();
    /* because Ntype[] is of type `long long', we cannot do a simple MPI_Allreduce() to sum the total particle numbers */
    sumup_large_ints(6, NtypeLocal, Ntype);

    for(i = 0, totpartcount = 0; i < 6; i++) {totpartcount += Ntype[i];}

    {
        double loc_cg[2] = {gravcost, gascost}, glob_cg[2] = {0.0, 0.0};
        MPI_Allreduce(loc_cg, glob_cg, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        totgravcost = glob_cg[0];
        totgascost  = glob_cg[1];
    }

#if (DOMAIN_TIMEBINS == 1)
    domain_init_timebin_costs(); /* compute per-timebin normalization before tree building / cost accumulation */
#endif
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) || defined(DOMAIN_COOLING_WORK_BALANCED)
    GasWorkRefBin = domain_select_gas_ref_bin();
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    SubcycleWorkRefBin = GasWorkRefBin;
    domain_init_subcycle_work_total();
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
    domain_init_cooling_work_total();
    if(ThisTask == 0)
    {
        if(CoolingWorkActive && NumCoolingBands > 1)
        {
            char cool_cuts_str[64];
            int cpos = 0;
            cool_cuts_str[0] = '\0';
            for(int b = 0; b < NumCoolingBands && cpos < (int) sizeof(cool_cuts_str) - 1; b++)
            {
                cpos += snprintf(cool_cuts_str + cpos, sizeof(cool_cuts_str) - (size_t) cpos, "%s%d", b ? "," : "", CoolingBandMaxBin[b]);
            }
            PRINT_STATUS(" ..domain_full cooling balance: active=1 K=%d cuts=(%s) ref_bin=%d",
                         NumCoolingBands, cool_cuts_str, GasWorkRefBin);
        }
        else
        {
            PRINT_STATUS(" ..domain_full cooling balance: active=%d K=%d ref_bin=%d",
                         CoolingWorkActive, NumCoolingBands, GasWorkRefBin);
        }
    }
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
    GravWorkRefBin = domain_select_all_ref_bin();
    domain_init_grav_band_work_total();
    if(ThisTask == 0 && GravBandsActive && NumGravBands > 1)
    {
        char grav_cuts_str[64];
        int gpos = 0;
        grav_cuts_str[0] = '\0';
        for(int b = 0; b < NumGravBands && gpos < (int) sizeof(grav_cuts_str) - 1; b++)
        {
            gpos += snprintf(grav_cuts_str + gpos, sizeof(grav_cuts_str) - (size_t) gpos, "%s%d", b ? "," : "", GravBandMaxBin[b]);
        }
        PRINT_STATUS(" ..domain_full gravity bands: active=1 K=%d cuts=(%s) ref_bin=%d",
                     NumGravBands, grav_cuts_str, GravWorkRefBin);
    }
#endif
#if (DOMAIN_TIMEBINS == 1) || defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) || defined(DOMAIN_COOLING_WORK_BALANCED) || defined(DOMAIN_GRAV_BANDS_BALANCED)
    /* Align top-tree refinement cost with the composite cost balanced by domain_sumCost(), so fine timebins
       and subcycled transport regions are refined rather than left in large indivisible top leaves. */
    {
#if (DOMAIN_TIMEBINS == 1)
        double grav_norm_sum[TIMEBINS], hydro_norm_sum[TIMEBINS];
        double grav_norm_all = 0.0, hydro_norm_all = 0.0;
        for(int k_ = 0; k_ < NumTimeBinsToBeBalanced; k_++) {
            grav_norm_all  += GravCostNormFactors[k_];
            hydro_norm_all += HydroCostNormFactors[k_];
        }
        for(int b = 0; b < TIMEBINS; b++) {
            double gs = 0.0, hs = 0.0;
            for(int k_ = 0; k_ < NumTimeBinsToBeBalanced; k_++) {
                if(ListOfTimeBinsToBeBalanced[k_] >= b) {
                    gs += GravCostNormFactors[k_];
                    hs += HydroCostNormFactors[k_];
                }
            }
            grav_norm_sum[b]  = gs;
            hydro_norm_sum[b] = hs;
        }
#endif
        double new_gravcost = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+: new_gravcost) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, NumPart))
#endif
        for(int n = 0; n < NumPart; n++)
        {
#ifdef SUBFIND
            if(dp_skip(n)) {continue;}
#endif
            double c = 0.0;
#if (DOMAIN_TIMEBINS == 1)
            const double grav_work_ = domain_gravity_work(n), stellar_work_ = domain_stellar_work(n);
            const int grav_bin_ = domain_work_bin(dp_min_grav_bin(n), dp_timebin(n));
            const double gn = (grav_bin_ >= 0 && grav_bin_ < TIMEBINS) ? grav_norm_sum[grav_bin_] : ((grav_bin_ < 0) ? grav_norm_all : 0.0);
            c += gn * grav_work_;
            if(stellar_work_ > 0.0) {
                const int stellar_bin_ = domain_stellar_work_bin(n);
                const double sn = (stellar_bin_ >= 0 && stellar_bin_ < TIMEBINS) ? grav_norm_sum[stellar_bin_] : ((stellar_bin_ < 0) ? grav_norm_all : 0.0);
                c += sn * stellar_work_;
            }
            if(dp_type(n) == 0) {
                const int hydro_bin_ = domain_work_bin(dp_min_hydro_bin(n), dp_timebin(n));
                const double hn = (hydro_bin_ >= 0 && hydro_bin_ < TIMEBINS) ? hydro_norm_sum[hydro_bin_] : ((hydro_bin_ < 0) ? hydro_norm_all : 0.0);
                c += hn * domain_hydro_bin_work(n);
            }
#else
            c = (double) particle_total_cost[n];
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
            if(SubcycleWorkNormFactor > 0.0) {c += SubcycleWorkNormFactor * domain_subcycle_work(n);}
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
            if(CoolingWorkActive && CoolingWorkNormFactor > 0.0) {c += CoolingWorkNormFactor * domain_cooling_work(n);}
#endif
            particle_total_cost[n] = (float) c;
            new_gravcost += c;
        }
        gravcost = new_gravcost;
        MPI_Allreduce(&gravcost, &totgravcost, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    }
#endif

    g_domain_phase_diag.cost += timediff(domain_cost_t0, my_second());

    /* determine global dimensions of domain grid */
    const double domain_toptree_t0 = my_second();
    domain_findExtent();
    {int toptree_status = domain_determineTopTree();
     if(toptree_status) {
         domain_free_aux_cost_arrays(); myfree(particle_hydro_cost); myfree(particle_total_cost); return toptree_status;}}
    myfree(particle_hydro_cost); myfree(particle_total_cost);
    g_domain_phase_diag.toptree += timediff(domain_toptree_t0, my_second());

    /* find the split of the domain grid; snapshot segment boundaries on the host heap with
     * collective admission (never touches Base arena or hard-exits on memory pressure; releases
     * capacity immediately on rejection or after locality preservation). */
    const int n_segments_full = multipledomains * NTask;
    std::vector<int> fresh_full_start, fresh_full_end;
    auto release_full_snaps = [&]() {
        std::vector<int>().swap(fresh_full_start);
        std::vector<int>().swap(fresh_full_end);
    };
    int full_snap_ok = (g_local_leaf_counts_valid && g_local_leaf_counts && g_local_leaf_counts_n == NTopleaves) ? 1 : 0;
    if(full_snap_ok)
    {
        try
        {
            fresh_full_start.resize((size_t) n_segments_full);
            fresh_full_end.resize((size_t) n_segments_full);
        }
        catch(const std::bad_alloc &)
        {
            full_snap_ok = 0;
            release_full_snaps();
        }
    }
    int full_snap_all = 0;
    MPI_Allreduce(&full_snap_ok, &full_snap_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if(!full_snap_all) {release_full_snaps();}

    const double domain_split_t0 = my_second();
    domain_findSplit_work_balanced(n_segments_full, NTopleaves);
    if(full_snap_all)
    {
        std::copy(DomainStartList, DomainStartList + n_segments_full, fresh_full_start.begin());
        std::copy(DomainEndList, DomainEndList + n_segments_full, fresh_full_end.begin());
    }
    domain_assign_load_or_work_balanced(1, multipledomains);

    status = domain_check_memory_bound(multipledomains);
    if(status == 0 && full_snap_all)
    {
        domain_full_keep_owners(multipledomains, fresh_full_start.data(), fresh_full_end.data());
    }

    if(status != 0)		/* the optimum balanced solution violates memory constraint, let's try something different */
    {
      if(ThisTask == 0) {printf("Note: the domain decomposition is suboptimum because the ceiling for memory-imbalance is reached\n");}

      domain_findSplit_load_balanced(multipledomains * NTask, NTopleaves);
      if(full_snap_all)
      {
          std::copy(DomainStartList, DomainStartList + n_segments_full, fresh_full_start.begin());
          std::copy(DomainEndList, DomainEndList + n_segments_full, fresh_full_end.begin());
      }
      domain_assign_load_or_work_balanced(0,multipledomains);
      status = domain_check_memory_bound(multipledomains);
      if(status == 0 && full_snap_all)
      {
          domain_full_keep_owners(multipledomains, fresh_full_start.data(), fresh_full_end.data());
      }
      release_full_snaps();

      if(status != 0)
      {
          /* The per-rank cap is PartAllocFactor times the average particle count per rank AT THE TIME THE
           * CAP WAS SET -- when the initial conditions were read, or when PartAllocFactor was last changed
           * on a restart.  A run whose particle number grows spends that headroom, so say so with the
           * numbers rather than leaving the user to work out why a limit they never chose was reached. */
          if(ThisTask == 0)
          {
              const double avg_now = (NTask > 0) ? ((double) All.TotNumPart / (double) NTask) : 0.0;
              const double avg_when_capped = (All.PartAllocFactor > 0) ? ((double) All.MaxPartAssignable / All.PartAllocFactor) : 0.0;
              printf("No domain decomposition fits within the per-rank limit on particles.\n");
              printf("  particles now:  %lld total, %.0f per rank on average\n", (long long) All.TotNumPart, avg_now);
              printf("  when cap set:   %.0f per rank on average", avg_when_capped);
              if(avg_when_capped > 0) {printf("  (growth since: %.2fx)", avg_now / avg_when_capped);}
              printf("\n");
              printf("  per-rank cap:   %d = %g x PartAllocFactor %g x that average\n",
                     domain_bound_limit, (double) REDUC_FAC_FOR_MEMORY_IN_DOMAIN, All.PartAllocFactor);
              printf("  best attempt:   %lld per rank, over the cap by %lld\n", domain_bound_needed, domain_bound_needed - domain_bound_limit);
              /* Changing PartAllocFactor on a restart re-derives the cap from the CURRENT particle count,
               * so what is needed is a factor over the CURRENT average -- NOT the old factor scaled by
               * how much the run has grown, which would reserve that much again and exhaust the node.
               * There is also a limit to what a restart will take: the run's capacity ceiling was fixed
               * when it started, and a restart refuses a factor that would put the per-rank slot count
               * above it (restart.cc).  A factor that would be refused is not worth suggesting, so when
               * the ceiling is what binds, say that and point at the one route that does work. */
              if(avg_now > 0)
              {
                  const double factor_needed  = 1.1 * (double) domain_bound_needed / (REDUC_FAC_FOR_MEMORY_IN_DOMAIN * avg_now);
                  const double factor_ceiling = (double) All.MaxPartExpandable / avg_now;
                  if(factor_needed <= factor_ceiling)
                      printf("Restart with PartAllocFactor of about %.2f, or treat the present state as the\n"
                             "initial conditions for a new run.  Changing it re-derives the cap from the current\n"
                             "particle count, so it need only cover the imbalance above -- raising it in\n"
                             "proportion to how much the run has grown would reserve far more memory than that.\n",
                             factor_needed);
                  else
                      printf("A restart cannot fix this: it would need PartAllocFactor of about %.2f, and this run\n"
                             "cannot go above %.2f, its ceiling of %d particle slots per rank having been fixed when\n"
                             "it started.  Treat the present state as the initial conditions for a new run.\n",
                             factor_needed, factor_ceiling, All.MaxPartExpandable);
              }
              fflush(stdout);
          }
          /* All ranks arrive here together, because the bound check tests counts that domain_sumCost has
           * already reduced across all of them, so the stop can be requested and drained on the spot
           * rather than continuing into the exchange with an assignment that does not fit.  Anything
           * rank-local added to that check would break this and hang the poll below. */
          endrun(90000022);
          gizmo_exit_bad_stop_if_requested("domain:memory_bound");
      }
    }
    release_full_snaps();
    if(!UseAllParticles)
    {
        domain_leaf_share_after_full = domain_largest_refinable_leaf_share();
        PRINT_STATUS(" ..largest share of a balanced quantity in one refinable top leaf: %g (fair share %g)", domain_leaf_share_after_full, 1.0 / NTask);
    }

    /* Freed only after the memory-bound retry above, which calls
       domain_assign_load_or_work_balanced() a second time and reads these arrays. Freeing them
       before it leaves that call dereferencing NULL. */
    domain_free_aux_cost_arrays();

    if(ThisTask == 0)
    {
        sumload = maxload = sumloadgas = maxloadgas = 0;
        sumwork = sumworkgas = maxwork = maxworkgas = 0;

        for(i = 0; i < NTask; i++)
        {
            sumload += list_load[i];
            sumloadgas += list_loadgas[i];
            sumwork += list_work[i];
            sumworkgas += list_workgas[i];

            if(list_load[i] > maxload) {maxload = list_load[i];}
            if(list_loadgas[i] > maxloadgas) {maxloadgas = list_loadgas[i];}
            if(list_work[i] > maxwork) {maxwork = list_work[i];}
            if(list_workgas[i] > maxworkgas) {maxworkgas = list_workgas[i];}
        }

        printf("Balance: gravity work-load balance=%g   memory-balance=%g   hydro work-load balance=%g\n",
	     maxwork / (sumwork / NTask), maxload / (((double) sumload) / NTask), maxworkgas / ((sumworkgas + 1.0e-30) / NTask));
    }

    /* update adaptive weights for next decomposition based on current imbalance */
    if(ThisTask == 0) {domain_update_adaptive_weights();}
    MPI_Bcast(&All.DomainFacWork, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(&All.DomainFacLoad, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(&All.DomainFacWorkGas, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    /* flag the particles that need to be exported and accumulate exact export bytes */
#ifdef SUBFIND
    domain_flagged_export_bytes = domain_flag_exports(GrNr);
#else
    domain_flagged_export_bytes = domain_flag_exports(-1);
#endif
    domain_flagged_bytes_valid = 1;
    g_domain_phase_diag.split += timediff(domain_split_t0, my_second());
    g_domain_phase_diag.total_mig_mb += (double) domain_flagged_export_bytes / 1.0e6;

    int iter = 0, ret;
    size_t exchange_limit;
    const size_t exchange_overhead = NTask * (24 * sizeof(int) + 16 * sizeof(MPI_Request));
    const size_t exchange_min_package = sizeof(struct particle_data) + sizeof(struct gas_cell_data) + sizeof(peanokey);

    do
    {
        /* arena-capacity guard (see domain_Decomposition_light): the old size_t
         * `FreeBytes - overhead <= 0` underflowed and never fired. Guard explicitly and
         * request a graceful symmetric stop, drained at the all-rank poll below. */
        if(FreeBytes <= exchange_overhead + exchange_min_package) {
            printf("task=%d: domain exchange arena exhausted (FreeBytes=%g MB)\n", ThisTask, FreeBytes / (1024.0 * 1024.0));
            endrun(90000014);
            exchange_limit = exchange_min_package;   /* avoid size_t underflow; poll below exits before use */
        } else {
            exchange_limit = FreeBytes - exchange_overhead;
        }

        /* determine for each cpu how many particles have to be shifted to other cpus */
        ret = domain_countToGo(exchange_limit);

        for(i = 0, sumtogo = 0; i < NTask; i++) {sumtogo += toGo[i];}

        sumup_longs(1, &sumtogo, &sumtogo);

        PRINT_STATUS(" ..iter=%d exchange of %d%09d particles (ret=%d)", iter, (int) (sumtogo / 1000000000), (int) (sumtogo % 1000000000), ret);

        /* predicted post-exchange occupancy -- guard BEFORE domain_exchange() receives
         * into P[]/CellP[] so an overflow never overruns the arrays (drained at the poll). */
        {
            int n; long long ng_out = 0, ng_in = 0, gas_out = 0, gas_in = 0;
            for(n = 0; n < NTask; n++) {ng_out += toGo[n]; ng_in += toGet[n]; gas_out += toGoGas[n]; gas_in += toGetGas[n];}
            if((long long)NumPart - ng_out + ng_in > All.MaxPart)    {endrun(90000015);}
            if((long long)N_gas   - gas_out + gas_in > All.MaxPartGas) {endrun(90000016);}
        }
        gizmo_exit_bad_stop_if_requested("domain:exchange_capacity");

        DomainExchangePrefetchInfo full_pass_info = {0, 0, 0, 0, 0, 0, 0, 0};
        domain_exchange_with_prefetch(&full_pass_info);
#if defined(SINK_CR_INJECTION_AT_TERMINATION)
        if(!full_pass_info.sink_cr_polled)
        {
            int loc_sc = transport_substep_get_sink_cr_injection_pending(), glob_sc = 0;
            MPI_Allreduce(&loc_sc, &glob_sc, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
            if(glob_sc) {transport_substep_note_sink_cr_injection_pending();}
        }
#endif
        if(!full_pass_info.stop_polled) {gizmo_exit_bad_stop_if_requested("domain:exchange");}

        iter++;
    }
    while(ret > 0);
    const double domain_post_t0 = my_second();
    domain_particle_leaf_invalidate();
    g_local_leaf_counts_valid = 0;
    domain_trim_sumcost_retained(/*allow_leaf_free=*/1);
    g_domain_phase_diag.post_ph += timediff(domain_post_t0, my_second());

    return 0;
}






int domain_check_memory_bound(int multipledomains)
{
  long long max_load = 0, max_gasload = 0;   /* sums of leaf counts for a candidate assignment: checked before any is narrowed */

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, NTask)) reduction(max:max_load,max_gasload)
#endif
  for(int ta = 0; ta < NTask; ta++)
    {
      long long load = 0, gasload = 0;
      double work = 0.0, workgas = 0.0;

      for(int m = 0; m < multipledomains; m++)
      for(int i = DomainStartList[ta * multipledomains + m]; i <= DomainEndList[ta * multipledomains + m]; i++)
	  {
	    load += domainCount[i];
	    gasload += domainCountGas[i];
	    work += domainWork[i];
	    workgas += domainWorkGas[i];
	  }

      /* stored as int; a load past INT_MAX also exceeds DomainMaxPartLocal, so that candidate is rejected below */
      list_load[ta] = (load > INT_MAX) ? INT_MAX : (int) load;
      list_loadgas[ta] = (gasload > INT_MAX) ? INT_MAX : (int) gasload;
      list_work[ta] = work;
      list_workgas[ta] = workgas;
      if(load > max_load) {max_load = load;}
      if(gasload > max_gasload) {max_gasload = gasload;}
    }

#ifdef SUBFIND
  if(GrNr >= 0)
    {
      long long load = max_load;
      long long gasload = max_gasload;

      for(int i = 0; i < NumPart; i++)
	  {
	    if(P[i].GrNr != GrNr)
	    {
	      load++;
	      if(P[i].Type == 0) {gasload++;}
	    }
	  }
      MPI_Allreduce(&load, &max_load, 1, MPI_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
      MPI_Allreduce(&gasload, &max_gasload, 1, MPI_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
    }
#endif

    if(max_load > DomainMaxPartLocal)
    {
      domain_bound_needed = max_load; domain_bound_limit = DomainMaxPartLocal;
      if(ThisTask == 0) {printf("desired memory imbalance=%g  (limit=%d, needed=%lld)\n", (max_load * All.PartAllocFactor) / DomainMaxPartLocal, DomainMaxPartLocal, max_load);}
      return 1;
    }

    if(max_gasload > DomainMaxGasLocal)
    {
      domain_bound_needed = max_gasload; domain_bound_limit = DomainMaxGasLocal;
      if(ThisTask == 0) {printf("desired memory imbalance=%g  (GAS/FLUID) (limit=%d, needed=%lld)\n", (max_gasload * All.PartAllocFactor) / DomainMaxGasLocal, DomainMaxGasLocal, max_gasload);}
      return 1;
    }

  return 0;
}


/* Unordered O(min(shift, n_move)) parallel relocation of surviving non-gas P[] and Key[]
 * from [src_start, src_start + n_move) to [dst_start, dst_start + n_move) in domain_exchange().
 * Non-gas order in [N_gas, NumPart) is not preserved across domain_exchange() (compaction already
 * swaps from NumPart-1 and peano_hilbert_order() re-sorts afterward), so overlapping shifts only
 * need to relocate the `shift` boundary elements across the non-overlapping tail/head. */
static void domain_shift_non_gas_range(int dst_start, int src_start, int n_move,
                                       int &copy_dst, int &copy_src, int &copy_n)
{
  if(n_move <= 0 || dst_start == src_start) {copy_dst = copy_src = copy_n = 0; return;}
  const int right = (dst_start > src_start) ? 1 : 0;
  const int shift = right ? (dst_start - src_start) : (src_start - dst_start);
  if(shift >= n_move)
    {
      copy_dst = dst_start;
      copy_src = src_start;
      copy_n   = n_move;
    }
  else if(right)
    {
      copy_dst = src_start + n_move;
      copy_src = src_start;
      copy_n   = shift;
    }
  else
    {
      copy_dst = dst_start;
      copy_src = src_start + n_move - shift;
      copy_n   = shift;
    }
}

static int domain_shift_non_gas(int dst_start, int src_start, int n_move, bool direct = false)
{
  int copy_dst, copy_src, copy_n;
  domain_shift_non_gas_range(dst_start, src_start, n_move, copy_dst, copy_src, copy_n);
  if(!copy_n) {return 1;}
  const size_t psz = sizeof(struct particle_data), ksz = sizeof(peanokey);
  const int p_on_device = gpu_domain_move_range(copy_dst, copy_src, copy_n, direct);   /* the records move where they live */
  if(direct && (!p_on_device || domain_keys_device_only)) {return p_on_device;}
#ifdef _OPENMP
  if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, copy_n))
    {
      const int nthr = omp_get_max_threads();
      if(nthr > 1)
        {
#pragma omp parallel num_threads(nthr)
          {
            const int nt = omp_get_num_threads(), tid = omp_get_thread_num();
            const int lo = (int)(((long long) copy_n * tid) / nt);
            const int hi = (int)(((long long) copy_n * (tid + 1)) / nt);
            if(hi > lo)
              {
                if(!p_on_device) {memcpy(P + copy_dst + lo, P + copy_src + lo, (size_t)(hi - lo) * psz);}
                memcpy(Key + copy_dst + lo, Key + copy_src + lo, (size_t)(hi - lo) * ksz);
              }
          }
          return p_on_device;
        }
    }
#endif
  if(!p_on_device) {memcpy(P + copy_dst, P + copy_src, (size_t) copy_n * psz);}
  memcpy(Key + copy_dst, Key + copy_src, (size_t) copy_n * ksz);
  return p_on_device;
}

/* Move the particles in slots src[s] to slots dst[s] (with their gas cells if with_cells), the two sets disjoint:
 * the records on the device where it takes the move, the keys on the host where they live. */
static int domain_move_particle_slots(const std::vector<int> &dst, const std::vector<int> &src, int with_cells)
{
  const int n_moves = (int) dst.size();
  if(n_moves <= 0) {return 1;}
  const int on_device = gpu_domain_move_records(dst.data(), src.data(), n_moves, with_cells);
  if(on_device < 0) {return 0;}  /* post-launch failure already requested controlled stop; do not replay overwritten slots on host */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_moves))
#endif
  for(int s = 0; s < n_moves; s++)
    {
      const int d = dst[s], sr = src[s];
      if(!on_device) {P[d] = P[sr]; if(with_cells) {CellP[d] = CellP[sr];}}
      Key[d] = Key[sr];
    }
  return on_device;
}

#ifndef CHIMES
/* Classify and stage in the exact host packing order. A decline leaves the records untouched. */
static int domain_exchange_pack_on_device(long count_togo, long count_togo_gas, long *count, long *count_gas, int *dst_rank,
                                          peanokey *keyBuf, struct particle_data *partBuf, struct gas_cell_data *gasBuf,
                                          std::vector<unsigned long long> &reuse_order)
{
  if(count_togo <= 0 || !gpu_domain_takes(NumPart) || !domain_dest_to_device(/*reuse=*/1)) {return 0;}
  std::vector<unsigned long long> order;
  /* A declined direct exchange already built (scan, sort, copy) the export order on the device. */
  if(reuse_order.size() == (size_t) count_togo &&
     gpu_domain_pack_exports_reusing_order(NumPart, count_togo, count_togo_gas, partBuf, gasBuf))
    {
      order.swap(reuse_order);
      ++g_domain_phase_diag.fb_reuse;
    }
  else
    {
      try {order.resize((size_t) count_togo);} catch(const std::bad_alloc &) {return 0;}
      if(!gpu_domain_pack_exports(NumPart, NTask, toGo, toGoGas, count_togo, count_togo_gas,
                                  order.data(), partBuf, gasBuf)) {return 0;}
    }
  for(int r = 0; r < NTask; r++) {count_gas[r] = toGoGas[r]; count[r] = toGo[r] - toGoGas[r];}
  /* order[] holds distinct local slot indices k, so each j writes unique keyBuf[j] and dst_rank[k]. */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, count_togo))
#endif
  for(long j = 0; j < count_togo; j++)
    {
      const unsigned long long b = order[(size_t) j] >> 32;
      const int k = (int) (order[(size_t) j] & 0xFFFFFFFFull);
      const int r = (b < (unsigned long long) NTask) ? (int) b : (int) (b - (unsigned long long) NTask);
      dst_rank[k] = r;
      keyBuf[j] = Key[k];
    }
  return 1;
}

#endif

#if !defined(CHIMES) && !defined(GALSF_RESOLVEDISM_RECORDS)
struct DomainMigrationCursor {
  int first, left;
};

struct DomainMigrationCredit {
  int count[2];
};

struct DomainMigrationPeer {
  int rank;
  DomainMigrationCursor row[2];
  DomainMigrationCredit credit = {};
  bool ready = false;
};

static constexpr int domain_migration_alignment = std::max({alignof(particle_data), alignof(gas_cell_data), alignof(peanokey)});
static constexpr size_t domain_migration_metadata_limit = 8ULL << 20;
static constexpr int domain_migration_control_tag = TAG_DOMAIN_MIGRATION_CREDIT;

static size_t domain_migration_align(size_t bytes)
{
  return (bytes + domain_migration_alignment - 1) & ~(size_t)(domain_migration_alignment - 1);
}

static constexpr size_t domain_migration_row_bytes(int kind)
{
  return sizeof(particle_data) + (kind == 0 ? sizeof(gas_cell_data) : 0) + sizeof(peanokey);
}

static size_t domain_migration_bytes(int kind, int count)
{
  return domain_migration_align(domain_migration_align((size_t) count * sizeof(particle_data))
                                  + (size_t) count * (domain_migration_row_bytes(kind) - sizeof(particle_data)));
}

static int domain_migration_count(int kind, int left, int cap)
{
  int count = std::min(left, (int) ((size_t) cap / domain_migration_row_bytes(kind)));
  while(domain_migration_bytes(kind, count) > (size_t) cap) {--count;}
  return count;
}

static DomainMigrationSlice domain_migration_slice(const DomainMigrationPeer &peer, int kind, int count, int offset)
{
  const int gas_offset = (int) domain_migration_align((size_t) count * sizeof(particle_data));
  const int key_offset = gas_offset + (kind == 0 ? count * sizeof(gas_cell_data) : 0);
  return {peer.rank, peer.rank + kind * NTask, peer.row[kind].first, count, offset, gas_offset,
          key_offset, (int) domain_migration_bytes(kind, count)};
}

static int domain_migration_credit_bytes(const DomainMigrationCredit &credit)
{
  return (int)(domain_migration_bytes(0, credit.count[0]) + domain_migration_bytes(1, credit.count[1]));
}

/* Reserve one row per live stream, then apportion the window by remaining wire bytes.
 * Each peer has two independently capped messages. The admission bound covers all floors. */
template <typename Limit>
static void domain_migration_fill_window(DomainMigrationCredit *credits, size_t peers, int cap, int window_bytes, Limit limit)
{
  long long remaining = 0;
  int budget = window_bytes;
  for(size_t p = 0; p < peers; ++p)
    for(int kind = 0; kind < 2; ++kind)
      {
        const int want = domain_migration_count(kind, limit(p, kind), cap);
        const int floor = (want != 0);
        const int bytes = (int) domain_migration_bytes(kind, floor);
        credits[p].count[kind] = floor;
        budget -= bytes;
        remaining += domain_migration_bytes(kind, want) - bytes;
      }
  auto fill = [&](size_t p, int kind, int want, int allowance) {
    int &count = credits[p].count[kind];
    const int old = (int) domain_migration_bytes(kind, count);
    count = domain_migration_count(kind, want, old + allowance);
    budget -= (int) domain_migration_bytes(kind, count) - old;
  };
  for(size_t p = 0; p < peers && remaining; ++p)
    for(int kind = 0; kind < 2 && remaining; ++kind)
      {
        const int want = domain_migration_count(kind, limit(p, kind), cap);
        const int extra = (int) domain_migration_bytes(kind, want) - (int) domain_migration_bytes(kind, credits[p].count[kind]);
        fill(p, kind, want, remaining <= budget ? extra : (int)(budget * (long long) extra / remaining));
        remaining -= extra;
      }
  for(size_t p = 0; p < peers && budget >= (int) domain_migration_row_bytes(1); ++p)
    for(int kind = 0; kind < 2; ++kind)
      {fill(p, kind, domain_migration_count(kind, limit(p, kind), cap), budget);}
}

/* Grant whole capped requests in increasing byte order so small peers drain
 * in the same slab. Fill the tail with partial requests from the remaining peers. */
struct DomainMigrationRank {
  int bytes, peer;
};

static void domain_migration_grant_window(DomainMigrationCredit *credits, std::vector<DomainMigrationRank> &rank,
                                          const std::vector<DomainMigrationPeer> &peers, int cap, int window_bytes)
{
  rank.clear();
  for(size_t p = 0; p < peers.size(); ++p)
    {
      const DomainMigrationCredit want{{domain_migration_count(0, peers[p].row[0].left, cap),
                                        domain_migration_count(1, peers[p].row[1].left, cap)}};
      credits[p] = want;
      const int bytes = domain_migration_credit_bytes(want);
      if(bytes) {rank.push_back({bytes, (int) p});}
    }
  std::sort(rank.begin(), rank.end(), [](const DomainMigrationRank &a, const DomainMigrationRank &b) {
    return a.bytes != b.bytes ? a.bytes < b.bytes : a.peer < b.peer;
  });
  int budget = window_bytes;
  for(const auto &entry : rank)
    {
      if(entry.bytes <= budget) {budget -= entry.bytes; continue;}
      auto &credit = credits[entry.peer];
      for(int kind = 0; kind < 2; ++kind)
        {
          credit.count[kind] = domain_migration_count(kind, credit.count[kind], budget);
          budget -= (int) domain_migration_bytes(kind, credit.count[kind]);
        }
    }
}

static int domain_migration_append(std::vector<DomainMigrationSlice> &slices, const DomainMigrationPeer &peer,
                                   const DomainMigrationCredit &credit, int offset)
{
  for(int kind = 0; kind < 2; ++kind)
    if(credit.count[kind])
      {
        slices.push_back(domain_migration_slice(peer, kind, credit.count[kind], offset));
        offset += slices.back().bytes;
      }
  return offset;
}

static void domain_migration_advance(DomainMigrationPeer &peer, const DomainMigrationCredit &credit, int &left)
{
  for(int kind = 0; kind < 2; ++kind)
    {
      peer.row[kind].first += credit.count[kind];
      peer.row[kind].left -= credit.count[kind];
      left -= credit.count[kind];
    }
}

static void domain_migration_mpi_check(int rc)
{
  if(rc != MPI_SUCCESS) {gizmo_fatal_fast_exit(rc, "domain migration MPI transport failed");}
}

static int domain_migration_tag(const DomainMigrationSlice &s)
{
  return s.stream < NTask ? TAG_PDATA_GAS : TAG_PDATA;
}

struct DomainMigrationMoves {
  std::vector<int> dst, src;
  void add(int d, int s) {dst.push_back(d); src.push_back(s);}
  void clear() {dst.clear(); src.clear();}
  int size() const {return (int) dst.size();}
};

/* The fallback fills ascending holes from descending surviving tail slots.
 * Walking the sorted export slots avoids scanning the surviving prefix on the host. */
static void domain_migration_compaction(const unsigned long long *slots, int n, int end, int retained_end,
                                        DomainMigrationMoves &moves)
{
  int tail = n - 1;
  for(int j = 0; j < n; ++j)
    {
      const int hole = (int) (slots[j] & 0xffffffffULL);
      if(hole >= retained_end) {break;}
      --end;
      while(tail >= 0 && (int) (slots[tail] & 0xffffffffULL) == end) {--tail; --end;}
      moves.add(hole, end);
    }
}

/* Why a direct exchange declined (largest code wins the collective vote). */
enum DomainDirectReason {DD_OK = 0, DD_FB_ORD, DD_FB_WIN, DD_FB_PARK, DD_FB_R0, DD_FAIL_PREV};

/* Round zero preserves the old offer/accept parking opportunity, using only the
 * edges of the count graph. These buffers are reserved in count admission so a
 * later preparation failure can still complete both handshakes before voting. */
static std::vector<DomainMigrationCredit> g_domain_setup_offer, g_domain_setup_reply;
static std::vector<MPI_Request> g_domain_setup_requests;

static void domain_migration_setup_p2p(const DomainMigrationCredit *send, DomainMigrationCredit *recv,
                                        const int *send_count, const int *recv_count)
{
  int requests = 0;
  for(int p = 0; p < NTask; ++p)
    if(recv_count[p])
      {domain_migration_mpi_check(MPI_Irecv(recv[p].count, 2, MPI_INT, p, domain_migration_control_tag,
                                            MPI_COMM_WORLD, &g_domain_setup_requests[requests++]));}
  for(int p = 0; p < NTask; ++p)
    if(send_count[p])
      {domain_migration_mpi_check(MPI_Isend(send[p].count, 2, MPI_INT, p, domain_migration_control_tag,
                                            MPI_COMM_WORLD, &g_domain_setup_requests[requests++]));}
  if(requests) {domain_migration_mpi_check(MPI_Waitall(requests, g_domain_setup_requests.data(), MPI_STATUSES_IGNORE));}
}

/* Small transfers retain a single synchronous launch and fence. For larger
 * transfers service posted MPI requests on the calling (MPI) thread. */
static constexpr int domain_migration_overlap_bytes = 1 << 20;
template<class Progress>
static bool domain_migration_finish_gpu(Progress progress)
{
  for(;;)
    {
      const int status = gpu_domain_exchange_query(false);
      if(status) {return status > 0;}
      if(!progress()) {return gpu_domain_exchange_query(true) > 0;}
    }
}

struct DomainMigrationBatch {
  std::vector<DomainMigrationSlice> slices;
  std::vector<DomainMigrationCredit> credits;
  std::vector<int> pin_off;
  std::vector<DomainMigrationPinRun> pin_runs;
  unsigned char *pin_buf = nullptr;
  int pending = 0, receiving = 0;
};

static size_t domain_plan_hybrid_slices(const std::vector<DomainMigrationSlice> &slices,
                                        int slab, bool is_send,
                                        std::vector<int> &pin_off,
                                        std::vector<DomainMigrationPinRun> &runs,
                                        unsigned char **pin_buf_out)
{
  pin_off.clear();
  runs.clear();
  if(pin_buf_out) {*pin_buf_out = nullptr;}
  if(slices.empty() || !gizmo_use_intranode_xpmem_pin()) {return 0;}
  bool any_same = false;
  for(const auto &s : slices) {
    if(s.bytes > 0 && gizmo_peer_is_same_node(s.peer)) {any_same = true; break;}
  }
  if(!any_same) {return 0;}
  unsigned char *ps = nullptr, *pr = nullptr;
  size_t cap = 0;
  if(!gpu_domain_migration_pin_slab(slab, &ps, &pr, &cap) || cap == 0) {return 0;}
  unsigned char *pbuf = is_send ? ps : pr;
  if(!pbuf) {return 0;}
  try {
    pin_off.assign(slices.size(), -1);
    size_t cur = 0;
    for(size_t i = 0; i < slices.size(); ++i)
      {
        const auto &s = slices[i];
        if(s.bytes <= 0 || !gizmo_peer_is_same_node(s.peer)) {continue;}
        if(cur + (size_t) s.bytes > cap) {continue;}
        pin_off[i] = (int) cur;
        const size_t dev_off = (size_t) s.offset;
        const size_t n = (size_t) s.bytes;
        if(!runs.empty() && runs.back().dev_off + runs.back().bytes == dev_off
           && runs.back().pin_off + runs.back().bytes == cur)
          {
            runs.back().bytes += n;
          }
        else
          {
            runs.push_back({dev_off, cur, n});
          }
        cur += n;
      }
    if(cur > 0 && pin_buf_out) {*pin_buf_out = pbuf;}
    return cur;
  } catch(...) {
    pin_off.clear();
    runs.clear();
    if(pin_buf_out) {*pin_buf_out = nullptr;}
    return 0;
  }
}

/* Send and receive slabs rotate independently. Each receive slab owns its credits,
 * the matching receives and their descriptors until both MPI and decode finish.
 * The sender needs only one inbox per peer: MPI orders credits from that peer,
 * and the next receive is posted as soon as the current grant is consumed.
 * Request slots: one credit inbox per sender peer, then per send slab two payload
 * messages per peer, then per receive slab two payloads and one credit per peer. */
static constexpr int domain_migration_slabs = GIZMO_DOMAIN_WINDOW_SLABS;
static constexpr int domain_migration_request_slots(int out_peers, int in_peers)
{
  return (1 + 2 * domain_migration_slabs) * out_peers + 3 * domain_migration_slabs * in_peers;
}

class DomainMigrationTransport {
  DomainMigrationBatch send[domain_migration_slabs], recv[domain_migration_slabs];
  std::vector<MPI_Request> requests;
  std::vector<MPI_Status> statuses;
  std::vector<int> completed, expected;
  std::vector<DomainMigrationRank> grant_rank;
  int out_peers = 0, in_peers = 0, pending = 0;
  int pending_credits = 0;
  size_t next_peer = 0;
  char failed_payload = 0;

  int send_base(int slab) const {return out_peers + slab * 2 * out_peers;}
  int recv_base(int slab) const {return send_base(domain_migration_slabs) + slab * 3 * in_peers;}

  void post_credit_receive(DomainMigrationPeer &peer, int request)
  {
    if(!peer.row[0].left && !peer.row[1].left) {return;}
    domain_migration_mpi_check(MPI_Irecv(peer.credit.count, 2, MPI_INT, peer.rank, domain_migration_control_tag,
                                         MPI_COMM_WORLD, &requests[request]));
    ++pending;
    ++pending_credits;
  }

  void progress(std::vector<DomainMigrationPeer> &outgoing, int cap, int window_bytes, bool &failed, bool block,
                bool credit_starved = false)
  {
    int count = 0;
    if(block)
      {
        const double t0 = my_second();
        domain_migration_mpi_check(MPI_Waitsome((int) requests.size(), requests.data(), &count,
                                                completed.data(), statuses.data()));
        const double elapsed = timediff(t0, my_second());
        g_domain_phase_diag.exch_mpi_wait += elapsed;
        if(credit_starved) {g_domain_phase_diag.credit_wait += elapsed;}
      }
    else
      {
        domain_migration_mpi_check(MPI_Testsome((int) requests.size(), requests.data(), &count,
                                                completed.data(), statuses.data()));
      }
    if(count == MPI_UNDEFINED) {gizmo_fatal_fast_exit(90032007, "domain migration lost pending requests");}
    pending -= count;
    for(int i = 0; i < count; ++i)
      {
        const int request = completed[i];
        if(request < out_peers)
          {
            --pending_credits;
            auto &peer = outgoing[request];
            if((peer.credit.count[0] <= 0 && peer.credit.count[1] <= 0) ||
               peer.credit.count[0] < 0 || peer.credit.count[0] > peer.row[0].left ||
               peer.credit.count[1] < 0 || peer.credit.count[1] > peer.row[1].left ||
               domain_migration_bytes(0, peer.credit.count[0]) > (size_t) cap ||
               domain_migration_bytes(1, peer.credit.count[1]) > (size_t) cap ||
               (size_t) domain_migration_bytes(0, peer.credit.count[0]) +
               domain_migration_bytes(1, peer.credit.count[1]) > (size_t) window_bytes)
              {gizmo_fatal_fast_exit(90032007, "domain migration received an invalid credit");}
            peer.ready = true;
          }
        else if(request < recv_base(0)) {--send[(request - out_peers) / (2 * out_peers)].pending;}
        else
          {
            auto &batch = recv[(request - recv_base(0)) / (3 * in_peers)];
            --batch.pending;
            if(expected[request])
              {
                --batch.receiving;
                int length = 0;
                domain_migration_mpi_check(MPI_Get_count(&statuses[i], MPI_BYTE, &length));
                if(length != expected[request]) {failed = true;}
              }
          }
      }
  }

  void post_recv_slab(int w, std::vector<DomainMigrationPeer> &incoming, int &recv_left,
                      int cap, int window_bytes, const GizmoDomainMpiWindows &windows,
                      unsigned long long &recv_batches)
  {
    auto &batch = recv[w];
    domain_migration_grant_window(batch.credits.data(), grant_rank, incoming, cap, window_bytes);
    int offset = 0;
    for(int p = 0; p < in_peers; ++p)
      {
        offset = domain_migration_append(batch.slices, incoming[p], batch.credits[p], offset);
        domain_migration_advance(incoming[p], batch.credits[p], recv_left);
      }
    (void) domain_plan_hybrid_slices(batch.slices, w, false, batch.pin_off, batch.pin_runs, &batch.pin_buf);
    const double t0 = my_second();
    const int base = recv_base(w);
    int request = base;
    for(size_t si = 0; si < batch.slices.size(); ++si)
      {
        const auto &s = batch.slices[si];
        expected[request] = s.bytes;
        unsigned char *dst = (batch.pin_buf && batch.pin_off[si] >= 0)
            ? (batch.pin_buf + batch.pin_off[si])
            : (windows.recv[w] + s.offset);
        domain_migration_mpi_check(MPI_Irecv(dst, s.bytes, MPI_BYTE, s.peer,
                                             domain_migration_tag(s), MPI_COMM_WORLD, &requests[request++]));
      }
    for(int p = 0; p < in_peers; ++p)
      if(domain_migration_credit_bytes(batch.credits[p]))
        {
          expected[request] = 0;
          domain_migration_mpi_check(MPI_Isend(batch.credits[p].count, 2, MPI_INT, incoming[p].rank,
                                               domain_migration_control_tag, MPI_COMM_WORLD, &requests[request++]));
        }
    batch.receiving = (int) batch.slices.size();
    batch.pending = request - base;
    pending += batch.pending;
    ++recv_batches;
    g_domain_phase_diag.exch_mpi_post += timediff(t0, my_second());
  }

  unsigned long long primed_recv_batches = 0;

public:
  void reserve(size_t no, size_t ni)
  {
    out_peers = (int) no;
    in_peers = (int) ni;
    primed_recv_batches = 0;
    const size_t slots = domain_migration_request_slots((int) no, (int) ni);
    requests.resize(slots, MPI_REQUEST_NULL);
    statuses.resize(slots);
    completed.resize(slots);
    expected.resize(slots);
    grant_rank.reserve(ni);
    for(int w = 0; w < domain_migration_slabs; ++w)
      {
        send[w].slices.reserve(2 * no);
        send[w].pin_off.reserve(2 * no);
        send[w].pin_runs.reserve(2 * no);
        recv[w].slices.reserve(2 * ni);
        recv[w].pin_off.reserve(2 * ni);
        recv[w].pin_runs.reserve(2 * ni);
        recv[w].credits.resize(ni);
      }
  }

  /* Prime Slab-1 credit receives + Slab-1 grant/Irecv/credit-Isend immediately after
   * Round-0 payload Irecvs are posted (per-peer MPI FIFO keeps Round-0 and Slab-1 tags
   * strictly ordered, while hiding the Slab-1 credit RTT behind Round-0 encode/compact/decode). */
  void prime_slab1(std::vector<DomainMigrationPeer> &outgoing, std::vector<DomainMigrationPeer> &incoming,
                   int &recv_left, int cap, int window_bytes, const GizmoDomainMpiWindows &windows)
  {
    for(int p = 0; p < out_peers; ++p) {post_credit_receive(outgoing[p], p);}
    if(recv_left > 0 && domain_migration_slabs >= 2)
      {
        post_recv_slab(1, incoming, recv_left, cap, window_bytes, windows, primed_recv_batches);
      }
  }

  void run(std::vector<DomainMigrationPeer> &outgoing, std::vector<DomainMigrationPeer> &incoming,
           int send_left, int recv_left, int cap, int window_bytes, const GizmoDomainMpiWindows &windows, bool remapped,
           bool &failed, unsigned long long &rounds, unsigned long long &bytes, double &non_mpi_time,
           bool slab1_primed = false)
  {
    if(!slab1_primed)
      {
        for(int p = 0; p < out_peers; ++p) {post_credit_receive(outgoing[p], p);}
      }
    bool polled_completions = false;
    auto poll = [&]() {
      if(!pending) {return false;}
      const int before = pending;
      progress(outgoing, cap, window_bytes, failed, false);
      polled_completions |= pending != before;
      return pending != 0;
    };
    unsigned long long send_batches = 0, recv_batches = slab1_primed ? primed_recv_batches : 0;
    int sw = 1;
    int rw = (slab1_primed && primed_recv_batches > 0) ? (2 % domain_migration_slabs) : 1;  /* round zero used slab 0 */
    auto decoding = [&]() {
      for(const auto &b : recv) {if(!b.slices.empty()) {return true;}}
      return false;
    };
    while(send_left || recv_left || pending || decoding())
      {
        polled_completions = false;
        /* Payload completion permits decode. Slab reuse also waits for its
         * credit sends, whose buffers still belong to MPI. While other requests
         * are posted, poll the kernel and MPI together instead of fencing. */
        for(int w = 0; w < domain_migration_slabs; ++w)
          if(!recv[w].receiving && !recv[w].slices.empty())
            {
              const double t0 = my_second();
              if(!failed)
                {
                  try {
                    const auto &s = recv[w].slices;
                    const bool async = pending != 0;
                    const bool need_pin_h2d = !recv[w].pin_runs.empty() && recv[w].pin_buf != nullptr;
                    if(!gpu_domain_exchange_prepare(nullptr, 0, s.data(), (int) s.size()) ||
                       (need_pin_h2d && !gpu_domain_migration_copy_runs_async(recv[w].pin_buf, windows.recv[w],
                                                                              recv[w].pin_runs.data(),
                                                                              (int) recv[w].pin_runs.size(), 0)) ||
                       !gpu_domain_exchange_decode(windows.recv[w], async) ||
                       (async && !domain_migration_finish_gpu(poll))) {failed = true;}
                  } catch(...) {(void) gpu_domain_exchange_query(true); failed = true;}
                }
              const double elapsed = timediff(t0, my_second());
              non_mpi_time += elapsed;
              g_domain_phase_diag.exch_post += elapsed;
              g_domain_phase_diag.gpu_decode += elapsed;
              recv[w].slices.clear();
              recv[w].pin_off.clear();
              recv[w].pin_runs.clear();
              recv[w].pin_buf = nullptr;
            }

        for(int n = 0, first = rw; n < domain_migration_slabs && recv_left; ++n)
          {
            const int w = (first + n) % domain_migration_slabs;
            auto &batch = recv[w];
            if(batch.pending || !batch.slices.empty()) {continue;}
            post_recv_slab(w, incoming, recv_left, cap, window_bytes, windows, recv_batches);
            rw = (w + 1) % domain_migration_slabs;
          }

        for(int n = 0, first = sw; n < domain_migration_slabs && send_left; ++n)
          {
            const int w = (first + n) % domain_migration_slabs;
            auto &batch = send[w];
            if(batch.pending) {continue;}
            batch.slices.clear();
            batch.pin_off.clear();
            batch.pin_runs.clear();
            batch.pin_buf = nullptr;
            int offset = 0, last = -1, deferred = -1;
            for(int visited = 0; visited < out_peers; ++visited)
              {
                const int p = (int)((next_peer + visited) % out_peers);
                auto &peer = outgoing[p];
                if(!peer.ready) {continue;}
                if(domain_migration_credit_bytes(peer.credit) > window_bytes - offset)
                  {
                    if(deferred < 0) {deferred = p;}
                    continue;
                  }
                offset = domain_migration_append(batch.slices, peer, peer.credit, offset);
                domain_migration_advance(peer, peer.credit, send_left);
                peer.ready = false;
                last = p;
                post_credit_receive(peer, p);
              }
            if(batch.slices.empty()) {break;}
            next_peer = deferred >= 0 ? deferred : (last + 1) % out_peers;
            const size_t xpmem_s = !failed
                ? domain_plan_hybrid_slices(batch.slices, w, true, batch.pin_off, batch.pin_runs, &batch.pin_buf) : 0;
            const double pack_t0 = my_second();
            if(!failed)
              {
                try {
                  const bool async = pending != 0;
                  const bool need_pin_d2h = (xpmem_s > 0 && batch.pin_buf != nullptr && !batch.pin_runs.empty());
                  const bool encode_async = async || need_pin_d2h;
                  if(!gpu_domain_exchange_prepare(batch.slices.data(), (int) batch.slices.size(), nullptr, 0) ||
                     !gpu_domain_exchange_encode(windows.send[w], remapped, encode_async) ||
                     (need_pin_d2h && !gpu_domain_migration_copy_runs_async(batch.pin_buf, windows.send[w],
                                                                            batch.pin_runs.data(),
                                                                            (int) batch.pin_runs.size(), 1)) ||
                     (async ? !domain_migration_finish_gpu(poll)
                            : (need_pin_d2h && gpu_domain_exchange_query(true) != 1))) {failed = true;}
                } catch(...) {(void) gpu_domain_exchange_query(true); failed = true;}
              }
            const double pack = timediff(pack_t0, my_second());
            non_mpi_time += pack;
            g_domain_phase_diag.exch_pack += pack;
            g_domain_phase_diag.gpu_encode += pack;
            const double post_t0 = my_second();
            int request = send_base(w);
            for(size_t si = 0; si < batch.slices.size(); ++si)
              {
                const auto &s = batch.slices[si];
                /* Keep every advertised receive matched even after a local device failure. */
                const void *payload = failed
                    ? (const void *) &failed_payload
                    : ((batch.pin_buf && si < batch.pin_off.size() && batch.pin_off[si] >= 0)
                       ? (const void *) (batch.pin_buf + batch.pin_off[si])
                       : (const void *) (windows.send[w] + s.offset));
                domain_migration_mpi_check(MPI_Isend(payload, failed ? 0 : s.bytes, MPI_BYTE, s.peer,
                                                     domain_migration_tag(s), MPI_COMM_WORLD, &requests[request++]));
              }
            if(!failed && xpmem_s > 0) {g_domain_phase_diag.xpmem_bytes += xpmem_s;}
            batch.pending = (int) batch.slices.size();
            pending += batch.pending;
            g_domain_phase_diag.exch_mpi_post += timediff(post_t0, my_second());
            ++send_batches;
            sw = (w + 1) % domain_migration_slabs;
            bytes += offset;
          }

        /* Testsome during GPU work may have made a slab or credit ready. Service
         * it before blocking, even when no posted request remains. */
        if(polled_completions) {continue;}
        if(pending)
          {
            bool slab_free = false;
            for(const auto &b : send) {slab_free |= !b.pending;}
            const bool credit_starved = send_left && pending_credits && slab_free;
            progress(outgoing, cap, window_bytes, failed, true, credit_starved);
          }
        else if(send_left || recv_left) {gizmo_fatal_fast_exit(90032007, "domain migration stalled without pending requests");}
      }
    rounds += std::max(send_batches, recv_batches);
  }
};

/* The count reduction also votes on admission and whether all messages fit in one slab. */
struct DomainDirectVote {int valid, traffic, ineligible, cap, max_volume, max_message;};
static DomainDirectVote g_domain_direct_vote = {};

static DomainDirectVote domain_direct_voted(const int *v)
{
  return {1, v[0], v[1], -v[2], v[3], v[4]};
}

static void domain_direct_vote_local(int *v)
{
  const int cap = (int) std::min(comm_chunk_bytes(), (size_t) GIZMO_DOMAIN_MIGRATION_WINDOW_BYTES);
  v[2] = -cap;
  if(!gizmo_mpi_gpu_direct_enabled() || NTask <= 1)
    {
      for(int p = 0; p < NTask && !v[0]; ++p) {v[0] = (toGo[p] || toGet[p]);}
      return;
    }
  long long nsend = 0, nsend_gas = 0, nrecv = 0, nrecv_gas = 0;
  size_t sent_bytes = 0, recv_bytes = 0, max_message = 0;
  for(int p = 0; p < NTask; ++p)
    {
      nsend += toGo[p]; nsend_gas += toGoGas[p]; nrecv += toGet[p]; nrecv_gas += toGetGas[p];
      const size_t sg = domain_migration_bytes(0, toGoGas[p]), so = domain_migration_bytes(1, toGo[p] - toGoGas[p]);
      const size_t rg = domain_migration_bytes(0, toGetGas[p]), ro = domain_migration_bytes(1, toGet[p] - toGetGas[p]);
      sent_bytes += sg + so; recv_bytes += rg + ro;
      max_message = std::max({max_message, sg, so, rg, ro});
    }
  v[0] = (nsend || nrecv);
  v[3] = (int) std::min(std::max(sent_bytes, recv_bytes), (size_t) GIZMO_DOMAIN_MIGRATION_WINDOW_BYTES + 1);
  v[4] = (int) std::min(max_message, (size_t) GIZMO_DOMAIN_MIGRATION_WINDOW_BYTES + 1);
  /* Include both parity tables, MPI request/completion storage, startup buffers and
   * packed GPU descriptors (including cache rounding and replacement). Per-row
   * gather, compaction and key scratch belongs to the pre-existing data plane. */
  constexpr size_t per_rank = 2 * sizeof(DomainMigrationPeer) + (2 + domain_migration_slabs) * sizeof(DomainMigrationCredit)
                           + sizeof(DomainMigrationRank)
                           + domain_migration_request_slots(1, 1) * (sizeof(MPI_Request) + sizeof(MPI_Status) + 2 * sizeof(int))
                           + 2 * sizeof(MPI_Request) + 4 * sizeof(MPI_Status)
                           + (4 * domain_migration_slabs + 4) * sizeof(DomainMigrationSlice)
                           + 11 * 4 * (sizeof(DomainMigrationSlice) + sizeof(int64_t));
  if((size_t) NTask * per_rank + 4096 > domain_migration_metadata_limit)
    {v[1] = 1; return;}
  if(!v[0]) {return;}
  const long long final_num = NumPart - nsend + nrecv, final_gas = N_gas - nsend_gas + nrecv_gas;
  if(!gpu_domain_device_storage_active() || (nsend && !g_domain_dest_on_device) ||
     toGo[ThisTask] || toGet[ThisTask] || final_num > All.MaxPart || final_gas > All.MaxPartGas)
    {v[1] = 1; return;}
  try {
    g_domain_setup_offer.resize(NTask);
    g_domain_setup_reply.resize(NTask);
    g_domain_setup_requests.resize(2ULL * NTask);
  } catch(...) {v[1] = 1;}
}

/* A preparation vote keeps the fallback transactional. After payload posting,
 * peers drain all known credits and one final status vote publishes the layout. */
static bool domain_exchange_direct(long nsend_l, long nsend_gas_l, long nrecv_l, long nrecv_gas_l, DomainDirectVote vote,
                                   DomainExchangePrefetchInfo *prefetch_info,
                                   std::vector<unsigned long long> &fallback_order)
{
  if(NTask <= 1 || !gizmo_mpi_gpu_direct_enabled()) {return false;}
  const double alloc_t0 = my_second();
  const bool local_traffic = nsend_l || nrecv_l;
  if(!vote.valid)
    {
      /* domain_countToGo rebalanced the counts after its vote: agree here instead. */
      int v[5] = {};
      domain_direct_vote_local(v);
      MPI_Allreduce(MPI_IN_PLACE, v, 5, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
      vote = domain_direct_voted(v);
    }
  if(!vote.traffic)
    {
      if(prefetch_info) {*prefetch_info = {1, N_gas, 0, NumPart, 0, 1};}
      domain_particle_leaf_invalidate();
      domain_dest_forget();
      return true;
    }
  if(vote.ineligible || (size_t) vote.cap < domain_migration_bytes(0, 1))
    {
      ++g_domain_phase_diag.fb_dev;
      return false;
    }
  const int window_bytes = gpu_domain_migration_window_bytes();
  g_domain_phase_diag.win_mb = window_bytes >> 20;
  const int cap = std::min(vote.cap, window_bytes);
  const bool total_fit = vote.max_volume <= window_bytes && vote.max_message <= cap;
  const size_t floors = domain_migration_bytes(0, 1) + domain_migration_bytes(1, 1);
  if((size_t) NTask * floors > (size_t) window_bytes)
    {
      ++g_domain_phase_diag.fb_dev;
      return false;
    }
  const int nsend = (int) nsend_l, nsend_gas = (int) nsend_gas_l;
  const int nrecv = (int) nrecv_l, nrecv_gas = (int) nrecv_gas_l;
  const int new_gas = N_gas - nsend_gas;
  const int new_other = NumPart - N_gas - (nsend - nsend_gas);
  const int recv_other_start = new_gas + nrecv_gas + new_other;
  const int final_num = recv_other_start + (nrecv - nrecv_gas);

  /* Leave the particle rows untouched until every rank accepts the prepared plan. */
  GizmoDomainMpiWindows windows = {};
  std::vector<unsigned long long> order, wire_order;
  std::vector<peanokey> keys;
  std::vector<DomainMigrationPeer> outgoing, incoming;
  std::vector<DomainMigrationSlice> sends, recvs;
  std::vector<MPI_Request> reqs;
  std::vector<MPI_Status> r0_status;
  DomainMigrationTransport transport;
  DomainMigrationMoves gas_moves, other_moves, park_part, park_cell;
  int reason = DD_OK;
  bool have_order = false;
  try {
    const size_t out_peers = std::count_if(toGo, toGo + NTask, [](int n) {return n != 0;});
    const size_t in_peers = std::count_if(toGet, toGet + NTask, [](int n) {return n != 0;});
    outgoing.reserve(out_peers);
    incoming.reserve(in_peers);
    sends.reserve(2 * out_peers);
    recvs.reserve(2 * in_peers);
    reqs.resize(2 * (out_peers + in_peers));
    r0_status.resize(reqs.size());
    if(!total_fit) {transport.reserve(out_peers, in_peers);}
    /* Assign final import slots by source-rank prefix before any receive is posted. */
    int gas_out = 0, other_out = nsend_gas, gas_in = new_gas, other_in = recv_other_start;
    for(int p = 0; p < NTask; ++p)
      {
        const int sg = toGoGas[p], so = toGo[p] - sg, rg = toGetGas[p], ro = toGet[p] - rg;
        if(toGo[p]) {outgoing.push_back({p, {{gas_out, sg}, {other_out, so}}});}
        if(toGet[p]) {incoming.push_back({p, {{gas_in, rg}, {other_in, ro}}});}
        gas_out += sg; other_out += so; gas_in += rg; other_in += ro;
      }
    if(nsend)
      {
        order.resize(nsend);
        if(!domain_keys_device_only) {keys.resize(nsend);}
        std::vector<unsigned long long> slot_order(nsend);
        bool ready = gpu_domain_export_order(NumPart, NTask, toGo, toGoGas, nsend, nsend_gas, order.data(), slot_order.data());
        // Each local cell must share its initial slot with the corresponding gas particle.
        ready = ready && (!nsend_gas || (int) (slot_order[nsend_gas - 1] & 0xffffffffULL) < N_gas) &&
                (nsend_gas == nsend || (int) (slot_order[nsend_gas] & 0xffffffffULL) >= N_gas);
        have_order = ready;
        if(ready)
          {
            if(!domain_keys_device_only) {
                for(int j = 0; j < nsend; ++j) {keys[j] = Key[(int) (order[j] & 0xffffffffULL)];}
            }
            domain_migration_compaction(slot_order.data(), nsend_gas, N_gas, new_gas, gas_moves);
            domain_migration_compaction(slot_order.data() + nsend_gas, nsend - nsend_gas, NumPart,
                                        N_gas + new_other, other_moves);
            if(!total_fit) {wire_order = order;}  /* keep the fallback's original order */
          }
        else {reason = DD_FB_ORD;}
      }
  } catch(...) {reason = DD_FB_ORD;}
  if(!reason && local_traffic)
    {
      /* An exception on one rank must not leave the others in a collective. */
      try {
        if(!gpu_domain_migration_windows(&windows) ||
           !gpu_domain_exchange_begin(nsend, keys.empty() ? nullptr : keys.data(), nrecv, nrecv_gas, new_gas, recv_other_start, 2 * (int) std::max(outgoing.size(), incoming.size()), window_bytes))
          {reason = DD_FB_WIN;}
      } catch(...) {reason = DD_FB_WIN;}
    }
  g_domain_phase_diag.exch_alloc += timediff(alloc_t0, my_second());

  int shift_dst, shift_src, shift_count;
  domain_shift_non_gas_range(new_gas + nrecv_gas, N_gas, new_other, shift_dst, shift_src, shift_count);
  auto inside = [](int slot, int first, int count) {return slot >= first && slot - first < count;};
  /* The first round is packed before any slots move. Preserve later exports only if compaction,
   * the shift, or an import can overwrite their source. Park them in spare rows beyond both
   * layouts. P and CellP have independent capacities, so their parked slots can differ. */
  int park_need_part = std::max(NumPart, final_num);
  int park_need_gas = std::max(N_gas, new_gas + nrecv_gas);
  auto plan_parking = [&]() {
    park_part.clear(); park_cell.clear();
    try {
      int next_part = std::max(NumPart, final_num);
      int next_cell = std::max(N_gas, new_gas + nrecv_gas);
      for(const auto &peer : outgoing)
        for(int kind = 0; kind < 2; ++kind)
        {
          const bool gas = kind == 0;
          const auto &cursor = peer.row[kind];
          const int packed = total_fit ? cursor.left : g_domain_setup_offer[peer.rank].count[kind];
          const int retained_end = gas ? new_gas : N_gas + new_other;
          for(int j = cursor.first + packed; j < cursor.first + cursor.left; ++j)
            {
              const int slot = (int) (order[j] & 0xffffffffULL);
              int part = slot, cell = slot;
              const bool compacted = slot < retained_end;
              const bool gas_import = inside(slot, new_gas, nrecv_gas);
              if(compacted || gas_import || inside(slot, shift_dst, shift_count) ||
                 inside(slot, recv_other_start, nrecv - nrecv_gas))
                {
                  if(next_part >= All.MaxPart) {return (int) DD_FB_PARK;}
                  part = next_part++;
                  park_part.add(part, slot);
                }
              if(gas && (compacted || gas_import))
                {
                  if(next_cell >= All.MaxPartGas) {return (int) DD_FB_PARK;}
                  cell = next_cell++;
                  park_cell.add(cell, slot);
                }
              wire_order[j] = (static_cast<unsigned long long>(cell) << 32) | (unsigned int) part;
            }
        }
      park_need_part = std::max(final_num, next_part);
      park_need_gas = std::max(new_gas + nrecv_gas, next_cell);
      const size_t park_bytes = (size_t) park_part.size() * sizeof(struct particle_data)
                              + (size_t) park_cell.size() * sizeof(struct gas_cell_data);
      const long long sum_moves = (long long) park_part.size() + (long long) park_cell.size()
                                + (long long) gas_moves.size() + (long long) other_moves.size();
      if(sum_moves > (long long) INT_MAX) {return (int) DD_FB_PARK;}
      return gpu_domain_reserve_exchange_moves((int) sum_moves, park_bytes) ? (int) DD_OK : (int) DD_FB_PARK;
    } catch(...) {return (int) DD_FB_PARK;}
  };

  const double mpi_t0 = my_second();
  double non_mpi_time = 0;
  OTH_SPLIT_SCOPE(OTH_DOMAIN);
  if(!total_fit && local_traffic)
    {
      auto *offer = g_domain_setup_offer.data(), *reply = g_domain_setup_reply.data();
      domain_migration_fill_window(offer, NTask, cap, window_bytes, [&](size_t p, int kind) {
        return reason ? 0 : (kind == 0 ? toGoGas[p] : toGo[p] - toGoGas[p]);
      });
      domain_migration_setup_p2p(offer, reply, toGo, toGet);
      /* Overwrite offers only after this rank's sends completed. */
      domain_migration_fill_window(offer, NTask, cap, window_bytes, [&](size_t p, int kind) {
        return !reason && toGet[p] ? reply[p].count[kind] : 0;
      });
      domain_migration_setup_p2p(offer, reply, toGet, toGo);
      g_domain_setup_offer.swap(g_domain_setup_reply);  /* offer: accepted sends; reply: accepted receives */
    }

  auto credit = [&](const DomainMigrationPeer &peer, bool send) {
    if(total_fit) {return DomainMigrationCredit{{peer.row[0].left, peer.row[1].left}};}
    return (send ? g_domain_setup_offer : g_domain_setup_reply)[peer.rank];
  };
  int out = 0, in = 0;
  bool defer_encode = false;
  std::vector<int> r0_send_pin_off, r0_recv_pin_off;
  std::vector<DomainMigrationPinRun> r0_send_runs, r0_recv_runs;
  unsigned char *r0_pin_send = nullptr, *r0_pin_recv = nullptr;
  size_t r0_xpmem_s = 0;
  if(!reason)
    {
      for(const auto &p : outgoing) {out = domain_migration_append(sends, p, credit(p, true), out);}
      for(const auto &p : incoming) {in = domain_migration_append(recvs, p, credit(p, false), in);}
      const double plan_t0 = my_second();
      reason = plan_parking();
      const double plan = timediff(plan_t0, my_second());
      non_mpi_time += plan;
      g_domain_phase_diag.exch_alloc += plan;
      if(!reason)
        {
          /* Batch-prefetch any virgin managed tail pages needed for parking or decode
           * on the default stream so compact_batch/decode never trigger per-4KB SVM faults. */
          gpu_particles_arena_prefetch_tail_async(park_need_part, park_need_gas);
          r0_xpmem_s = domain_plan_hybrid_slices(sends, 0, true, r0_send_pin_off, r0_send_runs, &r0_pin_send);
          (void) domain_plan_hybrid_slices(recvs, 0, false, r0_recv_pin_off, r0_recv_runs, &r0_pin_recv);
        }
      const double pack_t0 = my_second();
      if(!reason && (!sends.empty() || !recvs.empty()))
        {
          try {
            /* Always defer GPU encode past the admission collective so MPI_Allreduce(&reason)
             * never absorbs GPU fence skew and MPI_Irecv posting overlaps encoding. */
            defer_encode = !sends.empty();
            const bool need_pin_d2h = (r0_xpmem_s > 0 && r0_pin_send != nullptr && !r0_send_runs.empty());
            if(!gpu_domain_exchange_prepare(sends.data(), (int) sends.size(), recvs.data(), (int) recvs.size()))
              {
                reason = DD_FB_R0;
              }
            else if(!defer_encode)
              {
                const bool sync_encode_ok =
                    gpu_domain_exchange_encode(windows.send[0], false, need_pin_d2h) &&
                    (!need_pin_d2h || (gpu_domain_migration_copy_runs_async(r0_pin_send, windows.send[0],
                                                                            r0_send_runs.data(),
                                                                            (int) r0_send_runs.size(), 1) &&
                                       gpu_domain_exchange_query(true) == 1));
                if(!sync_encode_ok) {reason = DD_FB_R0;}
              }
          } catch(...) {reason = DD_FB_R0;}
        }
      const double pack = timediff(pack_t0, my_second());
      non_mpi_time += pack;
      g_domain_phase_diag.exch_pack += pack;
      g_domain_phase_diag.gpu_encode += pack;
    }
  if(gizmo_controlled_stop_local_reason()) {reason = DD_FAIL_PREV;}
  domain_migration_mpi_check(MPI_Allreduce(MPI_IN_PLACE, &reason, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD));
  if(reason)
    {
      OTH_SPLIT_FINISH();
      switch(reason)
        {
          case DD_FB_ORD: ++g_domain_phase_diag.fb_ord; break;
          case DD_FB_WIN: ++g_domain_phase_diag.fb_win; break;
          case DD_FB_PARK: ++g_domain_phase_diag.fb_park; break;
          case DD_FAIL_PREV:
            endrun(90032007);
            return true;
          default: ++g_domain_phase_diag.fb_r0; break;
        }
      if(have_order) {fallback_order.swap(order);}
      return false;
    }

  double post_t0 = my_second();
  int nreq = 0;
  for(size_t ri = 0; ri < recvs.size(); ++ri)
    {
      const auto &r = recvs[ri];
      unsigned char *dst = (r0_pin_recv && r0_recv_pin_off[ri] >= 0)
          ? (r0_pin_recv + r0_recv_pin_off[ri])
          : (windows.recv[0] + r.offset);
      domain_migration_mpi_check(MPI_Irecv(dst, r.bytes, MPI_BYTE, r.peer,
                                           domain_migration_tag(r), MPI_COMM_WORLD, &reqs[nreq++]));
    }
  g_domain_phase_diag.exch_mpi_post += timediff(post_t0, my_second());
  const int nr = nreq;
  int pipe_send_left = nsend, pipe_recv_left = nrecv;
  if(!total_fit)
    {
      for(auto &p : outgoing) {domain_migration_advance(p, credit(p, true), pipe_send_left);}
      for(auto &p : incoming) {domain_migration_advance(p, credit(p, false), pipe_recv_left);}
      transport.prime_slab1(outgoing, incoming, pipe_recv_left, cap, window_bytes, windows);
    }
  bool failed = false;
  bool received = false;
  auto poll_recv = [&]() {
    int done = 0;
    domain_migration_mpi_check(MPI_Testall(nr, reqs.data(), &done, r0_status.data()));
    received = done != 0;
    return !received;
  };
  if(defer_encode)
    {
      const double pack_t0 = my_second();
      const bool need_pin_d2h = (r0_xpmem_s > 0 && r0_pin_send != nullptr && !r0_send_runs.empty());
      failed = !gpu_domain_exchange_encode(windows.send[0], false, true) ||
               (need_pin_d2h && !gpu_domain_migration_copy_runs_async(r0_pin_send, windows.send[0],
                                                                      r0_send_runs.data(),
                                                                      (int) r0_send_runs.size(), 1)) ||
               !domain_migration_finish_gpu(poll_recv);
      const double pack = timediff(pack_t0, my_second());
      non_mpi_time += pack;
      g_domain_phase_diag.exch_pack += pack;
      g_domain_phase_diag.gpu_encode += pack;
    }
  post_t0 = my_second();
  char failed_payload = 0;
  for(size_t si = 0; si < sends.size(); ++si)
    {
      const auto &slice = sends[si];
      const void *src = (r0_pin_send && r0_send_pin_off[si] >= 0)
          ? (const void *) (r0_pin_send + r0_send_pin_off[si])
          : (const void *) (windows.send[0] + slice.offset);
      const void *payload = failed ? (const void *) &failed_payload : src;
      domain_migration_mpi_check(MPI_Isend(payload, failed ? 0 : slice.bytes, MPI_BYTE, slice.peer,
                                           domain_migration_tag(slice), MPI_COMM_WORLD, &reqs[nreq++]));
    }
  if(!failed && r0_xpmem_s > 0) {g_domain_phase_diag.xpmem_bytes += r0_xpmem_s;}
  g_domain_phase_diag.exch_mpi_post += timediff(post_t0, my_second());

  /* Encode fenced before posting, so compaction can reuse the particle slots
   * while MPI owns the separate round-zero slabs. */
  const double comp_t0 = my_second();
  const bool progress_moves = nr && std::max(in, out) >= domain_migration_overlap_bytes;
  const bool remapped = park_part.size() || park_cell.size();
  try {
    bool ready = !failed;
    if(ready)
      {
        const struct GpuDomainCompactBatch batch = {
          park_part.dst.data(),   park_part.src.data(),   park_part.size(),
          park_cell.dst.data(),   park_cell.src.data(),   park_cell.size(),
          gas_moves.dst.data(),   gas_moves.src.data(),   gas_moves.size(),
          other_moves.dst.data(), other_moves.src.data(), other_moves.size(),
          shift_dst, shift_src, shift_count
        };
        ready = (gpu_domain_exchange_compact_batch(&batch) == 1);
        if(progress_moves && !received) {poll_recv();}
        if(ready && !domain_keys_device_only)
          {
            for(int i = 0; i < gas_moves.size(); ++i) {Key[gas_moves.dst[i]] = Key[gas_moves.src[i]];}
            for(int i = 0; i < other_moves.size(); ++i) {Key[other_moves.dst[i]] = Key[other_moves.src[i]];}
            if(shift_count > 0 && shift_dst != shift_src)
              {
                memcpy(Key + shift_dst, Key + shift_src, (size_t) shift_count * sizeof(peanokey));
              }
          }
      }
    if(ready && remapped) {ready = gpu_domain_update_export_order(wire_order.data(), nsend);}
    failed = !ready;
  } catch(...) {(void) gpu_domain_exchange_query(true); failed = true;}
  const double comp = timediff(comp_t0, my_second());
  non_mpi_time += comp;
  g_domain_phase_diag.exch_comp += comp;

  const bool overlap_decode = in >= domain_migration_overlap_bytes && nreq > nr;
  auto wait = [&](int first, int end) {
    if(first == end) {return;}
    const double t0 = my_second();
    domain_migration_mpi_check(MPI_Waitall(end - first, reqs.data() + first, r0_status.data() + first));
    g_domain_phase_diag.exch_mpi_wait += timediff(t0, my_second());
  };
  if(overlap_decode)
    {
      if(!received) {wait(0, nr);}
    }
  else
    {
      wait(received ? nr : 0, nreq);
    }
  for(int r = 0; r < nr; ++r)
    {
      int length = 0;
      domain_migration_mpi_check(MPI_Get_count(&r0_status[r], MPI_BYTE, &length));
      if(length != recvs[r].bytes) {failed = true;}
    }

  const double unpack_t0 = my_second();
  bool sent = false;
  if(!failed && nr)
    {
      auto poll = [&]() {
        int done = 0;
        domain_migration_mpi_check(MPI_Testall(nreq - nr, reqs.data() + nr, &done, MPI_STATUSES_IGNORE));
        sent = done != 0;
        return !sent;
      };
      const bool need_pin_h2d = (!r0_recv_runs.empty() && r0_pin_recv != nullptr);
      failed = (need_pin_h2d && !gpu_domain_migration_copy_runs_async(r0_pin_recv, windows.recv[0],
                                                                      r0_recv_runs.data(),
                                                                      (int) r0_recv_runs.size(), 0)) ||
               !gpu_domain_exchange_decode(windows.recv[0], overlap_decode) ||
               (overlap_decode && !domain_migration_finish_gpu(poll));
    }
  const double unpack = timediff(unpack_t0, my_second());
  non_mpi_time += unpack;
  g_domain_phase_diag.exch_post += unpack;
  g_domain_phase_diag.gpu_decode += unpack;
  if(overlap_decode && !sent) {wait(nr, nreq);}

  unsigned long long rounds = local_traffic ? 1 : 0, bytes = out;
  if(!total_fit)
    {
      transport.run(outgoing, incoming, pipe_send_left, pipe_recv_left, cap, window_bytes, windows, remapped,
                    failed, rounds, bytes, non_mpi_time, /*slab1_primed=*/true);
    }
  if(!failed && nrecv && !domain_keys_device_only)
    {
      const double keys_t0 = my_second();
      try {failed = !gpu_domain_exchange_recv_keys(Key + new_gas, nrecv_gas, Key + recv_other_start, nrecv - nrecv_gas);}
      catch(...) {failed = true;}
      non_mpi_time += timediff(keys_t0, my_second());
    }
  int status_pack[2] = { (failed || gizmo_controlled_stop_local_reason()) ? 1 : 0, 0 };
#if defined(SINK_CR_INJECTION_AT_TERMINATION)
  status_pack[1] = transport_substep_get_sink_cr_injection_pending() ? 1 : 0;
#endif
  domain_migration_mpi_check(MPI_Allreduce(MPI_IN_PLACE, status_pack, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD));
#if defined(SINK_CR_INJECTION_AT_TERMINATION)
  if(status_pack[1]) {transport_substep_note_sink_cr_injection_pending();}
#endif
  const int status = status_pack[0];
  OTH_SPLIT_FINISH();
  g_domain_phase_diag.exch_mpi += timediff(mpi_t0, my_second()) - non_mpi_time;
  if(status)
    {
      endrun(90032007);
      return true;   /* no migration traffic remains when the caller polls the stop */
    }

  NumPart = final_num;
  N_gas = new_gas + nrecv_gas;
  if(prefetch_info) {*prefetch_info = {1, new_gas, nrecv_gas, recv_other_start, nrecv - nrecv_gas, 1, 1, 1};}
  domain_particle_leaf_invalidate();
  domain_dest_forget();
  ++g_domain_phase_diag.direct_ok;
  g_domain_phase_diag.direct_rounds += rounds;
  g_domain_phase_diag.direct_bytes += bytes;
  return true;
}
#endif

static void domain_exchange_with_prefetch(DomainExchangePrefetchInfo *prefetch_info)
{
  if(prefetch_info) {*prefetch_info = DomainExchangePrefetchInfo{0, 0, 0, 0, 0, 0, 0};}
    gravity_last_ninter_invalidate();
  if(ghost_require_no_live_pool_for_layout_change("domain_exchange")) {return;}
  const double domain_exchange_t0 = my_second();
  int gpu_survived = 1;
  domain_records_drop();   /* the slots are about to move */
  long count_togo = 0, count_togo_gas = 0, count_get = 0, count_get_gas = 0;
  for(int i = 0; i < NTask; i++)
    {
      count_togo += toGo[i];
      count_togo_gas += toGoGas[i];

      count_get += toGet[i];
      count_get_gas += toGetGas[i];

    }
  if(count_togo + count_get > 0) {mg_note_gas_slots_changed();}
#ifndef CHIMES
  std::vector<unsigned long long> direct_order;   /* the export order a declined direct exchange leaves for the pack */
#endif
#if !defined(CHIMES) && !defined(GALSF_RESOLVEDISM_RECORDS)
  {
    const DomainDirectVote vote = g_domain_direct_vote;
    g_domain_direct_vote.valid = 0;
    if(vote.valid && !vote.traffic)
      {
        if(prefetch_info) {*prefetch_info = {1, N_gas, 0, NumPart, 0, 1};}
        domain_particle_leaf_invalidate();
        domain_dest_forget();
        g_domain_phase_diag.exch += timediff(domain_exchange_t0, my_second());
        return;
      }
    mg_free_kept_amg_hierarchy(1); /* every task is here: free it before the exchange buffers are allocated */
    if(domain_exchange_direct(count_togo, count_togo_gas, count_get, count_get_gas, vote,
                              prefetch_info, direct_order))
      {
        g_domain_phase_diag.exch += timediff(domain_exchange_t0, my_second());
        return;
      }
  }
#else
  mg_free_kept_amg_hierarchy(1); /* every task is here: free it before the exchange buffers are allocated */
#endif
  domain_materialize_keys();
  domain_ensure_host_particle_leaf();
  const double fallback_alloc_t0 = my_second();
  long *count, *count_gas, *offset, *offset_gas;
  long *count_recv, *count_recv_gas, *offset_recv, *offset_recv_gas;
  long i, n, ngrp, no, target;
  struct particle_data *partBuf;
  struct gas_cell_data *gasBuf;
  peanokey *keyBuf;

  count = (long *) mymalloc("count", NTask * sizeof(long));
  count_gas = (long *) mymalloc("count_gas", NTask * sizeof(long));
  offset = (long *) mymalloc("offset", NTask * sizeof(long));
  offset_gas = (long *) mymalloc("offset_gas", NTask * sizeof(long));

  count_recv = (long *) mymalloc("count_recv", NTask * sizeof(long));
  count_recv_gas = (long *) mymalloc("count_recv_gas", NTask * sizeof(long));
  offset_recv = (long *) mymalloc("offset_recv", NTask * sizeof(long));
  offset_recv_gas = (long *) mymalloc("offset_recv_gas", NTask * sizeof(long));


  long prec_offset, prec_count;
  long *decrease;

  decrease = (long *) mymalloc("decrease", NTask * sizeof(long));

  for(i = 1, offset_gas[0] = 0, decrease[0] = 0; i < NTask; i++)
    {
      offset_gas[i] = offset_gas[i - 1] + toGoGas[i - 1];
      decrease[i] = toGoGas[i - 1];
    }

  prec_offset = offset_gas[NTask - 1] + toGoGas[NTask - 1];


  offset[0] = prec_offset;
  for(i = 1; i < NTask; i++) {offset[i] = offset[i - 1] + (toGo[i - 1] - decrease[i]);}

  myfree(decrease);

  bool part_gas_pinned = gpu_domain_acquire_pinned_send_host(count_togo * sizeof(struct particle_data),
                                                             count_togo_gas * sizeof(struct gas_cell_data),
                                                             &partBuf, &gasBuf);
  if(part_gas_pinned) {g_domain_phase_diag.pin_hits++;} else {g_domain_phase_diag.pin_fallbacks++;}
  if(!part_gas_pinned)
    {
      partBuf = (struct particle_data *) mymalloc("partBuf", count_togo * sizeof(struct particle_data));
      gasBuf = (struct gas_cell_data *) mymalloc("gasBuf", count_togo_gas * sizeof(struct gas_cell_data));
    }
#ifdef CHIMES 
  struct gasVariables *gasChimesBuf;
  ChimesFloat *gasAbundancesBuf, *gasAbundancesRecvBuf, *tempAbundanceArray;
  int abunIndex; 
  gasChimesBuf = (struct gasVariables *) mymalloc("chiBuf", count_togo_gas * sizeof(struct gasVariables));
  gasAbundancesBuf = (ChimesFloat *) mymalloc("abunBuf", count_togo_gas * ChimesGlobalVars.totalNumberOfSpecies * sizeof(ChimesFloat));
  gasAbundancesRecvBuf = (ChimesFloat *) mymalloc("xRecBuf", count_get_gas * ChimesGlobalVars.totalNumberOfSpecies * sizeof(ChimesFloat));
  tempAbundanceArray = (ChimesFloat *) malloc(ChimesGlobalVars.totalNumberOfSpecies * sizeof(ChimesFloat));
#endif
  keyBuf = (peanokey *) mymalloc("keyBuf", count_togo * sizeof(peanokey));
  g_domain_phase_diag.exch_alloc += timediff(fallback_alloc_t0, my_second());
#ifdef GALSF_RESOLVEDISM_RECORDS
  struct single_star_xfer ssx; single_star_xfer_init(ssx, NTask); /* star records follow their particles */
#endif

  for(i = 0; i < NTask; i++) {count[i] = count_gas[i] = 0;}


  const double exch_pack_t0 = my_second();
  int exch_pack_recorded = 0;
#ifndef CHIMES
  /* Agree collectively once (and if All.CommChunkSize ever changes) on whether every rank can
   * receive directly into P/CellP and on a common per-message byte cap so every rank enters the
   * exact same MPI exchange schedule without two redundant Allreduces per exchange. */
  static int s_exch_cap_ready = 0;
  static double s_exch_chunk_mb = -1.0;
  static int s_exch_any_staged = 0;
  static unsigned long long s_exch_cap_min = 0;
  if(!s_exch_cap_ready || All.CommChunkSize != s_exch_chunk_mb)
    {
      int local_staged = gizmo_particle_storage_needs_staged_mpi_receive() ? 1 : 0;
      size_t local_cap = comm_chunk_bytes();
      if(local_cap > (size_t) INT_MAX) {local_cap = (size_t) INT_MAX;}
      unsigned long long cap_local = (unsigned long long) local_cap;
      MPI_Allreduce(&local_staged, &s_exch_any_staged, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
      MPI_Allreduce(&cap_local, &s_exch_cap_min, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, MPI_COMM_WORLD);
      s_exch_chunk_mb = All.CommChunkSize;
      s_exch_cap_ready = 1;
    }
  const int any_staged = s_exch_any_staged;
  double exch_comp_t0 = 0.0;
  if(count_togo > 0)
    {
      const int old_N_gas = N_gas;
      const int old_NumPart = NumPart;
      const int new_N_gas = old_N_gas - (int) count_togo_gas;
      const int n_other_keep = (old_NumPart - old_N_gas) - (int)(count_togo - count_togo_gas);
      int nthreads = 1;
#ifdef _OPENMP
      if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, old_NumPart)) {nthreads = omp_get_max_threads();}
#endif
      if(nthreads < 1) {nthreads = 1;}

      /* Retain the host vectors used by the parallel pack/compaction path.  The per-thread
       * count arrays are deliberately allocated only after the device path declines. */
      static std::vector<int> dst_rank;
      static std::vector<long> thr_gas, thr_oth;
      static std::vector<int> swap_dst, swap_src;
      int parallel_pack_ok = 1;
      try
        {
          dst_rank.clear(); swap_dst.clear(); swap_src.clear();
          if(dst_rank.capacity() > (size_t) 4 * (size_t) old_NumPart && dst_rank.capacity() > (size_t) 4 * 1024 * 1024)
            {std::vector<int>().swap(dst_rank);}
          if(swap_dst.capacity() > (size_t) 4 * (size_t) old_NumPart && swap_dst.capacity() > (size_t) 4 * 1024 * 1024)
            {std::vector<int>().swap(swap_dst);}
          if(swap_src.capacity() > (size_t) 4 * (size_t) old_NumPart && swap_src.capacity() > (size_t) 4 * 1024 * 1024)
            {std::vector<int>().swap(swap_src);}
          dst_rank.assign((size_t) old_NumPart, -1);
          const long max_gas_swaps = (count_togo_gas > 0 && new_N_gas > 0)
              ? std::min<long>(count_togo_gas, new_N_gas) : 0;
          const long max_oth_swaps = ((count_togo - count_togo_gas) > 0 && n_other_keep > 0)
              ? std::min<long>(count_togo - count_togo_gas, n_other_keep) : 0;
          const size_t max_swaps = (size_t) std::max<long>(max_gas_swaps, max_oth_swaps);
          swap_dst.reserve(max_swaps);
          swap_src.reserve(max_swaps);
        }
      catch(const std::bad_alloc &)
        {
          dst_rank.clear();
          swap_dst.clear(); swap_src.clear();
          parallel_pack_ok = 0;
        }

      if(parallel_pack_ok)
        {
          /* Pass 1 + 2 on the device where it takes them (the same packing order, buffers, counts and flags).
           * Keep domain_exchange MPI sends host-staged (partBuf/gasBuf) and receives direct into P/CellP:
           * GPU pack + single D2H copy avoids both multi-GB parked raw hipMalloc wire buffers and Cray GTL
           * hipIpcOpenMemHandle faults under MPICH_GPU_IPC_ENABLED=1 while letting MPI write received particles
           * directly into P/CellP with zero extra host receive buffer or chunked H2D staging overhead. */
          const int device_packed = domain_exchange_pack_on_device(count_togo, count_togo_gas, count, count_gas, dst_rank.data(), keyBuf,
                                                                   partBuf, gasBuf, direct_order);
          gpu_survived = device_packed;
          if(!device_packed)
          {
          try
            {
              thr_gas.assign((size_t) nthreads * (size_t) NTask, 0);
              thr_oth.assign((size_t) nthreads * (size_t) NTask, 0);
            }
          catch(const std::bad_alloc &)
            {
              parallel_pack_ok = 0;
            }
          if(parallel_pack_ok)
          {
          /* Single parallel region for Pass 1 (classify/count), prefix offsets, and Pass 2 (pack)
           * so both passes use the exact same actual OpenMP team size even under OMP_DYNAMIC. */
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) if(nthreads > 1)
#endif
          {
#ifdef _OPENMP
            const int nt  = (nthreads > 1) ? omp_get_num_threads() : 1;
            const int tid = (nthreads > 1) ? omp_get_thread_num()  : 0;
#else
            const int nt  = 1;
            const int tid = 0;
#endif
            const int lo = (int)(((long long) old_NumPart * tid) / nt);
            const int hi = (int)(((long long) old_NumPart * (tid + 1)) / nt);
            long *cg = thr_gas.data() + (size_t) tid * (size_t) NTask;
            long *co = thr_oth.data() + (size_t) tid * (size_t) NTask;
            for(int k = lo; k < hi; k++)
              {
                if((P[k].Type & (32 + 16)) == (32 + 16))
                  {
                    P[k].Type &= 15;
                    const int t_dst = DomainTask[domain_particle_leaf_cached(k)];
                    dst_rank[k] = t_dst;
                    if(P[k].Type == 0) {cg[t_dst]++;} else {co[t_dst]++;}
                  }
              }

#ifdef _OPENMP
#pragma omp barrier
#pragma omp single
#endif
            {
              /* Compute per-thread disjoint write offsets into partBuf/gasBuf/keyBuf. */
              for(int r = 0; r < NTask; r++)
                {
                  long sg = 0, so = 0;
                  for(int t = 0; t < nt; t++)
                    {
                      const size_t idx = (size_t) t * (size_t) NTask + (size_t) r;
                      const long dg = thr_gas[idx]; thr_gas[idx] = offset_gas[r] + sg; sg += dg;
                      const long do_ = thr_oth[idx]; thr_oth[idx] = offset[r] + so; so += do_;
                    }
                  count_gas[r] = sg;
                  count[r] = so;
                }
            }

            /* Pass 2: pack outgoing payloads in parallel across the same team. */
            long *og = thr_gas.data() + (size_t) tid * (size_t) NTask;
            long *oo = thr_oth.data() + (size_t) tid * (size_t) NTask;
            for(int k = lo; k < hi; k++)
              {
                const int t_dst = dst_rank[k];
                if(t_dst < 0) {continue;}
                if(P[k].Type == 0)
                  {
                    const long dst = og[t_dst]++;
                    partBuf[dst] = P[k];
                    gasBuf[dst]  = CellP[k];
                    keyBuf[dst]  = Key[k];
                  }
                else
                  {
                    const long dst = oo[t_dst]++;
                    partBuf[dst] = P[k];
                    keyBuf[dst]  = Key[k];
                  }
              }
          }
          }
          }

          if(parallel_pack_ok)
          {
          g_domain_phase_diag.exch_pack += timediff(exch_pack_t0, my_second());
          exch_pack_recorded = 1;
          exch_comp_t0 = my_second();
#ifdef GALSF_RESOLVEDISM_RECORDS
          /* records travel with their stars, in the packed (= receive) order of each destination */
          for(int r = 0; r < NTask; r++)
            for(long b = offset[r]; b < offset[r] + count[r]; b++)
              {single_star_xfer_detach(ssx, partBuf[b], r);}
#endif
          /* Pass 3: minimal-copy parallel compaction of gas [0, old_N_gas) and non-gas [old_N_gas, old_NumPart). */
          if(count_togo_gas > 0 && new_N_gas > 0)
            {
              int lo = 0, hi = old_N_gas - 1;
              while(lo < new_N_gas)
                {
                  if(dst_rank[lo] < 0) {lo++; continue;}
                  while(hi >= new_N_gas && dst_rank[hi] >= 0) {hi--;}
                  if(hi < new_N_gas) {break;}
                  swap_dst.push_back(lo);
                  swap_src.push_back(hi);
                  lo++; hi--;
                }
              if(!domain_move_particle_slots(swap_dst, swap_src, /*with_cells=*/1)) {gpu_survived = 0;}
            }
          if((count_togo - count_togo_gas) > 0 && n_other_keep > 0)
            {
              swap_dst.clear(); swap_src.clear();
              const int other_end = old_N_gas + n_other_keep;
              int lo = old_N_gas, hi = old_NumPart - 1;
              while(lo < other_end)
                {
                  if(dst_rank[lo] < 0) {lo++; continue;}
                  while(hi >= other_end && dst_rank[hi] >= 0) {hi--;}
                  if(hi < other_end) {break;}
                  swap_dst.push_back(lo);
                  swap_src.push_back(hi);
                  lo++; hi--;
                }
              if(!domain_move_particle_slots(swap_dst, swap_src, /*with_cells=*/0)) {gpu_survived = 0;}
            }
          /* Place surviving non-gas directly at its final post-receive offset (single shift). */
          const int final_other_start = new_N_gas + (int) count_get_gas;
          if(final_other_start != old_N_gas && n_other_keep > 0)
            {
              if(!domain_shift_non_gas(final_other_start, old_N_gas, n_other_keep)) {gpu_survived = 0;}
            }
          N_gas = new_N_gas;
          NumPart = new_N_gas + n_other_keep;
          domain_particle_leaf_invalidate();
          g_domain_phase_diag.exch_comp += timediff(exch_comp_t0, my_second());
          }
        }
      if(!parallel_pack_ok)
        {
          if(!exch_pack_recorded)
            {
              g_domain_phase_diag.exch_pack += timediff(exch_pack_t0, my_second());
              exch_pack_recorded = 1;
              exch_comp_t0 = my_second();
            }
          gpu_survived = 0;
          /* Zero-allocation serial fallback if scratch allocation failed under memory pressure. */
          for(n = 0; n < NumPart; n++)
            {
              if((P[n].Type & (32 + 16)) == (32 + 16))
                {
                  P[n].Type &= 15;
                  no = domain_toptree_leaf(Key[n], topNodes);
                  target = DomainTask[no];
                  if(P[n].Type == 0)
                    {
                      partBuf[offset_gas[target] + count_gas[target]] = P[n];
                      keyBuf[offset_gas[target] + count_gas[target]]  = Key[n];
                      gasBuf[offset_gas[target] + count_gas[target]]  = CellP[n];
                      count_gas[target]++;
                      P[n] = P[N_gas - 1];
                      CellP[n] = CellP[N_gas - 1];
                      Key[n] = Key[N_gas - 1];
                      P[N_gas - 1] = P[NumPart - 1];
                      Key[N_gas - 1] = Key[NumPart - 1];
                      NumPart--;
                      N_gas--;
                      n--;
                    }
                  else
                    {
                      partBuf[offset[target] + count[target]] = P[n];
                      keyBuf[offset[target] + count[target]]  = Key[n];
#ifdef GALSF_RESOLVEDISM_RECORDS
                      single_star_xfer_detach(ssx, P[n], target);
#endif
                      count[target]++;
                      P[n] = P[NumPart - 1];
                      Key[n] = Key[NumPart - 1];
                      NumPart--;
                      n--;
                    }
                }
            }
          if(count_get_gas > 0 && NumPart > N_gas)
            {
              memmove(P + N_gas + count_get_gas, P + N_gas, (size_t)(NumPart - N_gas) * sizeof(struct particle_data));
              memmove(Key + N_gas + count_get_gas, Key + N_gas, (size_t)(NumPart - N_gas) * sizeof(peanokey));
            }
          g_domain_phase_diag.exch_comp += timediff(exch_comp_t0, my_second());
        }
    }
  else if(count_get_gas > 0 && NumPart > N_gas)
    {
      if(!domain_shift_non_gas(N_gas + (int) count_get_gas, N_gas, NumPart - N_gas)) {gpu_survived = 0;}
    }
#else
  if(count_togo > 0) {gpu_survived = 0;}
  for(n = 0; n < NumPart; n++)
    {
      if((P[n].Type & (32 + 16)) == (32 + 16)) /* flagged with both 16 and 32 */
	{
	  P[n].Type &= 15; /* clear 16 and 32 */

	  no = domain_toptree_leaf(Key[n], topNodes);

	  target = DomainTask[no];

	  if(P[n].Type == 0)
	    {
	      partBuf[offset_gas[target] + count_gas[target]] = P[n];
	      keyBuf[offset_gas[target] + count_gas[target]] = Key[n];
	      for(i = 0; i < ChimesGlobalVars.totalNumberOfSpecies; i++) {gasAbundancesBuf[((offset_gas[target] + count_gas[target]) * ChimesGlobalVars.totalNumberOfSpecies) + i] = ChimesGasVars[n].abundances[i];}
	      free_gas_abundances_memory(&(ChimesGasVars[n]), &ChimesGlobalVars);
	      ChimesGasVars[n].abundances = NULL;
	      ChimesGasVars[n].isotropic_photon_density = NULL;
	      ChimesGasVars[n].G0_parameter = NULL;
	      ChimesGasVars[n].H2_dissocJ = NULL;
	      gasChimesBuf[offset_gas[target] + count_gas[target]] = ChimesGasVars[n];
	      gasBuf[offset_gas[target] + count_gas[target]] = CellP[n];
	      count_gas[target]++;
	    }
	  else
	    {
	      partBuf[offset[target] + count[target]] = P[n];
	      keyBuf[offset[target] + count[target]] = Key[n];
#ifdef GALSF_RESOLVEDISM_RECORDS
	      single_star_xfer_detach(ssx, P[n], target);
#endif
	      count[target]++;
	    }

	  if(P[n].Type == 0)
	    {
	      P[n] = P[N_gas - 1];
	      CellP[n] = CellP[N_gas - 1];
	      Key[n] = Key[N_gas - 1];

	      if (n < N_gas - 1)
		{
		  for(abunIndex = 0; abunIndex < ChimesGlobalVars.totalNumberOfSpecies; abunIndex++)
		    {tempAbundanceArray[abunIndex] = ChimesGasVars[N_gas - 1].abundances[abunIndex];}
		  free_gas_abundances_memory(&(ChimesGasVars[N_gas - 1]), &ChimesGlobalVars);
		  ChimesGasVars[N_gas - 1].abundances = NULL;
		  ChimesGasVars[N_gas - 1].isotropic_photon_density = NULL;
		  ChimesGasVars[N_gas - 1].G0_parameter = NULL;
		  ChimesGasVars[N_gas - 1].H2_dissocJ = NULL;
		  ChimesGasVars[n] = ChimesGasVars[N_gas - 1];
		  allocate_gas_abundances_memory(&(ChimesGasVars[n]), &ChimesGlobalVars);
		  for (abunIndex = 0; abunIndex < ChimesGlobalVars.totalNumberOfSpecies; abunIndex++)
		    {ChimesGasVars[n].abundances[abunIndex] = tempAbundanceArray[abunIndex];}
		}

	      P[N_gas - 1] = P[NumPart - 1];
	      Key[N_gas - 1] = Key[NumPart - 1];

	      NumPart--;
	      N_gas--;
	      n--;
	    }
	  else
	    {
	      P[n] = P[NumPart - 1];
	      Key[n] = Key[NumPart - 1];
	      NumPart--;
	      n--;
	    }
	}
    }

  free(tempAbundanceArray);

  long count_totget;
  count_totget = count_get_gas;
  if(count_totget)
    {
      memmove(P + N_gas + count_totget, P + N_gas, (NumPart - N_gas) * sizeof(struct particle_data));
      memmove(Key + N_gas + count_totget, Key + N_gas, (NumPart - N_gas) * sizeof(peanokey));
    }
#endif

  if(count_togo > 0 && !exch_pack_recorded)
    {
      g_domain_phase_diag.exch_pack += timediff(exch_pack_t0, my_second());
      exch_pack_recorded = 1;
    }
  const double exch_mpi_t0 = my_second();
  for(i = 0; i < NTask; i++)
    {
      count_recv_gas[i] = toGetGas[i];
      count_recv[i] = toGet[i] - toGetGas[i];
    }


  for(i = 1, offset_recv_gas[0] = N_gas; i < NTask; i++)
    {offset_recv_gas[i] = offset_recv_gas[i - 1] + count_recv_gas[i - 1];}
  prec_count = N_gas + count_get_gas;


  offset_recv[0] = NumPart - N_gas + prec_count;

  for(i = 1; i < NTask; i++)
    {offset_recv[i] = offset_recv[i - 1] + count_recv[i - 1];}


  OTH_SPLIT_SCOPE(OTH_DOMAIN);
#if !defined(CHIMES)
  const unsigned long long cap_min = s_exch_cap_min;
  if(!any_staged)
    {
      /* Bounded-window non-blocking peer exchange: symmetric shift windows overlap up to
       * shift_window partner transfers concurrently while preserving exact tag/peer matching. Any rare
       * single-pair message exceeding the agreed single-call byte cap falls back to chunked Sendrecv.
       * Reserve the full per-window request bound upfront so push_back can never throw while MPI
       * operations are in flight; fall back to the bounded 128-shift stack array on allocation failure. */
      const size_t max_nb_bytes = (size_t) cap_min;
      int shift_window = (NTask <= 2048) ? NTask : 256;
      std::vector<MPI_Request> reqs_vec;
      try {
          reqs_vec.reserve((size_t) shift_window * 10ULL);
      } catch(const std::bad_alloc &) {
          shift_window = 128;
      }
      MPI_Request stack_reqs[128 * 10];
      int use_vec_reqs = (shift_window > 128) ? 1 : 0;
      int nreqs = 0;
      int any_oversized = 0;

      auto push_req = [&](MPI_Request *&slot_out) {
          if(use_vec_reqs) {
              reqs_vec.push_back(MPI_REQUEST_NULL);
              slot_out = &reqs_vec.back();
          } else {
              stack_reqs[nreqs] = MPI_REQUEST_NULL;
              slot_out = &stack_reqs[nreqs++];
          }
      };
      auto post_irecv = [&](void *buf, size_t bytes, int src, int tag) {
          if(bytes == 0) {return;}
          if(bytes > max_nb_bytes) {any_oversized = 1; return;}
          MPI_Request *rslot = NULL;
          push_req(rslot);
          MPI_Irecv(buf, (int) bytes, MPI_BYTE, src, tag, MPI_COMM_WORLD, rslot);
      };
      auto post_isend = [&](void *buf, size_t bytes, int dst, int tag) {
          if(bytes == 0) {return;}
          if(bytes > max_nb_bytes) {any_oversized = 1; return;}
          MPI_Request *rslot = NULL;
          push_req(rslot);
          MPI_Isend(buf, (int) bytes, MPI_BYTE, dst, tag, MPI_COMM_WORLD, rslot);
      };

      for(int s0 = 1; s0 < NTask; s0 += shift_window)
        {
          const int s1 = (s0 + shift_window < NTask) ? (s0 + shift_window) : NTask;
          const double post_t0 = my_second();
          nreqs = 0;
          reqs_vec.clear();
          for(int sh = s0; sh < s1; sh++)
            {
              const int src = (ThisTask - sh + NTask) % NTask;
              post_irecv(P + offset_recv_gas[src],     (size_t) count_recv_gas[src] * sizeof(struct particle_data), src, TAG_PDATA_GAS);
              post_irecv(CellP + offset_recv_gas[src], (size_t) count_recv_gas[src] * sizeof(struct gas_cell_data), src, TAG_GASDATA);
              post_irecv(Key + offset_recv_gas[src],   (size_t) count_recv_gas[src] * sizeof(peanokey),             src, TAG_KEY_GAS);
              post_irecv(P + offset_recv[src],         (size_t) count_recv[src]     * sizeof(struct particle_data), src, TAG_PDATA);
              post_irecv(Key + offset_recv[src],       (size_t) count_recv[src]     * sizeof(peanokey),             src, TAG_KEY);
            }
          for(int sh = s0; sh < s1; sh++)
            {
              const int dst = (ThisTask + sh) % NTask;
              post_isend(partBuf + offset_gas[dst], (size_t) count_gas[dst] * sizeof(struct particle_data), dst, TAG_PDATA_GAS);
              post_isend(gasBuf + offset_gas[dst],  (size_t) count_gas[dst] * sizeof(struct gas_cell_data), dst, TAG_GASDATA);
              post_isend(keyBuf + offset_gas[dst],  (size_t) count_gas[dst] * sizeof(peanokey),             dst, TAG_KEY_GAS);
              post_isend(partBuf + offset[dst],     (size_t) count[dst]     * sizeof(struct particle_data), dst, TAG_PDATA);
              post_isend(keyBuf + offset[dst],      (size_t) count[dst]     * sizeof(peanokey),             dst, TAG_KEY);
            }
          const double wait_t0 = my_second();
          g_domain_phase_diag.exch_mpi_post += timediff(post_t0, wait_t0);
          if(use_vec_reqs) {
              if(!reqs_vec.empty()) {MPI_Waitall((int) reqs_vec.size(), reqs_vec.data(), MPI_STATUSES_IGNORE);}
          } else {
              if(nreqs > 0) {MPI_Waitall(nreqs, stack_reqs, MPI_STATUSES_IGNORE);}
          }
          g_domain_phase_diag.exch_mpi_wait += timediff(wait_t0, my_second());
        }

      if(any_oversized)
        {
          for(ngrp = 1; ngrp < (1 << PTask); ngrp++)
            {
              target = ThisTask ^ ngrp;
              if(target < NTask)
                {
                  const size_t sg_p = (size_t) count_gas[target] * sizeof(struct particle_data);
                  const size_t rg_p = (size_t) count_recv_gas[target] * sizeof(struct particle_data);
                  if(sg_p > max_nb_bytes || rg_p > max_nb_bytes)
                    {MPI_Sizelimited_Sendrecv(partBuf + offset_gas[target], sg_p > max_nb_bytes ? sg_p : 0, MPI_BYTE, target, TAG_PDATA_GAS,
                                              P + offset_recv_gas[target],   rg_p > max_nb_bytes ? rg_p : 0, MPI_BYTE, target, TAG_PDATA_GAS, MPI_COMM_WORLD, MPI_STATUS_IGNORE);}
                  const size_t sg_c = (size_t) count_gas[target] * sizeof(struct gas_cell_data);
                  const size_t rg_c = (size_t) count_recv_gas[target] * sizeof(struct gas_cell_data);
                  if(sg_c > max_nb_bytes || rg_c > max_nb_bytes)
                    {MPI_Sizelimited_Sendrecv(gasBuf + offset_gas[target],   sg_c > max_nb_bytes ? sg_c : 0, MPI_BYTE, target, TAG_GASDATA,
                                              CellP + offset_recv_gas[target], rg_c > max_nb_bytes ? rg_c : 0, MPI_BYTE, target, TAG_GASDATA, MPI_COMM_WORLD, MPI_STATUS_IGNORE);}
                  const size_t sg_k = (size_t) count_gas[target] * sizeof(peanokey);
                  const size_t rg_k = (size_t) count_recv_gas[target] * sizeof(peanokey);
                  if(sg_k > max_nb_bytes || rg_k > max_nb_bytes)
                    {MPI_Sizelimited_Sendrecv(keyBuf + offset_gas[target], sg_k > max_nb_bytes ? sg_k : 0, MPI_BYTE, target, TAG_KEY_GAS,
                                              Key + offset_recv_gas[target], rg_k > max_nb_bytes ? rg_k : 0, MPI_BYTE, target, TAG_KEY_GAS, MPI_COMM_WORLD, MPI_STATUS_IGNORE);}
                  const size_t so_p = (size_t) count[target] * sizeof(struct particle_data);
                  const size_t ro_p = (size_t) count_recv[target] * sizeof(struct particle_data);
                  if(so_p > max_nb_bytes || ro_p > max_nb_bytes)
                    {MPI_Sizelimited_Sendrecv(partBuf + offset[target], so_p > max_nb_bytes ? so_p : 0, MPI_BYTE, target, TAG_PDATA,
                                              P + offset_recv[target],   ro_p > max_nb_bytes ? ro_p : 0, MPI_BYTE, target, TAG_PDATA, MPI_COMM_WORLD, MPI_STATUS_IGNORE);}
                  const size_t so_k = (size_t) count[target] * sizeof(peanokey);
                  const size_t ro_k = (size_t) count_recv[target] * sizeof(peanokey);
                  if(so_k > max_nb_bytes || ro_k > max_nb_bytes)
                    {MPI_Sizelimited_Sendrecv(keyBuf + offset[target], so_k > max_nb_bytes ? so_k : 0, MPI_BYTE, target, TAG_KEY,
                                              Key + offset_recv[target], ro_k > max_nb_bytes ? ro_k : 0, MPI_BYTE, target, TAG_KEY, MPI_COMM_WORLD, MPI_STATUS_IGNORE);}
                }
            }
        }
    }
  else
#endif
  for(ngrp = 1; ngrp < (1 << PTask); ngrp++)
    {
      target = ThisTask ^ ngrp;

      if(target < NTask)
	{
	  if(count_gas[target] > 0 || count_recv_gas[target] > 0)
	    {
            MPI_Sendrecv_into_particle_storage(partBuf + offset_gas[target], count_gas[target] * sizeof(struct particle_data),
			   MPI_BYTE, target, TAG_PDATA_GAS,
			   P + offset_recv_gas[target], count_recv_gas[target] * sizeof(struct particle_data),
			   MPI_BYTE, target, TAG_PDATA_GAS, MPI_COMM_WORLD, MPI_STATUS_IGNORE, 1);

            MPI_Sendrecv_into_particle_storage(gasBuf + offset_gas[target], count_gas[target] * sizeof(struct gas_cell_data),
			   MPI_BYTE, target, TAG_GASDATA,
			   CellP + offset_recv_gas[target],
			   count_recv_gas[target] * sizeof(struct gas_cell_data), MPI_BYTE, target,
			   TAG_GASDATA, MPI_COMM_WORLD, MPI_STATUS_IGNORE, 1);
#ifdef CHIMES 
            MPI_Sizelimited_Sendrecv(gasChimesBuf + offset_gas[target], count_gas[target] * sizeof(struct gasVariables),
			   MPI_BYTE, target, TAG_CHIMESDATA, ChimesGasVars + offset_recv_gas[target],
			   count_recv_gas[target] * sizeof(struct gasVariables), MPI_BYTE, target,
			   TAG_CHIMESDATA, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

#ifdef CHIMES_USE_DOUBLE_PRECISION
            MPI_Sizelimited_Sendrecv(gasAbundancesBuf + (offset_gas[target] * ChimesGlobalVars.totalNumberOfSpecies),
			   count_gas[target] * ChimesGlobalVars.totalNumberOfSpecies, MPI_DOUBLE, target, TAG_ABUNDATA, 
			   gasAbundancesRecvBuf + ((offset_recv_gas[target] - offset_recv_gas[0]) * ChimesGlobalVars.totalNumberOfSpecies),
			   count_recv_gas[target] * ChimesGlobalVars.totalNumberOfSpecies, MPI_DOUBLE, target, 
			   TAG_ABUNDATA, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
#else 
            MPI_Sizelimited_Sendrecv(gasAbundancesBuf + (offset_gas[target] * ChimesGlobalVars.totalNumberOfSpecies),
			   count_gas[target] * ChimesGlobalVars.totalNumberOfSpecies, MPI_FLOAT, target, TAG_ABUNDATA, 
			   gasAbundancesRecvBuf + ((offset_recv_gas[target] - offset_recv_gas[0]) * ChimesGlobalVars.totalNumberOfSpecies),
			   count_recv_gas[target] * ChimesGlobalVars.totalNumberOfSpecies, MPI_FLOAT, target, 
			   TAG_ABUNDATA, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
#endif 
#endif 

            MPI_Sizelimited_Sendrecv(keyBuf + offset_gas[target], count_gas[target] * sizeof(peanokey),
			   MPI_BYTE, target, TAG_KEY_GAS,
			   Key + offset_recv_gas[target], count_recv_gas[target] * sizeof(peanokey),
			   MPI_BYTE, target, TAG_KEY_GAS, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
	    }


	  if(count[target] > 0 || count_recv[target] > 0)
	    {
	      /* Use the chunking wrapper — fire_m11i with ~6M non-gas parts/rank
	       * × sizeof(struct particle_data)~400 B exceeds int_max for the
	       * MPI_Sendrecv byte count. The gas branch above already uses this
	       * wrapper for the same reason. */
	      MPI_Sendrecv_into_particle_storage(partBuf + offset[target], count[target] * sizeof(struct particle_data),
			   MPI_BYTE, target, TAG_PDATA,
			   P + offset_recv[target], count_recv[target] * sizeof(struct particle_data),
			   MPI_BYTE, target, TAG_PDATA, MPI_COMM_WORLD, MPI_STATUS_IGNORE, 1);

	      MPI_Sizelimited_Sendrecv(keyBuf + offset[target], count[target] * sizeof(peanokey),
			   MPI_BYTE, target, TAG_KEY,
			   Key + offset_recv[target], count_recv[target] * sizeof(peanokey),
			   MPI_BYTE, target, TAG_KEY, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
	    }
	}
    }

#ifdef CHIMES 
  /* Loop through received gas cells and read in abundances from the buffer. */ 
  for (target = 0; target < NTask; target++)
    {
      if(count_recv_gas[target] > 0)
	{
	  for (i = 0; i < count_recv_gas[target]; i++)
	    {
	      allocate_gas_abundances_memory(&(ChimesGasVars[offset_recv_gas[target] + i]), &ChimesGlobalVars); 
	      for (abunIndex = 0; abunIndex < ChimesGlobalVars.totalNumberOfSpecies; abunIndex++)
          {ChimesGasVars[offset_recv_gas[target] + i].abundances[abunIndex] = gasAbundancesRecvBuf[((offset_recv_gas[target] - offset_recv_gas[0] + i) * ChimesGlobalVars.totalNumberOfSpecies) + abunIndex];}
	    }
	}
    }
#endif 

#ifdef GALSF_RESOLVEDISM_RECORDS
  single_star_xfer_finish(ssx, P, offset_recv, count_recv); /* the star records, after the particles on either exchange path (non-blocking or the blocking fallback) */
#endif
  OTH_SPLIT_FINISH();
  g_domain_phase_diag.exch_mpi += timediff(exch_mpi_t0, my_second());
  const double exch_post_t0 = my_second();
  NumPart += count_get;
  N_gas += count_get_gas;
  if(prefetch_info)
    {
      prefetch_info->gpu_survived = gpu_survived;
      prefetch_info->gas_start = (int) offset_recv_gas[0];
      prefetch_info->gas_count = (int) count_get_gas;
      prefetch_info->other_start = (int) offset_recv[0];
      prefetch_info->other_count = (int) (count_get - count_get_gas);
    }
  domain_particle_leaf_invalidate();
  domain_dest_forget();   /* the particle slots moved */


  /* Defensive post-exchange occupancy checks. The predictive caller guard
   * (domain:exchange_capacity) already prevents reaching domain_exchange() with an
   * overflow, so these should be unreachable; kept as soft belt-and-suspenders, drained
   * at the caller's post-exchange poll. */
  if(NumPart > All.MaxPart)
    {
      printf("Task=%d NumPart=%d All.MaxPart=%d\n", ThisTask, NumPart, All.MaxPart);
      endrun(90000090);
    }

  if(N_gas > All.MaxPartGas) {endrun(90000091);}


  myfree(keyBuf);
#ifdef CHIMES 
  myfree(gasAbundancesRecvBuf);
  myfree(gasAbundancesBuf);
  myfree(gasChimesBuf);
#endif 
  if(!part_gas_pinned)
    {
      myfree(gasBuf);
      myfree(partBuf);
    }


  myfree(offset_recv_gas);
  myfree(offset_recv);
  myfree(count_recv_gas);
  myfree(count_recv);

  myfree(offset_gas);
  myfree(offset);
  myfree(count_gas);
  myfree(count);
  g_domain_phase_diag.exch_post += timediff(exch_post_t0, my_second());
  g_domain_phase_diag.exch += timediff(domain_exchange_t0, my_second());
}

void domain_exchange(void)
{
  domain_exchange_with_prefetch(NULL);
}



void domain_findSplit_work_balanced(int ncpu, int ndomain)
{
  const double fresh_t0 = my_second();
  int i, start, end;
  double work, workavg, work_before, workavg_before;
  double fac_work, fac_load, fac_workgas, fac_grav_band;
  int n_grav_split;
  domain_work_split_factors(ndomain, fac_work, fac_load, fac_workgas, fac_grav_band, n_grav_split);

  workavg = 1.0 / ncpu;

  work_before = workavg_before = 0;

  start = 0;

  for(i = 0; i < ncpu; i++)
    {
      work = 0;
      end = start;

      work += domain_leaf_split_weight(end, ndomain, fac_work, fac_load, fac_workgas, fac_grav_band, n_grav_split);
      while((work + work_before < workavg + workavg_before) || (i == ncpu - 1 && end < ndomain - 1))
	{
	  if((ndomain - end) > (ncpu - i))
	    {end++;}
	  else
	    {break;}

	  work += domain_leaf_split_weight(end, ndomain, fac_work, fac_load, fac_workgas, fac_grav_band, n_grav_split);
	}

      DomainStartList[i] = start;
      DomainEndList[i] = end;

      work_before += work;
      workavg_before += workavg;
      start = end + 1;
    }
  g_domain_phase_diag.fresh_s += timediff(fresh_t0, my_second());
}

static struct domain_segments_data
{
  int task, start, end;
  double work;
  double load;
  double load_activegas;
  double load_gas;         /* gas particle count for memory constraint */
  double normalized_load;
#if (DOMAIN_TIMEBINS == 1)
  double bin_GravCost[TIMEBINS];   /* per-timebin gravity cost for this segment */
  double bin_HydroCost[TIMEBINS];  /* per-timebin hydro cost for this segment */
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
  double work_subcycle[DOMAIN_MAX_SUBCYCLE_BANDS]; /* s>0 transport subcycle work per cumulative band for this segment */
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
  double work_cooling[DOMAIN_MAX_COOLING_BANDS];   /* cooling work per cumulative band for this segment */
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
  double work_grav[DOMAIN_MAX_GRAV_BANDS];         /* gravity work per cumulative band for this segment */
#endif
}
 *domainAssign;


/* One balance queue: flat indexed binary min-heap of tasks that can still take a segment,
   ordered by (value, stamp) lowest first — bit-exact equivalent of std::set<balance_queue_entry>
   with zero per-mutation heap allocations and contiguous L1-resident storage. */
struct balance_queue_entry
{
  double value;
  long long stamp;
  int task;
};
static inline bool balance_queue_less(const balance_queue_entry &a, const balance_queue_entry &b)
{
  if(a.value != b.value) {return a.value < b.value;}
  return a.stamp < b.stamp;
}
struct DomainBalanceHeap
{
  std::vector<balance_queue_entry> heap;
  std::vector<int> pos;
  void init_zero(int ntask)
  {
    heap.resize((size_t)ntask);
    pos.resize((size_t)ntask);
    for(int ta = 0; ta < ntask; ta++) {
      heap[(size_t)ta] = {0.0, (long long)ta, ta};
      pos[(size_t)ta] = ta;
    }
  }
  inline void swap_idx(int i, int j)
  {
    balance_queue_entry tmp = heap[(size_t)i];
    heap[(size_t)i] = heap[(size_t)j];
    heap[(size_t)j] = tmp;
    pos[(size_t)heap[(size_t)i].task] = i;
    pos[(size_t)heap[(size_t)j].task] = j;
  }
  inline void sift_up(int i)
  {
    while(i > 0) {
      int p = (i - 1) >> 1;
      if(!balance_queue_less(heap[(size_t)i], heap[(size_t)p])) {break;}
      swap_idx(i, p);
      i = p;
    }
  }
  inline void sift_down(int i)
  {
    const int n = (int)heap.size();
    for(;;) {
      int l = (i << 1) + 1;
      if(l >= n) {break;}
      int best = (l + 1 < n && balance_queue_less(heap[(size_t)(l + 1)], heap[(size_t)l])) ? (l + 1) : l;
      if(!balance_queue_less(heap[(size_t)best], heap[(size_t)i])) {break;}
      swap_idx(i, best);
      i = best;
    }
  }
  inline void update_or_erase(int task, double new_val, long long new_stamp, bool keep)
  {
    int idx = pos[(size_t)task];
    if(idx < 0) {return;}
    if(keep) {
      heap[(size_t)idx].value = new_val;
      heap[(size_t)idx].stamp = new_stamp;
      sift_up(idx);
      sift_down(pos[(size_t)task]);
    } else {
      int last = (int)heap.size() - 1;
      if(idx != last) {
        heap[(size_t)idx] = heap[(size_t)last];
        pos[(size_t)heap[(size_t)idx].task] = idx;
      }
      heap.pop_back();
      pos[(size_t)task] = -1;
      if(idx < (int)heap.size()) {
        sift_up(idx);
        sift_down(pos[(size_t)heap[(size_t)idx].task]);
      }
    }
  }
};

struct tasklist_data
{
  double work;
  double load;
  double load_activegas;
  double load_gas;         /* gas particle count for memory constraint */
  int count;
#if (DOMAIN_TIMEBINS == 1)
  double bin_GravCost[TIMEBINS];   /* per-timebin gravity cost accumulated on this task */
  double bin_HydroCost[TIMEBINS];  /* per-timebin hydro cost accumulated on this task */
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
  double work_subcycle[DOMAIN_MAX_SUBCYCLE_BANDS]; /* s>0 transport subcycle work per cumulative band accumulated on this task */
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
  double work_cooling[DOMAIN_MAX_COOLING_BANDS];   /* cooling work per cumulative band accumulated on this task */
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
  double work_grav[DOMAIN_MAX_GRAV_BANDS];         /* gravity work per cumulative band accumulated on this task */
#endif
}
 *tasklist;

int domain_sort_task(const void *a, const void *b)
{
  if(((struct domain_segments_data *) a)->task < (((struct domain_segments_data *) b)->task)) {return -1;}
  if(((struct domain_segments_data *) a)->task > (((struct domain_segments_data *) b)->task)) {return +1;}
  return 0;
}

int domain_sort_load(const void *a, const void *b)
{
  if(((struct domain_segments_data *) a)->normalized_load >
     (((struct domain_segments_data *) b)->normalized_load)) {return -1;}
  if(((struct domain_segments_data *) a)->normalized_load <
     (((struct domain_segments_data *) b)->normalized_load)) {return +1;}
  return 0;
}

void domain_assign_load_or_work_balanced(int mode, int multipledomains)
{
    domain_assign_load_or_work_balanced_impl(mode, multipledomains, 0.0);
}

static void domain_assign_load_or_work_balanced_impl(int mode, int multipledomains, double floor_stop_ratio)
{
  g_domain_assign_stopped_early = 0;
  double target_work_balance, target_load_balance, target_load_activegas_balance, target_load_gas_balance;
  double value, target_max_balance, best_balance;
  double tot_work, tot_load, tot_loadactivegas, tot_loadgas;


  int best_queue, target;
  int i, n, q, ta;

  /* memory limits: reject assignments that would push a rank above this fraction of max capacity */
  double max_load_per_task = DOMAIN_MEMORY_SAFETY_FRACTION * DomainMaxPartLocal;
  double max_gasload_per_task = DOMAIN_MEMORY_SAFETY_FRACTION * DomainMaxGasLocal;

  domain_assigned_objective = -1;
  domainAssign = (struct domain_segments_data *) mymalloc("domainAssign",
							  multipledomains * NTask *
							  sizeof(struct domain_segments_data));

  tasklist = (struct tasklist_data *) mymalloc("tasklist", NTask * sizeof(struct tasklist_data));

#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
  const int n_sub_bands = (domainWorkSubcycle != NULL && SubcycleWorkTotal > 0.0) ? g_subcycle_bands_filled : 0;
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
  const int n_cool_bands = (domainWorkCooling != NULL && CoolingWorkActive && CoolingWorkTotal > 0.0) ? g_cooling_bands_filled : 0;
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
  const int n_grav_bands = (domainWorkGravBins != NULL && GravBandsActive && GravBandWorkTotal > 0.0) ? g_grav_bands_filled : 0;
#endif

  for(ta = 0; ta < NTask; ta++)
    {
      tasklist[ta].work = 0;
      tasklist[ta].load = 0;
      tasklist[ta].load_activegas = 0;
      tasklist[ta].load_gas = 0;
      tasklist[ta].count = 0;
#if (DOMAIN_TIMEBINS == 1)
      for(int k = 0; k < NumTimeBinsToBeBalanced; k++) {tasklist[ta].bin_GravCost[k] = 0; tasklist[ta].bin_HydroCost[k] = 0;}
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
      for(int b = 0; b < DOMAIN_MAX_SUBCYCLE_BANDS; b++) {tasklist[ta].work_subcycle[b] = 0.0;}
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
      for(int b = 0; b < DOMAIN_MAX_COOLING_BANDS; b++) {tasklist[ta].work_cooling[b] = 0.0;}
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
      for(int b = 0; b < DOMAIN_MAX_GRAV_BANDS; b++) {tasklist[ta].work_grav[b] = 0.0;}
#endif
    }

  tot_work = 0;
  tot_load = 0;
  tot_loadactivegas = 0;
  tot_loadgas = 0;
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
  double tot_worksubcycle[DOMAIN_MAX_SUBCYCLE_BANDS];
  for(int b = 0; b < DOMAIN_MAX_SUBCYCLE_BANDS; b++) {tot_worksubcycle[b] = 0.0;}
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
  double tot_workcooling[DOMAIN_MAX_COOLING_BANDS];
  for(int b = 0; b < DOMAIN_MAX_COOLING_BANDS; b++) {tot_workcooling[b] = 0.0;}
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
  double tot_workgrav[DOMAIN_MAX_GRAV_BANDS];
  for(int b = 0; b < DOMAIN_MAX_GRAV_BANDS; b++) {tot_workgrav[b] = 0.0;}
#endif

#if (DOMAIN_TIMEBINS == 1)
  /* Per-timebin cost totals for normalization during imbalance evaluation */
  double tot_binGravCost[TIMEBINS], tot_binHydroCost[TIMEBINS];
  for(int k = 0; k < NumTimeBinsToBeBalanced; k++) {tot_binGravCost[k] = 0; tot_binHydroCost[k] = 0;}
#endif

  const int n_seg_assign = multipledomains * NTask;
#ifdef _OPENMP
#if (DOMAIN_TIMEBINS == 1)
  const long long seg_acc_work = (long long) NTopleaves * (long long) (4 + 2 * NumTimeBinsToBeBalanced);
#else
  const long long seg_acc_work = (long long) NTopleaves * 4LL;
#endif
  const int seg_acc_threaded = gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, seg_acc_work);
#pragma omp parallel for schedule(static) if(seg_acc_threaded && n_seg_assign > 1)
#endif
  for(int ns = 0; ns < n_seg_assign; ns++)
    {
      const int s_start = DomainStartList[ns];
      const int s_end   = DomainEndList[ns];
      domainAssign[ns].start = s_start;
      domainAssign[ns].end   = s_end;
      double s_work = 0.0, s_load = 0.0, s_ag = 0.0, s_gas = 0.0;
      for(int ii = s_start; ii <= s_end; ii++)
	{
	  s_work += domainWork[ii];
	  s_load += domainCount[ii];
	  s_ag   += domainWorkGas[ii];
	  s_gas  += domainCountGas[ii];
	}
      domainAssign[ns].work           = s_work;
      domainAssign[ns].load           = s_load;
      domainAssign[ns].load_activegas = s_ag;
      domainAssign[ns].load_gas       = s_gas;
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
      for(int b = 0; b < n_sub_bands; b++)
        {
          const float *sub_row = domainWorkSubcycle + (size_t) b * (size_t) NTopleaves;
          double s_sub = 0.0;
          for(int ii = s_start; ii <= s_end; ii++) {s_sub += sub_row[ii];}
          domainAssign[ns].work_subcycle[b] = s_sub;
        }
      for(int b = n_sub_bands; b < DOMAIN_MAX_SUBCYCLE_BANDS; b++) {domainAssign[ns].work_subcycle[b] = 0.0;}
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
      for(int b = 0; b < n_cool_bands; b++)
        {
          const float *cool_row = domainWorkCooling + (size_t) b * (size_t) NTopleaves;
          double s_cool = 0.0;
          for(int ii = s_start; ii <= s_end; ii++) {s_cool += cool_row[ii];}
          domainAssign[ns].work_cooling[b] = s_cool;
        }
      for(int b = n_cool_bands; b < DOMAIN_MAX_COOLING_BANDS; b++) {domainAssign[ns].work_cooling[b] = 0.0;}
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
      for(int b = 0; b < n_grav_bands; b++)
        {
          const float *grav_row = domainWorkGravBins + (size_t) b * (size_t) NTopleaves;
          double s_grav = 0.0;
          for(int ii = s_start; ii <= s_end; ii++) {s_grav += grav_row[ii];}
          domainAssign[ns].work_grav[b] = s_grav;
        }
      for(int b = n_grav_bands; b < DOMAIN_MAX_GRAV_BANDS; b++) {domainAssign[ns].work_grav[b] = 0.0;}
#endif
#if (DOMAIN_TIMEBINS == 1)
      /* Loop k outer, ii inner so domainBinGravCost/domainBinHydroCost reads are unit-stride sequential. */
      for(int k = 0; k < NumTimeBinsToBeBalanced; k++)
	{
	  const float *bg_row = domainBinGravCost  + (size_t) k * (size_t) NTopleaves;
	  const float *bh_row = domainBinHydroCost + (size_t) k * (size_t) NTopleaves;
	  double sg = 0.0, sh = 0.0;
	  for(int ii = s_start; ii <= s_end; ii++)
	    {
	      sg += bg_row[ii];
	      sh += bh_row[ii];
	    }
	  domainAssign[ns].bin_GravCost[k]  = sg;
	  domainAssign[ns].bin_HydroCost[k] = sh;
	}
#endif
    }

  /* Deterministic ascending-segment reduction preserves bit-exact totals across all ranks. */
  for(n = 0; n < n_seg_assign; n++)
    {
      tot_work += domainAssign[n].work;
      tot_load += domainAssign[n].load;
      tot_loadactivegas += domainAssign[n].load_activegas;
      tot_loadgas += domainAssign[n].load_gas;
#if (DOMAIN_TIMEBINS == 1)
      for(int k = 0; k < NumTimeBinsToBeBalanced; k++) {
          tot_binGravCost[k] += domainAssign[n].bin_GravCost[k];
          tot_binHydroCost[k] += domainAssign[n].bin_HydroCost[k];
      }
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
      for(int b = 0; b < n_sub_bands; b++) {tot_worksubcycle[b] += domainAssign[n].work_subcycle[b];}
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
      for(int b = 0; b < n_cool_bands; b++) {tot_workcooling[b] += domainAssign[n].work_cooling[b];}
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
      for(int b = 0; b < n_grav_bands; b++) {tot_workgrav[b] += domainAssign[n].work_grav[b];}
#endif
    }

  for(n = 0; n < multipledomains * NTask; n++)
    {
        if(mode==1) {
            domainAssign[n].normalized_load = domainAssign[n].work / (tot_work + 1.0e-30) + domainAssign[n].load_activegas / (tot_loadactivegas + 1.0e-30);
        } else {
            domainAssign[n].normalized_load = domainAssign[n].load / (tot_load + 1.0e-30);
        }
    }

  qsort(domainAssign, multipledomains * NTask, sizeof(struct domain_segments_data), domain_sort_load);

  /* initialize queues (4 flat indexed min-heaps: work, load, active gas, gas memory), every task at zero in task order */
  std::vector<DomainBalanceHeap> queues(N_DOMAINDECOMP_QUEUES);
  for(q = 0; q < N_DOMAINDECOMP_QUEUES; q++) {queues[q].init_zero(NTask);}
  long long queue_stamp = (long long)NTask;

  /* The task a segment goes to from one queue: its least-loaded task (heap[0]), or under the memory cap the
     minimum-(value,stamp) live task the segment fits on (returning heap[0] when none fits, accepting overload
     rather than stopping). Comparing keys before reading tasklist avoids unnecessary cache misses on the rare
     cap-bound fallback while preserving exact std::set traversal order. */
  auto queue_target = [&](int qq, int seg) -> int {
      const auto &h = queues[qq].heap;
      const int chosen = h[0].task;
      if(mode == 1 && (tasklist[chosen].load + domainAssign[seg].load > max_load_per_task || tasklist[chosen].load_gas + domainAssign[seg].load_gas > max_gasload_per_task))
        {
          const int sz = (int)h.size();
          int best_t = -1;
          balance_queue_entry best_e = {0.0, 0, -1};
          for(int idx = 1; idx < sz; idx++)
            {
              const balance_queue_entry &e = h[(size_t)idx];
              if(best_t >= 0 && !balance_queue_less(e, best_e)) {continue;}
              const int t = e.task;
              if(tasklist[t].load + domainAssign[seg].load <= max_load_per_task && tasklist[t].load_gas + domainAssign[seg].load_gas <= max_gasload_per_task)
                {
                  best_t = t;
                  best_e = e;
                }
            }
          if(best_t >= 0) {return best_t;}
        }
      return chosen;
  };

  for(n = 0; n < multipledomains * NTask; n++)
    {
      /* need to decide, which of the tasks that has the lowest load in one of the queues is best */
      for(q = 0, best_balance = 1.0e30, best_queue = 0; q < N_DOMAINDECOMP_QUEUES; q++)
	{
	  target = queue_target(q, n);

	  target_work_balance = (domainAssign[n].work + tasklist[target].work) / (tot_work + 1.0e-30);
	  target_load_balance = (domainAssign[n].load + tasklist[target].load) / (tot_load + 1.0e-30);
	  target_load_activegas_balance = (domainAssign[n].load_activegas + tasklist[target].load_activegas) / (tot_loadactivegas + 1.0e-30);
	  target_load_gas_balance = (domainAssign[n].load_gas + tasklist[target].load_gas) / (tot_loadgas + 1.0e-30);

        if(mode==1) {
            target_max_balance = target_work_balance;
            if(target_max_balance < target_load_balance) {target_max_balance = target_load_balance;}
            if(target_max_balance < target_load_activegas_balance) {target_max_balance = target_load_activegas_balance;}
            if(target_max_balance < target_load_gas_balance) {target_max_balance = target_load_gas_balance;}
#if (DOMAIN_TIMEBINS == 1)
            /* Also check per-timebin cost imbalance: the assignment must balance
               each timebin individually, not just the composite cost */
            for(int k = 0; k < NumTimeBinsToBeBalanced; k++) {
                double bg = (domainAssign[n].bin_GravCost[k] + tasklist[target].bin_GravCost[k]) / (tot_binGravCost[k] + 1.0e-30);
                double bh = (domainAssign[n].bin_HydroCost[k] + tasklist[target].bin_HydroCost[k]) / (tot_binHydroCost[k] + 1.0e-30);
                if(bg > target_max_balance) {target_max_balance = bg;}
                if(bh > target_max_balance) {target_max_balance = bh;}
            }
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
            for(int b = 0; b < n_sub_bands; b++) {
                if(tot_worksubcycle[b] > 0.0) {
                    double bsub = (domainAssign[n].work_subcycle[b] + tasklist[target].work_subcycle[b]) / (tot_worksubcycle[b] + 1.0e-30);
                    if(bsub > target_max_balance) {target_max_balance = bsub;}
                }
            }
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
            for(int b = 0; b < n_cool_bands; b++) {
                if(tot_workcooling[b] > 0.0) {
                    double bcool = (domainAssign[n].work_cooling[b] + tasklist[target].work_cooling[b]) / (tot_workcooling[b] + 1.0e-30);
                    if(bcool > target_max_balance) {target_max_balance = bcool;}
                }
            }
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
            for(int b = 0; b < n_grav_bands; b++) {
                if(tot_workgrav[b] > 0.0) {
                    double bgrav = (domainAssign[n].work_grav[b] + tasklist[target].work_grav[b]) / (tot_workgrav[b] + 1.0e-30);
                    if(bgrav > target_max_balance) {target_max_balance = bgrav;}
                }
            }
#endif
        } else {
            target_max_balance = target_load_balance;
        }

	  if(target_max_balance < best_balance)
	    {
	      best_balance = target_max_balance;
	      best_queue = q;
	    }
	}

      /* Now we know the best queue, and hence the best target task. Assign this piece to this task */
      target = queue_target(best_queue, n);

      domainAssign[n].task = target;
      tasklist[target].work += domainAssign[n].work;
      tasklist[target].load += domainAssign[n].load;
      tasklist[target].load_activegas += domainAssign[n].load_activegas;
      tasklist[target].load_gas += domainAssign[n].load_gas;
#if (DOMAIN_TIMEBINS == 1)
      for(int k = 0; k < NumTimeBinsToBeBalanced; k++) {
          tasklist[target].bin_GravCost[k] += domainAssign[n].bin_GravCost[k];
          tasklist[target].bin_HydroCost[k] += domainAssign[n].bin_HydroCost[k];
      }
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
      for(int b = 0; b < n_sub_bands; b++) {
          tasklist[target].work_subcycle[b] += domainAssign[n].work_subcycle[b];
      }
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
      for(int b = 0; b < n_cool_bands; b++) {
          tasklist[target].work_cooling[b] += domainAssign[n].work_cooling[b];
      }
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
      for(int b = 0; b < n_grav_bands; b++) {
          tasklist[target].work_grav[b] += domainAssign[n].work_grav[b];
      }
#endif
      tasklist[target].count++;

      /* re-file 'target' in every queue at its new totals, behind any task already at the same total; a task with no room left
         for another segment leaves the queues */
      for(q = 0; q < N_DOMAINDECOMP_QUEUES; q++)
	{
	  switch (q)
	    {
	    case 0:
	      value = tasklist[target].work;
	      break;
	    case 1:
	      value = tasklist[target].load;
	      break;
	    case 2:
	      value = tasklist[target].load_activegas;
	      break;
	    case 3:
	      value = tasklist[target].load_gas;
	      break;
	    default:
	      value = 0;
	      break;
	    }
	  queues[q].update_or_erase(target, value, queue_stamp, tasklist[target].count < multipledomains);
	}
      queue_stamp++;
    }

  /* Iterative refinement (Gadget-4 approach): try random swaps of two segments between tasks, and keep a swap when it
     lowers the objective.  Every balanced quantity has a floor no assignment can go below, an even split or the share of
     its largest single segment, and a task's score on it is the fraction of the avoidable imbalance it still carries,
     (share - floor) / (1 - floor), zero at or below the floor and zero when one segment holds all of it.  The objective is
     the largest score of any task on any quantity: a quantity that cannot be divided does not pin it, and while every
     floor is the even split it ranks assignments exactly as the largest share does.  A swap changes only its two tasks,
     so it is scored from those two plus the largest score held by a task outside the pair: each task's own largest score
     is cached, with the three tasks holding the largest of them.  A swap that leaves the task holding the objective
     untouched cannot lower it, so it is rejected without being scored.  A swap may not take a task over its memory cap,
     nor further over it.  The search stops once no task carries any avoidable imbalance. */
  if(mode == 1 && multipledomains * NTask > 1 && NTask > 1)
  {
      const double refine_t0 = my_second();
      int nswaps_accepted = 0;
      long long iterations_done = 0;
      const int n_segments = multipledomains * NTask;
      /* Target swaps directly at top[0] (the task holding the objective): uniform sampling of
         (s1, s2) over n_segments rejects (1 - 2/NTask) (~99.8% at NTask=1024) of attempts before
         scoring, yielding ~400*multipledomains actual top[0] proposals out of 200*n_segments.
         Direct top[0] sampling evaluates up to 800*multipledomains (2x more active proposals!)
         in O(multipledomains) time with identical determinism across all ranks. */
      const long long max_iterations = (800LL * multipledomains > 8192LL) ? (800LL * multipledomains) : 8192LL;
      const long long max_stale      = (400LL * multipledomains > 4096LL) ? (400LL * multipledomains) : 4096LL;
      /* deterministic 64-bit generator, drawn from its high bits so every segment index is reachable however many there are */
      unsigned long long seed = 42ULL + (unsigned long long) NTask;
      auto next_rand_u64 = [&]() -> unsigned long long {seed = seed * 6364136223846793005ULL + 1442695040888963407ULL; return (seed >> 33);};
      auto random_segment = [&]() -> int {return (int) (next_rand_u64() % (unsigned long long) n_segments);};

      /* Maintain per-task segment lists (compact O(n_segments) ints) for O(1) top[0] selection & swap update. */
      std::vector<int> task_nseg(NTask, 0), task_off(NTask + 1, 0), task_segs(n_segments, 0), seg_pos(n_segments, 0);
      for(int s = 0; s < n_segments; s++) {task_nseg[domainAssign[s].task]++;}
      for(int t = 0; t < NTask; t++) {task_off[t + 1] = task_off[t] + task_nseg[t];}
      {
          std::vector<int> cur(task_off.begin(), task_off.begin() + NTask);
          for(int s = 0; s < n_segments; s++) {
              int t = domainAssign[s].task;
              int p = cur[t]++ - task_off[t];
              task_segs[task_off[t] + p] = s;
              seg_pos[s] = p;
          }
      }

      /* the balanced quantities: work, particles, active-gas work, gas cells, per balanced timebin gravity and hydro, and s>0 subcycle work */
#if (DOMAIN_TIMEBINS == 1)
      const int base_quantities = 4 + 2 * NumTimeBinsToBeBalanced;
#else
      const int base_quantities = 4;
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
      int n_sub_q = 0;
      for(int b = 0; b < n_sub_bands; b++) {if(tot_worksubcycle[b] > 0.0) {n_sub_q = n_sub_bands; break;}}
#else
      const int n_sub_q = 0;
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
      int n_cool_q = 0;
      for(int b = 0; b < n_cool_bands; b++) {if(tot_workcooling[b] > 0.0) {n_cool_q = n_cool_bands; break;}}
#else
      const int n_cool_q = 0;
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
      int n_grav_q = 0;
      for(int b = 0; b < n_grav_bands; b++) {if(tot_workgrav[b] > 0.0) {n_grav_q = n_grav_bands; break;}}
#else
      const int n_grav_q = 0;
#endif
      const int n_quantities = base_quantities + n_sub_q + n_cool_q + n_grav_q;
      auto segment_value = [&](int s, int q) -> double {
          switch(q) {case 0: return domainAssign[s].work; case 1: return domainAssign[s].load; case 2: return domainAssign[s].load_activegas; case 3: return domainAssign[s].load_gas;}
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
          if(n_sub_q > 0 && q >= base_quantities && q < base_quantities + n_sub_q) {return domainAssign[s].work_subcycle[q - base_quantities];}
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
          if(n_cool_q > 0 && q >= base_quantities + n_sub_q && q < base_quantities + n_sub_q + n_cool_q) {return domainAssign[s].work_cooling[q - (base_quantities + n_sub_q)];}
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
          if(n_grav_q > 0 && q >= base_quantities + n_sub_q + n_cool_q && q < base_quantities + n_sub_q + n_cool_q + n_grav_q) {return domainAssign[s].work_grav[q - (base_quantities + n_sub_q + n_cool_q)];}
#endif
#if (DOMAIN_TIMEBINS == 1)
          return ((q - 4) % 2 == 0) ? domainAssign[s].bin_GravCost[(q - 4) / 2] : domainAssign[s].bin_HydroCost[(q - 4) / 2];
#else
          return 0;
#endif
      };
      auto task_value = [&](int t, int q) -> double {
          switch(q) {case 0: return tasklist[t].work; case 1: return tasklist[t].load; case 2: return tasklist[t].load_activegas; case 3: return tasklist[t].load_gas;}
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
          if(n_sub_q > 0 && q >= base_quantities && q < base_quantities + n_sub_q) {return tasklist[t].work_subcycle[q - base_quantities];}
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
          if(n_cool_q > 0 && q >= base_quantities + n_sub_q && q < base_quantities + n_sub_q + n_cool_q) {return tasklist[t].work_cooling[q - (base_quantities + n_sub_q)];}
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
          if(n_grav_q > 0 && q >= base_quantities + n_sub_q + n_cool_q && q < base_quantities + n_sub_q + n_cool_q + n_grav_q) {return tasklist[t].work_grav[q - (base_quantities + n_sub_q + n_cool_q)];}
#endif
#if (DOMAIN_TIMEBINS == 1)
          return ((q - 4) % 2 == 0) ? tasklist[t].bin_GravCost[(q - 4) / 2] : tasklist[t].bin_HydroCost[(q - 4) / 2];
#else
          return 0;
#endif
      };
      /* Optional flat contiguous [n_segments x n_quantities] and [NTask x n_quantities] views
       * eliminate switch dispatch and struct-stride misses inside the swap loop (bit-exact with
       * segment_value/task_value; falls back locally to struct-backed scoring on std::bad_alloc so
       * allocation pressure never terminates a rank). */
      std::vector<double> seg_q;
      std::vector<double> task_q;
      bool use_flat_q = true;
      try
      {
          seg_q.resize((size_t) n_segments * (size_t) n_quantities);
          task_q.resize((size_t) NTask * (size_t) n_quantities);
      }
      catch(const std::bad_alloc &)
      {
          use_flat_q = false;
          std::vector<double>().swap(seg_q);
          std::vector<double>().swap(task_q);
      }
      if(use_flat_q)
      {
          for(int s = 0; s < n_segments; s++)
          {
              double *sq = &seg_q[(size_t) s * (size_t) n_quantities];
              for(int q = 0; q < n_quantities; q++) {sq[q] = segment_value(s, q);}
          }
          for(int t = 0; t < NTask; t++)
          {
              double *tq = &task_q[(size_t) t * (size_t) n_quantities];
              for(int q = 0; q < n_quantities; q++) {tq[q] = task_value(t, q);}
          }
      }

      std::vector<double> quantity_total(n_quantities), quantity_floor(n_quantities, 1.0 / NTask);
      quantity_total[0] = tot_work; quantity_total[1] = tot_load; quantity_total[2] = tot_loadactivegas; quantity_total[3] = tot_loadgas;
#if (DOMAIN_TIMEBINS == 1)
      for(int k = 0; k < NumTimeBinsToBeBalanced; k++) {quantity_total[4 + 2 * k] = tot_binGravCost[k]; quantity_total[5 + 2 * k] = tot_binHydroCost[k];}
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
      for(int b = 0; b < n_sub_q; b++) {quantity_total[base_quantities + b] = tot_worksubcycle[b];}
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
      for(int b = 0; b < n_cool_q; b++) {quantity_total[base_quantities + n_sub_q + b] = tot_workcooling[b];}
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
      for(int b = 0; b < n_grav_q; b++) {quantity_total[base_quantities + n_sub_q + n_cool_q + b] = tot_workgrav[b];}
#endif
      for(int s = 0; s < n_segments; s++)
      {
          if(use_flat_q)
          {
              const double *sq = &seg_q[(size_t) s * (size_t) n_quantities];
              for(int q = 0; q < n_quantities; q++) {double f = sq[q] / (quantity_total[q] + 1.0e-30); if(f > quantity_floor[q]) {quantity_floor[q] = f;}}
          }
          else
          {
              for(int q = 0; q < n_quantities; q++) {double f = segment_value(s, q) / (quantity_total[q] + 1.0e-30); if(f > quantity_floor[q]) {quantity_floor[q] = f;}}
          }
      }

      std::vector<double> quantity_denom(n_quantities), avoidable_share(n_quantities);
      for(int q = 0; q < n_quantities; q++)
      {
          quantity_denom[q] = quantity_total[q] + 1.0e-30;
          avoidable_share[q] = 1 - quantity_floor[q];
      }
#ifdef DOMAIN_GRAV_BANDS_BALANCED
      if(GravBandsActive)
      {
          const int grav_off = base_quantities + n_sub_q + n_cool_q;
          for(int b = 0; b < n_grav_q && b < DOMAIN_MAX_GRAV_BANDS; b++)
          {
              g_last_fresh_grav_floor[b] = quantity_floor[grav_off + b];
          }
      }
#endif
      auto score_qty = [&](int q, double v) {
          return (v / quantity_denom[q] - quantity_floor[q]) / avoidable_share[q];
      };
      auto update_share = [&](int q, double v, double &best) {
          if(quantity_floor[q] >= 1) {return;}
          const double score = score_qty(q, v);
          if(score > best) {best = score;}
      };
      /* largest score task t would carry if segment s_out were replaced by segment s_in (s_in < 0: as it stands) */
      auto share_after = [&](int t, int s_out, int s_in) -> double {
          double result = 0;
          if(use_flat_q)
          {
              const double *tq = &task_q[(size_t) t * (size_t) n_quantities];
              if(s_in >= 0)
              {
                  const double *so = &seg_q[(size_t) s_out * (size_t) n_quantities];
                  const double *si = &seg_q[(size_t) s_in  * (size_t) n_quantities];
                  for(int q = 0; q < n_quantities; q++) {update_share(q, tq[q] + (si[q] - so[q]), result);}
              }
              else
              {
                  for(int q = 0; q < n_quantities; q++) {update_share(q, tq[q], result);}
              }
          }
          else
          {
              for(int q = 0; q < n_quantities; q++)
              {
                  const double v = (s_in >= 0) ? task_value(t, q) + (segment_value(s_in, q) - segment_value(s_out, q)) : task_value(t, q);
                  update_share(q, v, result);
              }
          }
          return result;
      };
      std::vector<double> task_share(NTask);
      for(int t = 0; t < NTask; t++) {task_share[t] = share_after(t, -1, -1);}
      /* Flat indexed binary max-heap of task scores (largest first, ties to lower task number):
         in-place O(log NTask) updates per swap with zero allocations and O(1) exact top-3 extraction. */
      auto score_better = [](const std::pair<double, int> &a, const std::pair<double, int> &b) -> bool {
          return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
      };
      std::vector<std::pair<double, int>> score_heap((size_t)NTask);
      std::vector<int> score_pos((size_t)NTask);
      for(int t = 0; t < NTask; t++) {score_heap[(size_t)t] = std::make_pair(task_share[t], t); score_pos[(size_t)t] = t;}
      auto score_swap = [&](int i, int j) {
          std::pair<double, int> tmp = score_heap[(size_t)i];
          score_heap[(size_t)i] = score_heap[(size_t)j];
          score_heap[(size_t)j] = tmp;
          score_pos[(size_t)score_heap[(size_t)i].second] = i;
          score_pos[(size_t)score_heap[(size_t)j].second] = j;
      };
      auto score_sift_up = [&](int i) {
          while(i > 0) {
              int p = (i - 1) >> 1;
              if(!score_better(score_heap[(size_t)i], score_heap[(size_t)p])) {break;}
              score_swap(i, p);
              i = p;
          }
      };
      auto score_sift_down = [&](int i) {
          const int n = (int)score_heap.size();
          for(;;) {
              int l = (i << 1) + 1;
              if(l >= n) {break;}
              int best = (l + 1 < n && score_better(score_heap[(size_t)(l + 1)], score_heap[(size_t)l])) ? (l + 1) : l;
              if(!score_better(score_heap[(size_t)best], score_heap[(size_t)i])) {break;}
              score_swap(i, best);
              i = best;
          }
      };
      for(int i = (NTask >> 1) - 1; i >= 0; i--) {score_sift_down(i);}
      auto score_update = [&](int t, double val) {
          int idx = score_pos[(size_t)t];
          score_heap[(size_t)idx].first = val;
          score_sift_up(idx);
          score_sift_down(score_pos[(size_t)t]);
      };
      int top[3] = {-1, -1, -1};   /* the three tasks holding the largest scores, largest first */
      auto rank_top = [&]() {
          top[0] = top[1] = top[2] = -1;
          const int sz = (int)score_heap.size();
          if(sz < 1) {return;}
          top[0] = score_heap[0].second;
          if(sz < 2) {return;}
          const int i1 = (sz >= 3 && score_better(score_heap[2], score_heap[1])) ? 2 : 1;
          top[1] = score_heap[(size_t)i1].second;
          if(sz < 3) {return;}
          int best_idx = 3 - i1;
          const int c1 = (i1 << 1) + 1;
          const int c2 = c1 + 1;
          if(c1 < sz && score_better(score_heap[(size_t)c1], score_heap[(size_t)best_idx])) {best_idx = c1;}
          if(c2 < sz && score_better(score_heap[(size_t)c2], score_heap[(size_t)best_idx])) {best_idx = c2;}
          top[2] = score_heap[(size_t)best_idx].second;
      };
      rank_top();
      double current_imbalance = task_share[top[0]];
      const double stop_at = 1.0e-12;   /* no avoidable imbalance left, to round-off */
      long long stale_iters = 0;

      /* The lightweight floor uses the reference comparison and multiplication order.
       * Only committed swaps can change violations, and then only for two tasks. */
      std::vector<double> floor_limit;
      std::vector<int> floor_violations;
      int violating_tasks = 0;
      auto update_floor_violations = [&](int t) {
          int count = 0;
          for(int q = 0; q < n_quantities; q++)
          {
              if(quantity_total[q] <= 0.0) {continue;}
              const double v = use_flat_q ? task_q[(size_t) t * n_quantities + q] : task_value(t, q);
              count += v > floor_limit[q];
          }
          violating_tasks += (count != 0) - (floor_violations[t] != 0);
          floor_violations[t] = count;
      };
      const bool check_floor = !(floor_stop_ratio <= 0.0);
      if(check_floor)
      {
          const double inv_ntask = 1.0 / (double) NTask;
          floor_limit.resize(n_quantities);
          /* Respect the physical single-segment lower bound (quantity_floor[q]): when an
           * indivisible segment already exceeds floor_stop_ratio / NTask, no swap can satisfy
           * fair * floor_stop_ratio, so cap the stop limit against quantity_floor[q] * floor_stop_ratio
           * rather than burning all max iterations in futile swaps. */
          for(int q = 0; q < n_quantities; q++)
          {
              const double fair_lim = (quantity_total[q] * inv_ntask) * floor_stop_ratio;
              const double seg_lim  = (quantity_floor[q] * quantity_total[q]) * floor_stop_ratio;
              floor_limit[q] = DMAX(fair_lim, seg_lim);
          }
          floor_violations.resize(NTask, 0);
          for(int t = 0; t < NTask; t++) {update_floor_violations(t);}
      }
      bool floor_met = check_floor && !violating_tasks;
      if(floor_met) {g_domain_assign_stopped_early = 1;}

      struct Proposal {int s1, s2, t2; unsigned long long cursor;};
      auto improves = [&](int t1, const Proposal &p) {
          const int s1 = p.s1, s2 = p.s2, t2 = p.t2;
          if(t1 == t2) {return false;}
          double load1 = tasklist[t1].load + (domainAssign[s2].load - domainAssign[s1].load), gas1 = tasklist[t1].load_gas + (domainAssign[s2].load_gas - domainAssign[s1].load_gas);
          double load2 = tasklist[t2].load + (domainAssign[s1].load - domainAssign[s2].load), gas2 = tasklist[t2].load_gas + (domainAssign[s1].load_gas - domainAssign[s2].load_gas);
          if((load1 > max_load_per_task && load1 > tasklist[t1].load) || (gas1 > max_gasload_per_task && gas1 > tasklist[t1].load_gas) ||
             (load2 > max_load_per_task && load2 > tasklist[t2].load) || (gas2 > max_gasload_per_task && gas2 > tasklist[t2].load_gas)) {return false;}

          /* top[0] is t1. The highest score outside the pair is top[1] or top[2]. */
          const int other = top[1] == t2 ? top[2] : top[1];
          if(other >= 0 && task_share[other] >= current_imbalance) {return false;}
          if(!use_flat_q)
          {
              return share_after(t1, s1, s2) < current_imbalance &&
                     share_after(t2, s2, s1) < current_imbalance;
          }

          /* The reference max starts at zero, and current_imbalance is positive.
           * A trial improves exactly when no ordered quantity score reaches it.
           * This integer reduction leaves each lane's floating expressions intact. */
          const double *tq1 = &task_q[(size_t) t1 * n_quantities], *tq2 = &task_q[(size_t) t2 * n_quantities];
          const double *sq1 = &seg_q[(size_t) s1 * n_quantities], *sq2 = &seg_q[(size_t) s2 * n_quantities];
          int blocked = 0;
#ifdef _OPENMP
#pragma omp simd reduction(|:blocked)
#endif
          for(int q = 0; q < n_quantities; q++)
          {
              if(quantity_floor[q] >= 1) {continue;}
              const double share1 = score_qty(q, tq1[q] + (sq2[q] - sq1[q]));
              const double share2 = score_qty(q, tq2[q] + (sq1[q] - sq2[q]));
              blocked |= (share1 >= current_imbalance) | (share2 >= current_imbalance);
          }
          return blocked == 0;
      };

      constexpr int block_size = 32;
      for(; !floor_met && iterations_done < max_iterations && current_imbalance > stop_at && stale_iters < max_stale;)
      {
          const int t1 = top[0], n1 = (t1 >= 0) ? task_nseg[t1] : 0;
          if(n1 <= 0) {++iterations_done; break;}   /* reference counts the empty-list attempt */
          /* Favor the serial prefix after each swap, where another acceptance would discard the block. */
          const int count = (int)std::min({stale_iters < 4 ? 1LL : (long long)block_size,
                                          max_iterations - iterations_done, max_stale - stale_iters});
          Proposal proposals[block_size];
          for(int k = 0; k < count; ++k)
          {
              const int s1 = task_segs[task_off[t1] + (int)(next_rand_u64() % (unsigned long long)n1)];
              const int s2 = random_segment();
              proposals[k] = {s1, s2, domainAssign[s2].task, seed};
          }
          int first = 0;
          while(first < count && !improves(t1, proposals[first])) {++first;}
          if(first == count)
          {
              iterations_done += count;
              stale_iters += count;
              continue;
          }
          iterations_done += first + 1;
          const Proposal &p = proposals[first];
          seed = p.cursor;
          const int s1 = p.s1, s2 = p.s2, t2 = p.t2;
          tasklist[t1].work += domainAssign[s2].work - domainAssign[s1].work;
          tasklist[t1].load += domainAssign[s2].load - domainAssign[s1].load;
          tasklist[t1].load_activegas += domainAssign[s2].load_activegas - domainAssign[s1].load_activegas;
          tasklist[t1].load_gas += domainAssign[s2].load_gas - domainAssign[s1].load_gas;
          tasklist[t2].work += domainAssign[s1].work - domainAssign[s2].work;
          tasklist[t2].load += domainAssign[s1].load - domainAssign[s2].load;
          tasklist[t2].load_activegas += domainAssign[s1].load_activegas - domainAssign[s2].load_activegas;
          tasklist[t2].load_gas += domainAssign[s1].load_gas - domainAssign[s2].load_gas;
#if (DOMAIN_TIMEBINS == 1)
          for(int k = 0; k < NumTimeBinsToBeBalanced; k++) {
              tasklist[t1].bin_GravCost[k] += domainAssign[s2].bin_GravCost[k] - domainAssign[s1].bin_GravCost[k];
              tasklist[t1].bin_HydroCost[k] += domainAssign[s2].bin_HydroCost[k] - domainAssign[s1].bin_HydroCost[k];
              tasklist[t2].bin_GravCost[k] += domainAssign[s1].bin_GravCost[k] - domainAssign[s2].bin_GravCost[k];
              tasklist[t2].bin_HydroCost[k] += domainAssign[s1].bin_HydroCost[k] - domainAssign[s2].bin_HydroCost[k];
          }
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
          for(int b = 0; b < n_sub_q; b++) {
              tasklist[t1].work_subcycle[b] += domainAssign[s2].work_subcycle[b] - domainAssign[s1].work_subcycle[b];
              tasklist[t2].work_subcycle[b] += domainAssign[s1].work_subcycle[b] - domainAssign[s2].work_subcycle[b];
          }
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
          for(int b = 0; b < n_cool_q; b++) {
              tasklist[t1].work_cooling[b] += domainAssign[s2].work_cooling[b] - domainAssign[s1].work_cooling[b];
              tasklist[t2].work_cooling[b] += domainAssign[s1].work_cooling[b] - domainAssign[s2].work_cooling[b];
          }
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
          for(int b = 0; b < n_grav_q; b++) {
              tasklist[t1].work_grav[b] += domainAssign[s2].work_grav[b] - domainAssign[s1].work_grav[b];
              tasklist[t2].work_grav[b] += domainAssign[s1].work_grav[b] - domainAssign[s2].work_grav[b];
          }
#endif
          if(use_flat_q)
          {
              /* Keep flat task_q cache synchronized with tasklist[] above (same quantity ordering as segment_value/task_value). */
              double *tq1 = &task_q[(size_t) t1 * (size_t) n_quantities];
              double *tq2 = &task_q[(size_t) t2 * (size_t) n_quantities];
              const double *sq1 = &seg_q[(size_t) s1 * (size_t) n_quantities];
              const double *sq2 = &seg_q[(size_t) s2 * (size_t) n_quantities];
              for(int q = 0; q < n_quantities; q++)
              {
                  tq1[q] += sq2[q] - sq1[q];
                  tq2[q] += sq1[q] - sq2[q];
              }
          }
          int p1 = seg_pos[s1], p2 = seg_pos[s2];
          task_segs[task_off[t1] + p1] = s2; seg_pos[s2] = p1;
          task_segs[task_off[t2] + p2] = s1; seg_pos[s1] = p2;
          domainAssign[s1].task = t2;
          domainAssign[s2].task = t1;
          task_share[t1] = share_after(t1, -1, -1);
          task_share[t2] = share_after(t2, -1, -1);
          score_update(t1, task_share[t1]);
          score_update(t2, task_share[t2]);
          rank_top();
          current_imbalance = task_share[top[0]];
          nswaps_accepted++;
          stale_iters = 0;
          if(floor_stop_ratio > 0.0)
          {
              update_floor_violations(t1);
              update_floor_violations(t2);
              floor_met = violating_tasks == 0;
              if(floor_met) {g_domain_assign_stopped_early = 1;}
          }
      }
      /* the objective is a transformed quantity, so report the largest raw share beside it, with that quantity's floor */
      double largest_share = 0, its_floor = 0;
      for(int tt = 0; tt < NTask; tt++)
          for(int q = 0; q < n_quantities; q++) {double f = task_value(tt, q) / (quantity_total[q] + 1.0e-30); if(f > largest_share) {largest_share = f; its_floor = quantity_floor[q];}}
      g_domain_phase_diag.refine_s += timediff(refine_t0, my_second());
      PRINT_STATUS(" ..domain iterative refinement: %d swaps accepted out of %lld attempts; largest avoidable imbalance left %g; largest share of a balanced quantity %g (its floor %g, even split %g)",
                   nswaps_accepted, iterations_done, current_imbalance, largest_share, its_floor, 1.0 / NTask);
      domain_assigned_objective = largest_share;
  }

  qsort(domainAssign, multipledomains * NTask, sizeof(struct domain_segments_data), domain_sort_task);

  for(n = 0; n < multipledomains * NTask; n++)
    {
      DomainStartList[n] = domainAssign[n].start;
      DomainEndList[n] = domainAssign[n].end;

      for(i = DomainStartList[n]; i <= DomainEndList[n]; i++) {DomainTask[i] = domainAssign[n].task;}
    }
  gpu_peano_walk_mark_domain_task_dirty();

  myfree(tasklist);

  myfree(domainAssign);
}


void domain_findSplit_load_balanced(int ncpu, int ndomain)
{
  const double fresh_t0 = my_second();
  int i, start, end;
  double load, loadavg, load_before, loadavg_before, fac_load, fac;
  for(i = 0, load = 0; i < ndomain; i++)
    {
      load += domainCount[i];
    }
  fac = 1;
  fac_load = fac / load;
  loadavg = 1.0 / ncpu;
  load_before = loadavg_before = 0;
  start = 0;
  for(i = 0; i < ncpu; i++)
    {
      load = 0;
      end = start;
      load += fac_load * domainCount[end];
      while((load + load_before < loadavg + loadavg_before) || (i == ncpu - 1 && end < ndomain - 1))
	{
	  if((ndomain - end) > (ncpu - i)) {end++;} else {break;}
	  load += fac_load * domainCount[end];
	}
      DomainStartList[i] = start;
      DomainEndList[i] = end;
      load_before += load;
      loadavg_before += loadavg;
      start = end + 1;
    }
  g_domain_phase_diag.fresh_s += timediff(fresh_t0, my_second());
}







/*! This function determines how many particles that are currently stored
 *  on the local CPU have to be moved off according to the domain
 *  decomposition.
 */
int domain_countToGo(size_t nlimit, size_t precounted_limit, int *post_capacity_checked_out)
{
    int n, no, ret, retsum; size_t package;
    if(post_capacity_checked_out) {*post_capacity_checked_out = 0;}

    package = (sizeof(struct particle_data) + sizeof(struct gas_cell_data) + sizeof(peanokey));
    /* cannot pack even one particle into the exchange budget. Soft bad-stop: the
     * packing loop below no-ops (package>=nlimit => 0 iterations, toGo stays zero so the
     * Alltoalls move nothing and stay matched) and the caller's exchange-capacity poll
     * drains it. The caller's arena guard normally catches this first. */
    if(package >= nlimit) {
        endrun(90000017);
        precounted_limit = 0;
    }

    int parallel_done = 0;
    if(precounted_limit > 0 && precounted_limit == nlimit && package < nlimit
       && domain_flagged_bytes_valid && domain_flagged_export_bytes < (uint64_t)(nlimit - package))
    {
        /* Fused GPU export-prep kernel already wrote dest[], Type|=(32|16), toGo[], and toGoGas[]. */
        parallel_done = 1;
    }
    else
    {
        if(precounted_limit > 0)
        {
            /* Budget changed after fused precount: clear bit 16 before recounting so serial loop never packs stale flags. */
            for(n = 0; n < NumPart; n++) {if(P[n].Type & 16) {P[n].Type &= ~16;}}
        }
        for(n = 0; n < NTask; n++)
        {
            toGo[n] = 0;
            toGoGas[n] = 0;
        }
        if(package < nlimit && domain_flagged_bytes_valid && domain_flagged_export_bytes < (uint64_t)(nlimit - package))
        {   /* everything flagged fits: count and flag on the device where it holds the destinations (integer counts, exact) */
#ifdef SUBFIND
            const int grnr = GrNr;
#else
            const int grnr = -1;
#endif
            parallel_done = gpu_domain_count_togo(NumPart, ThisTask, NTask, grnr, toGo, toGoGas);
        }
    }
    if(!parallel_done) {domain_ensure_host_particle_leaf();}
#ifdef _OPENMP
    if(!parallel_done && package < nlimit && domain_flagged_bytes_valid
       && domain_flagged_export_bytes < (uint64_t)(nlimit - package)
       && gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, NumPart))
    {
        const int nth = omp_get_max_threads();
        int *thr_counts = (int *) calloc(2 * (size_t) nth * (size_t) NTask, sizeof(int));
        int n_actual = 0;
        if(thr_counts != NULL)
        {
            #pragma omp parallel num_threads(nth)
            {
                #pragma omp single
                {n_actual = omp_get_num_threads();}
                const int tid = omp_get_thread_num();
                int *my_go = thr_counts + (size_t) tid * 2 * (size_t) NTask;
                int *my_go_gas = my_go + NTask;
                #pragma omp for schedule(static)
                for(int k = 0; k < NumPart; k++)
                {
#ifdef SUBFIND
                    if(GrNr >= 0 && P[k].GrNr != GrNr) {continue;}
#endif
                    if(P[k].Type & 32)
                    {
                        const int leaf = domain_particle_leaf_cached(k);
                        const int dst = DomainTask[leaf];
                        if(dst != ThisTask)
                        {
                            my_go[dst] += 1;
                            if((P[k].Type & 15) == 0) {my_go_gas[dst] += 1;}
                            P[k].Type |= 16;    /* flag this particle for export */
                        }
                    }
                }
            }
            for(int tid = 0; tid < n_actual; tid++)
            {
                const int *my_go = thr_counts + (size_t) tid * 2 * (size_t) NTask;
                const int *my_go_gas = my_go + NTask;
                for(int t = 0; t < NTask; t++)
                {
                    toGo[t] += my_go[t];
                    toGoGas[t] += my_go_gas[t];
                }
            }
            free(thr_counts);
            parallel_done = 1;
        }
    }
#endif
    if(!parallel_done)
    {
    for(n = 0; n < NumPart && package < nlimit; n++)
    {
#ifdef SUBFIND
        if(GrNr >= 0 && P[n].GrNr != GrNr) {continue;}
#endif
        if(P[n].Type & 32)
        {
            no = domain_particle_leaf_cached(n);

            if(DomainTask[no] != ThisTask)
            {
                toGo[DomainTask[no]] += 1;
                nlimit -= sizeof(struct particle_data) + sizeof(peanokey);
                
                if((P[n].Type & 15) == 0)
                {
                    toGoGas[DomainTask[no]] += 1;
                    nlimit -= sizeof(struct gas_cell_data);
                }
                P[n].Type |= 16;    /* flag this particle for export */
            }
        }
    }
    }

    /* The common rank counts fit in fixed host scratch. Pairing counts saves
     * a collective while preserving their per-peer integer representation. */
    constexpr int paired_rank_limit = 1024;
    if(NTask <= paired_rank_limit)
    {
        int outgoing[paired_rank_limit][2], incoming[paired_rank_limit][2];
        for(int peer = 0; peer < NTask; ++peer) {
            outgoing[peer][0] = toGo[peer];
            outgoing[peer][1] = toGoGas[peer];
        }
        MPI_Alltoall(outgoing, 2, MPI_INT, incoming, 2, MPI_INT, MPI_COMM_WORLD);
        for(int peer = 0; peer < NTask; ++peer) {
            toGet[peer] = incoming[peer][0];
            toGetGas[peer] = incoming[peer][1];
        }
    }
    else
    {
        MPI_Alltoall(toGo, 1, MPI_INT, toGet, 1, MPI_INT, MPI_COMM_WORLD);
        MPI_Alltoall(toGoGas, 1, MPI_INT, toGetGas, 1, MPI_INT, MPI_COMM_WORLD);
    }

    if(package >= nlimit) {ret = 1;} else {ret = 0;}
    int cap_over = 0;
    if(post_capacity_checked_out) {
        gizmo_stop_poll_local_drains();
        if(ret == 0) {
            long long ng_out = 0, ng_in = 0, gas_out = 0, gas_in = 0;
            for(int peer = 0; peer < NTask; ++peer) {
                ng_out += toGo[peer]; ng_in += toGet[peer];
                gas_out += toGoGas[peer]; gas_in += toGetGas[peer];
            }
            if((long long)NumPart - ng_out + ng_in > All.MaxPart)      {cap_over |= 1;}
            if((long long)N_gas   - gas_out + gas_in > All.MaxPartGas) {cap_over |= 2;}
        }
    }
    /* Also carry the direct exchange admission, total-fit vote, and (when retsum==0) stop/capacity check. */
    int vote[7] = {ret, 0, 0, -INT_MAX, 0, 0, (post_capacity_checked_out && (cap_over != 0 || gizmo_controlled_stop_local_reason() != NULL)) ? 1 : 0};
#if !defined(CHIMES) && !defined(GALSF_RESOLVEDISM_RECORDS)
    domain_direct_vote_local(vote + 1);
#endif
    MPI_Allreduce(MPI_IN_PLACE, vote, 7, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    retsum = vote[0];
#if !defined(CHIMES) && !defined(GALSF_RESOLVEDISM_RECORDS)
    g_domain_direct_vote = domain_direct_voted(vote + 1);
#endif
    if(post_capacity_checked_out && retsum == 0) {
        if(cap_over & 1) {endrun(90000015);}
        if(cap_over & 2) {endrun(90000016);}
        if(vote[6] != 0) {gizmo_exit_bad_stop_if_requested("domain:exchange_capacity");}
        *post_capacity_checked_out = 1;
    }

    if(retsum)
    {
        domain_materialize_keys();   /* overflow repair and later passes use host keys */
        /* in this case, we are not guaranteed that the temporary state after the partial exchange will actually observe the particle limits on all
         processors... we need to test this explicitly and rework the exchange such that this is guaranteed. This is actually a rather non-trivial constraint. */

        MPI_Allgather(&NumPart, 1, MPI_INT, list_NumPart, 1, MPI_INT, MPI_COMM_WORLD);
        MPI_Allgather(&N_gas, 1, MPI_INT, list_N_gas, 1, MPI_INT, MPI_COMM_WORLD);
        /* Capacities are per-rank, so the question "can task ta receive this many?" has to be asked of
           ta's own capacity. Every other input to the overflow test below is already synchronized --
           the counts by Bcast from ta, the loads by the two gathers above -- so reading the LOCAL
           capacity instead would be the one term that differs between ranks, and it feeds both the
           iteration count of the Bcast loops and the outer convergence flag. */
        MPI_Allgather(&All.MaxPart, 1, MPI_INT, list_MaxPart, 1, MPI_INT, MPI_COMM_WORLD);
        MPI_Allgather(&All.MaxPartGas, 1, MPI_INT, list_MaxPartGas, 1, MPI_INT, MPI_COMM_WORLD);
        int flag, flagsum, ntoomany, ta, i, target;
        int count_togo, count_toget, count_togo_gas, count_toget_gas;

        /* Fast collective check: if NO rank exceeds MaxPartGas or MaxPart, skip the
         * 4*NTask sequential MPI_Bcast sweep completely (100% identical when no overflow exists). */
        {
            long long loc_cnts[4] = {0, 0, 0, 0};
            for(i = 0; i < NTask; i++)
            {
                loc_cnts[0] += toGo[i];
                loc_cnts[1] += toGet[i];
                loc_cnts[2] += toGoGas[i];
                loc_cnts[3] += toGetGas[i];
            }
            int any_overflow = ((long long) list_N_gas[ThisTask] + loc_cnts[3] - loc_cnts[2] > (long long) list_MaxPartGas[ThisTask]
                                || (long long) list_NumPart[ThisTask] + loc_cnts[1] - loc_cnts[0] > (long long) list_MaxPart[ThisTask]) ? 1 : 0;
            int glob_overflow = 0;
            MPI_Allreduce(&any_overflow, &glob_overflow, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
            if(glob_overflow)
            {
#if !defined(CHIMES) && !defined(GALSF_RESOLVEDISM_RECORDS)
                g_domain_direct_vote.valid = 0;   /* the counts change below: domain_exchange_direct votes again */
#endif

        do
        {
            flagsum = 0;
            do
            {
                flag = 0;
                for(ta = 0; ta < NTask; ta++)
                {
                    if(ta == ThisTask)
                    {
                        count_togo = count_toget = 0;
                        count_togo_gas = count_toget_gas = 0;
                        for(i = 0; i < NTask; i++)
                        {
                            count_togo += toGo[i];
                            count_toget += toGet[i];
                            count_togo_gas += toGoGas[i];
                            count_toget_gas += toGetGas[i];
                        }
                    }
                    MPI_Bcast(&count_togo, 1, MPI_INT, ta, MPI_COMM_WORLD);
                    MPI_Bcast(&count_toget, 1, MPI_INT, ta, MPI_COMM_WORLD);
                    MPI_Bcast(&count_togo_gas, 1, MPI_INT, ta, MPI_COMM_WORLD);
                    MPI_Bcast(&count_toget_gas, 1, MPI_INT, ta, MPI_COMM_WORLD);
                    
                    int ifntoomany;
                    ntoomany = list_N_gas[ta] + count_toget_gas - count_togo_gas - list_MaxPartGas[ta];
                    ifntoomany = (ntoomany > 0);
                    if(ifntoomany)
                    {
                        if(ntoomany > 0 && ThisTask==0)
                        {
                            if(flagsum < 25) {PRINT_STATUS(" ..domain exchange must be modified - cannot receive %d gas elements on task=%d (iter=%d)", ntoomany, ta, flagsum+1);}
                            else {
                                printf(" ..domain exchange must be modified - cannot receive %d gas elements on task=%d (iter=%d)\n", ntoomany, ta, flagsum+1);
                                printf(" ..list_N_gas[ta=%d]=%d  count_toget_gas=%d count_togo_gas=%d MaxPartGas=%d NTask=%d flagsum=%d\n", ta, list_N_gas[ta], count_toget_gas, count_togo_gas,list_MaxPartGas[ta],NTask,flagsum); fflush(stdout);
                            }
                        }
                        flag = 1;
                        i = flagsum % NTask;
                        while(ifntoomany)
                        {
                            if(i == ThisTask)
                            {
                                if(toGoGas[ta] > 0)
                                    if(ntoomany > 0)
                                    {
                                        toGoGas[ta]--;
                                        count_toget_gas--;
                                        count_toget--;
                                        ntoomany--;
                                    }
                            }
                            
                            MPI_Bcast(&ntoomany, 1, MPI_INT, i, MPI_COMM_WORLD);
                            MPI_Bcast(&count_toget, 1, MPI_INT, i, MPI_COMM_WORLD);
                            MPI_Bcast(&count_toget_gas, 1, MPI_INT, i, MPI_COMM_WORLD);
                            i++;
                            if(i >= NTask) {i = 0;}
                            
                            ifntoomany = (ntoomany > 0);
                        }
                    }
                    
                    ntoomany = list_NumPart[ta] + count_toget - count_togo - list_MaxPart[ta];
                    ifntoomany = (ntoomany > 0);
                    if(ifntoomany) {
                        if(ntoomany > 0 && ThisTask==0) {
                            if(flagsum < 25) {PRINT_STATUS(" ..domain exchange must be modified - cannot receive %d elements on task=%d (iter=%d)", ntoomany, ta, flagsum+1);}
                            else {
                                printf(" ..domain exchange must be modified - cannot receive %d elements on task=%d (iter=%d)\n", ntoomany, ta, flagsum+1);
                                printf(" ..list_NumPart[ta=%d]=%d count_toget=%d count_togo=%d MaxPart=%d NTask=%d flagsum=%d \n", ta, list_NumPart[ta], count_toget, count_togo, list_MaxPart[ta], NTask, flagsum); fflush(stdout);
                            }
                        }
                    
                        flag = 1;
                        i = flagsum % NTask;
                        while(ntoomany)
                        {
                            if(i == ThisTask)
                            {
                                if(toGo[ta] > 0)
                                {
                                    toGo[ta]--;
                                    count_toget--;
                                    ntoomany--;
                                }
                            }
                            
                            MPI_Bcast(&ntoomany, 1, MPI_INT, i, MPI_COMM_WORLD);
                            MPI_Bcast(&count_toget, 1, MPI_INT, i, MPI_COMM_WORLD);
                            
                            i++;
                            if(i >= NTask) {i = 0;}
                        }
                    }
                }
                flagsum += flag;
                
                /* Symmetric: flagsum is driven only by MPI_Bcast/MPI_Allgather-
                 * synchronized counters, so it is identical on every rank and this
                 * branch fires on all ranks together. Soft bad-stop + an immediate
                 * all-rank poll (error-branch only, no normal-path cost) drains here
                 * instead of re-entering the inner do/while forever. */
                if(flagsum > 100) {if(ThisTask==0) {printf("Failed to converge in domain.c, flagsum=%d",flagsum); fflush(stdout);} endrun(90000018); gizmo_exit_bad_stop_if_requested("domain:countToGo_converge");}
                MPI_Alltoall(toGo, 1, MPI_INT, toGet, 1, MPI_INT, MPI_COMM_WORLD);
                MPI_Alltoall(toGoGas, 1, MPI_INT, toGetGas, 1, MPI_INT, MPI_COMM_WORLD);
            }
            while(flag);
            
            if(flagsum)
            {
                int *local_toGo, *local_toGoGas;
                local_toGo = (int *) mymalloc("          local_toGo", NTask * sizeof(int));
                local_toGoGas = (int *) mymalloc("          local_toGoGas", NTask * sizeof(int));
                
                for(n = 0; n < NTask; n++)
                {
                    local_toGo[n] = 0;
                    local_toGoGas[n] = 0;
                }
                
                for(n = 0; n < NumPart; n++)
                {
                    if(P[n].Type & 32)
                    {
                        P[n].Type &= (15 + 32);    /* clear 16 */
                        
                        no = domain_toptree_leaf(Key[n], topNodes);
                        target = DomainTask[no];
                        
                        if((P[n].Type & 15) == 0)
                        {
                            if(local_toGoGas[target] < toGoGas[target] && local_toGo[target] < toGo[target])
                            {
                                local_toGo[target] += 1;
                                local_toGoGas[target] += 1;
                                P[n].Type |= 16;
                            }
                        }
                        else
                        {
                            if(local_toGo[target] < toGo[target])
                            {
                                local_toGo[target] += 1;
                                P[n].Type |= 16;
                            }
                        }
                    }
                }
                
                for(n = 0; n < NTask; n++)
                {
                    toGo[n] = local_toGo[n];
                    toGoGas[n] = local_toGoGas[n];
                }
                
                MPI_Alltoall(toGo, 1, MPI_INT, toGet, 1, MPI_INT, MPI_COMM_WORLD);
                MPI_Alltoall(toGoGas, 1, MPI_INT, toGetGas, 1, MPI_INT, MPI_COMM_WORLD);
                myfree(local_toGoGas);
                myfree(local_toGo);
            }
        }
        while(flagsum);
            }
        }

        if(domain_flagged_bytes_valid)
        {
            const uint64_t p_bytes = (uint64_t)(sizeof(struct particle_data) + sizeof(peanokey));
            const uint64_t g_bytes = (uint64_t) sizeof(struct gas_cell_data);
            uint64_t sent_bytes = 0;
            for(int t = 0; t < NTask; t++)
            {
                sent_bytes += (uint64_t) toGo[t] * p_bytes + (uint64_t) toGoGas[t] * g_bytes;
            }
            domain_flagged_export_bytes = (sent_bytes < domain_flagged_export_bytes)
                ? (domain_flagged_export_bytes - sent_bytes) : 0ULL;
        }
        return 1;
    }
    else
    {
        domain_flagged_export_bytes = 0;
        domain_flagged_bytes_valid = 0;
        return 0;
    }
}






/*! This function walks the global top tree in order to establish the
 *  number of leaves it has. These leaves are distributed to different
 *  processors.
 */
void domain_walktoptree(int no)
{
  int i;
  if(topNodes[no].Daughter == -1)
    {
      topNodes[no].Leaf = NTopleaves;
      NTopleaves++;
    }
  else
    {
      for(i = 0; i < 8; i++) {domain_walktoptree(topNodes[no].Daughter + i);}
    }
}


int domain_compare_key(const void *a, const void *b)
{
  if(((struct peano_hilbert_data *) a)->key < (((struct peano_hilbert_data *) b)->key)) {return -1;}
  if(((struct peano_hilbert_data *) a)->key > (((struct peano_hilbert_data *) b)->key)) {return +1;}
  return (((struct peano_hilbert_data *) a)->index > ((struct peano_hilbert_data *) b)->index)
       - (((struct peano_hilbert_data *) a)->index < ((struct peano_hilbert_data *) b)->index);
}


static long   g_domain_cost_suppressed = 0;         /* nodes where cost-refine was floor-suppressed this decomposition */
static double g_domain_cost_suppressed_maxratio = 0;
int domain_check_for_local_refine(int i, double countlimit, double costlimit)
{
  int j, p, sub, flag_count = 0, flag_cost = 0;

  if(topNodes[i].Parent >= 0)
    {
      if(topNodes[i].Count > 0.8 * topNodes[topNodes[i].Parent].Count) {flag_count = 1;}
      if(topNodes[i].Cost  > 0.8 * topNodes[topNodes[i].Parent].Cost)  {flag_cost  = 1;}
    }

  /* Count-driven refinement is guarded only on tiny problems (domain_tiny_rule_allows_split). Cost-driven
   * refinement is guarded: below DOMAIN_COST_REFINE_MIN_COUNT the node's cost is dominated by
   * indivisible per-particle work that further splitting cannot redistribute. Full particle cost
   * is still used unchanged for domain ASSIGNMENT (domain_sumCost) -- only the refinement DECISION
   * here is guarded. */
  int count_refine = ((topNodes[i].Count > countlimit) || flag_count) && domain_tiny_rule_allows_split(topNodes[i].Count);
  int cost_wants   = (topNodes[i].Cost > costlimit) || flag_cost;
  int cost_refine  = (topNodes[i].Count > DOMAIN_COST_REFINE_MIN_COUNT) && cost_wants;
  if(cost_wants && !cost_refine && !count_refine)
    {
      g_domain_cost_suppressed++;
      double r = (costlimit > 0) ? topNodes[i].Cost / costlimit : 0.0;
      if(r > g_domain_cost_suppressed_maxratio) {g_domain_cost_suppressed_maxratio = r;}
    }

  if((count_refine || cost_refine) && topNodes[i].Size >= 8)
    {
      if(topNodes[i].Size >= 8)
	{
	  if((NTopnodes + 8) <= MaxTopNodes)
	    {
	      topNodes[i].Daughter = NTopnodes;

	      for(j = 0; j < 8; j++)
		{
		  sub = topNodes[i].Daughter + j;
		  topNodes[sub].Daughter = -1;
		  topNodes[sub].Parent = i;
		  topNodes[sub].Size = (topNodes[i].Size >> 3);
		  topNodes[sub].StartKey = topNodes[i].StartKey + j * topNodes[sub].Size;
		  topNodes[sub].PIndex = topNodes[i].PIndex;
		  topNodes[sub].Count = 0;
		  topNodes[sub].Cost = 0;

		}

	      NTopnodes += 8;

	      sub = topNodes[i].Daughter;

	      for(p = topNodes[i].PIndex, j = 0; p < topNodes[i].PIndex + topNodes[i].Count; p++)
		{
		  if(j < 7)
		    while(mp[p].key >= topNodes[sub + 1].StartKey)
		      {
			j++;
			sub++;
			topNodes[sub].PIndex = p;
			if(j >= 7) {break;}
		      }

		  topNodes[sub].Cost += particle_total_cost[mp[p].index];
		  topNodes[sub].Count++;
		}

	      for(j = 0; j < 8; j++)
		{
		  sub = topNodes[i].Daughter + j;

		  if(domain_check_for_local_refine(sub, countlimit, costlimit)) {return 1;}
		}
	    }
	  else
	    {return 1;}
	}
    }

  return 0;
}


int domain_recursively_combine_topTree(int start, int ncpu)
{
  int i, nleft, nright, errflag = 0;
  int recvTask, ntopnodes_import;
  int domainkey_top_left, domainkey_top_right;
  struct local_topnode_data *topNodes_import = 0, *topNodes_temp;

  nleft = ncpu / 2;
  nright = ncpu - nleft;

  if(ncpu > 2)
    {
      errflag += domain_recursively_combine_topTree(start, nleft);
      errflag += domain_recursively_combine_topTree(start + nleft, nright);
    }

  if(ncpu >= 2)
    {
      domainkey_top_left = start;
      domainkey_top_right = start + nleft;
      /* Symmetric (start/ncpu identical on every rank); impossible under correct
       * logic (nleft=ncpu/2>=1 when ncpu>=2). Soft bad-stop + status-return BEFORE
       * the guarded Sendrecv: all ranks return together (no deadlock) and errflag
       * propagates to the MPI_Allreduce(&errflag,&errsum) -> TopNodeAllocFactor retry. */
      if(domainkey_top_left == domainkey_top_right) {endrun(90000019); return errflag + 1;}

      if(ThisTask == domainkey_top_left || ThisTask == domainkey_top_right)
	{
	  if(ThisTask == domainkey_top_left)
	    {recvTask = domainkey_top_right;}
	  else
	    {recvTask = domainkey_top_left;}

	  /* inform each other about the length of the trees */
	  MPI_Sendrecv(&NTopnodes, 1, MPI_INT, recvTask, TAG_GRAV_A,
		       &ntopnodes_import, 1, MPI_INT, recvTask, TAG_GRAV_A, MPI_COMM_WORLD,
		       MPI_STATUS_IGNORE);


	  topNodes_import = (struct local_topnode_data *) mymalloc("topNodes_import",
						   IMAX(ntopnodes_import, NTopnodes) * sizeof(struct local_topnode_data));

	  /* exchange the trees */
	  MPI_Sendrecv(topNodes,
		       NTopnodes * sizeof(struct local_topnode_data), MPI_BYTE,
		       recvTask, TAG_GRAV_B,
		       topNodes_import,
		       ntopnodes_import * sizeof(struct local_topnode_data), MPI_BYTE,
		       recvTask, TAG_GRAV_B, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
	}

      if(ThisTask == domainkey_top_left)
	{
	  for(recvTask = domainkey_top_left + 1; recvTask < domainkey_top_left + nleft; recvTask++)
	    {
	      MPI_Send(&ntopnodes_import, 1, MPI_INT, recvTask, TAG_GRAV_A, MPI_COMM_WORLD);
	      MPI_Send(topNodes_import,
		       ntopnodes_import * sizeof(struct local_topnode_data), MPI_BYTE,
		       recvTask, TAG_GRAV_B, MPI_COMM_WORLD);
	    }
	}

      if(ThisTask == domainkey_top_right)
	{
	  for(recvTask = domainkey_top_right + 1; recvTask < domainkey_top_right + nright; recvTask++)
	    {
	      MPI_Send(&ntopnodes_import, 1, MPI_INT, recvTask, TAG_GRAV_A, MPI_COMM_WORLD);
	      MPI_Send(topNodes_import,
		       ntopnodes_import * sizeof(struct local_topnode_data), MPI_BYTE,
		       recvTask, TAG_GRAV_B, MPI_COMM_WORLD);
	    }
	}

      if(ThisTask > domainkey_top_left && ThisTask < domainkey_top_left + nleft)
	{
	  MPI_Recv(&ntopnodes_import, 1, MPI_INT, domainkey_top_left, TAG_GRAV_A, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

	  topNodes_import =
	    (struct local_topnode_data *) mymalloc("topNodes_import",
						   IMAX(ntopnodes_import,
							NTopnodes) * sizeof(struct local_topnode_data));

	  MPI_Recv(topNodes_import,
		   ntopnodes_import * sizeof(struct local_topnode_data), MPI_BYTE,
		   domainkey_top_left, TAG_GRAV_B, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

	}


      if(ThisTask > domainkey_top_right && ThisTask < domainkey_top_right + nright)
	{
	  MPI_Recv(&ntopnodes_import, 1, MPI_INT, domainkey_top_right, TAG_GRAV_A, MPI_COMM_WORLD,
		   MPI_STATUS_IGNORE);

	  topNodes_import =
	    (struct local_topnode_data *) mymalloc("topNodes_import",
						   IMAX(ntopnodes_import,
							NTopnodes) * sizeof(struct local_topnode_data));

	  MPI_Recv(topNodes_import,
		   ntopnodes_import * sizeof(struct local_topnode_data), MPI_BYTE,
		   domainkey_top_right, TAG_GRAV_B, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
	}

      if(ThisTask >= domainkey_top_left && ThisTask < domainkey_top_left + nleft)
	{
	  /* swap the two trees so that result will be equal on all cpus */

	  topNodes_temp =
	    (struct local_topnode_data *) mymalloc("topNodes_temp",
						   NTopnodes * sizeof(struct local_topnode_data));
	  memcpy(topNodes_temp, topNodes, NTopnodes * sizeof(struct local_topnode_data));
	  memcpy(topNodes, topNodes_import, ntopnodes_import * sizeof(struct local_topnode_data));
	  memcpy(topNodes_import, topNodes_temp, NTopnodes * sizeof(struct local_topnode_data));
	  myfree(topNodes_temp);
	  i = NTopnodes;
	  NTopnodes = ntopnodes_import;
	  ntopnodes_import = i;
	}

      if(ThisTask >= start && ThisTask < start + ncpu)
	{
	  if(errflag == 0)
	    {
	      if((NTopnodes + ntopnodes_import) <= MaxTopNodes)
		{
		  errflag += domain_insertnode(topNodes, topNodes_import, 0, 0);
		}
	      else
		{
		  errflag += 1;
		}
	    }

	  myfree(topNodes_import);
	}
    }

  return errflag;
}


#ifdef ALT_QSORT
#define KEY_TYPE struct peano_hilbert_data
#define KEY_BASE_TYPE peanokey
#define KEY_GETVAL(pk) ((pk)->key)
#define KEY_COPY(pk1,pk2)       \
  {                               \
    (pk2)->key = (pk1)->key;      \
    (pk2)->index = (pk1)->index;  \
  }
#define QSORT qsort_domain
#include "system/myqsort.h"
#endif

/*! This function constructs the global top-level tree node that is used
 *  for the domain decomposition. This is done by considering the string of
 *  Peano-Hilbert keys for all particles, which is recursively chopped off
 *  in pieces of eight segments until each segment holds at most a certain
 *  number of particles.
 */
int domain_determineTopTree(void)
{
  int i, count, j, sub, ngrp;
  int recvTask, sendTask, ntopnodes_import, errflag, errsum;
  struct local_topnode_data *topNodes_import, *topNodes_temp;
  double costlimit, countlimit;
  MPI_Status status;
  int multipledomains = All.DomainSegmentsPerRank;
  int sorted_on_device = 0;

  mp = (struct peano_hilbert_data *) mymalloc("mp", sizeof(struct peano_hilbert_data) * NumPart);

  /* Compute Peano-Hilbert keys for all particles */
#ifdef SUBFIND
  /* With SUBFIND, some particles may be skipped, so compute keys in parallel then compact */
  if(!gpu_domain_peano_keys(Key, NumPart))
    {
  #ifdef _OPENMP
  #pragma omp parallel for schedule(static)
  #endif
      for(i = 0; i < NumPart; i++)
        {
          Key[i] = domain_peano_key(i);
        }
    }
  for(i = 0, count = 0; i < NumPart; i++)
    {
      if(dp_skip(i)) {continue;}
      mp[count].key = Key[i];
      mp[count].index = i;
      count++;
    }
#else
  /* Without SUBFIND, count == i always, so the loop is embarrassingly parallel */
  const int keys_on_device = gpu_domain_peano_keys(Key, NumPart);   /* from the positions where they live */
  /* sorted where the keys already are: mp[] arrives in the (key, slot) order mysort_domain gives */
  sorted_on_device = keys_on_device && gpu_domain_sort_key_slots(NULL, NumPart, 1, (struct gpu_domain_key_slot *) mp);
  #ifdef _OPENMP
  #pragma omp parallel for schedule(static) if(!sorted_on_device)
  #endif
  for(i = 0; i < (sorted_on_device ? 0 : NumPart); i++)
    {
      mp[i].key = keys_on_device ? Key[i] : (Key[i] = domain_peano_key(i));
      mp[i].index = i;
    }
  count = NumPart;
#endif

#ifdef SUBFIND
  if(GrNr >= 0 && count != NumPartGroup)
    endrun(1222);   /* SUBFIND group-count invariant; soft stop drains at the caller's poll after domain_Decomposition (continuation here is bounded: mysort_domain uses count<=NumPart) */
#endif

  if(!sorted_on_device) {mysort_domain(mp, count, sizeof(struct peano_hilbert_data));}

  NTopnodes = 1;
  topNodes[0].Daughter = -1;
  topNodes[0].Parent = -1;
  topNodes[0].Size = PEANOCELLS;
  topNodes[0].StartKey = 0;
  topNodes[0].PIndex = 0;
  topNodes[0].Count = count;
  topNodes[0].Cost = gravcost;

  /* Refine the top tree until no leaf holds more than this share of the particles or of the cost.
   * Expressed per domain segment, because the segments are what the leaves get distributed between.
   * The floor is a feasibility bound for a rank holding few segments, which would otherwise have
   * almost nothing to balance with; it is lowered (never below one leaf per rank) where the rank
   * count alone would take the total request past DOMAIN_MAX_REQUESTED_TOPLEAVES. */
  double leaves_per_rank = domain_toptree_refinement_scale() * (double) multipledomains;
  const double min_leaves_per_rank = domain_min_toptree_leaves_per_rank();
  if(leaves_per_rank < min_leaves_per_rank) {leaves_per_rank = min_leaves_per_rank;}
  const double target_top_leaves = leaves_per_rank * (double) NTask;
  costlimit = totgravcost / target_top_leaves;
  countlimit = totpartcount / target_top_leaves;
  const int tiny_rule = (countlimit < DOMAIN_TINY_COUNT_LIMIT)
                        && ((double) totpartcount > (double) DOMAIN_TINY_COUNT_LIMIT * (double) multipledomains * (double) NTask);
  g_domain_tiny_split_min = tiny_rule ? DOMAIN_TINY_MIN_SPLIT_COUNT : 0;

  g_domain_cost_suppressed = 0; g_domain_cost_suppressed_maxratio = 0;
  errflag = domain_check_for_local_refine(0, countlimit, costlimit);
  /* Compact aggregate report when the indivisible-cost floor suppressed cost-driven refinement,
   * so the guard's effect is visible without per-node spam. */
  if(ThisTask == 0 && g_domain_cost_suppressed > 0)
    PRINT_STATUS(" ..top-tree: suppressed cost refinement in %ld low-count node(s) (min_count=%d, max Cost/costlimit=%.1f); tiny-problem split minimum=%lld",
                 g_domain_cost_suppressed, DOMAIN_COST_REFINE_MIN_COUNT, g_domain_cost_suppressed_maxratio, g_domain_tiny_split_min);

  myfree(mp);

  /* errsum COUNTS FAILING RANKS -- it is a tally, never a status code.  Handing it back
   * directly leaves a two-rank capacity failure indistinguishable from a refinement one. */
  MPI_Allreduce(&errflag, &errsum, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if(errsum)
    {
      if(ThisTask == 0) printf("We are out of Topnodes. We'll try to repeat with a higher value than All.TopNodeAllocFactor=%g\n", All.TopNodeAllocFactor);
      return errsum;
    }


  /* we now need to exchange tree parts and combine them as needed */

  if(NTask == (1 << PTask))	/* the following algoritm only works for power of 2 */
    {
      for(ngrp = 1, errflag = 0; ngrp < (1 << PTask); ngrp <<= 1)
	{
	  sendTask = ThisTask;
	  recvTask = ThisTask ^ ngrp;

	  if(recvTask < NTask)
	    {
	      /* inform each other about the length of the trees */
	      MPI_Sendrecv(&NTopnodes, 1, MPI_INT, recvTask, TAG_GRAV_A,
			   &ntopnodes_import, 1, MPI_INT, recvTask, TAG_GRAV_A, MPI_COMM_WORLD, &status);


	      topNodes_import =
		(struct local_topnode_data *) mymalloc("topNodes_import",
						       IMAX(ntopnodes_import,
							    NTopnodes) * sizeof(struct local_topnode_data));

	      /* exchange the trees */
	      MPI_Sendrecv(topNodes,
			   NTopnodes * sizeof(struct local_topnode_data), MPI_BYTE,
			   recvTask, TAG_GRAV_B,
			   topNodes_import,
			   ntopnodes_import * sizeof(struct local_topnode_data), MPI_BYTE,
			   recvTask, TAG_GRAV_B, MPI_COMM_WORLD, &status);

	      if(sendTask > recvTask)	/* swap the two trees so that result will be equal on all cpus */
		{
		  topNodes_temp =
		    (struct local_topnode_data *) mymalloc("topNodes_temp",
							   NTopnodes * sizeof(struct local_topnode_data));
		  memcpy(topNodes_temp, topNodes, NTopnodes * sizeof(struct local_topnode_data));
		  memcpy(topNodes, topNodes_import, ntopnodes_import * sizeof(struct local_topnode_data));
		  memcpy(topNodes_import, topNodes_temp, NTopnodes * sizeof(struct local_topnode_data));
		  myfree(topNodes_temp);
		  i = NTopnodes;
		  NTopnodes = ntopnodes_import;
		  ntopnodes_import = i;
		}


	      if(errflag == 0)
		{
		  if((NTopnodes + ntopnodes_import) <= MaxTopNodes)
		    {
		      errflag += domain_insertnode(topNodes, topNodes_import, 0, 0);
		    }
		  else
		    {
		      errflag = 1;
		    }
		}

	      myfree(topNodes_import);
	    }
	}
    }
  else
    {
      errflag = domain_recursively_combine_topTree(0, NTask);
    }

  MPI_Allreduce(&errflag, &errsum, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

  if(errsum) {if(ThisTask == 0) printf("Can't combine trees due to lack of storage. Will try again.\n"); return errsum;}

  /* now let's see whether we should still append more nodes, based on the estimated cumulative cost/count in each cell */

  PRINT_STATUS(" ..NTopNodes before=%d", NTopnodes);

  for(i = 0, errflag = 0; i < NTopnodes; i++)
    {
      if(topNodes[i].Daughter < 0)
	if(((topNodes[i].Count > countlimit) || (topNodes[i].Cost > costlimit)) && domain_tiny_rule_allows_split(topNodes[i].Count))	/* ok, let's add nodes if we can */
	  if(topNodes[i].Size > 1)
	    {
	      if((NTopnodes + 8) <= MaxTopNodes)
		{
		  topNodes[i].Daughter = NTopnodes;

		  for(j = 0; j < 8; j++)
		    {
		      sub = topNodes[i].Daughter + j;
		      topNodes[sub].Size = (topNodes[i].Size >> 3);
		      topNodes[sub].Count = topNodes[i].Count / 8;
		      topNodes[sub].Cost = topNodes[i].Cost / 8;
		      topNodes[sub].Daughter = -1;
		      topNodes[sub].Parent = i;
		      topNodes[sub].StartKey = topNodes[i].StartKey + j * topNodes[sub].Size;
		    }

		  NTopnodes += 8;
		}
	      else
		{
		  errflag = 1;
		  break;
		}
	    }
    }

  MPI_Allreduce(&errflag, &errsum, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if(errsum) {return errsum;}

  PRINT_STATUS(" ..NTopnodes after=%d", NTopnodes);
  /* count toplevel leaves */
  domain_sumCost();

  PRINT_STATUS(" ..top-tree leaves: %d achieved against %.0f the refinement limit asked for", NTopleaves, target_top_leaves);
  /* A top tree with fewer leaves than there are domain segments cannot be assigned at all.  The
   * refinement scale is held at one or above so this is not normally reachable; if a distribution
   * still lands short, say which knob moves it rather than leaving the caller to infer it from the
   * top-node retry that follows. */
  if(NTopleaves < multipledomains * NTask)
    {
      if(ThisTask == 0)
        {
          printf("The top tree refined to %d leaves, fewer than the %d domain segments to assign them to.\n", NTopleaves, multipledomains * NTask);
          printf("Raise DOMAIN_TOPTREE_REFINEMENT_SCALE (currently %g) or lower DOMAIN_SEGMENTS_SCALE (currently %g).\n",
                 (double) DOMAIN_TOPTREE_REFINEMENT_SCALE, (double) DOMAIN_SEGMENTS_SCALE);
          fflush(stdout);
        }
      endrun(90000021); return 1;
    }

  return 0;
}



/* Persistent grow-only host scratch for domain_sumCost() per-thread histograms,
 * avoiding hundreds of MB of per-call calloc/free page-fault storms and TLB shootdowns
 * at large NTopleaves. Released cleanly before exit via domain_sumcost_release(). */
static float *g_sumcost_flt = NULL;
static size_t g_sumcost_flt_cap = 0;
static int   *g_sumcost_int = NULL;
static size_t g_sumcost_int_cap = 0;
static std::vector<unsigned char> g_sumcost_leaf_touched;
static std::vector<int> g_sumcost_leaf_to_dense;
static std::vector<int> g_sumcost_dense_to_leaf;
static constexpr size_t GIZMO_SUMCOST_RETAIN_CAP_BYTES = 192ULL * 1024ULL * 1024ULL;

static void domain_trim_sumcost_retained(int allow_leaf_free)
{
    size_t kept = g_sumcost_flt_cap * sizeof(float) + g_sumcost_int_cap * sizeof(int);
#if (DOMAIN_TIMEBINS == 1)
    kept += g_bin_cost_cap * sizeof(float);
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    kept += g_subcycle_cost_cap * sizeof(float);
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
    kept += g_cooling_cost_cap * sizeof(float);
#endif
    kept += g_domain_particle_leaf_cap * sizeof(int) + g_local_leaf_counts_cap * sizeof(int);
    if(kept <= GIZMO_SUMCOST_RETAIN_CAP_BYTES) {return;}
    if(g_sumcost_flt_cap * sizeof(float) + g_sumcost_int_cap * sizeof(int) > GIZMO_SUMCOST_RETAIN_CAP_BYTES / 2)
    {
        free(g_sumcost_flt); g_sumcost_flt = NULL; g_sumcost_flt_cap = 0;
        free(g_sumcost_int); g_sumcost_int = NULL; g_sumcost_int_cap = 0;
    }
#if (DOMAIN_TIMEBINS == 1)
    if(!domainBinGravCost && g_bin_cost_buf)
    {
        free(g_bin_cost_buf); g_bin_cost_buf = NULL; g_bin_cost_cap = 0;
    }
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    if(!domainWorkSubcycle && g_subcycle_cost_buf)
    {
        free(g_subcycle_cost_buf); g_subcycle_cost_buf = NULL; g_subcycle_cost_cap = 0;
    }
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
    if(!domainWorkCooling && g_cooling_cost_buf)
    {
        free(g_cooling_cost_buf); g_cooling_cost_buf = NULL; g_cooling_cost_cap = 0;
    }
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
    if(!domainWorkGravBins && g_grav_band_cost_buf)
    {
        free(g_grav_band_cost_buf); g_grav_band_cost_buf = NULL; g_grav_band_cost_cap = 0;
    }
#endif
    if(allow_leaf_free && !g_domain_particle_leaf_valid && g_domain_particle_leaf)
    {
        free(g_domain_particle_leaf); g_domain_particle_leaf = NULL;
        g_domain_particle_leaf_cap = 0; g_domain_particle_leaf_n = 0;
    }
    if(allow_leaf_free && !g_local_leaf_counts_valid && g_local_leaf_counts)
    {
        free(g_local_leaf_counts); g_local_leaf_counts = NULL;
        g_local_leaf_counts_cap = 0; g_local_leaf_counts_n = 0;
    }
}

void domain_sumcost_release(void)
{
    free(g_sumcost_flt); g_sumcost_flt = NULL; g_sumcost_flt_cap = 0;
    free(g_sumcost_int); g_sumcost_int = NULL; g_sumcost_int_cap = 0;
    std::vector<unsigned char>().swap(g_sumcost_leaf_touched);
    std::vector<int>().swap(g_sumcost_leaf_to_dense);
    std::vector<int>().swap(g_sumcost_dense_to_leaf);
#if (DOMAIN_TIMEBINS == 1)
    free(g_bin_cost_buf); g_bin_cost_buf = NULL; g_bin_cost_cap = 0;
    domainBinGravCost = NULL; domainBinHydroCost = NULL;
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    free(g_subcycle_cost_buf); g_subcycle_cost_buf = NULL; g_subcycle_cost_cap = 0;
    domainWorkSubcycle = NULL;
    NumSubcycleBands = 1;
    g_subcycle_bands_filled = 1;
#if !(DOMAIN_TIMEBINS == 1)
    NumSubcycleTotalBands = 1;
    NumSubcycleHiBands = 0;
    g_subcycle_total_bands_filled = 1;
    g_prev_sub_band_mask = 0ULL;
    g_prev_sub_hi_active = 0;
    g_prev_sub_hi_band_mask = 0ULL;
#endif
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
    free(g_cooling_cost_buf); g_cooling_cost_buf = NULL; g_cooling_cost_cap = 0;
    domainWorkCooling = NULL;
    CoolingWorkActive = 0;
    NumCoolingBands = 0;
    g_cooling_bands_filled = 0;
    g_prev_cool_active = 0;
    g_prev_cool_band_mask = 0ULL;
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
    free(g_grav_band_cost_buf); g_grav_band_cost_buf = NULL; g_grav_band_cost_cap = 0;
    domainWorkGravBins = NULL;
    GravBandsActive = 0;
    NumGravBands = 0;
    g_grav_bands_filled = 0;
    g_prev_grav_band_mask = 0ULL;
#endif
    free(g_domain_particle_leaf); g_domain_particle_leaf = NULL;
    g_domain_particle_leaf_cap = 0; g_domain_particle_leaf_n = 0; domain_particle_leaf_invalidate();
    free(g_local_leaf_counts); g_local_leaf_counts = NULL;
    g_local_leaf_counts_cap = 0; g_local_leaf_counts_n = 0; g_local_leaf_counts_valid = 0;
}

void domain_sumCost(void)
{
  domain_sumCost_ex(0);
}

void domain_sumCost_ex(int skip_walk_toptree)
{
  domain_sumCost_impl(skip_walk_toptree, 0);
}

static void domain_sumCost_impl(int skip_walk_toptree, int reuse_device_hist)
{
  const double domain_sumcost_t0 = my_second();
  int i, n;
  if(!skip_walk_toptree || NTopleaves <= 0)
  {
      NTopleaves = 0;
      domain_walktoptree(0);
  }

  const size_t ntl = (size_t)(NTopleaves > 0 ? NTopleaves : 1);
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
  const int nsub_alloc = (NumSubcycleBands > 1) ? NumSubcycleBands : 1;
#else
  const int nsub_alloc = 0;
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
  const int ncool_alloc = (CoolingWorkActive && NumCoolingBands > 0) ? NumCoolingBands : 0;
  const int add_cool_to_wk = (ncool_alloc > 0 && CoolingWorkNormFactor > 0.0 && topNodes == NULL && !domain_no_work_recorded) ? 1 : 0;
#else
  const int ncool_alloc = 0;
  const int add_cool_to_wk = 0;
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
  const int ngrav_alloc = (GravBandsActive && NumGravBands > 1) ? NumGravBands : 0;
#else
  const int ngrav_alloc = 0;
#endif
#if !(DOMAIN_TIMEBINS == 1)
  const int fuse_work_allreduce = ((nsub_alloc + ncool_alloc + ngrav_alloc) > 0 && NTopleaves <= INT_MAX / (2 + nsub_alloc + ncool_alloc + ngrav_alloc)) ? 1 : 0;
#else
  const int fuse_work_allreduce = 0;
#endif
#if !(DOMAIN_TIMEBINS == 1) && defined(TRANSPORT_SUBCYCLE_CELL_LEVELS)
  const int add_sub_to_wk = (nsub_alloc > 0 && SubcycleWorkNormFactor > 0.0 && topNodes == NULL) ? 1 : 0;
#else
  const int add_sub_to_wk = 0;
#endif
  float *local_work_pair  = (float *) mymalloc("local_work_pair",  (fuse_work_allreduce ? (size_t)(2 + nsub_alloc + ncool_alloc + ngrav_alloc) : (size_t) 2) * ntl * sizeof(float));
  int   *local_count_pair = (int *)   mymalloc("local_count_pair", 2 * ntl * sizeof(int));
  float *local_domainWork    = local_work_pair;
  float *local_domainWorkGas = local_work_pair + ntl;
  int   *local_domainCount    = local_count_pair;
  int   *local_domainCountGas = local_count_pair + ntl;

  /* Prepare per-particle cached leaf array (grow-only, freed in domain_sumcost_release()). */
  domain_particle_leaf_invalidate();
  g_local_leaf_counts_valid = 0;
  int *pleaf_out = NULL;
  if(!g_domain_gpu_light_cost_active && NumPart > 0)
  {
      if((size_t) NumPart > g_domain_particle_leaf_cap)
      {
          int *nl = (int *) realloc(g_domain_particle_leaf, (size_t) NumPart * sizeof(int));
          if(nl) {g_domain_particle_leaf = nl; g_domain_particle_leaf_cap = (size_t) NumPart;}
          else   {free(g_domain_particle_leaf); g_domain_particle_leaf = NULL; g_domain_particle_leaf_cap = 0;}
      }
      pleaf_out = (g_domain_particle_leaf && (size_t) NumPart <= g_domain_particle_leaf_cap) ? g_domain_particle_leaf : NULL;
  }

  int aux_alloc_ok = 1;
#if (DOMAIN_TIMEBINS == 1)
  /* Persistent contiguous per-timebin cost buffer [domainBinGravCost | domainBinHydroCost],
   * avoiding 20 MB/call calloc/free page-fault storms and enabling a single combined Allreduce. */
  const int ntb = NumTimeBinsToBeBalanced;
  const size_t bin_elems_alloc = (size_t)(ntb > 0 ? ntb : 1) * ntl;
  const size_t bin_need = 2 * bin_elems_alloc;
  if(bin_need > g_bin_cost_cap)
  {
      free(g_bin_cost_buf);
      g_bin_cost_buf = (float *) malloc(bin_need * sizeof(float));
      g_bin_cost_cap = g_bin_cost_buf ? bin_need : 0;
  }
  domainBinGravCost  = g_bin_cost_buf;
  domainBinHydroCost = g_bin_cost_buf ? (g_bin_cost_buf + bin_elems_alloc) : NULL;
  if(!g_bin_cost_buf) {aux_alloc_ok = 0;}
  int last_k_for_bin[TIMEBINS];
  domain_build_timebin_last_k(last_k_for_bin);
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
  const size_t sub_elems_alloc = (size_t) nsub_alloc * ntl;
  if(sub_elems_alloc > g_subcycle_cost_cap)
  {
      free(g_subcycle_cost_buf);
      g_subcycle_cost_buf = (float *) malloc(sub_elems_alloc * sizeof(float));
      g_subcycle_cost_cap = g_subcycle_cost_buf ? sub_elems_alloc : 0;
  }
  domainWorkSubcycle = g_subcycle_cost_buf;
  g_subcycle_bands_filled = g_subcycle_cost_buf ? nsub_alloc : 1;
#if !(DOMAIN_TIMEBINS == 1)
  g_subcycle_total_bands_filled = (g_subcycle_cost_buf && nsub_alloc > 1) ? NumSubcycleTotalBands : 1;
#endif
  if(!g_subcycle_cost_buf) {aux_alloc_ok = 0;}
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
  if(ncool_alloc > 0)
  {
      const size_t cool_elems_alloc = (size_t) ncool_alloc * ntl;
      if(cool_elems_alloc > g_cooling_cost_cap)
      {
          free(g_cooling_cost_buf);
          g_cooling_cost_buf = (float *) malloc(cool_elems_alloc * sizeof(float));
          g_cooling_cost_cap = g_cooling_cost_buf ? cool_elems_alloc : 0;
      }
      domainWorkCooling = g_cooling_cost_buf;
      g_cooling_bands_filled = g_cooling_cost_buf ? ncool_alloc : 0;
      if(!g_cooling_cost_buf) {aux_alloc_ok = 0;}
  }
  else
  {
      domainWorkCooling = NULL;
      g_cooling_bands_filled = 0;
  }
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
  if(ngrav_alloc > 0)
  {
      const size_t grav_elems_alloc = (size_t) ngrav_alloc * ntl;
      if(grav_elems_alloc > g_grav_band_cost_cap)
      {
          free(g_grav_band_cost_buf);
          g_grav_band_cost_buf = (float *) malloc(grav_elems_alloc * sizeof(float));
          g_grav_band_cost_cap = g_grav_band_cost_buf ? grav_elems_alloc : 0;
      }
      domainWorkGravBins = g_grav_band_cost_buf;
      g_grav_bands_filled = g_grav_band_cost_buf ? ngrav_alloc : 0;
      if(!g_grav_band_cost_buf) {aux_alloc_ok = 0;}
  }
  else
  {
      domainWorkGravBins = NULL;
      g_grav_bands_filled = 0;
  }
#endif
  {
      int aux_alloc_all = 0;
      MPI_Allreduce(&aux_alloc_ok, &aux_alloc_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
      if(!aux_alloc_all)
      {
          if(!aux_alloc_ok)
          {
              fprintf(stderr, "domain_sumCost: rank %d failed to allocate auxiliary cost buffers (NTopleaves=%d)\n",
                      ThisTask, NTopleaves);
              fflush(stderr);
          }
          myfree(local_count_pair);
          myfree(local_work_pair);
          endrun(912340);
          gizmo_exit_bad_stop_if_requested("domain_sumCost:aux_alloc");
          g_domain_phase_diag.sumcost += timediff(domain_sumcost_t0, my_second());
          return;
      }
  }

  PRINT_STATUS(" ..NTopleaves= %d  NTopnodes=%d (space for %d)", NTopleaves, NTopnodes, MaxTopNodes);

  /* Cost accumulation: each particle adds the work recorded since the last production decomposition
     (domain_compute_particle_costs). With DOMAIN_TIMEBINS=1, each particle accumulates its raw work
     into ONLY its finest matching listed bin last_k[bin] (O(1) writes instead of O(ntb) strided writes);
     after the single Allreduce, a fast O(ntb * NTopleaves) suffix sum propagates work to coarser bins,
     applies GravCostNormFactors/HydroCostNormFactors, and forms domainWork[]. */
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && !(DOMAIN_TIMEBINS == 1)
  #define DOMAIN_SUMCOST_SUBCYCLE_PART(n, no, stride, wk, wsub, add_to_wk) \
    if(SubcycleWorkNormFactor > 0.0 && dp_type(n) == 0) { \
        if(nsub_alloc > 1) { \
            const int tb_ = (int) dp_timebin(n); \
            if(tb_ >= 0 && tb_ < TIMEBINS) { \
                const double raw_s_ = dp_subcycle_raw_work(n); \
                if(raw_s_ > 0.0) { \
                    const int sb_ = (int) SubcycleBandForBin[tb_]; \
                    if(sb_ >= 0 && sb_ < NumSubcycleTotalBands && sb_ < nsub_alloc) {wsub[(size_t) sb_ * (size_t)(stride) + (size_t)(no)] += (float) raw_s_;} \
                    if(NumSubcycleHiBands > 0) { \
                        const double raw_shi_ = dp_subcycle_hifreq_raw_work(n); \
                        if(raw_shi_ > 0.0) { \
                            const int sb_hi_ = (int) SubcycleHiBandForBin[tb_]; \
                            const int hi_slot_ = NumSubcycleTotalBands + sb_hi_; \
                            if(sb_hi_ >= 0 && sb_hi_ < NumSubcycleHiBands && hi_slot_ < nsub_alloc) {wsub[(size_t) hi_slot_ * (size_t)(stride) + (size_t)(no)] += (float) raw_shi_;} \
                        } \
                    } \
                    if(add_to_wk) { \
                        wk[no] += (float)(SubcycleWorkNormFactor * raw_s_ * domain_subcycle_freq_scale(tb_, SubcycleWorkRefBin)); \
                    } \
                } \
            } \
        } else { \
            const float sw_ = (float)(SubcycleWorkNormFactor * domain_subcycle_work(n)); \
            if(sw_ > 0.0f) {if(add_to_wk) {wk[no] += sw_;} wsub[no] += sw_;} \
        } \
    }
#elif defined(TRANSPORT_SUBCYCLE_CELL_LEVELS)
  #define DOMAIN_SUMCOST_SUBCYCLE_PART(n, no, stride, wk, wsub, add_to_wk) \
    if(SubcycleWorkNormFactor > 0.0) { \
        const float sw_ = (float)(SubcycleWorkNormFactor * domain_subcycle_work(n)); \
        if(sw_ > 0.0f) {if(add_to_wk) {wk[no] += sw_;} wsub[no] += sw_;} }
#else
  #define DOMAIN_SUMCOST_SUBCYCLE_PART(n, no, stride, wk, wsub, add_to_wk)
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
  #define DOMAIN_SUMCOST_COOLING_PART(n, no, stride, wk, wcool, add_to_wk) \
    if(ncool_alloc > 0 && CoolingWorkNormFactor > 0.0 && dp_type(n) == 0) { \
        const int tb_c_ = (int) dp_timebin(n); \
        if(tb_c_ >= 0 && tb_c_ < TIMEBINS) { \
            const double raw_c_ = dp_cooling_raw_work(n); \
            if(raw_c_ > 0.0) { \
                const int cb_ = (int) CoolingBandForBin[tb_c_]; \
                if(cb_ >= 0 && cb_ < ncool_alloc) {wcool[(size_t) cb_ * (size_t)(stride) + (size_t)(no)] += (float) raw_c_;} \
                if(add_to_wk) {wk[no] += (float)(CoolingWorkNormFactor * raw_c_ * domain_gas_freq_scale(tb_c_, GasWorkRefBin));} \
            } \
        } \
    }
#else
  #define DOMAIN_SUMCOST_COOLING_PART(n, no, stride, wk, wcool, add_to_wk)
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
  #define DOMAIN_SUMCOST_GRAV_BAND_PART(n, no, stride, wgrav) \
    if(ngrav_alloc > 0 && wgrav != NULL) { \
        const int gb_bin_ = domain_work_bin(dp_min_grav_bin(n), (int) dp_timebin(n)); \
        if(gb_bin_ >= 0 && gb_bin_ < TIMEBINS) { \
            const int gb_ = (int) GravBandForBin[gb_bin_]; \
            if(gb_ >= 0 && gb_ < ngrav_alloc) {wgrav[(size_t) gb_ * (size_t)(stride) + (size_t)(no)] += (float) domain_gravity_work(n);} \
        } \
        const double sw_g_ = domain_stellar_work(n); \
        if(sw_g_ > 0.0) { \
            const int sb_bin_ = domain_stellar_work_bin(n); \
            if(sb_bin_ >= 0 && sb_bin_ < TIMEBINS) { \
                const int sgb_ = (int) GravBandForBin[sb_bin_]; \
                if(sgb_ >= 0 && sgb_ < ngrav_alloc) {wgrav[(size_t) sgb_ * (size_t)(stride) + (size_t)(no)] += (float) sw_g_;} \
            } \
        } \
    }
#else
  #define DOMAIN_SUMCOST_GRAV_BAND_PART(n, no, stride, wgrav)
#endif
#if defined(DOMAIN_TIMEBINS) && (DOMAIN_TIMEBINS == 1)
  #define DOMAIN_SUMCOST_PARTICLE_BODY(n, no, stride, wk, wkg, cnt, cntg) \
    { const double grav_work_ = domain_gravity_work(n), stellar_work_ = domain_stellar_work(n); \
      const int grav_bin_ = domain_work_bin(dp_min_grav_bin(n), dp_timebin(n)); \
      const int lg_ = domain_timebin_last_k_lookup(last_k_for_bin, grav_bin_, ntb); \
      if(lg_ >= 0 && grav_work_ > 0.0) {my_binGravCost[(size_t) lg_ * (size_t) (stride) + (size_t) (no)] += (float) grav_work_;} \
      if(stellar_work_ > 0.0) { \
          const int ls_ = domain_timebin_last_k_lookup(last_k_for_bin, domain_stellar_work_bin(n), ntb); \
          if(ls_ >= 0) {my_binGravCost[(size_t) ls_ * (size_t) (stride) + (size_t) (no)] += (float) stellar_work_;} } \
      if(dp_type(n) == 0) { \
          const int lh_ = domain_timebin_last_k_lookup(last_k_for_bin, domain_work_bin(dp_min_hydro_bin(n), dp_timebin(n)), ntb); \
          if(lh_ >= 0) {my_binHydroCost[(size_t) lh_ * (size_t) (stride) + (size_t) (no)] += (float) domain_hydro_bin_work(n);} \
          wkg[no] += particle_hydro_cost[n]; cntg[no] += 1; } \
      DOMAIN_SUMCOST_SUBCYCLE_PART(n, no, stride, wk, my_workSubcycle, 0) \
      cnt[no] += 1; }
#else
  #define DOMAIN_SUMCOST_PARTICLE_BODY(n, no, stride, wk, wkg, cnt, cntg) \
    { wk[no] += particle_total_cost[n]; \
      DOMAIN_SUMCOST_SUBCYCLE_PART(n, no, stride, wk, my_workSubcycle, add_sub_to_wk) \
      DOMAIN_SUMCOST_COOLING_PART(n, no, stride, wk, my_workCooling, add_cool_to_wk) \
      DOMAIN_SUMCOST_GRAV_BAND_PART(n, no, stride, my_workGrav) \
      cnt[no] += 1; \
      if(dp_type(n) == 0) {wkg[no] += particle_hydro_cost[n]; cntg[no] += 1;} }
#endif

  int parallel_ran = 0;
  int gpu_sumcost_ran = 0;
  if(g_domain_gpu_light_cost_active && topNodes == NULL && NTopleaves > 0 && !domain_no_work_recorded)
  {
      struct GpuDomainSumCostParams sp;
#if (DOMAIN_TIMEBINS == 1)
      domain_fill_gpu_sumcost_params(sp, nsub_alloc, add_sub_to_wk, ncool_alloc, add_cool_to_wk, 0, ntb, last_k_for_bin);
#else
      domain_fill_gpu_sumcost_params(sp, nsub_alloc, add_sub_to_wk, ncool_alloc, add_cool_to_wk, ngrav_alloc, 0, NULL);
#endif
      if(reuse_device_hist)
      {
          gpu_sumcost_ran = gpu_domain_sumcost_leaves_copy_d2h(
              &sp, local_domainWork, local_domainWorkGas,
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
              domainWorkSubcycle,
#else
              NULL,
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
              domainWorkCooling,
#else
              NULL,
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
              domainWorkGravBins,
#else
              NULL,
#endif
              local_domainCount, local_domainCountGas,
#if (DOMAIN_TIMEBINS == 1)
              domainBinGravCost, domainBinHydroCost
#else
              NULL, NULL
#endif
          );
      }
      if(!gpu_sumcost_ran)
      {
          gpu_sumcost_ran = gpu_domain_sumcost_leaves(
              &sp, local_domainWork, local_domainWorkGas,
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
              domainWorkSubcycle,
#else
              NULL,
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
              domainWorkCooling,
#else
              NULL,
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
              domainWorkGravBins,
#else
              NULL,
#endif
              local_domainCount, local_domainCountGas,
#if (DOMAIN_TIMEBINS == 1)
              domainBinGravCost, domainBinHydroCost
#else
              NULL, NULL
#endif
          );
      }
      if(gpu_sumcost_ran)
      {
          parallel_ran = 1;
          g_domain_particle_leaf_n = NumPart;
          g_domain_particle_leaf_on_device = 1;
          g_domain_phase_diag.gpu_sumcost_ok++;
      }
      else
      {
          /* Rare GPU sumcost decline: materialize host particle_total_cost/hydro_cost & pleaf_out for host fallback. */
          g_domain_gpu_light_cost_active = 0;
          if(NumPart > 0)
          {
              if((size_t) NumPart > g_domain_particle_leaf_cap)
              {
                  int *nl = (int *) realloc(g_domain_particle_leaf, (size_t) NumPart * sizeof(int));
                  if(nl) {g_domain_particle_leaf = nl; g_domain_particle_leaf_cap = (size_t) NumPart;}
                  else   {free(g_domain_particle_leaf); g_domain_particle_leaf = NULL; g_domain_particle_leaf_cap = 0;}
              }
              pleaf_out = (g_domain_particle_leaf && (size_t) NumPart <= g_domain_particle_leaf_cap) ? g_domain_particle_leaf : NULL;
          }
      }
  }
  std::vector<float> fallback_total_cost, fallback_hydro_cost;
  if(!gpu_sumcost_ran && (!particle_total_cost || !particle_hydro_cost) && NumPart > 0)
  {
      g_domain_gpu_light_host_touched = 1;
      fallback_total_cost.resize((size_t) NumPart, 0.0f);
      fallback_hydro_cost.resize((size_t) NumPart, 0.0f);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(NumPart >= 4096)
#endif
      for(int ii_ = 0; ii_ < NumPart; ii_++)
      {
          const double gw_ = domain_gravity_work(ii_) + domain_stellar_work(ii_);
          double hw_ = (P[ii_].Type == 0) ? (double) CellP[ii_].HydroWorkEstimate : 0.0;
          if(g_domain_gpu_light_prepay && P[ii_].Type == 0 && TimeBinActive[P[ii_].TimeBin]) {hw_ += domain_gas_work_weight_core(ii_, P, CellP);}
          fallback_total_cost[(size_t) ii_] = (float)(gw_ * g_domain_gpu_light_inv_grav + hw_ * g_domain_gpu_light_inv_hydro);
          fallback_hydro_cost[(size_t) ii_] = (float) hw_;
      }
      particle_total_cost = fallback_total_cost.data();
      particle_hydro_cost = fallback_hydro_cost.data();
  }
#ifdef _OPENMP
  const int nth = omp_get_max_threads();
  if(!parallel_ran && nth > 1 && NTopleaves > 0 && pleaf_out != NULL && gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, NumPart))
  {
    /* Compact touched-leaf per-thread histograms: each rank's particles only touch ~NTopleaves/NTask
     * leaves (e.g. ~600 out of 587,000 at 1,024 ranks). Retain scratch arrays across calls so clearing
     * leaf_touched is O(prev_k_touched) (~600 writes) instead of malloc + 587k memset every repartition,
     * and parallelize the touched-leaf compaction scan over NTopleaves with OpenMP. */
    std::vector<unsigned char> &leaf_touched = g_sumcost_leaf_touched;
    std::vector<int> &leaf_to_dense = g_sumcost_leaf_to_dense;
    std::vector<int> &dense_to_leaf = g_sumcost_dense_to_leaf;
    bool compact_ok = true;
    try {
      if(leaf_touched.size() != (size_t) NTopleaves) {
        leaf_touched.assign((size_t) NTopleaves, 0);
        leaf_to_dense.assign((size_t) NTopleaves, -1);
      } else {
        for(int l : dense_to_leaf) {
          if(l >= 0 && l < NTopleaves) {
            leaf_touched[(size_t) l] = 0;
            leaf_to_dense[(size_t) l] = -1;
          }
        }
      }
      dense_to_leaf.clear();
    } catch(const std::bad_alloc &) {
      compact_ok = false;
      std::vector<unsigned char>().swap(leaf_touched);
      std::vector<int>().swap(leaf_to_dense);
      std::vector<int>().swap(dense_to_leaf);
    }
    if(compact_ok)
    {
      int walked_on_gpu = 0;
#ifdef SUBFIND
      if(topNodes == NULL && GrNr < 0)
#else
      if(topNodes == NULL)
#endif
      {
        walked_on_gpu = gpu_domain_walk_topleaves(domain_keys_device_only ? nullptr : Key, NumPart, NTopnodes, NTopleaves, pleaf_out, leaf_touched.data());
      }
      if(!walked_on_gpu)
      {
        domain_materialize_keys();
        #pragma omp parallel for schedule(static) num_threads(nth)
        for(int p = 0; p < NumPart; p++)
        {
#ifdef SUBFIND
          if(dp_skip(p)) {pleaf_out[p] = -1; continue;}
#endif
          const int leaf = domain_toptree_leaf(Key[p], topNodes);
          pleaf_out[p] = leaf;
#if defined(OTH_P0_SCOREBOARD) && defined(OTH_B0_CENSUS)
          oth_b0_light_host_member(p, leaf);
#endif
          if(leaf >= 0 && leaf < NTopleaves) {__atomic_store_n(&leaf_touched[(size_t) leaf], (unsigned char) 1, __ATOMIC_RELAXED);}
        }
      }
      int k_touched = 0;
      if(NTopleaves >= 32768)
      {
        std::vector<int> thr_cnt, thr_off;
        try {
          thr_cnt.assign((size_t) nth, 0);
          thr_off.assign((size_t) nth, 0);
        } catch(const std::bad_alloc &) {
          compact_ok = false;
        }
        if(compact_ok)
        {
          /* Single parallel region using actual team size omp_get_num_threads() for count,
           * single-threaded prefix sum + resize, and scatter so reduced OpenMP teams never
           * leave tail leaves unscanned. */
          #pragma omp parallel num_threads(nth)
          {
            const int n_act = omp_get_num_threads();
            const int tid = omp_get_thread_num();
            const int l0 = (int)(((long long) tid * NTopleaves) / n_act);
            const int l1 = (int)(((long long)(tid + 1) * NTopleaves) / n_act);
            int cnt = 0;
            for(int l = l0; l < l1; l++) {if(leaf_touched[(size_t) l]) {cnt++;}}
            if(tid < nth) {thr_cnt[(size_t) tid] = cnt;}
            #pragma omp barrier
            #pragma omp single
            {
              int tot = 0;
              const int nt_use = (n_act < nth) ? n_act : nth;
              for(int t = 0; t < nt_use; t++) {thr_off[(size_t) t] = tot; tot += thr_cnt[(size_t) t];}
              k_touched = tot;
              try {
                dense_to_leaf.resize((size_t) k_touched);
              } catch(const std::bad_alloc &) {
                compact_ok = false;
              }
            }
            if(compact_ok && tid < nth)
            {
              int d_idx = thr_off[(size_t) tid];
              for(int l = l0; l < l1; l++) {
                if(leaf_touched[(size_t) l]) {
                  leaf_to_dense[(size_t) l] = d_idx;
                  dense_to_leaf[(size_t) d_idx] = l;
                  d_idx++;
                }
              }
            }
          }
        }
      }
      else
      {
        for(int l = 0; l < NTopleaves; l++) {if(leaf_touched[(size_t) l]) {k_touched++;}}
        try {
          dense_to_leaf.resize((size_t) k_touched);
        } catch(const std::bad_alloc &) {
          compact_ok = false;
        }
        if(compact_ok)
        {
          int d_idx = 0;
          for(int l = 0; l < NTopleaves; l++)
          {
            if(leaf_touched[(size_t) l])
            {
              leaf_to_dense[(size_t) l] = d_idx;
              dense_to_leaf[(size_t) d_idx] = l;
              d_idx++;
            }
          }
        }
      }
      if(!compact_ok)
      {
        /* Discard all three retained vectors on any allocation failure so stale marks
         * in leaf_touched can never persist into a subsequent call. */
        std::vector<unsigned char>().swap(leaf_touched);
        std::vector<int>().swap(leaf_to_dense);
        std::vector<int>().swap(dense_to_leaf);
      }
      if(compact_ok)
      {
        const size_t k_stride = (size_t) (k_touched > 0 ? k_touched : 1);
#if (DOMAIN_TIMEBINS == 1)
        const size_t bin_elems_k = (size_t) ntb * k_stride;
        size_t flt_per_thr = 2 * k_stride + 2 * bin_elems_k;
#else
        size_t flt_per_thr = 2 * k_stride;
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
        const size_t sub_off = flt_per_thr;
        flt_per_thr += (size_t) nsub_alloc * k_stride;
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
        const size_t cool_off = flt_per_thr;
        flt_per_thr += (size_t) ncool_alloc * k_stride;
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
        const size_t grav_off = flt_per_thr;
        flt_per_thr += (size_t) ngrav_alloc * k_stride;
#endif
        const size_t int_per_thr = 2 * k_stride;
        const size_t want_flt = (size_t) nth * flt_per_thr;
        const size_t want_int = (size_t) nth * int_per_thr;
        const size_t want_bytes = want_flt * sizeof(float) + want_int * sizeof(int);

        float *flt_buf = NULL;
        int   *int_buf = NULL;
        int    transient = 0;
        if(want_flt <= g_sumcost_flt_cap && want_int <= g_sumcost_int_cap && g_sumcost_flt && g_sumcost_int)
        {
          flt_buf = g_sumcost_flt;
          int_buf = g_sumcost_int;
        }
        else
        {
          free(g_sumcost_flt); g_sumcost_flt = NULL; g_sumcost_flt_cap = 0;
          free(g_sumcost_int); g_sumcost_int = NULL; g_sumcost_int_cap = 0;
          if(want_bytes <= GIZMO_SUMCOST_RETAIN_CAP_BYTES)
          {
            flt_buf = (float *) malloc(want_flt * sizeof(float));
            int_buf = (int *)   malloc(want_int * sizeof(int));
            if(flt_buf && int_buf)
            {
              g_sumcost_flt = flt_buf; g_sumcost_flt_cap = want_flt;
              g_sumcost_int = int_buf; g_sumcost_int_cap = want_int;
            }
            else
            {
              free(flt_buf); free(int_buf);
              flt_buf = NULL; int_buf = NULL;
            }
          }
          else
          {
            flt_buf = (float *) malloc(want_flt * sizeof(float));
            int_buf = (int *)   malloc(want_int * sizeof(int));
            if(flt_buf && int_buf) {transient = 1;}
            else {free(flt_buf); free(int_buf); flt_buf = NULL; int_buf = NULL;}
          }
        }

        if(flt_buf && int_buf)
        {
          #pragma omp parallel num_threads(nth)
          {
            const int n_actual = omp_get_num_threads();
            const int tid = omp_get_thread_num();
            /* Parallel zero of dense rank output arrays + tiny L2-resident thread histograms. */
            #pragma omp for schedule(static) nowait
            for(int k_ = 0; k_ < NTopleaves; k_++)
            {
              local_domainWork[k_]     = 0.0f;
              local_domainWorkGas[k_]  = 0.0f;
              local_domainCount[k_]    = 0;
              local_domainCountGas[k_] = 0;
            }
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
            const size_t full_sub_elems = (size_t) nsub_alloc * (size_t) NTopleaves;
            #pragma omp for schedule(static) nowait
            for(size_t k_ = 0; k_ < full_sub_elems; k_++)
            {
              domainWorkSubcycle[k_]   = 0.0f;
            }
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
            if(ncool_alloc > 0 && domainWorkCooling != NULL)
            {
              const size_t full_cool_elems = (size_t) ncool_alloc * (size_t) NTopleaves;
              #pragma omp for schedule(static) nowait
              for(size_t k_ = 0; k_ < full_cool_elems; k_++)
              {
                domainWorkCooling[k_] = 0.0f;
              }
            }
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
            if(ngrav_alloc > 0 && domainWorkGravBins != NULL)
            {
              const size_t full_grav_elems = (size_t) ngrav_alloc * (size_t) NTopleaves;
              #pragma omp for schedule(static) nowait
              for(size_t k_ = 0; k_ < full_grav_elems; k_++)
              {
                domainWorkGravBins[k_] = 0.0f;
              }
            }
#endif
#if (DOMAIN_TIMEBINS == 1)
            const size_t full_bin_elems = (size_t) ntb * (size_t) NTopleaves;
            #pragma omp for schedule(static) nowait
            for(size_t k_ = 0; k_ < full_bin_elems; k_++)
            {
              domainBinGravCost[k_]  = 0.0f;
              domainBinHydroCost[k_] = 0.0f;
            }
#endif
            float *my_flt = flt_buf + (size_t) tid * flt_per_thr;
            int   *my_int = int_buf + (size_t) tid * int_per_thr;
            memset(my_flt, 0, flt_per_thr * sizeof(float));
            memset(my_int, 0, int_per_thr * sizeof(int));

            float *my_domainWork    = my_flt;
            float *my_domainWorkGas = my_flt + k_stride;
            int   *my_domainCount    = my_int;
            int   *my_domainCountGas = my_int + k_stride;
#if (DOMAIN_TIMEBINS == 1)
            float *my_binGravCost  = my_flt + 2 * k_stride;
            float *my_binHydroCost = my_binGravCost + bin_elems_k;
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
            float *my_workSubcycle = my_flt + sub_off;
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
            float *my_workCooling = (ncool_alloc > 0) ? (my_flt + cool_off) : NULL;
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
            float *my_workGrav = (ngrav_alloc > 0) ? (my_flt + grav_off) : NULL;
#endif

            #pragma omp for schedule(static)
            for(int p = 0; p < NumPart; p++)
            {
              const int leaf = pleaf_out[p];
              if(leaf < 0 || leaf >= NTopleaves) {continue;}
              const int d = leaf_to_dense[(size_t) leaf];
              if(d < 0) {continue;}
              DOMAIN_SUMCOST_PARTICLE_BODY(p, d, k_stride, my_domainWork, my_domainWorkGas, my_domainCount, my_domainCountGas)
            }

            /* Implicit barrier above guarantees BOTH dense zeroing and per-thread histograms finished.
             * Reduce ONLY the k_touched entries in exact ascending thread order (0..n_actual-1). */
            #pragma omp for schedule(static)
            for(int d = 0; d < k_touched; d++)
            {
              const int leaf = dense_to_leaf[(size_t) d];
              float sw = 0.0f, swg = 0.0f;
              int   sc = 0, scg = 0;
              for(int t_ = 0; t_ < n_actual; t_++)
              {
                const float *tf = flt_buf + (size_t) t_ * flt_per_thr;
                const int   *ti = int_buf + (size_t) t_ * int_per_thr;
                sw  += tf[d];
                swg += tf[k_stride + (size_t) d];
                sc  += ti[d];
                scg += ti[k_stride + (size_t) d];
              }
              local_domainWork[leaf]     = sw;
              local_domainWorkGas[leaf]  = swg;
              local_domainCount[leaf]    = sc;
              local_domainCountGas[leaf] = scg;
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
              for(int sb_ = 0; sb_ < nsub_alloc; sb_++)
              {
                const size_t sd = sub_off + (size_t) sb_ * k_stride + (size_t) d;
                float ssub = 0.0f;
                for(int t_ = 0; t_ < n_actual; t_++)
                {
                  const float *tf = flt_buf + (size_t) t_ * flt_per_thr;
                  ssub += tf[sd];
                }
                domainWorkSubcycle[(size_t) sb_ * (size_t) NTopleaves + (size_t) leaf] = ssub;
              }
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
              if(ncool_alloc > 0 && domainWorkCooling != NULL)
              {
                for(int cb_ = 0; cb_ < ncool_alloc; cb_++)
                {
                  const size_t cd = cool_off + (size_t) cb_ * k_stride + (size_t) d;
                  float scool = 0.0f;
                  for(int t_ = 0; t_ < n_actual; t_++)
                  {
                    const float *tf = flt_buf + (size_t) t_ * flt_per_thr;
                    scool += tf[cd];
                  }
                  domainWorkCooling[(size_t) cb_ * (size_t) NTopleaves + (size_t) leaf] = scool;
                }
              }
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
              if(ngrav_alloc > 0 && domainWorkGravBins != NULL)
              {
                for(int gb_ = 0; gb_ < ngrav_alloc; gb_++)
                {
                  const size_t gd = grav_off + (size_t) gb_ * k_stride + (size_t) d;
                  float sgrav = 0.0f;
                  for(int t_ = 0; t_ < n_actual; t_++)
                  {
                    const float *tf = flt_buf + (size_t) t_ * flt_per_thr;
                    sgrav += tf[gd];
                  }
                  domainWorkGravBins[(size_t) gb_ * (size_t) NTopleaves + (size_t) leaf] = sgrav;
                }
              }
#endif
#if (DOMAIN_TIMEBINS == 1)
              const size_t b_off_g = 2 * k_stride;
              const size_t b_off_h = b_off_g + bin_elems_k;
              for(int b_ = 0; b_ < ntb; b_++)
              {
                const size_t kd = (size_t) b_ * k_stride + (size_t) d;
                float sg = 0.0f, sh = 0.0f;
                for(int t_ = 0; t_ < n_actual; t_++)
                {
                  const float *tf = flt_buf + (size_t) t_ * flt_per_thr;
                  sg += tf[b_off_g + kd];
                  sh += tf[b_off_h + kd];
                }
                const size_t kl = (size_t) b_ * (size_t) NTopleaves + (size_t) leaf;
                domainBinGravCost[kl]  = sg;
                domainBinHydroCost[kl] = sh;
              }
#endif
            }
          }
          if(transient) {free(flt_buf); free(int_buf);}
          parallel_ran = 1;
        }
      }
    }
  }
#endif
  if(!parallel_ran)
  {
    const bool walked_on_gpu = domain_keys_device_only && pleaf_out &&
        gpu_domain_walk_topleaves(nullptr, NumPart, NTopnodes, NTopleaves, pleaf_out, nullptr);
    if(!walked_on_gpu) {domain_materialize_keys();}
#if defined(OTH_P0_SCOREBOARD) && defined(OTH_B0_CENSUS)
    if(oth_b0_light_index()) {b0->current_count = 0; b0->capture_complete = true;}
#endif
    for(i = 0; i < NTopleaves; i++)
    {
      local_domainWork[i] = 0;
      local_domainWorkGas[i] = 0;
      local_domainCount[i] = 0;
      local_domainCountGas[i] = 0;
    }
#if (DOMAIN_TIMEBINS == 1)
    for(size_t k_ = 0; k_ < (size_t) ntb * (size_t) NTopleaves; k_++) {domainBinGravCost[k_] = 0; domainBinHydroCost[k_] = 0;}
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    for(size_t k_ = 0; k_ < (size_t) nsub_alloc * (size_t) NTopleaves; k_++) {domainWorkSubcycle[k_] = 0;}
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
    if(ncool_alloc > 0 && domainWorkCooling != NULL)
    {
      for(size_t k_ = 0; k_ < (size_t) ncool_alloc * (size_t) NTopleaves; k_++) {domainWorkCooling[k_] = 0;}
    }
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
    if(ngrav_alloc > 0 && domainWorkGravBins != NULL)
    {
      for(size_t k_ = 0; k_ < (size_t) ngrav_alloc * (size_t) NTopleaves; k_++) {domainWorkGravBins[k_] = 0;}
    }
#endif
    for(n = 0; n < NumPart; n++)
    {
#ifdef SUBFIND
      if(dp_skip(n)) {if(pleaf_out) {pleaf_out[n] = -1;} continue;}
#endif
      int leaf = walked_on_gpu ? pleaf_out[n] : domain_toptree_leaf(Key[n], topNodes);
      if(pleaf_out) {pleaf_out[n] = leaf;}
#if defined(OTH_P0_SCOREBOARD) && defined(OTH_B0_CENSUS)
      oth_b0_light_host_member(n, leaf);
#endif
#if (DOMAIN_TIMEBINS == 1)
      float *my_binGravCost = domainBinGravCost;
      float *my_binHydroCost = domainBinHydroCost;
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
      float *my_workSubcycle = domainWorkSubcycle;
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
      float *my_workCooling = domainWorkCooling;
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
      float *my_workGrav = domainWorkGravBins;
#endif
      DOMAIN_SUMCOST_PARTICLE_BODY(n, leaf, NTopleaves, local_domainWork, local_domainWorkGas, local_domainCount, local_domainCountGas)
    }
  }
  if(!fallback_total_cost.empty()) {particle_total_cost = NULL; particle_hydro_cost = NULL;}
  if(pleaf_out) {g_domain_particle_leaf_n = NumPart; g_domain_particle_leaf_valid = 1;}
  g_local_leaf_counts_valid = 0;
  if(NTopleaves > 0)
  {
      const size_t need_lc = 2 * (size_t) NTopleaves;
      if(need_lc > g_local_leaf_counts_cap)
      {
          int *nlc = (int *) realloc(g_local_leaf_counts, need_lc * sizeof(int));
          if(nlc) {g_local_leaf_counts = nlc; g_local_leaf_counts_cap = need_lc;}
          else    {free(g_local_leaf_counts); g_local_leaf_counts = NULL; g_local_leaf_counts_cap = 0;}
      }
      if(g_local_leaf_counts && need_lc <= g_local_leaf_counts_cap)
      {
          memcpy(g_local_leaf_counts, local_count_pair, need_lc * sizeof(int));
          g_local_leaf_counts_n = NTopleaves;
          g_local_leaf_counts_valid = 1;
      }
  }
#undef DOMAIN_SUMCOST_PARTICLE_BODY
#undef DOMAIN_SUMCOST_SUBCYCLE_PART
#undef DOMAIN_SUMCOST_COOLING_PART
#undef DOMAIN_SUMCOST_GRAV_BAND_PART

  if(NTopleaves > 0)
  {
#if (DOMAIN_TIMEBINS == 1)
    /* domainWork[] will be computed from the reduced per-timebin arrays below; only domainWorkGas[] needs reduction here. */
    memcpy(domainWorkGas, local_domainWorkGas, (size_t) NTopleaves * sizeof(float));
    gizmo_mpi_allreduce_sum_hier_float_inplace(domainWorkGas, (size_t) NTopleaves);
    gizmo_mpi_allreduce_sum_hier_int_inplace(local_count_pair, 2 * (size_t) NTopleaves);
    memcpy(domainCount,    local_domainCount,    (size_t) NTopleaves * sizeof(int));
    memcpy(domainCountGas, local_domainCountGas, (size_t) NTopleaves * sizeof(int));
    /* Single combined node-hierarchical Allreduce over contiguous [domainBinGravCost | domainBinHydroCost]. */
    gizmo_mpi_allreduce_sum_hier_float_inplace(g_bin_cost_buf, 2 * (size_t) ntb * (size_t) NTopleaves);
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    gizmo_mpi_allreduce_sum_hier_float_inplace(domainWorkSubcycle, (size_t) NTopleaves);
#endif
    /* Suffix sum from finest listed bin (ntb-1) to coarsest (0), scale by per-bin normalization,
     * and derive composite domainWork[no] = sum_k(grav + hydro) + subcycle. */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, NTopleaves))
#endif
    for(int no = 0; no < NTopleaves; no++)
    {
      double acc_g = 0.0, acc_h = 0.0, wk_sum = 0.0;
      for(int k = ntb - 1; k >= 0; k--)
      {
        const size_t idx = (size_t) k * (size_t) NTopleaves + (size_t) no;
        acc_g += (double) domainBinGravCost[idx];
        acc_h += (double) domainBinHydroCost[idx];
        const float gn = (float)(GravCostNormFactors[k] * acc_g);
        const float hn = (float)(HydroCostNormFactors[k] * acc_h);
        domainBinGravCost[idx]  = gn;
        domainBinHydroCost[idx] = hn;
        wk_sum += (double) gn + (double) hn;
      }
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
      if(domainWorkSubcycle != NULL && SubcycleWorkNormFactor > 0.0) {wk_sum += (double) domainWorkSubcycle[no];}
#endif
      domainWork[no] = (float) wk_sum;
    }
#else
#if !(DOMAIN_TIMEBINS == 1)
    if(fuse_work_allreduce)
    {
      size_t off_f = 2 * ntl;
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
      const size_t sub_elems = (size_t) nsub_alloc * (size_t) NTopleaves;
      memcpy(local_work_pair + off_f, domainWorkSubcycle, sub_elems * sizeof(float));
      const size_t sub_off_f = off_f;
      off_f += sub_elems;
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
      const size_t cool_elems = (size_t) ncool_alloc * (size_t) NTopleaves;
      const size_t cool_off_f = off_f;
      if(ncool_alloc > 0 && domainWorkCooling != NULL)
      {
        memcpy(local_work_pair + cool_off_f, domainWorkCooling, cool_elems * sizeof(float));
        off_f += cool_elems;
      }
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
      const size_t grav_elems = (size_t) ngrav_alloc * (size_t) NTopleaves;
      const size_t grav_off_f = off_f;
      if(ngrav_alloc > 0 && domainWorkGravBins != NULL)
      {
        memcpy(local_work_pair + grav_off_f, domainWorkGravBins, grav_elems * sizeof(float));
        off_f += grav_elems;
      }
#endif
      gizmo_mpi_allreduce_sum_hier_float_inplace(local_work_pair, off_f);
      gizmo_mpi_allreduce_sum_hier_int_inplace(local_count_pair,  2 * (size_t) NTopleaves);
      memcpy(domainWork,     local_domainWork,     (size_t) NTopleaves * sizeof(float));
      memcpy(domainWorkGas,  local_domainWorkGas,  (size_t) NTopleaves * sizeof(float));
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
      memcpy(domainWorkSubcycle, local_work_pair + sub_off_f, sub_elems * sizeof(float));
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
      if(ncool_alloc > 0 && domainWorkCooling != NULL)
      {
        memcpy(domainWorkCooling, local_work_pair + cool_off_f, cool_elems * sizeof(float));
      }
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
      if(ngrav_alloc > 0 && domainWorkGravBins != NULL)
      {
        memcpy(domainWorkGravBins, local_work_pair + grav_off_f, grav_elems * sizeof(float));
      }
#endif
      memcpy(domainCount,    local_domainCount,    (size_t) NTopleaves * sizeof(int));
      memcpy(domainCountGas, local_domainCountGas, (size_t) NTopleaves * sizeof(int));
    }
    else
#endif
    {
      gizmo_mpi_allreduce_sum_hier_float_inplace(local_work_pair,  2 * (size_t) NTopleaves);
      gizmo_mpi_allreduce_sum_hier_int_inplace(local_count_pair,   2 * (size_t) NTopleaves);
      memcpy(domainWork,     local_domainWork,     (size_t) NTopleaves * sizeof(float));
      memcpy(domainWorkGas,  local_domainWorkGas,  (size_t) NTopleaves * sizeof(float));
      memcpy(domainCount,    local_domainCount,    (size_t) NTopleaves * sizeof(int));
      memcpy(domainCountGas, local_domainCountGas, (size_t) NTopleaves * sizeof(int));
    }
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    if(!fuse_work_allreduce)
    {
      gizmo_mpi_allreduce_sum_hier_float_inplace(domainWorkSubcycle, (size_t) nsub_alloc * (size_t) NTopleaves);
    }
    if(nsub_alloc > 1 && domainWorkSubcycle != NULL && SubcycleWorkNormFactor > 0.0)
    {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, NTopleaves))
#endif
      for(int no = 0; no < NTopleaves; no++)
      {
        double acc = 0.0;
        for(int b = 0; b < NumSubcycleTotalBands; b++)
        {
          const size_t idx = (size_t) b * (size_t) NTopleaves + (size_t) no;
          acc += (double) domainWorkSubcycle[idx];
          domainWorkSubcycle[idx] = (float)(SubcycleBandNormFactor[b] * acc);
        }
        if(NumSubcycleHiBands > 0)
        {
          double acc_hi = 0.0;
          for(int hb = 0; hb < NumSubcycleHiBands; hb++)
          {
            const int b = NumSubcycleTotalBands + hb;
            const size_t idx = (size_t) b * (size_t) NTopleaves + (size_t) no;
            acc_hi += (double) domainWorkSubcycle[idx];
            domainWorkSubcycle[idx] = (float)(SubcycleBandNormFactor[b] * acc_hi);
          }
        }
      }
    }
    else if(topNodes == NULL && domainWorkSubcycle != NULL && SubcycleWorkNormFactor > 0.0)
    {
      /* Match full decomposition and DOMAIN_TIMEBINS==1: include normalized subcycle work in
       * lightweight composite domainWork so domain_findSplit_work_balanced cuts Peano segments
       * on subcycle hotspots rather than blind to them (topNodes==NULL prevents double-counting
       * on full decompositions where particle_total_cost already includes it). */
      for(int no = 0; no < NTopleaves; no++) {domainWork[no] += domainWorkSubcycle[no];}
    }
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
    if(ncool_alloc > 0 && domainWorkCooling != NULL)
    {
      if(!fuse_work_allreduce)
      {
        gizmo_mpi_allreduce_sum_hier_float_inplace(domainWorkCooling, (size_t) ncool_alloc * (size_t) NTopleaves);
      }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, NTopleaves))
#endif
      for(int no = 0; no < NTopleaves; no++)
      {
        double acc = 0.0;
        for(int b = 0; b < ncool_alloc; b++)
        {
          const size_t idx = (size_t) b * (size_t) NTopleaves + (size_t) no;
          acc += (double) domainWorkCooling[idx];
          domainWorkCooling[idx] = (float)(CoolingBandNormFactor[b] * acc);
        }
      }
    }
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
    if(ngrav_alloc > 0 && domainWorkGravBins != NULL)
    {
      if(!fuse_work_allreduce)
      {
        gizmo_mpi_allreduce_sum_hier_float_inplace(domainWorkGravBins, (size_t) ngrav_alloc * (size_t) NTopleaves);
      }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, NTopleaves))
#endif
      for(int no = 0; no < NTopleaves; no++)
      {
        double acc = 0.0;
        for(int b = 0; b < ngrav_alloc; b++)
        {
          const size_t idx = (size_t) b * (size_t) NTopleaves + (size_t) no;
          acc += (double) domainWorkGravBins[idx];
          domainWorkGravBins[idx] = (float)(GravBandNormFactor[b] * acc);
        }
      }
    }
#endif
#endif
  }

  myfree(local_count_pair);
  myfree(local_work_pair);
  g_domain_phase_diag.sumcost += timediff(domain_sumcost_t0, my_second());
}


/*! The top leaf of the domain's top tree (TopNodes) holding Peano key `key`. */
int domain_topleaf_of_key(peanokey key)
{
    int no = 0;
    peanokey mask = ((peanokey)7) << (3 * (BITS_PER_DIMENSION - 1));
    int shift = 3 * (BITS_PER_DIMENSION - 1);
    while(TopNodes[no].Daughter >= 0)
    {
        no = TopNodes[no].Daughter + (int)((key & mask) >> shift);
        mask >>= 3;
        shift -= 3;
    }
    return TopNodes[no].Leaf;
}

/*! The top leaf whose key range holds position pos (a position outside the extent keys to a boundary leaf). */
int domain_topleaf_of_position(const double pos[3])
{
    uint64_t c[3];
    domain_key_integer_coordinates(pos[0], pos[1], pos[2], DomainCorner[0], DomainCorner[1], DomainCorner[2], DomainLen, BITS_PER_DIMENSION, c);
    return domain_topleaf_of_key(peano_hilbert_key((peano1D) c[0], (peano1D) c[1], (peano1D) c[2], BITS_PER_DIMENSION));
}


/*! Peano key of particle i's current position: the host's one route from a position to a key, through the
 *  mapping in domain_key_functions.h that the device tree build and the neighbour-list index also use. */
peanokey domain_peano_key(int i)
{
    uint64_t c[3];
    domain_key_integer_coordinates(P[i].Pos[0], P[i].Pos[1], P[i].Pos[2], DomainCorner[0], DomainCorner[1], DomainCorner[2], DomainLen, BITS_PER_DIMENSION, c);
    return peano_hilbert_key((peano1D) c[0], (peano1D) c[1], (peano1D) c[2], BITS_PER_DIMENSION);
}


/* Margin domain_findExtent() puts around the particles, as a factor on the measured length.  Between two
   full decompositions a particle may drift up to about half of it past the outermost particle -- in a
   periodic box also past the box face, since positions are wrapped only at decompositions -- and keep a
   valid Peano key.  One that goes further raises DomainExtentOutgrownLocal, and the next step decomposes. */
static const double DOMAIN_EXTENT_PADDING_FACTOR = 1.01;

/*! This routine finds the extent of the global domain grid.
 */
void domain_findExtent(void)
{
  int i, j;
  double len, xmin_glob[3], xmax_glob[3];

  /* determine local extension */
  double xmin0 = MAX_REAL_NUMBER, xmin1 = MAX_REAL_NUMBER, xmin2 = MAX_REAL_NUMBER;
  double xmax0 = -MAX_REAL_NUMBER, xmax1 = -MAX_REAL_NUMBER, xmax2 = -MAX_REAL_NUMBER;
  double dev_min[3], dev_max[3];
#ifdef SUBFIND
  const int extent_on_device = gpu_domain_local_extent(NumPart, GrNr, dev_min, dev_max);
#else
  const int extent_on_device = gpu_domain_local_extent(NumPart, -1, dev_min, dev_max);
#endif
  if(extent_on_device)   /* minima and maxima: the same values whichever side, in whatever order, takes them */
    {
      xmin0 = dev_min[0]; xmin1 = dev_min[1]; xmin2 = dev_min[2];
      xmax0 = dev_max[0]; xmax1 = dev_max[1]; xmax2 = dev_max[2];
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(min:xmin0,xmin1,xmin2) reduction(max:xmax0,xmax1,xmax2) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, NumPart))
#endif
  for(i = 0; i < (extent_on_device ? 0 : NumPart); i++)
    {
#ifdef SUBFIND
      if(GrNr >= 0 && P[i].GrNr != GrNr) {continue;}
#endif
      const double p0 = P[i].Pos[0], p1 = P[i].Pos[1], p2 = P[i].Pos[2];
      if(p0 < xmin0) {xmin0 = p0;} if(p0 > xmax0) {xmax0 = p0;}
      if(p1 < xmin1) {xmin1 = p1;} if(p1 > xmax1) {xmax1 = p1;}
      if(p2 < xmin2) {xmin2 = p2;} if(p2 > xmax2) {xmax2 = p2;}
    }
  double loc_ext[6] = {xmin0, xmin1, xmin2, -xmax0, -xmax1, -xmax2};
  double glob_ext[6];
  MPI_Allreduce(loc_ext, glob_ext, 6, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
  for(j = 0; j < 3; j++) {xmin_glob[j] = glob_ext[j]; xmax_glob[j] = -glob_ext[3 + j];}

  len = 0;
  for(j = 0; j < 3; j++) {if(xmax_glob[j] - xmin_glob[j] > len) {len = xmax_glob[j] - xmin_glob[j];}}

  len *= DOMAIN_EXTENT_PADDING_FACTOR;

  for(j = 0; j < 3; j++)
    {
      DomainCenter[j] = 0.5 * (xmin_glob[j] + xmax_glob[j]);
      DomainCorner[j] = 0.5 * (xmin_glob[j] + xmax_glob[j]) - 0.5 * len;
    }
#if defined(RANDOMIZE_GRAVTREE) && !defined(RANDOMIZE_GRAVTREE_PERIODIC) // double the size of the root node and pick a random offset for its center, so that forcetree errors get decorrelated each time the tree is rebuilt. Where gravity is periodic the coordinates are translated instead (domain_apply_random_shift), which leaves the root node the size of the box
  double dx[3]; static constexpr uint64_t TREE_OFFSET_RNG_SALT = gizmo_loop_rng_salt("random_tree_offset");
  for(j = 0; j < 3; j++) {dx[j] = len * (gizmo_gpu_rand_double((uint64_t)All.RandomTreeDraws, gizmo_rng_event_counter(TREE_OFFSET_RNG_SALT, (uint64_t)All.Ti_Current, j)) - 0.5);} /* every rank draws the same offset */
  All.RandomTreeDraws++; /* every rank rebuilds together, so the count agrees */
  for(j=0; j<3; j++) {
      DomainCenter[j] += dx[j];
      DomainCorner[j] = DomainCenter[j] - len;
  }
  len *= 2;
#endif
  DomainLen = len;
  DomainFac = 1.0 / len * (((peanokey) 1) << (BITS_PER_DIMENSION));
}


#ifdef RANDOMIZE_GRAVTREE_PERIODIC
/*! Move every coordinate by a fresh random vector, mod the box, so that the tree built next
 *  divides the matter differently and its force errors do not repeat those of the last one.
 *  Where gravity is periodic this is what randomization means: forces and velocities are
 *  unchanged by a translation, the root node stays the size of the box, and a nested zoom
 *  region keeps the balance it was decomposed for -- none of which is true of moving and
 *  doubling the root node instead.
 *
 *  The coordinates stay in the moved frame until the next shift, so the offset from the frame
 *  the initial conditions were written in is accumulated in All.RandomShift and taken back off
 *  wherever a physical coordinate is reported. The stored coordinates that belong to the frame
 *  rather than to a particle's history are carried along here; the setups whose physics is
 *  anchored in space are refused at compile time (precompiler_logic.h), because there is no
 *  frame in which both they and the shifted matter are right.
 *
 *  A function of the time and of how many shifts came before, so every rank draws the same shift, as it must to key against the same frame. Called
 *  from the full decomposition only, with the tree already freed and no ghosts imported, and
 *  before the box wrapping and the keys that follow it. */
void domain_apply_random_shift(void)
{
    int i, j;
    double box[3], delta[3], u[3] = {0,0,0};
    box[0] = boxSize_X; box[1] = boxSize_Y; box[2] = boxSize_Z;
    static constexpr uint64_t FRAME_SHIFT_RNG_SALT = gizmo_loop_rng_salt("random_frame_shift");
    for(j = 0; j < 3; j++) {u[j] = gizmo_gpu_rand_double((uint64_t)All.RandomTreeDraws, gizmo_rng_event_counter(FRAME_SHIFT_RNG_SALT, (uint64_t)All.Ti_Current, j));}
    All.RandomTreeDraws++; /* every rank decomposes together, so the count agrees */

    for(j = 0; j < 3; j++)
    {
        delta[j] = box[j] * u[j] - All.RandomShift[j];   /* put the frame's origin anywhere in the box */
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 256)
#endif
    for(i = 0; i < NumPart; i++)
    {
        int k; for(k = 0; k < 3; k++) {P[i].Pos[k] += delta[k];}
        /* The stored positions below are carried into the new frame with Pos, and are folded back
           into the box exactly as do_box_wrapping() is about to fold Pos: they are positions in the
           same frame, and left unwrapped they would walk a whole box further out at every
           decomposition rather than staying where the box is. */
#ifdef HERMITE_INTEGRATION
        /* OldPos is the reference do_hermite_prediction() rebuilds Pos from every step, so a shift
           that lands between a particle's Hermite seed and its next prediction would snap it back
           to the frame before this one. Everything else integrates Pos forward from Vel and needs
           no such carry. Its fold back into the box is the one do_box_wrapping() gives Pos, applied
           there to both, so the two stay on the same side of a face (folded separately, a particle
           that crossed a face during its step would have them on opposite sides); in a shearing box,
           where that routine does not move OldPos, it is folded here on its own. */
        if((1 << P[i].Type) & HERMITE_INTEGRATION)
        {
            for(k = 0; k < 3; k++)
            {
                P[i].OldPos[k] += delta[k];
#ifdef BOX_SHEARING
                while(P[i].OldPos[k] < 0) {P[i].OldPos[k] += box[k];}
                while(P[i].OldPos[k] >= box[k]) {P[i].OldPos[k] -= box[k];}
#endif
            }
        }
#endif
#ifdef SINK_REPOSITION_ON_POTMIN
        /* the position a sink is being drawn toward, held from the pass that found it */
        if(P[i].Type == 5)
        {
            for(k = 0; k < 3; k++)
            {
                P[i].Sink_PotentialMinimumOfNeighborsPos[k] += delta[k];
                while(P[i].Sink_PotentialMinimumOfNeighborsPos[k] < 0) {P[i].Sink_PotentialMinimumOfNeighborsPos[k] += box[k];}
                while(P[i].Sink_PotentialMinimumOfNeighborsPos[k] >= box[k]) {P[i].Sink_PotentialMinimumOfNeighborsPos[k] -= box[k];}
            }
        }
#endif
    }

    /* keep the accumulated offset in [0,box) so it cannot grow without bound over a long run;
       coordinates are only defined mod box, and the un-shift on output is followed by a wrap */
    for(j = 0; j < 3; j++)
    {
        All.RandomShift[j] += delta[j];
        while(All.RandomShift[j] < 0) {All.RandomShift[j] += box[j];}
        while(All.RandomShift[j] >= box[j]) {All.RandomShift[j] -= box[j];}
    }
}
#endif




void domain_add_cost(struct local_topnode_data *treeA, int noA, long long count, double cost, double gascost)
{
  int i, sub;
  long long countA, countB;

  countB = count / 8;
  countA = count - 7 * countB;

  cost = cost / 8;
  gascost = gascost / 8;

  for(i = 0; i < 8; i++)
    {
      sub = treeA[noA].Daughter + i;
      if(i == 0) {count = countA;} else {count = countB;}

      treeA[sub].Count += count;
      treeA[sub].Cost += cost;
      treeA[sub].GasCost += gascost;

      if(treeA[sub].Daughter >= 0) {domain_add_cost(treeA, sub, count, cost, gascost);}
    }
}


/* Pure local recursive combine of two replicated top-trees -- no MPI here, so it
 * runs identically on every rank. Returns nonzero (status) on a capacity/invariant
 * failure so the caller can fold it into errflag -> MPI_Allreduce(errsum) ->
 * TopNodeAllocFactor retry instead of a hard abort. */
int domain_insertnode(struct local_topnode_data *treeA, struct local_topnode_data *treeB, int noA, int noB)
{
  int j, sub;
  long long count, countA, countB;
  double cost, costA, costB;

  if(treeB[noB].Size < treeA[noA].Size)
    {
      if(treeA[noA].Daughter < 0)
	{
	  if((NTopnodes + 8) <= MaxTopNodes)
	    {
	      count = treeA[noA].Count - treeB[treeB[noB].Parent].Count;
	      countB = count / 8;
	      countA = count - 7 * countB;

	      cost = treeA[noA].Cost - treeB[treeB[noB].Parent].Cost;
	      costB = cost / 8;
	      costA = cost - 7 * costB;

	      treeA[noA].Daughter = NTopnodes;
	      for(j = 0; j < 8; j++)
		{
		  if(j == 0)
		    {
		      count = countA;
		      cost = costA;
		    }
		  else
		    {
		      count = countB;
		      cost = costB;
		    }

		  sub = treeA[noA].Daughter + j;
		  topNodes[sub].Size = (treeA[noA].Size >> 3);
		  topNodes[sub].Count = count;
		  topNodes[sub].Cost = cost;
		  topNodes[sub].Daughter = -1;
		  topNodes[sub].Parent = noA;
		  topNodes[sub].StartKey = treeA[noA].StartKey + j * treeA[sub].Size;
		}
	      NTopnodes += 8;
	    }
	  else
	    {return 1;} /* out of TopNodes: report it and let the caller retry with a larger
			   TopNodeAllocFactor, exactly as the other sites that run out do.  Asking
			   for a stop here as well would end the run on the first overflow, which is
			   the case the retry exists to absorb; a retry that cannot grow the top tree
			   enough still stops, at the factor's own limit in domain_Decomposition. */
	}

      sub = treeA[noA].Daughter + (treeB[noB].StartKey - treeA[noA].StartKey) / (treeA[noA].Size >> 3);
      return domain_insertnode(treeA, treeB, sub, noB);
    }
  else if(treeB[noB].Size == treeA[noA].Size)
    {
      treeA[noA].Count += treeB[noB].Count;
      treeA[noA].Cost += treeB[noB].Cost;

      if(treeB[noB].Daughter >= 0)
	{
	  for(j = 0; j < 8; j++)
	    {
	      sub = treeB[noB].Daughter + j;
	      if(domain_insertnode(treeA, treeB, noA, sub)) {return 1;}
	    }
	}
      else
	{
	  if(treeA[noA].Daughter >= 0)
	    domain_add_cost(treeA, noA, treeB[noB].Count, treeB[noB].Cost, treeB[noB].GasCost);
	}
    }
  else
    {endrun(90000023); return 1;} /* unexpected node size (symmetric invariant): soft bad-stop + status-return -> caller errflag -> TopNodeAllocFactor retry */

  return 0;
}



static void parallel_sort_phdata_domain(struct peano_hilbert_data *arr, size_t n)
{
  /* (key, slot): a total order, so the result is the one gpu_domain_sort_key_slots() produces */
  auto cmp = [](const peano_hilbert_data &a, const peano_hilbert_data &b) { return (a.key < b.key) || (a.key == b.key && a.index < b.index); };
  const size_t CUTOFF = 10000;
  if(n <= CUTOFF) { std::sort(arr, arr + n, cmp); return; }
  size_t mid = n / 2;
#ifdef _OPENMP
  #pragma omp task shared(arr) if(n > CUTOFF)
#endif
  parallel_sort_phdata_domain(arr, mid);
#ifdef _OPENMP
  #pragma omp task shared(arr) if(n > CUTOFF)
#endif
  parallel_sort_phdata_domain(arr + mid, n - mid);
#ifdef _OPENMP
  #pragma omp taskwait
#endif
  std::inplace_merge(arr, arr + mid, arr + n, cmp);
}

void mysort_domain(void *b, size_t n, size_t s)
{
  struct peano_hilbert_data *arr = (struct peano_hilbert_data *)b;
#ifdef _OPENMP
  #pragma omp parallel
  {
    #pragma omp single
    parallel_sort_phdata_domain(arr, n);
  }
#else
  parallel_sort_phdata_domain(arr, n);
#endif
}

/* Collect this rank's owned top-leaf indices in ascending order into out[0..cap),
 * using DomainStartList/DomainEndList segments when available and falling back to
 * a full DomainTask scan otherwise. If out == NULL, counts owned top-leaves without
 * writing so callers can size buffers to O(n_owned). */
int domain_collect_owned_topleaves(int *out, int cap)
{
  if(NTopleaves <= 0 || !DomainTask) {return 0;}
  const int limit = out ? cap : NTopleaves;
  if(limit <= 0) {return 0;}
  int count = 0;
  if(DomainStartList && DomainEndList && All.DomainSegmentsPerRank > 0)
  {
    const int segs = All.DomainSegmentsPerRank;
    for(int m = 0; m < segs && count < limit; m++)
    {
      const int s0 = DomainStartList[ThisTask * segs + m];
      const int s1 = DomainEndList[ThisTask * segs + m];
      for(int t = s0; t <= s1 && count < limit; t++)
      {
        if(t >= 0 && t < NTopleaves && DomainTask[t] == ThisTask)
        {
          if(out) {out[count] = t;}
          count++;
        }
      }
    }
    if(out && segs > 1 && count > 1) {std::sort(out, out + count);}
  }
  else
  {
    for(int t = 0; t < NTopleaves && count < limit; t++)
    {
      if(DomainTask[t] == ThisTask)
      {
        if(out) {out[count] = t;}
        count++;
      }
    }
  }
  return count;
}
