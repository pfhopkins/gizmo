#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <algorithm>
#include <vector>
#include <limits.h>

#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../declarations/gpu_rng.h"

#ifdef DOMAIN_CHECKSUM
/* Opt-in reproducibility check: after each decomposition rank 0 prints an order-independent hash of every particle's
   decomposition cost and of the rank it ended on ("Domain checksum:"). Two runs of one binary at the same ranks and
   threads must print the same lines. */
static unsigned long long domain_checksum_cost = 0;
static inline unsigned long long domain_checksum_mix(unsigned long long a, unsigned long long b)
{
    unsigned long long z = a * 0x9E3779B97F4A7C15ULL + b + 0x632BE59BD9B4E019ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; return z ^ (z >> 31);
}
#endif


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
static int *list_load;
static int *list_loadgas;
static double *list_work;
static double *list_workgas;
extern int old_MaxPart, new_MaxPart;
#define N_DOMAINDECOMP_QUEUES 4

/* Adaptive domain balance weights: these are updated after each decomposition based
   on measured imbalance, following the GADGET-4 approach of dynamically adjusting
   the relative importance of work vs memory balance. */
/* Exponential moving averages over the decomposition history (domain_update_adaptive_weights),
   so they must survive a restart: reset to their seeds, the next split lands on different topnode
   boundaries and every rank gets a different particle set. In All so restart() serializes them. */
#define domain_fac_work    All.DomainFacWork
#define domain_fac_workgas All.DomainFacWorkGas
#define domain_fac_load    All.DomainFacLoad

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

static void domain_insertnode(struct local_topnode_data *treeA, struct local_topnode_data *treeB, int noA, int noB);
static void domain_add_cost(struct local_topnode_data *treeA, int noA, long long count, double cost, double gascost);

#ifdef DOMAIN_TOPLEAF_TINY /* opt-in: on tiny problems (top-leaf count limit below DOMAIN_TOPLEAF_TINY_COUNTLIMIT particles) a top node
                              holding at most DOMAIN_TOPLEAF_TINY_MINSPLIT particles is never split */
#ifndef DOMAIN_TOPLEAF_TINY_COUNTLIMIT
#define DOMAIN_TOPLEAF_TINY_COUNTLIMIT 16
#endif
#ifndef DOMAIN_TOPLEAF_TINY_MINSPLIT
#define DOMAIN_TOPLEAF_TINY_MINSPLIT 8
#endif
#endif
static long long TopMinSplitCount = 0; /* a top node with at most this many particles is never split (0: the original rule) */
#ifdef DOMAIN_TOPLEAF_TINY
static int TopLeafTinyFallback = 0; /* 1: rebuilding the top tree with the original rule */
#endif

/*! the top-tree leaf node (index into tNodes) holding a Peano-Hilbert key; walks with bit shifts instead of 128-bit division */
static inline int domain_toptree_node(peanokey key, struct local_topnode_data *tNodes)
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
    return no;
}

/*! the top-tree leaf index for a Peano-Hilbert key */
static inline int domain_toptree_leaf(peanokey key, struct local_topnode_data *tNodes) {return tNodes[domain_toptree_node(key, tNodes)].Leaf;}

static float *particle_total_cost;  /*!< cached per-particle total work cost: (1+multiplier)*costfactor */
#ifdef DOMAIN_FREQ_WEIGHT
/*! weight by how often the particle is active, relative to the top occupied bin, capped at 2^DOMAIN_FREQ_WEIGHT: the
 *  short-timestep set is otherwise costed like any cell and lands on one or two ranks. With DOMAIN_FREQ_WEIGHT_SPLIT_ONLY
 *  it enters only the per-leaf work (split and assignment); the top tree is refined on the unweighted cost, so a dense
 *  deep-bin population does not multiply the top-level nodes. */
static inline double domain_freq_weight(int i)
{
    int db = All.HighestOccupiedTimeBin - P[i].TimeBin; if(db > DOMAIN_FREQ_WEIGHT) {db = DOMAIN_FREQ_WEIGHT;}
    return (db > 0) ? (double) (1 << db) : 1.0;
}
#endif
static float *particle_costfactor;  /*!< cached per-particle base cost factor (for gas work accounting) */
static float *domainWork;	/*!< a table that gives the total "work" due to the particles stored by each processor */
static float *domainWorkGas;	/*!< a table that gives the total "work" due to the particles stored by each processor */
static int *domainCount;	/*!< a table that gives the total number of particles held by each processor */
static int *domainCountGas;	/*!< a table that gives the total number of gas cells held by each processor */
static int domain_allocated_flag = 0;
static int maxLoad, maxLoadgas;
static double totgravcost, gravcost, totgascost, gascost;
static long long totpartcount;
static int UseAllParticles;
static peanokey *PersistentKey = NULL; /*!< persistent Peano-Hilbert keys surviving between domain decompositions, used by lightweight repartition */
static int PersistentKeySize = 0;     /*!< allocated size of PersistentKey array */
static int LightRepartitionCount = 0; /*!< number of consecutive lightweight repartitions since last full decomposition */
#define MAX_LIGHT_REPARTITIONS 20     /*!< force a full domain decomposition after this many consecutive lightweight ones, to adapt top tree to changed particle distribution */
#define DOMAIN_SWAP_REFINEMENT_MAX_ATTEMPTS 32000000 /*!< bound on swap attempts in the assignment's swap refinement (binds above 160000 segments) */
#if defined(DOMAIN_KEEP_OWNERS) && defined(DOMAIN_TIMEBINS) && (DOMAIN_TIMEBINS == 1)
#undef DOMAIN_KEEP_OWNERS /* the owner-preserving pass balances the four aggregate quantities only, not per-bin costs */
#endif
#ifdef DOMAIN_KEEP_OWNERS
#ifndef DOMAIN_KEEP_OWNERS_SLACK
#define DOMAIN_KEEP_OWNERS_SLACK 0 /*!< allowed relative excess of the kept assignment's max imbalance over the fresh one's */
#endif
/* each fresh segment's current majority holder (rank, local count), indexed like DomainStartList after the split */
static std::vector<int> KeepOwnerRank, KeepOwnerCount;
static void domain_keep_owner_census(int nseg);
#endif
#ifdef DOMAIN_KEEP_BOUNDARIES
#ifndef DOMAIN_KEEP_OWNERS
#error "DOMAIN_KEEP_BOUNDARIES aligns the split with the standing ownership for DOMAIN_KEEP_OWNERS to keep; it needs DOMAIN_KEEP_OWNERS"
#endif
/* Peano keys at which the standing layout changes owner, ascending, taken just before the top tree is discarded */
static std::vector<peanokey> KeepBoundaryKeys;
static std::vector<char> KeepBoundaryCand; /* per leaf of the new top tree: a segment may start here */
static void domain_record_ownership_boundaries(void);
static void domain_mark_boundary_candidates(void);
#endif

/*! Raise the particle capacity to what the coming epoch is expected to need, at the one point in a step
 *  where it may move: the tree has just been freed and will be rebuilt from the new value, and the active
 *  list has not been reconstructed.
 *
 *  The need has two parts. One is the capacity the existing sizing rule gives for the particle count as it
 *  stands now -- PartAllocFactor times the balanced count -- which rises by itself as refinement raises the
 *  global totals, and is where a refining run gets most of its growth from. The other is demand that was
 *  REFUSED rather than met: splitting cannot grow storage from under a standing tree, so the elements it
 *  could not create are counted and asked for here. That term enters as a floor written against the very
 *  predicate that refused it, not as another addend, because that predicate tests this rank's capacity and a
 *  total built some other way could sit below it -- and then nothing would grow while the demand was
 *  answered on paper.
 *
 *  The need is compared against the capacity in force, and the capacity is only moved when the need no
 *  longer fits inside it -- and then moved past the need rather than onto it. Shifting every
 *  capacity-sized block through the arena is not something to do for one more slot, and a run whose
 *  need still fits must not move at all: that is what keeps a run that never refines on exactly the
 *  capacity it has always had.
 *
 *  The capacity is rank-identical (it is the tree's node-index base, and the exchange compares every rank's
 *  load against it), so the decision is reduced to the largest ask and then gated on every rank being able
 *  to meet it. A rank that cannot leaves the capacity where it is everywhere: refused splits are carried to
 *  the next boundary, which is what makes a shortage transient rather than fatal. */
static void domain_raise_particle_capacity(void)
{
    const long long balanced     = balanced_particles_per_rank(All.TotNumPart, NTask);
    const long long balanced_gas = balanced_particles_per_rank(All.TotN_gas, NTask);

    double need_f     = All.PartAllocFactor * (double) balanced;
    double need_gas_f = All.PartAllocFactor * (double) balanced_gas;
#ifdef ALLOW_IMBALANCED_GASPARTICLELOAD
    need_gas_f = need_f;   /* the two capacities are one quantity under this option (see read_ic), and the
                              sizing rule the run started with is the one it should keep */
#endif
    if(need_f     < (double) NumPart) {need_f     = (double) NumPart;}
    if(need_gas_f < (double) N_gas)   {need_gas_f = (double) N_gas;}

    const int unmet_splits = gizmo_get_unmet_split_demand();
    if(unmet_splits > 0)
    {
        /* split_particle_i refuses when NumPart + n + 1 >= REDUC * capacity, and tests the gas capacity with
         * the same NumPart, so both floors are written from the same expression. */
        const double split_floor = ((double) NumPart + (double) unmet_splits + 1.0) / REDUC_FAC_FOR_MEMORY_IN_DOMAIN;
        if(split_floor > need_f)     {need_f     = split_floor;}
        if(split_floor > need_gas_f) {need_gas_f = split_floor;}
    }

    /* Truncated the way the sizing rule has always truncated it, so a capacity set from the same expression
     * reads as already sufficient rather than a rounding step short of it. */
    const int need = (int) need_f, need_gas = (int) need_gas_f;

    long long want = All.MaxPart, want_gas = All.MaxPartGas;
    if(need > All.MaxPart || need_gas > All.MaxPartGas)
    {
        want     = (long long)((1.0 + PARTICLE_CAPACITY_GROWTH_MARGIN) * (double) need);
        want_gas = (long long)((1.0 + PARTICLE_CAPACITY_GROWTH_MARGIN) * (double) need_gas);
        if(want_gas > want) {want_gas = want;}                                  /* gas cells are a subset of the particles */
        /* Ceiling first and the current capacity second, in that order: a caller that never set a ceiling
         * (a unit-test driver that stands the code up by hand) then simply gets no growth, rather than a
         * request below the capacity it already has. */
        if(want     > (long long) All.MaxPartExpandable) {want     = All.MaxPartExpandable;}
        if(want_gas > (long long) All.MaxPartExpandable) {want_gas = All.MaxPartExpandable;}
        if(want     < (long long) All.MaxPart)    {want     = All.MaxPart;}     /* capacity only rises */
        if(want_gas < (long long) All.MaxPartGas) {want_gas = All.MaxPartGas;}
    }

    long long ask[2] = {want, want_gas};
    MPI_Allreduce(MPI_IN_PLACE, ask, 2, MPI_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
    if(ask[0] == (long long) All.MaxPart && ask[1] == (long long) All.MaxPartGas)
    {
        /* Nothing moved. A run sitting at the ceiling with splits still being refused is stuck there, and
         * says so once: it is a property of the run, not of the boundary that noticed it. */
        static int reported_at_ceiling = 0;
        if(unmet_splits > 0 && All.MaxPart >= All.MaxPartExpandable && !reported_at_ceiling)
        {
            reported_at_ceiling = 1;
            if(ThisTask == 0) {printf("Particle capacity is at this run's ceiling of %d slots and splits are still being refused; refinement will not go further. "
                                      "Spread the run over more ranks, or raise Max_Memory_Per_MPI_Task_in_MB and start a fresh run.\n", All.MaxPartExpandable); fflush(stdout);}
        }
        return;
    }

    /* Everyone grows or nobody does: a capacity that differed between ranks would give them different tree
     * node-index bases, and those indices are exchanged. */
    const int target = (int) ask[0], target_gas = (int) ask[1];
    int rank_ok = (resize_particle_storage_is_possible(target, target_gas) ? 1 : 0);
    int all_ok;
    MPI_Allreduce(&rank_ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if(!all_ok)
    {
        if(ThisTask == 0) {printf(" ..particle capacity stays at %d slots (%d gas): %d were asked for and at least one rank cannot hold them.\n", All.MaxPart, All.MaxPartGas, target); fflush(stdout);}
        return;
    }

    const int prev = All.MaxPart, prev_gas = All.MaxPartGas;
    if(resize_particle_storage(target, target_gas) != 0) {return;}
    if(ThisTask == 0)
    {
        printf(" ..particle capacity raised: %d -> %d slots (%d -> %d gas), presently allocated %g MB of the %d MB budget\n",
               prev, All.MaxPart, prev_gas, All.MaxPartGas, AllocatedBytes / (1024.0 * 1024.0), All.MaxMemSize);
        fflush(stdout);
    }

    /* Refused splits are answered only if the capacity now in force could actually take them, under the very
     * predicate that refused them -- truncation included, and against the gas capacity too. A capacity that
     * could not move answers nothing, so the demand survives to the next boundary. */
    if(unmet_splits > 0)
    {
        const int room     = (int)(REDUC_FAC_FOR_MEMORY_IN_DOMAIN * All.MaxPart);
        const int room_gas = (All.MaxPartGas > 0) ? (int)(REDUC_FAC_FOR_MEMORY_IN_DOMAIN * All.MaxPartGas) : room;
        const int wanted   = NumPart + unmet_splits + 1;
        if(wanted < room && wanted < room_gas) {gizmo_reset_unmet_split_demand();}
    }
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

    /* Always include the highest active timebin */
    ListOfTimeBinsToBeBalanced[0] = All.HighestActiveTimeBin;
    NumTimeBinsToBeBalanced = 1;

    /* Add all lower timebins that have particles, with exponentially increasing weight */
    for(int i = All.HighestActiveTimeBin - 1; i >= 0; i--)
    {
        if(tot_count[i] > 0 || tot_count_gas[i] > 0)
        {
            ListOfTimeBinsToBeBalanced[NumTimeBinsToBeBalanced] = i;
            NumTimeBinsToBeBalanced++;
        }
    }

    /* Compute global per-timebin cost totals and normalization factors.
       A particle on timebin b contributes to all listed timebins with bin >= b. */
    for(int n = 0; n < NumTimeBinsToBeBalanced; n++)
    {
        GravCostPerListedTimeBin[n] = 0;
        HydroCostPerListedTimeBin[n] = 0;
    }

    for(int i = 0; i < NumPart; i++)
    {
#ifdef SUBFIND
        if(GrNr >= 0 && P[i].GrNr != GrNr) {continue;} /* the same particles the cost loop costed: the others have no cost set */
#endif
        double gc = (double)particle_total_cost[i];
        if(gc <= 0) gc = 1.0;
        for(int n = 0; n < NumTimeBinsToBeBalanced; n++)
        {
            int bin = ListOfTimeBinsToBeBalanced[n];
            if(bin >= P[i].TimeBin)
                GravCostPerListedTimeBin[n] += gc;
            if(P[i].Type == 0 && bin >= P[i].TimeBin)
                HydroCostPerListedTimeBin[n] += 1.0;
        }
    }

    MPI_Allreduce(MPI_IN_PLACE, GravCostPerListedTimeBin, NumTimeBinsToBeBalanced, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, HydroCostPerListedTimeBin, NumTimeBinsToBeBalanced, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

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

#ifdef DOMAIN_MULTIBIN
/* Multi-level balance. A layout serves the decomposition step and every smaller step until the next decomposition;
   the step whose highest active bin is b runs the set {TimeBin <= b} (a "level"). Balancing one composite cost (even
   frequency-weighted) leaves each level's set on a few ranks. Here every occupied level up to the decomposition step's
   gets its own per-rank tally, weighted by the wall it costs before the next decomposition, and:
     - top leaves are refined (in each rank's local pass) until none holds more than ~1/NTask of a weighted level;
     - the Peano split spends part of its boundaries on the level shares (DOMAIN_MULTIBIN_SPLIT);
     - the assignment minimizes sum_k w_k max_r share_k(r), with work as one more row and the particle and gas
       counts as rows under a cap (DOMAIN_MULTIBIN_LOADCAP x mean). */
#define MB_MAXLEV 16
#ifndef DOMAIN_MULTIBIN_SPLIT
#define DOMAIN_MULTIBIN_SPLIT 0.333  /*!< share of the level terms in the split composite; work and count split the rest */
#endif
#ifndef DOMAIN_MULTIBIN_LOADCAP
#define DOMAIN_MULTIBIN_LOADCAP 1.15 /*!< cap on a rank's particle and gas counts, in units of the mean */
#endif
#ifndef DOMAIN_MULTIBIN_MINLEAF
#define DOMAIN_MULTIBIN_MINLEAF 64   /*!< refinement stops at this many members of a level per leaf: finer pieces put most of
                                          an active particle's neighbours on other ranks, and the exports cost more than the
                                          balance gains (M2e5 at 384 ranks: limit members/NTask, i.e. ~1, made the 1e2-1e4
                                          steps 11% slower) */
#endif
#ifndef DOMAIN_MULTIBIN_KEEP_SLACK
#define DOMAIN_MULTIBIN_KEEP_SLACK 0.02 /*!< owner-preserving assignment kept if its objective is within this of the fresh one */
#endif
static int MB_Active = 0, MB_K = 0, MB_BinS = 0;
static int MB_Level[MB_MAXLEV];        /* listed timebins, ascending */
static double MB_Tot[MB_MAXLEV];       /* global members of each level (cumulative: TimeBin <= level) */
static double MB_W[MB_MAXLEV];         /* objective weight: wall of the level's steps before the next decomposition, normalized */
static long long MB_Lim[MB_MAXLEV];    /* refinement: max members of a level per top leaf */
static long long MB_LimMin;
static int MB_LevOfBin[TIMEBINS];      /* first listed level containing the bin; MB_K if none */
static double MB_SplitW[TIMEBINS];     /* per-particle weight in the split composite, by bin */
static float *domainWorkMB = NULL;     /* per top leaf: sum of MB_SplitW */
static std::vector<double> MB_SegLev;  /* [segment][level] members, after the split */

/*! levels, weights and refinement limits from the global bin census */
static void domain_mb_setup(void)
{
    long long loc[TIMEBINS], tot[TIMEBINS]; for(int b = 0; b < TIMEBINS; b++) {loc[b] = 0;}
    for(int i = 0; i < NumPart; i++) {loc[P[i].TimeBin]++;}
    MPI_Allreduce(loc, tot, TIMEBINS, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    const int bd = All.HighestActiveTimeBin;
    int lev[TIMEBINS], nl = 0; long long cum = 0;
    for(int b = 0; b <= bd && b < TIMEBINS; b++) {cum += tot[b]; if(tot[b] > 0 && cum >= 4) {lev[nl++] = b;}}
    int first = (nl > MB_MAXLEV) ? nl - MB_MAXLEV : 0; /* too many levels: the deepest fold into the lowest kept one */
    MB_K = nl - first; MB_Active = (MB_K > 0 && UseAllParticles == 0);
    if(!MB_Active) {return;}
    for(int k = 0; k < MB_K; k++) {MB_Level[k] = lev[first + k];}
    /* b_s: the lowest level whose period alone accumulates the decomposition cadence's force count. Steps at levels
       >= b_s each get their own decomposition, so before the next one the layout runs 2^(b_s-1-b) steps of each
       level b < b_s, plus the present step at bd. */
    MB_BinS = bd;
    for(int k = 0; k < MB_K; k++)
    {
        double f = 0; for(int j = 0; j <= MB_Level[k]; j++) {f += ldexp((double) tot[j], MB_Level[k] - j);}
        if(f >= All.TreeDomainUpdateFrequency * (double) All.TotNumPart) {MB_BinS = MB_Level[k]; break;}
    }
    /* a level's weight is the wall it costs before the next decomposition: steps x wall per step. Step wall grows far
       slower than the active count (latency, exports): on STARFORGE M2e4 at 384 ranks it follows ~sqrt(members) within
       +-20% from 50 to 1e5 actives, which is used here. Not the measured CPU_TimeBin walls: those are timing noise, and
       the layout must be a deterministic function of the state. */
    double wsum = 0, wpos = 0; int npos = 0;
    for(int k = 0, b = 0; k < MB_K; k++)
    {
        double c = 0; for(; b <= MB_Level[k]; b++) {c += tot[b];}
        MB_Tot[k] = c + (k > 0 ? MB_Tot[k-1] : 0);
    }
    for(int k = 0; k < MB_K; k++)
    {
        double t = sqrt(MB_Tot[k]);
        double n = (MB_Level[k] < MB_BinS) ? ldexp(1.0, MB_BinS - 1 - MB_Level[k]) : ((MB_Level[k] == bd) ? 1.0 : 0.0);
        MB_W[k] = n * t; wsum += MB_W[k]; if(MB_W[k] > 0) {wpos += MB_W[k]; npos++;}
    }
    double sq[MB_MAXLEV], sqsum = 0;
    for(int k = 0; k < MB_K; k++) {MB_W[k] /= wsum; sq[k] = (MB_W[k] > 0) ? sqrt(MB_W[k] * npos / wpos) : 0; sqsum += sq[k];}
    MB_LimMin = LLONG_MAX;
    for(int k = 0; k < MB_K; k++)
    {
        sq[k] /= sqsum;
        MB_Lim[k] = (MB_W[k] > 0) ? (long long) DMAX((double) DOMAIN_MULTIBIN_MINLEAF, floor(MB_Tot[k] / NTask)) : LLONG_MAX;
        if(MB_Lim[k] < MB_LimMin) {MB_LimMin = MB_Lim[k];}
    }
    for(int b = 0, k = 0; b < TIMEBINS; b++)
    {
        while(k < MB_K && MB_Level[k] < b) {k++;}
        MB_LevOfBin[b] = k; MB_SplitW[b] = 0;
        for(int kk = k; kk < MB_K; kk++) {MB_SplitW[b] += sq[kk] / MB_Tot[kk];}
    }
}

/*! does top node i (its local particles mp[PIndex..PIndex+Count)) hold more than MB_Lim[k] members of some level? */
static int domain_mb_node_needs_refine(int i)
{
    long long c[MB_MAXLEV + 1]; for(int k = 0; k <= MB_K; k++) {c[k] = 0;}
    for(int p = topNodes[i].PIndex; p < topNodes[i].PIndex + topNodes[i].Count; p++) {c[MB_LevOfBin[P[mp[p].index].TimeBin]]++;}
    long long acc = 0; for(int k = 0; k < MB_K; k++) {acc += c[k]; if(acc > MB_Lim[k]) {return 1;}}
    return 0;
}

/*! Refine the combined top tree on GLOBAL level counts: split every leaf that holds more than MB_Lim[k] members of a
 *  weighted level k, recount, repeat. The local pass above sees only each rank's own particles, so once a decomposition
 *  has spread a core's short-timestep set over many ranks no rank refines it, the next decomposition gets coarse leaves
 *  and re-concentrates the set (the balance alternated decomposition to decomposition). Uses Key[] of the local
 *  particles; every decision is made from reduced data, so the tree stays rank-identical. Returns 1 if out of top nodes.
 *  A leaf that a pass leaves unsplit keeps its particles, so only the previous pass's new leaves can still split: each
 *  pass after the first counts and reduces just those (same splits, in the same node order, as recounting every leaf). */
static int domain_mb_global_refine(void)
{
    int K = 0; while(K < MB_K && MB_W[K] <= 0) {K++;} /* first weighted level; all from there on (cumulative) */
    const int k0 = K; K = MB_K - k0; if(K <= 0) {return 0;}
    std::vector<int> pnode(NumPart, -1); /* the leaf node holding each counted particle */
    int first = 0; /* candidate leaves are the nodes [first, NTopnodes) */
    for(int iter = 0; iter < 16; iter++)
    {
        const int nnodes = NTopnodes;
        std::vector<int> slot(nnodes - first, -1); int ncand = 0;
        for(int no = first; no < nnodes; no++) {if(topNodes[no].Daughter < 0) {slot[no - first] = ncand++;}}
        std::vector<int> cnt((size_t) ncand * K, 0);
        for(int i = 0; i < NumPart; i++)
        {
#ifdef SUBFIND
            if(GrNr >= 0 && P[i].GrNr != GrNr) {continue;}
#endif
            int k = MB_LevOfBin[P[i].TimeBin] - k0; if(k >= K) {continue;} if(k < 0) {k = 0;}
            int no = pnode[i];
            if(iter > 0 && topNodes[no].Daughter < 0) {continue;} /* its leaf was not split: not a candidate */
            no = domain_toptree_node(Key[i], topNodes); pnode[i] = no;
            if(no >= first) {cnt[(size_t) slot[no - first] * K + k]++;}
        }
        MPI_Allreduce(MPI_IN_PLACE, cnt.data(), ncand * K, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        int nsplit = 0;
        for(int no = first; no < nnodes; no++)
        {
            if(topNodes[no].Daughter >= 0 || topNodes[no].Size < 8) {continue;}
            const int *c = &cnt[(size_t) slot[no - first] * K]; long long acc = 0; int need = 0;
            for(int k = 0; k < K && !need; k++) {acc += c[k]; if(acc > MB_Lim[k0 + k]) {need = 1;}}
            if(!need) {continue;}
            if(NTopnodes + 8 > MaxTopNodes) {return 1;}
            topNodes[no].Daughter = NTopnodes;
            for(int j = 0; j < 8; j++)
            {
                int sub = NTopnodes + j;
                topNodes[sub].Size = (topNodes[no].Size >> 3); topNodes[sub].Count = topNodes[no].Count / 8; topNodes[sub].Cost = topNodes[no].Cost / 8;
                topNodes[sub].Daughter = -1; topNodes[sub].Parent = no; topNodes[sub].StartKey = topNodes[no].StartKey + j * topNodes[sub].Size;
            }
            NTopnodes += 8; nsplit++;
        }
        if(nsplit == 0) {break;}
        first = nnodes;
    }
    return 0;
}

/*! per-segment level members (cumulative), for the nseg segments of the fresh split */
static void domain_mb_segment_levels(int nseg)
{
    std::vector<int> leaf_seg(NTopleaves, -1);
    for(int s = 0; s < nseg; s++) {for(int leaf = DomainStartList[s]; leaf <= DomainEndList[s]; leaf++) {leaf_seg[leaf] = s;}}
    MB_SegLev.assign((size_t) nseg * MB_K, 0.0);
    std::vector<double> loc((size_t) nseg * MB_K, 0.0);
    for(int i = 0; i < NumPart; i++)
    {
#ifdef SUBFIND
        if(GrNr >= 0 && P[i].GrNr != GrNr) {continue;}
#endif
        int k = MB_LevOfBin[P[i].TimeBin]; if(k >= MB_K) {continue;}
        int s = leaf_seg[domain_toptree_leaf(Key[i], topNodes)]; if(s >= 0) {loc[(size_t) s * MB_K + k] += 1;}
    }
    for(int s = 0; s < nseg; s++) {for(int k = 1; k < MB_K; k++) {loc[(size_t) s * MB_K + k] += loc[(size_t) s * MB_K + k - 1];}}
    MPI_Allreduce(loc.data(), MB_SegLev.data(), nseg * MB_K, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
}
#endif /* DOMAIN_MULTIBIN */

/*! Peano segments per rank for a decomposition of totpart particles: MULTIPLEDOMAINS, or, with
 *  DOMAIN_TARGET_PARTICLES_PER_SEGMENT, chosen from the particle load and bounded by MULTIPLEDOMAINS (constants.h).
 *  More segments let the assignment spread dense regions over more ranks; each costs top-tree refinement, one
 *  pseudo-particle Allgatherv per tree build, and swap-refinement work, which dominate when segments are small. */
static int domain_segments_per_task(long long totpart)
{
#ifdef DOMAIN_TARGET_PARTICLES_PER_SEGMENT
    int n = (int) ((double) totpart / ((double) NTask * (double) DOMAIN_TARGET_PARTICLES_PER_SEGMENT) + 0.5);
    n = IMAX(n, IMIN(DOMAIN_MIN_SEGMENTS_PER_TASK, MULTIPLEDOMAINS));
    return IMIN(n, MULTIPLEDOMAINS);
#else
    return MULTIPLEDOMAINS;
#endif
}

/*! This is the main routine for the domain decomposition.  It acts as a driver routine that allocates various temporary buffers, maps the
 *  particles back onto the periodic box if needed, and then does the domain decomposition, and a final Peano-Hilbert order of all particles as a tuning measure. */
void domain_Decomposition(int UseAllTimeBins, int SaveKeys, int do_particle_mergesplit_key)
{
    int i, ret, retsum, diff, highest_bin_to_include; size_t bytes, all_bytes; double t0, t1;
    
    /* call first -before- a merge-split, to be sure particles are in the correct order in the tree */
    // TO: we don't have to call this before merge_and_split particles()
    // Actually we shouldn't because there are tree-walks in merge_and_split_particles().
    //rearrange_particle_sequence();
    double t_drift_start = my_second(), t_mergesplit=0, t_rearrange=0, t_drift_loop=0, t_treefree=0, t_boxwrap=0, t_barrier=0;
    TreeDiscardImminent = 1; /* the standing tree dies at the force_treefree below: the prelude's split daughters are deliberately not inserted */
    wakeup_list_invalidate(); /* merge/split, rearrange, exchange and Peano order all move particles */
    if((All.Ti_Current > All.TimeBegin)&&(do_particle_mergesplit_key==1))
    {
        ESTEP_BEGIN(ESTEP_MERGE_SPLIT);
        merge_and_split_particles(); /* do the particle split/merge operations: only do this on tree-building super-steps */
    }
    t_mergesplit = timediff(t_drift_start, my_second());
    double t_tmp = my_second();
    rearrange_particle_sequence(1); /* must be called after merge_and_split_particles, and should always be called before new domains are built; the tree is freed below */
    ESTEP_END(ESTEP_MERGE_SPLIT); /* after the rearrange: gas daughters join NumPart there; no-op when no bracket is open */
    t_rearrange = timediff(t_tmp, my_second());

    UseAllParticles = UseAllTimeBins;

    t_tmp = my_second();
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 256)
#endif
    for(i = 0; i < NumPart; i++) {if(P[i].Ti_current != All.Ti_Current) {drift_particle(i, All.Ti_Current);}}
    t_drift_loop = timediff(t_tmp, my_second());

#ifdef RANDOMIZE_GRAVTREE_PERIODIC
    /* main-integration decompositions only. FOF/SUBFIND pass UseAllTimeBins=1 and must not
     * change the frame: their group catalogs bypass fill_write_buffer and are never
     * un-shifted. Group-finding is translation-invariant, so the stable frame is fine. */
    if(UseAllTimeBins == 0) {domain_apply_random_shift();}
#endif

    t_tmp = my_second();
    force_treefree();
#ifdef DOMAIN_KEEP_BOUNDARIES
    domain_record_ownership_boundaries();
#endif
    domain_free();
    t_treefree = timediff(t_tmp, my_second());

    if(old_MaxPart) {All.MaxPart = new_MaxPart; old_MaxPart = 0;}   /* restores a capacity the storage was
                                                                       already allocated with, so it is not a
                                                                       capacity change */

    domain_raise_particle_capacity();

#ifdef BOX_PERIODIC
    t_tmp = my_second();
    do_box_wrapping();		/* map the particles back onto the box */
    t_boxwrap = timediff(t_tmp, my_second());
#endif

    t_tmp = my_second();
    MPI_Barrier(MPI_COMM_WORLD);
    t_barrier = timediff(t_tmp, my_second());
    double t_drift_total = timediff(t_drift_start, my_second());
    CPU_Step[CPU_DRIFT] += t_drift_total;
    if(ThisTask == 0) {
        printf("  domain_Decomp drift breakdown: mergesplit=%.4f rearrange=%.4f drift_loop=%.4f treefree=%.4f boxwrap=%.4f barrier=%.4f total=%.4f\n",
               t_mergesplit, t_rearrange, t_drift_loop, t_treefree, t_boxwrap, t_barrier, t_drift_total);
    }
    
    TreeReconstructFlag = 1;	/* ensures that new tree will be constructed */
    DomainReconstructFlag = 0;	/* the decomposition just happened; only the tree half remains owed */
    TreeDiscardImminent = 0;
    TreeOpsCount[TREEOPS_DECOMP]++;
    
    /* we take the closest cost factor */
    if(UseAllParticles) {highest_bin_to_include = All.HighestOccupiedTimeBin;} else {highest_bin_to_include = All.HighestActiveTimeBin;}
    
    for(i = 1, TakeLevel = 0, diff = abs(All.LevelToTimeBin[0] - highest_bin_to_include); i < GRAVCOSTLEVELS; i++)
        {if(diff > abs(All.LevelToTimeBin[i] - highest_bin_to_include)) {TakeLevel = i; diff = abs(All.LevelToTimeBin[i] - highest_bin_to_include);}}
    
    PRINT_STATUS("Domain decomposition building... LevelToTimeBin[TakeLevel=%d]=%d  (presently allocated=%g MB)", TakeLevel, All.LevelToTimeBin[TakeLevel], AllocatedBytes / (1024.0 * 1024.0));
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

      maxLoad = (int) (All.MaxPart * REDUC_FAC_FOR_MEMORY_IN_DOMAIN);
      maxLoadgas = (int) (All.MaxPartGas * REDUC_FAC_FOR_MEMORY_IN_DOMAIN);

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

      myfree(topNodes);

      myfree(domainCountGas);
      myfree(domainCount);
      myfree(domainWorkGas);
      myfree(domainWork);
      myfree(list_workgas);
      myfree(list_work);
      myfree(list_loadgas);
      myfree(list_load);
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
        if(All.TopNodeAllocFactor > 1000) {printf("something seems to be going seriously wrong here. Stopping.\n"); fflush(stdout); endrun(781);}
      }
    }
    while(retsum);

    t1 = my_second();

    PRINT_STATUS(" ..domain decomposition done. (took %g sec)", timediff(t0, t1));
    CPU_Step[CPU_DOMAIN] += measure_time();

    for(i = 0; i < NumPart; i++) {if(P[i].Type > 5 || P[i].Type < 0) {printf("task=%d:  P[i=%d].Type=%d\n", ThisTask, i, P[i].Type); endrun(111111);}}

#ifdef SUBFIND
    if(GrNr < 0)			/* we don't do it when SUBFIND is executed for a certain group */
#endif
    {peano_hilbert_order();}
    CPU_Step[CPU_PEANO] += measure_time();

  LightRepartitionCount = 0; /* reset counter: top tree is fresh */

  /* save keys persistently for potential lightweight repartition */
  if(PersistentKeySize < All.MaxPart) {
      if(PersistentKey) {free(PersistentKey);}
      PersistentKey = (peanokey *) malloc(All.MaxPart * sizeof(peanokey));
      PersistentKeySize = All.MaxPart;
  }
  memcpy(PersistentKey, Key, NumPart * sizeof(peanokey));

  myfree(Key);
  memmove(TopNodes + NTopnodes, DomainTask, NTopnodes * sizeof(int));
  TopNodes = (struct topnode_data *) myrealloc(TopNodes, bytes = (NTopnodes * sizeof(struct topnode_data) + NTopnodes * sizeof(int)));
  PRINT_STATUS(" ..freed %g MByte in top-level domain structure", (MaxTopNodes - NTopnodes) * sizeof(struct topnode_data) / (1024.0 * 1024.0));
  DomainTask = (int *) (TopNodes + NTopnodes);
  force_treeallocate((int) (All.TreeAllocFactor * All.MaxPart) + NTopnodes, All.MaxPart);
#ifdef DOMAIN_CHECKSUM
  {unsigned long long h = 0, hg = 0; for(i = 0; i < NumPart; i++) {h += domain_checksum_mix((unsigned long long)P[i].ID, (unsigned long long)ThisTask);}
   MPI_Allreduce(&h, &hg, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
   if(ThisTask == 0) {printf("Domain checksum: step=%lld cost=%016llx owner=%016llx\n", (long long)All.NumCurrentTiStep, domain_checksum_cost, hg);}}
#endif
  reconstruct_timebins();
#ifdef KETJU_REGULARIZATION
  ketju_mark_regions_stale(); /* exchange + Peano-Hilbert reorder moved particles between slots and tasks */
#endif
}


/*! Lightweight domain repartition: reuses the existing top-tree structure and Peano-Hilbert keys,
 *  only recomputing particle costs, re-splitting, and exchanging particles that changed domain.
 *  Skips: key computation, sorting, top-tree building/combining, and PH reorder.
 *  This is O(N) instead of O(N log N) and avoids expensive MPI tree combination. */
void domain_Decomposition_light(int UseAllTimeBins)
{
    wakeup_list_invalidate(); /* rearrange and exchange move particles */
    int i, no; size_t bytes; double t0, t1;

    /* fall back to full decomposition if persistent state is not available, or if
       too many consecutive lightweight repartitions have occurred (top tree may be stale) */
    if(!PersistentKey || !domain_allocated_flag || LightRepartitionCount >= MAX_LIGHT_REPARTITIONS) {domain_Decomposition(UseAllTimeBins, 0, 1); return;}
    LightRepartitionCount++;

    double t_light_start = my_second(), t_light_rearrange=0, t_light_drift=0, t_light_boxwrap=0, t_light_barrier=0;
    TreeDiscardImminent = 1; /* as in the full decomposition: the tree dies before the next walk */
    rearrange_particle_sequence(1); /* the tree is freed below */
    t_light_rearrange = timediff(t_light_start, my_second());
    UseAllParticles = UseAllTimeBins;

    double t_tmp2 = my_second();
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 256)
#endif
    for(i = 0; i < NumPart; i++) {if(P[i].Ti_current != All.Ti_Current) {drift_particle(i, All.Ti_Current);}}
    t_light_drift = timediff(t_tmp2, my_second());

#ifdef BOX_PERIODIC
    t_tmp2 = my_second();
    do_box_wrapping();
    t_light_boxwrap = timediff(t_tmp2, my_second());
#endif

    t_tmp2 = my_second();
    MPI_Barrier(MPI_COMM_WORLD);
    t_light_barrier = timediff(t_tmp2, my_second());
    double t_light_total = timediff(t_light_start, my_second());
    CPU_Step[CPU_DRIFT] += t_light_total;
    if(ThisTask == 0) {
        printf("  domain_light drift breakdown: rearrange=%.4f drift_loop=%.4f boxwrap=%.4f barrier=%.4f total=%.4f\n",
               t_light_rearrange, t_light_drift, t_light_boxwrap, t_light_barrier, t_light_total);
    }

    /* The light path rekeys against the extent measured at the LAST full decomposition, and
       domain_double_to_int() is a bare mantissa mask with no clamp: a coordinate at or beyond the
       upper edge sums to >= 2.0 and keys to the FIRST cell (mantissa wraps), one below the corner
       lands in the [0.5,1) binade -- either way a spatially wrong top node, silently. The full
       decomposition is safe only because domain_findExtent() pads by 0.1%, which a fast-moving
       particle (a sink ejection) can outrun between full decompositions. So validate the sum the
       key is actually built from, and escalate to the full decomposition -- which remeasures the
       extent -- when any particle has left it. Negated comparisons so a NaN position also trips. */
    if(domain_extent_outgrown())
    {
        if(ThisTask == 0) {printf("  domain_light: a particle has left the stored domain extent; falling back to a full decomposition\n");}
        domain_Decomposition(UseAllTimeBins, 0, 1);
        return;
    }

    /* we take the closest cost factor */
    int diff, highest_bin_to_include;
    if(UseAllParticles) {highest_bin_to_include = All.HighestOccupiedTimeBin;} else {highest_bin_to_include = All.HighestActiveTimeBin;}
    for(i = 1, TakeLevel = 0, diff = abs(All.LevelToTimeBin[0] - highest_bin_to_include); i < GRAVCOSTLEVELS; i++)
        {if(diff > abs(All.LevelToTimeBin[i] - highest_bin_to_include)) {TakeLevel = i; diff = abs(All.LevelToTimeBin[i] - highest_bin_to_include);}}

    PRINT_STATUS("Domain decomposition (lightweight)... LevelToTimeBin[TakeLevel=%d]=%d", TakeLevel, All.LevelToTimeBin[TakeLevel]);
    t0 = my_second();

    /* free force tree but keep domain structures (TopNodes, DomainTask) */
    force_treefree();

    TreeReconstructFlag = 1;
    DomainReconstructFlag = 0;
    TreeDiscardImminent = 0;
    TreeOpsCount[TREEOPS_DECOMP_LIGHT]++;

    int multipledomains = DomainSegmentsPerTask; /* the standing top tree was refined for this count */

    /* recompute keys for particles that may have drifted across cell boundaries */
    Key = PersistentKey; /* reuse persistent key storage directly */
    for(i = 0; i < NumPart; i++)
    {
        Key[i] = domain_peano_key(i, NULL);
    }

    /* temporarily reconstruct the local topNodes from the persistent TopNodes for domain_sumCost.
       We need the local_topnode_data format with Daughter/Leaf/StartKey/Size fields. */
    topNodes = (struct local_topnode_data *) mymalloc("topNodes_light", NTopnodes * sizeof(struct local_topnode_data));
    for(i = 0; i < NTopnodes; i++)
    {
        topNodes[i].StartKey = TopNodes[i].StartKey;
        topNodes[i].Size = TopNodes[i].Size;
        topNodes[i].Daughter = TopNodes[i].Daughter;
        topNodes[i].Leaf = TopNodes[i].Leaf;
    }

    /* recompute per-particle costs */
    for(i = 0; i < 6; i++) {NtypeLocal[i] = 0;}
    particle_total_cost = (float *) mymalloc("particle_total_cost", NumPart * sizeof(float));
    particle_costfactor = (float *) mymalloc("particle_costfactor", NumPart * sizeof(float));
    for(i = 0, gravcost = gascost = 0; i < NumPart; i++)
    {
        NtypeLocal[P[i].Type]++;
        double wt_0 = domain_particle_costfactor(i);
        double wt_mult = domain_particle_cost_multiplier(i);
        particle_costfactor[i] = (float)wt_0;
        double wt_freq = 1;
#if defined(DOMAIN_FREQ_WEIGHT) && !defined(DOMAIN_FREQ_WEIGHT_SPLIT_ONLY)
        wt_freq = domain_freq_weight(i); /* drives refinement, split and assignment */
#endif
        particle_total_cost[i] = (float)((1 + wt_mult) * wt_0 * wt_freq);
        gravcost += particle_total_cost[i];
        if(P[i].Type == 0) {if(TimeBinActive[P[i].TimeBin] || UseAllParticles) {gascost += wt_0;}}
    }
    sumup_large_ints(6, NtypeLocal, Ntype);
    for(i = 0, totpartcount = 0; i < 6; i++) {totpartcount += Ntype[i];}
    MPI_Allreduce(&gravcost, &totgravcost, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(&gascost, &totgascost, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

#if (DOMAIN_TIMEBINS == 1)
    domain_init_timebin_costs();
#endif

    /* allocate work/count arrays */
    domainWork = (float *) mymalloc("domainWork", NTopnodes * sizeof(float));
    domainWorkGas = (float *) mymalloc("domainWorkGas", NTopnodes * sizeof(float));
    domainCount = (int *) mymalloc("domainCount", NTopnodes * sizeof(int));
    domainCountGas = (int *) mymalloc("domainCountGas", NTopnodes * sizeof(int));

    /* recompute costs per top-tree leaf */
    domain_sumCost();

    /* free cost caches (LIFO: domainCountGas is on top, but we need them for the split below,
       so free cost arrays first since they sit below domainWork on the stack) */
    /* Actually cost arrays are above domainWork... let's just keep them all alive until the end. */

    /* allocate list arrays for the split/assignment */
    toGo = (int *) mymalloc("toGo", NTask * sizeof(int));
    toGoGas = (int *) mymalloc("toGoGas", NTask * sizeof(int));
    toGet = (int *) mymalloc("toGet", NTask * sizeof(int));
    toGetGas = (int *) mymalloc("toGetGas", NTask * sizeof(int));
    list_NumPart = (int *) mymalloc("list_NumPart", NTask * sizeof(int));
    list_N_gas = (int *) mymalloc("list_N_gas", NTask * sizeof(int));
    list_load = (int *) mymalloc("list_load", NTask * sizeof(int));
    list_loadgas = (int *) mymalloc("list_loadgas", NTask * sizeof(int));
    list_work = (double *) mymalloc("list_work", NTask * sizeof(double));
    list_workgas = (double *) mymalloc("list_workgas", NTask * sizeof(double));

    maxLoad = (int) (All.MaxPart * REDUC_FAC_FOR_MEMORY_IN_DOMAIN);
    maxLoadgas = (int) (All.MaxPartGas * REDUC_FAC_FOR_MEMORY_IN_DOMAIN);

    /* re-split and re-assign */
    domain_findSplit_work_balanced(multipledomains * NTask, NTopleaves);
    domain_assign_load_or_work_balanced(1, multipledomains);

    int status = domain_check_memory_bound(multipledomains);
    if(status != 0)
    {
        domain_findSplit_load_balanced(multipledomains * NTask, NTopleaves);
        domain_assign_load_or_work_balanced(0, multipledomains);
        status = domain_check_memory_bound(multipledomains);
        if(status != 0) {if(ThisTask == 0) {printf("Lightweight repartition: memory bound violated.\n");}}
    }

#if (DOMAIN_TIMEBINS == 1)
    /* Freed only after the retry above, which calls domain_assign_load_or_work_balanced() a
       second time and reads these arrays. Freeing before it dereferences NULL -- and the
       per-timebin scheme expands to whatever PartAllocFactor ceiling it is given, so the memory
       bound is always violated and the retry always runs. Raising PartAllocFactor moves the
       wall, it does not avoid it. */
    if(domainBinGravCost) {free(domainBinGravCost); domainBinGravCost = NULL;}
    if(domainBinHydroCost) {free(domainBinHydroCost); domainBinHydroCost = NULL;}
#endif

    /* flag particles that need to move */
    for(i = 0; i < NumPart; i++)
    {
        no = domain_toptree_leaf(Key[i], topNodes);
        int task = DomainTask[no];
        if(task != ThisTask) {P[i].Type |= 32;}
    }

    /* exchange particles */
    int ret; size_t exchange_limit;
    do
    {
        exchange_limit = FreeBytes - NTask * (24 * sizeof(int) + 16 * sizeof(MPI_Request));
        if(exchange_limit <= 0) {endrun(1223);}
        ret = domain_countToGo(exchange_limit);
        domain_exchange();
    }
    while(ret > 0);

    /* free everything in LIFO order */
    myfree(list_workgas); myfree(list_work); myfree(list_loadgas); myfree(list_load);
    myfree(list_N_gas); myfree(list_NumPart);
    myfree(toGetGas); myfree(toGet); myfree(toGoGas); myfree(toGo);
    myfree(domainCountGas); myfree(domainCount); myfree(domainWorkGas); myfree(domainWork);
    myfree(particle_costfactor); myfree(particle_total_cost);
    myfree(topNodes);

    t1 = my_second();
    PRINT_STATUS(" ..lightweight domain repartition done. (took %g sec)", timediff(t0, t1));
    CPU_Step[CPU_DOMAIN] += measure_time();

    /* update persistent keys for moved particles */
    for(i = 0; i < NumPart; i++)
    {
        PersistentKey[i] = domain_peano_key(i, NULL);
    }
    Key = NULL; /* no longer valid as a mymalloc pointer */

    force_treeallocate((int) (All.TreeAllocFactor * All.MaxPart) + NTopnodes, All.MaxPart);
    reconstruct_timebins();
#ifdef KETJU_REGULARIZATION
    ketju_mark_regions_stale(); /* the exchange moved particles between slots and tasks */
#endif
}


#ifdef DOMAIN_ESCAPE_REPAIR
#ifndef DOMAIN_ESCAPE_REPAIR_MAX_FRACTION
#define DOMAIN_ESCAPE_REPAIR_MAX_FRACTION 1.0e-3 /*!< escaped fraction of any rank's particles above which the repair declines */
#endif
/*! Ownership repair: the cheap answer when a tree rebuild finds particles keyed into another rank's top-leaf
 *  (the escape test in the run.cc ladder). The top tree and the segment->rank assignment are kept and only the
 *  escaped particles are sent to the ranks owning their leaves, which restores what the rebuild needs -- every
 *  local particle keys into a local top-leaf -- without a new top tree, re-split, near-total exchange or Peano
 *  reorder. Balance is what the last decomposition left plus the moved particles; the next big-step
 *  decomposition rebalances. The standing tree stays allocated and is rebuilt by the next gravity_tree.
 *
 *  Runs the merge/split + rearrange prelude of the decomposition it replaces first, so those keep their
 *  cadence, then declines -- nothing moved, flags cleared -- if any rank holds a particle outside the domain
 *  extent (its key names some other cell; only a decomposition re-measures the extent), more than
 *  DOMAIN_ESCAPE_REPAIR_MAX_FRACTION of any rank's particles escaped (the layout is stale enough to rebalance),
 *  the repaired layout would break the decomposition's memory bound, or a restart's capacity change is still
 *  pending. On decline the caller decomposes, without repeating merge/split.
 *  Collective; every decision is reduced, so all ranks return the same value: 1 repaired, 0 declined. */
int domain_repair_escaped_ownership(void)
{
    int i, n_esc = 0, outside = 0;
    double t_start = my_second(), t_prelude, t_keys;
    TreeDiscardImminent = 1; /* the standing tree is rebuilt before the next walk: split daughters are not inserted */
    wakeup_list_invalidate(); /* merge/split, rearrange and the exchange move particles */
#ifndef DOMAIN_LIGHTWEIGHT_REPARTITION /* the escalation it replaces there (the light path) does no merge/split */
    if(All.Ti_Current > All.TimeBegin) {merge_and_split_particles();}
#endif
    rearrange_particle_sequence(1);
    TreeDiscardImminent = 0;
    t_prelude = my_second();

    if(PersistentKeySize < All.MaxPart) /* scratch key storage, as the light path uses it; contents are not needed */
    {
        if(PersistentKey) {free(PersistentKey);}
        PersistentKey = (peanokey *) malloc(All.MaxPart * sizeof(peanokey));
        PersistentKeySize = All.MaxPart;
    }
    Key = PersistentKey;
    topNodes = (struct local_topnode_data *) mymalloc("topNodes_repair", NTopnodes * sizeof(struct local_topnode_data));
    for(i = 0; i < NTopnodes; i++)
    {
        topNodes[i].StartKey = TopNodes[i].StartKey;
        topNodes[i].Size = TopNodes[i].Size;
        topNodes[i].Daughter = TopNodes[i].Daughter;
        topNodes[i].Leaf = TopNodes[i].Leaf;
    }
    toGo = (int *) mymalloc("toGo", NTask * sizeof(int));
    toGoGas = (int *) mymalloc("toGoGas", NTask * sizeof(int));
    toGet = (int *) mymalloc("toGet", NTask * sizeof(int));
    toGetGas = (int *) mymalloc("toGetGas", NTask * sizeof(int));
    list_NumPart = (int *) mymalloc("list_NumPart", NTask * sizeof(int));
    list_N_gas = (int *) mymalloc("list_N_gas", NTask * sizeof(int));

    for(i = 0; i < NumPart; i++)
    {
        if(domain_particle_outside_extent(i)) {outside = 1; continue;}
        Key[i] = domain_peano_key(i, NULL);
        if(DomainTask[domain_toptree_leaf(Key[i], topNodes)] != ThisTask) {P[i].Type |= 32; n_esc++;}
    }
    t_keys = my_second();

    /* [0] extent outgrown, [1] too many escapes, [2] repaired layout over the memory bound or the exchange would
       need more than one round, [3] restart capacity pending, [4] escapes on the worst rank */
    int bad[5] = {outside, (n_esc > DOMAIN_ESCAPE_REPAIR_MAX_FRACTION * NumPart), 0, (old_MaxPart != 0), n_esc}, bad_any[5];
    MPI_Allreduce(bad, bad_any, 5, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    long long n_esc_tot = 0, n_esc_loc = n_esc;
    MPI_Allreduce(&n_esc_loc, &n_esc_tot, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    int ok = !bad_any[0] && !bad_any[1] && !bad_any[3];
    if(ok)
    {
        maxLoad = (int) (All.MaxPart * REDUC_FAC_FOR_MEMORY_IN_DOMAIN);
        maxLoadgas = (int) (All.MaxPartGas * REDUC_FAC_FOR_MEMORY_IN_DOMAIN);
        size_t exchange_limit = FreeBytes - NTask * (24 * sizeof(int) + 16 * sizeof(MPI_Request));
        int partial = domain_countToGo(exchange_limit); /* reduced inside: rank-uniform */
        long long load = NumPart, loadgas = N_gas;
        for(i = 0; i < NTask; i++) {load += toGet[i] - toGo[i]; loadgas += toGetGas[i] - toGoGas[i];}
        bad[2] = (partial || load > maxLoad || loadgas > maxLoadgas);
        MPI_Allreduce(&bad[2], &bad_any[2], 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        ok = !bad_any[2];
    }
    if(ok) {domain_exchange();} /* clears the flags of what it sends */
    else {for(i = 0; i < NumPart; i++) {P[i].Type &= 15;}}

    myfree(list_N_gas); myfree(list_NumPart);
    myfree(toGetGas); myfree(toGet); myfree(toGoGas); myfree(toGo);
    myfree(topNodes);
    Key = NULL;

    if(ThisTask == 0)
    {
        if(ok) {printf(" ..escape repair: moved %lld particles (at most %d from one rank) in %.4f s (prelude %.4f, keys %.4f)\n", n_esc_tot, bad_any[4],
                       timediff(t_start, my_second()), timediff(t_start, t_prelude), timediff(t_prelude, t_keys));}
        else {printf(" ..escape repair declined (%s): %lld escaped (at most %d on one rank); decomposing\n",
                     bad_any[0] ? "outside extent" : bad_any[3] ? "capacity change pending" : bad_any[1] ? "too many" : "memory bound", n_esc_tot, bad_any[4]);}
    }
    if(!ok) {return 0;}

    TreeReconstructFlag = 1;
    TreeOpsCount[TREEOPS_REPAIR]++;
    reconstruct_timebins();
#ifdef TREE_INTEGRITY_AUDITS
    if(domain_any_local_particle_escaped()) {printf("Task %d: a particle is still outside this rank's top-leaves after the escape repair\n", ThisTask); fflush(stdout); endrun(91575);}
#endif
    CPU_Step[CPU_DOMAIN] += measure_time();
    return 1;
}
#endif


/*! This function allocates all the stuff that will be required for the tree-construction/walk later on */
void domain_allocate(void)
{
  size_t bytes, all_bytes = 0;

  MaxTopNodes = (int) (All.TopNodeAllocFactor * All.MaxPart + 1);

  DomainStartList = (int *) mymalloc("DomainStartList", bytes = (NTask * MULTIPLEDOMAINS * sizeof(int)));
  all_bytes += bytes;

  DomainEndList = (int *) mymalloc("DomainEndList", bytes = (NTask * MULTIPLEDOMAINS * sizeof(int)));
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
static int *save_DomainStartList, *save_DomainEndList, save_DomainSegmentsPerTask;

void domain_free_trick(void)
{
  if(domain_allocated_flag)
    {
      save_TopNodes = TopNodes;
      save_DomainEndList = DomainEndList;
      save_DomainStartList = DomainStartList;
      save_DomainSegmentsPerTask = DomainSegmentsPerTask;
      domain_allocated_flag = 0;
    }
  else
    {endrun(131231);}
}

void domain_allocate_trick(void)
{
  domain_allocated_flag = 1;
  TopNodes = save_TopNodes;
  DomainEndList = save_DomainEndList;
  DomainStartList = save_DomainStartList;
  DomainSegmentsPerTask = save_DomainSegmentsPerTask;
}


/* this function determines how particle work-costs are 'weighted' for load-balancing. if you 
    have additional, expensive physics which only apply to a subset of particles, it may be worth 
    up-weighting those particles here, so the code knows to try and spread them around. otherwise, 
    they may end up all bunched onto the same processor */
double domain_particle_cost_multiplier(int i)
{
    double multiplier = 0;
    
    if(P[i].Type == 0) /* for gas, weight particles with large neighbor number more, since they require more work */
    {
        double nngb_reduced = P[i].NumNgb; /* remember, in density.c we reduce this by pow(1/NUMDIMS), for use in other routines: need to correct here */
#if (NUMDIMS==3)
        multiplier = nngb_reduced*nngb_reduced*nngb_reduced / All.DesNumNgb;
#elif (NUMDIMS==2)
        multiplier = nngb_reduced*nngb_reduced / All.DesNumNgb;
#else
        multiplier = nngb_reduced / All.DesNumNgb;
#endif
        if(multiplier < 0.5) {multiplier = 0.5;} // floor //
    } // end gas check

#if defined(GALSF) /* with star formation active, we will up-weight star particles which are active feedback sources */
#ifndef CHIMES /* With CHIMES, the chemistry dominates the cost, so we boost (dense) gas but not stars. */
    if(((P[i].Type == 4)||((All.ComovingIntegrationOn==0)&&((P[i].Type == 2)||(P[i].Type==3))))&&(P[i].Mass>0))
    {
        double star_age = evaluate_stellar_age_Gyr(i);
        if(star_age>0.1) {multiplier = 3.125;} else {if(star_age>0.035) {multiplier = 5.;} else {multiplier = 10.;}}
    }
#endif 
#endif

#ifdef CHIMES 
    /* With CHIMES, cost is dominated by the chemistry, particularly in dense gas. We therefore boost the cost factor of gas particles with nH >~ 1 cm^-3. */
    if(P[i].Type == 0) {double nH_cgs = CellP[i].Density * All.cf_a3inv * UNIT_DENSITY_IN_NHCGS; if(nH_cgs > 1) {multiplier = 10.0;}}
#endif
    
#ifdef CRFLUID_EVOLVE_SPECTRUM // again, cost totally dominated by dense gas here, this helps significantly
    if(P[i].Type == 0) {double nH_cgs = CellP[i].Density * All.cf_a3inv * UNIT_DENSITY_IN_NHCGS; if(nH_cgs > 1) {multiplier *= 100.;} else {multiplier *= 10.;}}
#endif
    
    return multiplier;
}


/* simple function to return costfactor for pure gravity calculation: based just on gravcost calculation, with constant for safety */
double domain_particle_costfactor(int i)
{
    return 0.1 + P[i].GravCost[TakeLevel];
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
    domain_fac_work = (1.0 - alpha) * domain_fac_work + alpha * target_work;
    domain_fac_load = (1.0 - alpha) * domain_fac_load + alpha * target_load;
    domain_fac_workgas = (1.0 - alpha) * domain_fac_workgas + alpha * target_workgas;

    /* ensure minimum floor */
    if(domain_fac_work < eps) domain_fac_work = eps;
    if(domain_fac_load < eps) domain_fac_load = eps;

    if(ThisTask == 0) {
        printf("Domain adaptive weights: work=%.3f  load=%.3f  workgas=%.3f  (imbalance: work=%.3f load=%.3f gas=%.3f)\n",
               domain_fac_work, domain_fac_load, domain_fac_workgas, imbal_work, imbal_load, imbal_workgas);
    }
}


/*! This function carries out the actual domain decomposition for all
 *  particle types. It will try to balance the work-load for each domain,
 *  as estimated based on the P[i]-GravCost values.  The decomposition will
 *  respect the maximum allowed memory-imbalance given by the value of
 *  PartAllocFactor.
 */
#ifdef DOMAIN_KEEP_OWNERS
/*! For each segment of the fresh split (DomainStartList/DomainEndList, nseg entries), find the rank holding most
 *  of its particles right now, and how many: one leaf lookup per local particle and one MAXLOC reduction. */
static void domain_keep_owner_census(int nseg)
{
    std::vector<int> leaf_seg(NTopleaves, -1);
    for(int s = 0; s < nseg; s++) {for(int leaf = DomainStartList[s]; leaf <= DomainEndList[s]; leaf++) {leaf_seg[leaf] = s;}}
    struct int_pair {int count, rank;}; /* MPI_2INT layout */
    int_pair *loc = (int_pair *) mymalloc("keep_census_loc", nseg * sizeof(int_pair)), *glob = (int_pair *) mymalloc("keep_census_glob", nseg * sizeof(int_pair));
    for(int s = 0; s < nseg; s++) {loc[s].count = 0; loc[s].rank = ThisTask;}
    for(int i = 0; i < NumPart; i++)
    {
#ifdef SUBFIND
        if(GrNr >= 0 && P[i].GrNr != GrNr) {continue;}
#endif
        int s = leaf_seg[domain_toptree_leaf(Key[i], topNodes)]; if(s >= 0) {loc[s].count++;}
    }
    MPI_Allreduce(loc, glob, nseg, MPI_2INT, MPI_MAXLOC, MPI_COMM_WORLD);
    KeepOwnerRank.resize(nseg); KeepOwnerCount.resize(nseg);
    for(int s = 0; s < nseg; s++) {KeepOwnerRank[s] = (glob[s].count > 0) ? glob[s].rank : -1; KeepOwnerCount[s] = glob[s].count;}
    myfree(glob); myfree(loc);
}
#endif

int domain_decompose(void)
{
    int i, no, status;
    long long sumtogo, sumload, sumloadgas;
    int maxload, maxloadgas, multipledomains;
    double sumwork, maxwork, sumworkgas, maxworkgas;

    for(i = 0; i < 6; i++) {NtypeLocal[i] = 0;}

    /* compute and cache per-particle costs once, reused in domain_check_for_local_refine and domain_sumCost.
       The frequency weight (DOMAIN_FREQ_WEIGHT) is folded in here, so it drives the top-tree refinement too, unless
       DOMAIN_FREQ_WEIGHT_SPLIT_ONLY, which applies it in domain_sumCost only. */
    particle_total_cost = (float *) mymalloc("particle_total_cost", NumPart * sizeof(float));
    particle_costfactor = (float *) mymalloc("particle_costfactor", NumPart * sizeof(float));
    for(i = 0, gravcost = gascost = 0; i < NumPart; i++)
    {
#ifdef SUBFIND
        if(GrNr >= 0 && P[i].GrNr != GrNr) {continue;}
#endif
        NtypeLocal[P[i].Type]++;
        double wt_0 = domain_particle_costfactor(i);
        double wt_mult = domain_particle_cost_multiplier(i);
        particle_costfactor[i] = (float)wt_0;
        double wt_freq = 1;
#if defined(DOMAIN_FREQ_WEIGHT) && !defined(DOMAIN_FREQ_WEIGHT_SPLIT_ONLY)
        wt_freq = domain_freq_weight(i); /* drives refinement, split and assignment */
#endif
        particle_total_cost[i] = (float)((1 + wt_mult) * wt_0 * wt_freq);
        gravcost += particle_total_cost[i];
        if(P[i].Type == 0) {if(TimeBinActive[P[i].TimeBin] || UseAllParticles) {gascost += wt_0;}}
    }
    /* because Ntype[] is of type `long long', we cannot do a simple MPI_Allreduce() to sum the total particle numbers */
    sumup_large_ints(6, NtypeLocal, Ntype);

    for(i = 0, totpartcount = 0; i < 6; i++) {totpartcount += Ntype[i];}

    multipledomains = domain_segments_per_task(totpartcount); /* before the top tree: its leaf limits scale with it */
    if(multipledomains != DomainSegmentsPerTask && ThisTask == 0)
        {printf("Domain segments per rank: %d -> %d (%lld particles over %d ranks)\n", DomainSegmentsPerTask, multipledomains, totpartcount, NTask);}
    DomainSegmentsPerTask = multipledomains;

    MPI_Allreduce(&gravcost, &totgravcost, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(&gascost, &totgascost, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#ifdef DOMAIN_CHECKSUM
    {unsigned long long h = 0; for(i = 0; i < NumPart; i++) {unsigned int b; memcpy(&b, &particle_total_cost[i], 4); h += domain_checksum_mix((unsigned long long)P[i].ID, b);}
     MPI_Allreduce(&h, &domain_checksum_cost, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);}
#endif

#ifdef DEVELOPER_MODE
    { /* What this decomposition balances on. Plain printf: PRINT_STATUS is silent on sub-steps,
         and that is where half the decompositions of a deep hierarchy happen. */
        double loc[2] = {0, 0}, glob[2];
        for(i = 0; i < NumPart; i++) {double g = P[i].GravCost[TakeLevel]; loc[0] += g; if(g > 0) {loc[1] += 1;}}
        MPI_Reduce(loc, glob, 2, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        if(ThisTask == 0)
        {
            printf("Domain cost: active_bin=%d TakeLevel=%d (bin %d) UseAll=%d  sum(GravCost)=%g over %.0f of %lld particles  totgravcost=%g totgascost=%g\n",
                   All.HighestActiveTimeBin, TakeLevel, All.LevelToTimeBin[TakeLevel], UseAllParticles,
                   glob[0], glob[1], (long long) totpartcount, totgravcost, totgascost);
            fflush(stdout);
        }
        /* Expected on a healthy big-step measurement: sum(GravCost) >> 0.1*N and most particles
           costed. sum(GravCost) ~ 0, or a few-percent subset costed, means the decomposition is
           count-balanced (or sink-skewed), not work-balanced. */
    }
#endif

#if (DOMAIN_TIMEBINS == 1)
    domain_init_timebin_costs(); /* compute per-timebin normalization before tree building / cost accumulation */
#endif
#ifdef DOMAIN_MULTIBIN
    domain_mb_setup();
#endif

    /* determine global dimensions of domain grid */
    domain_findExtent();
    if(domain_determineTopTree()) {myfree(particle_costfactor); myfree(particle_total_cost);
#ifdef DOMAIN_MULTIBIN
        if(domainWorkMB) {free(domainWorkMB); domainWorkMB = NULL;} MB_Active = 0;
#endif
        return 1;}
    myfree(particle_costfactor); myfree(particle_total_cost);

    /* find the split of the domain grid */
#ifdef DOMAIN_KEEP_BOUNDARIES
    domain_mark_boundary_candidates();
#endif
    multipledomains = DomainSegmentsPerTask; /* the top tree may have lowered it */
    domain_findSplit_work_balanced(multipledomains * NTask, NTopleaves);
#ifdef DOMAIN_KEEP_BOUNDARIES
    KeepBoundaryCand.clear(); /* only the main split snaps; the memory-bound fallback below is the plain load split */
#endif
#ifdef DOMAIN_KEEP_OWNERS
    domain_keep_owner_census(multipledomains * NTask);
#endif
#ifdef DOMAIN_MULTIBIN
    if(MB_Active) {domain_mb_segment_levels(multipledomains * NTask);}
#endif
    domain_assign_load_or_work_balanced(1,multipledomains);

    status = domain_check_memory_bound(multipledomains);

    if(status != 0)		/* the optimum balanced solution violates memory constraint, let's try something different */
    {
      if(ThisTask == 0) {printf("Note: the domain decomposition is suboptimum because the ceiling for memory-imbalance is reached\n");}

      domain_findSplit_load_balanced(multipledomains * NTask, NTopleaves);
      domain_assign_load_or_work_balanced(0,multipledomains);
      status = domain_check_memory_bound(multipledomains);

      if(status != 0)
      {
#if (DOMAIN_TIMEBINS == 1)
          free(domainBinHydroCost); free(domainBinGravCost);
          domainBinHydroCost = domainBinGravCost = NULL;
#endif
          if(ThisTask == 0) {printf("No domain decomposition that stays within memory bounds is possible.\n");}
          endrun(0);
      }
    }
#if (DOMAIN_TIMEBINS == 1)
    /* Freed here, after the memory-bound retry above: that retry calls
       domain_assign_load_or_work_balanced() a second time and reads these arrays. Freeing before
       it dereferences NULL. Same defect existed in domain_Decomposition_light(). */
    if(domainBinHydroCost) {free(domainBinHydroCost); domainBinHydroCost = NULL;}
    if(domainBinGravCost)  {free(domainBinGravCost);  domainBinGravCost  = NULL;}
#endif
#ifdef DOMAIN_MULTIBIN
    if(domainWorkMB) {free(domainWorkMB); domainWorkMB = NULL;}
    MB_Active = 0; std::vector<double>().swap(MB_SegLev);
#endif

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
    MPI_Bcast(&domain_fac_work, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(&domain_fac_load, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(&domain_fac_workgas, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    /* flag the particles that need to be exported */

    for(i = 0; i < NumPart; i++)
    {
#ifdef SUBFIND
      if(GrNr >= 0 && P[i].GrNr != GrNr) {continue;}
#endif

      no = domain_toptree_leaf(Key[i], topNodes);
      int task = DomainTask[no];
      if(task != ThisTask) {P[i].Type |= 32;}
    }

    int iter = 0, ret;
    size_t exchange_limit;

    do
    {
        exchange_limit = FreeBytes - NTask * (24 * sizeof(int) + 16 * sizeof(MPI_Request));

        if(exchange_limit <= 0)
        {
            printf("task=%d: exchange_limit=%d\n", ThisTask, (int) exchange_limit);
            endrun(1223);
        }

        /* determine for each cpu how many particles have to be shifted to other cpus */
        ret = domain_countToGo(exchange_limit);

        for(i = 0, sumtogo = 0; i < NTask; i++) {sumtogo += toGo[i];}

        sumup_longs(1, &sumtogo, &sumtogo);

        PRINT_STATUS(" ..iter=%d exchange of %d%09d particles (ret=%d)", iter, (int) (sumtogo / 1000000000), (int) (sumtogo % 1000000000), ret);

        domain_exchange();

        iter++;
    }
    while(ret > 0);

    return 0;
}






int domain_check_memory_bound(int multipledomains)
{
  int ta, m, i;
  int load, gasload, max_load, max_gasload;
  double work, workgas;

  max_load = max_gasload = 0;

  for(ta = 0; ta < NTask; ta++)
    {
      load = gasload = 0;
      work = workgas = 0;

      for(m = 0; m < multipledomains; m++)
      for(i = DomainStartList[ta * multipledomains + m]; i <= DomainEndList[ta * multipledomains + m]; i++)
	  {
	    load += domainCount[i];
	    gasload += domainCountGas[i];
	    work += domainWork[i];
	    workgas += domainWorkGas[i];
	  }

      list_load[ta] = load;
      list_loadgas[ta] = gasload;
      list_work[ta] = work;
      list_workgas[ta] = workgas;

      if(load > max_load) {max_load = load;}
      if(gasload > max_gasload) {max_gasload = gasload;}
    }

#ifdef SUBFIND
  if(GrNr >= 0)
    {
      load = max_load;
      gasload = max_gasload;

      for(i = 0; i < NumPart; i++)
	  {
	    if(P[i].GrNr != GrNr)
	    {
	      load++;
	      if(P[i].Type == 0) {gasload++;}
	    }
	  }
      MPI_Allreduce(&load, &max_load, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
      MPI_Allreduce(&gasload, &max_gasload, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    }
#endif

    if(max_load > maxLoad)
    {
      if(ThisTask == 0) {printf("desired memory imbalance=%g  (limit=%d, needed=%d)\n", (max_load * All.PartAllocFactor) / maxLoad, maxLoad, max_load);}
      return 1;
    }

    if(max_gasload > maxLoadgas)
    {
      if(ThisTask == 0) {printf("desired memory imbalance=%g  (GAS/FLUID) (limit=%d, needed=%d)\n", (max_gasload * All.PartAllocFactor) / maxLoadgas, maxLoadgas, max_gasload);}
      return 1;
    }

  return 0;
}


void domain_exchange(void)
{
  long count_togo = 0, count_togo_gas = 0, count_get = 0, count_get_gas = 0;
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

  for(i = 0; i < NTask; i++)
    {
      count_togo += toGo[i];
      count_togo_gas += toGoGas[i];

      count_get += toGet[i];
      count_get_gas += toGetGas[i];

    }

  partBuf = (struct particle_data *) mymalloc("partBuf", count_togo * sizeof(struct particle_data));
  gasBuf = (struct gas_cell_data *) mymalloc("gasBuf", count_togo_gas * sizeof(struct gas_cell_data));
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

  for(i = 0; i < NTask; i++) {count[i] = count_gas[i] = 0;}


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
#ifdef CHIMES
	      for(i = 0; i < ChimesGlobalVars.totalNumberOfSpecies; i++) {gasAbundancesBuf[((offset_gas[target] + count_gas[target]) * ChimesGlobalVars.totalNumberOfSpecies) + i] = ChimesGasVars[n].abundances[i];}
	      free_gas_abundances_memory(&(ChimesGasVars[n]), &ChimesGlobalVars);
	      ChimesGasVars[n].abundances = NULL;
	      ChimesGasVars[n].isotropic_photon_density = NULL;
	      ChimesGasVars[n].G0_parameter = NULL;
	      ChimesGasVars[n].H2_dissocJ = NULL;
	      gasChimesBuf[offset_gas[target] + count_gas[target]] = ChimesGasVars[n];
#endif
	      gasBuf[offset_gas[target] + count_gas[target]] = CellP[n];
	      count_gas[target]++;
	    }
	  else
	    {
	      partBuf[offset[target] + count[target]] = P[n];
	      keyBuf[offset[target] + count[target]] = Key[n];
	      count[target]++;
	    }


	  if(P[n].Type == 0)
	    {
	      P[n] = P[N_gas - 1];
	      CellP[n] = CellP[N_gas - 1];
	      Key[n] = Key[N_gas - 1];

#ifdef CHIMES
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
#endif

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

#ifdef CHIMES 
  free(tempAbundanceArray); 
#endif 

  long count_totget;

  count_totget = count_get_gas;

  if(count_totget)
    {
      memmove(P + N_gas + count_totget, P + N_gas, (NumPart - N_gas) * sizeof(struct particle_data));
      memmove(Key + N_gas + count_totget, Key + N_gas, (NumPart - N_gas) * sizeof(peanokey));
    }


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


#ifndef CHIMES
  { /* every message of the exchange posted at once, then one wait: a chain of blocking pairwise exchanges
       serializes on the slowest partner of each round. Placement is the same as the loop below. */
    std::vector<MPI_Request> req; req.reserve(10 * NTask);
    auto post = [&](bool is_send, char *buf, size_t bytes, int peer, int tag) {
        for(size_t done = 0; done < bytes;)
        {
            int piece = (int) ((bytes - done < (size_t) INT_MAX) ? (bytes - done) : (size_t) INT_MAX);
            req.emplace_back();
            if(is_send) {MPI_Isend(buf + done, piece, MPI_BYTE, peer, tag, MPI_COMM_WORLD, &req.back());}
            else {MPI_Irecv(buf + done, piece, MPI_BYTE, peer, tag, MPI_COMM_WORLD, &req.back());}
            done += piece;
        }
    };
    for(ngrp = 1; ngrp < (1 << PTask); ngrp++)
    {
        target = ThisTask ^ ngrp;
        if(target >= NTask) {continue;}
        post(false, (char *) (P + offset_recv_gas[target]), count_recv_gas[target] * sizeof(struct particle_data), target, TAG_PDATA_GAS);
        post(false, (char *) (CellP + offset_recv_gas[target]), count_recv_gas[target] * sizeof(struct gas_cell_data), target, TAG_GASDATA);
        post(false, (char *) (Key + offset_recv_gas[target]), count_recv_gas[target] * sizeof(peanokey), target, TAG_KEY_GAS);
        post(false, (char *) (P + offset_recv[target]), count_recv[target] * sizeof(struct particle_data), target, TAG_PDATA);
        post(false, (char *) (Key + offset_recv[target]), count_recv[target] * sizeof(peanokey), target, TAG_KEY);
        post(true, (char *) (partBuf + offset_gas[target]), count_gas[target] * sizeof(struct particle_data), target, TAG_PDATA_GAS);
        post(true, (char *) (gasBuf + offset_gas[target]), count_gas[target] * sizeof(struct gas_cell_data), target, TAG_GASDATA);
        post(true, (char *) (keyBuf + offset_gas[target]), count_gas[target] * sizeof(peanokey), target, TAG_KEY_GAS);
        post(true, (char *) (partBuf + offset[target]), count[target] * sizeof(struct particle_data), target, TAG_PDATA);
        post(true, (char *) (keyBuf + offset[target]), count[target] * sizeof(peanokey), target, TAG_KEY);
    }
    if(!req.empty()) {MPI_Waitall((int) req.size(), req.data(), MPI_STATUSES_IGNORE);}
  }
#else
  for(ngrp = 1; ngrp < (1 << PTask); ngrp++)
    {
      target = ThisTask ^ ngrp;

      if(target < NTask)
	{
	  if(count_gas[target] > 0 || count_recv_gas[target] > 0)
	    {
            MPI_Sizelimited_Sendrecv(partBuf + offset_gas[target], count_gas[target] * sizeof(struct particle_data),
			   MPI_BYTE, target, TAG_PDATA_GAS,
			   P + offset_recv_gas[target], count_recv_gas[target] * sizeof(struct particle_data),
			   MPI_BYTE, target, TAG_PDATA_GAS, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

            MPI_Sizelimited_Sendrecv(gasBuf + offset_gas[target], count_gas[target] * sizeof(struct gas_cell_data),
			   MPI_BYTE, target, TAG_GASDATA,
			   CellP + offset_recv_gas[target],
			   count_recv_gas[target] * sizeof(struct gas_cell_data), MPI_BYTE, target,
			   TAG_GASDATA, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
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
	      MPI_Sendrecv(partBuf + offset[target], count[target] * sizeof(struct particle_data),
			   MPI_BYTE, target, TAG_PDATA,
			   P + offset_recv[target], count_recv[target] * sizeof(struct particle_data),
			   MPI_BYTE, target, TAG_PDATA, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

	      MPI_Sendrecv(keyBuf + offset[target], count[target] * sizeof(peanokey),
			   MPI_BYTE, target, TAG_KEY,
			   Key + offset_recv[target], count_recv[target] * sizeof(peanokey),
			   MPI_BYTE, target, TAG_KEY, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
	    }
	}
    }
#endif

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

  NumPart += count_get;
  N_gas += count_get_gas;


  if(NumPart > All.MaxPart)
    {
      printf("Task=%d NumPart=%d All.MaxPart=%d\n", ThisTask, NumPart, All.MaxPart);
      endrun(787878);
    }

  if(N_gas > All.MaxPartGas)
    endrun(787879);


  myfree(keyBuf);
#ifdef CHIMES 
  myfree(gasAbundancesRecvBuf);
  myfree(gasAbundancesBuf);
  myfree(gasChimesBuf);
#endif 
  myfree(gasBuf);
  myfree(partBuf);


  myfree(offset_recv_gas);
  myfree(offset_recv);
  myfree(count_recv_gas);
  myfree(count_recv);

  myfree(offset_gas);
  myfree(offset);
  myfree(count_gas);
  myfree(count);
}



#ifdef DOMAIN_KEEP_BOUNDARIES
static void domain_record_ownership_boundaries(void)
{
    KeepBoundaryKeys.clear();
    if(!domain_allocated_flag || NTopleaves <= 1) {return;}
    std::vector<peanokey> leaf_key(NTopleaves);
    for(int i = 0; i < NTopnodes; i++) {if(TopNodes[i].Daughter < 0) {leaf_key[TopNodes[i].Leaf] = TopNodes[i].StartKey;}}
    for(int l = 1; l < NTopleaves; l++) {if(DomainTask[l] != DomainTask[l - 1]) {KeepBoundaryKeys.push_back(leaf_key[l]);}}
}

/*! A segment of the new split may start at the new leaf that contains an owner change of the standing layout. */
static void domain_mark_boundary_candidates(void)
{
    KeepBoundaryCand.assign(NTopleaves, 0);
    for(peanokey k : KeepBoundaryKeys) {KeepBoundaryCand[domain_toptree_leaf(k, topNodes)] = 1;}
}
#endif

void domain_findSplit_work_balanced(int ncpu, int ndomain)
{
  int i, start, end;
  double work, workgas, workavg, work_before, workavg_before;
  double load, fac_work, fac_load, fac_workgas;

  for(i = 0, work = load = workgas = 0; i < ndomain; i++)
    {
      work += domainWork[i];
      load += domainCount[i];
      workgas += domainWorkGas[i];
    }
 
      /* Use adaptive weights that are updated after each decomposition based on measured
         imbalance (GADGET-4 approach). The static variables domain_fac_work/workgas/load
         are adjusted in domain_update_adaptive_weights() after each decomposition. */
      if(workgas <= 0) {
          /* no gas work: redistribute gas weight to gravity and load */
          double total = domain_fac_work + domain_fac_load + domain_fac_workgas;
          fac_work = (domain_fac_work + 0.5 * domain_fac_workgas) / (total * work);
          fac_load = (domain_fac_load + 0.5 * domain_fac_workgas) / (total * load);
          fac_workgas = 0.0;
      } else {
          double total = domain_fac_work + domain_fac_load + domain_fac_workgas;
          fac_work = domain_fac_work / (total * work);
          fac_load = domain_fac_load / (total * load);
          fac_workgas = domain_fac_workgas / (total * workgas);
      }

  double fac_mb = 0; const float *wmb = NULL;
#ifdef DOMAIN_MULTIBIN
  if(MB_Active && domainWorkMB)
  {   /* fixed shares, not the adaptive ones: those chase the decomposition step's active-gas metric, which the multi-level
         assignment does not balance, and starve the count term the assignment's caps need */
      double t = 0; for(i = 0; i < ndomain; i++) {t += domainWorkMB[i];}
      if(t > 0) {fac_mb = DOMAIN_MULTIBIN_SPLIT / t; wmb = domainWorkMB; fac_work = 0.5 * (1 - DOMAIN_MULTIBIN_SPLIT) / work; fac_load = 0.5 * (1 - DOMAIN_MULTIBIN_SPLIT) / load; fac_workgas = 0;}
  }
#endif
#define DOMAIN_SPLIT_MB_TERM(e) (wmb ? fac_mb * wmb[e] : 0.0)

  workavg = 1.0 / ncpu;

#ifdef DOMAIN_KEEP_BOUNDARIES
  if((int) KeepBoundaryCand.size() == ndomain && !KeepBoundaryKeys.empty() && ncpu > 1)
    {
      /* Same cumulative rule as below (segment i ends at the first leaf where the running sum reaches (i+1)/ncpu),
         but an end is moved to the nearest place where the standing layout changes owner, if that lies within
         DOMAIN_KEEP_BOUNDARIES mean segments of the rule's end. Otherwise every cost change shifts the phase of
         all later boundaries, and the census below finds most segments straddling two holders. */
      std::vector<double> cum(ndomain + 1, 0.0);
      for(i = 0; i < ndomain; i++) {cum[i + 1] = cum[i] + fac_work * domainWork[i] + fac_load * domainCount[i] + fac_workgas * domainWorkGas[i] + DOMAIN_SPLIT_MB_TERM(i);}
      const double tol = DOMAIN_KEEP_BOUNDARIES * workavg;
      int n_snapped = 0;
      for(i = 0, start = 0; i < ncpu; i++)
        {
          const int emax = (i == ncpu - 1) ? ndomain - 1 : ndomain - (ncpu - i); /* leave a leaf for each later segment */
          const double target = (i + 1) * workavg;
          if(i == ncpu - 1) {end = ndomain - 1;}
          else
            {
              end = start;
              while(end < emax && cum[end + 1] < target) {end++;}
              int best = -1; double best_d = tol;
              for(int e = end; e >= start && target - cum[e + 1] <= tol; e--) {if(KeepBoundaryCand[e + 1]) {double d = fabs(cum[e + 1] - target); if(d <= best_d) {best = e; best_d = d;} break;}}
              for(int e = end + 1; e <= emax && cum[e + 1] - target <= tol; e++) {if(KeepBoundaryCand[e + 1]) {double d = fabs(cum[e + 1] - target); if(d < best_d) {best = e; best_d = d;} break;}}
              if(best >= 0) {end = best; n_snapped++;}
            }
          DomainStartList[i] = start;
          DomainEndList[i] = end;
          start = end + 1;
        }
      if(ThisTask == 0) {printf("Domain keep-boundaries: %d of %d segment ends on a standing owner change (%d known)\n", n_snapped, ncpu - 1, (int) KeepBoundaryKeys.size()); fflush(stdout);}
      return;
    }
#endif

  work_before = workavg_before = 0;

  start = 0;

  for(i = 0; i < ncpu; i++)
    {
      work = 0;
      end = start;

      work += fac_work * domainWork[end] + fac_load * domainCount[end] + fac_workgas * domainWorkGas[end] + DOMAIN_SPLIT_MB_TERM(end);
      while((work + work_before < workavg + workavg_before) || (i == ncpu - 1 && end < ndomain - 1))
	{
	  if((ndomain - end) > (ncpu - i))
	    {end++;}
	  else
	    {break;}

	  work += fac_work * domainWork[end] + fac_load * domainCount[end] + fac_workgas * domainWorkGas[end] + DOMAIN_SPLIT_MB_TERM(end);
	}

      DomainStartList[i] = start;
      DomainEndList[i] = end;

      work_before += work;
      workavg_before += workavg;
      start = end + 1;
    }
#undef DOMAIN_SPLIT_MB_TERM
}

static struct domain_segments_data
{
  int task, start, end;
#ifdef DOMAIN_KEEP_OWNERS
  int keep_rank, keep_count; /* majority holder of this segment's particles before the exchange, and how many it holds */
#endif
  double work;
  double load;
  double load_activegas;
  double load_gas;         /* gas particle count for memory constraint */
  double normalized_load;
#ifdef DOMAIN_MULTIBIN
  int seg;                 /* index in the split (DomainStartList order), for MB_SegLev */
#endif
#if (DOMAIN_TIMEBINS == 1)
  double bin_GravCost[TIMEBINS];   /* per-timebin gravity cost for this segment */
  double bin_HydroCost[TIMEBINS];  /* per-timebin hydro cost for this segment */
#endif
}
 *domainAssign;


struct queue_data
{
  int first, last;
  int *next;
  int *previous;
  double *value;
}
queues[N_DOMAINDECOMP_QUEUES];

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

#ifdef DOMAIN_MULTIBIN
/*! Multi-level assignment of the nseg = mdom*NTask segments in domainAssign (sets .task). Rows: the MB_K levels (weights
 *  MB_W), work, particle count and gas count (weight 1 each); counts also capped. x and U are in units of the mean
 *  rank share. Greedy: segments by decreasing weighted size, each to the open rank that least raises sum_q w_q U^8
 *  (fewest cap violations first); then swaps out of each level's most loaded rank while F = sum_q w_q max_r U drops.
 *  With DOMAIN_KEEP_OWNERS the same is redone seeding segments on their majority holders, and kept if F stays within
 *  DOMAIN_MULTIBIN_KEEP_SLACK and fewer particles move. Every rank computes the same answer. */
static void domain_mb_assign(int mdom, double max_load_per_task, double max_gasload_per_task)
{
    double t0 = my_second();
    const int nseg = mdom * NTask, K = MB_K, R = K + 3, nt = NTask;
    std::vector<double> x((size_t) nseg * R), w(R, 1.0), tot(R, 0.0), cap(R, 1.0e300);
    for(int n = 0; n < nseg; n++)
    {
        double *xs = &x[(size_t) n * R]; const int sg = domainAssign[n].seg;
        for(int k = 0; k < K; k++) {xs[k] = MB_SegLev[(size_t) sg * K + k];}
        xs[K] = domainAssign[n].work; xs[K+1] = domainAssign[n].load; xs[K+2] = domainAssign[n].load_gas;
        for(int q = 0; q < R; q++) {tot[q] += xs[q];}
    }
    for(int q = 0; q < R; q++) {double f = (tot[q] > 0) ? nt / tot[q] : 0; for(int n = 0; n < nseg; n++) {x[(size_t) n * R + q] *= f;}}
    for(int k = 0; k < K; k++) {w[k] = MB_W[k];}
    cap[K+1] = DMIN(DOMAIN_MULTIBIN_LOADCAP, (tot[K+1] > 0) ? max_load_per_task * nt / tot[K+1] : 1.0e300);
    cap[K+2] = DMIN(DOMAIN_MULTIBIN_LOADCAP, (tot[K+2] > 0) ? max_gasload_per_task * nt / tot[K+2] : 1.0e300);
    auto p8 = [](double u) -> double {double u2 = u * u, u4 = u2 * u2; return u4 * u4;};
    std::vector<int> order(nseg); std::vector<double> comp(nseg, 0.0);
    for(int n = 0; n < nseg; n++) {order[n] = n; for(int q = 0; q < R; q++) {comp[n] += w[q] * x[(size_t) n * R + q];}}
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {return comp[a] > comp[b];});

    /* fill: place the unplaced segments greedily onto U/cnt */
    auto fill = [&](std::vector<int> &task, std::vector<double> &U, std::vector<int> &cnt) {
        for(int s : order)
        {
            if(task[s] >= 0) {continue;}
            const double *xs = &x[(size_t) s * R]; int bt = -1; double bv = 0, bd = 0;
            for(int r = 0; r < nt; r++)
            {
                if(cnt[r] >= mdom) {continue;}
                double v = 0, d = 0;
                for(int q = K + 1; q < R; q++) {v += DMAX(0.0, U[(size_t) q * nt + r] + xs[q] - cap[q]);}
                for(int q = 0; q < R; q++) {if(xs[q] > 0) {double u = U[(size_t) q * nt + r]; d += w[q] * (p8(u + xs[q]) - p8(u));}}
                if(bt < 0 || v < bv || (v == bv && d < bd)) {bt = r; bv = v; bd = d;}
            }
            task[s] = bt; cnt[bt]++; for(int q = 0; q < R; q++) {U[(size_t) q * nt + bt] += xs[q];}
        }
    };
    auto rowmax = [&](const std::vector<double> &U, int q, int *arg) -> double {
        double m = -1; *arg = 0; for(int r = 0; r < nt; r++) {if(U[(size_t) q * nt + r] > m) {m = U[(size_t) q * nt + r]; *arg = r;}} return m;};
    /* swap refinement on F; returns F */
    auto refine = [&](std::vector<int> &task, std::vector<double> &U, unsigned long long seed) -> double {
        std::vector<int> segs((size_t) nt * mdom), fillc(nt, 0);
        for(int s = 0; s < nseg; s++) {segs[(size_t) task[s] * mdom + fillc[task[s]]++] = s;}
        std::vector<double> M(R); std::vector<int> A(R); double F = 0;
        for(int q = 0; q < R; q++) {M[q] = rowmax(U, q, &A[q]); F += w[q] * M[q];}
        long iters = (long) DMIN(20.0 * nseg, 200000.0);
        auto rnd = [&](unsigned long long m) -> unsigned long long {seed = seed * 6364136223846793005ULL + 1442695040888963407ULL; return (seed >> 33) % m;};
        for(long it = 0; it < iters; it++)
        {
            int q0 = (int) rnd(R); if(w[q0] <= 0) {continue;}
            int t1 = A[q0], i1 = (int) rnd(mdom), s1 = segs[(size_t) t1 * mdom + i1], s2 = (int) rnd(nseg), t2 = task[s2];
            if(t1 == t2) {continue;}
            const double *x1 = &x[(size_t) s1 * R], *x2 = &x[(size_t) s2 * R];
            int ok = 1;
            for(int q = K + 1; q < R; q++)
            {
                if(x1[q] > x2[q] && U[(size_t) q * nt + t2] + x1[q] - x2[q] > cap[q]) {ok = 0;}
                if(x2[q] > x1[q] && U[(size_t) q * nt + t1] + x2[q] - x1[q] > cap[q]) {ok = 0;}
            }
            if(!ok) {continue;}
            double nF = 0;
            for(int q = 0; q < R && nF < F; q++)
            {
                if(w[q] <= 0) {continue;}
                double a1 = U[(size_t) q * nt + t1] + x2[q] - x1[q], a2 = U[(size_t) q * nt + t2] + x1[q] - x2[q], m;
                if(A[q] != t1 && A[q] != t2) {m = DMAX(M[q], DMAX(a1, a2));}
                else {m = DMAX(a1, a2); for(int r = 0; r < nt; r++) {if(r != t1 && r != t2 && U[(size_t) q * nt + r] > m) {m = U[(size_t) q * nt + r];}}}
                nF += w[q] * m;
            }
            if(nF < F * (1 - 1.0e-12))
            {
                for(int q = 0; q < R; q++) {U[(size_t) q * nt + t1] += x2[q] - x1[q]; U[(size_t) q * nt + t2] += x1[q] - x2[q];}
                task[s1] = t2; task[s2] = t1; segs[(size_t) t1 * mdom + i1] = s2;
                for(int j = 0; j < mdom; j++) {if(segs[(size_t) t2 * mdom + j] == s2) {segs[(size_t) t2 * mdom + j] = s1; break;}}
                F = 0; for(int q = 0; q < R; q++) {M[q] = rowmax(U, q, &A[q]); F += w[q] * M[q];}
            }
        }
        return F;
    };

#ifdef DOMAIN_KEEP_OWNERS
    /* F is blind to rank labels: rename the groups so each lands on the rank already holding most of it (greedy
       matching on the majority-holder counts), which leaves the balance unchanged and cuts the exchange */
    auto relabel = [&](std::vector<int> &task, std::vector<double> &U) {
        std::vector<std::pair<long long, double>> pr; pr.reserve(nseg);
        for(int s = 0; s < nseg; s++) {if(domainAssign[s].keep_rank >= 0 && domainAssign[s].keep_count > 0) {pr.push_back({(long long) task[s] * nt + domainAssign[s].keep_rank, (double) domainAssign[s].keep_count});}}
        std::sort(pr.begin(), pr.end(), [](const std::pair<long long, double> &a, const std::pair<long long, double> &b) {return a.first < b.first;});
        std::vector<std::pair<long long, double>> agg;
        for(auto &e : pr) {if(!agg.empty() && agg.back().first == e.first) {agg.back().second += e.second;} else {agg.push_back(e);}}
        std::stable_sort(agg.begin(), agg.end(), [](const std::pair<long long, double> &a, const std::pair<long long, double> &b) {return a.second > b.second;});
        std::vector<int> to(nt, -1), used(nt, 0);
        for(auto &e : agg) {int g = (int) (e.first / nt), r = (int) (e.first % nt); if(to[g] < 0 && !used[r]) {to[g] = r; used[r] = 1;}}
        for(int g = 0, r = 0; g < nt; g++) {if(to[g] < 0) {while(used[r]) {r++;} to[g] = r; used[r] = 1;}}
        std::vector<double> V(U.size());
        for(int q = 0; q < R; q++) {for(int g = 0; g < nt; g++) {V[(size_t) q * nt + to[g]] = U[(size_t) q * nt + g];}}
        U.swap(V); for(int s = 0; s < nseg; s++) {task[s] = to[task[s]];}
    };
#endif
    std::vector<int> task(nseg, -1), cnt(nt, 0); std::vector<double> U((size_t) R * nt, 0.0);
    fill(task, U, cnt);
    double F = refine(task, U, 12345ULL);
#ifdef DOMAIN_KEEP_OWNERS
    relabel(task, U);
#endif
    std::vector<double> Mf(R); for(int q = 0; q < R; q++) {int a; Mf[q] = rowmax(U, q, &a);}
    int kept = 0; double mv_fresh = 0, mv_keep = 0, F_keep = 0;
#ifdef DOMAIN_KEEP_OWNERS
    {
        auto moved = [&](int s, int t) -> double {return domainAssign[s].load - ((t == domainAssign[s].keep_rank) ? domainAssign[s].keep_count : 0);};
        for(int s = 0; s < nseg; s++) {mv_fresh += moved(s, task[s]);}
        /* one holding per Peano run of equal majority holders (see the plain keep-owners pass) */
        std::vector<int> bys(nseg), runkeep(nseg, 1), ord(nseg);
        for(int s = 0; s < nseg; s++) {bys[s] = ord[s] = s;}
        std::sort(bys.begin(), bys.end(), [&](int a, int b) {return domainAssign[a].start < domainAssign[b].start;});
        for(int i = 0; i < nseg;)
        {
            int j = i + 1, best = bys[i];
            while(j < nseg && domainAssign[bys[i]].keep_rank >= 0 && domainAssign[bys[j]].keep_rank == domainAssign[bys[i]].keep_rank)
                {if(domainAssign[bys[j]].keep_count > domainAssign[best].keep_count) {best = bys[j];} j++;}
            for(int q = i; q < j; q++) {if(bys[q] != best) {runkeep[bys[q]] = 0;}}
            i = j;
        }
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {return domainAssign[a].keep_count > domainAssign[b].keep_count;});
        std::vector<int> tk(nseg, -1), ck(nt, 0); std::vector<double> Uk((size_t) R * nt, 0.0);
        for(int s : ord)
        {
            int t = domainAssign[s].keep_rank;
            if(!runkeep[s] || domainAssign[s].keep_count <= 0 || t < 0 || ck[t] >= mdom) {continue;}
            int ok = 1; for(int q = 0; q < R && ok; q++) {if(Uk[(size_t) q * nt + t] + x[(size_t) s * R + q] > Mf[q]) {ok = 0;}}
            if(!ok) {continue;}
            tk[s] = t; ck[t]++; for(int q = 0; q < R; q++) {Uk[(size_t) q * nt + t] += x[(size_t) s * R + q];}
        }
        fill(tk, Uk, ck);
        F_keep = refine(tk, Uk, 54321ULL); relabel(tk, Uk);
        for(int s = 0; s < nseg; s++) {mv_keep += moved(s, tk[s]);}
        int capok = 1; for(int q = K + 1; q < R; q++) {for(int r = 0; r < nt; r++) {if(Uk[(size_t) q * nt + r] > DMAX(cap[q], Mf[q]) * (1 + 1.0e-12)) {capok = 0;}}}
        if(capok && F_keep <= F * (1 + DOMAIN_MULTIBIN_KEEP_SLACK) && mv_keep < mv_fresh) {task = tk; U = Uk; kept = 1;}
        if(!capok) {kept = -1;}
    }
#endif
    for(int s = 0; s < nseg; s++) {domainAssign[s].task = task[s];}
    if(ThisTask == 0)
    {
        printf("Domain multibin: b_d=%d b_s=%d %s F fresh %.4f keep %.4f moved fresh %.4f keep %.4f %.3f s | level:max/mean(w)",
               All.HighestActiveTimeBin, MB_BinS, kept > 0 ? "kept" : (kept < 0 ? "fresh(cap)" : "fresh"), F, F_keep, mv_fresh / (tot[K+1] + 1e-30), mv_keep / (tot[K+1] + 1e-30), timediff(t0, my_second()));
        for(int q = 0; q < R; q++) {int a; double m = rowmax(U, q, &a); if(q < K) {printf(" %d:%.2f(%.3f)", MB_Level[q], m, w[q]);} else {printf(" %s:%.2f", q == K ? "work" : (q == K + 1 ? "load" : "gas"), m);}}
        printf("\n"); fflush(stdout);
    }
}
#endif

void domain_assign_load_or_work_balanced(int mode, int multipledomains)
{
  double target_work_balance, target_load_balance, target_load_activegas_balance, target_load_gas_balance;
  double value, target_max_balance, best_balance;
  double tot_work, tot_load, tot_loadactivegas, tot_loadgas;


  int best_queue, target, next, prev;
  int i, n, q, ta;

  /* memory limits: reject assignments that would push a rank above this fraction of max capacity */
  double memory_safety_frac = 0.9;
  double max_load_per_task = memory_safety_frac * maxLoad;
  double max_gasload_per_task = memory_safety_frac * maxLoadgas;

  domainAssign = (struct domain_segments_data *) mymalloc("domainAssign",
							  multipledomains * NTask *
							  sizeof(struct domain_segments_data));

  tasklist = (struct tasklist_data *) mymalloc("tasklist", NTask * sizeof(struct tasklist_data));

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
    }

  tot_work = 0;
  tot_load = 0;
  tot_loadactivegas = 0;
  tot_loadgas = 0;

#if (DOMAIN_TIMEBINS == 1)
  /* Per-timebin cost totals for normalization during imbalance evaluation */
  double tot_binGravCost[TIMEBINS], tot_binHydroCost[TIMEBINS];
  for(int k = 0; k < NumTimeBinsToBeBalanced; k++) {tot_binGravCost[k] = 0; tot_binHydroCost[k] = 0;}
#endif

  for(n = 0; n < multipledomains * NTask; n++)
    {
      domainAssign[n].start = DomainStartList[n];
      domainAssign[n].end = DomainEndList[n];
#ifdef DOMAIN_MULTIBIN
      domainAssign[n].seg = n;
#endif
#ifdef DOMAIN_KEEP_OWNERS
      domainAssign[n].keep_rank = KeepOwnerRank[n]; domainAssign[n].keep_count = KeepOwnerCount[n];
#endif
      domainAssign[n].work = 0;
      domainAssign[n].load = 0;
      domainAssign[n].load_activegas = 0;
      domainAssign[n].load_gas = 0;
#if (DOMAIN_TIMEBINS == 1)
      for(int k = 0; k < NumTimeBinsToBeBalanced; k++) {domainAssign[n].bin_GravCost[k] = 0; domainAssign[n].bin_HydroCost[k] = 0;}
#endif

      for(i = DomainStartList[n]; i <= DomainEndList[n]; i++)
	{
	  domainAssign[n].work += domainWork[i];
	  domainAssign[n].load += domainCount[i];
	  domainAssign[n].load_activegas += domainWorkGas[i];
	  domainAssign[n].load_gas += domainCountGas[i];
#if (DOMAIN_TIMEBINS == 1)
	  for(int k = 0; k < NumTimeBinsToBeBalanced; k++) {
	      domainAssign[n].bin_GravCost[k] += domainBinGravCost[k * NTopleaves + i];
	      domainAssign[n].bin_HydroCost[k] += domainBinHydroCost[k * NTopleaves + i];
	  }
#endif
	}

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

  /* initialize queues (4 queues: work, load, active gas, gas memory) */
  for(q = 0; q < N_DOMAINDECOMP_QUEUES; q++)
    {
      queues[q].next = (int *) mymalloc("queues[q].next", NTask * sizeof(int));
      queues[q].previous = (int *) mymalloc("queues[q].previous", NTask * sizeof(int));
      queues[q].value = (double *) mymalloc("queues[q].value", NTask * sizeof(double));

      for(ta = 0; ta < NTask; ta++)
	{
	  queues[q].next[ta] = ta + 1;
	  queues[q].previous[ta] = ta - 1;
	  queues[q].value[ta] = 0;
	}
      queues[q].previous[0] = -1;
      queues[q].next[NTask - 1] = -1;
      queues[q].first = 0;
      queues[q].last = NTask - 1;
    }

#ifdef DOMAIN_MULTIBIN
  if(mode == 1 && MB_Active) {domain_mb_assign(multipledomains, max_load_per_task, max_gasload_per_task); goto domain_assign_done;}
#endif
  for(n = 0; n < multipledomains * NTask; n++)
    {
      /* need to decide, which of the tasks that has the lowest load in one of the queues is best */
      for(q = 0, best_balance = 1.0e30, best_queue = 0; q < N_DOMAINDECOMP_QUEUES; q++)
	{
	  target = queues[q].first;

	  while(tasklist[target].count == multipledomains) {target = queues[q].next[target];}

	  /* check memory hard constraint: skip targets that would exceed memory limits */
	  if(mode == 1) {
	      double candidate_load = tasklist[target].load + domainAssign[n].load;
	      double candidate_gasload = tasklist[target].load_gas + domainAssign[n].load_gas;
	      if(candidate_load > max_load_per_task || candidate_gasload > max_gasload_per_task) {
	          /* try next targets in this queue until we find one that fits */
	          int orig_target = target;
	          target = queues[q].next[target];
	          while(target >= 0) {
	              if(tasklist[target].count < multipledomains) {
	                  candidate_load = tasklist[target].load + domainAssign[n].load;
	                  candidate_gasload = tasklist[target].load_gas + domainAssign[n].load_gas;
	                  if(candidate_load <= max_load_per_task && candidate_gasload <= max_gasload_per_task) break;
	              }
	              target = queues[q].next[target];
	          }
	          if(target < 0) target = orig_target; /* fallback: accept overload rather than crash */
	      }
	  }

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
      target = queues[best_queue].first;

      while(tasklist[target].count == multipledomains) {target = queues[best_queue].next[target];}

      /* re-check memory constraint for the selected target */
      if(mode == 1) {
          double candidate_load = tasklist[target].load + domainAssign[n].load;
          double candidate_gasload = tasklist[target].load_gas + domainAssign[n].load_gas;
          if(candidate_load > max_load_per_task || candidate_gasload > max_gasload_per_task) {
              int next_t = queues[best_queue].next[target];
              while(next_t >= 0) {
                  if(tasklist[next_t].count < multipledomains &&
                     tasklist[next_t].load + domainAssign[n].load <= max_load_per_task &&
                     tasklist[next_t].load_gas + domainAssign[n].load_gas <= max_gasload_per_task) {
                      target = next_t; break;
                  }
                  next_t = queues[best_queue].next[next_t];
              }
          }
      }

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
      tasklist[target].count++;

      /* now we need to remove the element 'target' from the queues and reinsert it */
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

	  /* now remove the element target */
	  prev = queues[q].previous[target];
	  next = queues[q].next[target];

	  if(prev >= 0)		/* previous exists */
	    {queues[q].next[prev] = next;}
	  else
	    {queues[q].first = next;}	/* we remove the head of the queue */


	  if(next >= 0)		/* next exists */
	    {queues[q].previous[next] = prev;}
	  else
	    {queues[q].last = prev;}	/* we remove the end of the queue */

	  /* now we insert the element again, in an ordered fashion, starting from the end of the queue */
	  if(queues[q].last >= 0)
	    {
	      ta = queues[q].last;

	      while(value < queues[q].value[ta])
		{
		  ta = queues[q].previous[ta];
		  if(ta < 0) {break;}
		}

	      if(ta < 0)	/* we insert the element as the first element */
		{
		  queues[q].next[target] = queues[q].first;
		  queues[q].previous[queues[q].first] = target;
		  queues[q].first = target;
		}
	      else
		{
		  /* insert behind ta */
		  queues[q].next[target] = queues[q].next[ta];
		  if(queues[q].next[ta] >= 0)
		    {queues[q].previous[queues[q].next[ta]] = target;}
		  else
		    {queues[q].last = target;}	/* we insert a new last element */
		  queues[q].previous[target] = ta;
		  queues[q].next[ta] = target;
		}
	    }
	  else
	    {
	      /* queue was empty */
	      queues[q].previous[target] = queues[q].next[target] = -1;
	      queues[q].first = queues[q].last = target;
	    }

	  queues[q].value[target] = value;
	}
    }

  /* Iterative refinement (GADGET-4 approach): try random swaps of domain segments
     between tasks and keep swaps that reduce the maximum imbalance across all metrics.
     This improves the greedy solution, especially for inhomogeneous particle distributions. */
  if(mode == 1 && multipledomains * NTask > 1)
  {
      int nswaps_accepted = 0;
      int n_segments = multipledomains * NTask;
      /* 200 attempts per segment, bounded in total. The O(NTask) evaluation runs only for attempts that could be
         accepted (below), so the cost is O(attempts) plus O(NTask) per attempt touching the max rank. Bounding
         attempts x NTask instead starves the search at large NTask: attempts touching the max rank fall as 1/NTask^2. */
      int max_iterations = (n_segments > DOMAIN_SWAP_REFINEMENT_MAX_ATTEMPTS / 200) ? DOMAIN_SWAP_REFINEMENT_MAX_ATTEMPTS : 200 * n_segments;
      unsigned int seed = 42 + NTask; /* deterministic seed for reproducibility */
      /* uniform segment index: one LCG step gives 16 bits, which reach only 65536 segments, so larger counts take a
         second step for 32 bits; at or below 65536 the draw sequence is unchanged */
      auto draw_segment = [&]() -> int {
          seed = seed * 1103515245 + 12345; unsigned int r = seed >> 16;
          if(n_segments > 65536) {seed = seed * 1103515245 + 12345; r = (r << 16) | (seed >> 16);}
          return (int) (r % (unsigned int) n_segments);
      };

      /* max over ranks and metrics; *argmax gets a rank holding it (-1 if every value is 0) */
      auto compute_max_imbalance = [&](int *argmax) -> double {
          double result = 0;
          *argmax = -1;
          for(int t = 0; t < NTask; t++) {
              double v = tasklist[t].work / (tot_work + 1.0e-30);
              double fl = tasklist[t].load / (tot_load + 1.0e-30);
              double fg = tasklist[t].load_activegas / (tot_loadactivegas + 1.0e-30);
              double fgl = tasklist[t].load_gas / (tot_loadgas + 1.0e-30);
              if(fl > v) v = fl;
              if(fg > v) v = fg;
              if(fgl > v) v = fgl;
#if (DOMAIN_TIMEBINS == 1)
              for(int k = 0; k < NumTimeBinsToBeBalanced; k++) {
                  double bg = tasklist[t].bin_GravCost[k] / (tot_binGravCost[k] + 1.0e-30);
                  double bh = tasklist[t].bin_HydroCost[k] / (tot_binHydroCost[k] + 1.0e-30);
                  if(bg > v) v = bg;
                  if(bh > v) v = bh;
              }
#endif
              if(v > result) {result = v; *argmax = t;}
          }
          return result;
      };

      /* Only a swap that moves a segment of max_task can lower the max. max_task_value is its exact current value: the
         trial and revert run for every attempt (so tasklist rounds as without the skip), and it is re-measured after
         each evaluated rejection, since add-then-subtract is not exact. While max_task_value >= current_imbalance, any
         other swap would be rejected, so its evaluation is skipped and the same swaps are chosen bit for bit. */
      int max_task;
      double current_imbalance = compute_max_imbalance(&max_task);
      double max_task_value = current_imbalance;

      for(int iter = 0; iter < max_iterations; iter++)
      {
          /* pick two random segments assigned to different tasks */
          int s1 = draw_segment(), s2 = draw_segment();
          if(s1 == s2) continue;
          int t1 = domainAssign[s1].task, t2 = domainAssign[s2].task;
          if(t1 == t2) continue;

          /* trial swap: move s1 to t2 and s2 to t1 */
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

          int evaluated = (t1 == max_task || t2 == max_task || max_task_value < current_imbalance), new_max_task = max_task;
          double new_imbalance = evaluated ? compute_max_imbalance(&new_max_task) : current_imbalance;

          if(new_imbalance < current_imbalance) {
              /* accept swap */
              domainAssign[s1].task = t2;
              domainAssign[s2].task = t1;
              current_imbalance = max_task_value = new_imbalance;
              max_task = new_max_task;
              nswaps_accepted++;
          } else {
              /* revert */
              tasklist[t1].work -= domainAssign[s2].work - domainAssign[s1].work;
              tasklist[t1].load -= domainAssign[s2].load - domainAssign[s1].load;
              tasklist[t1].load_activegas -= domainAssign[s2].load_activegas - domainAssign[s1].load_activegas;
              tasklist[t1].load_gas -= domainAssign[s2].load_gas - domainAssign[s1].load_gas;
              tasklist[t2].work -= domainAssign[s1].work - domainAssign[s2].work;
              tasklist[t2].load -= domainAssign[s1].load - domainAssign[s2].load;
              tasklist[t2].load_activegas -= domainAssign[s1].load_activegas - domainAssign[s2].load_activegas;
              tasklist[t2].load_gas -= domainAssign[s1].load_gas - domainAssign[s2].load_gas;
#if (DOMAIN_TIMEBINS == 1)
              for(int k = 0; k < NumTimeBinsToBeBalanced; k++) {
                  tasklist[t1].bin_GravCost[k] -= domainAssign[s2].bin_GravCost[k] - domainAssign[s1].bin_GravCost[k];
                  tasklist[t1].bin_HydroCost[k] -= domainAssign[s2].bin_HydroCost[k] - domainAssign[s1].bin_HydroCost[k];
                  tasklist[t2].bin_GravCost[k] -= domainAssign[s1].bin_GravCost[k] - domainAssign[s2].bin_GravCost[k];
                  tasklist[t2].bin_HydroCost[k] -= domainAssign[s1].bin_HydroCost[k] - domainAssign[s2].bin_HydroCost[k];
              }
#endif
              if(evaluated) {max_task_value = compute_max_imbalance(&max_task);}
          }
      }
      if(ThisTask == 0 && nswaps_accepted > 0) {
          PRINT_STATUS(" ..domain iterative refinement: %d swaps accepted out of %d attempts", nswaps_accepted, max_iterations);
      }
  }

#ifdef DOMAIN_KEEP_OWNERS
  /* Owner-preserving alternative. The fresh deal above has no memory of where particles sit, so nearly every
     particle changes rank at every decomposition, and across nodes that exchange dominates the decomposition.
     Rebuild the assignment from each segment's current majority holder, fill the rest greedily, swap-refine, and
     keep it only if its max imbalance is no worse than the fresh deal's and it moves fewer particles. Every rank
     computes the same answer from the same reduced inputs. */
  if(mode == 1 && multipledomains * NTask > 1)
  {
      double t_keep = my_second();
      const int nseg = multipledomains * NTask;
      const double tot[4] = {tot_work + 1.0e-30, tot_load + 1.0e-30, tot_loadactivegas + 1.0e-30, tot_loadgas + 1.0e-30};
      auto seg_q = [&](int s, int q) -> double {return q == 0 ? domainAssign[s].work : (q == 1 ? domainAssign[s].load : (q == 2 ? domainAssign[s].load_activegas : domainAssign[s].load_gas));};
      auto moved = [&](int s, int t) -> double {return domainAssign[s].load - ((t == domainAssign[s].keep_rank) ? domainAssign[s].keep_count : 0);};
      std::vector<double> held((size_t) NTask * 4, 0.0), vt(NTask, 0.0);
      std::vector<int> cnt(NTask, 0), fresh_task(nseg), task(nseg, -1);
      auto value_of = [&](const double *h) -> double {double v = 0; for(int q = 0; q < 4; q++) {v = DMAX(v, h[q] / tot[q]);} return v;};
      auto value_with = [&](int t, int s_add, int s_rem) -> double {
          double h[4]; for(int q = 0; q < 4; q++) {h[q] = held[(size_t) t * 4 + q] + (s_add >= 0 ? seg_q(s_add, q) : 0) - (s_rem >= 0 ? seg_q(s_rem, q) : 0);}
          return value_of(h);};
      auto place = [&](int s, int t, double sign) {for(int q = 0; q < 4; q++) {held[(size_t) t * 4 + q] += sign * seg_q(s, q);} cnt[t] += (sign > 0) ? 1 : -1; vt[t] = value_of(&held[(size_t) t * 4]);};
      double m_fresh = 0, moved_fresh = 0;
      for(n = 0; n < nseg; n++) {fresh_task[n] = domainAssign[n].task; place(n, fresh_task[n], 1); moved_fresh += moved(n, fresh_task[n]);}
      for(ta = 0; ta < NTask; ta++) {m_fresh = DMAX(m_fresh, vt[ta]);}
      std::fill(held.begin(), held.end(), 0.0); std::fill(vt.begin(), vt.end(), 0.0); std::fill(cnt.begin(), cnt.end(), 0);
      /* 1. majority holders first, largest holdings first, while the holder has a free slot and stays under the fresh max */
      std::vector<int> order(nseg);
      for(n = 0; n < nseg; n++) {order[n] = n;}
      std::sort(order.begin(), order.end(), [&](int a, int b) {return (domainAssign[a].keep_count > domainAssign[b].keep_count) || (domainAssign[a].keep_count == domainAssign[b].keep_count && domainAssign[a].start < domainAssign[b].start);});
      /* Segments next to each other in Peano order with the same majority holder are usually one region that
         was split; keeping all of them would concentrate that region on one rank, and the cost model's errors
         are correlated within a region. Only the largest holding of each such run is kept in place. */
      std::vector<int> by_start(nseg), run_keep(nseg, 1);
      for(n = 0; n < nseg; n++) {by_start[n] = n;}
      std::sort(by_start.begin(), by_start.end(), [&](int a, int b) {return domainAssign[a].start < domainAssign[b].start;});
      for(int i = 0; i < nseg;)
      {
          int j = i + 1, best = by_start[i];
          while(j < nseg && domainAssign[by_start[j]].keep_rank == domainAssign[by_start[i]].keep_rank && domainAssign[by_start[i]].keep_rank >= 0)
          {
              if(domainAssign[by_start[j]].keep_count > domainAssign[best].keep_count) {best = by_start[j];}
              j++;
          }
          for(int k = i; k < j; k++) {if(by_start[k] != best) {run_keep[by_start[k]] = 0;}}
          i = j;
      }
      int n_kept = 0;
      for(int s : order)
      {
          int t = domainAssign[s].keep_rank;
          if(!run_keep[s] || domainAssign[s].keep_count <= 0 || t < 0 || cnt[t] >= multipledomains) {continue;}
          if(value_with(t, s, -1) > m_fresh) {continue;}
          task[s] = t; place(s, t, 1); n_kept++;
      }
      /* 2. the rest, heaviest first (domainAssign is in normalized-load order), each to the open rank it raises least */
      for(n = 0; n < nseg; n++)
      {
          if(task[n] >= 0) {continue;}
          int best = -1; double best_v = 0;
          for(ta = 0; ta < NTask; ta++) {if(cnt[ta] < multipledomains) {double v = value_with(ta, n, -1); if(best < 0 || v < best_v) {best = ta; best_v = v;}}}
          task[n] = best; place(n, best, 1);
      }
      /* 3. swap refinement: trade a segment of the most-loaded rank for one elsewhere while both end below the max */
      std::vector<std::vector<int>> segs_of(NTask);
      for(n = 0; n < nseg; n++) {segs_of[task[n]].push_back(n);}
      int t_max = 0; for(ta = 1; ta < NTask; ta++) {if(vt[ta] > vt[t_max]) {t_max = ta;}}
      unsigned int seed = 4242 + NTask; int n_swaps = 0;
      auto rnd = [&](unsigned int m) -> unsigned int {seed = seed * 1103515245 + 12345; unsigned int r = seed >> 16; seed = seed * 1103515245 + 12345; r = (r << 16) | (seed >> 16); return r % m;};
      long max_attempts = DMIN(200.0 * nseg, (double) DOMAIN_SWAP_REFINEMENT_MAX_ATTEMPTS);
      for(long it = 0; it < max_attempts && vt[t_max] > m_fresh * (1 + DOMAIN_KEEP_OWNERS_SLACK); it++)
      {
          std::vector<int> &mine = segs_of[t_max];
          int i1 = rnd(mine.size()), s1 = mine[i1], s2 = rnd(nseg), t2 = task[s2];
          if(t2 == t_max) {continue;}
          double v1 = value_with(t_max, s2, s1), v2 = value_with(t2, s1, s2);
          if(v1 >= vt[t_max] || v2 >= vt[t_max]) {continue;}
          place(s1, t_max, -1); place(s2, t2, -1); place(s1, t2, 1); place(s2, t_max, 1);
          task[s1] = t2; task[s2] = t_max; mine[i1] = s2;
          std::vector<int> &other = segs_of[t2]; for(size_t k = 0; k < other.size(); k++) {if(other[k] == s2) {other[k] = s1; break;}}
          n_swaps++; t_max = 0; for(ta = 1; ta < NTask; ta++) {if(vt[ta] > vt[t_max]) {t_max = ta;}}
      }
      double moved_kept = 0; for(n = 0; n < nseg; n++) {moved_kept += moved(n, task[n]);}
      int ok = (vt[t_max] <= m_fresh * (1 + DOMAIN_KEEP_OWNERS_SLACK) * (1 + 1.0e-12)) && (moved_kept < moved_fresh);
      for(ta = 0; ta < NTask; ta++) {if(cnt[ta] != multipledomains) {ok = 0;}}
      if(ok) {for(n = 0; n < nseg; n++) {domainAssign[n].task = task[n];}}
      if(ThisTask == 0)
      {
          printf("Domain keep-owners: %s  moved %.4f (fresh %.4f) of %.0f  max imbalance %.5f (fresh %.5f)  kept %d of %d segments, %d swaps, %.3f s\n",
                 ok ? "installed" : "fresh stands", moved_kept / (tot_load + 1.0e-30), moved_fresh / (tot_load + 1.0e-30), tot_load,
                 vt[t_max] * NTask, m_fresh * NTask, n_kept, nseg, n_swaps, timediff(t_keep, my_second()));
          fflush(stdout);
      }
  }
#endif

#ifdef DOMAIN_MULTIBIN
domain_assign_done:
#endif
  qsort(domainAssign, multipledomains * NTask, sizeof(struct domain_segments_data), domain_sort_task);

  for(n = 0; n < multipledomains * NTask; n++)
    {
      DomainStartList[n] = domainAssign[n].start;
      DomainEndList[n] = domainAssign[n].end;

      for(i = DomainStartList[n]; i <= DomainEndList[n]; i++) {DomainTask[i] = domainAssign[n].task;}
    }

  /* free the queues */
  for(q = N_DOMAINDECOMP_QUEUES-1; q >= 0; q--)
    {
      myfree(queues[q].value);
      myfree(queues[q].previous);
      myfree(queues[q].next);
    }

  myfree(tasklist);

  myfree(domainAssign);
}


void domain_findSplit_load_balanced(int ncpu, int ndomain)
{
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
}







/*! This function determines how many particles that are currently stored
 *  on the local CPU have to be moved off according to the domain
 *  decomposition.
 */
int domain_countToGo(size_t nlimit)
{
    int n, no, ret, retsum; size_t package;

    for(n = 0; n < NTask; n++)
    {
        toGo[n] = 0;
        toGoGas[n] = 0;
    }

    package = (sizeof(struct particle_data) + sizeof(struct gas_cell_data) + sizeof(peanokey));
    if(package >= nlimit) {endrun(212);}

    for(n = 0; n < NumPart && package < nlimit; n++)
    {
#ifdef SUBFIND
        if(GrNr >= 0 && P[n].GrNr != GrNr) {continue;}
#endif
        if(P[n].Type & 32)
        {
            no = domain_toptree_leaf(Key[n], topNodes);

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

    MPI_Alltoall(toGo, 1, MPI_INT, toGet, 1, MPI_INT, MPI_COMM_WORLD);
    MPI_Alltoall(toGoGas, 1, MPI_INT, toGetGas, 1, MPI_INT, MPI_COMM_WORLD);

    if(package >= nlimit) {ret = 1;} else {ret = 0;}
    MPI_Allreduce(&ret, &retsum, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

    if(retsum)
    {
        /* in this case, we are not guaranteed that the temporary state after the partial exchange will actually observe the particle limits on all
         processors... we need to test this explicitly and rework the exchange such that this is guaranteed. This is actually a rather non-trivial constraint. */
        
        MPI_Allgather(&NumPart, 1, MPI_INT, list_NumPart, 1, MPI_INT, MPI_COMM_WORLD);
        MPI_Allgather(&N_gas, 1, MPI_INT, list_N_gas, 1, MPI_INT, MPI_COMM_WORLD);
        int flag, flagsum, ntoomany, ta, i, target;
        int count_togo, count_toget, count_togo_gas, count_toget_gas;
        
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
                    ntoomany = list_N_gas[ta] + count_toget_gas - count_togo_gas - All.MaxPartGas;
                    ifntoomany = (ntoomany > 0);
                    if(ifntoomany)
                    {
                        if(ntoomany > 0 && ThisTask==0)
                        {
                            if(flagsum < 25) {PRINT_STATUS(" ..domain exchange must be modified - cannot receive %d gas elements on task=%d (iter=%d)", ntoomany, ta, flagsum+1);}
                            else {
                                printf(" ..domain exchange must be modified - cannot receive %d gas elements on task=%d (iter=%d)\n", ntoomany, ta, flagsum+1);
                                printf(" ..list_N_gas[ta=%d]=%d  count_toget_gas=%d count_togo_gas=%d MaxPartGas=%d NTask=%d flagsum=%d\n", ta, list_N_gas[ta], count_toget_gas, count_togo_gas,All.MaxPartGas,NTask,flagsum); fflush(stdout);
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
                    
                    ntoomany = list_NumPart[ta] + count_toget - count_togo - All.MaxPart;
                    ifntoomany = (ntoomany > 0);
                    if(ifntoomany) {
                        if(ntoomany > 0 && ThisTask==0) {
                            if(flagsum < 25) {PRINT_STATUS(" ..domain exchange must be modified - cannot receive %d elements on task=%d (iter=%d)", ntoomany, ta, flagsum+1);}
                            else {
                                printf(" ..domain exchange must be modified - cannot receive %d elements on task=%d (iter=%d)\n", ntoomany, ta, flagsum+1);
                                printf(" ..list_NumPart[ta=%d]=%d count_toget=%d count_togo=%d MaxPart=%d NTask=%d flagsum=%d \n", ta, list_NumPart[ta], count_toget, count_togo, All.MaxPart, NTask, flagsum); fflush(stdout);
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
                
                if(flagsum > 100) {if(ThisTask==0) {printf("Failed to converge in domain.c, flagsum=%d",flagsum); fflush(stdout); endrun(1013);}}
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
        
        return 1;
    }
    else
        {return 0;}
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
  return 0;
}


int domain_check_for_local_refine(int i, double countlimit, double costlimit)
{
  int j, p, sub, flag = 0;
  
  if(topNodes[i].Parent >= 0)
    {
      if(topNodes[i].Count > 0.8 * topNodes[topNodes[i].Parent].Count || topNodes[i].Cost > 0.8 * topNodes[topNodes[i].Parent].Cost) {flag = 1;}
    }

#ifdef DOMAIN_MULTIBIN
  if(MB_Active && flag == 0 && topNodes[i].Count > MB_LimMin && topNodes[i].Count <= countlimit && topNodes[i].Cost <= costlimit && topNodes[i].Size >= 8) {flag = domain_mb_node_needs_refine(i);}
#endif
  if((topNodes[i].Count > countlimit || topNodes[i].Cost > costlimit || flag == 1) && topNodes[i].Size >= 8 && topNodes[i].Count > TopMinSplitCount)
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


/*! Broadcast an imported top tree from rank `root` to ranks root..root+n-1 along a binomial tree. On the root, `buf`
 *  holds *count nodes; elsewhere it is NULL and is allocated here (sized for the larger of the import and the local
 *  tree, as the merge below needs). Called in the same order on every member, so tags never cross. */
static struct local_topnode_data *domain_bcast_topnodes_in_range(struct local_topnode_data *buf, int *count, int root, int n)
{
  int rel = ThisTask - root, mask = 1;
  while(mask < n)
    {
      if(rel & mask)
        {
          int src = ThisTask - mask;
          MPI_Recv(count, 1, MPI_INT, src, TAG_GRAV_A, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
          buf = (struct local_topnode_data *) mymalloc("topNodes_import", IMAX(*count, NTopnodes) * sizeof(struct local_topnode_data));
          MPI_Recv(buf, *count * sizeof(struct local_topnode_data), MPI_BYTE, src, TAG_GRAV_B, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
          break;
        }
      mask <<= 1;
    }
  for(mask >>= 1; mask > 0; mask >>= 1)
    {
      if(rel + mask < n)
        {
          MPI_Send(count, 1, MPI_INT, ThisTask + mask, TAG_GRAV_A, MPI_COMM_WORLD);
          MPI_Send(buf, *count * sizeof(struct local_topnode_data), MPI_BYTE, ThisTask + mask, TAG_GRAV_B, MPI_COMM_WORLD);
        }
    }
  return buf;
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
      if(domainkey_top_left == domainkey_top_right) {endrun(123);}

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

      /* hand each leader's import to the rest of its half: a binomial tree, so the fan-out takes log2(n) message
         times instead of n-1 sends from the leader (the data each rank receives is unchanged) */
      if(ThisTask >= domainkey_top_left && ThisTask < domainkey_top_left + nleft)
        {topNodes_import = domain_bcast_topnodes_in_range(topNodes_import, &ntopnodes_import, domainkey_top_left, nleft);}
      if(ThisTask >= domainkey_top_right && ThisTask < domainkey_top_right + nright)
        {topNodes_import = domain_bcast_topnodes_in_range(topNodes_import, &ntopnodes_import, domainkey_top_right, nright);}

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
		  domain_insertnode(topNodes, topNodes_import, 0, 0);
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
  int multipledomains = DomainSegmentsPerTask;

  mp = (struct peano_hilbert_data *) mymalloc("mp", sizeof(struct peano_hilbert_data) * NumPart);

  /* Compute Peano-Hilbert keys for all particles */
#ifdef SUBFIND
  /* With SUBFIND, some particles may be skipped, so compute keys in parallel then compact */
  #ifdef _OPENMP
  #pragma omp parallel for schedule(static)
  #endif
  for(i = 0; i < NumPart; i++)
    {
      Key[i] = domain_peano_key(i, NULL);
    }
  for(i = 0, count = 0; i < NumPart; i++)
    {
      if(GrNr >= 0 && P[i].GrNr != GrNr) {continue;}
      mp[count].key = Key[i];
      mp[count].index = i;
      count++;
    }
#else
  /* Without SUBFIND, count == i always, so the loop is embarrassingly parallel */
  #ifdef _OPENMP
  #pragma omp parallel for schedule(static)
  #endif
  for(i = 0; i < NumPart; i++)
    {
      mp[i].key = Key[i] = domain_peano_key(i, NULL);
      mp[i].index = i;
    }
  count = NumPart;
#endif

#ifdef SUBFIND
  if(GrNr >= 0 && count != NumPartGroup)
    endrun(1222);
#endif

  mysort_domain(mp, count, sizeof(struct peano_hilbert_data));

  NTopnodes = 1;
  topNodes[0].Daughter = -1;
  topNodes[0].Parent = -1;
  topNodes[0].Size = PEANOCELLS;
  topNodes[0].StartKey = 0;
  topNodes[0].PIndex = 0;
  topNodes[0].Count = count;
  topNodes[0].Cost = gravcost;

  costlimit = totgravcost / (TOPNODEFACTOR * multipledomains * NTask);
  countlimit = totpartcount / (TOPNODEFACTOR * multipledomains * NTask);
#ifdef DOMAIN_TOPLEAF_TINY
  /* With few particles per rank the count limit falls to a few particles, and the cost and 80%-of-parent rules chain
     nodes of one or a few particles down to the finest key level: M10-core (12.4k cells) reached 56-62k top leaves at
     96 ranks. Leaves of a few particles are fine enough for the split. */
  TopMinSplitCount = (countlimit < DOMAIN_TOPLEAF_TINY_COUNTLIMIT && !TopLeafTinyFallback) ? DOMAIN_TOPLEAF_TINY_MINSPLIT : 0;
#endif

  errflag = domain_check_for_local_refine(0, countlimit, costlimit);

  myfree(mp);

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
		      domain_insertnode(topNodes, topNodes_import, 0, 0);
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
	if(topNodes[i].Count > countlimit || topNodes[i].Cost > costlimit)	/* ok, let's add nodes if we can */
	  if(topNodes[i].Size > 1 && topNodes[i].Count > TopMinSplitCount)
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
#ifdef DOMAIN_MULTIBIN
  if(MB_Active) {errflag = domain_mb_global_refine(); MPI_Allreduce(&errflag, &errsum, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD); if(errsum) {return errsum;}}
#endif
  /* count toplevel leaves */
  domain_sumCost();

#ifdef DOMAIN_TOPLEAF_TINY
  /* The minimum split count can leave the root unsplit (at most DOMAIN_TOPLEAF_TINY_MINSPLIT particles) or fewer leaves
     than ranks. The force tree needs a split root (force_create_empty_nodes assigns DomainNodeIndex only to daughters)
     and every rank needs a leaf: rebuild with the original rule. The top tree is the same on all ranks, so all do. */
  if(TopMinSplitCount > 0 && (topNodes[0].Daughter < 0 || NTopleaves < NTask))
  {
      TopLeafTinyFallback = 1; errflag = domain_determineTopTree(); TopLeafTinyFallback = 0;
      return errflag;
  }
#endif

  if(NTopleaves < multipledomains * NTask) /* tiny problems: fewer segments per rank rather than empty ones */
  {
      if(NTopleaves < NTask) {endrun(112);}
      DomainSegmentsPerTask = NTopleaves / NTask;
      if(ThisTask == 0) {printf("Domain segments per rank: %d -> %d (only %d top leaves)\n", multipledomains, DomainSegmentsPerTask, NTopleaves);}
  }

  return 0;
}



void domain_sumCost(void)
{
  int i, n;
  float *local_domainWork;
  float *local_domainWorkGas;
  int *local_domainCount;
  int *local_domainCountGas;

  local_domainWork = (float *) mymalloc("local_domainWork", NTopnodes * sizeof(float));
  local_domainWorkGas = (float *) mymalloc("local_domainWorkGas", NTopnodes * sizeof(float));
  local_domainCount = (int *) mymalloc("local_domainCount", NTopnodes * sizeof(int));
  local_domainCountGas = (int *) mymalloc("local_domainCountGas", NTopnodes * sizeof(int));

#if (DOMAIN_TIMEBINS == 1)
  /* Per-timebin cost arrays: use malloc (not mymalloc) because they must persist across
     mymalloc stack frames until after domain_assign_load_or_work_balanced finishes */
  int ntb = NumTimeBinsToBeBalanced;
  if(domainBinGravCost) {free(domainBinGravCost); domainBinGravCost = NULL;}
  if(domainBinHydroCost) {free(domainBinHydroCost); domainBinHydroCost = NULL;}
  domainBinGravCost = (float *) calloc(ntb * NTopnodes, sizeof(float));
  domainBinHydroCost = (float *) calloc(ntb * NTopnodes, sizeof(float));
#endif

  NTopleaves = 0;
  domain_walktoptree(0);

  for(i = 0; i < NTopleaves; i++)
    {
      local_domainWork[i] = 0;
      local_domainWorkGas[i] = 0;
      local_domainCount[i] = 0;
      local_domainCountGas[i] = 0;
    }
#if (DOMAIN_TIMEBINS == 1)
  for(i = 0; i < ntb * NTopleaves; i++) {domainBinGravCost[i] = 0; domainBinHydroCost[i] = 0;}
#endif

    PRINT_STATUS(" ..NTopleaves= %d  NTopnodes=%d (space for %d)", NTopleaves, NTopnodes, MaxTopNodes);

  /* Cost accumulation modes controlled by DOMAIN_TIMEBINS:
     - undefined: unweighted (original GIZMO scheme)
     - DOMAIN_TIMEBINS=0: frequency-weighted by 2^(HighestBin - particleBin)
     - DOMAIN_TIMEBINS=1: per-timebin cost accumulation (Gadget-4 scheme),
       with composite cost for tree splitting and separate per-timebin arrays for assignment */

  /* Macro for the per-particle cost accumulation body, shared between OMP and serial paths */
#if defined(DOMAIN_TIMEBINS) && (DOMAIN_TIMEBINS == 0)
  #define DOMAIN_SUMCOST_PARTICLE_BODY(n, no, wk, wkg, cnt, cntg) \
    { float freq_weight = 1.0f; \
      if(All.HighestOccupiedTimeBin > P[n].TimeBin) { \
          int dbin = All.HighestOccupiedTimeBin - P[n].TimeBin; \
          if(dbin > 20) {dbin = 20;} \
          freq_weight = (float)(1 << dbin); } \
      wk[no] += particle_total_cost[n] * freq_weight; \
      cnt[no] += 1; \
      if(P[n].Type == 0) { \
          if(TimeBinActive[P[n].TimeBin] || UseAllParticles) {wkg[no] += particle_costfactor[n] * freq_weight;} \
          cntg[no] += 1;} }
#elif defined(DOMAIN_TIMEBINS) && (DOMAIN_TIMEBINS == 1)
  #define DOMAIN_SUMCOST_PARTICLE_BODY(n, no, wk, wkg, cnt, cntg) \
    { double gc = (double)particle_total_cost[n]; \
      if(gc <= 0) gc = 1.0; \
      float composite_cost = 0; \
      for(int k_ = 0; k_ < ntb; k_++) { \
          int bin_ = ListOfTimeBinsToBeBalanced[k_]; \
          if(bin_ >= P[n].TimeBin) { \
              float contrib = (float)(GravCostNormFactors[k_] * gc); \
              composite_cost += contrib; \
              my_binGravCost[k_ * NTopleaves + no] += contrib; } \
          if(P[n].Type == 0 && bin_ >= P[n].TimeBin) { \
              float hcontrib = (float)HydroCostNormFactors[k_]; \
              composite_cost += hcontrib; \
              my_binHydroCost[k_ * NTopleaves + no] += hcontrib; } } \
      wk[no] += composite_cost; \
      cnt[no] += 1; \
      if(P[n].Type == 0) { \
          if(TimeBinActive[P[n].TimeBin] || UseAllParticles) {wkg[no] += particle_costfactor[n];} \
          cntg[no] += 1;} }
#elif defined(DOMAIN_FREQ_WEIGHT) && defined(DOMAIN_FREQ_WEIGHT_SPLIT_ONLY)
  #define DOMAIN_SUMCOST_PARTICLE_BODY(n, no, wk, wkg, cnt, cntg) \
    { wk[no] += (float) (particle_total_cost[n] * domain_freq_weight(n)); \
      cnt[no] += 1; \
      if(P[n].Type == 0) { \
          if(TimeBinActive[P[n].TimeBin] || UseAllParticles) {wkg[no] += particle_costfactor[n];} \
          cntg[no] += 1;} }
#else
  #define DOMAIN_SUMCOST_PARTICLE_BODY(n, no, wk, wkg, cnt, cntg) \
    { wk[no] += particle_total_cost[n]; \
      cnt[no] += 1; \
      if(P[n].Type == 0) { \
          if(TimeBinActive[P[n].TimeBin] || UseAllParticles) {wkg[no] += particle_costfactor[n];} \
          cntg[no] += 1;} }
#endif

#ifdef _OPENMP
  #pragma omp parallel
  {
    float *my_domainWork = (float *) calloc(NTopleaves, sizeof(float));
    float *my_domainWorkGas = (float *) calloc(NTopleaves, sizeof(float));
    int *my_domainCount = (int *) calloc(NTopleaves, sizeof(int));
    int *my_domainCountGas = (int *) calloc(NTopleaves, sizeof(int));
#if (DOMAIN_TIMEBINS == 1)
    float *my_binGravCost = (float *) calloc(ntb * NTopleaves, sizeof(float));
    float *my_binHydroCost = (float *) calloc(ntb * NTopleaves, sizeof(float));
#endif

    #pragma omp for schedule(static)
    for(n = 0; n < NumPart; n++)
      {
#ifdef SUBFIND
        if(GrNr >= 0 && P[n].GrNr != GrNr) {continue;}
#endif
        int no = domain_toptree_leaf(Key[n], topNodes); /* per-thread: declared outside the loop it was shared */
        DOMAIN_SUMCOST_PARTICLE_BODY(n, no, my_domainWork, my_domainWorkGas, my_domainCount, my_domainCountGas)
      }

    /* add the per-thread sums in thread order, not arrival order: float sums of three or more terms depend on the order */
    for(int t_ = 0; t_ < omp_get_num_threads(); t_++)
    {
      if(t_ == omp_get_thread_num())
      {
        for(int k_ = 0; k_ < NTopleaves; k_++) {
          local_domainWork[k_] += my_domainWork[k_];
          local_domainWorkGas[k_] += my_domainWorkGas[k_];
          local_domainCount[k_] += my_domainCount[k_];
          local_domainCountGas[k_] += my_domainCountGas[k_];
        }
#if (DOMAIN_TIMEBINS == 1)
        for(int k_ = 0; k_ < ntb * NTopleaves; k_++) {
          domainBinGravCost[k_] += my_binGravCost[k_];
          domainBinHydroCost[k_] += my_binHydroCost[k_];
        }
#endif
      }
      #pragma omp barrier
    }
    free(my_domainWork); free(my_domainWorkGas);
    free(my_domainCount); free(my_domainCountGas);
#if (DOMAIN_TIMEBINS == 1)
    free(my_binGravCost); free(my_binHydroCost);
#endif
  }
#else
  for(n = 0; n < NumPart; n++)
    {
#ifdef SUBFIND
      if(GrNr >= 0 && P[n].GrNr != GrNr) {continue;}
#endif
      int no = domain_toptree_leaf(Key[n], topNodes);
#if (DOMAIN_TIMEBINS == 1)
      /* In the serial path, my_binGravCost/my_binHydroCost are just the global arrays */
      float *my_binGravCost = domainBinGravCost;
      float *my_binHydroCost = domainBinHydroCost;
#endif
      DOMAIN_SUMCOST_PARTICLE_BODY(n, no, local_domainWork, local_domainWorkGas, local_domainCount, local_domainCountGas)
    }
#endif
#undef DOMAIN_SUMCOST_PARTICLE_BODY

#ifdef DOMAIN_MULTIBIN
  if(MB_Active)
  {
      if(domainWorkMB) {free(domainWorkMB);}
      domainWorkMB = (float *) malloc(NTopleaves * sizeof(float)); /* malloc: must outlive this mymalloc frame, until the split */
      std::vector<float> loc(NTopleaves, 0.f);
      for(n = 0; n < NumPart; n++)
      {
#ifdef SUBFIND
          if(GrNr >= 0 && P[n].GrNr != GrNr) {continue;}
#endif
          double w = MB_SplitW[P[n].TimeBin]; if(w > 0) {loc[domain_toptree_leaf(Key[n], topNodes)] += (float) w;}
      }
      MPI_Allreduce(loc.data(), domainWorkMB, NTopleaves, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
  }
#endif
  MPI_Allreduce(local_domainWork, domainWork, NTopleaves, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(local_domainWorkGas, domainWorkGas, NTopleaves, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(local_domainCount, domainCount, NTopleaves, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(local_domainCountGas, domainCountGas, NTopleaves, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

#if (DOMAIN_TIMEBINS == 1)
  /* Allreduce per-timebin cost arrays in-place (they use malloc, not mymalloc) */
  MPI_Allreduce(MPI_IN_PLACE, domainBinGravCost, ntb * NTopleaves, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, domainBinHydroCost, ntb * NTopleaves, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
#endif

  myfree(local_domainCountGas);
  myfree(local_domainCount);
  myfree(local_domainWorkGas);
  myfree(local_domainWork);
}


/*! The single definition of the position -> Peano-Hilbert key mapping. Every caller must go through
 *  this, because domain decomposition (which task owns a particle) and the treebuild (which top
 *  node it is inserted under) have to agree bit-for-bit: a particle assigned to one task but
 *  inserted under a top node owned by another is detached from the tree by
 *  force_insert_pseudo_particles() and its mass then appears in no rank's multipole moments.
 *
 *  Duplicating the expression instead lets -ffast-math compile it differently per translation unit.
 *  It did: domain.cc defines domain_double_to_int, so the conversion inlined and the whole
 *  expression contracted to fma(Pos-Corner, 1/DomainLen, 1.0), while forcetree.cc had only the
 *  declaration, emitted a call, and computed (Pos-Corner)/DomainLen + 1.0. Those round differently,
 *  and when the difference carried into the high mantissa bits that select the top-node leaf the
 *  two sides disagreed about ownership.
 *
 *  noinline is belt-and-braces: it removes any possibility of the definition being optimised
 *  differently per call site, which matters because the two callers sit in structurally different
 *  loops. Measured on GCC 13.3 and AOCC 17, the shared definition alone gives bit-identical keys
 *  with or without it, so this is insurance rather than a demonstrated requirement; it costs one
 *  call per particle per treebuild. Pass morton=NULL if the Morton key is not needed. */
__attribute__((noinline)) peanokey domain_peano_key(int i, peanokey *morton)
{
    peano1D xb = domain_double_to_int(((P[i].Pos[0] - DomainCorner[0]) / DomainLen) + 1.0);
    peano1D yb = domain_double_to_int(((P[i].Pos[1] - DomainCorner[1]) / DomainLen) + 1.0);
    peano1D zb = domain_double_to_int(((P[i].Pos[2] - DomainCorner[2]) / DomainLen) + 1.0);
    if(morton) {return peano_and_morton_key(xb, yb, zb, BITS_PER_DIMENSION, morton);}
    return peano_hilbert_key(xb, yb, zb, BITS_PER_DIMENSION);
}


/*! Returns 1 if any LOCAL particle's current position keys into a top-leaf owned by another task.
 *  A whole-tree rebuild without a preceding decomposition buckets every particle by position; one
 *  sitting in a foreign top-leaf lands under a node the pseudo-particle exchange will overwrite
 *  (u.d aliases u.suns), detaching its subtree -- its mass then enters no rank's moments. Until the
 *  kokkos retained-attachment machinery (068b4f33) is ported, the only safe answer to an escape is
 *  to restore ownership: decompose, or move the escaped particles (domain_repair_escaped_ownership). Rank-local; callers reduce. Uses the same key mapping the
 *  decomposition assigned ownership with (domain_peano_key). Returns 2 for a particle outside the
 *  domain extent, whose key would name some other cell -- possibly a local one, which the ownership
 *  test alone would pass; only a full decomposition re-measures the extent. */
int domain_any_local_particle_escaped(void)
{
    int i;
    for(i = 0; i < NumPart; i++)
    {
        if(domain_particle_outside_extent(i)) {return 2;} /* its key would name some other cell, possibly a local one */
        peanokey key = domain_peano_key(i, NULL);
        int no = 0;
        while(TopNodes[no].Daughter >= 0) {no = TopNodes[no].Daughter + (int) ((key - TopNodes[no].StartKey) / (TopNodes[no].Size / 8));}
        if(DomainTask[TopNodes[no].Leaf] != ThisTask) {return 1;}
    }
    return 0;
}

/*! Whether particle i lies outside the extent the domain was built on. A Peano key is the mantissa of
 *  (Pos-DomainCorner)/DomainLen + 1 (domain_double_to_int is a bare mask, with no clamp), so it encodes
 *  the position only while that sum is in [1,2) on every axis; outside it the key names some other cell.
 *  Tested on the sum the key is read from, since rounding can carry a fraction just below 1 up to 2, and
 *  negated so a NaN position counts as outside. Only a full decomposition re-measures the extent. */
int domain_particle_outside_extent(int i)
{
    for(int k = 0; k < 3; k++)
    {
        double s = ((P[i].Pos[k] - DomainCorner[k]) / DomainLen) + 1.0;
        if(!(s >= 1.0 && s < 2.0)) {return 1;}
    }
    return 0;
}

/*! Collective: whether any rank holds a particle outside the domain extent. */
int domain_extent_outgrown(void)
{
    int bad_loc = 0, bad_glob = 0, i;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(||:bad_loc)
#endif
    for(i = 0; i < NumPart; i++) {if(domain_particle_outside_extent(i)) {bad_loc = 1;}}
    MPI_Allreduce(&bad_loc, &bad_glob, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    return bad_glob;
}

/*! Coordinate conversion to integer. d is coordinate in double precision. returns coordinate in integer of type peano1D. written as part of arepo code dev, from public arepo code by V Springel. */
peano1D domain_double_to_int(double d)
{
    union
    {
        double d;
        unsigned long long ull;
    } u;
    u.d = d;
    return (peano1D)((u.ull & 0xFFFFFFFFFFFFFllu) >> (52 - BITS_PER_DIMENSION));
}


/*! This routine finds the extent of the global domain grid.
 */
void domain_findExtent(void)
{
  int i, j;
  double len, xmin[3], xmax[3], xmin_glob[3], xmax_glob[3];

  /* determine local extension */
  for(j = 0; j < 3; j++)
    {
      xmin[j] = MAX_REAL_NUMBER;
      xmax[j] = -MAX_REAL_NUMBER;
    }

  for(i = 0; i < NumPart; i++)
    {
#ifdef SUBFIND
      if(GrNr >= 0 && P[i].GrNr != GrNr) {continue;}
#endif

      for(j = 0; j < 3; j++)
	{
	  if(xmin[j] > P[i].Pos[j]) {xmin[j] = P[i].Pos[j];}
	  if(xmax[j] < P[i].Pos[j]) {xmax[j] = P[i].Pos[j];}
	}
    }

  MPI_Allreduce(xmin, xmin_glob, 3, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(xmax, xmax_glob, 3, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

  len = 0;
  for(j = 0; j < 3; j++) {if(xmax_glob[j] - xmin_glob[j] > len) {len = xmax_glob[j] - xmin_glob[j];}}

  len *= 1.001;

  for(j = 0; j < 3; j++)
    {
      DomainCenter[j] = 0.5 * (xmin_glob[j] + xmax_glob[j]);
      DomainCorner[j] = 0.5 * (xmin_glob[j] + xmax_glob[j]) - 0.5 * len;
    }
/* Non-periodic randomization (AREPO, Weinberger+2020 sec 3.1): move and enlarge the root node
 * so forcetree errors decorrelate between rebuilds. Periodic boxes must NOT use this -- doubling
 * the root node costs a bit of Peano resolution per dimension and wrecks zoom load balance; they
 * translate coordinates instead (domain_apply_random_shift), keeping DomainLen == box. */
#if defined(RANDOMIZE_GRAVTREE) && !defined(RANDOMIZE_GRAVTREE_PERIODIC)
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
#ifdef RANDOMIZE_GRAVTREE /* diagnostic: lets regression tests check the root node is not enlarged */
  if(ThisTask == 0) {printf("RANDOMIZE_GRAVTREE: DomainLen=%g DomainCorner=(%g,%g,%g) BoxSize=%g\n", DomainLen, DomainCorner[0], DomainCorner[1], DomainCorner[2], All.BoxSize);}
#endif
}


#ifdef RANDOMIZE_GRAVTREE_PERIODIC
/*! RANDOMIZE_GRAVTREE, periodic path (AREPO method, Weinberger+2020 sec 3.1): translate all
 *  coordinates by a fresh random vector mod box each decomposition, decorrelating tree-force
 *  errors between rebuilds without enlarging the root node, so DomainLen stays == box and
 *  zoom load balance is preserved. Coordinates live in the shifted frame until the next
 *  shift; All.RandomShift is subtracted back out on output (fill_write_buffer). Forces and
 *  velocities are translation-invariant, so the physics is unchanged. A function of the time
 *  and of how many shifts came before (All.RandomTreeDraws), so every rank draws the same
 *  shift without a broadcast and a restart resumes the sequence. */
void domain_apply_random_shift(void)
{
    int i, j;
    double box[3], delta[3], u[3] = {0,0,0};
    box[0] = boxSize_X; box[1] = boxSize_Y; box[2] = boxSize_Z;
    static constexpr uint64_t FRAME_SHIFT_RNG_SALT = gizmo_loop_rng_salt("random_frame_shift");
    for(j = 0; j < 3; j++) {u[j] = gizmo_gpu_rand_double((uint64_t)All.RandomTreeDraws, gizmo_rng_event_counter(FRAME_SHIFT_RNG_SALT, (uint64_t)All.Ti_Current, j));} /* every rank must agree on the frame */
    All.RandomTreeDraws++; /* every rank decomposes together, so the count agrees */

    for(j = 0; j < 3; j++)
    {
#if defined(PMGRID) && defined(PM_PLACEHIGHRESREGION)
        /* Zoom runs: the nested high-res region must stay whole inside the box.
         * pm_init_regionsize() derives its extent with a plain min/max over the (wrapped)
         * coordinates, so a region straddling the periodic boundary is measured as box-sized.
         * On m12i that inflated the extent 6146 -> 66000, hence TotalMeshSize[1] and
         * Rcut[1] ~10x, ballooning the tree walk (treewalk +57%, treecomm +137%,
         * treeimbal +257%) and coarsening the nested mesh 6.6 -> 65 so it lost its purpose.
         * So do not translate freely: place the region's lower corner uniformly in the range
         * that keeps it entire, [0, box-L]. For a zoom L << box, so almost all of the
         * randomization range survives. If the bounds are not yet initialized (L<=0) or the
         * region fills the box (L>=box) there is no safe placement -- skip this step. */
        double L = All.Xmaxtot[1][j] - All.Xmintot[1][j];
        if(L > 0 && L < box[j]) {delta[j] = (box[j] - L) * u[j] - All.Xmintot[1][j];}
        else {delta[j] = 0;}
#else
        delta[j] = box[j] * u[j] - All.RandomShift[j]; /* uniform box: translate freely */
#endif
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 256)
#endif
    for(i = 0; i < NumPart; i++)
    {
        int k; for(k = 0; k < 3; k++) {P[i].Pos[k] += delta[k];}
#ifdef HERMITE_INTEGRATION
        /* OldPos is the reference position do_hermite_prediction() rebuilds Pos from every step
           (P[i].Pos = P[i].OldPos + ...); if a random-frame shift lands between a particle's Hermite
           seed and its next prediction without also shifting OldPos, that prediction silently snaps
           Pos back to the pre-shift frame -- correct for every non-Hermite particle (which integrate
           Pos forward from Vel, not from a saved reference point), but wrong for sinks/stars. */
        if((1 << P[i].Type) & HERMITE_INTEGRATION) {for(k = 0; k < 3; k++) {P[i].OldPos[k] += delta[k];}}
#endif
    }

    /* accumulate the frame offset, kept in [0,box) so it cannot drift off over a long run
     * (positions are only defined mod box, and the output un-shift is followed by a wrap) */
    for(j = 0; j < 3; j++)
    {
        All.RandomShift[j] += delta[j];
        while(All.RandomShift[j] < 0) {All.RandomShift[j] += box[j];}
        while(All.RandomShift[j] >= box[j]) {All.RandomShift[j] -= box[j];}
    }
#if defined(PMGRID) && defined(PM_PLACEHIGHRESREGION)
    /* carry the cached region bounds along, so classification and mesh mapping stay consistent
     * until the next pm_init_regionsize(); by construction these stay inside [0,box) */
    for(j = 0; j < 3; j++) {
        All.Xmintot[1][j] += delta[j]; All.Xmaxtot[1][j] += delta[j];
        All.Corner[1][j]  += delta[j]; All.UpperCorner[1][j] += delta[j];
    }
    if(ThisTask == 0) {printf("RANDOMIZE_GRAVTREE: hi-res region now (%g|%g|%g) -> (%g|%g|%g) box=%g\n",
        All.Xmintot[1][0], All.Xmintot[1][1], All.Xmintot[1][2],
        All.Xmaxtot[1][0], All.Xmaxtot[1][1], All.Xmaxtot[1][2], box[0]);}
#endif
    do_box_wrapping(); /* fold coordinates back into [0,box) in the new frame */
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


void domain_insertnode(struct local_topnode_data *treeA, struct local_topnode_data *treeB, int noA, int noB)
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
	    endrun(88);
	}

      sub = treeA[noA].Daughter + (treeB[noB].StartKey - treeA[noA].StartKey) / (treeA[noA].Size >> 3);
      domain_insertnode(treeA, treeB, sub, noB);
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
	      domain_insertnode(treeA, treeB, noA, sub);
	    }
	}
      else
	{
	  if(treeA[noA].Daughter >= 0)
	    domain_add_cost(treeA, noA, treeB[noB].Count, treeB[noB].Cost, treeB[noB].GasCost);
	}
    }
  else
    endrun(89);
}



static void parallel_sort_phdata_domain(struct peano_hilbert_data *arr, size_t n)
{
  auto cmp = [](const peano_hilbert_data &a, const peano_hilbert_data &b) { return a.key < b.key; };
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
