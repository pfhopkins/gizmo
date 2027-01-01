#include <mpi.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <sys/ipc.h>
#include <sys/sem.h>
#include "../declarations/allvars.h"
#include "../declarations/multifluid_helpers.h"
#include "../core/proto.h"
#include "../core/timestep_control.h"
#include "gpu_gravtree.h"
#include "gpu_gravity_tree.h"   /* gpu_gravity_tree_mark_born_current */
#include "let_data.h"           /* let_patch_shortfalls */
#include "../mesh/gpu_neighbor_list.h"   /* the touched set's lifecycle counters, reported below */
#include "../system/gpu_particles_arena.h"
#include "../core/timestep_functions.h"   /* Hermite pass state, refreshed below */
#include "../mesh/kernel.h"
#include "../declarations/gpu_rng.h"
#include "./analytic_gravity.h"
#include "gpu_topology_finalize.h"   /* gpu_tree_alloc_bytes: the Hermite ghost table is SharedSpace */
#include <vector>
#include <algorithm>

/*! Host-vs-device routing for the gravity walk, keyed on the RANK-LOCAL count of active
 *  gravity candidates. With few candidates the host walk is the cheaper route; with many
 *  the device walk is. The dynamic tree update routes separately (force_update_tree,
 *  TreeUpdateHostBelowActive): its cost is set by different work, so the two crossovers
 *  need not coincide. */
int gravity_walk_route_to_host(long long n_local_active)
{
    if(gizmo_gpu_offload_takes(GPU_OFFLOAD_GRAVITY_WALK, n_local_active)) {return 0;}
    /* When the host Nodes[] AoS is retired and no compact host tree view exists,
     * routing a small-N walk to the host triggers a full-tree ~15 ms AoS materialization
     * to avoid a < 0.1 ms GPU walk over the already-resident HBM SoA tree. */
    if(n_local_active > 0 && !gizmo_gpu_is_host_backend()
       && gizmo_particle_storage_device_reads_in_place()
       && ((gpu_gravity_tree_host_aos_stale() && gpu_gravity_tree_soa() != nullptr
            && grav_host_tree_view_if_ready() == nullptr)
           || (gpu_gravity_tree_slabs_are_raw_ipc() && let_foreign_aos_is_lazy()))) {return 0;}
    return 1;
}

int gravity_walk_route_to_host_ex(const int *idx_list, long long n_local_active)
{
    /* Small-N host routing remains valid while lazy LET is active: the host walk
     * reads foreign nodes on demand from the shared TreeSoA mirror. */
    if(!gravity_walk_route_to_host(n_local_active)) {return 0;}
    if(idx_list && n_local_active > 0 && gravity_walk_should_override_host_to_gpu(idx_list, (int) n_local_active)) {return 0;}
    return 1;
}

/* Compact host-candidate index cursor for gravity_primary_loop(): when Ewald_iter==0
 * and gpu_gravtree_walk_primary() already filtered ActiveParticleList into a compact
 * ascending list of positions, gravity_primary_loop() walks only those entries instead
 * of rescanning all of ActiveParticleList under the OpenMP critical section. */
static const int *GravPrimaryCandPos = NULL;
static int        GravPrimaryLoopLen = 0;
static bool       GravPrimaryCandidatesPrewalked = false;

/*! \file gravtree.c
 *  \brief main driver routines for gravitational (short-range) force computation
 *
 *  This file contains the code for the gravitational force computation by
 *  means of the tree algorithm. To this end, a tree force is computed for all
 *  active local elements, and elements are exported to other processors if
 *  needed, where they can receive additional force contributions. If the
 *  TreePM algorithm is enabled, the force computed will only be the
 *  short-range part.
 */

/*!
 * This file was originally part of the GADGET3 code developed by
 * Volker Springel. The code has been modified
 * substantially (condensed, new feedback routines added, many different
 * types of walk and calculations added, structures in memory changed,
 * switched options for nodes, optimizations, new physics modules and
 * calcutions, and new variable/memory conventions added)
 * by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 * Mike Grudic has also made major revisions to code the Hermitian calculations and binary timestepping.
 */

double Ewaldcount, Costtotal;
long long N_nodesinlist;
int Ewald_iter;			/* global in file scope, for simplicity */
extern "C" void gpu_gravity_walk_stats(double *walk_s, double *walk_work, int *n_active);
static long long gravity_call_count = 0;

struct GravityMomentsPrepoll {
    bool valid = false;
    int step = -1;
    integertime tick = 0;
    long long target_call = -1;
    int stale_global = 0;
};
static GravityMomentsPrepoll g_grav_moments_prepoll;

void gravity_note_prepolled_moments_stale(int stale_global)
{
    g_grav_moments_prepoll.valid = true;
    g_grav_moments_prepoll.step = All.NumCurrentTiStep;
    g_grav_moments_prepoll.tick = All.Ti_Current;
    g_grav_moments_prepoll.target_call = gravity_call_count + 1;
    g_grav_moments_prepoll.stale_global = stale_global;
}
static double walk_s_acc = 0.0;
static double walk_work_acc = 0.0;
static double walk_active_acc = 0.0;
static long long n_elig_calls = 0;

/* Per-thread workspace of the host walk loop, allocated once per walk pass: the batch of
 * active-list entries a thread takes at a time, the interaction counts it gets back, and -- only
 * when the primary host walk has candidates -- the walk's own packet workspace. Sized from how
 * many candidates the device pre-pass left to the host, never from the configured packet size
 * alone, so a rank with one host target pays for one and a rank with none pays for the batch. */
#ifndef GRAVITY_PRIMARY_LOOP_BATCH_SIZE
#define GRAVITY_PRIMARY_LOOP_BATCH_SIZE 8
#endif
static char *GravWalkWorkspace = NULL;
static int GravWalkPacketCap = 1, GravWalkBatchCap = GRAVITY_PRIMARY_LOOP_BATCH_SIZE;
static size_t GravWalkThreadBytes = 0, GravWalkBatchBytes = 0;
static void gravity_walk_workspace_allocate(int host_candidates)
{
    const int nthr = (maxThreads > 1) ? maxThreads : 1;
    const long long twice_nthr = 2LL * nthr;
    const int packet_max = TREE_QUERY_PACKET_SIZE;
    int batch_min = GRAVITY_PRIMARY_LOOP_BATCH_SIZE;
    GravWalkPacketCap = std::max(0, std::min(host_candidates, packet_max));
    if(host_candidates > 0 && nthr > 1 && host_candidates < twice_nthr * packet_max) {
        const int packet_cap = (host_candidates + twice_nthr - 1) / twice_nthr;
        GravWalkPacketCap = std::min(GravWalkPacketCap, packet_cap);
        if(host_candidates < twice_nthr * batch_min) {batch_min = 1;}
    }
    GravWalkBatchCap = std::max(1, std::max(GravWalkPacketCap, batch_min));
    GravWalkBatchBytes = ((3 * GravWalkBatchCap * sizeof(int)) + 63) & ~((size_t) 63);   /* indices, list positions, interaction counts */
    GravWalkThreadBytes = GravWalkBatchBytes + ((GravWalkPacketCap > 0) ? force_treewalk_workspace_bytes_per_thread(GravWalkPacketCap) : 0);
    GravWalkWorkspace = (char *) mymalloc("GravWalkWorkspace", (size_t) maxThreads * GravWalkThreadBytes);
}
static void gravity_walk_workspace_free(void)
{
    if(GravWalkWorkspace) {myfree(GravWalkWorkspace); GravWalkWorkspace = NULL;}
}


/*! This function computes the gravitational forces for all active elements. If needed, a new tree is constructed, otherwise the dynamically updated
 *  tree is used.  Elements are only exported to other processors when needed. */
/*! Promote the staged tree-opening acceleration scale into the value the criterion reads.
 *
 *  Runs ONCE per tree build, immediately before the tree (and with it the imported ghost tree) is
 *  constructed, and nowhere else.  The import is pruned against this value: a sender ships a node
 *  as a childless multipole precisely when no target on the receiving rank would open it, and
 *  OldAcc enters that test.  Were it to change while the tree still stands, a later walk could
 *  apply a stricter criterion than the sender did, ask to descend a node whose children were never
 *  sent, and either stop on the completeness guard or -- under a topleaf that has a sibling --
 *  silently skip that node's mass.  Promoting here ties the value to the lifetime of the structure
 *  pruned against it, so every walk on a given tree opens exactly what its import covers.
 *
 *  All local particles, not just the active ones: a particle may become active while this tree
 *  still stands, and its opening decisions must be covered by the same import.  For a particle
 *  whose walk measured nothing new this rewrites the identical value.
 */
#ifdef ADAPTIVE_TREEFORCE_UPDATE

/*! The one needs_new_treeforce() answer for this gravity_tree() call, indexed by position in
 *  ActiveParticleList.  Frozen before any walk runs, because the walk writes the fields that
 *  predicate reads; see the call site for what disagrees if it is asked twice.  Sized to the
 *  active set, not to NumPart, so a step with few actives pays for few actives. */
static std::vector<unsigned char> TreeforceCandidateFrozen;
static StepActiveDeviceView TreeforceCandidateFrozenActiveView;
static bool TreeforceCandidateFrozenDeviceOnly = false;
static int  TreeforceCandidateFrozenCount = 0;

extern "C" void gravity_frozen_require_host(void)
{
    if(!TreeforceCandidateFrozenDeviceOnly) {return;}
    TreeforceCandidateFrozen.assign((size_t) TreeforceCandidateFrozenCount, 0);
    if(TreeforceCandidateFrozenCount > 0) {
        if(!gpu_gravtree_materialize_frozen_host(TreeforceCandidateFrozen.data(), TreeforceCandidateFrozenCount)) {
            gizmo_fatal_hard_exit_reviewed(90009001,
                "gravity_frozen_require_host: failed to materialize device-only frozen candidacy",
                __FILE__, __LINE__, __FUNCTION__);
        }
    }
    TreeforceCandidateFrozenDeviceOnly = false;
}

static void gravity_mark_frozen_device_only(const StepActiveDeviceView &active_view, int n_act)
{
    TreeforceCandidateFrozen.clear();
    TreeforceCandidateFrozenActiveView = active_view;
    TreeforceCandidateFrozenCount = n_act;
    TreeforceCandidateFrozenDeviceOnly = (n_act > 0);
}

static void gravity_clear_frozen_candidates(void)
{
    TreeforceCandidateFrozen.clear();
    TreeforceCandidateFrozenActiveView = StepActiveDeviceView{};
    TreeforceCandidateFrozenCount = 0;
    TreeforceCandidateFrozenDeviceOnly = false;
}

void gravity_freeze_treeforce_candidates(void)
{
    StepActiveDeviceView active_view;
    const bool resident_ids = step_borrow_active_device(active_view);
    if(!resident_ids) {step_materialize_active();}
    const int n_act = resident_ids ? active_view.count : (int) ActiveParticleList.size();
    TreeforceCandidateFrozenDeviceOnly = false;
    TreeforceCandidateFrozenCount = n_act;
    TreeforceCandidateFrozen.assign((size_t) n_act, 0);
    TreeforceCandidateFrozenActiveView = (resident_ids && active_view.is_discrete_device())
        ? active_view : StepActiveDeviceView{};
    if(n_act <= 0) {return;}
    if(gpu_gravtree_prewalk_init(resident_ids ? NULL : ActiveParticleList.data(), n_act,
#ifdef HERMITE_INTEGRATION
                                 HermiteOnlyFlag ? 1 : 0,
#else
                                 0,
#endif
                                 TreeforceCandidateFrozen.data(),
                                 NULL, NULL, NULL, NULL, NULL)) {return;}
    step_materialize_active();
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) n_act))
#endif
    for(int ii = 0; ii < n_act; ii++)
    {
        if(needs_new_treeforce(ActiveParticleList[ii])) {TreeforceCandidateFrozen[ii] = 1;}
    }
}

int gravity_treeforce_candidate_frozen(int ii)
{
    if(TreeforceCandidateFrozenDeviceOnly) {
        gizmo_fatal_hard_exit_reviewed(90009001,
            "gravity_treeforce_candidate_frozen: read while device-only (missing serial gravity_frozen_require_host)",
            __FILE__, __LINE__, __FUNCTION__);
    }
    if(ii < 0 || ii >= (int)TreeforceCandidateFrozen.size()) {return 1;}  /* not a member of this call's active set */
    return TreeforceCandidateFrozen[ii];
}

extern "C" const unsigned char *gravity_treeforce_candidate_frozen_data(int *n_out)
{
    if(TreeforceCandidateFrozenDeviceOnly) {
        if(n_out) {*n_out = 0;}
        return NULL;
    }
    if(n_out) {*n_out = (int) TreeforceCandidateFrozen.size();}
    return TreeforceCandidateFrozen.empty() ? NULL : TreeforceCandidateFrozen.data();
}

bool gravity_treeforce_candidate_frozen_matches_active(const StepActiveDeviceView &view)
{
    if(TreeforceCandidateFrozenCount == 0 && TreeforceCandidateFrozen.empty()) {return true;}
    const auto &fv = TreeforceCandidateFrozenActiveView;
    return fv.ids != nullptr && view.is_discrete_device()
        && fv.ids == view.ids && fv.count == view.count
        && fv.layout.generation == view.layout.generation
        && fv.time == view.time && fv.step == view.step;
}
#else
extern "C" void gravity_frozen_require_host(void) {}

extern "C" const unsigned char *gravity_treeforce_candidate_frozen_data(int *n_out)
{
    if(n_out) {*n_out = 0;}
    return NULL;
}

bool gravity_treeforce_candidate_frozen_matches_active(const StepActiveDeviceView &view)
{
    (void)view;
    return true;
}
#endif

void refresh_old_acceleration_for_tree_opening(void)
{
    /* OldAcc is overloaded on a 2lpt start: the IC reader leaves the particle masses in it, and
     * init.cc deliberately does not zero it for that reason.  Nothing has been staged yet either,
     * so promoting here would replace those masses with zeros before the first evaluation is done
     * with them.  The same condition suppresses the staging site after the walk; the walk that
     * follows this build does not read OldAcc anyway, because the criterion stays Barnes-Hut for
     * exactly this case. */
    if(header.flag_ic_info == FLAG_SECOND_ORDER_ICS && All.Ti_Current == 0 && RestartFlag == 0) {return;}
    if(gpu_gravtree_promote_old_acceleration()) {return;}
    if(gpu_refresh_old_acc()) {return;}
    particle_arena::wait_host_ready(particle_arena::fields(particle_arena::FG_GEOM), "refresh_old_acc_host");
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for(int i = 0; i < NumPart; i++) {P[i].OldAcc = P[i].OldAcc_LatestWalk;}
}




#ifdef HERMITE_FOREIGN_SOURCE_TABLE
struct hermite_ghost_entry *HermiteGhostTab = NULL;   /* the table for the current Hermite pass; NULL outside one */
int NHermiteGhost = 0;
/* Storage behind the table (SharedSpace, read by both walks): kept across passes and grown only when the global
 * count of Hermite-type particles exceeds its capacity, so a pass normally allocates nothing. */
static struct hermite_ghost_entry *HermiteGhostStore = NULL;
static int HermiteGhostCapacity = 0;

/* This rank's Hermite-type particles, listed where every particle is visited anyway -- each gravity tree build and each
 * re-sequencing under a standing tree -- so a Hermite pass reads only these and never scans the particles. A particle created since the build is
 * not in any other rank's imported tree, so nobody looks it up; one removed since has zero mass and is skipped. */
static std::vector<int> HermiteLocalSources;
void hermite_local_sources_rebuild(void)
{
    HermiteLocalSources.clear();
    if(NTask <= 1) {return;}   /* a single rank imports no foreign leaves, so the table is never built */
    for(int i = 0; i < NumPart; i++) {if(((1 << P[i].Type) & HERMITE_INTEGRATION) && P[i].Mass > 0) {HermiteLocalSources.push_back(i);}}
}

/* Host buffers of the table build, reused from pass to pass. HermiteGhostOrder[k] is the gathered entry that
 * goes to table slot k (ascending ID): reused while the count is unchanged and the result is still sorted, which
 * holds between tree builds unless a listed particle drops out; otherwise rebuilt. */
static std::vector<struct hermite_ghost_entry> HermiteGhostMine, HermiteGhostGathered;
static std::vector<int> HermiteGhostCounts, HermiteGhostDispls, HermiteGhostOrder;

/* Gather every rank's Hermite-type particles at the state a local walk would read them in this pass
 * (see hermite_ghost_entry). Only on a Hermite pass with more than one rank: a single rank has no
 * foreign leaves. */
static void hermite_ghost_table_build(void)
{
    HermiteGhostTab = NULL; NHermiteGhost = 0;
    if(!HermiteOnlyFlag || NTask <= 1) {return;}
    const struct DriftKickTableView tables = drift_kick_table_view_host();
    std::vector<struct hermite_ghost_entry> &mine = HermiteGhostMine;
    mine.clear();
    for(int i : HermiteLocalSources)
    {
        if(i >= NumPart || !((1 << P[i].Type) & HERMITE_INTEGRATION) || P[i].Mass <= 0) {continue;}
        struct hermite_ghost_entry e; e.id = P[i].ID;
        Vec3<double> pos = P[i].Pos, vel = P[i].Vel;
        if(P[i].Ti_current < All.Ti_Current)
        {
            struct particle_motion_prediction motion(P, CellP, i);
            predict_particle_motion(motion, All.Ti_Current, &tables);
            pos = motion.pos_; vel = motion.vel_;
        }
        if(hermite_source_needs_prediction(i, P, HermiteWalk)) {hermite_predict_source_state(i, P, HermiteWalk, &HermiteWalkTables, pos, vel);}
        e.pos = pos; e.vel = vel;
        mine.push_back(e);
    }
    const int esz = (int) sizeof(struct hermite_ghost_entry);
    int n_local = (int) mine.size();
    std::vector<int> &counts = HermiteGhostCounts, &displs = HermiteGhostDispls;
    counts.resize(NTask); displs.resize(NTask);
    MPI_Allgather(&n_local, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    int n_tot = 0;
    for(int t = 0; t < NTask; t++) {displs[t] = n_tot * esz; n_tot += counts[t]; counts[t] *= esz;}
    if(n_tot == 0) {return;}
    if(n_tot > HermiteGhostCapacity)   /* n_tot is global, so every rank grows on the same pass */
    {
        const int capacity = n_tot + n_tot / 2;   /* headroom, so a run that keeps forming sinks does not regrow at each new count */
        struct hermite_ghost_entry *grown = (struct hermite_ghost_entry *) gpu_tree_alloc_bytes((size_t) capacity * esz, "hermite_ghost_table");
        int ok = (grown != NULL), all_ok = 0;
        MPI_Allreduce(&ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        if(!all_ok)   /* every rank stops here together, rather than one rank missing the exchange below */
        {
            if(grown) {gpu_tree_free_bytes(grown);}
            endrun(90000099); return;
        }
        if(HermiteGhostStore) {gpu_tree_free_bytes(HermiteGhostStore);}
        HermiteGhostStore = grown; HermiteGhostCapacity = capacity;
    }
    std::vector<struct hermite_ghost_entry> &gathered = HermiteGhostGathered;
    gathered.resize(n_tot);
    MPI_Allgatherv(mine.data(), n_local * esz, MPI_BYTE, gathered.data(), counts.data(), displs.data(), MPI_BYTE, MPI_COMM_WORLD);
    HermiteGhostTab = HermiteGhostStore;
    std::vector<int> &order = HermiteGhostOrder;
    int sorted = ((int) order.size() == n_tot);
    for(int k = 0; sorted && k < n_tot; k++)
    {
        HermiteGhostTab[k] = gathered[order[k]];
        if(k > 0 && HermiteGhostTab[k].id < HermiteGhostTab[k-1].id) {sorted = 0;}
    }
    if(!sorted)
    {
        order.resize(n_tot);
        for(int k = 0; k < n_tot; k++) {order[k] = k;}
        std::sort(order.begin(), order.end(), [&gathered](int a, int b) {return gathered[a].id < gathered[b].id;});
        for(int k = 0; k < n_tot; k++) {HermiteGhostTab[k] = gathered[order[k]];}
    }
    NHermiteGhost = n_tot;
}

/* End of a Hermite pass: the walks stop using the table; its storage is kept for the next pass. */
static void hermite_ghost_table_close(void)
{
    HermiteGhostTab = NULL; NHermiteGhost = 0;
}

/* At shutdown, before Kokkos is finalized. */
void hermite_ghost_table_release(void)
{
    hermite_ghost_table_close();
    if(HermiteGhostStore) {gpu_tree_free_bytes(HermiteGhostStore);}
    HermiteGhostStore = NULL; HermiteGhostCapacity = 0;
}
#endif

void gravity_tree(bool allow_active_horizon)
{
    gravity_call_count++;
    bool have_prepolled_moments = false;
    int prepolled_moments_stale = 0;
    if(g_grav_moments_prepoll.valid) {
        if(g_grav_moments_prepoll.step == All.NumCurrentTiStep
           && g_grav_moments_prepoll.tick == All.Ti_Current
           && g_grav_moments_prepoll.target_call == gravity_call_count) {
            have_prepolled_moments = true;
            prepolled_moments_stale = g_grav_moments_prepoll.stale_global;
        }
        g_grav_moments_prepoll = {};
    }
    if(gravity_call_count == 1 && ThisTask == 0) {
        /* On a discrete-HBM GPU a small gravity walk is a latency-bound pointer chase (~15 ms for
         * 17 targets at ~4000 interactions each, against < 1 ms on one host core): the paired M13
         * replay forcing it to the device ran walk+wait 127 s against 29 s at the default 1024
         * (+35% total). Warn only; the routing is the configured one. */
        const int grav_host_walk_below = gizmo_gpu_offload_min_count(GPU_OFFLOAD_GRAVITY_WALK);
        if(grav_host_walk_below < 64 && !gizmo_gpu_memory_is_host_coherent()) {
            printf("WARNING: the gravity tree walk goes to the device from %d rank-local active candidates "
                   "(GravityHostWalkBelowActive); on a discrete-HBM GPU walks below ~1024 candidates are latency-bound "
                   "and measured several times slower than the host walk.\n", grav_host_walk_below);
            fflush(stdout);
        }
    }
    /* initialize variables */
    int i, j, iter; i = 0; j = 0; iter = 0;
    double t0, t1, timeall = 0, timetree1 = 0, timetree2 = 0, timewait2 = 0;
    cpu_charge(CPU_MISC, measure_time());

    /* set new softening lengths */
    if(All.ComovingIntegrationOn) {set_softenings();}

    /* Refresh the per-particle ForceSoftening cache for active particles.
     * Single source of truth shared by CPU walk, GPU walk, and tree-build
     * split-scale computation in force_treebuild().  Inputs (KernelRadius,
     * AGS_KernelRadius, tidal_tensor_mag_prev, StarParticleEffectiveSize)
     * are guaranteed valid here: hydro/AGS density already ran earlier in
     * the timestep, set_softenings() above just updated All.ForceSoftening[].
     * Inactive particles retain their cached value from when they were last
     * active -- inputs only mutate during active processing, so the cached
     * value is still correct. */
    const bool defer_softening_fence =
#ifdef SELFGRAVITY_OFF
        false;
#elif defined(HERMITE_INTEGRATION)
        (!HermiteOnlyFlag && !TreeReconstructFlag);
#else
        (!TreeReconstructFlag);
#endif
    if(!gpu_gravtree_refresh_active_softening(defer_softening_fence)) {
        step_materialize_active();
        compute_all_force_softening(0);
    }

#ifdef HERMITE_INTEGRATION
    /* The pass state both walks read.  Refreshed once here, not per target: the active-bin mask
       is a property of the pass, and rebuilding it per target would put a fixed 60-iteration scan
       on every gravity interaction target.  The drift/kick view is only assembled on a Hermite
       pass, since the predictor returns immediately when HermiteOnlyFlag is 0. */
    HermiteWalk = hermite_walk_state_snapshot();
    if(HermiteOnlyFlag) {HermiteWalkTables = drift_kick_table_view_host();}
#ifdef HERMITE_FOREIGN_SOURCE_TABLE
    gpu_gravtree_flush_pending_fence("grav_softening_hermite");
    hermite_ghost_table_build();
#endif
#endif

    /* construct tree if needed */
#ifdef HERMITE_INTEGRATION
    if(!HermiteOnlyFlag)
#endif
    if(TreeReconstructFlag)
    {
        have_prepolled_moments = false;
        gpu_gravtree_flush_pending_fence("grav_softening_rebuild");
        PRINT_STATUS("Tree construction initiated (presently allocated=%g MB)", AllocatedBytes / (1024.0 * 1024.0));
        cpu_charge(CPU_MISC, measure_time());
        /* Materialize ActiveParticleList before rearrange_particle_sequence(1) only when
         * pending creation/conversion counters can bump layout_stamp() without triggering
         * flag_sum != 0 -> reconstruct_timebins() (avoiding stale-layout fatal 7726).
         * Otherwise move_particles/rearrange/refresh_old_acc/force_treebuild do not need
         * host ActiveParticleList when device active IDs are resident. */
        bool rearrange_may_bump_layout = (Gas_split > 0);
#ifdef GALSF
        if(Stars_converted) {rearrange_may_bump_layout = true;}
#endif
#if defined(GRAIN_FLUID) && defined(GRAIN_FLUID_PROMOTION)
        if(Grains_promoted) {rearrange_may_bump_layout = true;}
#endif
        if(rearrange_may_bump_layout) {step_materialize_active();}
        move_particles(All.Ti_Current);
        rearrange_particle_sequence(1);   /* the tree is rebuilt just below */
        refresh_old_acceleration_for_tree_opening();
        gizmo_exit_bad_stop_if_requested("gravtree:before_treebuild"); cpu_charge(CPU_DRIFT, measure_time()); /* sync before we do the treebuild */
        const bool full_horizon = !allow_active_horizon;
        int build_status = force_treebuild_gravity(full_horizon);
        if(build_status == FORCE_TREE_NEEDS_DOMAIN_REBUILD)
        {
            /* A particle has left the extent the domain was built on.  A full decomposition re-measures
             * it, and drifts, wraps and re-lists every particle on the way.  The refinement pass is
             * suppressed: this is a recovery, not the step's merge/split. */
            domain_Decomposition(0, 0, 0, 1, /*prefer_host_rearrange=*/false, /*preserve_work_history=*/true);
            gravity_clear_pending_motion_bounds();   /* noted against the top tree just replaced */
            build_status = force_treebuild_gravity(full_horizon);
            if(build_status == FORCE_TREE_NEEDS_DOMAIN_REBUILD) {endrun(91572);}
        }
        if(build_status == FORCE_TREE_NEEDS_OWNERSHIP_RESTORE)
        {
            /* Particles have drifted into top-leaves other ranks own, and the standing tree cannot
             * say where they were attached -- either because there is none, or because it could not
             * place them -- so the decomposition in place cannot carry this build.  A repartition
             * hands each particle back to the rank whose top-leaf it now sits in, after which the
             * ordinary build has nothing to retain.  The refinement pass is suppressed: this is a
             * recovery, not the step's merge/split, and running it here would refine twice. */
            if(ThisTask == 0) {printf("Tree build: restoring geometric particle ownership before rebuilding.\n"); fflush(stdout);}
            domain_Decomposition_light(0, 0, /*preserve_work_history=*/true);
            const int retry_status = force_treebuild_gravity(full_horizon);
            if(retry_status < 0)
            {
                if(ThisTask == 0) {printf("Tree build still failed (status %d) after restoring particle ownership. Stopping.\n", retry_status); fflush(stdout);}
                endrun(91566);
                gizmo_exit_bad_stop_if_requested("gravtree:treebuild_retry");   /* the gravity walk below reads this tree */
            }
        }
        /* The tree just built is current by construction: the build set every
         * node's Ti_current to All.Ti_Current and refilled the whole SoA mirror,
         * local and foreign, from those nodes.  Record that here, at the call
         * site that KNOWS this is the main step tree, rather than inside
         * force_treebuild -- which is also used to build group-local and subset
         * trees whose geometry must never be certified for the step's device
         * consumers.  The full-drift test is the remaining precondition: it is
         * what makes the node geometry describe this time rather than merely
         * being freshly written, and move_particles above drifts only the active
         * set.  Absent that proof nothing is recorded and consumers fall back to
         * the host, which is correct but slower -- never wrong.
         * Recorded AFTER the bad-stop drain below: force_treebuild can request a
         * controlled stop during GPU finalize / LET / pseudo handling and still
         * return, and a tree whose build asked to stop must never be recorded as
         * current -- not even for the few statements before the poll exits. */
        gizmo_exit_bad_stop_if_requested("gravtree:after_treebuild"); cpu_charge(CPU_TREEBUILD, measure_time()); /* and sync after treebuild as well */
        if(gizmo_full_drift_ti() == All.Ti_Current) {gpu_gravity_tree_mark_born_current(All.Ti_Current);}
        report_memory_ledger_on_growth("post-treebuild");  /* after force_treebuild (LET exchange ran); rebuild-only all-rank boundary */
        TreeReconstructFlag = 0;
        TreeMomentsStaleFlag = 0;
        /* TreeReconstructFlag and HermiteOnlyFlag are identical across all ranks here,
         * so every rank just cleared TreeMomentsStaleFlag; skip the guaranteed-zero Allreduce below. */
        have_prepolled_moments = true;
        prepolled_moments_stale = 0;
        TypePresenceMaskTrusted = 1;   /* the build recomputed the per-node type bits exactly */
        All.NumForcesSinceLastTreeBuild = 0;   /* the counter this build answers */
        PRINT_STATUS(" ..Tree construction done.");
    }

    /* Refresh the node moments where a site has asked for it (a sink formed, a sink run down to its relic mass). This must run
       before any gravity evaluation, Hermite passes included. The refresh is a pass over every node, so it is asked for
       only where a change cannot wait for the next build. Otherwise the node moments are left stale between builds ON
       PURPOSE -- after ordinary star formation, sink swallows and spawns -- a deliberate choice, not an oversight: a new star's luminosity keys off its
       age, which is zero at formation, so it is not yet meaningful; an immediate refresh would make the local tree
       disagree with the tree exported to other ranks (rebuilt only at full builds) whenever a luminosity changes, i.e.
       every step; the finite-time staleness smooths the early-age fluctuations of close sources, which an immediate
       refresh turns into opening-criterion noise and, in past experiments, larger force errors; and it would put an
       all-node pass on the smallest steps. A build is forced once insertions pass 1% of the particles. */
    {
        int TreeMomentsStaleFlag_global = 0;
        if(have_prepolled_moments) {
            TreeMomentsStaleFlag_global = prepolled_moments_stale;
        } else {
            MPI_Allreduce(&TreeMomentsStaleFlag, &TreeMomentsStaleFlag_global, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        }
        if(TreeMomentsStaleFlag_global)
        {
            gpu_gravtree_flush_pending_fence("grav_softening_moments");
            cpu_charge(CPU_MISC, measure_time());
            force_refresh_node_moments();
            let_note_moments_refreshed_ex(TreeMomentsStaleFlag);
            gizmo_exit_bad_stop_if_requested("gravtree:after_refresh_moments"); /* drain refresh bad-stop before any gravity walk */
            cpu_charge(CPU_TREEBUILD, measure_time());
            TreeMomentsStaleFlag = 0;
            TypePresenceMaskTrusted = 1;   /* the refresh recomputed the per-node type bits exactly */
        }
    }
    /* Fold any deferred foreign shortfall-patch kicks once All.Ti_Current advances past their kick tick. */
    let_fold_deferred_patch_kicks(All.Ti_Current);

    cpu_charge(CPU_TREEMISC, measure_time()); t0 = my_second(); double child0_span = CPU_ChildCharged;
#ifndef SELFGRAVITY_OFF
    /* allocate buffers to arrange communication */
    PRINT_STATUS(" ..Begin tree force. (presently allocated=%g MB)", AllocatedBytes / (1024.0 * 1024.0));
    /* These two tables only RECORD targets whose gravity the locally-built tree cannot supply:
     * the MPI export round-trip is retired (gravity runs on the target-owning rank via the GPU
     * pre-pass and the locally-essential tree), so nothing here is ever sent, and a single entry
     * is enough to stop the run below. They are therefore held to a fixed small capacity rather
     * than to the communication chunk size, which used to reserve ~100 MB per rank on every
     * gravity call for something a healthy run never writes to at all. */
    All.BunchSize = GRAVITY_LET_DETECTOR_ENTRIES;
    DataIndexTable = (struct data_index *) mymalloc("DataIndexTable", All.BunchSize * sizeof(struct data_index));
    DataNodeList = (struct data_nodelist *) mymalloc("DataNodeList", All.BunchSize * sizeof(struct data_nodelist));
    int k, ewald_max, ndone, ndone_flag, place, recvTask; double tstart, tend, ax, ay, az; MPI_Status status;
    Ewaldcount = 0; Costtotal = 0; N_nodesinlist = 0; ewald_max=0;
#if defined(BOX_PERIODIC) && !defined(GRAVITY_NOT_PERIODIC) && !defined(PMGRID)
    ewald_max = 1; /* the tree-code will need to iterate to perform the periodic boundary condition corrections */
#endif


    /* Decide which particles need a new tree force BEFORE any walk runs, ONCE for the whole call,
       and let every consumer read that one answer. The walk MUTATES the inputs -- it writes
       Min_Sink_FeedbackTime, which needs_new_treeforce() compares against -- so asking again after a
       walk can give a different answer for the same particle. Three things ask: the walk dispatchers
       (via gravity_treewalk_candidate_prewalk), and the finalization loop below, which must take the
       jerk-skip path for exactly the particles the walk skipped. If they disagree, a particle the
       walk computed raw is finalized as though it carried a previous step's G-multiplied values, or
       one the walk never touched is multiplied by G a second time.
       The walk asks more than once per call in two ways that are both real: the Ewald-correction
       pass re-selects after the primary pass has already written those fields, and an import repair
       redoes both passes. */
    StepActiveDeviceView receipt_view;
#ifdef HERMITE_INTEGRATION
    if(!HermiteOnlyFlag) {step_borrow_active_device(receipt_view);}
#else
    step_borrow_active_device(receipt_view);
#endif
    gpu_gravtree_begin_active_receipt(receipt_view);

    /* Import-completeness repair.  The import is pruned when the tree is built, against where the
     * particles were then; the target positions and node centres it was pruned against keep moving
     * while the tree is reused, so a walk can come to resolve structure the import no longer
     * carries.  That cannot be frozen the way the opening scale can -- it is the physical support
     * of the force law, not an estimator -- so it is detected and repaired instead: rebuild the
     * tree and its import against the current positions, and redo this evaluation against them.
     *
     * The whole Ewald_iter loop is redone, in order, because the primary walk ASSIGNS its outputs
     * (so the redo is its own reset) while the Ewald correction ADDS to them, and both run before
     * the finalization below mutates GravAccel in place.
     *
     * ONE repair.  A shortfall that survives a rebuild against current positions is not the tree
     * falling behind the particles, and rebuilding again would not address it. */
    const int gravity_let_repair_max = 1;
    int gravity_let_repair_attempts = 0;
    const int gravity_let_patch_max = 6;
    int gravity_let_patch_attempts = 0;
    /* Each committed walk adds to its target's GravWork and may lower its MinGravWorkBin
     * (gravity_record_walk_work). Keep the values this call started from, so an import repair that
     * redoes the walks puts both back instead of also counting the abandoned pass. On discrete HBM,
     * the unified prewalk kernel captures frozen candidacy + GravWork + MinGravWorkBin (+ optional
     * feedback/stellar snapshots) into persistent device slabs with zero D2H copy and zero fence;
     * host vectors stay empty and are materialized ONLY on rare LET patch/repair retries. */
    const int n_active_list = step_active_iteration_count();
    std::vector<float> grav_work_at_call_start;
    std::vector<signed char> grav_work_bin_at_call_start;
#if defined(ADAPTIVE_TREEFORCE_UPDATE) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
    std::vector<MyFloat> feedback_time_at_call_start;
#endif
#ifdef STELLAR_DILATION_LOCAL_FRAME
    std::vector<MyFloat> stellar_r_at_call_start;
    std::vector<MyFloat> stellar_cand_at_call_start;
#endif
    bool prewalk_work_device_only = false;
    auto ensure_host_prewalk_snapshots = [&]() {
        gravity_frozen_require_host();
        if(!prewalk_work_device_only) {return;}
        grav_work_at_call_start.resize((size_t) n_active_list);
        grav_work_bin_at_call_start.resize((size_t) n_active_list);
#if defined(ADAPTIVE_TREEFORCE_UPDATE) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
        feedback_time_at_call_start.resize((size_t) n_active_list);
#endif
#ifdef STELLAR_DILATION_LOCAL_FRAME
        stellar_r_at_call_start.resize((size_t) n_active_list);
        stellar_cand_at_call_start.resize((size_t) n_active_list);
#endif
        if(n_active_list > 0 && !gpu_gravtree_materialize_work_host(
                grav_work_at_call_start.data(), grav_work_bin_at_call_start.data(),
#if defined(ADAPTIVE_TREEFORCE_UPDATE) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
                feedback_time_at_call_start.data(),
#else
                NULL,
#endif
#ifdef STELLAR_DILATION_LOCAL_FRAME
                stellar_r_at_call_start.data(), stellar_cand_at_call_start.data(),
#else
                NULL, NULL,
#endif
                n_active_list)) {
            gizmo_fatal_hard_exit_reviewed(90009001,
                "gravity_tree: failed to materialize device-only prewalk work snapshots",
                __FILE__, __LINE__, __FUNCTION__);
        }
        prewalk_work_device_only = false;
    };

    const bool unified_resident_prewalk =
#ifdef HERMITE_INTEGRATION
        !HermiteOnlyFlag &&
#endif
        receipt_view.ids && receipt_view.count == n_active_list && receipt_view.is_discrete_device()
        && gpu_gravtree_prewalk_init_resident(
               n_active_list,
#ifdef HERMITE_INTEGRATION
               HermiteOnlyFlag ? 1 : 0,
#else
               0,
#endif
#ifdef ADAPTIVE_TREEFORCE_UPDATE
               1,
#else
               0,
#endif
               1,
#if defined(ADAPTIVE_TREEFORCE_UPDATE) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
               1,
#else
               0,
#endif
#ifdef STELLAR_DILATION_LOCAL_FRAME
               1
#else
               0
#endif
           ) != 0;

    if(unified_resident_prewalk) {
#ifdef ADAPTIVE_TREEFORCE_UPDATE
        gravity_mark_frozen_device_only(receipt_view, n_active_list);
#endif
        prewalk_work_device_only = (n_active_list > 0);
    } else {
#ifdef ADAPTIVE_TREEFORCE_UPDATE
        gravity_freeze_treeforce_candidates();
#endif
        grav_work_at_call_start.resize((size_t) n_active_list);
        grav_work_bin_at_call_start.resize((size_t) n_active_list);
#if defined(ADAPTIVE_TREEFORCE_UPDATE) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
        feedback_time_at_call_start.resize((size_t) n_active_list);
#endif
#ifdef STELLAR_DILATION_LOCAL_FRAME
        stellar_r_at_call_start.resize((size_t) n_active_list);
        stellar_cand_at_call_start.resize((size_t) n_active_list);
#endif
        StepActiveDeviceView prewalk_active;
        const bool prewalk_resident = step_borrow_active_device(prewalk_active) && prewalk_active.count == n_active_list;
        if(!prewalk_resident) {
            OTH_CONTROL_SITE(GravityPrewalkHostIds);
            step_materialize_active();
        }
        const int prewalk_gpu_ok = gpu_gravtree_prewalk_init(
            prewalk_resident ? NULL : ActiveParticleList.data(), n_active_list,
#ifdef HERMITE_INTEGRATION
            HermiteOnlyFlag ? 1 : 0,
#else
            0,
#endif
            NULL,
            grav_work_at_call_start.data(), grav_work_bin_at_call_start.data(),
#if defined(ADAPTIVE_TREEFORCE_UPDATE) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
            feedback_time_at_call_start.data(),
#else
            NULL,
#endif
#ifdef STELLAR_DILATION_LOCAL_FRAME
            stellar_r_at_call_start.data(), stellar_cand_at_call_start.data()
#else
            NULL, NULL
#endif
        );
        if(!prewalk_gpu_ok) {
            gpu_gravtree_flush_pending_fence("grav_softening_prewalk_host");
            if(prewalk_resident) {
                OTH_CONTROL_SITE(GravityPrewalkHostIds);
                step_materialize_active();
            }
#ifdef _OPENMP
            const int use_omp_grav_init = gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) n_active_list);
            #pragma omp parallel for schedule(static) if(use_omp_grav_init)
#endif
            for(int ii = 0; ii < n_active_list; ii++) {
                const int idx = ActiveParticleList[ii];
                grav_work_at_call_start[ii] = P[idx].GravWork;
                grav_work_bin_at_call_start[ii] = P[idx].MinGravWorkBin;
            }
#if defined(ADAPTIVE_TREEFORCE_UPDATE) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if(use_omp_grav_init)
#endif
            for(int ii = 0; ii < n_active_list; ii++) {feedback_time_at_call_start[ii] = P[ActiveParticleList[ii]].Min_Sink_FeedbackTime;}
#endif
#ifdef STELLAR_DILATION_LOCAL_FRAME
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if(use_omp_grav_init)
#endif
            for(int ii = 0; ii < n_active_list; ii++) {
                const int idx = ActiveParticleList[ii];
                stellar_r_at_call_start[ii] = P[idx].StellarDilationRadius;
                stellar_cand_at_call_start[ii] = P[idx].StellarDilationCandidate;
            }
#endif
        }
    }
    gravity_last_ninter_prepare(NumPart);
    bool grav_walk_retried = false;
    long long fused_shortfall_total[3] = {0, 0, 0};
    bool have_fused_shortfall = false;
    bool used_host_walk_this_pass = false;
    bool pass_gpu_walk_ok = false;
gravity_walk_attempt:
    have_fused_shortfall = false;
    used_host_walk_this_pass = false;
    pass_gpu_walk_ok = false;
#ifdef GRAVTREE_STELLAR_SOURCE_CACHE
    force_treewalk_begin_stellar_source_cache();
#endif

    /* begin main communication and tree-walk loop. note the ewald-iter terms here allow for multiple iterations for periodic-tree corrections if needed */
    for(Ewald_iter = 0; Ewald_iter <= ewald_max; Ewald_iter++)
    {
        NextParticle = 0;	/* begin with this index */
        GravPrimaryCandPos = NULL;
        StepActiveDeviceView walk_active;
        const bool walk_resident = (Ewald_iter == 0) && step_borrow_active_device(walk_active);
        /* P1-4: gpu_gravtree_has_resident_frozen(walk_active) also catches LET patches where the
         * receipt was ended even though grav_walk_retried is only set on full repairs.
         * Under HERMITE_INTEGRATION, restrict to normal (!HermiteOnlyFlag) passes. */
        const bool defer_processed_zero =
#ifdef HERMITE_INTEGRATION
            !HermiteOnlyFlag &&
#endif
            walk_resident && !grav_walk_retried && gpu_gravtree_has_resident_frozen(walk_active);
        int processed_zeroed = 0;
        if(!defer_processed_zero) {
            step_materialize_active();
            GravPrimaryLoopLen = (int) ActiveParticleList.size();
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) ActiveParticleList.size()))
#endif
            for(size_t ii = 0; ii < ActiveParticleList.size(); ii++) {ProcessedFlag[ActiveParticleList[ii]] = 0;}
            processed_zeroed = 1;
        } else {
            GravPrimaryLoopLen = walk_active.count;
        }
        GravPrimaryCandidatesPrewalked = false;
        BufferCollisionFlag = 0; /* set to zero before operations begin */

        /* Speculative GPU pre-pass: walks the local tree on GPU for each
         * active particle; on success, writes GravAccel and marks
         * ProcessedFlag so the CPU primary loop below skips it.
         * On pseudo-particle hit, leaves the particle untouched for the
         * CPU loop + MPI export machinery to handle unchanged. Ewald_iter
         * splits primary (==0) vs Ewald-correction (==1) walks; both are
         * active on all Kokkos builds. */
        /* Time the device walk.  It is the primary work of this routine and it sat outside every
         * timer: the published work-load balance reduces timetree1, which brackets only the CPU
         * leftover loop below, so on an accelerated build it reported milliseconds for a walk
         * costing seconds -- and, far worse, a reassuring balance figure for the most imbalanced
         * phase in the run.  The two accumulators already mean "primary walk" and "Ewald-correction
         * walk"; this gives them their real contents, so work-load balance and rel1to2 describe the
         * walk that actually happened on both accelerated and host-only builds. */
        tstart = my_second();
        int host_candidates = 0;   /* the Ewald-correction walk takes every target alone, so its host loop needs no packets */
        int gpu_walk_succeeded = 0;
        if(Ewald_iter == 0) {
            gpu_walk_succeeded = gpu_gravtree_walk_primary(&host_candidates, walk_resident ? &walk_active : nullptr, &processed_zeroed);
            gpu_gravtree_s3_node_finish();
            pass_gpu_walk_ok = (host_candidates == 0);
        } else {
            gravity_frozen_require_host();
            gpu_ewald_walk_primary();
        }
        tend = my_second();
        const double dt_grav_primary_dispatch = timediff(tstart, tend);
        if(Ewald_iter == 0) {timetree1 += dt_grav_primary_dispatch;}
        else                {timetree2 += dt_grav_primary_dispatch;}
        if(Ewald_iter == 0 && host_candidates == 0) {
            gizmo_particle_storage_note_consumer_time(1, dt_grav_primary_dispatch);
        }
        if(Ewald_iter == 0) {
            if(host_candidates == 0) {
                /* Device walk completed all candidates or candidacy skipped every active particle;
                 * skip the host OpenMP loop while still reaching the collective MPI_Allreduce below. */
                GravPrimaryCandPos = NULL;
                GravPrimaryLoopLen = 0;
                NextParticle = 0;
            } else {
                gpu_gravtree_flush_pending_fence("grav_softening_host_walk");
                /* P0-1: materialize host frozen candidacy BEFORE entering any host OpenMP loop. */
                gravity_frozen_require_host();
                if(defer_processed_zero) {
                    step_materialize_active();
                    if(!processed_zeroed && gpu_walk_succeeded == 0) {
#ifdef _OPENMP
                        #pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) ActiveParticleList.size()))
#endif
                        for(size_t ii = 0; ii < ActiveParticleList.size(); ii++) {ProcessedFlag[ActiveParticleList[ii]] = 0;}
                        processed_zeroed = 1;
                    }
                }
                const int *cand_pos = NULL;
                const int cand_n = gpu_gravtree_host_candidates(&cand_pos);
                if(cand_pos && cand_n == host_candidates) {
                    GravPrimaryCandPos = cand_pos;
                    GravPrimaryLoopLen = cand_n;
                    GravPrimaryCandidatesPrewalked = true;
                }
            }
        }
        if(GravPrimaryLoopLen > 0) {gravity_walk_workspace_allocate(host_candidates);}
        if(Ewald_iter > 0 || (host_candidates > 0 && let_foreign_aos_is_lazy()
                              && (!gpu_gravity_tree_soa() || gpu_gravity_tree_slabs_are_raw_ipc()))) {
            if(let_ensure_foreign_aos_materialized() != 0) {NextParticle = GravPrimaryLoopLen;}
        }
        do /* primary point-element loop */
        {
            iter++;
            BufferFullFlag = 0; Nexport = 0; tstart = my_second();

            /* The compact gravity view covers both local and imported nodes.
             * Lease the canonical node arrays before entering OpenMP when that
             * view is unavailable or the primary walk needs AoS dust mass. */
            bool have_host_node_view = grav_host_tree_view_if_ready() != nullptr;
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
            if(Ewald_iter == 0) {have_host_node_view = false;}
#endif
            if(NextParticle < GravPrimaryLoopLen && !have_host_node_view &&
               (!gpu_gravity_tree_ensure_host_aos("gravtree_host_walk") ||
                (gpu_gravity_tree_slabs_are_raw_ipc() && let_foreign_aos_is_lazy() &&
                 let_ensure_foreign_aos_materialized() != 0))) {
                NextParticle = GravPrimaryLoopLen;
            }
            if(NextParticle < GravPrimaryLoopLen) {
                used_host_walk_this_pass = true;
                gpu_gravtree_flush_pending_fence("grav_softening_host_loop");
                /* Both host walks can read the coherent shadow and compact host-DRAM gravity mirror before any leaf is drifted. */
                host_walk_shadow_ensure_built();
                int ght_cands = host_candidates;
                if(Ewald_iter != 0) {
                    ght_cands = 0;
                    for(int q = NextParticle; q < GravPrimaryLoopLen; q++) {
                        const int active_pos = GravPrimaryCandPos ? GravPrimaryCandPos[q] : q;
                        const int pi = ActiveParticleList[active_pos];
                        if(!ProcessedFlag[pi] && gravity_treewalk_candidate_prewalk(pi, active_pos)) {
                            ght_cands++;
                            if(ght_cands >= 32) {break;}
                        }
                    }
                }
                grav_host_tree_ensure_built(ght_cands);
                /* In a GR build where drift can change Mass, the exception's Mass test
                 * must be serialized with those writes. GR currently disables self-gravity. */
#if defined(_OPENMP) && !(defined(GENERAL_RELATIVITY) && defined(GR_DRIFT_REINVERTS) && \
                         (defined(HYDRO_MESHLESS_FINITE_VOLUME) || defined(GR_TEST_PARTICLE)))
#pragma omp parallel
#endif
                {
#ifdef _OPENMP
                    int mainthreadid = omp_get_thread_num();
#else
                    int mainthreadid = 0;
#endif
                    gravity_primary_loop(&mainthreadid);	/* do local particles and prepare export list */
                }
            }
            tend = my_second();
            const double dt_grav_host_walk = timediff(tstart, tend);
            timetree1 += dt_grav_host_walk;
            if(host_candidates > 0) {gizmo_particle_storage_note_consumer_time(0, dt_grav_host_walk);}

            /* ============================================================
             * CPU gravity export round-trip is RETIRED.
             * ------------------------------------------------------------
             * The GPU pre-pass + Locally Essential Tree supply all
             * foreign-rank gravity on the target-owning rank, so the legacy
             * MPI export round-trip (compaction, MPI_Alltoall/Sendrecv,
             * imported-particle walk, scatter-back) and its gravdata_in/out
             * buffers are fully removed.  What survives is a DETECTOR:
             * DataIndexTable/DataNodeList are no longer shipped -- the tree
             * walk only records LET-incompleteness into Nexport.
             *
             * If Nexport > 0 a particle's gravity is not covered by LET, and
             * we request a graceful controlled-stop here (drained at the
             * all-rank poll below, no retry, no new collective).  It is not a
             * capacity shortfall: an import too large for the foreign-node
             * index range is reported by the exchange, which raises the range
             * and rebuilds before this walk runs.
             * ============================================================ */
            /* Import completeness is NOT resolved here.  Every walk of this pass records into one
             * ledger; whether the shortfall is repairable is a collective question, so it is
             * reduced across ranks and answered once after the pass, below the Ewald_iter loop. */

            if(Nexport > 0) {
                printf("The locally essential tree did not cover the gravity of %ld particles on rank %d. Stopping.\n", Nexport, ThisTask);
                fflush(stdout);
                /* Graceful soft-stop: the export round-trip is retired, so we cannot service
                 * these particles -- but the same loop iteration reaches the all-rank
                 * MPI_Allreduce + gizmo_exit_bad_stop_if_requested poll below, which drains
                 * this flag cleanly (no retry, no new collective). */
                gizmo_request_controlled_stop(914040, "gravtree: the locally essential tree did not cover some targets' gravity", __FILE__, __LINE__, __FUNCTION__);
            }

            /* Export-back loop is retired under GPU offload, so the arena
             * is not invalidated by host-side P[] writes here.
             * There is no gpu_particles_arena_invalidate() call at this point:
             * the arena is coherent here (gpu_gravtree_walk_primary invalidates
             * internally if its host scatter happens). A redundant
             * double-invalidate would cost nothing but blocks fast-path
             * acquires after the arena refresh, so it is intentionally absent.
             *
             * If a pre-acquire host mutation ever makes the arena stale at this
             * point, the GIZMO_GPU_ARENA_DEBUG=1 byte-compare guard will abort
             * with the site name -- rely on that trip wire instead of a
             * cargo-cult invalidate. */
            if(NextParticle >= GravPrimaryLoopLen) {ndone_flag = 1;} else {ndone_flag = 0;} /* figure out if we are done with the particular active set here */
            gizmo_stop_poll_local_drains();
            const long long shortfall_local = gravity_incomplete_import_count();
            const long long unshippable_local = gravity_unshippable_import_count();
            long long red_loc[5] = {
                (long long) ndone_flag,
                (gizmo_controlled_stop_local_reason() != NULL) ? 1LL : 0LL,
                shortfall_local,
                (shortfall_local > 0) ? 1LL : 0LL,
                unshippable_local
            };
            long long red_glob[5] = {0, 0, 0, 0, 0};
            tstart = my_second();
            MPI_Allreduce(red_loc, red_glob, 5, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD); /* reduce completion, stop vote, and import shortfall tally together */
            tend = my_second(); timewait2 += timediff(tstart, tend);
            if(red_glob[1] > 0) {
                gizmo_exit_bad_stop_if_requested("gravtree:tree_export_loop"); /* drain a buffer-too-small bad-stop here instead of retrying the export with zero progress */
            }
            ndone = (int) red_glob[0];
            if(ndone >= NTask && Ewald_iter == ewald_max) {
                fused_shortfall_total[0] = red_glob[2];
                fused_shortfall_total[1] = red_glob[3];
                fused_shortfall_total[2] = red_glob[4];
                have_fused_shortfall = true;
            }
        }
        while(ndone < NTask);
        gravity_walk_workspace_free();
    } /* Ewald_iter */

    /* Resolve this pass's import completeness.  Every rank left the loop above only once all of
     * them were done, so they arrive here together and reduce the same question; the decision is
     * taken from the reduced value alone, so every rank takes the same branch and the rebuild
     * below stays collective. */
    {
        long long total[3] = {0, 0, 0};
        if(have_fused_shortfall) {
            total[0] = fused_shortfall_total[0];
            total[1] = fused_shortfall_total[1];
            total[2] = fused_shortfall_total[2];
        } else {
            long long shortfall_local = gravity_incomplete_import_count();
            long long unshippable_local = gravity_unshippable_import_count();
            long long tally[3] = {shortfall_local, (shortfall_local > 0) ? 1 : 0, unshippable_local};
            MPI_Allreduce(tally, total, 3, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        }
        static long long s_sf_subset_replays = 0;
        static long long s_sf_subset_targets = 0;
        static long long s_sf_subset_fallbacks = 0;
        while(total[0] > 0 && total[2] == 0 && gravity_let_repair_attempts == 0
              && gravity_let_patch_attempts < gravity_let_patch_max)
        {
            const double t_patch_start = my_second();
            const double child0_patch = CPU_ChildCharged;
            int n_sf_local = 0;
            int local_can_subset = (
#ifdef HERMITE_INTEGRATION
                !HermiteOnlyFlag &&
#endif
                ewald_max == 0 && !used_host_walk_this_pass && pass_gpu_walk_ok
                && gpu_gravtree_shortfall_replay_ready(&n_sf_local)) ? 1 : 0;
            int global_can_subset = 0;
            MPI_Allreduce(&local_can_subset, &global_can_subset, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
            gpu_gravtree_pin_active_receipt(global_can_subset != 0);
            long long patched_nodes = 0, patched_roots = 0;
            const int patched_ok = let_patch_shortfalls(&patched_nodes, &patched_roots);
            if(!patched_ok)
            {
                gpu_gravtree_pin_active_receipt(false);
                break;
            }
            gravity_let_patch_attempts++;
            if(global_can_subset)
            {
                /* Charge LET patch time before launching the targeted GPU subset replay. */
                cpu_charge_child(CPU_TREEBUILD, cpu_minus_children(timediff(t_patch_start, my_second()), child0_patch));
                StepActiveDeviceView sf_view;
                double cost_delta = 0.0;
                int sub_host_candidates = 0;
                const bool prep_ok = gpu_gravtree_prepare_shortfall_replay(&sf_view, &cost_delta);
                gravity_clear_incomplete_import();
                if(prep_ok)
                {
                    Costtotal -= cost_delta;
                    if(Costtotal < 0.0) {Costtotal = 0.0;}
                    const double t_sub = my_second();
                    Ewald_iter = 0;
                    gpu_gravtree_walk_shortfall_subset(&sub_host_candidates, &sf_view);
                    timetree1 += timediff(t_sub, my_second());
                }
                else
                {
                    sub_host_candidates = 1;
                }
                gpu_gravtree_pin_active_receipt(false);
                const long long sub_sf_local = gravity_incomplete_import_count();
                const long long sub_unship_local = gravity_unshippable_import_count();
                long long sub_red[5] = {
                    (long long) sub_host_candidates,
                    sub_sf_local,
                    (sub_sf_local > 0) ? 1LL : 0LL,
                    sub_unship_local,
                    (long long) n_sf_local
                };
                long long sub_glob[5] = {0, 0, 0, 0, 0};
                const double t_sub_wait = my_second();
                MPI_Allreduce(sub_red, sub_glob, 5, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
                timewait2 += timediff(t_sub_wait, my_second());
                if(sub_glob[0] == 0)
                {
                    s_sf_subset_replays++;
                    s_sf_subset_targets += sub_glob[4];
                    if(ThisTask == 0)
                    {
                        printf("LET targeted patch (%d/%d): patched %lld truncated node(s) (%lld encounter(s)) across %lld of %d ranks in place (+%lld imported nodes; subset_replay=%lld targets, cum=%lld/%lld fb=%lld).\n",
                               gravity_let_patch_attempts, gravity_let_patch_max, patched_roots, total[0], total[1], NTask, patched_nodes,
                               sub_glob[4], s_sf_subset_replays, s_sf_subset_targets, s_sf_subset_fallbacks);
                        fflush(stdout);
                    }
                    total[0] = sub_glob[1];
                    total[1] = sub_glob[2];
                    total[2] = sub_glob[3];
                    continue;
                }
                /* Rare collective fallback if any rank could not complete subset replay on GPU. */
                s_sf_subset_fallbacks++;
                ensure_host_prewalk_snapshots();
                gpu_gravtree_end_active_receipt();
                if(ThisTask == 0)
                {
                    printf("LET targeted patch (%d/%d): subset replay fallback (host_cand=%lld); redoing full active pass.\n",
                           gravity_let_patch_attempts, gravity_let_patch_max, sub_glob[0]);
                    fflush(stdout);
                }
                gravity_clear_incomplete_import();
                Costtotal = 0; Ewaldcount = 0; N_nodesinlist = 0;
                step_materialize_active();
                for(size_t ii = 0; ii < ActiveParticleList.size(); ii++) {P[ActiveParticleList[ii]].GravWork = grav_work_at_call_start[ii]; P[ActiveParticleList[ii]].MinGravWorkBin = grav_work_bin_at_call_start[ii];}
#if defined(ADAPTIVE_TREEFORCE_UPDATE) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
                for(size_t ii = 0; ii < ActiveParticleList.size(); ii++) {P[ActiveParticleList[ii]].Min_Sink_FeedbackTime = feedback_time_at_call_start[ii];}
#endif
#ifdef STELLAR_DILATION_LOCAL_FRAME
                for(size_t ii = 0; ii < ActiveParticleList.size(); ii++) {P[ActiveParticleList[ii]].StellarDilationRadius = stellar_r_at_call_start[ii]; P[ActiveParticleList[ii]].StellarDilationCandidate = stellar_cand_at_call_start[ii];}
#endif
                goto gravity_walk_attempt;
            }
            gpu_gravtree_pin_active_receipt(false);
            /* Full active-set replay fallback (CPU/host-routed/Ewald/Hermite/target-cap overflow). */
            ensure_host_prewalk_snapshots();
            gpu_gravtree_end_active_receipt();
            if(ThisTask == 0)
            {
                printf("LET targeted patch (%d/%d): patched %lld truncated node(s) (%lld encounter(s)) across %lld of %d ranks in place (+%lld imported nodes).\n",
                       gravity_let_patch_attempts, gravity_let_patch_max, patched_roots, total[0], total[1], NTask, patched_nodes);
                fflush(stdout);
            }
            gravity_clear_incomplete_import();
            Costtotal = 0; Ewaldcount = 0; N_nodesinlist = 0;
            step_materialize_active();
            for(size_t ii = 0; ii < ActiveParticleList.size(); ii++) {P[ActiveParticleList[ii]].GravWork = grav_work_at_call_start[ii]; P[ActiveParticleList[ii]].MinGravWorkBin = grav_work_bin_at_call_start[ii];}
#if defined(ADAPTIVE_TREEFORCE_UPDATE) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
            for(size_t ii = 0; ii < ActiveParticleList.size(); ii++) {P[ActiveParticleList[ii]].Min_Sink_FeedbackTime = feedback_time_at_call_start[ii];}
#endif
#ifdef STELLAR_DILATION_LOCAL_FRAME
            for(size_t ii = 0; ii < ActiveParticleList.size(); ii++) {P[ActiveParticleList[ii]].StellarDilationRadius = stellar_r_at_call_start[ii]; P[ActiveParticleList[ii]].StellarDilationCandidate = stellar_cand_at_call_start[ii];}
#endif
            cpu_charge_child(CPU_TREEBUILD, cpu_minus_children(timediff(t_patch_start, my_second()), child0_patch));
            goto gravity_walk_attempt;
        }
        if(total[0] > 0)
        {
            /* A shortfall is worth a rebuild only if a rebuild could answer it.  Where the walk
             * opened a subtree the sender never owned, the import is short for a topological
             * reason: the same pack against current positions reaches the same conclusion, so the
             * repair would cost a full tree and exchange and then stop here anyway.  Say so at the
             * first pass instead of at the second. */
            int all_unrepairable = (total[2] >= total[0]);
            int repairing = (gravity_let_repair_attempts < gravity_let_repair_max) && !all_unrepairable;
            /* One line for the whole repair, not one per rank: the decision is collective and every
             * rank that saw a shortfall would otherwise say the same thing about it.  Pick the
             * lowest-numbered rank that actually has an example -- a rank whose shortfall came only
             * from a device walk has a count but nothing to show -- and let it supply the example. */
            char example[256]; example[0] = '\0';
            int have = gravity_incomplete_import_example(example, (int) sizeof(example));
            int pick[2] = {have ? ThisTask : NTask, ThisTask}, chosen[2] = {NTask, 0};
            MPI_Allreduce(pick, chosen, 1, MPI_2INT, MPI_MINLOC, MPI_COMM_WORLD);
            if(chosen[0] < NTask) {MPI_Bcast(example, (int) sizeof(example), MPI_CHAR, chosen[0], MPI_COMM_WORLD);}
            else {example[0] = '\0';}
            if(ThisTask == 0)
            {
                if(repairing) {
                    printf("The gravity walk needed to descend %lld node(s) whose children were not imported, on "
                           "%lld of %d ranks. The import is pruned when the tree is built, against where the particles "
                           "were then, and they have since moved far enough that the walk resolves structure it no "
                           "longer carries.%s%s Rebuilding the tree and redoing this evaluation against it. Frequent "
                           "repairs mean the tree is being reused too long -- lower TreeRebuild_ActiveFraction.\n",
                           total[0], total[1], NTask, example[0] ? " First case: " : "", example);
                } else if(all_unrepairable) {
                    printf("The gravity walk needed to descend %lld node(s) whose children were not imported, "
                           "on %lld of %d ranks, and %lld of them are subtrees the sending rank never owned: every "
                           "child was a pseudo-particle or another rank's foreign node, so no rank could have "
                           "shipped them whole.%s%s Rebuilding reproduces that exactly. "
                           "Reaching this means a target opens a node whose contents live on a third rank, which "
                           "the one-shot import does not express. Stopping.\n",
                           total[0], total[1], NTask, total[2], example[0] ? " First case: " : "", example);
                } else {
                    printf("The gravity walk still needed to descend %lld node(s) whose children were not "
                           "imported, on %lld of %d ranks, after the tree and its import were rebuilt against the "
                           "current particle positions.%s%s That is not the tree falling behind the particles, so "
                           "rebuilding again would not fix it -- the receiver cover, the wire format or the import "
                           "install is not shipping what this walk opens. Stopping.\n",
                           total[0], total[1], NTask, example[0] ? " First case: " : "", example);
                }
                fflush(stdout);
            }
            gravity_clear_incomplete_import();
            if(!repairing)
            {
                /* Drain here rather than letting this fall through.  Every rank reaches this on the
                 * same reduced value, so the poll is symmetric, and the finalization below would
                 * otherwise run its in-place mutation of GravAccel, the potential and the RT fields
                 * over a pass that has just been declared not computable. */
                gizmo_request_controlled_stop(90000087, "gravtree: the imported tree did not carry the structure the walk resolved",
                                              __FILE__, __LINE__, __FUNCTION__);
                gizmo_exit_bad_stop_if_requested("gravtree:let_repair_exhausted");
            }
            else
            {
                const double t_repair_start = my_second();
                const double child0_repair = CPU_ChildCharged;
                gravity_let_repair_attempts++;

                /* The detector tables were allocated after the tree, so they sit above it in the
                 * arena.  force_treebuild frees and reallocates the tree when it has to grow the
                 * node arena or the foreign-node range, and the arena is LIFO -- so hand those two
                 * back first and take them again afterwards. */
                myfree(DataNodeList); myfree(DataIndexTable);

                /* Same build the start of this call would have done, minus the re-sequencing, which
                 * would move indices under the active list this walk is iterating.  A build takes
                 * the whole particle set at one time, and only the active set is certain to be current
                 * here, so every particle is drifted to All.Ti_Current first (a no-op if it already is):
                 * a tree built from positions at different times, stamped current, is wrong.  The
                 * rebuild flags are deliberately NOT cleared -- this repair does not satisfy
                 * whatever else asked for a rebuild, and the next step is entitled to see it.
                 * It also stands on the domain frame already in force, so under RANDOMIZE_GRAVTREE
                 * it does not draw a new one: a repair is not a scheduled rebuild, and re-keying
                 * the particles here would move them out from under the walk in progress. */
                /* P0-3: materialize device-only snapshots BEFORE ending the receipt so both
                 * the domain-rebuild branch and the normal repair branch have valid host data. */
                ensure_host_prewalk_snapshots();
                gpu_gravtree_end_active_receipt();
                gizmo_full_drift_to(All.Ti_Current);
                refresh_old_acceleration_for_tree_opening();
                gizmo_exit_bad_stop_if_requested("gravtree:before_repair_treebuild");
                /* This rebuild stands on the tree just built here, whose attachments are intact, so it
                 * cannot ask for ownership to be restored -- and must not, with a walk in progress.
                 * Force a full LET selection rather than re-entering in-place refit on repair. */
                domain_light_clear_skipped_migration();
#ifdef TREE_IMPORTS_FOREIGN_SUBTREES
                let_invalidate_direct_refresh();
#endif
                int repair_status = force_treebuild_gravity();
                if(repair_status == FORCE_TREE_NEEDS_DOMAIN_REBUILD)
                {
                    /* A particle left the domain extent during this pass, so the build needs a full decomposition
                     * first.  That reorders the particles, so the pass is redone from the start of the call: the
                     * work it counted is put back while the particles still sit where it was recorded, and the
                     * state kept by position in the active list is taken again from the reordered list. */
                    step_materialize_active();
                    for(size_t ii = 0; ii < ActiveParticleList.size(); ii++) {P[ActiveParticleList[ii]].GravWork = grav_work_at_call_start[ii]; P[ActiveParticleList[ii]].MinGravWorkBin = grav_work_bin_at_call_start[ii];}
#if defined(ADAPTIVE_TREEFORCE_UPDATE) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
                    for(size_t ii = 0; ii < ActiveParticleList.size(); ii++) {P[ActiveParticleList[ii]].Min_Sink_FeedbackTime = feedback_time_at_call_start[ii];}
#endif
#ifdef STELLAR_DILATION_LOCAL_FRAME
                    for(size_t ii = 0; ii < ActiveParticleList.size(); ii++) {P[ActiveParticleList[ii]].StellarDilationRadius = stellar_r_at_call_start[ii]; P[ActiveParticleList[ii]].StellarDilationCandidate = stellar_cand_at_call_start[ii];}
#endif
                    domain_Decomposition(0, 0, 0, 1, /*prefer_host_rearrange=*/false, /*preserve_work_history=*/true);
                    gravity_clear_pending_motion_bounds();   /* noted against the top tree just replaced */
                    repair_status = force_treebuild_gravity();
                    if(repair_status == FORCE_TREE_NEEDS_DOMAIN_REBUILD) {endrun(91573);}
                    step_materialize_active();
                    grav_work_at_call_start.resize(ActiveParticleList.size()); grav_work_bin_at_call_start.resize(ActiveParticleList.size());
                    for(size_t ii = 0; ii < ActiveParticleList.size(); ii++) {grav_work_at_call_start[ii] = P[ActiveParticleList[ii]].GravWork; grav_work_bin_at_call_start[ii] = P[ActiveParticleList[ii]].MinGravWorkBin;}
#if defined(ADAPTIVE_TREEFORCE_UPDATE) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
                    feedback_time_at_call_start.resize(ActiveParticleList.size());
                    for(size_t ii = 0; ii < ActiveParticleList.size(); ii++) {feedback_time_at_call_start[ii] = P[ActiveParticleList[ii]].Min_Sink_FeedbackTime;}
#endif
#ifdef STELLAR_DILATION_LOCAL_FRAME
                    stellar_r_at_call_start.resize(ActiveParticleList.size()); stellar_cand_at_call_start.resize(ActiveParticleList.size());
                    for(size_t ii = 0; ii < ActiveParticleList.size(); ii++) {stellar_r_at_call_start[ii] = P[ActiveParticleList[ii]].StellarDilationRadius; stellar_cand_at_call_start[ii] = P[ActiveParticleList[ii]].StellarDilationCandidate;}
#endif
#ifdef ADAPTIVE_TREEFORCE_UPDATE
                    gravity_freeze_treeforce_candidates();   /* same inputs as at the start of the call, now at the reordered positions */
#endif
                }
                if(repair_status < 0) {endrun(91567);}
                gizmo_exit_bad_stop_if_requested("gravtree:after_repair_treebuild");
                if(gizmo_full_drift_ti() == All.Ti_Current) {gpu_gravity_tree_mark_born_current(All.Ti_Current);}
                TreeMomentsStaleFlag = 0;   /* the build just refreshed every moment */

                All.BunchSize = GRAVITY_LET_DETECTOR_ENTRIES;
                DataIndexTable = (struct data_index *) mymalloc("DataIndexTable", All.BunchSize * sizeof(struct data_index));
                DataNodeList = (struct data_nodelist *) mymalloc("DataNodeList", All.BunchSize * sizeof(struct data_nodelist));

                /* The redone pass re-counts its own work, so drop what the abandoned one counted.
                 * GravWork is not just a diagnostic -- it is the per-particle weight the next
                 * domain decomposition balances on.  Only the active set can have been written, so
                 * only the active set is restored: a step with few actives must not pay for NumPart. */
                Costtotal = 0; Ewaldcount = 0; N_nodesinlist = 0;
                step_materialize_active();
                for(size_t ii = 0; ii < ActiveParticleList.size(); ii++) {P[ActiveParticleList[ii]].GravWork = grav_work_at_call_start[ii]; P[ActiveParticleList[ii]].MinGravWorkBin = grav_work_bin_at_call_start[ii];}
#ifdef STELLAR_DILATION_LOCAL_FRAME
                for(size_t ii = 0; ii < ActiveParticleList.size(); ii++) {P[ActiveParticleList[ii]].StellarDilationRadius = stellar_r_at_call_start[ii]; P[ActiveParticleList[ii]].StellarDilationCandidate = stellar_cand_at_call_start[ii];}
#endif

                /* The repair goes through the same build and the same walks as any other, so its
                 * cost belongs in the same rows; charge the build here so the walk row it sits
                 * inside does not absorb it. */
                cpu_charge_child(CPU_TREEBUILD, cpu_minus_children(timediff(t_repair_start, my_second()), child0_repair));
                grav_walk_retried = true;
                goto gravity_walk_attempt;
            }
        }
    }

    myfree(DataNodeList); myfree(DataIndexTable);

    /* now perform final operations on results [communication loop is done] */
#ifndef GRAVITY_HYBRID_OPENING_CRIT  // in collisional systems we don't want to rely on the relative opening criterion alone, because aold can be dominated by a binary companion but we still want accurate contributions from distant nodes. Thus we combine BH and relative criteria. - MYG
    /* Switch to the relative opening criterion for the following force computations.
     * (Second-order ICs keep Barnes-Hut on the very first step.) */
    double errtol_before = All.ErrTolTheta;
    int enable_relative_opening =
        (All.TypeOfOpeningCriterion == 1) &&
        !(header.flag_ic_info == FLAG_SECOND_ORDER_ICS && All.Ti_Current == 0 && RestartFlag == 0);
    if(enable_relative_opening) { All.ErrTolTheta = 0; }
    /* The opening criterion just changed; the installed LET was built/exported under the previous
     * criterion and is not valid for the next walk. Rebuild the tree+LET before it is reused. */
    if(errtol_before != 0 && All.ErrTolTheta == 0) { TreeReconstructFlag = 1; }
#endif

#ifdef SINGLE_STAR_DIRECT_GRAVITY
    /* the exact star-star sum, which the tree walk above deliberately left out. Here and not later:
       the tree's own contributions are complete (imports included) but not yet multiplied by All.G
       in the loop below, and the direct sum is in those same G-free units. It lies inside the walk's bracket
       (t0..t1 below), which charges it to treewalk with the walk; a charge here would count it twice. */
    gravity_frozen_require_host();
    step_materialize_active();
    star_direct_gravity_build_table();
    star_direct_gravity_compute();
    star_direct_gravity_free_table();
#endif

    auto finalize_one_host = [&](int ii) {
        int i = ActiveParticleList[ii];
#ifdef HERMITE_INTEGRATION
        if(HermiteOnlyFlag) {if(!eligible_for_hermite(i, P)) return;} /* if we are completing an extra loop required for the Hermite integration, all of the below would be double-calculated, so skip it */
#endif      
#ifdef ADAPTIVE_TREEFORCE_UPDATE
        double dt = get_particle_timestep_in_physical(i, P);
        if(!gravity_treeforce_candidate_frozen(ii)) { // the one decision this call froze before any walk ran, the same one the walk dispatchers used
#ifdef HERMITE_INTEGRATION
            if(HermiteOnlyFlag) {return;} // a Hermite pass evaluates at the time of the latest main pass, which already advanced this particle and left its full acceleration: no time has elapsed
#endif
#ifdef GRAVACCEL_RETAINED_ON_SKIPPED_WALK
            P[i].GravAccel_Retained += P[i].GravJerk * (dt * All.cf_a2inv); P[i].GravAccel = P[i].GravAccel_Retained; // the kept gravity, without the forces added after the last gravity call
#else
            P[i].GravAccel += P[i].GravJerk * (dt * All.cf_a2inv); // a^-1 from converting velocity term in the jerk to physical; a^-3 from the 1/r^3; a^2 from converting the physical dt * j increment to GravAccel back to the units for GravAccel; result is a^-2; note that Ewald and PMGRID terms are neglected from the jerk at present
#endif
            P[i].time_since_last_treeforce += dt;
            return;
        } else {
            P[i].time_since_last_treeforce = dt;
        }
#endif
        /* before anything: multiply by G for correct units [be sure operations above/below are aware of this!] */
        P[i].GravAccel *= All.G;
#ifdef STELLAR_DILATION_LOCAL_FRAME
        if(P[i].Type == 4) {P[i].acc_of_nearest_special *= All.G;}
#endif
#if (SINGLE_STAR_TIMESTEPPING > 0)
        P[i].COM_GravAccel *= All.G;
#endif

#ifdef EVALPOTENTIAL
        P[i].Potential *= All.G;
#ifdef BOX_PERIODIC
        if(All.ComovingIntegrationOn) {P[i].Potential -= All.G * 2.8372975 * pow(P[i].Mass, 2.0 / 3) * pow(All.OmegaMatter * 3 * All.Hubble_H0_CodeUnits * All.Hubble_H0_CodeUnits / (8 * M_PI * All.G), 1.0 / 3);} else {if(All.OmegaLambda>0) {P[i].Potential -= 0.5*All.OmegaLambda*All.Hubble_H0_CodeUnits*All.Hubble_H0_CodeUnits * (P[i].Pos.norm_sq());}}
#endif
#ifdef PMGRID
        P[i].Potential += P[i].PM_Potential; /* add in long-range potential */
#endif
#endif
#ifdef COUNT_MASS_IN_GRAVTREE
        P[i].TreeMass += P[i].Mass;
        if(P[i].Type == 5) printf("Particle %d sees mass %g in the gravity tree\n", P[i].ID, P[i].TreeMass);
#endif

#ifdef SPECIAL_POINT_WEIGHTED_MOTION
        if(P[i].Type == SPECIAL_POINT_TYPE_FOR_NODE_DISTANCES)
        {
            P[i].vel_of_nearest_special /= P[i].weight_sum_for_special_point_smoothing;
            P[i].acc_of_nearest_special /= P[i].weight_sum_for_special_point_smoothing;
            /* now reset the local values for this to actually match these, recalling the special particle in this module is just a tracer element */
            double dtime_phys = (All.Time - P[i].Time_Of_Last_SmoothedVelUpdate) / All.cf_hubble_a; /* want to convert to physical units */
            if(dtime_phys > 0) {
                P[i].Acc_Total_PrevStep = (P[i].vel_of_nearest_special - P[i].Vel) / (All.cf_atime * dtime_phys * All.cf_a2inv); /* converting to cosmological units here */
                P[i].Vel = P[i].vel_of_nearest_special;
            }
        }
#endif

        /* Measure the acceleration scale the relative tree-opening criterion will use, HERE: after
         * the G multiplication above, and before the companion subtraction, radiation pressure and
         * analytic-gravity terms below.  That keeps it a property of the force the gravity tree
         * computes -- the error the opening criterion exists to control -- rather than of every
         * force acting on the particle, which would let rapidly varying radiation or an external
         * field decide how finely the tree is opened.  It is only staged here; the tree build
         * promotes it into OldAcc, so the value cannot shift under a tree whose import was pruned
         * against it.  (Particles that skipped the walk above never reach this and keep the scale
         * from their last real walk, as before.) */
        if(!(header.flag_ic_info == FLAG_SECOND_ORDER_ICS && All.Ti_Current == 0 && RestartFlag == 0)) /* 2lpt ICs keep masses in OldAcc until the first evaluation */
        {
            auto accel_for_opening = P[i].GravAccel;
#ifdef PMGRID
            accel_for_opening += P[i].GravPM;
#endif
            P[i].OldAcc_LatestWalk = accel_for_opening.norm() / All.G;   /* back to non-G units, matching the predicate */
        }

#if (SINGLE_STAR_TIMESTEPPING > 0) /* Subtract component of force from companion if in binary, because we will operator-split this */
        if((P[i].Type == 5) && (P[i].is_in_a_binary == 1)) {subtract_companion_gravity(i);}
#endif

#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE /* final operations to compute the tidal tensor and related quantities */
        P[i].tidal_tensorps *= All.G; /* give this the proper units */
#ifdef COMPUTE_JERK_IN_GRAVTREE
        P[i].GravJerk *= All.G; /* units */
#endif
#if defined(PMGRID) && !defined(ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION)
        P[i].tidal_tensorps += P[i].tidal_tensorpsPM; /* add the long-range (pm-grid) contribution; but make sure to do this after the unit multiplication by G above, since the PM term already has G built into it */
#endif
#endif /* COMPUTE_TIDAL_TENSOR_IN_GRAVTREE */

#if defined(RT_OTVET) /* normalize the Eddington tensors we just calculated by walking the tree (normalize to trace=1) */
        if(P[i].Type == 0) {
            int k_freq; for(k_freq=0;k_freq<N_RT_FREQ_BINS;k_freq++)
            {double trace = CellP[i].ET[k_freq].trace();
                if(!isnan(trace) && (trace>0)) {CellP[i].ET[k_freq] /= trace;} else {CellP[i].ET[k_freq].set_isotropic(1./3.);}}}
#endif
#if defined(RT_USE_GRAVTREE_SAVE_RAD_ENERGY) /* normalize to energy density with C, and multiply by volume to use standard 'finite volume-like' quantity as elsewhere in-code */
        if(P[i].Type==0) {int kf; for(kf=0;kf<N_RT_FREQ_BINS;kf++) {CellP[i].Rad_E_gamma[kf] *= P[i].Mass/(CellP[i].Density*All.cf_a3inv * C_LIGHT_CODE_REDUCED);}}
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
        if(P[i].Type==0) {CellP[i].SubGrid_CosmicRayEnergyDensity *= cr_get_source_shieldfac(i, P, CellP);}
#endif
#if defined(RT_USE_GRAVTREE_SAVE_RAD_FLUX) /* multiply by volume to use standard 'finite volume-like' quantity as elsewhere in-code */
        if(P[i].Type==0) {int kf; for(kf=0;kf<N_RT_FREQ_BINS;kf++) {CellP[i].Rad_Flux[kf] *= P[i].Mass/(CellP[i].Density*All.cf_a3inv);}} // convert to standard finite-volume-like units //
#if !defined(RT_DISABLE_RAD_PRESSURE) // if we save the fluxes, we didnt apply forces on-the-spot, which means we appky them here //
        if((P[i].Type==0) && (P[i].Mass>0)
#ifdef HYDRO_MULTIFLUID_DM
           && (P[i].FluidType != FLUID_DM)   /* dark fluid does not feel baryonic RT radiation pressure */
#endif
          )
        {
            int kfreq; double vol_inv=CellP[i].Density*All.cf_a3inv/P[i].Mass, h_i=P[i].Get_Particle_Size()*All.cf_atime, sigma_eff_i=P[i].Mass/(h_i*h_i);
            Vec3<double> radacc={};
            for(kfreq=0; kfreq<N_RT_FREQ_BINS; kfreq++)
            {
                double f_slab=1, erad_i=0, kappa_rad=rt_kappa(i,kfreq, P, CellP), tau_eff=kappa_rad*sigma_eff_i; if(tau_eff > 1.e-4) {f_slab = (1.-exp(-tau_eff)) / tau_eff;} // account for optically thick local 'slabs' self-shielding themselves
                double acc_norm = kappa_rad * f_slab / C_LIGHT_CODE_REDUCED; // pre-factor for radiation pressure acceleration
#if defined(RT_LEBRON)
                acc_norm *= All.PhotonMomentum_Coupled_Fraction; // allow user to arbitrarily increase/decrease strength of RP forces for testing
#endif
#if defined(RT_USE_GRAVTREE_SAVE_RAD_ENERGY)
                erad_i = CellP[i].Rad_E_gamma_Pred[kfreq]*vol_inv; // if can, include the O[v/c] terms
#endif
                Vec3<double> flux_i = CellP[i].Rad_Flux_Pred[kfreq] * vol_inv;
                Vec3<double> vel_i = CellP[i].VelPred * (1.0/All.cf_atime);
                double flux_mag2 = flux_i.norm_sq() + MIN_REAL_NUMBER, vdotflux = dot(vel_i, flux_i); // initialize a bunch of variables we will need
                Vec3<double> vdot_h = (vel_i + flux_i * (vdotflux/flux_mag2)) * erad_i; // calculate volume integral of scattering coefficient t_inv * (gas_vel . [e_rad*I + P_rad_tensor]), which gives an additional time-derivative term. this is the P term //
                radacc += (flux_i - vdot_h) * acc_norm; // note these 'vdoth' terms shouldn't be included in FLD, since its really assuming the entire right-hand-side of the flux equation reaches equilibrium with the pressure tensor, which gives the expression in rt_utilities
            }
#if defined(RT_RAD_PRESSURE_OUTPUT)
            CellP[i].Rad_Accel = radacc; // here units are the same as hydroaccel, so no extra comoving units
#else
            P[i].GravAccel += radacc * (1.0/All.cf_a2inv); // convert into our code units for GravAccel, which are comoving gm/r^2 units //
#endif
        }
#endif
#endif

#ifdef RT_USE_TREECOL_FOR_NH  /* compute the effective column density that gives equivalent attenuation of a uniform background: -log(avg(exp(-tau)))/kappa */
        double attenuation=0, minimum_column=MAX_REAL_NUMBER; int kbin;
        double kappa_photoelectric = 500. * DMAX(1e-4, (P[i].Metallicity[0]/All.SolarAbundances[0])*return_dust_to_metals_ratio_vs_solar(i,0, P, CellP)); // dust opacity in cgs
        for(kbin=0; kbin<RT_USE_TREECOL_FOR_NH; kbin++) {
	      attenuation += exp(DMAX(-P[i].ColumnDensityBins[kbin] * UNIT_SURFDEN_IN_CGS * kappa_photoelectric,-100));
	      minimum_column = DMIN(minimum_column,P[i].ColumnDensityBins[kbin]);
	    } // we put a floor here to avoid underflow errors where exp(-large) = 0 - will just return a very high surface density that will be in the highly optically thick regime where both the ISRF and cooling radiation escape will be negligible
        P[i].SigmaEff = -log(attenuation/RT_USE_TREECOL_FOR_NH) / (kappa_photoelectric * UNIT_SURFDEN_IN_CGS);
	    if(P[i].SigmaEff < minimum_column) {P[i].SigmaEff = minimum_column;} // if in the overflowing regime just take the minimum column density to extrapolate better to the IR-thick regime
#endif

#if !defined(BOX_PERIODIC) && !defined(PMGRID) /* some factors here in case we are trying to do comoving simulations in a non-periodic box (special use cases) */
        if(All.ComovingIntegrationOn) {P[i].GravAccel += P[i].Pos * (0.5*All.OmegaMatter*All.Hubble_H0_CodeUnits*All.Hubble_H0_CodeUnits);}
        if(All.ComovingIntegrationOn==0) {P[i].GravAccel += P[i].Pos * (All.OmegaLambda*All.Hubble_H0_CodeUnits*All.Hubble_H0_CodeUnits);}
#ifdef EVALPOTENTIAL
        if(All.ComovingIntegrationOn) {P[i].Potential -= 0.5*All.OmegaMatter*All.Hubble_H0_CodeUnits*All.Hubble_H0_CodeUnits * P[i].Pos.norm_sq();}
#endif
#endif

    }; /* end finalize_one_host */

    {
        int binary_replay_ii[256];
        int n_binary_replay = 0;
        const int n_fin = step_active_iteration_count();
        StepActiveDeviceView fin_active;
        const bool fin_resident = step_borrow_active_device(fin_active) && fin_active.count == n_fin;
        if(!fin_resident) {
            OTH_CONTROL_SITE(GravityFinalizeHostIds);
            step_materialize_active();
        }
        const int upd_old_acc = !(header.flag_ic_info == FLAG_SECOND_ORDER_ICS && All.Ti_Current == 0 && RestartFlag == 0);
        int frz_n = 0;
        const unsigned char *frz_ptr = gravity_treeforce_candidate_frozen_data(&frz_n);
        const bool analytic_is_noop =
#if defined(SELFGRAVITY_OFF) || defined(RT_SELFGRAVITY_OFF) || defined(GRAVITY_ANALYTIC) \
    || defined(STARFORGE_GMC_TURBINIT) || defined(STARFORGE_FILAMENT_TURBINIT) \
    || defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES) || defined(BOX_SHEARING) \
    || defined(GRAIN_RDI_TESTPROBLEM) || defined(GRAVITY_ANALYTIC_HARMONIC) \
    || defined(GRAVACCEL_RETAINED_ON_SKIPPED_WALK) || defined(STELLAR_DILATION_LOCAL_FRAME) \
    || (SINGLE_STAR_TIMESTEPPING > 0)
            false;
#else
            true;
#endif
        const int defer_fin_fence = (analytic_is_noop && fin_resident && n_fin > 0) ? 1 : 0;
        if(gpu_gravtree_finalize_ex(fin_resident ? NULL : ActiveParticleList.data(), n_fin,
#ifdef HERMITE_INTEGRATION
                                    HermiteOnlyFlag ? 1 : 0,
#else
                                    0,
#endif
                                    upd_old_acc,
                                    (frz_ptr && frz_n >= n_fin) ? frz_ptr : NULL,
                                    binary_replay_ii, 256, &n_binary_replay, defer_fin_fence))
        {
#if (SINGLE_STAR_TIMESTEPPING > 0)
            if(n_binary_replay > 0) {
                gravity_frozen_require_host();
                step_materialize_active();
                for(int b = 0; b < n_binary_replay; b++) {finalize_one_host(binary_replay_ii[b]);}
            } else if(n_binary_replay < 0) {
                gravity_frozen_require_host();
                step_materialize_active();
                for(int ii = 0; ii < n_fin; ii++) {
                    const int idx = ActiveParticleList[ii];
                    if(P[idx].Type == 5 && P[idx].is_in_a_binary == 1) {finalize_one_host(ii);}
                }
            }
#endif
        } else {
            gravity_frozen_require_host();
            if(fin_resident) {
                OTH_CONTROL_SITE(GravityFinalizeHostIds);
                step_materialize_active();
            }
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) n_fin))
#endif
            for(int ii = 0; ii < n_fin; ii++) {finalize_one_host(ii);}
        }
    }

    /* Arena mirror-update is a no-op under UVM-canonical (arena_P
     * aliases host P[]); the post-loop above already wrote canonical state. */

#endif /* end SELFGRAVITY operations (check if SELFGRAVITY_OFF not enabled) */


#ifdef GRAVACCEL_RETAINED_ON_SKIPPED_WALK
    gravity_frozen_require_host();
    step_materialize_active();
    /* the tree part of the acceleration, for every particle this call rebuilt: what its skipped walks advance with the jerk. A skipped
       walk has already advanced its own. The analytic terms and the forces added after gravity go on top, afresh each step */
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for(int ii = 0; ii < (int)ActiveParticleList.size(); ii++) {int i = ActiveParticleList[ii]; if(gravity_treewalk_candidate_prewalk(i, ii)) {P[i].GravAccel_Retained = P[i].GravAccel;}}
#endif

#ifdef SELFGRAVITY_OFF
    step_materialize_active();
#endif
#if defined(GRAVITY_TESTPROBLEM_RT) || defined(GRAVITY_TESTPROBLEM_KEPLERIAN) \
    || defined(STARFORGE_GMC_TURBINIT) || defined(STARFORGE_FILAMENT_TURBINIT) \
    || defined(BOX_SHEARING) || defined(GRAIN_RDI_TESTPROBLEM) || defined(GRAVITY_ANALYTIC_HARMONIC)
    gravity_frozen_require_host();
#endif
    add_analytic_gravitational_forces(); /* add analytic terms, which -CAN- be enabled even if self-gravity is not */

#ifdef STELLAR_DILATION_LOCAL_FRAME
    if(!gpu_gravtree_compute_stellar_dilation_candidate()) {
    gravity_frozen_require_host();
    step_materialize_active();
    /* Compute the final stellar dilation candidate after G scaling and analytic/PM
       external accelerations are in place so external forces are counted consistently. */
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for(int ii = 0; ii < (int)ActiveParticleList.size(); ii++) {
        const int i = ActiveParticleList[ii];
        if(P[i].Type != 4 || !gravity_treewalk_candidate_prewalk(i, ii)) {continue;}
        const double b = (double)P[i].StellarDilationBoundWeight;
        const double a_char = (double)P[i].StellarDilationCharAccel;
        if(b > 0. && a_char > 0.) {
            Vec3<double> a_ext_vec = P[i].GravAccel - P[i].acc_of_nearest_special;
#ifdef PMGRID
            a_ext_vec += P[i].GravPM;
#endif
            const double a_ext = a_ext_vec.norm();
            const double f_raw = DMAX(0.25, sqrt(a_ext / (a_ext + a_char)));
            P[i].StellarDilationCandidate = (MyFloat)(1.0 - b * (1.0 - f_raw));
        } else {
            P[i].StellarDilationCandidate = 1;
        }
    }
    }
#endif


    /* Now the force computation is finished: gather timing and diagnostic information */
    t1 = my_second(); cpu_chain_sync(t1); timeall = cpu_minus_children(timediff(t0, t1), child0_span);
    All.TotNumOfForces += GlobNumForceUpdate;
    /* The span from the end of the build to t1 is the force walk.  Only the
     * wait is separately measured inside it, so the walk row is the rest of the
     * span; charging the remainder to `misc` instead reported the whole walk as
     * unattributed. */
    cpu_charge(CPU_TREEWALK1, timeall - timewait2);
    cpu_charge(CPU_TREEWAIT2, timewait2);
    double gravwork_new = 0.0;
    const bool want_gravwork_check =
#ifdef OUTPUT_ADDITIONAL_RUNINFO
        (All.HighestActiveTimeBin == All.HighestOccupiedTimeBin);
#else
        false;
#endif
    (void) gravwork_new;
    (void) want_gravwork_check;
#ifndef SELFGRAVITY_OFF
    {
        StepActiveDeviceView work_active;
        const int n_work = step_active_iteration_count();
        const bool work_resident = step_borrow_active_device(work_active) && work_active.count == n_work;
        if(!work_resident) {
            OTH_CONTROL_SITE(GravityWorkHostIds);
            step_materialize_active();
        }
        gravity_last_ninter_note_active_means(work_resident ? NULL : ActiveParticleList.data(), n_work,
                                              prewalk_work_device_only ? NULL : grav_work_at_call_start.data(),
                                              want_gravwork_check ? &gravwork_new : NULL);
    }
#endif
#if defined(ADAPTIVE_TREEFORCE_UPDATE) && defined(COOLING) && defined(GALSF_FB_FIRE_RT_LONGRANGE)
    /* Release device_work now while retaining device_frozen across hydro_gradient_calc()
     * -> selfshield_local_incident_uv_flux() (drained & freed safely by frozen_user_event). */
    gpu_gravtree_end_work_receipt();
#else
    /* The after-gravity UV reader is not compiled; close the full receipt now. */
    gpu_gravtree_end_active_receipt();
#ifdef ADAPTIVE_TREEFORCE_UPDATE
    gravity_clear_frozen_candidates();
#endif
#endif

    /* Accumulate substantial GPU walks throughout the window. Sampling only
     * call 50, 100, ... misses the large steps when gravity is called in
     * sub-cadence bursts. */
    double walk_s_local = 0.0, walk_work_local = 0.0;
    int gpu_active_local = 0;
    gpu_gravity_walk_stats(&walk_s_local, &walk_work_local, &gpu_active_local);
    if(gpu_active_local >= 1024 && walk_s_local > 1.0e-4 && walk_work_local > 0.0) {
        walk_s_acc += walk_s_local;
        walk_work_acc += walk_work_local;
        walk_active_acc += (double) gpu_active_local;
        ++n_elig_calls;
    }
    if((gravity_call_count % 50) == 0) {
        double sample_local[4] = {walk_s_acc, walk_work_acc, walk_active_acc, (double) n_elig_calls};
        double sample_global[4] = {0.0};
        MPI_Allreduce(sample_local, sample_global, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        /* Report-only: the walk and target extremes with the ranks that hold them, and the per-target
         * walk rate, so an audit can tell a target-count skew (act imbalance > walk imbalance, loaded
         * ranks cheaper per target) from a rate skew. Nothing here feeds back into GravWork. */
        struct {double v; int r;} ext_local[3], ext_global[3];
        ext_local[0].v = walk_s_acc; ext_local[1].v = walk_active_acc;
        ext_local[2].v = (walk_active_acc > 0.0) ? walk_s_acc / walk_active_acc : 0.0;
        for(int k = 0; k < 3; k++) {ext_local[k].r = ThisTask;}
        MPI_Allreduce(ext_local, ext_global, 3, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD);
        /* Intra-node vs inter-node slack readout (OTH-08 S3 work-lease sizing). */
        double my_node_walk_mean = walk_s_acc;
        if(GizmoNodeComm != MPI_COMM_NULL && GizmoRanksThisNode > 1) {
            double node_walk_sum = 0.0;
            MPI_Allreduce(&walk_s_acc, &node_walk_sum, 1, MPI_DOUBLE, MPI_SUM, GizmoNodeComm);
            my_node_walk_mean = node_walk_sum / (double) GizmoRanksThisNode;
        }
        double node_ext_local[2] = {my_node_walk_mean, (ThisTask == ext_global[0].r) ? my_node_walk_mean : 0.0};
        double node_ext_global[2] = {0.0, 0.0};
        MPI_Allreduce(node_ext_local, node_ext_global, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        if(ThisTask == 0) {
            const double neligible = sample_global[3];
            const double mean_walk = (NTask > 0) ? sample_global[0] / (double) NTask : 0.0;
            const double mean_active = (NTask > 0) ? sample_global[2] / (double) NTask : 0.0;
            const double walk_imbal = (mean_walk > 0.0) ? ext_global[0].v / mean_walk : 0.0;
            const double act_imbal = (mean_active > 0.0) ? ext_global[1].v / mean_active : 0.0;
            const double mean_rate = (sample_global[2] > 0.0) ? sample_global[0] / sample_global[2] : 0.0;
            const double rate_imbal = (mean_rate > 0.0) ? ext_global[2].v / mean_rate : 0.0;
            const double max_node_mean = node_ext_global[0];
            const double hot_node_mean = node_ext_global[1];
            const double intra_imbal = (hot_node_mean > 0.0) ? ext_global[0].v / hot_node_mean : 0.0;
            const double excess_walk = ext_global[0].v - mean_walk;
            const double s3_save = (ext_global[0].v > max_node_mean) ? (ext_global[0].v - max_node_mean) : 0.0;
            const double s3_recov_pct = (excess_walk > 1.0e-6 * ext_global[0].v) ? (100.0 * s3_save / excess_walk) : 0.0;
            printf("..grav_imbal (calls=%lld, n_elig_calls=%.0f): walk_ms max/mean=%.2f/%.2f (%.2fx, r%d) | act max/mean=%.0f/%.0f (%.2fx, r%d) | us/target max/mean=%.3f/%.3f (%.2fx, r%d) | act/walk imbal=%.2f | node_mean max=%.2f hot_node=%.2f (intra=%.2fx) s3_recov=%.0f%%\n",
                   gravity_call_count, neligible,
                   1.0e3 * ext_global[0].v, 1.0e3 * mean_walk, walk_imbal, ext_global[0].r,
                   ext_global[1].v, mean_active, act_imbal, ext_global[1].r,
                   1.0e6 * ext_global[2].v, 1.0e6 * mean_rate, rate_imbal, ext_global[2].r,
                   (walk_imbal > 0.0) ? act_imbal / walk_imbal : 0.0,
                   1.0e3 * max_node_mean, 1.0e3 * hot_node_mean, intra_imbal, s3_recov_pct);
            fflush(stdout);
        }
        gpu_gravtree_s3_report_window(gravity_call_count);
        walk_s_acc = 0.0;
        walk_work_acc = 0.0;
        walk_active_acc = 0.0;
        n_elig_calls = 0;
    }
#ifdef OUTPUT_ADDITIONAL_RUNINFO
    /* Everything below feeds only rank 0's timings report, so it is reduced to rank 0, only in builds that
     * write the report, and in one reduction per operation and type. */
    /* Packets the device engine gave up on this call, by reason, summed over ranks and also taken
     * at its worst rank: a budget cliff is a property of the rank with the divergent subtree, and
     * a sum over ranks alone would average it away. */
    /* The two stamped recorders' fail-safe totals: the node claims answered before each device walk,
     * and the touched set of the Mode-D fused walk.  Each exists so that a permanent silent revert --
     * to sweeping every node, or to drifting every particle -- is visible rather than
     * indistinguishable from the optimisation working. */
    /* Scoped, not #define: a macro here would be translation-unit-wide despite sitting in a
       function. */
    constexpr int recorder_slots = 3;
    /* Which device schedule each rank took this call, counted across ranks.  The shape line below
       is one rank's, and on an inhomogeneous problem the ranks that matter are the ones with the
       fewest targets -- exactly the ones that take a different schedule from rank 0.  Without this
       an arm cannot tell whether the cooperative path ran at all, and a null result would be
       unreadable rather than negative. */
    constexpr int mode_slots     = 5;   /* flat, packet, cooperative, flat walk that could not run as teams, flat->coop stragglers */
    constexpr int report_slots   = GRAV_PACKET_FAIL_REASON_SLOTS + recorder_slots + mode_slots;
    /* the integer report: packet counts, then the export and node-list counts (summed) and the tree's node count (maximum) */
    constexpr int slot_exported = report_slots, slot_nodesinlist = report_slots + 1, slot_numnodes = report_slots + 2;
    constexpr int int_slots = report_slots + 3;
    long long packet_fail[int_slots] = {0};
    long long packet_fail_sum[int_slots] = {0};
    /* One sum/max record per counter + double timings report in a single MPI_Reduce. */
    struct GravTimingsReduce {
        long long packet_stats[2 * int_slots];
        double report[10];
    };
    gpu_gravtree_packet_failures(packet_fail, GRAV_PACKET_FAIL_REASON_SLOTS);
    packet_fail[GRAV_PACKET_FAIL_REASON_SLOTS + 0] = gpu_node_dirty_unsafe_events();
    packet_fail[GRAV_PACKET_FAIL_REASON_SLOTS + 1] = gx_touched_set_refused_epochs();
    packet_fail[GRAV_PACKET_FAIL_REASON_SLOTS + 2] = gx_touched_set_retire_faults();
    {
        struct gpu_grav_packet_shape_t ps_local; gpu_gravtree_packet_shape(&ps_local);
        const int mode_base = GRAV_PACKET_FAIL_REASON_SLOTS + recorder_slots;
        if(ps_local.mode == GRAV_PACKET_MODE_FLAT)             {packet_fail[mode_base + 0] = 1;}
        else if(ps_local.mode == GRAV_PACKET_MODE_PACKET)      {packet_fail[mode_base + 1] = 1;}
        else if(ps_local.mode == GRAV_PACKET_MODE_COOPERATIVE) {packet_fail[mode_base + 2] = 1;}
        if(ps_local.mode == GRAV_PACKET_MODE_FLAT && ps_local.team == 0 && ps_local.team_max >= 0) {packet_fail[mode_base + 3] = 1;}
        packet_fail[mode_base + 4] = (long long) ps_local.stragglers;
    }
    packet_fail[slot_exported] = 0;   /* no export round-trip remains to count */
    packet_fail[slot_nodesinlist] = N_nodesinlist;
    packet_fail[slot_numnodes] = Numnodestree;
    const double timetree = timetree1 + timetree2, plb = (NumPart / ((double) All.TotNumPart)) * NTask;
    GravTimingsReduce timings_in = {}, timings_out = {};
    for(int k = 0; k < int_slots; ++k) {
        timings_in.packet_stats[2 * k] = timings_in.packet_stats[2 * k + 1] = packet_fail[k];
    }
    timings_in.report[0] = timetree;
    timings_in.report[1] = timetree1;
    timings_in.report[2] = timetree2;
    timings_in.report[3] = Costtotal;
    timings_in.report[4] = gravwork_new;
    timings_in.report[5] = Ewaldcount;
    timings_in.report[6] = timetree;
    timings_in.report[7] = timetree1;
    timings_in.report[8] = timetree2;
    timings_in.report[9] = plb;
    static MPI_Datatype grav_timings_type = MPI_DATATYPE_NULL;
    static MPI_Op grav_timings_op = MPI_OP_NULL;
    if(grav_timings_type == MPI_DATATYPE_NULL) {
        int block_lengths[2] = {2 * int_slots, 10};
        MPI_Datatype types[2] = {MPI_LONG_LONG, MPI_DOUBLE};
        MPI_Aint base_addr = 0, addr0 = 0, addr1 = 0;
        MPI_Get_address(&timings_in, &base_addr);
        MPI_Get_address(&timings_in.packet_stats[0], &addr0);
        MPI_Get_address(&timings_in.report[0], &addr1);
        MPI_Aint disps[2] = {addr0 - base_addr, addr1 - base_addr};
        MPI_Datatype raw_type = MPI_DATATYPE_NULL;
        MPI_Type_create_struct(2, block_lengths, disps, types, &raw_type);
        MPI_Type_create_resized(raw_type, 0, (MPI_Aint)sizeof(GravTimingsReduce), &grav_timings_type);
        MPI_Type_free(&raw_type);
        MPI_Type_commit(&grav_timings_type);
        MPI_Op_create([](void *in, void *inout, int *len, MPI_Datatype *) {
            const auto *src = static_cast<const GravTimingsReduce *>(in);
            auto *dst = static_cast<GravTimingsReduce *>(inout);
            for(int e = 0; e < *len; ++e) {
                for(int k = 0; k < 2 * int_slots; k += 2) {
                    dst[e].packet_stats[k] += src[e].packet_stats[k];
                    dst[e].packet_stats[k + 1] = std::max(dst[e].packet_stats[k + 1], src[e].packet_stats[k + 1]);
                }
                for(int j = 0; j < 6; ++j) {dst[e].report[j] += src[e].report[j];}
                for(int j = 6; j < 10; ++j) {dst[e].report[j] = std::max(dst[e].report[j], src[e].report[j]);}
            }
        }, 1, &grav_timings_op);
    }
    MPI_Reduce(&timings_in, &timings_out, 1, grav_timings_type, grav_timings_op, 0, MPI_COMM_WORLD);
    long long packet_fail_max[int_slots] = {};
    for(int k = 0; k < int_slots; ++k) {
        packet_fail_sum[k] = timings_out.packet_stats[2 * k];
        packet_fail_max[k] = timings_out.packet_stats[2 * k + 1];
    }
    const long long n_exported = packet_fail_sum[slot_exported], nodesinlist_tot = packet_fail_sum[slot_nodesinlist];
    const int maxnumnodes = (int) packet_fail_max[slot_numnodes];
    const double *sum_tot = timings_out.report, *max_tot = timings_out.report + 6;
    const double sumt = sum_tot[0], sumt1 = sum_tot[1], sumt2 = sum_tot[2], sum_costtotal = sum_tot[3], sum_costtotal_new = sum_tot[4], ewaldtot = sum_tot[5];
    const double maxt = max_tot[0], maxt1 = max_tot[1], maxt2 = max_tot[2], plb_max = max_tot[3];
    if(ThisTask == 0)
    {
        fprintf(FdTimings, "Step= %lld  t= %.16g  dt= %.16g \n",(long long) All.NumCurrentTiStep, All.Time, All.TimeStep);
        fprintf(FdTimings, "Nf= %d%09d  total-Nf= %d%09d  ex-frac= %g (%g) iter= %d\n", (int) (GlobNumForceUpdate / 1000000000), (int) (GlobNumForceUpdate % 1000000000), (int) (All.TotNumOfForces / 1000000000), (int) (All.TotNumOfForces % 1000000000), n_exported / ((double) GlobNumForceUpdate), nodesinlist_tot / ((double) n_exported + 1.0e-10), iter); /* note: on Linux, the 8-byte integer could be printed with the format identifier "%qd", but doesn't work on AIX */
        fprintf(FdTimings, "work-load balance: %g (%g %g) rel1to2=%g   max=%g avg=%g\n", maxt / (1.0e-6 + sumt / NTask), maxt1 / (1.0e-6 + sumt1 / NTask), maxt2 / (1.0e-6 + sumt2 / NTask), sumt1 / (1.0e-6 + sumt1 + sumt2), maxt, sumt / NTask);
        fprintf(FdTimings, "particle-load balance: %g\n", plb_max);
        fprintf(FdTimings, "max. nodes: %d, filled: %g\n", maxnumnodes, maxnumnodes / ((double) MaxNodes));
        fprintf(FdTimings, "part/sec=%g | %g  ia/part=%g (%g)\n", GlobNumForceUpdate / (sumt + 1.0e-20), GlobNumForceUpdate / (1.0e-6 + maxt * NTask), ((double) (sum_costtotal)) / (1.0e-20 + GlobNumForceUpdate), ((double) ewaldtot) / (1.0e-20 + GlobNumForceUpdate)); {struct gpu_grav_packet_shape_t ps; gpu_gravtree_packet_shape(&ps);
            /* Which device schedule ran, spelled out, so a run that was meant to exercise wide
               cooperative teams cannot quietly have taken a narrow or serial one instead. */
            const char *ps_mode = (ps.mode == GRAV_PACKET_MODE_COOPERATIVE) ? "cooperative"
                                : (ps.mode == GRAV_PACKET_MODE_PACKET)      ? "packet"
                                : (ps.mode == GRAV_PACKET_MODE_FLAT)        ? "flat" : "none";
            fprintf(FdTimings, "packet-modes: ranks flat=%lld packet=%lld cooperative=%lld flat-not-teams=%lld stragglers=%lld\n",
                    packet_fail_sum[GRAV_PACKET_FAIL_REASON_SLOTS + recorder_slots + 0],
                    packet_fail_sum[GRAV_PACKET_FAIL_REASON_SLOTS + recorder_slots + 1],
                    packet_fail_sum[GRAV_PACKET_FAIL_REASON_SLOTS + recorder_slots + 2],
                    packet_fail_sum[GRAV_PACKET_FAIL_REASON_SLOTS + recorder_slots + 3],
                    packet_fail_sum[GRAV_PACKET_FAIL_REASON_SLOTS + recorder_slots + 4]);
            fprintf(FdTimings, "packet: mode=%s Q=%d T=%d Tmax=%d Qdev=%d walkers=%d F=%d C=%d k=%d row=%d/%d scratch=%lld\n",
                    ps_mode, TREE_QUERY_PACKET_SIZE, ps.team, ps.team_max, ps.q_dev, ps.n_walkers, ps.frontier, ps.chunk,
                    ps.steps_per_round, ps.row_requested, ps.row_effective, ps.scratch_bytes);
            fprintf(FdTimings, "packet-gaveup: malformed=%lld pseudo=%lld nocont=%lld record=%lld noprogress=%lld (worst rank: %lld %lld %lld %lld %lld)\n",
                    packet_fail_sum[1], packet_fail_sum[2], packet_fail_sum[3], packet_fail_sum[4], packet_fail_sum[5],
                    packet_fail_max[1], packet_fail_max[2], packet_fail_max[3], packet_fail_max[4], packet_fail_max[5]);
            /* Only when there is something to say.  These are fail-safe EVENTS, not telemetry:
               a zero line on every call would be noise in the artifact the track reads, while a
               nonzero one is the whole point -- it says the run has quietly stopped using the
               mechanism being priced. */
            if(packet_fail_sum[GRAV_PACKET_FAIL_REASON_SLOTS + 0] ||
               packet_fail_sum[GRAV_PACKET_FAIL_REASON_SLOTS + 1] ||
               packet_fail_sum[GRAV_PACKET_FAIL_REASON_SLOTS + 2]) {
                fprintf(FdTimings, "recorder-failsafe: node-unsafe=%lld touched-refused=%lld touched-retire-faults=%lld (worst rank: %lld %lld %lld)\n",
                        packet_fail_sum[GRAV_PACKET_FAIL_REASON_SLOTS + 0],
                        packet_fail_sum[GRAV_PACKET_FAIL_REASON_SLOTS + 1],
                        packet_fail_sum[GRAV_PACKET_FAIL_REASON_SLOTS + 2],
                        packet_fail_max[GRAV_PACKET_FAIL_REASON_SLOTS + 0],
                        packet_fail_max[GRAV_PACKET_FAIL_REASON_SLOTS + 1],
                        packet_fail_max[GRAV_PACKET_FAIL_REASON_SLOTS + 2]);
            }} fprintf(FdTimings, "\n");
        fflush(FdTimings);
    }
    if(want_gravwork_check && sum_costtotal > 0) {
        PRINT_STATUS(" ..relative error in the total number of tree-gravity interactions = %g", (sum_costtotal - sum_costtotal_new) / sum_costtotal);
    }
#endif
#ifdef HERMITE_FOREIGN_SOURCE_TABLE
    hermite_ghost_table_close();
#endif
    cpu_charge(CPU_TREEMISC, measure_time());
}




void *gravity_primary_loop(void *p)
{
    int i, j, thread_id = *(int *) p, *exportflag, *exportnodecount, *exportindex;
    exportflag = Exportflag + thread_id * NTask; exportnodecount = Exportnodecount + thread_id * NTask; exportindex = Exportindex + thread_id * NTask;
    for(j = 0; j < NTask; j++) {exportflag[j] = -1;} /* Note: exportflag is local to each thread */
#ifdef _OPENMP
    if(BufferCollisionFlag && thread_id) {return NULL;} /* force to serial for this subloop if threads simultaneously cross the Nexport bunchsize threshold */
#endif
    /* this thread's workspace (see gravity_walk_workspace_allocate) */
    char *thread_ws = GravWalkWorkspace + (size_t) thread_id * GravWalkThreadBytes;
    int *batch = (int *) thread_ws, *batch_pos = batch + GravWalkBatchCap, *ninter = batch + 2 * GravWalkBatchCap;
    void *walk_ws = thread_ws + GravWalkBatchBytes;   /* present only when packet_cap > 0, i.e. when the primary walk has host candidates */
    const int packet_cap = GravWalkPacketCap;
    double local_cost = 0;
    /* what a completed walk hands to the rest of the step: the interaction count is work for the
     * next domain decomposition (gravity_record_walk_work, which the device walk records through
     * too); each thread writes only its own targets, so no synchronization is needed beyond the
     * shared total */
    auto commit_target = [&](int target, int n_interactions)
    {
        gravity_record_walk_work(target, n_interactions);
        gravity_last_ninter_record(target, n_interactions);
        local_cost += n_interactions;
        ProcessedFlag[target] = 1;
    };
    while(1)
    {
        /* The active-list position travels with the particle: the frozen candidacy this call
         * decided is keyed by it, and the batch would otherwise carry only the particle index. */
        int batch_count = 0;
#ifdef _OPENMP
#pragma omp critical(_nextlistgravprim_)
#endif
        {
            while(batch_count < GravWalkBatchCap && BufferFullFlag == 0 && NextParticle < GravPrimaryLoopLen)
            {
                int pos = GravPrimaryCandPos ? GravPrimaryCandPos[NextParticle] : NextParticle;
                int idx = ActiveParticleList[pos];
                NextParticle++;
                if(!ProcessedFlag[idx]) {batch_pos[batch_count] = pos; batch[batch_count++] = idx;}
            }
        }
        if(batch_count == 0) {break;}
        int buffer_full = 0;
        /* SSOT pre-walk candidacy (Mass>0 + Hermite eligibility + needs_new_treeforce);
         * the GPU host-candidate path already applied this filter and carries only
         * candidates here.  Otherwise non-candidates are marked done so the
         * finalization loop skips them, and candidates close up in place so consecutive
         * ones form a packet below. */
        int n_candidates = 0;
        if(GravPrimaryCandidatesPrewalked) {
            n_candidates = batch_count;
        } else {
            for(int b = 0; b < batch_count; b++)
            {
                i = batch[b];
                if(!gravity_treewalk_candidate_prewalk(i, batch_pos[b])) {ProcessedFlag[i]=1; continue;}
                batch[n_candidates++] = i;
            }
        }

#if defined(BOX_PERIODIC) && !defined(GRAVITY_NOT_PERIODIC) && !defined(PMGRID)
        if(Ewald_iter)
        {
            for(int b = 0; b < n_candidates; b++)
            {
                i = batch[b];
                int ret = force_treeevaluate_ewald_correction(i, exportflag, exportnodecount, exportindex);
                if(ret >= 0) {
#ifdef _OPENMP
#pragma omp atomic
#endif
                    Ewaldcount += ret;
                } else {buffer_full = 1; break;}
                ProcessedFlag[i] = 1;
            }
        }
        else
#endif
        {
            /* consecutive candidates walk the tree together, up to the packet capacity at a time; a
             * candidate the pre-pass did not count cannot exist, so a zero capacity means none */
            if(n_candidates > 0 && packet_cap <= 0) {endrun(90001055); break;}
            for(int start = 0; start < n_candidates && !buffer_full; start += packet_cap)
            {
                const int *packet = batch + start;
                int n_packet = n_candidates - start; if(n_packet > packet_cap) {n_packet = packet_cap;}
                int ret = force_treeevaluate(packet, n_packet, packet_cap, ninter, walk_ws, exportflag, exportnodecount, exportindex);
                if(ret > 0) {for(int m = 0; m < n_packet; m++) {commit_target(packet[m], ninter[m]);} continue;}
                if(ret < 0) {buffer_full = 1; break;}
                /* the packet met a pseudo-particle and wrote nothing: each member walks alone,
                 * which records the pseudo-particle for that member as a single walk always has */
                for(int m = 0; m < n_packet; m++)
                {
                    ret = force_treeevaluate(packet + m, 1, packet_cap, ninter, walk_ws, exportflag, exportnodecount, exportindex);
                    if(ret < 0) {buffer_full = 1; break;}
                    commit_target(packet[m], ninter[0]);
                }
            }
        }
        if(buffer_full) {break;}
    } // while loop
    if(local_cost > 0) {
#ifdef _OPENMP
#pragma omp atomic
#endif
        Costtotal += local_cost;
    }
    return NULL;
}






/*! This function sets the (comoving) softening length of all particle types in the table All.ForceSoftening[...].
 We check that the physical softening length is bounded by the Softening-MaxPhys values */
void set_softenings(void)
{
    int i; double soft[6];
    soft[0] = All.SofteningGas;
    soft[1] = All.SofteningHalo;
    soft[2] = All.SofteningDisk;
    soft[3] = All.SofteningBulge;
    soft[4] = All.SofteningStars;
    soft[5] = All.SofteningBndry;
    if(All.ComovingIntegrationOn)
    {
        double soft_temp[6], cf_atime = 1./All.Time;
        soft_temp[0] = All.SofteningGasMaxPhys * cf_atime;
        soft_temp[1] = All.SofteningHaloMaxPhys * cf_atime;
        soft_temp[2] = All.SofteningDiskMaxPhys * cf_atime;
        soft_temp[3] = All.SofteningBulgeMaxPhys * cf_atime;
        soft_temp[4] = All.SofteningStarsMaxPhys * cf_atime;
        soft_temp[5] = All.SofteningBndryMaxPhys * cf_atime;
        for(i=0; i<6; i++) {if(soft_temp[i]<soft[i]) {soft[i]=soft_temp[i];}}
    }
    for(i=0; i<6; i++) {All.ForceSoftening[i] = soft[i] / KERNEL_FAC_FROM_FORCESOFT_TO_PLUMMER;}
    All.MinKernelRadius = All.MinGasKernelRadiusFractional * All.ForceSoftening[0]; /* set the minimum gas kernel length to be used this timestep */
#ifndef SELFGRAVITY_OFF
    if(All.MinKernelRadius <= 5.0*EPSILON_FOR_TREERND_SUBNODE_SPLITTING * All.ForceSoftening[0]) {All.MinKernelRadius = 5.0*EPSILON_FOR_TREERND_SUBNODE_SPLITTING * All.ForceSoftening[0];}
#endif
}


/* The DataIndexTable sorter (data_index_compare / mysort_dataindex) is retired with
 * the gravity export round-trip: the detector never ships or sorts its records. */


#if (SINGLE_STAR_TIMESTEPPING > 0)
void subtract_companion_gravity(int i)
{
    /* Remove contribution to gravitational field and tidal tensor from the stars in the binary to the center of mass */
    double u, dr, fac, fac2, h, h_inv, h3_inv, u2; SymmetricTensor2<MyFloat> tidal_tensorps; int i1, i2;
    dr = P[i].comp_dx.norm();
    h = SinkParticle_GravityKernelRadius;  h_inv = 1.0 / h; h3_inv = h_inv*h_inv*h_inv; u = dr*h_inv; u2=u*u;
    fac = P[i].comp_Mass / (dr*dr*dr); fac2 = 3.0 * P[i].comp_Mass / (dr*dr*dr*dr*dr); /* no softening nonsense */
    if(dr < h) /* second derivatives needed -> calculate them from softened potential */
    {
	    fac = P[i].comp_Mass * kernel_gravity(u, h_inv, h3_inv, 1);
        fac2 = P[i].comp_Mass * kernel_gravity(u, h_inv, h3_inv, 2);
    }
    P[i].COM_GravAccel = P[i].GravAccel - P[i].comp_dx * (fac * All.G); /* this assumes the 'G' has been put into the units for the grav accel */

    /* Adjusting tidal tensor according to terms above */
    tidal_tensorps = P[i].tidal_tensorps - fac2 * outer_product(P[i].comp_dx);
    tidal_tensorps[0][0] += fac; tidal_tensorps[1][1] += fac; tidal_tensorps[2][2] += fac;

#ifdef SINK_OUTPUT_MOREINFO
    printf("Corrected center of mass acceleration %g %g %g tidal tensor diagonal elements %g %g %g \n", P[i].COM_GravAccel[0], P[i].COM_GravAccel[1], P[i].COM_GravAccel[2], tidal_tensorps[0][0],tidal_tensorps[1][1],tidal_tensorps[2][2]);
#endif
    P[i].COM_dt_tidal = sqrt(1.0 / (All.G * tidal_tensorps.frobenius_norm()));
}
#endif

#ifdef ADAPTIVE_TREEFORCE_UPDATE
int needs_new_treeforce(int n){
#ifdef STELLAR_DILATION_LOCAL_FRAME
    /* A total jerk cannot be assigned to the local stellar force or to the
       external frame. Refresh both forces while either clock uses the split. */
    if(P[n].Type == 4
#ifdef HERMITE_INTEGRATION
       && !eligible_for_hermite(n, P)
#endif
       && (timestep_dilation_factor(n, P) < 1. || P[n].StellarDilationCandidate < 1.)) {return 1;}
#endif
#ifdef SINGLE_STAR_SINK_DYNAMICS
    if(P[n].Type == 5) {return 1;} // single-star sinks take a full tree force every step: their dynamics are followed more carefully
#endif
    if(P[n].time_since_last_treeforce >= P[n].tdyn_step_for_treeforce * ADAPTIVE_TREEFORCE_UPDATE) {return 1;}
#ifdef SINGLE_STAR_FB_TIMESTEPLIMIT
    else if(P[n].Type == 0 && P[n].time_since_last_treeforce >= P[n].Min_Sink_FeedbackTime) {return 1;} // gas only, as the feedback-time step limit it serves: we want ejecta to re-calculate their feedback time so they don't get stuck on a short timestep
#endif
    else {return 0;}
}
#endif

/* SSOT pre-walk gravity tree-walk candidacy: true iff active particle i will
 * receive a real tree-force walk this step (and thus consume the installed LET).
 * Shared by the CPU primary, GPU primary, and GPU Ewald walk filters (and, later,
 * the LET-freshness check) so the freshness basis matches the actual LET consumer.
 * Mass>0 enforces the scheduler contract (Mass<=0 = scheduled-for-deletion, never a
 * valid gravity target) uniformly -- a defensive parity guard (the Ewald walk
 * already filtered it; the primary walks relied on the active-list builder and the
 * device early-return). ProcessedFlag is NOT part of candidacy -- it is per-walk
 * done-bookkeeping each caller keeps separately. */
int gravity_treewalk_candidate_prewalk(int i, int ii)
{
    if(P[i].Mass <= 0) {return 0;}
#ifdef HERMITE_INTEGRATION
    if(HermiteOnlyFlag && !eligible_for_hermite(i, P)) {return 0;}
#endif
#ifdef ADAPTIVE_TREEFORCE_UPDATE
    if(!gravity_treeforce_candidate_frozen(ii)) {return 0;}
#else
    (void) ii;
#endif
    return 1;
}
