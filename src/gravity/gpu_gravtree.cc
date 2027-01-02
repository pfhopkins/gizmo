/* gpu_gravtree.cc
 *
 * GPU gravity walk (mode=0 primary-tree path).  Core walk with
 * PMGRID, ADAPTIVE_GRAVSOFT_FORALL, SYMMETRIZE, EVALPOTENTIAL, plus
 * RT cluster payloads (RT_USE_GRAVTREE, GALSF_FB_FIRE_RT_LONGRANGE,
 * CHIMES_STELLAR_FLUXES, RT_USE_TREECOL_FOR_NH, GALSF_RESOLVEDISM_TREECOL_PIXELS).
 *
 * rt_get_source_luminosity() is not GPU-callable; it is pre-computed on CPU
 * for all local particles into a SharedSpace array (d_src_lum) before kernel
 * launch.  Node stellar luminosities come from the SoA extension.
 * rt_kappa() is KOKKOS_INLINE_FUNCTION and runs on device for RT_LEBRON
 * fac_stellum initialisation.
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include <algorithm>
#include <type_traits>
#include <limits>
#ifdef _OPENMP
#include <omp.h>
#endif

#include <Kokkos_Core.hpp>
#include <Kokkos_Sort.hpp>
#if defined(__HIPCC__) && defined(KOKKOS_ENABLE_HIP)
#include <hip/hip_runtime.h>
#elif defined(__CUDACC__) && defined(KOKKOS_ENABLE_CUDA)
#include <cuda_runtime.h>
#endif

#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../core/timestep_control.h"
/* This TU alone exposes the device-callable gravtree source-payload helpers
 * (rt_get_source_luminosity / sink_lum_bol_core / cr_get_source_injection_rate and
 * their stellar-evolution/cosmology leaves), so the source payload can be evaluated
 * on-device at each local particle-open. The compile-time capability predicate
 * GRAVTREE_SOURCE_LAZY_SUPPORTED gates body visibility; the runtime eager/lazy choice
 * is a separate active-count threshold. Must precede the source-helper header includes. */
#ifdef GRAVTREE_SOURCE_LAZY_SUPPORTED
#define GRAVTREE_SOURCE_DEVICE_TU
#endif
#include "../system/gpu_particles_arena.h"
#include "../core/timestep_functions.h"   /* Hermite source eligibility + prediction, shared verbatim with the host walk */
#include "../declarations/gpu_error_check.h"
#include "../declarations/gpu_dispatch_templates.h"   /* the backend's lane count, which decides how lanes spread over targets */
#include "../mesh/device_packet_walk.h"               /* the packet traversal mechanics this walk shares with the neighbour walk */
#include "gpu_gravity_tree.h"
#include "gpu_topology_finalize.h"
#ifndef GPU_TREE_STORAGE_PLACEMENT
#define GPU_TREE_STORAGE_PLACEMENT 0
#endif
#include "../mesh/gpu_neighbor_list.h"            /* the particle touched set's epoch lifecycle (host side) */
#include "../mesh/mode_b_local_walker.h"  /* live host particle shadow */
#include "gpu_gravtree.h"
#include "forcetree.h"
#include "gravity_box_distance.h"   /* shared CPU/GPU gravity box-distance SSOT */
#include "gravtree_opening.h"       /* shared CPU/GPU primary-walk acceptance-geometry predicate (SSOT) */
#include "let_data.h"             /* LET_LEAF_TAG_* + grav_classify_node (import topology vocabulary) */

#include "../mesh/kernel.h"
#include "gravtree_force_kernel.h"  /* shared CPU/GPU accepted-source contribution physics (SSOT) */
#include "gravtree_ewald.h"         /* shared CPU/GPU Ewald image-correction trilinear interp (SSOT) */
#include "gravtree_moment_kernel.h" /* the node-motion arithmetic the drift runs, for predicting a node on read */
#include "pm_highres_region.h"      /* pmforce_is_particle_high_res SSOT (device-callable) */
#include "gravtree_treecol_pixels.h"
/* gravtree_moment_sources.h (the SSOT source-input fill helper) is included further
 * below, AFTER the device-callable source cores, so that in this DEVICE_TU the helper
 * binds its RT/sink/CR calls to the inline device bodies rather than the proto.h host
 * decls. See the source-core include block after the walk-data struct definitions. */


/* Single gate for the Ewald periodic-image POTENTIAL correction added in the
 * primary walk (item #11): pure-tree periodic gravity with potentials requested.
 * Mirrors the CPU gate at forcetree.cc:2299.  Defined once so the four-flag
 * condition lives in one place and is referenced (not re-spelled) at the
 * table-acquire site, the host helper, and the walk body. */
#if defined(EVALPOTENTIAL) && defined(BOX_PERIODIC) && !defined(GRAVITY_NOT_PERIODIC) && !defined(PMGRID)
#define GIZMO_GPU_EWALD_POT_CORRECTION
#endif

/* Globals that live at file-scope in gravtree.cc without a header declaration. */
extern int Ewald_iter;
extern double Costtotal;

/* The measured walk sample is consumed by gravtree.cc after the existing
 * gravity-call reductions, for the ..grav_imbal report only.  GravWork records
 * the raw interaction count: a per-rank rate calibration applied to every
 * particle on the rank fed back into the decomposition (a loaded rank walks
 * cheaper per interaction, so its work was understated and it was given more). */
static double g_gpu_gravity_walk_s = 0.0;
static double g_gpu_gravity_walk_work = 0.0;
static int    g_gpu_gravity_walk_active = 0;

extern "C" void gpu_gravity_walk_stats(double *walk_s, double *walk_work, int *n_active)
{
    if(walk_s) {*walk_s = g_gpu_gravity_walk_s;}
    if(walk_work) {*walk_work = g_gpu_gravity_walk_work;}
    if(n_active) {*n_active = g_gpu_gravity_walk_active;}
}

#ifdef PMGRID
/* Short-range tables live as file-scope (non-static) globals in forcetree.cc.
 * Table length owned by gravtree_force_kernel.h (shared with the CPU walk). */
#define GIZMO_GPU_GRAVTREE_NTAB GRAVTREE_SHORTRANGE_NTAB
extern float shortrange_table[GIZMO_GPU_GRAVTREE_NTAB];
extern float shortrange_table_potential[GIZMO_GPU_GRAVTREE_NTAB];
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
extern float shortrange_table_tidal[GIZMO_GPU_GRAVTREE_NTAB];
#endif
#endif

/* GPU-callable accessor for the cached force-softening kernel radius. Always available
 * (Pp[p].ForceSoftening is populated for every build by compute_all_force_softening()), so the
 * walk can load a leaf's secondary softening unconditionally -- mirrors the CPU
 * ForceSoftening_KernelRadius(). The actual computation lives in
 * compute_force_softening_kernel_radius(p) in forcetree.cc; new softening physics goes there
 * and is picked up here with no GPU-side change. Pp[p].ForceSoftening is the single source of truth. */
static KOKKOS_INLINE_FUNCTION
double gpu_force_softening_kernel_radius(const struct particle_data *Pp, int p)
{
    return Pp[p].ForceSoftening;
}

/* AGS_zeta field is gated (particle_data.h:331) on
 * ADAPTIVE_GRAVSOFT_FORGAS || AGS_KERNELRADIUS_CALCULATION_IS_ACTIVE
 * (the latter auto-defines under FORALL/CBE_INTEGRATOR/DM_FUZZY/SIDM).
 * The accessor must match the field gate — NOT include GALSF_MERGER_STARCLUSTER_PARTICLES
 * alone, which doesn't enable AGS_zeta. */
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || defined(AGS_KERNELRADIUS_CALCULATION_IS_ACTIVE)
static KOKKOS_INLINE_FUNCTION
double gpu_get_ags_zeta(const struct particle_data *Pp, int p)
{
    return Pp[p].AGS_zeta;
}
#endif

/* Permanent invariant guard (always enforced).  A tree-node multipole must never stand in
 * for a particle leaf where any enabled leaf interaction (AGS softening/zeta, ...) distinguishes
 * them.  In the one-shot LET that risk is a foreign TERMINAL node the shared opening predicate wanted
 * to OPEN but cannot descend (nextnode<0): if it is a tagged real single-particle leaf it is routed
 * through particle-leaf secondary semantics below (legal); otherwise it is an unopenable aggregate
 * that would be silently downgraded to a multipole, which is ILLEGAL until an owner-continuation path
 * exists.  The host hard-surfaces (controlled stop) when g_inv_fterm_aggregate>0 after the walk. */
/* Device-written (Kokkos::atomic_add inside the walk) + host-read (report/reset/controlled-stop).
 * On a GPU compiler the storage MUST be device-addressable, so use the same `__managed__` idiom as
 * gpu_device_error_sentinel.h; on the Mac OpenMP build (no GPU compiler) a plain host static suffices
 * (the Kokkos lambda runs on host threads).  Plain `static long long` here built on Mac but failed the
 * Vista nvcc compile (#20096-D: address of a host variable in device code). */
#define GPU_GRAV_SHORTFALL_CAP GRAVITY_SHORTFALL_NODE_CAP
#define GPU_GRAV_SHORTFALL_HT_CAP 8192
static_assert((GPU_GRAV_SHORTFALL_HT_CAP & (GPU_GRAV_SHORTFALL_HT_CAP - 1)) == 0
              && GPU_GRAV_SHORTFALL_HT_CAP >= GPU_GRAV_SHORTFALL_CAP,
              "GPU_GRAV_SHORTFALL_HT_CAP must be a power of 2 >= GPU_GRAV_SHORTFALL_CAP");
#define GPU_GRAV_SHORTFALL_TARGET_CAP 8192
#define GPU_GRAV_SHORTFALL_TARGET_HT_CAP 16384
static_assert((GPU_GRAV_SHORTFALL_TARGET_HT_CAP & (GPU_GRAV_SHORTFALL_TARGET_HT_CAP - 1)) == 0
              && GPU_GRAV_SHORTFALL_TARGET_HT_CAP >= GPU_GRAV_SHORTFALL_TARGET_CAP,
              "GPU_GRAV_SHORTFALL_TARGET_HT_CAP must be a power of 2 >= GPU_GRAV_SHORTFALL_TARGET_CAP");
#if defined(GIZMO_GPU_COMPILER)
static __managed__ long long g_inv_fterm_aggregate = 0;   /* predicate-OPEN foreign terminal, NOT a leaf -> illegal */
static __managed__ long long g_unship_aggregate = 0;      /* ... of which the sender could never have shipped */
static __managed__ int g_shortfall_nodes[GPU_GRAV_SHORTFALL_HT_CAP];
static __managed__ int g_shortfall_count = 0;
static __managed__ int g_shortfall_targets_ht[GPU_GRAV_SHORTFALL_TARGET_HT_CAP];
static __managed__ int g_shortfall_target_count = 0;
#else
static long long g_inv_fterm_aggregate = 0;
static long long g_unship_aggregate = 0;
static int g_shortfall_nodes[GPU_GRAV_SHORTFALL_HT_CAP];
static int g_shortfall_count = 0;
static int g_shortfall_targets_ht[GPU_GRAV_SHORTFALL_TARGET_HT_CAP];
static int g_shortfall_target_count = 0;
#endif
static bool g_shortfall_nodes_inited = false;
static bool g_shortfall_nodes_dirty = true;
static bool g_shortfall_targets_inited = false;
static bool g_shortfall_targets_dirty = true;
static int *g_sf_replay_ids_d = nullptr;
static int *g_sf_replay_cnt_d = nullptr;

static KOKKOS_INLINE_FUNCTION void gpu_grav_record_shortfall_node(int no)
{
    if(no < 0) {return;}
    if(Kokkos::atomic_load(&g_shortfall_count) > GPU_GRAV_SHORTFALL_CAP) {return;}
    unsigned int slot = ((unsigned int) no * 2654435761u) & (GPU_GRAV_SHORTFALL_HT_CAP - 1);
    for(int probe = 0; probe < GPU_GRAV_SHORTFALL_HT_CAP; probe++) {
        const int cur = Kokkos::atomic_load(&g_shortfall_nodes[slot]);
        if(cur == no) {return;}
        if(cur == -1) {
            const int prev = Kokkos::atomic_compare_exchange(&g_shortfall_nodes[slot], -1, no);
            if(prev == -1) {Kokkos::atomic_inc(&g_shortfall_count); return;}
            if(prev == no) {return;}
        }
        slot = (slot + 1u) & (GPU_GRAV_SHORTFALL_HT_CAP - 1);
    }
    Kokkos::atomic_store(&g_shortfall_count, GPU_GRAV_SHORTFALL_CAP + 1);
}

static KOKKOS_INLINE_FUNCTION void gpu_grav_record_shortfall_target(int target)
{
    if(target < 0) {return;}
    if(Kokkos::atomic_load(&g_shortfall_target_count) > GPU_GRAV_SHORTFALL_TARGET_CAP) {return;}
    unsigned int slot = ((unsigned int) target * 2654435761u) & (GPU_GRAV_SHORTFALL_TARGET_HT_CAP - 1);
    for(int probe = 0; probe < GPU_GRAV_SHORTFALL_TARGET_HT_CAP; probe++) {
        const int cur = Kokkos::atomic_load(&g_shortfall_targets_ht[slot]);
        if(cur == target) {return;}
        if(cur == -1) {
            const int prev = Kokkos::atomic_compare_exchange(&g_shortfall_targets_ht[slot], -1, target);
            if(prev == -1) {Kokkos::atomic_inc(&g_shortfall_target_count); return;}
            if(prev == target) {return;}
        }
        slot = (slot + 1u) & (GPU_GRAV_SHORTFALL_TARGET_HT_CAP - 1);
    }
    Kokkos::atomic_store(&g_shortfall_target_count, GPU_GRAV_SHORTFALL_TARGET_CAP + 1);
}

static KOKKOS_INLINE_FUNCTION bool gpu_grav_shortfall_target_contains(int target)
{
    if(target < 0) {return false;}
    unsigned int slot = ((unsigned int) target * 2654435761u) & (GPU_GRAV_SHORTFALL_TARGET_HT_CAP - 1);
    for(int probe = 0; probe < GPU_GRAV_SHORTFALL_TARGET_HT_CAP; probe++) {
        const int cur = g_shortfall_targets_ht[slot];
        if(cur == target) {return true;}
        if(cur == -1) {return false;}
        slot = (slot + 1u) & (GPU_GRAV_SHORTFALL_TARGET_HT_CAP - 1);
    }
    return false;
}

static void gpu_grav_reset_shortfall_nodes(void)
{
    const bool need_clear = !g_shortfall_nodes_inited || g_shortfall_nodes_dirty
        || g_shortfall_count != 0 || g_inv_fterm_aggregate != 0;
    g_inv_fterm_aggregate = 0;
    g_unship_aggregate = 0;
    g_shortfall_count = 0;
    if(need_clear) {
        if(!gizmo_gpu_default_space_is_host()) {
            int *ht = g_shortfall_nodes;
            Kokkos::parallel_for("grav_sf_nodes_clear",
                                 Kokkos::RangePolicy<>(0, GPU_GRAV_SHORTFALL_HT_CAP),
                                 KOKKOS_LAMBDA(const int s) { ht[s] = -1; });
        } else {
            for(int s = 0; s < GPU_GRAV_SHORTFALL_HT_CAP; s++) {g_shortfall_nodes[s] = -1;}
        }
        g_shortfall_nodes_inited = true;
        g_shortfall_nodes_dirty = false;
    }
}

static void gpu_grav_reset_shortfall_targets(void)
{
    const bool need_clear = !g_shortfall_targets_inited || g_shortfall_targets_dirty
        || g_shortfall_target_count != 0;
    g_shortfall_target_count = 0;
    if(need_clear) {
        if(!gizmo_gpu_default_space_is_host()) {
            int *ht = g_shortfall_targets_ht;
            Kokkos::parallel_for("grav_sf_targets_clear",
                                 Kokkos::RangePolicy<>(0, GPU_GRAV_SHORTFALL_TARGET_HT_CAP),
                                 KOKKOS_LAMBDA(const int s) { ht[s] = -1; });
        } else {
            for(int s = 0; s < GPU_GRAV_SHORTFALL_TARGET_HT_CAP; s++) {g_shortfall_targets_ht[s] = -1;}
        }
        g_shortfall_targets_inited = true;
        g_shortfall_targets_dirty = false;
    }
}

static void gpu_grav_flush_shortfall_nodes(void)
{
    if(g_shortfall_count != 0 || g_inv_fterm_aggregate != 0) {g_shortfall_nodes_dirty = true;}
    if(g_shortfall_target_count != 0) {g_shortfall_targets_dirty = true;}
    gravity_note_incomplete_import_count(g_inv_fterm_aggregate);
    gravity_note_unshippable_import(g_unship_aggregate);
    if(g_shortfall_count > 0) {
        int compacted[GPU_GRAV_SHORTFALL_CAP];
        int n_rec = 0;
        int total_found = 0;
        for(int s = 0; s < GPU_GRAV_SHORTFALL_HT_CAP; s++) {
            const int v = g_shortfall_nodes[s];
            if(v >= 0) {
                ++total_found;
                if(n_rec < GPU_GRAV_SHORTFALL_CAP) {compacted[n_rec++] = v;}
            }
        }
        const int overflow = (g_shortfall_count > GPU_GRAV_SHORTFALL_CAP || total_found > GPU_GRAV_SHORTFALL_CAP) ? 1 : 0;
        gravity_note_incomplete_import_nodes(compacted, n_rec, overflow);
    }
}

/* The device replicas of weight_function_for_weighted_motion_smoothing and
 * ags_gravity_kernel_shared_BITFLAG were collapsed into gravtree_force_kernel.h
 * (grav_weight_function_for_weighted_motion_smoothing / gravtree_ags_kernel_shared_bitflag),
 * shared verbatim with the CPU walk. */

/* RT payload data passed to the GPU walk kernel.
 * src_lum[p * N_RT_FREQ_BINS + kf] = per-particle luminosity precomputed on
 * CPU via rt_get_source_luminosity().  Only populated when RT_USE_GRAVTREE is
 * active.  Sized for [NumPart * N_RT_FREQ_BINS] in SharedSpace. */
#ifdef RT_USE_GRAVTREE
#include "../radiation/rt_functions.h"
struct gpu_rt_walk_data_t {
    MyFloat *src_lum;             /* [NumPart * N_RT_FREQ_BINS] */
#ifdef CHIMES_STELLAR_FLUXES
    double  *src_lum_G0;          /* [NumPart * CHIMES_LOCAL_UV_NBINS] */
    double  *src_lum_ion;         /* [NumPart * CHIMES_LOCAL_UV_NBINS] */
#endif
};
#elif defined(RT_USE_TREECOL_FOR_NH)
#include "../eos/eos_functions.h"
#endif

/* Sink radiation payload.  Pre-computed on CPU before the kernel
 * launches because sink_lum_bol() (and, under SINGLE_STAR_SINK_DYNAMICS,
 * calculate_individual_stellar_luminosity()) are not GPU-callable.
 * bh_lum[p]   = sink_lum_bol(P[p].Sink_Mdot, P[p].Sink_Mass, p) when P[p]
 *               is a valid type-5 sink with Mdot>0, else 0.
 * bh_angle[p] = P[p].Sink_Specific_AngMom (if SINK_FOLLOW_ACCRETED_ANGMOM)
 *               or P[p].GradRho otherwise.  Used for angle-weighted
 *               luminosity at particle leafs.  Node-level sink_lum /
 *               sink_lum_grad already live in the SoA. */
/* COSMIC_RAY_SUBGRID_LEBRON payload.  cr_get_source_injection_rate
 * is not GPU-callable so per-particle injection is precomputed on host.
 * t_max_cr = DMIN(1., evaluate_time_since_t_initial_in_Gyr(All.TimeBegin))/
 * UNIT_TIME_IN_GYR, passed as scalar (independent of target). */
#ifdef COSMIC_RAY_SUBGRID_LEBRON
struct gpu_cr_walk_data_t {
    MyFloat *cr_inject;       /* [NumPart] */
    double   t_max_cr;        /* scalar, in code time units */
};
#endif

#ifdef SINK_PHOTONMOMENTUM
struct gpu_sink_walk_data_t {
    MyFloat       *bh_lum;    /* [NumPart] */
    Vec3<MyFloat> *bh_angle;  /* [NumPart] */
};

/* The device replica of sink_fb_angleweight was collapsed into gravtree_force_kernel.h
 * (grav_sink_fb_angleweight, component args), shared verbatim with the host function. */
#endif /* SINK_PHOTONMOMENTUM */

/* ---- Device-callable source cores for the lazy per-open source evaluation ----
 * This TU opens GRAVTREE_SOURCE_DEVICE_TU, so gravtree_moment_sources.h's fill helper is
 * KOKKOS_INLINE here and its RT/sink/CR calls must see the inline device bodies. Pull the
 * enabled families' *_functions.h cores in FIRST (rt_functions.h is already included above
 * under RT_USE_GRAVTREE and transitively carries the stellar-evolution/cosmology + sink
 * leaves; sink/CR are added here for the non-RT source configs). Host/default TUs compile
 * the helper as static-inline against the proto.h host wrappers and skip this block. */
#if defined(GRAVTREE_SOURCE_DEVICE_TU)
#ifdef SINK_PHOTONMOMENTUM
#include "../sinks/sink_functions.h"                       /* sink_lum_bol_core */
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
#include "../eos/cosmic_ray_fluid/cosmic_ray_functions.h"  /* cr_get_source_injection_rate */
#endif
#endif
#include "gravtree_moment_sources.h" /* SSOT per-particle source-input fill helper (static-inline host / KOKKOS_INLINE device) */

/* An int gate read from the target's inputs inside the walk (valid_gas_particle_for_rt, source_gravitates)
 * goes through a volatile local only under nvc++, which constant-propagates the plain gate and
 * miscompiles the branch.  Everywhere else the volatile would force a private-memory store and reload of
 * the gate on every use -- scratch traffic on the per-interaction path -- for nothing. */
#ifdef __NVCOMPILER
#define GRAV_NVCXX_GATE volatile
#else
#define GRAV_NVCXX_GATE
#endif

/* Ewald periodic-image POTENTIAL correction for the primary walk.  Under
 * pure-tree periodic gravity with EVALPOTENTIAL the CPU walk (forcetree.cc)
 * adds mass*ewald_pot_corr(dr) to the potential of every accepted interaction;
 * the GPU primary walk previously added only the short-range potential and left
 * the periodic-image term out (the seeded g_d_potcorr table was never read).
 * This POD carries the device mirror of that table + its interpolation scale
 * into the primary walk.  It is passed UNCONDITIONALLY (one struct, optional
 * fields gated once here) rather than as a stacked-#ifdef parameter; the walk
 * reads it only inside the matching compile gate.  In a healthy run 'active' is
 * always 1: an acquire failure hard-stops the primary walk (the build requires
 * the correction).  'active' is 0 only as a NULL-guard for the graceful drain
 * that follows that endrun. */
struct gpu_ewald_pot_data_t {
    const MyFloat *potcorr;   /* flat [(EN+1)^3] Ewald potential-correction table, or NULL */
    double         fac_intp;  /* table interpolation scale (= g_ewald_fac_intp) */
    int            active;    /* 1 iff potcorr is a valid acquired table */
};

/* Hermite pass state for the device walk. HermiteOnlyFlag and TimeBinActive[] are host
 * globals, so the walk cannot read them; the host snapshots them into a few words and
 * passes them by value (the prediction reads the walk's own drift/kick table view).
 * No device allocation and no per-particle array -- this is the few-body regime, where a
 * pass over the particles would cost more than the walk it serves. */
#ifdef HERMITE_INTEGRATION
struct gpu_hermite_walk_data_t {
    struct HermiteWalkState   state;
#ifdef HERMITE_FOREIGN_SOURCE_TABLE
    const struct hermite_ghost_entry *ghost;   /* owner-side Hermite source table, NULL outside a multi-rank Hermite pass */
    int n_ghost;
    const MyIDType *foreign_leaf_id;           /* ForeignLeafID (SharedSpace), indexed by foreign slot */
#endif
};
#endif

/* A source the walk found standing AHEAD of the walk time.  No drift produces that state, so it is
 * not a case to route around: the walk reads the source as stored, counts it and keeps the first
 * offender, and the host stops the run once the kernel has finished. */
struct gpu_grav_time_fault_t {
    int n_particles, n_nodes;   /* sources found ahead, counted at every read */
    int claimed;                /* the first reader to raise this writes the offender below */
    int first_no;
    integertime first_ti;
};

static KOKKOS_INLINE_FUNCTION void
gpu_grav_note_source_ahead(struct gpu_grav_time_fault_t *fault, int is_node, int no, integertime ti_source)
{
    Kokkos::atomic_add(is_node ? &fault->n_nodes : &fault->n_particles, 1);
    if(Kokkos::atomic_fetch_add(&fault->claimed, 1) == 0) {fault->first_no = no; fault->first_ti = ti_source;}
}

/* Host, once the walk's kernels have finished: a source found ahead of the walk time means this pass
 * read a state no drift produces, so its forces are not valid.  Report the first offender and stop. */
static void gpu_grav_report_time_fault(const char *walk, const struct gpu_grav_time_fault_t *fault, integertime ti, int errorcode)
{
    if(fault->n_particles == 0 && fault->n_nodes == 0) {return;}
    printf("%s: task %d: %d particle and %d node reads found a source AHEAD of the walk time %lld (first: index %d at %lld); no drift produces that state\n",
           walk, ThisTask, fault->n_particles, fault->n_nodes, (long long) ti, fault->first_no, (long long) fault->first_ti);
    fflush(stdout);
    endrun(errorcode);
}

/* This translation unit's SharedSpace mirror of the drift/gravkick tables, allocated on first
 * use and reused.  Every device walk here reads it, to predict a source to the walk time and for
 * the Hermite source prediction.  One storage, because a device symbol cannot be shared across
 * translation units without relocatable device code and a second copy of the same 16 KB table
 * would have to be kept in step with this one.  Stays NULL on a non-cosmological run: the refresh returns an
 * elapsed-time view that reads no table at all. */
static double *tu_drift_kick_table_dev = NULL;
static char   *tu_grav_walk_scratch_buf = NULL;
static size_t  tu_grav_walk_scratch_cap = 0;
static char   *tu_grav_walk_dev_scratch_buf = NULL;
static size_t  tu_grav_walk_dev_scratch_cap = 0;
static int     tu_grav_walk_dev_scratch_in_use = 0;

/* Pre-filtered ascending ActiveParticleList positions for the host walk when
 * gpu_gravtree_walk_primary() routes candidates to the host loop. Owned here
 * and cleared on every walk entry and in gpu_gravtree_tables_release(). */
static std::vector<int> g_grav_host_cand_pos;

extern "C" int gpu_gravtree_host_candidates(const int **pos_out)
{
    if(pos_out) {*pos_out = g_grav_host_cand_pos.empty() ? NULL : g_grav_host_cand_pos.data();}
    return (int) g_grav_host_cand_pos.size();
}

/* Per-particle last-walk interaction count predictor (GravityHostWalkMaxWork).
 * Epoch-stamped uint64_t entries (upper 32 bits = epoch, lower 32 bits = count)
 * avoid O(NumPart) zeroing on domain/rearrange/peano invalidations. Timebin means
 * survive invalidations as fallback estimates for newly moved particles. */
static std::vector<uint64_t> g_last_grav_ninter;
static uint64_t             *g_last_grav_ninter_shared = nullptr;
static size_t                g_last_grav_ninter_shared_len = 0;
static size_t                g_last_grav_ninter_shared_cap = 0;
static uint32_t              g_last_grav_ninter_epoch = 1u;
static long long             g_last_mean_ia_by_bin[TIMEBINS] = {0};
static long long             g_last_max_known_mean_ia = 0;

struct GravWorkEstBinMeans {
    long long by_bin[TIMEBINS];
    long long max_known;
};
static GravWorkEstBinMeans  *g_last_means_dev = nullptr;
static bool                  g_last_means_host_stale = false;

static inline bool gravtree_discrete_device_storage();

static void gravity_last_means_sync_host_if_stale(void)
{
    if(!g_last_means_host_stale || !g_last_means_dev) {return;}
    GravWorkEstBinMeans h_tmp{};
    try {
        Kokkos::DefaultExecutionSpace exec;
        Kokkos::deep_copy(exec,
            Kokkos::View<GravWorkEstBinMeans *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(&h_tmp, 1),
            Kokkos::View<const GravWorkEstBinMeans *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_last_means_dev, 1));
        exec.fence("grav_last_means_sync_host");
        if(!gizmo_gpu_check_last_error("grav_last_means_sync_host", 1, 0)) {
            for(int tb = 0; tb < TIMEBINS; tb++) {g_last_mean_ia_by_bin[tb] = h_tmp.by_bin[tb];}
            g_last_max_known_mean_ia = h_tmp.max_known;
            g_last_means_host_stale = false;
        }
    } catch(...) {}
}

static inline uint64_t *gravity_last_ninter_storage(size_t *len_out)
{
    if(g_last_grav_ninter_shared) {
        if(len_out) {*len_out = g_last_grav_ninter_shared_len;}
        return g_last_grav_ninter_shared;
    }
    if(len_out) {*len_out = g_last_grav_ninter.size();}
    return g_last_grav_ninter.empty() ? nullptr : g_last_grav_ninter.data();
}

static inline bool gravity_last_ninter_is_enabled(void)
{
    return (gizmo_gpu_default_space_is_host() == 0) &&
           (All.GravityHostWalkMaxWork > 0) &&
           (gizmo_gpu_offload_min_count(GPU_OFFLOAD_GRAVITY_WALK) > 0);
}

extern "C" void gravity_last_ninter_invalidate(void)
{
    g_last_grav_ninter_epoch++;
    if(g_last_grav_ninter_epoch == 0u) {
        if(g_last_grav_ninter_shared && g_last_grav_ninter_shared_len > 0) {
            using NinterView = Kokkos::View<uint64_t *, GIZMO_KOKKOS_SHARED_SPACE, Kokkos::MemoryUnmanaged>;
            Kokkos::deep_copy(Kokkos::DefaultExecutionSpace(),
                              NinterView(g_last_grav_ninter_shared, g_last_grav_ninter_shared_len), 0ULL);
            Kokkos::fence("grav_last_ninter_epoch_wrap");
        } else {
            std::fill(g_last_grav_ninter.begin(), g_last_grav_ninter.end(), 0ULL);
        }
        g_last_grav_ninter_epoch = 1u;
    }
}

extern "C" void gravity_last_ninter_free(void)
{
    if(g_last_grav_ninter_shared) {
        Kokkos::fence("grav_last_ninter_free");
        Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_last_grav_ninter_shared);
        g_last_grav_ninter_shared = nullptr;
        g_last_grav_ninter_shared_len = 0;
        g_last_grav_ninter_shared_cap = 0;
    }
    if(g_last_means_dev) {
        Kokkos::fence("grav_last_means_free");
        gizmo_gpu_free_device_unfenced(g_last_means_dev);
        g_last_means_dev = nullptr;
    }
    g_last_means_host_stale = false;
    std::vector<uint64_t>().swap(g_last_grav_ninter);
    g_last_grav_ninter_epoch = 1u;
    for(int tb = 0; tb < TIMEBINS; tb++) {g_last_mean_ia_by_bin[tb] = 0;}
    g_last_max_known_mean_ia = 0;
}

extern "C" void gravity_last_ninter_prepare(int nslots)
{
    if(!gravity_last_ninter_is_enabled() || nslots <= 0) {
        if(g_last_grav_ninter_shared || g_last_grav_ninter.capacity() > 0) {gravity_last_ninter_free();}
        return;
    }
    const size_t need = (size_t) nslots;
    if(gravtree_discrete_device_storage()) {
        /* Single HBM-placed SharedSpace copy: GPU commits/estimates hit HBM with zero XNACK,
         * while rare CPU host-walk fallback reads/writes the exact same authoritative array. */
        if(!g_last_grav_ninter_shared || need > g_last_grav_ninter_shared_cap) {
            const size_t old_len = g_last_grav_ninter_shared ? g_last_grav_ninter_shared_len : g_last_grav_ninter.size();
            size_t new_cap = need + need / 8u + 1024u;
            const size_t want_b = new_cap * sizeof(uint64_t);
            uint64_t *fresh = nullptr;
            if(gizmo_device_has_room(want_b, 0.70)) {
                fresh = (uint64_t *) gizmo_gpu_alloc_shared(want_b, "grav_last_ninter");
            }
            if(!fresh && new_cap != need) {
                new_cap = need;
                const size_t exact_b = new_cap * sizeof(uint64_t);
                if(gizmo_device_has_room(exact_b, 0.70)) {
                    fresh = (uint64_t *) gizmo_gpu_alloc_shared(exact_b, "grav_last_ninter");
                }
            }
            if(fresh) {
                gizmo_gpu_place_shared(fresh, new_cap * sizeof(uint64_t), GPU_TREE_STORAGE_PLACEMENT, "grav_last_ninter");
                using NinterView = Kokkos::View<uint64_t *, GIZMO_KOKKOS_SHARED_SPACE, Kokkos::MemoryUnmanaged>;
                Kokkos::DefaultExecutionSpace exec;
                const size_t copy_n = (old_len < need) ? old_len : need;
                if(g_last_grav_ninter_shared) {
                    if(copy_n > 0) {
                        Kokkos::deep_copy(exec, NinterView(fresh, copy_n), NinterView(g_last_grav_ninter_shared, copy_n));
                    }
                    if(new_cap > copy_n) {
                        Kokkos::deep_copy(exec, NinterView(fresh + copy_n, new_cap - copy_n), 0ULL);
                    }
                    exec.fence("grav_last_ninter_grow");
                    Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_last_grav_ninter_shared);
                } else {
                    if(copy_n > 0) {
                        using HostView = Kokkos::View<const uint64_t *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>;
                        Kokkos::deep_copy(exec, NinterView(fresh, copy_n), HostView(g_last_grav_ninter.data(), copy_n));
                    }
                    if(new_cap > copy_n) {
                        Kokkos::deep_copy(exec, NinterView(fresh + copy_n, new_cap - copy_n), 0ULL);
                    }
                    exec.fence("grav_last_ninter_migrate");
                    std::vector<uint64_t>().swap(g_last_grav_ninter);
                }
                g_last_grav_ninter_shared = fresh;
                g_last_grav_ninter_shared_cap = new_cap;
                g_last_grav_ninter_shared_len = need;
                return;
            }
            /* OOM fallback: migrate live SharedSpace prefix to host vector BEFORE releasing
             * SharedSpace; if host replacement also fails, retain the existing valid prefix. */
            if(g_last_grav_ninter_shared) {
                const size_t copy_n = (g_last_grav_ninter_shared_len < need) ? g_last_grav_ninter_shared_len : need;
                try {
                    std::vector<uint64_t> host_rep(need, 0ULL);
                    if(copy_n > 0) {
                        Kokkos::deep_copy(
                            Kokkos::View<uint64_t *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(host_rep.data(), copy_n),
                            Kokkos::View<const uint64_t *, GIZMO_KOKKOS_SHARED_SPACE, Kokkos::MemoryUnmanaged>(g_last_grav_ninter_shared, copy_n));
                    }
                    Kokkos::fence("grav_last_ninter_oom_release");
                    Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_last_grav_ninter_shared);
                    g_last_grav_ninter_shared = nullptr;
                    g_last_grav_ninter_shared_len = 0;
                    g_last_grav_ninter_shared_cap = 0;
                    g_last_grav_ninter.swap(host_rep);
                } catch(const std::bad_alloc &) {
                    /* Retain existing valid SharedSpace prefix and bounds under double-OOM. */
                }
                return;
            }
        } else {
            if(need > g_last_grav_ninter_shared_len) {
                using NinterView = Kokkos::View<uint64_t *, GIZMO_KOKKOS_SHARED_SPACE, Kokkos::MemoryUnmanaged>;
                Kokkos::DefaultExecutionSpace exec;
                Kokkos::deep_copy(exec,
                                  NinterView(g_last_grav_ninter_shared + g_last_grav_ninter_shared_len,
                                             need - g_last_grav_ninter_shared_len), 0ULL);
                exec.fence("grav_last_ninter_extend");
                g_last_grav_ninter_shared_len = need;
            }
            return;
        }
    }
    if(g_last_grav_ninter_shared) {
        /* Mode transitioned off discrete storage; preserve live prefix into host vector first. */
        const size_t copy_n = (g_last_grav_ninter_shared_len < need) ? g_last_grav_ninter_shared_len : need;
        try {
            std::vector<uint64_t> host_rep(need, 0ULL);
            if(copy_n > 0) {
                Kokkos::deep_copy(
                    Kokkos::View<uint64_t *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(host_rep.data(), copy_n),
                    Kokkos::View<const uint64_t *, GIZMO_KOKKOS_SHARED_SPACE, Kokkos::MemoryUnmanaged>(g_last_grav_ninter_shared, copy_n));
            }
            Kokkos::fence("grav_last_ninter_mode_release");
            Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_last_grav_ninter_shared);
            g_last_grav_ninter_shared = nullptr;
            g_last_grav_ninter_shared_len = 0;
            g_last_grav_ninter_shared_cap = 0;
            g_last_grav_ninter.swap(host_rep);
            return;
        } catch(const std::bad_alloc &) {
            /* Retain existing SharedSpace prefix if host replacement cannot allocate. */
            return;
        }
    }
    if(need > g_last_grav_ninter.size()) {
        try {
            if(need > g_last_grav_ninter.capacity()) {
                g_last_grav_ninter.reserve(need + need / 8u + 1024u);
            }
            g_last_grav_ninter.resize(need, 0ULL);
        } catch(const std::bad_alloc &) {
            gravity_last_ninter_free();
        }
    }
}

extern "C" void gravity_last_ninter_record(int target, int n_interactions)
{
    size_t n = 0;
    uint64_t *buf = gravity_last_ninter_storage(&n);
    if(buf && (unsigned) target < n) {
        buf[(size_t) target] = gravity_last_ninter_pack(g_last_grav_ninter_epoch, n_interactions);
    }
}

extern "C" unsigned int gravity_last_ninter_get(int target)
{
    size_t n = 0;
    const uint64_t *buf = gravity_last_ninter_storage(&n);
    if(!buf || (unsigned) target >= n) {return 0u;}
    const uint64_t packed = buf[(size_t) target];
    return ((uint32_t) (packed >> 32) == g_last_grav_ninter_epoch) ? (unsigned int) (packed & 0xffffffffULL) : 0u;
}

static inline bool gravtree_discrete_device_storage()
{
    return !gizmo_gpu_default_space_is_host()
        && !gizmo_gpu_memory_is_host_coherent()
        && gizmo_particle_storage_device_reads_in_place();
}

/* One ordinary gravity call owns these prewalk outputs in persistent cached HBM slabs
 * (zero per-step alloc/free or global free-fence). On discrete HBM, host mirrors stay lazy
 * and are materialized ONLY on explicit serial boundaries (host fallback, LET retry, or
 * host-only analytic/selfshield paths). `pinned` and `device_only_frozen` protect live sole
 * copies from mid-call HBM trims; `frozen_user_event` is drained inside slab reuse before
 * overwriting or resizing `device_frozen`. */
struct GravityActiveReceipt {
    StepActiveDeviceView active;
    uint64_t gen = 0;
    unsigned char *device_frozen = nullptr;
    size_t frozen_cap = 0;
    float *device_work = nullptr;
    size_t work_cap = 0;
    signed char *device_bin = nullptr;
    size_t bin_cap = 0;
    MyFloat *device_fb = nullptr;
    size_t fb_cap = 0;
    MyFloat *device_sr = nullptr;
    size_t sr_cap = 0;
    MyFloat *device_sc = nullptr;
    size_t sc_cap = 0;
    int valid_count = 0;
    bool valid_frozen = false;
    bool valid_work = false;
    bool valid_bin = false;
    bool valid_fb = false;
    bool valid_st = false;
    bool pinned = false;
    bool device_only_frozen = false;
    void *frozen_user_event = nullptr;
    bool frozen_user_pending = false;

    bool matches(const StepActiveDeviceView &view) const
    {
        return gen != 0 && active.ids && view.is_discrete_device()
            && active.ids == view.ids && active.count == view.count
            && active.layout.generation == view.layout.generation
            && active.time == view.time && active.step == view.step;
    }
};
static GravityActiveReceipt g_gravity_active_receipt;
static uint64_t g_gravity_receipt_gen_seq = 0;
static bool     g_grav_fin_fence_pending = false;

/* Persistent device/pinned scratch for gravity_last_ninter_note_active_means (eliminates
 * per-step device alloc/free fences and packs histogram + work sum into a single D2H copy). */
struct GravMeansOut {
    unsigned long long red[2 * TIMEBINS];
    double sum;
};
static_assert(std::is_trivially_copyable<GravMeansOut>::value, "GravMeansOut must be trivially copyable");
static GravMeansOut *g_grav_means_d_out = nullptr;
static GravMeansOut *g_grav_means_h_out_pin = nullptr;
#if (SINGLE_STAR_TIMESTEPPING > 0)
static int *g_grav_fin_d_bin_ii = nullptr;
static size_t g_grav_fin_d_bin_cap = 0;
static int *g_grav_fin_d_bin_cnt = nullptr;
#endif

static void gravity_require_recovery_drain()
{
    /* Retire users of the retained buffers before cleanup or CPU fallback. */
    try {Kokkos::fence();}
    catch(...) {
        gizmo_fatal_hard_exit_reviewed(90009003, "gravity active receipt: recovery fence failed",
                                      __FILE__, __LINE__, __FUNCTION__);
    }
}

static void grav_fin_flush_pending_fence(const char *tag)
{
    if(!g_grav_fin_fence_pending) {return;}
    try {Kokkos::DefaultExecutionSpace().fence(tag);}
    catch(...) {gravity_require_recovery_drain();}
    (void) gizmo_gpu_check_last_error(tag, 0, 0);
    g_grav_fin_fence_pending = false;
}

void gpu_gravtree_flush_pending_fence(const char *tag)
{
    grav_fin_flush_pending_fence(tag);
}

static void grav_receipt_drain_frozen_user()
{
    auto &receipt = g_gravity_active_receipt;
    if(receipt.device_frozen && receipt.frozen_user_pending) {
        const bool done = receipt.frozen_user_event
            && gizmo_gpu_stream_event_query(receipt.frozen_user_event) == 1;
        if(!done) {
            try {Kokkos::DefaultExecutionSpace().fence("grav_frozen_user_drain");}
            catch(...) {gravity_require_recovery_drain();}
        }
        receipt.frozen_user_pending = false;
    }
}

template <typename T>
static bool grav_receipt_ensure_slab(T *&ptr, size_t &cap, size_t need, const char *tag, bool is_frozen = false)
{
    if(is_frozen) {grav_receipt_drain_frozen_user();}
    if(need == 0) {return true;}
    if(ptr && cap >= need) {return true;}
    size_t want = need + (need >> 2) + 256u;
    if(!gizmo_device_has_room(want * sizeof(T) + 64u, 0.5)) {
        want = need;
        if(!gizmo_device_has_room(want * sizeof(T) + 64u, 0.5)) {return false;}
    }
    T *fresh = (T *) gizmo_gpu_alloc_device(want * sizeof(T), tag);
    if(!fresh && want != need) {
        want = need;
        fresh = (T *) gizmo_gpu_alloc_device(want * sizeof(T), tag);
    }
    if(!fresh) {return false;}
    if(ptr) {
        /* Replacing a cached slab: drain default stream before unfenced free so no prior
         * stream consumer can read the old slab. */
        try {Kokkos::DefaultExecutionSpace().fence("grav_receipt_slab_grow");}
        catch(...) {gravity_require_recovery_drain();}
        gizmo_gpu_free_device_unfenced(ptr);
    }
    ptr = fresh;
    cap = want;
    return true;
}

static void grav_receipt_free_work_slabs_unfenced()
{
    auto &r = g_gravity_active_receipt;
    if(r.device_work) {gizmo_gpu_free_device_unfenced(r.device_work); r.device_work = nullptr; r.work_cap = 0;}
    if(r.device_bin)  {gizmo_gpu_free_device_unfenced(r.device_bin);  r.device_bin = nullptr;  r.bin_cap = 0;}
    if(r.device_fb)   {gizmo_gpu_free_device_unfenced(r.device_fb);   r.device_fb = nullptr;   r.fb_cap = 0;}
    if(r.device_sr)   {gizmo_gpu_free_device_unfenced(r.device_sr);   r.device_sr = nullptr;   r.sr_cap = 0;}
    if(r.device_sc)   {gizmo_gpu_free_device_unfenced(r.device_sc);   r.device_sc = nullptr;   r.sc_cap = 0;}
}

static void grav_means_scratch_release_unfenced(bool free_pinned_host)
{
    if(g_grav_means_d_out) {gizmo_gpu_free_device_unfenced(g_grav_means_d_out); g_grav_means_d_out = nullptr;}
    if(free_pinned_host) {
        if(g_grav_means_h_out_pin) {gizmo_gpu_free_pinned_host(g_grav_means_h_out_pin); g_grav_means_h_out_pin = nullptr;}
    }
#if (SINGLE_STAR_TIMESTEPPING > 0)
    if(g_grav_fin_d_bin_ii)  {gizmo_gpu_free_device_unfenced(g_grav_fin_d_bin_ii);  g_grav_fin_d_bin_ii = nullptr; g_grav_fin_d_bin_cap = 0;}
    if(g_grav_fin_d_bin_cnt) {gizmo_gpu_free_device_unfenced(g_grav_fin_d_bin_cnt); g_grav_fin_d_bin_cnt = nullptr;}
#endif
}

void gpu_gravtree_pin_active_receipt(bool pin)
{
    g_gravity_active_receipt.pinned = pin;
}

bool gpu_gravtree_has_resident_frozen(const StepActiveDeviceView &view)
{
#ifdef ADAPTIVE_TREEFORCE_UPDATE
    const auto &r = g_gravity_active_receipt;
    return r.valid_frozen && r.device_frozen != nullptr && r.matches(view) && r.valid_count >= view.count;
#else
    (void) view;
    return true;
#endif
}

void gpu_gravtree_end_work_receipt()
{
    if(!gizmo_particle_storage_is_device_resident()) {
        grav_fin_flush_pending_fence("gpu_gravtree_finalize_end_work");
    }
    auto &r = g_gravity_active_receipt;
    r.valid_work = false;
    r.valid_bin  = false;
    r.valid_fb   = false;
    r.valid_st   = false;
    r.pinned     = false;
}

const unsigned char *gpu_gravtree_borrow_frozen_device(const StepActiveDeviceView &view, int *n_out)
{
    if(n_out) {*n_out = 0;}
    const auto &receipt = g_gravity_active_receipt;
    if(!receipt.valid_frozen || !receipt.device_frozen || !receipt.matches(view) || receipt.valid_count < view.count) {return nullptr;}
    if(n_out) {*n_out = view.count;}
    return receipt.device_frozen;
}

void gpu_gravtree_note_frozen_device_use()
{
    auto &receipt = g_gravity_active_receipt;
    if(!receipt.device_frozen) {return;}
    if(!receipt.frozen_user_event) {
        receipt.frozen_user_event = gizmo_gpu_stream_event_create();
    }
    if(receipt.frozen_user_event && gizmo_gpu_stream_event_record(receipt.frozen_user_event) == 0) {
        receipt.frozen_user_pending = true;
    } else {
        /* Fallback when stream events are unavailable: drain now so later unfenced frees stay safe. */
        try {Kokkos::DefaultExecutionSpace().fence("grav_frozen_user_sync");}
        catch(...) {gravity_require_recovery_drain();}
        receipt.frozen_user_pending = false;
    }
}

void gpu_gravtree_end_active_receipt()
{
    if(!gizmo_particle_storage_is_device_resident()) {
        grav_fin_flush_pending_fence("gpu_gravtree_finalize_end_active");
    }
    auto &r = g_gravity_active_receipt;
    r.active = StepActiveDeviceView{};
    r.gen = 0;
    r.valid_count = 0;
    r.valid_frozen = false;
    r.valid_work = false;
    r.valid_bin = false;
    r.valid_fb = false;
    r.valid_st = false;
    r.pinned = false;
    r.device_only_frozen = false;
}

void gpu_gravtree_begin_active_receipt(const StepActiveDeviceView &view)
{
    gpu_gravtree_end_active_receipt();
    if(view.ids && view.count > 0 && view.is_discrete_device() && gravtree_discrete_device_storage()
       && gizmo_particle_storage_is_device_resident()) {
        g_gravity_active_receipt.active = view;
        g_gravity_active_receipt.gen = ++g_gravity_receipt_gen_seq;
        if(g_gravity_active_receipt.gen == 0) {g_gravity_active_receipt.gen = ++g_gravity_receipt_gen_seq;}
    }
}

extern "C" int gpu_gravtree_materialize_frozen_host(unsigned char *frozen_out, int n_active)
{
    grav_fin_flush_pending_fence("gpu_gravtree_finalize_mat_frz");
    auto &r = g_gravity_active_receipt;
    if(n_active <= 0) {r.device_only_frozen = false; return 1;}
    if(!frozen_out || !r.valid_frozen || !r.device_frozen || r.valid_count < n_active) {return 0;}
    const Kokkos::DefaultExecutionSpace exec;
    try {
        Kokkos::deep_copy(exec,
                          Kokkos::View<unsigned char*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(frozen_out, (size_t) n_active),
                          Kokkos::View<const unsigned char*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(r.device_frozen, (size_t) n_active));
        exec.fence("grav_materialize_frozen_host");
        if(gizmo_gpu_check_last_error("grav_materialize_frozen_host", n_active, 0)) {return 0;}
        r.device_only_frozen = false;
        return 1;
    } catch(const std::exception &) {
        try {exec.fence("grav_materialize_frozen_host_err");}
        catch(...) {gravity_require_recovery_drain();}
        return 0;
    }
}

extern "C" int gpu_gravtree_materialize_work_host(float *grav_work_out, signed char *grav_work_bin_out,
                                                  MyFloat *feedback_time_out,
                                                  MyFloat *stellar_r_out, MyFloat *stellar_cand_out,
                                                  int n_active)
{
    grav_fin_flush_pending_fence("gpu_gravtree_finalize_mat_wrk");
    const auto &r = g_gravity_active_receipt;
    if(n_active <= 0) {return 1;}
    if(r.valid_count < n_active) {return 0;}
    if(grav_work_out && (!r.valid_work || !r.device_work)) {return 0;}
    if(grav_work_bin_out && (!r.valid_bin || !r.device_bin)) {return 0;}
    if(feedback_time_out && (!r.valid_fb || !r.device_fb)) {return 0;}
    if((stellar_r_out || stellar_cand_out) && (!r.valid_st || !r.device_sr || !r.device_sc)) {return 0;}
    const Kokkos::DefaultExecutionSpace exec;
    try {
        if(grav_work_out) {
            Kokkos::deep_copy(exec,
                              Kokkos::View<float*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(grav_work_out, (size_t) n_active),
                              Kokkos::View<const float*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(r.device_work, (size_t) n_active));
        }
        if(grav_work_bin_out) {
            Kokkos::deep_copy(exec,
                              Kokkos::View<signed char*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(grav_work_bin_out, (size_t) n_active),
                              Kokkos::View<const signed char*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(r.device_bin, (size_t) n_active));
        }
        if(feedback_time_out) {
            Kokkos::deep_copy(exec,
                              Kokkos::View<MyFloat*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(feedback_time_out, (size_t) n_active),
                              Kokkos::View<const MyFloat*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(r.device_fb, (size_t) n_active));
        }
        if(stellar_r_out) {
            Kokkos::deep_copy(exec,
                              Kokkos::View<MyFloat*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(stellar_r_out, (size_t) n_active),
                              Kokkos::View<const MyFloat*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(r.device_sr, (size_t) n_active));
        }
        if(stellar_cand_out) {
            Kokkos::deep_copy(exec,
                              Kokkos::View<MyFloat*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(stellar_cand_out, (size_t) n_active),
                              Kokkos::View<const MyFloat*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(r.device_sc, (size_t) n_active));
        }
        exec.fence("grav_materialize_work_host");
        return gizmo_gpu_check_last_error("grav_materialize_work_host", n_active, 0) == 0 ? 1 : 0;
    } catch(const std::exception &) {
        try {exec.fence("grav_materialize_work_host_err");}
        catch(...) {gravity_require_recovery_drain();}
        return 0;
    }
}

extern "C" void gravity_last_ninter_note_active_means(const int *active_list, int n_active, const float *grav_work_start,
                                                       double *gravwork_delta_sum_out)
{
    if(gravwork_delta_sum_out) {*gravwork_delta_sum_out = 0.0;}
    if(!gravwork_delta_sum_out && !gravity_last_ninter_is_enabled()) {return;}
    if(n_active <= 0) {
        if(!gizmo_particle_storage_is_device_resident()) {
            grav_fin_flush_pending_fence("gpu_gravtree_finalize_means_empty");
        }
        return;
    }
    StepActiveDeviceView active_view;
    const bool borrowed_ids = (active_list == nullptr) && step_borrow_active_device(active_view)
        && active_view.count == n_active && active_view.ids != nullptr;
    const auto &receipt = g_gravity_active_receipt;
    const float *resident_work = (borrowed_ids && receipt.matches(active_view) && receipt.valid_work
                                  && receipt.device_work != nullptr && receipt.valid_count >= n_active)
        ? receipt.device_work : nullptr;
    if(!grav_work_start && !resident_work) {grav_fin_flush_pending_fence("gpu_gravtree_finalize_means_nowrk"); return;}
    if(!borrowed_ids && !active_list) {
        step_materialize_active();
        active_list = ActiveParticleList.data();
        if(!active_list || (int)ActiveParticleList.size() < n_active) {return;}
    }
    long long bin_sum[TIMEBINS] = {0};
    long long bin_cnt[TIMEBINS] = {0};
    bool reduced_on_gpu = false;
    const bool allow_gpu = gizmo_particle_storage_is_device_resident()
        && ((borrowed_ids && gravtree_discrete_device_storage())
            || gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, (long long) n_active));
    if(allow_gpu)
    {
        const size_t idx_b = borrowed_ids ? 0u : (size_t) n_active * sizeof(int);
        const size_t wrk_b = resident_work ? 0u : (size_t) n_active * sizeof(float);
        const size_t out_b = sizeof(GravMeansOut);
        const bool have_persistent = (g_grav_means_d_out != nullptr && receipt.valid_work);
        const size_t room_need = idx_b + wrk_b + (have_persistent ? 0u : out_b) + 64u;
        /* The stock preflight may trim idle buffers, so re-check receipt after it. */
        if(room_need <= 64u || gizmo_device_has_room(room_need, 0.5)) {
            resident_work = (borrowed_ids && receipt.matches(active_view) && receipt.valid_work
                             && receipt.device_work != nullptr && receipt.valid_count >= n_active)
                ? receipt.device_work : nullptr;
            if(!g_grav_means_d_out) {
                g_grav_means_d_out = (GravMeansOut *) gizmo_gpu_alloc_device(out_b, "grav_means_out");
            }
            if(!g_grav_means_h_out_pin && !gizmo_gpu_is_host_backend()) {
                g_grav_means_h_out_pin = (GravMeansOut *) gizmo_gpu_alloc_pinned_host(out_b, "grav_means_h_out");
            }
            int *d_idx_alloc = borrowed_ids ? nullptr : (int *) gizmo_gpu_alloc_device(idx_b, "grav_means_idx");
            const int *d_idx = borrowed_ids ? active_view.ids : d_idx_alloc;
            float *d_wrk_alloc = (d_idx && !resident_work && grav_work_start)
                ? (float *) gizmo_gpu_alloc_device((size_t) n_active * sizeof(float), "grav_means_wrk") : nullptr;
            const float *d_wrk = resident_work ? resident_work : d_wrk_alloc;
            GravMeansOut *d_out = g_grav_means_d_out;
            if(d_idx && d_wrk && d_out) {
                const Kokkos::DefaultExecutionSpace exec;
                GravMeansOut h_out_stack{};
                GravMeansOut *h_out = g_grav_means_h_out_pin ? g_grav_means_h_out_pin : &h_out_stack;
                unsigned long long *d_red = d_out->red;
                double *d_sum = &d_out->sum;
                try {
                    GIZMO_GPU_ENSURE_ALL_FRESH();
                    if(d_idx_alloc) {
                        Kokkos::deep_copy(exec,
                                          Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_idx_alloc, (size_t) n_active),
                                          Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(active_list, (size_t) n_active));
                    }
                    if(d_wrk_alloc) {
                        Kokkos::deep_copy(exec,
                                          Kokkos::View<float*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_wrk_alloc, (size_t) n_active),
                                          Kokkos::View<const float*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(grav_work_start, (size_t) n_active));
                    }
                    const struct particle_data *kp = P;
                    const int team_sz = gizmo_gpu_default_space_is_host() ? 1 : 256;
                    const int n_teams = (n_active > 65536) ? 256 : ((n_active + 255) / 256);
                    using TeamPol = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>;
                    using ScratchView = Kokkos::View<unsigned long long*,
                        Kokkos::DefaultExecutionSpace::scratch_memory_space,
                        Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
                    using SumScratchView = Kokkos::View<double*,
                        Kokkos::DefaultExecutionSpace::scratch_memory_space,
                        Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
                    const size_t shmem_b = ScratchView::shmem_size(2 * TIMEBINS) + SumScratchView::shmem_size(1);
                    const bool async_dev_means = (gravwork_delta_sum_out == nullptr && !d_idx_alloc && !d_wrk_alloc
                                                  && !gizmo_gpu_default_space_is_host());
                    if(async_dev_means && !g_last_means_dev && gizmo_device_has_room(sizeof(GravWorkEstBinMeans) + 64u, 0.5)) {
                        g_last_means_dev = (GravWorkEstBinMeans *) gizmo_gpu_alloc_device(sizeof(GravWorkEstBinMeans), "grav_last_means_dev");
                        if(g_last_means_dev) {
                            GravWorkEstBinMeans init_m{};
                            for(int tb = 0; tb < TIMEBINS; tb++) {init_m.by_bin[tb] = g_last_mean_ia_by_bin[tb];}
                            init_m.max_known = g_last_max_known_mean_ia;
                            Kokkos::deep_copy(exec,
                                Kokkos::View<GravWorkEstBinMeans *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_last_means_dev, 1),
                                Kokkos::View<const GravWorkEstBinMeans *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(&init_m, 1));
                            exec.fence("grav_last_means_init");
                        }
                    }
                    const bool do_async_means = async_dev_means && (g_last_means_dev != nullptr);
                    GravWorkEstBinMeans *d_means_out = do_async_means ? g_last_means_dev : nullptr;
                    if(n_teams == 1) {
                        /* Single-team fast path (all <= 256 active ranks): zero + reduce + write
                         * d_red/d_sum (and update d_means_out in place when async) in ONE kernel! */
                        TeamPol pol(exec, 1, team_sz);
                        pol.set_scratch_size(0, Kokkos::PerTeam(shmem_b));
                        Kokkos::parallel_for("gpu_grav_note_active_means_1t", pol,
                                             KOKKOS_LAMBDA(const TeamPol::member_type &team) {
                            ScratchView s_red(team.team_scratch(0), 2 * TIMEBINS);
                            SumScratchView s_sum(team.team_scratch(0), 1);
                            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, 2 * TIMEBINS),
                                                 [&](const int k) { s_red(k) = 0ULL; });
                            Kokkos::single(Kokkos::PerTeam(team), [&]() {s_sum(0) = 0.0;});
                            team.team_barrier();
                            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_active),
                                                 [&](const int ii) {
                                const int i = d_idx[ii];
                                const double dw = (double) kp[i].GravWork - (double) d_wrk[ii];
                                Kokkos::atomic_add(&s_sum(0), dw);
                                if(dw > 0.0) {
                                    const int tb = (int) kp[i].TimeBin;
                                    if(tb >= 0 && tb < TIMEBINS) {
                                        Kokkos::atomic_add(&s_red(tb), (unsigned long long) (dw + 0.5));
                                        Kokkos::atomic_add(&s_red(TIMEBINS + tb), 1ULL);
                                    }
                                }
                            });
                            team.team_barrier();
                            if(d_means_out) {
                                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                                    long long mx = 0;
                                    for(int tb = 0; tb < TIMEBINS; tb++) {
                                        const long long cnt = (long long) s_red(TIMEBINS + tb);
                                        if(cnt > 0) {
                                            const long long sm = (long long) s_red(tb);
                                            const long long mn = (sm + cnt - 1) / cnt;
                                            d_means_out->by_bin[tb] = (mn > 0) ? mn : 1;
                                        }
                                        if(d_means_out->by_bin[tb] > mx) {mx = d_means_out->by_bin[tb];}
                                    }
                                    d_means_out->max_known = mx;
                                });
                            } else {
                                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, 2 * TIMEBINS),
                                                     [&](const int k) { d_red[k] = s_red(k); });
                                Kokkos::single(Kokkos::PerTeam(team), [&]() { *d_sum = s_sum(0); });
                            }
                        });
                    } else {
                        Kokkos::deep_copy(exec,
                                          Kokkos::View<char*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(reinterpret_cast<char *>(d_out), out_b),
                                          (char) 0);
                        TeamPol pol(exec, n_teams, team_sz);
                        pol.set_scratch_size(0, Kokkos::PerTeam(shmem_b));
                        Kokkos::parallel_for("gpu_grav_note_active_means", pol,
                                             KOKKOS_LAMBDA(const TeamPol::member_type &team) {
                            ScratchView s_red(team.team_scratch(0), 2 * TIMEBINS);
                            SumScratchView s_sum(team.team_scratch(0), 1);
                            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, 2 * TIMEBINS),
                                                 [&](const int k) { s_red(k) = 0ULL; });
                            Kokkos::single(Kokkos::PerTeam(team), [&]() {s_sum(0) = 0.0;});
                            team.team_barrier();
                            const int tid = team.league_rank();
                            const int ntm = team.league_size();
                            const int lo = (int) (((long long) tid * (long long) n_active) / (long long) ntm);
                            const int hi = (int) (((long long) (tid + 1) * (long long) n_active) / (long long) ntm);
                            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, lo, hi),
                                                 [&](const int ii) {
                                const int i = d_idx[ii];
                                const double dw = (double) kp[i].GravWork - (double) d_wrk[ii];
                                Kokkos::atomic_add(&s_sum(0), dw);
                                if(dw > 0.0) {
                                    const int tb = (int) kp[i].TimeBin;
                                    if(tb >= 0 && tb < TIMEBINS) {
                                        Kokkos::atomic_add(&s_red(tb), (unsigned long long) (dw + 0.5));
                                        Kokkos::atomic_add(&s_red(TIMEBINS + tb), 1ULL);
                                    }
                                }
                            });
                            team.team_barrier();
                            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, 2 * TIMEBINS),
                                                 [&](const int k) {
                                const unsigned long long v = s_red(k);
                                if(v) {Kokkos::atomic_add(&d_red[k], v);}
                            });
                            team.team_barrier();
                            Kokkos::single(Kokkos::PerTeam(team), [&]() {Kokkos::atomic_add(d_sum, s_sum(0));});
                        });
                        if(d_means_out) {
                            Kokkos::parallel_for("gpu_grav_note_active_means_commit", Kokkos::RangePolicy<>(exec, 0, 1),
                                                 KOKKOS_LAMBDA(const int) {
                                long long mx = 0;
                                for(int tb = 0; tb < TIMEBINS; tb++) {
                                    const long long cnt = (long long) d_red[TIMEBINS + tb];
                                    if(cnt > 0) {
                                        const long long sm = (long long) d_red[tb];
                                        const long long mn = (sm + cnt - 1) / cnt;
                                        d_means_out->by_bin[tb] = (mn > 0) ? mn : 1;
                                    }
                                    if(d_means_out->by_bin[tb] > mx) {mx = d_means_out->by_bin[tb];}
                                }
                                d_means_out->max_known = mx;
                            });
                        }
                    }
                    if(do_async_means) {
                        g_last_means_host_stale = true;
                        g_grav_fin_fence_pending = true;
                        return;
                    }
                    if(g_grav_means_h_out_pin) {
                        Kokkos::deep_copy(exec,
                                          Kokkos::View<char*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(reinterpret_cast<char *>(h_out), out_b),
                                          Kokkos::View<const char*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(reinterpret_cast<const char *>(d_out), out_b));
                    } else {
                        Kokkos::deep_copy(exec,
                                          Kokkos::View<char*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(reinterpret_cast<char *>(h_out), out_b),
                                          Kokkos::View<const char*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(reinterpret_cast<const char *>(d_out), out_b));
                    }
                    exec.fence("gpu_grav_note_active_means");
                    g_grav_fin_fence_pending = false;
                    if(!gizmo_gpu_check_last_error("gpu_grav_note_active_means", n_active, 0)) {
                        for(int tb = 0; tb < TIMEBINS; tb++) {
                            bin_sum[tb] = (long long) h_out->red[tb];
                            bin_cnt[tb] = (long long) h_out->red[TIMEBINS + tb];
                        }
                        reduced_on_gpu = true;
                        if(gravwork_delta_sum_out) {*gravwork_delta_sum_out = h_out->sum;}
                    }
                } catch(const std::exception &) {
                    try {exec.fence("gpu_grav_note_active_means_err");}
                    catch(...) {gravity_require_recovery_drain();}
                }
            }
            if(d_wrk_alloc) {gizmo_gpu_free_device_unfenced(d_wrk_alloc);}
            if(d_idx_alloc) {gizmo_gpu_free_device_unfenced(d_idx_alloc);}
        }
    }
    if(!reduced_on_gpu)
    {
    grav_fin_flush_pending_fence("gpu_gravtree_finalize_means_host");
    std::vector<float> lazy_work_host;
    if(!grav_work_start) {
        lazy_work_host.resize((size_t) n_active, 0.0f);
        if(!gpu_gravtree_materialize_work_host(lazy_work_host.data(), nullptr, nullptr, nullptr, nullptr, n_active)) {
            return;
        }
        grav_work_start = lazy_work_host.data();
    }
    if(!active_list) {
        step_materialize_active();
        active_list = ActiveParticleList.data();
        if(!active_list || (int)ActiveParticleList.size() < n_active) {return;}
    }
#ifdef _OPENMP
    if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_active)) {
#pragma omp parallel
        {
            long long local_sum[TIMEBINS] = {0};
            long long local_cnt[TIMEBINS] = {0};
            double local_work = 0.0;
#pragma omp for schedule(static)
            /* Note: P[i].GravWork is a float accumulator, so incremental dw loses LSB
             * resolution once GravWork >= 2^24; acceptable here since this feeds routing only. */
            for(int ii = 0; ii < n_active; ii++) {
                const int i = active_list[ii];
                const double dw = (double) P[i].GravWork - (double) grav_work_start[ii];
                local_work += dw;
                if(dw > 0.0) {
                    const int tb = P[i].TimeBin;
                    if(tb >= 0 && tb < TIMEBINS) {
                        local_sum[tb] += (long long) (dw + 0.5);
                        local_cnt[tb] += 1;
                    }
                }
            }
#pragma omp critical(grav_last_ninter_bin_means)
            {
                for(int tb = 0; tb < TIMEBINS; tb++) {
                    bin_sum[tb] += local_sum[tb];
                    bin_cnt[tb] += local_cnt[tb];
                }
                if(gravwork_delta_sum_out) {*gravwork_delta_sum_out += local_work;}
            }
        }
    } else
#endif
    {
        for(int ii = 0; ii < n_active; ii++) {
            const int i = active_list[ii];
            const double dw = (double) P[i].GravWork - (double) grav_work_start[ii];
            if(gravwork_delta_sum_out) {*gravwork_delta_sum_out += dw;}
            if(dw > 0.0) {
                const int tb = P[i].TimeBin;
                if(tb >= 0 && tb < TIMEBINS) {
                    bin_sum[tb] += (long long) (dw + 0.5);
                    bin_cnt[tb] += 1;
                }
            }
        }
    }
    }
    if(!gravity_last_ninter_is_enabled()) {return;}
    gravity_last_means_sync_host_if_stale();
    long long max_mean = 0;
    for(int tb = 0; tb < TIMEBINS; tb++) {
        if(bin_cnt[tb] > 0) {
            const long long mean_tb = (bin_sum[tb] + bin_cnt[tb] - 1) / bin_cnt[tb];
            g_last_mean_ia_by_bin[tb] = (mean_tb > 0) ? mean_tb : 1;
        }
        if(g_last_mean_ia_by_bin[tb] > max_mean) {max_mean = g_last_mean_ia_by_bin[tb];}
    }
    g_last_max_known_mean_ia = max_mean;
    if(g_last_means_dev) {
        GravWorkEstBinMeans h_sync{};
        for(int tb = 0; tb < TIMEBINS; tb++) {h_sync.by_bin[tb] = g_last_mean_ia_by_bin[tb];}
        h_sync.max_known = g_last_max_known_mean_ia;
        try {
            Kokkos::DefaultExecutionSpace exec;
            Kokkos::deep_copy(exec,
                Kokkos::View<GravWorkEstBinMeans *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_last_means_dev, 1),
                Kokkos::View<const GravWorkEstBinMeans *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(&h_sync, 1));
            exec.fence("grav_last_means_sync_dev");
            g_last_means_host_stale = false;
        } catch(...) {}
    }
}

struct GravWorkEstAgg {
    long long est_total;
    unsigned int max_known;
    KOKKOS_INLINE_FUNCTION void operator+=(const GravWorkEstAgg &o) {
        est_total += o.est_total;
        if(o.max_known > max_known) {max_known = o.max_known;}
    }
};

static long long gravity_walk_estimate_work_device(const int *d_idx, int n_active,
                                                   const struct particle_data *P_dev,
                                                   unsigned int *max_known_out)
{
    if(!gravity_last_ninter_is_enabled() || !d_idx || n_active <= 0 || !P_dev) {
        if(max_known_out) {*max_known_out = 0u;}
        return 0;
    }
    const uint64_t *d_ninter = g_last_grav_ninter_shared;
    const size_t n_ninter = d_ninter ? g_last_grav_ninter_shared_len : 0u;
    const uint32_t epoch = g_last_grav_ninter_epoch;
    const GravWorkEstBinMeans *d_means = g_last_means_dev;
    GravWorkEstBinMeans means{};
    if(!d_means) {
        for(int tb = 0; tb < TIMEBINS; tb++) {means.by_bin[tb] = g_last_mean_ia_by_bin[tb];}
        means.max_known = g_last_max_known_mean_ia;
    }

    GravWorkEstAgg agg{0LL, 0u};
    Kokkos::parallel_reduce("grav_estimate_work_dev", Kokkos::RangePolicy<>(0, n_active),
        KOKKOS_LAMBDA(const int a, GravWorkEstAgg &loc) {
            const int i = d_idx[a];
            unsigned int known = 0u;
            if(d_ninter && (unsigned) i < n_ninter) {
                const uint64_t packed = d_ninter[(size_t) i];
                if((uint32_t) (packed >> 32) == epoch) {known = (unsigned int) (packed & 0xffffffffULL);}
            }
            if(known > 0u) {
                if(known > loc.max_known) {loc.max_known = known;}
                loc.est_total += (long long) known;
            } else {
                const int tb = P_dev[i].TimeBin;
                const long long tb_mean = (tb >= 0 && tb < TIMEBINS) ? (d_means ? d_means->by_bin[tb] : means.by_bin[tb]) : 0LL;
                const long long imp = (tb_mean > 0) ? tb_mean : (d_means ? d_means->max_known : means.max_known);
                loc.est_total += imp;
            }
        }, agg);
    if(max_known_out) {*max_known_out = agg.max_known;}
    return agg.est_total;
}

static long long gravity_walk_estimate_work(const int *idx, int n_active, unsigned int *max_known_out)
{
    unsigned int max_known = 0u;
    long long est_total = 0;
    if(!gravity_last_ninter_is_enabled() || !idx || n_active <= 0) {
        if(max_known_out) {*max_known_out = 0u;}
        return 0;
    }
    gravity_last_means_sync_host_if_stale();
    for(int a = 0; a < n_active; a++) {
        const int i = idx[a];
        const unsigned int known = gravity_last_ninter_get(i);
        if(known > 0u) {
            if(known > max_known) {max_known = known;}
            est_total += (long long) known;
        } else {
            const int tb = P[i].TimeBin;
            const long long imp = (tb >= 0 && tb < TIMEBINS && g_last_mean_ia_by_bin[tb] > 0)
                                      ? g_last_mean_ia_by_bin[tb]
                                      : g_last_max_known_mean_ia;
            est_total += imp;
        }
    }
    if(max_known_out) {*max_known_out = max_known;}
    return est_total;
}

static int g_grav_active_ranks_on_gpu = 0;
static int g_grav_local_heavy_on_gpu  = 0;
static int g_grav_solo_comm_checked   = 0;
static int g_grav_solo_comm_enabled   = 0;

extern "C" void gpu_gravtree_reset_solo_comm_cache(void)
{
    g_grav_solo_comm_checked = 0;
    g_grav_solo_comm_enabled = 0;
}

/* Collective on GizmoGpuComm (every rank enters gpu_gravtree_walk_primary when Ewald_iter==0):
 * count sibling ranks sharing this physical GPU that actually demand GPU offload on this step
 * (either above GravityHostWalkBelowActive, or >= 256 candidates with estimated gravity work
 * >= 256 * GravityHostWalkMaxWork or single-element straggler >= 1024 * GravityHostWalkMaxWork).
 * Light sibling ranks that will run on host CPU in milliseconds do not cancel solo_gpu_step for
 * an overloaded galactic-core straggler sharing the GPU.
 * On first call, check collectively (MPI_LAND) whether every rank on this GPU is coherent and
 * device-resident; system-memory and discrete-GPU ranks then pay zero per-step collective cost. */
static void gpu_gravtree_s3_node_entry_ex(const int *idx, const int *d_idx,
                                          const struct particle_data *P_dev, int local_n_active);

static void gpu_gravtree_sync_active_ranks_on_gpu_ex(const int *idx, const int *d_idx,
                                                     const struct particle_data *P_dev, int num_active_cands)
{
    int active_on_gpu = 0;
    int local_heavy = 0;
    if(GizmoGpuComm != MPI_COMM_NULL && GizmoRanksPerGpu > 1) {
        if(!g_grav_solo_comm_checked) {
            int local_ok = (gizmo_gpu_memory_is_host_coherent() && gizmo_particle_storage_is_device_resident()) ? 1 : 0;
            int all_ok = 0;
            MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_LAND, GizmoGpuComm);
            g_grav_solo_comm_enabled = all_ok;
            g_grav_solo_comm_checked = 1;
        }
        if(g_grav_solo_comm_enabled) {
            int local_will_gpu = 0;
            if(num_active_cands > 0) {
                if(!gravity_walk_route_to_host(num_active_cands)) {
                    local_will_gpu = 1;
                } else if(idx != nullptr && gravity_last_ninter_is_enabled()) {
                    const long long per_part_cap = (long long) All.GravityHostWalkMaxWork;
                    unsigned int max_known = 0u;
                    const long long est_total = gravity_walk_estimate_work(idx, num_active_cands, &max_known);
                    if((long long) max_known >= per_part_cap * 1024LL
                       || (num_active_cands >= 64 && est_total >= per_part_cap * 1800LL)
                       || (num_active_cands >= 256 && est_total >= per_part_cap * 256LL)) {
                        local_will_gpu = 1;
                    }
                }
            }
            local_heavy = (local_will_gpu && num_active_cands >= 256) ? 1 : 0;
            MPI_Allreduce(&local_will_gpu, &active_on_gpu, 1, MPI_INT, MPI_SUM, GizmoGpuComm);
        }
    }
    g_grav_active_ranks_on_gpu = active_on_gpu;
    g_grav_local_heavy_on_gpu  = local_heavy;
    gpu_gravtree_s3_node_entry_ex(idx, d_idx, P_dev, num_active_cands);
}

static void gpu_gravtree_sync_active_ranks_on_gpu(const int *idx, int num_active_cands)
{
    gpu_gravtree_sync_active_ranks_on_gpu_ex(idx, nullptr, nullptr, num_active_cands);
}

extern "C" int gravity_walk_should_override_host_to_gpu(const int *idx, int n_active)
{
    if(!gravity_last_ninter_is_enabled() || !idx || n_active <= 0) {return 0;}
    const long long per_part_cap = (long long) All.GravityHostWalkMaxWork;
    if(gizmo_gpu_memory_is_host_coherent()) {
        /* On coherent CPU+GPU machines (Grace-Hopper/Blackwell), tiny-N cooperative GPU
         * walks (< 64 actives) pay full-tree device node-drift + low-occupancy walk overhead
         * and run much slower than host OpenMP threads; keep MIN_ACTIVE=64 and high single_cap
         * for both system-memory and HBM modes. A lone heavy rank sharing a GPU uses a
         * lower rank work cap once it has at least 256 candidates (while light sibling ranks
         * keep min_active=64). With several heavy ranks sharing a GPU, use 768x (~12.6M
         * interactions/rank) at n_active >= 8192 (full GPU occupancy): small/mid-N bins
         * (< 8192 actives/rank, e.g. firebig 3^8..3^10) stay on host OpenMP at 1800x without
         * GPU oversubscription, while heavy aged-tree bins with >= 8192 actives/rank
         * (e.g. fire2ics 3^12, firebig 3^11..3^12) offload cleanly to GPU. */
        const long long rpg = (GizmoRanksPerGpu > 1) ? (long long) GizmoRanksPerGpu : 1LL;
        const bool dev_res = (gizmo_particle_storage_is_device_resident() != 0);
        const bool solo_gpu_step = (rpg > 1LL && dev_res &&
                                    g_grav_active_ranks_on_gpu == 1 && g_grav_local_heavy_on_gpu != 0);
        long long rank_mult;
        int min_active = 64;
        if(rpg == 1LL) {
            rank_mult = dev_res ? 256LL : 1800LL;
        } else if(solo_gpu_step) {
            rank_mult = 256LL;
            min_active = 256;
        } else {
            rank_mult = (n_active >= 8192) ? 768LL : 1800LL;
        }
        static constexpr long long GRAV_HOST_WALK_SINGLE_MULT = 1024LL;
        const long long rank_work_cap = per_part_cap * rank_mult;
        const long long single_cap    = per_part_cap * GRAV_HOST_WALK_SINGLE_MULT;
        unsigned int max_known = 0u;
        const long long est_total = gravity_walk_estimate_work(idx, n_active, &max_known);
        return ((long long) max_known >= single_cap ||
                (n_active >= min_active && est_total >= rank_work_cap)) ? 1 : 0;
    }
    /* Discrete-GPU rank-local work cap: 576 * GravityHostWalkMaxWork (~9.4M interactions at
     * default 16384), plus 4x recorded single-element straggler override. */
    static constexpr long long GRAV_HOST_WALK_RANK_WORK_MULT = 576LL;
    static constexpr long long GRAV_HOST_WALK_SINGLE_MULT    = 4LL;
    const long long rank_work_cap = per_part_cap * GRAV_HOST_WALK_RANK_WORK_MULT;
    const long long single_cap    = per_part_cap * GRAV_HOST_WALK_SINGLE_MULT;
    unsigned int max_known = 0u;
    const long long est_total = gravity_walk_estimate_work(idx, n_active, &max_known);
    return ((long long) max_known >= single_cap || est_total >= rank_work_cap) ? 1 : 0;
}

/* Compact device-HBM pre-drifted leaf cache for gpu_grav_load_leaf().
 * Built only on GPU backends for large or heavy walks (num_active > 256 &&
 * (num_active * 64 >= NumPart || estimated_work >= 4 * NumPart)) so small-N
 * low-work steps stay strictly O(N_active). Populated via the SSOT
 * gpu_grav_particle_source_at() and gpu_force_softening_kernel_radius() helpers
 * in double precision for 0-ULP parity. */
#if !defined(SPECIAL_POINT_MOTION) && !defined(SPECIAL_POINT_WEIGHTED_MOTION) && !defined(HERMITE_INTEGRATION) && !defined(DM_SCALARFIELD_SCREENING) && !defined(GRAVITY_SPHERICAL_SYMMETRY)
#define GIZMO_GPU_GRAV_LEAF_PACK_ENABLED 1
#if defined(COMPUTE_JERK_IN_GRAVTREE) || defined(SINK_DYNFRICTION_FROMTREE) || defined(SINK_CALC_DISTANCES) || defined(STELLAR_DILATION_LOCAL_FRAME)
#define GIZMO_GPU_GRAV_LEAF_PACK_WITH_VEL 1
struct alignas(32) gpu_grav_leaf_pack_t {
    double pos[3];
    double mass;
    double h_p;
    double zeta_sec;
    double vel[3];
    double max_feedback_vel;
    int    type;
    int    _pad0;
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
    double dustmass;
#else
    double _pad1;
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    MyFloat tidal_tensorps_prevstep[6];
#endif
};
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
static_assert((sizeof(gpu_grav_leaf_pack_t) % 32) == 0, "gpu_grav_leaf_pack_t with tidal must be 32-byte aligned");
#else
static_assert(sizeof(gpu_grav_leaf_pack_t) == 96, "gpu_grav_leaf_pack_t with velocity must span 96 bytes");
#endif
#else
struct alignas(32) gpu_grav_leaf_pack_t {
    double pos[3];
    double mass;
    double h_p;
    double zeta_sec;
    int    type;
    int    _pad0;
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
    double dustmass;
#else
    double _pad1;
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    MyFloat tidal_tensorps_prevstep[6];
#endif
};
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
static_assert((sizeof(gpu_grav_leaf_pack_t) % 32) == 0, "gpu_grav_leaf_pack_t with tidal must be 32-byte aligned");
#else
static_assert(sizeof(gpu_grav_leaf_pack_t) == 64, "gpu_grav_leaf_pack_t must span one 64-byte cache line");
#endif
#endif

static gpu_grav_leaf_pack_t *g_grav_leaf_pack = NULL;
static int                   g_grav_leaf_pack_cap = 0;
static int                   g_grav_leaf_pack_in_use = 0;
static uint64_t              g_grav_leaf_pack_ipc_gen = 0;
static int                   g_grav_leaf_pack_ipc_exported = 0;
static uint64_t              g_grav_ext_ipc_gen_seq = 1;

#if ((defined(__HIPCC__) && defined(KOKKOS_ENABLE_HIP)) || (defined(__CUDACC__) && defined(KOKKOS_ENABLE_CUDA))) \
    && defined(GIZMO_GPU_GRAV_LEAF_PACK_ENABLED) \
    && !defined(HERMITE_INTEGRATION) \
    && !defined(SPECIAL_POINT_MOTION) && !defined(SPECIAL_POINT_WEIGHTED_MOTION) \
    && !defined(DM_SCALARFIELD_SCREENING) \
    && !(defined(SINK_ALPHADISK_ACCRETION) && defined(RT_USE_TREECOL_FOR_NH))
#define GIZMO_GRAV_S3_LEASE_ENABLED 1
static int  grav_s3_trim_if_idle(void);
static bool grav_s3_is_current_donor(void);
static inline void *grav_s3_alloc_raw_ipc_fwd(size_t bytes, const char *label)
{
#if (defined(__HIPCC__) && defined(KOKKOS_ENABLE_HIP)) || (defined(__CUDACC__) && defined(KOKKOS_ENABLE_CUDA))
    return gizmo_gpu_alloc_mpi_direct(bytes, label);
#else
    (void) bytes; (void) label;
    return nullptr;
#endif
}
static inline void grav_s3_free_raw_ipc_fwd(void *ptr)
{
    if(!ptr) {return;}
#if (defined(__HIPCC__) && defined(KOKKOS_ENABLE_HIP)) || (defined(__CUDACC__) && defined(KOKKOS_ENABLE_CUDA))
    gizmo_gpu_free_mpi_direct(ptr);
#endif
}
#endif

static void grav_leaf_pack_release_unfenced(void)
{
    if(g_grav_leaf_pack) {
#ifdef GIZMO_GRAV_S3_LEASE_ENABLED
        if(g_grav_leaf_pack_ipc_exported) {
            gpu_gravtree_s3_retire_external_ipc_ptr(g_grav_leaf_pack);
        } else {
            grav_s3_free_raw_ipc_fwd(g_grav_leaf_pack);
        }
#else
        gizmo_gpu_free_device_unfenced(g_grav_leaf_pack);
#endif
        g_grav_leaf_pack = NULL;
    }
    g_grav_leaf_pack_cap = 0;
    g_grav_leaf_pack_ipc_gen = 0;
    g_grav_leaf_pack_ipc_exported = 0;
}

static gpu_grav_leaf_pack_t *grav_leaf_pack_acquire(int npart)
{
    if(npart <= 0) {return NULL;}
    if(g_grav_leaf_pack && npart <= g_grav_leaf_pack_cap) {return g_grav_leaf_pack;}
    Kokkos::fence("grav_leaf_pack_realloc");
    grav_leaf_pack_release_unfenced();
    const size_t bytes_exact = (size_t) npart * sizeof(gpu_grav_leaf_pack_t);
    int cap = npart + (npart >> 3) + 1024;
    if(cap < npart) {cap = npart;}
    size_t bytes_cap = (size_t) cap * sizeof(gpu_grav_leaf_pack_t);
    auto alloc_lp = [](size_t b) -> gpu_grav_leaf_pack_t * {
#ifdef GIZMO_GRAV_S3_LEASE_ENABLED
        return (gpu_grav_leaf_pack_t *) grav_s3_alloc_raw_ipc_fwd(b, "grav_leaf_pack_ipc");
#else
        return (gpu_grav_leaf_pack_t *) gizmo_gpu_alloc_device(b, "grav_leaf_pack");
#endif
    };
    if(gizmo_device_has_room(bytes_cap, 0.75)) {
        g_grav_leaf_pack = alloc_lp(bytes_cap);
        if(g_grav_leaf_pack) {
            g_grav_leaf_pack_cap = cap;
            g_grav_leaf_pack_ipc_gen = g_grav_ext_ipc_gen_seq++;
            g_grav_leaf_pack_ipc_exported = 0;
            return g_grav_leaf_pack;
        }
    }
    if(cap > npart && gizmo_device_has_room(bytes_exact, 0.75)) {
        g_grav_leaf_pack = alloc_lp(bytes_exact);
        if(g_grav_leaf_pack) {
            g_grav_leaf_pack_cap = npart;
            g_grav_leaf_pack_ipc_gen = g_grav_ext_ipc_gen_seq++;
            g_grav_leaf_pack_ipc_exported = 0;
            return g_grav_leaf_pack;
        }
    }
    g_grav_leaf_pack_cap = 0;
    return NULL;
}
#endif

#if defined(GRAVTREE_SOURCE_DEVICE_TU) && (defined(RT_USE_GRAVTREE) || defined(SINK_PHOTONMOMENTUM) || defined(COSMIC_RAY_SUBGRID_LEBRON))
/* Persistent single-slab device-HBM source payload array (RT/sink/CR) for eager GPU walks
 * and zero-copy S3 IPC export (one base allocation + 256B-aligned field offsets). */
static int            g_grav_src_cap    = 0;
static int            g_grav_src_in_use = 0;
static char          *g_grav_src_slab   = NULL;
static uint64_t       g_grav_src_slab_ipc_gen = 0;
static int            g_grav_src_slab_ipc_exported = 0;
#ifdef RT_USE_GRAVTREE
static MyFloat       *g_grav_src_lum     = NULL;
static size_t         g_grav_src_off_lum = 0;
#ifdef CHIMES_STELLAR_FLUXES
static double        *g_grav_src_lum_G0  = NULL;
static double        *g_grav_src_lum_ion = NULL;
static size_t         g_grav_src_off_g0  = 0;
static size_t         g_grav_src_off_ion = 0;
#endif
#endif
#ifdef SINK_PHOTONMOMENTUM
static MyFloat       *g_grav_bh_lum       = NULL;
static Vec3<MyFloat> *g_grav_bh_angle     = NULL;
static size_t         g_grav_src_off_bhl  = 0;
static size_t         g_grav_src_off_bha  = 0;
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
static MyFloat       *g_grav_cr_inject    = NULL;
static size_t         g_grav_src_off_cr   = 0;
#endif

static void grav_src_dev_release_unfenced(void)
{
    if(g_grav_src_slab) {
#ifdef GIZMO_GRAV_S3_LEASE_ENABLED
        if(g_grav_src_slab_ipc_exported) {
            gpu_gravtree_s3_retire_external_ipc_ptr(g_grav_src_slab);
        } else {
            grav_s3_free_raw_ipc_fwd(g_grav_src_slab);
        }
#else
        gizmo_gpu_free_device_unfenced(g_grav_src_slab);
#endif
        g_grav_src_slab = NULL;
    }
#ifdef RT_USE_GRAVTREE
#ifdef CHIMES_STELLAR_FLUXES
    g_grav_src_lum_ion = NULL; g_grav_src_lum_G0 = NULL;
    g_grav_src_off_ion = 0;    g_grav_src_off_g0 = 0;
#endif
    g_grav_src_lum = NULL; g_grav_src_off_lum = 0;
#endif
#ifdef SINK_PHOTONMOMENTUM
    g_grav_bh_angle = NULL; g_grav_bh_lum = NULL;
    g_grav_src_off_bha = 0; g_grav_src_off_bhl = 0;
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    g_grav_cr_inject = NULL; g_grav_src_off_cr = 0;
#endif
    g_grav_src_cap = 0;
    g_grav_src_slab_ipc_gen = 0;
    g_grav_src_slab_ipc_exported = 0;
}

static bool grav_src_dev_has_bufs(void)
{
    return (g_grav_src_cap > 0 && g_grav_src_slab != NULL);
}

static size_t grav_src_dev_slab_bytes(int cap)
{
    auto al256 = [](size_t v) -> size_t {return (v + 255ULL) & ~255ULL;};
    size_t cur = 0;
#ifdef RT_USE_GRAVTREE
    cur = al256(cur + (size_t) cap * (size_t) N_RT_FREQ_BINS * sizeof(MyFloat));
#ifdef CHIMES_STELLAR_FLUXES
    cur = al256(cur + (size_t) cap * (size_t) CHIMES_LOCAL_UV_NBINS * sizeof(double));
    cur = al256(cur + (size_t) cap * (size_t) CHIMES_LOCAL_UV_NBINS * sizeof(double));
#endif
#endif
#ifdef SINK_PHOTONMOMENTUM
    cur = al256(cur + (size_t) cap * sizeof(MyFloat));
    cur = al256(cur + (size_t) cap * sizeof(Vec3<MyFloat>));
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    cur = al256(cur + (size_t) cap * sizeof(MyFloat));
#endif
    return cur;
}

static bool grav_src_dev_acquire(int npart)
{
    if(npart <= 0 || gizmo_gpu_default_space_is_host() != 0) {return false;}
    if(npart <= g_grav_src_cap && grav_src_dev_has_bufs()) {return true;}
    Kokkos::fence("grav_src_dev_realloc");
    grav_src_dev_release_unfenced();
    int cap = npart + (npart >> 3) + 1024;
    if(cap < npart) {cap = npart;}
    size_t total_bytes = grav_src_dev_slab_bytes(cap);
    if(!gizmo_device_has_room(total_bytes, 0.75)) {
        cap = npart;
        total_bytes = grav_src_dev_slab_bytes(cap);
        if(!gizmo_device_has_room(total_bytes, 0.75)) {return false;}
    }
#ifdef GIZMO_GRAV_S3_LEASE_ENABLED
    g_grav_src_slab = (char *) grav_s3_alloc_raw_ipc_fwd(total_bytes, "grav_src_slab_ipc");
#else
    g_grav_src_slab = (char *) gizmo_gpu_alloc_device(total_bytes, "grav_src_slab");
#endif
    if(!g_grav_src_slab) {
        grav_src_dev_release_unfenced();
        return false;
    }
    auto al256 = [](size_t v) -> size_t {return (v + 255ULL) & ~255ULL;};
    size_t cur = 0;
#ifdef RT_USE_GRAVTREE
    g_grav_src_off_lum = cur;
    g_grav_src_lum     = (MyFloat *) (g_grav_src_slab + cur);
    cur = al256(cur + (size_t) cap * (size_t) N_RT_FREQ_BINS * sizeof(MyFloat));
#ifdef CHIMES_STELLAR_FLUXES
    g_grav_src_off_g0  = cur;
    g_grav_src_lum_G0  = (double *) (g_grav_src_slab + cur);
    cur = al256(cur + (size_t) cap * (size_t) CHIMES_LOCAL_UV_NBINS * sizeof(double));
    g_grav_src_off_ion = cur;
    g_grav_src_lum_ion = (double *) (g_grav_src_slab + cur);
    cur = al256(cur + (size_t) cap * (size_t) CHIMES_LOCAL_UV_NBINS * sizeof(double));
#endif
#endif
#ifdef SINK_PHOTONMOMENTUM
    g_grav_src_off_bhl = cur;
    g_grav_bh_lum      = (MyFloat *) (g_grav_src_slab + cur);
    cur = al256(cur + (size_t) cap * sizeof(MyFloat));
    g_grav_src_off_bha = cur;
    g_grav_bh_angle    = (Vec3<MyFloat> *) (g_grav_src_slab + cur);
    cur = al256(cur + (size_t) cap * sizeof(Vec3<MyFloat>));
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    g_grav_src_off_cr  = cur;
    g_grav_cr_inject   = (MyFloat *) (g_grav_src_slab + cur);
    cur = al256(cur + (size_t) cap * sizeof(MyFloat));
#endif
    (void) cur;
    g_grav_src_cap = cap;
#ifdef GIZMO_GPU_GRAV_LEAF_PACK_ENABLED
    g_grav_src_slab_ipc_gen = g_grav_ext_ipc_gen_seq++;
#else
    g_grav_src_slab_ipc_gen = 1;
#endif
    g_grav_src_slab_ipc_exported = 0;
    return true;
}
#endif

extern "C" int gpu_gravtree_hbm_trim_if_idle(void)
{
    int trimmed = 0;
#ifdef GIZMO_GPU_GRAV_LEAF_PACK_ENABLED
    if(g_grav_leaf_pack_in_use == 0 && g_grav_leaf_pack != NULL) {
        Kokkos::fence("grav_leaf_pack_trim");
        grav_leaf_pack_release_unfenced();
        trimmed = 1;
    }
#endif
#if defined(GRAVTREE_SOURCE_DEVICE_TU) && (defined(RT_USE_GRAVTREE) || defined(SINK_PHOTONMOMENTUM) || defined(COSMIC_RAY_SUBGRID_LEBRON))
    if(g_grav_src_in_use == 0 && grav_src_dev_has_bufs()) {
        if(!trimmed) {Kokkos::fence("grav_src_dev_trim");}
        grav_src_dev_release_unfenced();
        trimmed = 1;
    }
#endif
#ifdef GIZMO_GRAV_S3_LEASE_ENABLED
    trimmed |= grav_s3_trim_if_idle();
#endif
    /* Receipt consumers pin live device-only copies against mid-call trims (P0-2). */
    auto &r = g_gravity_active_receipt;
    if(!r.pinned) {
        if(!r.valid_work && (r.device_work || r.device_bin || r.device_fb || r.device_sr || r.device_sc)) {
            if(!trimmed) {Kokkos::fence("grav_receipt_work_trim");}
            grav_receipt_free_work_slabs_unfenced();
            trimmed = 1;
        }
        if(!r.valid_frozen && !r.device_only_frozen && r.device_frozen) {
            grav_receipt_drain_frozen_user();
            if(!trimmed) {Kokkos::fence("grav_receipt_frozen_trim");}
            gizmo_gpu_free_device_unfenced(r.device_frozen);
            r.device_frozen = nullptr;
            r.frozen_cap = 0;
            trimmed = 1;
        }
        if(!r.valid_work && g_grav_means_d_out != nullptr) {
            if(!trimmed) {Kokkos::fence("grav_means_trim");}
            grav_means_scratch_release_unfenced(/*free_pinned_host=*/false);
            trimmed = 1;
        }
        if(!r.valid_work && (g_sf_replay_ids_d != nullptr || g_sf_replay_cnt_d != nullptr)) {
            if(!trimmed) {Kokkos::fence("grav_sf_replay_trim");}
            if(g_sf_replay_ids_d) {gizmo_gpu_free_device_unfenced(g_sf_replay_ids_d); g_sf_replay_ids_d = nullptr;}
            if(g_sf_replay_cnt_d) {gizmo_gpu_free_device_unfenced(g_sf_replay_cnt_d); g_sf_replay_cnt_d = nullptr;}
            trimmed = 1;
        }
    }
    if(tu_grav_walk_dev_scratch_in_use == 0 && tu_grav_walk_dev_scratch_buf != NULL) {
        if(!trimmed) {Kokkos::fence("grav_walk_dev_scratch_trim");}
        gizmo_gpu_free_device_unfenced(tu_grav_walk_dev_scratch_buf);
        tu_grav_walk_dev_scratch_buf = NULL;
        tu_grav_walk_dev_scratch_cap = 0;
        trimmed = 1;
    }
    return trimmed;
}

static char *gpu_grav_walk_dev_scratch_acquire(size_t bytes)
{
    if(bytes == 0) {bytes = 64;}
    if(tu_grav_walk_dev_scratch_buf && tu_grav_walk_dev_scratch_cap >= bytes) {
        return tu_grav_walk_dev_scratch_buf;
    }
    if(tu_grav_walk_dev_scratch_buf) {
        Kokkos::fence("grav_walk_dev_scratch_grow");
        gizmo_gpu_free_device_unfenced(tu_grav_walk_dev_scratch_buf);
        tu_grav_walk_dev_scratch_buf = NULL;
        tu_grav_walk_dev_scratch_cap = 0;
    }
    size_t want = bytes;
    if(bytes < (size_t) (64ULL * 1024ULL * 1024ULL)) {
        size_t padded = bytes + (bytes >> 2);
        if(padded > want) {want = padded;}
    }
    char *fresh = nullptr;
    if(gizmo_device_has_room(want, 0.70)) {
        fresh = (char *) gizmo_gpu_alloc_device(want, "gravity_walk_dev");
    }
    if(!fresh && want != bytes && gizmo_device_has_room(bytes, 0.70)) {
        want = bytes;
        fresh = (char *) gizmo_gpu_alloc_device(want, "gravity_walk_dev");
    }
    if(fresh) {
        tu_grav_walk_dev_scratch_buf = fresh;
        tu_grav_walk_dev_scratch_cap = want;
    }
    return fresh;
}

static char *gpu_grav_walk_scratch_acquire(size_t bytes)
{
    if(bytes == 0) {bytes = 64;}
    if(tu_grav_walk_scratch_buf && tu_grav_walk_scratch_cap >= bytes) {
        return tu_grav_walk_scratch_buf;
    }
    char *old_buf = tu_grav_walk_scratch_buf;
    if(old_buf) {
        Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(old_buf);
        tu_grav_walk_scratch_buf = NULL;
        tu_grav_walk_scratch_cap = 0;
    }
    size_t want = bytes;
    if(bytes < (size_t) (64ULL * 1024ULL * 1024ULL)) {
        size_t padded = bytes + (bytes >> 2);
        if(padded > want) {want = padded;}
    }
    char *fresh = (char *) gizmo_gpu_alloc_shared(want, "gravity_walk");
    if(!fresh && want != bytes) {
        want = bytes;
        fresh = (char *) gizmo_gpu_alloc_shared(want, "gravity_walk");
    }
    if(fresh) {
        tu_grav_walk_scratch_buf = fresh;
        tu_grav_walk_scratch_cap = want;
    }
    return fresh;
}

static void gpu_grav_pbfs_split_release(void);

extern "C" void gpu_gravtree_tables_release(void)
{
    /* Materialize any device-only frozen candidacy before closing the receipt (P1-1). */
    gravity_frozen_require_host();
    grav_receipt_drain_frozen_user();
    gpu_gravtree_end_active_receipt();
    try {Kokkos::fence("grav_tables_release");} catch(...) {}
    if(g_gravity_active_receipt.device_frozen) {
        gizmo_gpu_free_device_unfenced(g_gravity_active_receipt.device_frozen);
        g_gravity_active_receipt.device_frozen = nullptr;
        g_gravity_active_receipt.frozen_cap = 0;
    }
    grav_receipt_free_work_slabs_unfenced();
    grav_means_scratch_release_unfenced(/*free_pinned_host=*/true);
    if(g_sf_replay_ids_d) {gizmo_gpu_free_device_unfenced(g_sf_replay_ids_d); g_sf_replay_ids_d = nullptr;}
    if(g_sf_replay_cnt_d) {gizmo_gpu_free_device_unfenced(g_sf_replay_cnt_d); g_sf_replay_cnt_d = nullptr;}
    if(g_gravity_active_receipt.frozen_user_event) {
        gizmo_gpu_stream_event_destroy(g_gravity_active_receipt.frozen_user_event);
        g_gravity_active_receipt.frozen_user_event = nullptr;
    }
    gpu_grav_pbfs_split_release();
    std::vector<int>().swap(g_grav_host_cand_pos);
    gravity_last_ninter_free();
#ifdef GIZMO_GPU_GRAV_LEAF_PACK_ENABLED
    if(g_grav_leaf_pack) {
        Kokkos::fence("grav_leaf_pack_release");
        grav_leaf_pack_release_unfenced();
    }
#endif
#if defined(GRAVTREE_SOURCE_DEVICE_TU) && (defined(RT_USE_GRAVTREE) || defined(SINK_PHOTONMOMENTUM) || defined(COSMIC_RAY_SUBGRID_LEBRON))
    if(grav_src_dev_has_bufs()) {
        Kokkos::fence("grav_src_dev_release");
        grav_src_dev_release_unfenced();
    }
#endif
    /* Called only at shutdown/cleanup when no walk is in flight (tu_grav_walk_dev_scratch_in_use == 0). */
    if(tu_grav_walk_dev_scratch_buf) {
        gizmo_gpu_free_device_unfenced(tu_grav_walk_dev_scratch_buf);
        tu_grav_walk_dev_scratch_buf = NULL;
        tu_grav_walk_dev_scratch_cap = 0;
    }
    if(tu_grav_walk_scratch_buf) {
        Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(tu_grav_walk_scratch_buf);
        tu_grav_walk_scratch_buf = NULL;
        tu_grav_walk_scratch_cap = 0;
    }
    if(tu_drift_kick_table_dev) {
        Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(tu_drift_kick_table_dev);
        tu_drift_kick_table_dev = NULL;
    }
}

/* Host: acquire the Ewald tables (idempotent) and fill the potential POD.
 * Returns 0 on success (out->active=1), nonzero if the tables are not ready
 * (out->active=0); the caller treats a nonzero return as a hard stop. */
#ifdef GIZMO_GPU_EWALD_POT_CORRECTION
static int  gpu_ewald_acquire_pot_data(struct gpu_ewald_pot_data_t *out);
static bool gpu_ewald_pot_table_is_ready(void);
#endif

/* -------------------------------------------------------------------------
 * Compile-time payload gates.
 * Everything not yet ported remains #error'd so wrong-physics on those
 * configs is caught at compile time rather than producing silent incorrect
 * results.
 * ---------------------------------------------------------------------- */
/* ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION: ported.
 * - Softening lookup: handled by P[i].ForceSoftening cache (single source of truth in
 *   compute_force_softening_kernel_radius()). Sphere-box opening criterion (mirrors
 *   forcetree.cc:2122-2130) handles NEIGHBORS_MUST_BE_COMPUTED auto-defined by this flag.
 * - Tree-node previous-step tidal tensor: SoA tidal_tensorps field (gpu_pseudo_update +
 *   gpu_moment_refresh + let_pack already populate it).
 * - Walk accumulators: tidal_zeta (scalar) + per-pair acc_corr_zeta correction (folded
 *   into acc).  Mirrors forcetree.cc:2481-2526. */
/* SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM: ported via the P[i].ForceSoftening cache.
 * The type-4 mass-based softening override lives in compute_force_softening_kernel_radius()
 * (forcetree.cc:67-69) and is read on GPU as Pp[p].ForceSoftening — single source of truth. */
/* GALSF_MERGER_STARCLUSTER_PARTICLES (type-4 star cluster softening via
 * StarParticleEffectiveSize) and ADAPTIVE_GRAVSOFT_MAX_SOFT_HARD_LIMIT (type-0 softening
 * cap): both live in compute_force_softening_kernel_radius(), and the walk reads the
 * result from the same P[i].ForceSoftening cache. */
/* COMPUTE_TIDAL_TENSOR_IN_GRAVTREE + COMPUTE_JERK_IN_GRAVTREE: ported (ATFU).
 * Tidal tensor accumulation + jerk both mirror forcetree.cc:2081-2292.
 * All sub-cases are ported; see the entries below for details. */
/* COMPUTE_TIDAL_TENSOR + PMGRID: ported.  shortrange_table_tidal is mirrored
 * to SharedSpace once per run by gpu_shortrange_tables_acquire() and consumed
 * in the tidal accumulation block (mirrors forcetree.cc:2538-2549). */
/* COMPUTE_TIDAL_TENSOR_IN_GRAVTREE + ADAPTIVE_GRAVSOFT_SYMMETRIZE_FORCE_BY_AVERAGING: ported.
 * The averaging branch in the inside-softening force-kernel section now sets fac_tidal
 * and averages fac2_tidal alongside fac_accel/fac_pot (mirrors forcetree.cc:2393-2394). */
/* COMPUTE_TIDAL_TENSOR_IN_GRAVTREE + ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION: ported via
 * the same walk-side block that handles ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION above. */
/* COMPUTE_TIDAL_TENSOR_IN_GRAVTREE + GRAVITY_SPHERICAL_SYMMETRY: ported.
 * The shell-theorem fac2_tidal override at the top of the tidal accumulation
 * block handles this case alongside the standard non-spherical formula. */
/* SINK_PHOTONMOMENTUM, SINK_COMPTON_HEATING, SINK_DYNFRICTION_FROMTREE:
 * ported. */
/* SPECIAL_POINT_MOTION + SPECIAL_POINT_WEIGHTED_MOTION: ported.
 * Walk-side accumulation of nearest-special-particle vel/acc lives in the
 * SINK_CALC_DISTANCES branches (leaf-particle and node paths). The Acc_Total_PrevStep
 * field is a member of particle_data and is automatically mirrored in P_dev.
 * Tree-node sink_acc lives in the GravitySoA + populated by gpu_pseudo_update +
 * gpu_moment_refresh.  The weighted variant uses the shared
 * grav_weight_function_for_weighted_motion_smoothing() (gravtree_force_kernel.h). */
/* SINK_CALC_DISTANCES, SINGLE_STAR_SINK_DYNAMICS, SINGLE_STAR_TIMESTEPPING,
 * SINGLE_STAR_FIND_BINARIES, SINGLE_STAR_FB_TIMESTEPLIMIT, SINGLE_STAR_STARFORGE_DEFAULTS:
 * ported. */
/* COSMIC_RAY_SUBGRID_LEBRON: ported. Reads SoA cr_injection at
 * node accepts + per-particle precomputed d_cr_inject at leaf nodes (since
 * cr_get_source_injection_rate is not GPU-callable). */
/* COUNT_MASS_IN_GRAVTREE: ported. tree_mass accumulator declared at function entry,
 * accumulated once per ACCEPTED interaction in the force kernel (r2>0, mass>0;
 * mirrors forcetree.cc -- excludes the target's own leaf), written to
 * P_dev[target].TreeMass at end of walk, scattered back to P[i].TreeMass.  The
 * post-loop +=P[i].Mass in gravtree.cc adds the target's own mass to finalize. */
/* DM_SCALARFIELD_SCREENING: ported. SoA tree-node fields mass_dm + s_dm are populated by
 * gpu_pseudo_update + gpu_moment_refresh + let_pack (already wired). The walk sets per-
 * interaction d_dm and mass_dm_local in both leaf and node branches, then accumulates the
 * Yukawa-screened scalar-field force on non-gas targets after the main force kernel. */
/* GRAVITY_SPHERICAL_SYMMETRY: ported. Box-center sph_center + r_target are computed
 * once at function entry; r_source is set per-interaction (leaf and node branches)
 * to the source distance from the box center. The shell-theorem force law overrides
 * fac_accel + dr right before the acc accumulation, and fac2_tidal at the start of
 * the tidal block (mirrors forcetree.cc:2446-2449 and :2534-2536). */
/* HERMITE_INTEGRATION + NEIGHBORS_MUST_BE_COMPUTED_EXPLICITLY_IN_FORCETREE: ported.
 * NEIGHBORS_MUST_BE_COMPUTED activates the sphere-box intersection opening criterion
 * in the walk loop above (mirrors forcetree.cc:2122-2130). HERMITE_INTEGRATION
 * additionally requires COMPUTE_JERK_IN_GRAVTREE which is auto-defined and already
 * ported: GravJerk written at line ~1155 and scattered back at line ~1478,
 * read by the Hermite predictor in core/kicks.cc:212 and gravtree.cc:571. */
/* ADAPTIVE_TREEFORCE_UPDATE: pre-walk skip-flag filtering in the
 * dispatcher + jerk accumulation in the walk kernel.  Skip-flag particles
 * (needs_new_treeforce()==0) bypass the GPU walk and use the CPU post-loop
 * jerk extrapolation path at gravtree.cc:512-520 (GravAccel += GravJerk*dt). */
/* Periodic boundary handling:
 *   BOX_PERIODIC + PMGRID   → TreePM.  Long-range forces come from PM; the tree
 *                             walk is short-range-only (rcut-truncated via the
 *                             shortrange-force tables already wired in).  The
 *                             CPU never calls force_treeevaluate_ewald_correction
 *                             in this case (see gravtree.cc:734 gate).  The GPU
 *                             primary walk is therefore already correct.
 *   BOX_PERIODIC + !PMGRID  → pure-tree periodic.  Requires the second Ewald-
 *                             correction walk; the GPU port of that walk lives
 *                             in gpu_ewald_walk_primary (dispatched from
 *                             gravtree.cc after the primary walk).
 *   GRAVITY_NOT_PERIODIC    → non-periodic box, Ewald not relevant. */
/* Pure-tree periodic gravity (BOX_PERIODIC && !GRAVITY_NOT_PERIODIC && !PMGRID)
 * is supported via the GPU Ewald walk (gpu_ewald_walk_primary), dispatched
 * from gravtree.cc on the Ewald_iter==1 pass. Implementation later in this
 * file. */
/* SELFGRAVITY_OFF: gravtree.cc wraps the entire tree dispatch (including GPU
 * dispatch) in #ifndef SELFGRAVITY_OFF, so this TU is never compiled into the
 * walk when gravity is disabled.  No guard needed here. */


/* -------------------------------------------------------------------------
 * The device walk, in units.
 *
 * A walk has a per-call context (the tree and the tables, read-only), a member
 * (one target: its fixed inputs to the opening decision and the pair evaluation,
 * and everything it accumulates), and per-element steps: a member-independent
 * node prelude, a per-member decision, and a per-member evaluation of an accepted
 * element through the SoA / P_dev adapter and the shared pair seam
 * (grav_pair_evaluate_core, gravtree_force_kernel.h -- the CPU walk uses the
 * same seam). gpu_gravtree_walk_one composes them for one target, evaluating each
 * accepted element at encounter; a packet walk composes the same units for several
 * targets sharing one traversal, recording elements and evaluating later. Every
 * unit has one call site per walk so the compiler keeps a member in registers.
 * ---------------------------------------------------------------------- */

/* Per-call inputs, captured by value into the kernel. */
struct gpu_grav_walk_ctx_t {
    int treeBase, treeParticleSlots, maxNodes, maxForeignNodes;   /* pseudos start at treeBase+maxNodes+maxForeignNodes */
    struct particle_data *P_dev;
    struct gas_cell_data *CellP_dev;
    integertime ti;   /* the walk time: every source is read as it stands at this time, predicted there if it is behind */
    struct gpu_gravity_tree_soa_t tree_soa;   /* the SoA handle set, by value (a struct of pointers into SharedSpace) */
    struct extNODE *Extnodes;   /* the node arrays (shifted like Nodes), read only for the pending momenta of a kicked node */
    struct DriftKickTableView tables;   /* the drift/kick factors a prediction reads */
    struct gpu_grav_time_fault_t *time_fault;   /* sources found ahead of the walk time (see its definition) */
#ifdef GRAVITY_HYBRID_OPENING_CRIT
    int is_first_step;   /* hybrid opening: relative criterion applies only after step 0 */
#endif
    grav_pm_shortrange_t pm;   /* PM short-range config (empty when !PMGRID); a member overrides its copy under PM_PLACEHIGHRESREGION */
#ifdef RT_USE_GRAVTREE
    struct gpu_rt_walk_data_t rt_data;
#endif
#ifdef SINK_PHOTONMOMENTUM
    struct gpu_sink_walk_data_t sink_data;
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    struct gpu_cr_walk_data_t cr_data;
#endif
    bool use_lazy_source;   /* evaluate the source payload on-device at each local leaf (no dense eager arrays) */
#ifdef HERMITE_INTEGRATION
    struct gpu_hermite_walk_data_t hermite;   /* Hermite pass state, by value (a few words) */
#endif
    struct gpu_ewald_pot_data_t ewald_pot;   /* periodic-image potential correction (read only under the pure-tree-periodic EVALPOTENTIAL gate) */
#ifdef GIZMO_GPU_GRAV_LEAF_PACK_ENABLED
    const gpu_grav_leaf_pack_t *d_leaf_pack; /* optional HBM pre-drifted leaf cache (NULL on small-N / host / OOM fallback) */
    int leaf_pack_count;                     /* valid prefix length of d_leaf_pack (0 when NULL) */
#endif
};

/* One target of a walk: its inputs to the opening decision and to the pair
 * evaluation, fixed for the walk, and everything the walk accumulates for it.
 * Mirrors the CPU walk's member (forcetree.cc). */
/* What the opening decision reads about a target at every node. A packet walk keeps a
 * copy of every member's in team scratch, where every walker reads them. */
struct gpu_grav_open_inputs_t {
    Vec3<double> pos; int ptype; double soft, aold;
#ifdef PMGRID
    double rcut, rcut2;
#endif
    int alive;   /* 0 for a massless target, which takes part in nothing */
};

/* A member is split in two.  The INPUTS are fixed for the walk: what the opening decision and the
 * pair evaluation read about the target.  The SUMS are everything the walk accumulates for it.  A
 * packet team holds one copy of a member's inputs and gives each of the lanes working on that member
 * its own sums, folded together when the packet commits (where the team keeps them is the packet
 * policy's sums_in_scratch); every field of the sums is listed, with the rule that combines it, in
 * gpu_grav_member_sums_combine below. */
struct gpu_grav_member_inputs_t {
    int target;
    struct gpu_grav_open_inputs_t open;
    /* pair evaluation inputs */
    double pmass, zeta;
    grav_pair_tgt_t tgt;
#if defined(SINGLE_STAR_TIMESTEPPING) || defined(SINK_DYNFRICTION_FROMTREE) || defined(COMPUTE_JERK_IN_GRAVTREE)
    Vec3<double> vel;
#endif
#ifdef GRAVITY_SPHERICAL_SYMMETRY
    double sph_center[3];
#endif
#ifdef RT_USE_GRAVTREE
    int valid_gas_particle_for_rt;   /* read into a GRAV_NVCXX_GATE local at each use: nvc++ constant-propagates a plain gate inside the walk loop */
#if defined(RT_LEBRON) && !defined(RT_USE_GRAVTREE_SAVE_RAD_FLUX)
    double fac_stellum[N_RT_FREQ_BINS];
#endif
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    int cr_active_gate;
#endif
#ifdef SINK_SEED_FROM_LOCALGAS_TOTALMENCCRITERIA
    double r_for_total_menclosed;
#endif
};

struct gpu_grav_member_optional_sums_t {
#ifdef COUNT_MASS_IN_GRAVTREE
    double tree_mass;
#endif
#ifdef SINK_SEED_FROM_LOCALGAS_TOTALMENCCRITERIA
    double m_enc_in_rcrit;
#endif
#ifdef RT_USE_TREECOL_FOR_NH
    double treecol_angular_bins[RT_USE_TREECOL_FOR_NH];
#endif
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
    double treecol_pixel_column[TREECOL_PIXELS_N];
#endif
#ifdef SINK_COMPTON_HEATING
    double incident_flux_agn;
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    double SubGrid_CosmicRayEnergyDensity;
#endif
#ifdef CHIMES_STELLAR_FLUXES
    double chimes_flux_G0[CHIMES_LOCAL_UV_NBINS], chimes_flux_ion[CHIMES_LOCAL_UV_NBINS];
#endif
#ifdef RT_OTVET
    SymmetricTensor2<double> RT_ET[N_RT_FREQ_BINS];
#endif
#ifdef GALSF_FB_FIRE_RT_LONGRANGE
    double incident_flux_uv, incident_flux_euv;
#endif
#if defined(RT_USE_GRAVTREE_SAVE_RAD_ENERGY)
    double Rad_E_gamma[N_RT_FREQ_BINS];
#endif
#if defined(RT_USE_GRAVTREE_SAVE_RAD_FLUX)
    Vec3<double> Rad_Flux[N_RT_FREQ_BINS];
#endif
#ifdef SINK_CALC_DISTANCES
    grav_sink_prox_accum_t sink_prox;   /* nearest-sink + single-star timestep/binary accumulators (shared with the CPU walk) */
#endif
};

/* Everything the walk accumulates for one member: the core every build has, and the optional
 * groups.  The evaluation takes the three parts separately, so a walk may keep them in different
 * places (see the packet policy's sums_in_scratch). */
struct gpu_grav_member_sums_t {
    grav_pair_core_acc_t core;
    [[no_unique_address]] grav_pair_optional_acc_t pair;   /* tidal tensor / jerk / tidal-zeta, under their flags; takes no space when empty */
    gpu_grav_member_optional_sums_t optional;
};

/* Every field of the sums, with the rule that combines two partial sums of the same member into one:
 * `a` takes in `b`.  THE single list for this member: a field added to gpu_grav_member_optional_sums_t
 * is added here in the same edit, or the packet engine's fold silently drops it (the pair and
 * sink-proximity accumulators carry their own rules beside their definitions).  Every rule is a sum, a minimum, or a
 * minimum carrying the fields that describe what attained it; on equal minima `a` keeps its own.
 * target_ptype is the member's type, which the sink-proximity rules need. */
KOKKOS_INLINE_FUNCTION void gpu_grav_member_sums_combine(gpu_grav_member_sums_t &member_a, const gpu_grav_member_sums_t &member_b, int target_ptype)
{
    grav_pair_core_acc_combine(member_a.core, member_b.core);
    grav_pair_optional_acc_combine(member_a.pair, member_b.pair);
    gpu_grav_member_optional_sums_t &a = member_a.optional; const gpu_grav_member_optional_sums_t &b = member_b.optional;
#ifdef COUNT_MASS_IN_GRAVTREE
    a.tree_mass += b.tree_mass;
#endif
#ifdef SINK_SEED_FROM_LOCALGAS_TOTALMENCCRITERIA
    a.m_enc_in_rcrit += b.m_enc_in_rcrit;
#endif
#ifdef RT_USE_TREECOL_FOR_NH
    for(int k = 0; k < RT_USE_TREECOL_FOR_NH; k++) {a.treecol_angular_bins[k] += b.treecol_angular_bins[k];}
#endif
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
    for(int k = 0; k < TREECOL_PIXELS_N; k++) {a.treecol_pixel_column[k] += b.treecol_pixel_column[k];}
#endif
#ifdef SINK_COMPTON_HEATING
    a.incident_flux_agn += b.incident_flux_agn;
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    a.SubGrid_CosmicRayEnergyDensity += b.SubGrid_CosmicRayEnergyDensity;
#endif
#ifdef CHIMES_STELLAR_FLUXES
    for(int k = 0; k < CHIMES_LOCAL_UV_NBINS; k++) {a.chimes_flux_G0[k] += b.chimes_flux_G0[k]; a.chimes_flux_ion[k] += b.chimes_flux_ion[k];}
#endif
#ifdef RT_OTVET
    for(int f = 0; f < N_RT_FREQ_BINS; f++) {for(int k = 0; k < 6; k++) {a.RT_ET[f].data[k] += b.RT_ET[f].data[k];}}
#endif
#ifdef GALSF_FB_FIRE_RT_LONGRANGE
    a.incident_flux_uv += b.incident_flux_uv; a.incident_flux_euv += b.incident_flux_euv;
#endif
#if defined(RT_USE_GRAVTREE_SAVE_RAD_ENERGY)
    for(int f = 0; f < N_RT_FREQ_BINS; f++) {a.Rad_E_gamma[f] += b.Rad_E_gamma[f];}
#endif
#if defined(RT_USE_GRAVTREE_SAVE_RAD_FLUX)
    for(int f = 0; f < N_RT_FREQ_BINS; f++) {for(int k = 0; k < 3; k++) {a.Rad_Flux[f][k] += b.Rad_Flux[f][k];}}
#endif
#ifdef SINK_CALC_DISTANCES
    grav_sink_prox_accum_combine(a.sink_prox, b.sink_prox, target_ptype);
#endif
    (void) target_ptype;
}

/* What an accepted element carries from its load to the shared evaluation, beyond
 * the pair inputs in grav_pair_src_t: the payload values the walker-local blocks
 * consume. Set on every path that reaches the evaluation. */
struct gpu_grav_src_payload_t {
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
    double gasmass;
#endif
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
    double dustmass;
#endif
#ifdef DM_SCALARFIELD_SCREENING
    Vec3<double> d_dm;   /* displacement to the DM mass centre (= the total CoM only for a pure-DM leaf) */
    double mass_dm_local;
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    double cr_injection;
#endif
#ifdef RT_USE_GRAVTREE
    double mass_stellarlum[N_RT_FREQ_BINS];
    Vec3<double> d_stellarlum;
#ifdef CHIMES_STELLAR_FLUXES
    double chimes_mass_stellarlum_G0[CHIMES_LOCAL_UV_NBINS];
    double chimes_mass_stellarlum_ion[CHIMES_LOCAL_UV_NBINS];
#endif
#ifdef SINK_PHOTONMOMENTUM
    double mass_sinklumwt_forradfb;
#endif
#endif
};

/* Everything one target contributes to an opening decision, and nothing it contributes to a
 * pair evaluation.  `zeta` and the per-target PM override come out with the inputs because the
 * member prologue below needs them in the same breath.
 * Returns 0 for a massless target, which takes part in nothing. */
static KOKKOS_INLINE_FUNCTION int
gpu_grav_open_inputs_init(const gpu_grav_walk_ctx_t &ctx, int target,
                          gpu_grav_open_inputs_t &open, double &pmass, double &zeta,
                          grav_pm_shortrange_t &pm)
{
    struct particle_data *P_dev = ctx.P_dev;
    open.pos = P_dev[target].Pos;
    open.ptype = P_dev[target].Type;
    open.alive = 0;
    pmass = P_dev[target].Mass;
    zeta = 0.0;
    pm = ctx.pm;
    if(pmass <= 0) {return 0;}
    open.alive = 1;
    const int ptype = open.ptype;

    double soft = gpu_force_softening_kernel_radius(P_dev, target);
    /* zeta is set unconditionally (matches CPU walk); passed to the shared pair kernel,
     * consumed there only under #if AGS */
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || defined(ADAPTIVE_GRAVSOFT_FORALL)
    grav_target_select_soft_and_zeta(ptype, gpu_get_ags_zeta(P_dev, target), soft, zeta);
#endif
    open.soft = soft;
    open.aold = All.ErrTolForceAcc * P_dev[target].OldAcc;

#if defined(PMGRID) && defined(PM_PLACEHIGHRESREGION)
    /* high-res zoom particles use the finer short-range PM cutoff (mirrors forcetree.cc target
     * prologue). The dispatcher passes the coarse-mesh rcut/asmthfac; override per target here. */
    if(pmforce_is_particle_high_res(ptype, open.pos)) {
        pm.rcut = All.Rcut[1]; pm.rcut2 = pm.rcut * pm.rcut; pm.asmthfac = grav_pm_asmthfac(All.Asmth[1]);
    }
#endif
#ifdef PMGRID
    open.rcut = pm.rcut; open.rcut2 = pm.rcut2;
#endif
    return 1;
}

/* Zero one member's sums: every field starts at the identity of the rule that folds it
 * (gpu_grav_member_sums_combine), so a partial that never evaluates anything folds in as nothing. */
static KOKKOS_INLINE_FUNCTION void
gpu_grav_member_optional_sums_init(gpu_grav_member_optional_sums_t &optional)
{
#ifdef COUNT_MASS_IN_GRAVTREE
    /* Diagnostic: total mass seen by this target during the walk, summed only
     * over accepted interactions (mirrors forcetree.cc). The walk excludes the
     * target's own leaf (r2==0); the post-loop +=P[i].Mass in gravtree.cc
     * finalizes the sum. */
    optional.tree_mass = 0.0;
#endif
#ifdef SINK_COMPTON_HEATING
    optional.incident_flux_agn = 0.0;
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    optional.SubGrid_CosmicRayEnergyDensity = 0.0;
#endif
#ifdef SINK_CALC_DISTANCES
    grav_sink_prox_accum_init(optional.sink_prox);
#endif
#ifdef RT_USE_TREECOL_FOR_NH
    {int kb; for(kb=0; kb<RT_USE_TREECOL_FOR_NH; kb++) {optional.treecol_angular_bins[kb]=0.0;}}
#endif
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
    for(int kp = 0; kp < TREECOL_PIXELS_N; kp++) {optional.treecol_pixel_column[kp] = 0;}
#endif
#ifdef SINK_SEED_FROM_LOCALGAS_TOTALMENCCRITERIA
    optional.m_enc_in_rcrit = 0.0;
#endif
#ifdef CHIMES_STELLAR_FLUXES
    {int kc; for(kc=0; kc<CHIMES_LOCAL_UV_NBINS; kc++) {optional.chimes_flux_G0[kc]=0; optional.chimes_flux_ion[kc]=0;}}
#endif
#ifdef RT_OTVET
    {int kf; for(kf=0; kf<N_RT_FREQ_BINS; kf++) {optional.RT_ET[kf] = {};}}
#endif
#ifdef GALSF_FB_FIRE_RT_LONGRANGE
    optional.incident_flux_uv = 0.0; optional.incident_flux_euv = 0.0;
#endif
#if defined(RT_USE_GRAVTREE_SAVE_RAD_ENERGY)
    {int kf; for(kf=0; kf<N_RT_FREQ_BINS; kf++) {optional.Rad_E_gamma[kf]=0.0;}}
#endif
#if defined(RT_USE_GRAVTREE_SAVE_RAD_FLUX)
    {int kf; for(kf=0; kf<N_RT_FREQ_BINS; kf++) {optional.Rad_Flux[kf]={};}}
#endif
}

static KOKKOS_INLINE_FUNCTION void
gpu_grav_member_sums_init(gpu_grav_member_sums_t &sums)
{
    grav_pair_core_acc_init(sums.core);
    grav_pair_optional_acc_init(sums.pair);
    gpu_grav_member_optional_sums_init(sums.optional);
}

/* Set up one target's inputs for the walk (the CPU walk's target prologue).
 * Returns 0 for a massless target, which takes part in nothing and writes zeros. */
static KOKKOS_INLINE_FUNCTION int
gpu_grav_member_inputs_init(const gpu_grav_walk_ctx_t &ctx, int target, gpu_grav_member_inputs_t &in)
{
    struct particle_data *P_dev = ctx.P_dev;
    in.target = target;
    double zeta = 0.0; grav_pm_shortrange_t pm;
    if(!gpu_grav_open_inputs_init(ctx, target, in.open, in.pmass, zeta, pm)) {return 0;}
    in.zeta = zeta;
    const int ptype = in.open.ptype; const double pmass = in.pmass;
    const double soft = in.open.soft;

    /* fed unconditionally to the shared pair kernel (consumed there only under the
     * symmetrize-by-averaging #if); matches the CPU walk's unconditional precompute. */
    const int ags_bitflag_primary = gravtree_ags_kernel_shared_bitflag(ptype);

#if defined(SINGLE_STAR_TIMESTEPPING) || defined(SINK_DYNFRICTION_FROMTREE) || defined(COMPUTE_JERK_IN_GRAVTREE)
    in.vel = P_dev[target].Vel;
#endif
#ifdef GRAVITY_SPHERICAL_SYMMETRY
    /* Shell-theorem gravity: forces from any source at r_source > r_target
     * vanish; forces from r_source < r_target use a 1/r^3 enclosed-mass formula
     * pointed toward the box center. Mirrors forcetree.cc. */
    in.sph_center[0] = 0.0; in.sph_center[1] = 0.0; in.sph_center[2] = 0.0;
#ifdef BOX_PERIODIC
    in.sph_center[0] = 0.5 * boxSize_X;
    in.sph_center[1] = 0.5 * boxSize_Y;
    in.sph_center[2] = 0.5 * boxSize_Z;
#endif
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    /* per-target CR gate (the host precompute leaves t_max_cr=0 unless All.Time>All.TimeBegin,
     * mirroring the CPU walk's gate) */
    in.cr_active_gate = (ctx.cr_data.t_max_cr > 0) ? 1 : 0;
#endif
#ifdef SINK_SEED_FROM_LOCALGAS_TOTALMENCCRITERIA
    in.r_for_total_menclosed = grav_target_menc_radius(soft); /* baseline Rcrit_min applied in the helper */
#endif
#ifdef RT_USE_GRAVTREE
    /* valid-gas RT gate via the shared helper */
    in.valid_gas_particle_for_rt = grav_target_valid_gas_for_rt(ptype, soft, pmass);
#ifdef HYDRO_MULTIFLUID_DM
    if(in.valid_gas_particle_for_rt && P_dev[target].FluidType == FLUID_DM) {in.valid_gas_particle_for_rt = 0;} /* the dark fluid takes no baryonic radiation */
#endif
#endif /* RT_USE_GRAVTREE */

    /* RT_LEBRON radiation-pressure coupling factor (forcetree.cc). Once per target, before
     * the walk, because it only depends on the target's properties. Skipped when save-flux
     * mode is active (flux is stored and converted to RP after the walk by the caller). */
#if defined(RT_USE_GRAVTREE) && defined(RT_LEBRON) && !defined(RT_USE_GRAVTREE_SAVE_RAD_FLUX)
    {int kf; for(kf=0; kf<N_RT_FREQ_BINS; kf++) {in.fac_stellum[kf]=0.0;}}
    {
        GRAV_NVCXX_GATE int valid_gas_particle_for_rt = in.valid_gas_particle_for_rt;
        if(valid_gas_particle_for_rt) {
            double kappa_eff[N_RT_FREQ_BINS]; int kf; for(kf=0; kf<N_RT_FREQ_BINS; kf++) {kappa_eff[kf] = rt_kappa(-1, kf, P_dev, ctx.CellP_dev);}
            grav_target_rt_fac_stellum(soft, pmass, kappa_eff, in.fac_stellum);
        }
    }
#endif

    /* the target's inputs to the shared pair evaluation, fixed for this walk */
    grav_pair_tgt_t tgt{}; tgt.ptype = ptype; tgt.pmass = pmass; tgt.h = soft; tgt.zeta = zeta; tgt.ags_bitflag = ags_bitflag_primary; tgt.pm = pm;
#ifdef STELLAR_DILATION_LOCAL_FRAME
    tgt.stellar_r_loc = (ptype == 4) ? grav_stellar_effective_radius((double)P_dev[target].StellarDilationRadius, soft) : 0.0;
#endif
#ifdef SINK_DYNFRICTION_FROMTREE
    tgt.sink_mass = (ptype == 5) ? P_dev[target].Sink_Mass : 0.0;
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    {
        SymmetricTensor2<MyFloat> tmp = P_dev[target].tidal_tensorps_prevstep;
        for(int kk = 0; kk < 6; kk++) tgt.i_zeta_tidal_tensorps_prevstep.data[kk] = (double) tmp.data[kk];
    }
#endif
#ifdef GRAVITY_SPHERICAL_SYMMETRY
    tgt.pos = in.open.pos; tgt.center[0] = in.sph_center[0]; tgt.center[1] = in.sph_center[1]; tgt.center[2] = in.sph_center[2];
#endif
    in.tgt = tgt;
    return 1;
}

/* A particle source as a walk at `ti` reads it, with nothing written back: position, velocity and
 * mass predicted to the walk time by the step bodies the drift itself runs (predict_particle_motion,
 * core/timestep_functions.h); a source already at the walk time is read as stored. A source AHEAD of
 * the walk time, which no drift produces, is read as stored and reported. */
struct gpu_grav_particle_now_t { Vec3<double> pos, vel; double mass; };   /* what a walk keeps of a particle source */
static KOKKOS_INLINE_FUNCTION gpu_grav_particle_now_t
gpu_grav_particle_source_at(struct particle_data *P_dev, struct gas_cell_data *CellP_dev, int no, integertime ti,
                            const struct DriftKickTableView &tables, struct gpu_grav_time_fault_t *time_fault)
{
    gpu_grav_particle_now_t out;
    const integertime ti_source = P_dev[no].Ti_current;
    if(ti_source >= ti) {   /* read as stored, without building the predictor (which also loads the cell under MFV) */
        if(ti_source > ti && time_fault) {gpu_grav_note_source_ahead(time_fault, 0, no, ti_source);}
        out.pos = P_dev[no].Pos; out.vel = P_dev[no].Vel; out.mass = P_dev[no].GravitatingMass();
        return out;
    }
    struct particle_motion_prediction motion(P_dev, CellP_dev, no);
    predict_particle_motion(motion, ti, &tables);
    out.pos = motion.pos_; out.vel = motion.vel_;
#ifdef CBE_INTEGRATOR_RAD_OWN_MESH
    const GRAV_NVCXX_GATE int source_gravitates = P_dev[no].GravitatingMass() > 0;
    out.mass = source_gravitates ? motion.mass_ : 0.0;
#else
    out.mass = motion.mass_;
#endif
    return out;
}

/* A node's motion as a walk at `ti` reads it, with nothing written back: the state the drift would
 * leave it in. A node at the walk time is read as stored, its pending kick left pending (a drift folds
 * a kick only when it moves the node forward). A node behind it has its kick folded and its centres
 * and length advanced by the node-motion arithmetic the drift runs (gravtree_moment_kernel.h), on the
 * same two clocks and with the dilation taken at the centre before the advance, as the drift takes
 * them. Everything is read from the mirror except the pending momenta, which live only in the node
 * arrays and are read there only when the mirror says the node was kicked. Returns 1 for a node AHEAD
 * of the walk time, which no drift produces: it is left as stored for the caller to report. */
template <bool kGeomOnly = false>
static KOKKOS_INLINE_FUNCTION int
gpu_grav_node_motion_at(const struct gpu_gravity_tree_soa_t &soa, const struct extNODE *ext, int idx, int no,
                        integertime ti, const struct DriftKickTableView &tables, node_motion_prediction &m,
                        bool need_sink = true)
{
    (void) need_sink;
    for(int j = 0; j < 3; j++) {m.s_[j] = (MyFloat) soa.s[idx][j]; m.dp_[j] = 0;}
    m.len_ = soa.len[idx];
    if constexpr (!kGeomOnly) {
        for(int j = 0; j < 3; j++) {m.vs_[j] = (MyFloat) soa.node_vs[idx][j];}
        m.mass_ = (double) soa.mass[idx]; m.vmax_ = (double) soa.vmax[idx];
    }
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    if constexpr (!kGeomOnly) {
        for(int j = 0; j < 3; j++) {m.rt_s_[j] = (MyFloat) soa.rt_source_lum_s[idx][j]; m.rt_vs_[j] = (MyFloat) soa.rt_source_lum_vs[idx][j]; m.rt_dp_[j] = 0;}
        m.lum_tot_ = 0;
    }
#endif
#ifdef DM_SCALARFIELD_SCREENING
    if constexpr (!kGeomOnly) {
        for(int j = 0; j < 3; j++) {m.s_dm_[j] = (MyFloat) soa.s_dm[idx][j]; m.vs_dm_[j] = (MyFloat) soa.vs_dm[idx][j]; m.dp_dm_[j] = 0;}
        m.mass_dm_ = (double) soa.mass_dm[idx];
    }
#endif
#ifdef SINK_NODE_MOTION_TRACKED
    if constexpr (!kGeomOnly) {
        for(int j = 0; j < 3; j++) {m.sink_pos_[j] = (MyFloat) soa.sink_pos[idx][j]; m.sink_vel_[j] = (MyFloat) soa.sink_vel[idx][j]; m.sink_dp_[j] = 0;}
        m.sink_mass_ = (double) soa.sink_mass[idx];
    } else if(need_sink) {
        for(int j = 0; j < 3; j++) {m.sink_pos_[j] = (MyFloat) soa.sink_pos[idx][j]; m.sink_dp_[j] = 0;}
        m.sink_mass_ = (double) soa.sink_mass[idx];
    }
#endif
    const integertime node_ti = soa.node_ti[idx];
    if(node_ti > ti) {return 1;}
    if(node_ti == ti) {return 0;}

    if constexpr (kGeomOnly) {
        for(int j = 0; j < 3; j++) {m.vs_[j] = (MyFloat) soa.node_vs[idx][j];}
        m.mass_ = (double) soa.mass[idx]; m.vmax_ = (double) soa.vmax[idx];
#ifdef SINK_NODE_MOTION_TRACKED
        if(need_sink) {
            for(int j = 0; j < 3; j++) {m.sink_vel_[j] = (MyFloat) soa.sink_vel[idx][j];}
        }
#endif
    }

    if(soa.bitflags[idx] & (1u << BITFLAG_NODEHASBEENKICKED))
    {
        /* ext == NULL: the host AoS is retired for this tree and the mirror's local pending-kick arrays are
         * canonical (gpu_gravity_tree_host_aos_stale); a foreign node carries no pending kick there. */
        const bool from_mirror = (ext == NULL);
        /* local slots are [0, MaxNodes); the local arrays' cap is MaxNodes + 1, so slot MaxNodes is foreign slot 0 */
        const bool local_kick  = from_mirror && idx < soa.hmax_per_type_cap - 1;
        for(int j = 0; j < 3; j++) {m.dp_[j] = from_mirror ? (local_kick ? soa.dp[idx][j] : 0) : ext[no].dp[j];}
#ifdef RT_SEPARATELY_TRACK_LUMPOS
        if constexpr (!kGeomOnly) {
            for(int j = 0; j < 3; j++) {m.rt_dp_[j] = from_mirror ? (local_kick ? soa.rt_dp[idx][j] : 0) : ext[no].rt_source_lum_dp[j];}
            {double l = 0; for(int b = 0; b < N_RT_FREQ_BINS; b++) {l += (double) soa.stellar_lum[(long) idx * N_RT_FREQ_BINS + b];} m.lum_tot_ = l;}
        }
#endif
#ifdef DM_SCALARFIELD_SCREENING
        if constexpr (!kGeomOnly) {
            for(int j = 0; j < 3; j++) {m.dp_dm_[j] = from_mirror ? (local_kick ? soa.dp_dm[idx][j] : 0) : ext[no].dp_dm[j];}
        }
#endif
#ifdef SINK_NODE_MOTION_TRACKED
        if(!kGeomOnly || need_sink) {
            for(int j = 0; j < 3; j++) {m.sink_dp_[j] = from_mirror ? (local_kick ? soa.sink_dp[idx][j] : 0) : ext[no].sink_dp[j];}
        }
#endif
        if constexpr (!kGeomOnly) {
            node_motion_fold_kick<node_motion_prediction, false, true>(m);
        } else if(need_sink) {
            node_motion_fold_kick<node_motion_prediction, true, true>(m);
        } else {
            node_motion_fold_kick<node_motion_prediction, true, false>(m);
        }
    }
    double dilation = 1.0;
#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
    dilation = node_timestep_dilation_factor_at(Vec3<double>{(double) m.s_[0], (double) m.s_[1], (double) m.s_[2]});
#endif
    double dt_drift, dt_widen;
    node_motion_intervals(node_ti, ti, dilation, &tables, dt_drift, dt_widen);
    if constexpr (!kGeomOnly) {
        node_motion_advance<node_motion_prediction, false, true>(m, dt_drift, dt_widen);
    } else if(need_sink) {
        node_motion_advance<node_motion_prediction, true, true>(m, dt_drift, dt_widen);
    } else {
        node_motion_advance<node_motion_prediction, true, false>(m, dt_drift, dt_widen);
    }
    return 0;
}

/* The member-independent view of a tree node: its moments as stored, its geometry at the
 * walk time (gpu_grav_node_motion_at), its import classification, and what the walk does
 * with it before any member decides. */
enum gpu_grav_node_step_t { GPU_GRAV_NODE_SKIP_TO_SIBLING, GPU_GRAV_NODE_DESCEND, GPU_GRAV_NODE_DECIDE };
struct gpu_grav_node_prelude_t {
    int idx;                        /* SoA index no - treeBase */
    Vec3<MyFloat> s_node;           /* centre of mass at the walk time (before any star-target subtraction) */
    MyFloat len_node, msoft_node, mass_node;
    Vec3<MyFloat> center_node;
    node_motion_prediction motion;  /* every moving field at the walk time; s_node and len_node are copied out of it */
    int in_foreign_n;
    int fl_tag, fl_type;            /* foreign-leaf identity (sidecar), or 0 / -1 */
    int fl_slot;                    /* foreign slot of the identity above, or -1 */
    double fl_zeta, fl_soft;
    grav_node_kind_t node_kind;
    int sibling, nextnode;
};

/* Load a node and decide what is member-independent about it: an empty node is
 * skipped; a single-particle local or openable-foreign node is descended for an
 * exact force; anything else goes to the per-member decision. Mirrors forcetree.cc.
 * When kGeomOnly is true (traversal-only decision pass), payload-only fields
 * (foreign_leaf_{type,zeta,soft}, RT/DM motion, and optionally sink motion when
 * !kNeedSink) are skipped while calling the exact same SSOT motion and opening helpers. */
template <bool kGeomOnly = false>
static KOKKOS_INLINE_FUNCTION gpu_grav_node_step_t
gpu_grav_node_prelude(const gpu_grav_walk_ctx_t &ctx, int no, gpu_grav_node_prelude_t &nd, bool need_sink = true)
{
    const struct gpu_gravity_tree_soa_t *tree_soa = &ctx.tree_soa;
    const int idx = no - ctx.treeBase;
    nd.idx = idx;
    nd.mass_node = tree_soa->mass[idx];
    nd.sibling = tree_soa->sibling[idx];

    /* empty-node skip: a zero-mass node contributes no force -> the sibling. Never
     * converted to a forced multipole; also avoids descending empty nodes. */
    if(nd.mass_node <= 0) {return GPU_GRAV_NODE_SKIP_TO_SIBLING;}

    nd.nextnode = tree_soa->nextnode[idx];
    const unsigned int bf = tree_soa->bitflags[idx];

    /* LET guard (mirrors forcetree.cc): a foreign node with nextnode < 0 (unreplaced -1
     * sentinel from unpack) must not be opened -- that would exit the walk and skip its force. */
    nd.in_foreign_n = (no >= ctx.treeBase + ctx.maxNodes);

    /* Foreign-leaf identity lookup.  foreign_slot = idx-maxNodes -- the foreign-only sidecar
     * index, EXPLICIT and bounds-checked so it can never be confused with the SoA index idx. */
    nd.fl_tag = 0; nd.fl_type = -1; nd.fl_zeta = 0.0; nd.fl_soft = 0.0; nd.fl_slot = -1;
    if(nd.in_foreign_n && tree_soa->foreign_leaf_tag) {
        int fs = idx - ctx.maxNodes;
        if(fs >= 0 && fs < tree_soa->foreign_leaf_cap) {
            nd.fl_slot = fs;
            nd.fl_tag  = tree_soa->foreign_leaf_tag[fs];
            if constexpr (!kGeomOnly) {
                nd.fl_type = tree_soa->foreign_leaf_type[fs];
                nd.fl_zeta = (double) tree_soa->foreign_leaf_zeta[fs];
                nd.fl_soft = (double) tree_soa->foreign_leaf_soft[fs];
            }
        }
    }

    /* Classify BEFORE anything that could descend, so the wire tag is the one authority on
     * whether this node's children were shipped (mirrors forcetree.cc). */
    nd.node_kind = grav_classify_node(nd.in_foreign_n, nd.fl_tag, nd.nextnode, bf);

    /* single-particle node -> open to its leaf for an exact force.  Only a local node, or a
     * foreign node shipped WITH its children, has anything below it: a foreign node reaching
     * here with the multi-particle bit clear was shipped multipole-only, so its nextnode is
     * the continuation past the subtree and following it would skip the node's mass. */
    if(!(bf & (1u << BITFLAG_MULTIPLEPARTICLES))) {
        if(nd.node_kind == GRAV_NODE_LOCAL || nd.node_kind == GRAV_NODE_FOREIGN_OPENABLE) {return GPU_GRAV_NODE_DESCEND;}
    }

    nd.msoft_node = tree_soa->maxsoft[idx];
    nd.center_node = tree_soa->center[idx];

    /* Only a node some member judges needs its geometry, so only such a node is brought to the walk time. */
    if(gpu_grav_node_motion_at<kGeomOnly>(*tree_soa, ctx.Extnodes, idx, no, ctx.ti, ctx.tables, nd.motion, need_sink)) {
        gpu_grav_note_source_ahead(ctx.time_fault, 1, no, tree_soa->node_ti[idx]);
    }
    nd.s_node = Vec3<MyFloat>{nd.motion.s_[0], nd.motion.s_[1], nd.motion.s_[2]};
    nd.len_node = nd.motion.len_;
    return GPU_GRAV_NODE_DECIDE;
}

/* A node's centre of mass, mass and wrapped separation as ONE member judges and
 * evaluates them. A star target takes no star mass from the tree (star-star pairs are
 * summed exactly in star_direct_gravity_compute(); taking them here too would double
 * them): the tree carries monopoles only, so removing the sinks is exact -- drop their
 * mass and shift the centre of mass to what is left; both terms are on the same clock,
 * since SINK_NODE_MOTION_TRACKED drifts sink_pos with sink_vel exactly as s is drifted
 * with vs. Returns 0 for a pure-star node seen by a star member: nothing is left of it.
 * The decision and the evaluation both derive the geometry through this one function. */
static KOKKOS_INLINE_FUNCTION int
gpu_grav_node_member_geometry(const gpu_grav_walk_ctx_t &ctx, const gpu_grav_node_prelude_t &nd, const gpu_grav_open_inputs_t &open,
                              Vec3<MyFloat> &s_node, MyFloat &mass_node, Vec3<double> &dr, double &r2)
{
    s_node = nd.s_node; mass_node = nd.mass_node;
#ifdef SINGLE_STAR_DIRECT_GRAVITY
    if((open.ptype == 5) && (ctx.tree_soa.sink_mass[nd.idx] > 0))
    {
        MyFloat sm = (MyFloat) ctx.tree_soa.sink_mass[nd.idx];
        if(mass_node - sm <= 0) {return 0;} /* pure-star node */
        Vec3<MyFloat> sp = Vec3<MyFloat>{nd.motion.sink_pos_[0], nd.motion.sink_pos_[1], nd.motion.sink_pos_[2]};   /* on the walk's clock (SINGLE_STAR_DIRECT_GRAVITY tracks sink motion) */
        MyFloat mass_nosink = mass_node - sm;
        for(int k = 0; k < 3; k++) {s_node[k] = (s_node[k]*mass_node - sp[k]*sm) / mass_nosink;}
        mass_node = mass_nosink;
    }
#else
    (void) ctx;
#endif
    dr[0] = s_node[0] - open.pos[0];
    dr[1] = s_node[1] - open.pos[1];
    dr[2] = s_node[2] - open.pos[2];
    gravity_box_nearest_image(dr[0], dr[1], dr[2], -1);
    r2 = dr.norm_sq();
    return 1;
}

/* One member's opening decision at a node the prelude handed over, given the geometry
 * it derived: SKIP, OPEN (descend), or ACCEPT (evaluate as a multipole, or with leaf
 * semantics for a tagged foreign leaf). The predicate (gravtree_opening.h) is the single
 * home for the acceptance geometry: PM short-range cull, neighbour sphere-box /
 * softening-open, the angular and relative criteria, the sink-direct gate. The caller
 * owns the wrapped dr/r2 and the foreign LET policy applied here: a terminal foreign
 * node (a tagged single-particle leaf, or an aggregate shipped multipole-only) has no
 * children here, so a predicate OPEN on it means "accept" -- for a truncated aggregate
 * that is an import that no longer covers what this walk asks of it: reported through
 * `note` (0 none, 1 truncated, 2 unshippable) so the caller can count it at once or hold
 * it until its packet succeeds; the host reports the counts once after the walk. */
#define GPU_GRAV_NOTE_NONE 0
#define GPU_GRAV_NOTE_TRUNCATED 1
#define GPU_GRAV_NOTE_UNSHIPPABLE 2
static KOKKOS_INLINE_FUNCTION gravtree_open_t
gpu_grav_node_member_decide(const gpu_grav_walk_ctx_t &ctx, const gpu_grav_node_prelude_t &nd, const gpu_grav_open_inputs_t &open,
                            MyFloat mass_node, double r2, int &note)
{
    note = GPU_GRAV_NOTE_NONE;
    double cen0 = (double)nd.center_node[0] - open.pos[0];
    double cen1 = (double)nd.center_node[1] - open.pos[1];
    double cen2 = (double)nd.center_node[2] - open.pos[2];
#ifdef PMGRID
    double pred_rcut = open.rcut, pred_rcut2 = open.rcut2;
#else
    double pred_rcut = 0.0, pred_rcut2 = 0.0;
#endif
#ifdef GRAVITY_HYBRID_OPENING_CRIT
    int pred_is_first_step = ctx.is_first_step;
#else
    int pred_is_first_step = 0;
#endif
#if (defined(SINGLE_STAR_TIMESTEPPING) || defined(SINGLE_STAR_FIND_BINARIES)) && defined(SINGLE_STAR_DIRECT_GRAVITY_RADIUS)
    int pred_n_sink = (int)ctx.tree_soa.N_SINK[nd.idx];
#else
    int pred_n_sink = 0;
#endif
    gravtree_open_t pred = gravtree_open_decision_from_distances(
        r2, cen0, cen1, cen2, open.soft, open.soft, open.aold, open.ptype,
        (double)nd.len_node, (double)mass_node, (double)nd.msoft_node,
        pred_rcut, pred_rcut2, pred_n_sink, pred_is_first_step);
    if(pred == GRAV_SKIP_NODE) {return GRAV_SKIP_NODE;}
    if(pred == GRAV_OPEN_NODE && !grav_node_is_terminal(nd.node_kind)) {return GRAV_OPEN_NODE;}
    if(pred == GRAV_OPEN_NODE && nd.node_kind == GRAV_NODE_FOREIGN_TRUNCATED)   {note = GPU_GRAV_NOTE_TRUNCATED;}
    if(pred == GRAV_OPEN_NODE && nd.node_kind == GRAV_NODE_FOREIGN_UNSHIPPABLE) {note = GPU_GRAV_NOTE_UNSHIPPABLE;}
    return GRAV_ACCEPT_MULTIPOLE;
}

/* Count an import-completeness note in the shared per-walk ledger (the host reports it
 * once after the walk). A single-target walk counts at once; a packet holds its notes
 * and counts them only when it succeeds. */
static KOKKOS_INLINE_FUNCTION void
gpu_grav_note_commit(int n_truncated_or_unshippable, int n_unshippable)
{
    if(n_truncated_or_unshippable) {Kokkos::atomic_add(&g_inv_fterm_aggregate, (long long) n_truncated_or_unshippable);}
    if(n_unshippable) {Kokkos::atomic_add(&g_unship_aggregate, (long long) n_unshippable);}
}

/* Whether a member takes a particle leaf at all: star-star pairs are summed exactly in
 * star_direct_gravity_compute(), so a star member passes a star leaf. */
static KOKKOS_INLINE_FUNCTION int
gpu_grav_leaf_member_accepts(const gpu_grav_walk_ctx_t &ctx, int no, const gpu_grav_open_inputs_t &open)
{
#ifdef SINGLE_STAR_DIRECT_GRAVITY
    if(open.ptype == 5) {
#ifdef GIZMO_GPU_GRAV_LEAF_PACK_ENABLED
        const int src_type = (ctx.d_leaf_pack && no < ctx.leaf_pack_count) ? ctx.d_leaf_pack[no].type : ctx.P_dev[no].Type;
#else
        const int src_type = ctx.P_dev[no].Type;
#endif
        if(src_type == 5) {return 0;}
    }
#else
    (void) ctx; (void) no; (void) open;
#endif
    return 1;
}

#if defined(RT_USE_GRAVTREE) || defined(COSMIC_RAY_SUBGRID_LEBRON)
#ifdef GRAVTREE_SOURCE_DEVICE_TU
/* Flatten the canonical fill into the cold routine so the hot walk crosses
 * the device call boundary only once. */
#if defined(__HIPCC__)
__attribute__((flatten))
#endif
static KOKKOS_FUNCTION __attribute__((noinline)) void
gpu_grav_fill_lazy_source(int no, particle_data *particles, gas_cell_data *cells,
                          gravtree_source_inputs_t *__restrict__ source)
{
    gravtree_fill_particle_source_inputs(no, particles, cells, source);
}

#if defined(__HIP_DEVICE_COMPILE__)
/* Return the small source payload in registers on AMDGPU. Passing it by
 * pointer across the device call would otherwise require a lane-private slot. */
template <class Source>
struct gpu_grav_source_register_result {
    static constexpr unsigned bytes = sizeof(Source) <= 64 ? 64 : 128;
    using Registers = unsigned int __attribute__((ext_vector_type(bytes / sizeof(unsigned int))));
    struct alignas(bytes) Payload { Source source; };

    static __device__ __attribute__((noinline, flatten)) Registers
    fill(int no, particle_data *particles, gas_cell_data *cells)
    {
        static_assert(std::is_trivially_copyable<Source>::value, "source payload must be trivially copyable");
        Source source;
        __builtin_memset(&source, 0, sizeof(source));
        gravtree_fill_particle_source_inputs(no, particles, cells, &source);
        Registers regs = {};
        __builtin_memcpy(&regs, &source, sizeof(source));
        return regs;
    }
};

template <class Source>
static KOKKOS_INLINE_FUNCTION void
gpu_grav_read_lazy_source(int no, particle_data *particles, gas_cell_data *cells, Source &source)
{
    if constexpr (sizeof(Source) <= 128) {
        using Result = gpu_grav_source_register_result<Source>;
        const typename Result::Registers regs = Result::fill(no, particles, cells);
        __builtin_memcpy(&source, &regs, sizeof(source));
    } else {
        gpu_grav_fill_lazy_source(no, particles, cells, &source);
    }
}
#endif

static KOKKOS_INLINE_FUNCTION bool
gpu_grav_leaf_needs_source(int type, bool valid_gas_target)
{
#ifdef RT_USE_GRAVTREE
    if(valid_gas_target && ((1 << type) & (RT_SOURCES))) {
        /* With no gas emission bands, the dispatcher has no gas source.
         * Type 1 is neither a stellar population nor a sink. */
        if(type != 1
#if !defined(RADTRANSFER) && !defined(NUCLEAR_NETWORK_NEUTRINOS)
           && type != 0
#endif
           ) {return true;}
    }
#endif
#ifdef SINK_PHOTONMOMENTUM
    if(valid_gas_target && type == 5) {return true;}
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    if(type == 4 || type == 5) {return true;}
#endif
    return false;
}
#endif

/* Evaluate source luminosity from the stored state of a local leaf, after the
 * gravity pair arithmetic. Foreign leaves and internal nodes carry moments. */
static KOKKOS_INLINE_FUNCTION void
gpu_grav_load_leaf_emission(const gpu_grav_walk_ctx_t &ctx, int no, int source_type,
                            const gpu_grav_member_inputs_t &in, const Vec3<double> &dr,
                            gpu_grav_src_payload_t &pl)
{
    (void) source_type; (void) in; (void) dr;
#ifdef GRAVTREE_SOURCE_DEVICE_TU
    gravtree_source_inputs_t lazy_src;
    if(ctx.use_lazy_source) {
#ifdef RT_USE_GRAVTREE
        const bool valid_gas_target = in.valid_gas_particle_for_rt;
#else
        const bool valid_gas_target = false;
#endif
        if(gpu_grav_leaf_needs_source(source_type, valid_gas_target)) {
#if defined(__HIP_DEVICE_COMPILE__)
            gpu_grav_read_lazy_source(no, ctx.P_dev, ctx.CellP_dev, lazy_src);
#else
            gpu_grav_fill_lazy_source(no, ctx.P_dev, ctx.CellP_dev, &lazy_src);
#endif
        } else {
#ifdef RT_USE_GRAVTREE
            lazy_src.rt_active = 0;
#endif
#ifdef SINK_PHOTONMOMENTUM
            lazy_src.bh_active = 0;
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
            lazy_src.cr_inject = 0;
#endif
        }
    }
#endif
#ifdef RT_USE_GRAVTREE
    /* Load leaf luminosity only for valid gas targets (mirrors forcetree.cc; the RT
     * accumulation is gated the same way, so non-gas targets never read these and
     * skipping the loads avoids the wasted per-leaf table traffic). */
    {int kf; for(kf=0; kf<N_RT_FREQ_BINS; kf++) {pl.mass_stellarlum[kf]=0.0;}}
    pl.d_stellarlum = {};
#ifdef CHIMES_STELLAR_FLUXES
    {int kc; for(kc=0; kc<CHIMES_LOCAL_UV_NBINS; kc++) {pl.chimes_mass_stellarlum_G0[kc]=0; pl.chimes_mass_stellarlum_ion[kc]=0;}}
#endif
#ifdef SINK_PHOTONMOMENTUM
    pl.mass_sinklumwt_forradfb = 0.0;
#endif
    {
        GRAV_NVCXX_GATE int valid_gas_particle_for_rt = in.valid_gas_particle_for_rt;
        if(valid_gas_particle_for_rt)
        {
            pl.d_stellarlum = dr;
            int kf; for(kf=0; kf<N_RT_FREQ_BINS; kf++) {
#if defined(GRAVTREE_SOURCE_DEVICE_TU)
                pl.mass_stellarlum[kf] = ctx.use_lazy_source ? (lazy_src.rt_active ? lazy_src.src_lum[kf] : (MyFloat)0)
                                                             : ctx.rt_data.src_lum[(long)no * N_RT_FREQ_BINS + kf];
#else
                pl.mass_stellarlum[kf] = ctx.rt_data.src_lum[(long)no * N_RT_FREQ_BINS + kf];
#endif
            }
#ifdef CHIMES_STELLAR_FLUXES
            for(kf=0; kf<CHIMES_LOCAL_UV_NBINS; kf++) {
#if defined(GRAVTREE_SOURCE_DEVICE_TU)
                pl.chimes_mass_stellarlum_G0[kf]  = ctx.use_lazy_source ? (lazy_src.rt_active ? lazy_src.src_lum_G0[kf]  : 0.0) : ctx.rt_data.src_lum_G0[(long)no * CHIMES_LOCAL_UV_NBINS + kf];
                pl.chimes_mass_stellarlum_ion[kf] = ctx.use_lazy_source ? (lazy_src.rt_active ? lazy_src.src_lum_ion[kf] : 0.0) : ctx.rt_data.src_lum_ion[(long)no * CHIMES_LOCAL_UV_NBINS + kf];
#else
                pl.chimes_mass_stellarlum_G0[kf] = ctx.rt_data.src_lum_G0[(long)no * CHIMES_LOCAL_UV_NBINS + kf];
                pl.chimes_mass_stellarlum_ion[kf] = ctx.rt_data.src_lum_ion[(long)no * CHIMES_LOCAL_UV_NBINS + kf];
#endif
            }
#endif
#ifdef SINK_PHOTONMOMENTUM
            /* per-sink-leaf angle-weighted luminosity (shared formula helper) */
            if(source_type == 5) {
                double bhlum_t, bha0, bha1, bha2;
#if defined(GRAVTREE_SOURCE_DEVICE_TU)
                if(ctx.use_lazy_source) {
                    bhlum_t = lazy_src.bh_active ? (double)lazy_src.bh_lum : 0.0;
                    bha0 = lazy_src.bh_active ? (double)lazy_src.bh_angle[0] : 0.0;
                    bha1 = lazy_src.bh_active ? (double)lazy_src.bh_angle[1] : 0.0;
                    bha2 = lazy_src.bh_active ? (double)lazy_src.bh_angle[2] : 0.0;
                } else
#endif
                {
                    bhlum_t = (double) ctx.sink_data.bh_lum[no];
                    bha0 = (double) ctx.sink_data.bh_angle[no][0]; bha1 = (double) ctx.sink_data.bh_angle[no][1]; bha2 = (double) ctx.sink_data.bh_angle[no][2];
                }
                pl.mass_sinklumwt_forradfb = grav_sink_fb_angleweight(bhlum_t, bha0, bha1, bha2, dr[0], dr[1], dr[2]);
            }
#endif
        }
    }
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    /* leaf CR source injection (mirrors forcetree.cc) */
#if defined(GRAVTREE_SOURCE_DEVICE_TU)
    pl.cr_injection = ctx.use_lazy_source ? (double) lazy_src.cr_inject : (double) ctx.cr_data.cr_inject[no];
#else
    pl.cr_injection = (double) ctx.cr_data.cr_inject[no];
#endif
#endif
}
#endif

/* Evaluate one loaded element for a member: the shared pair seam and then the
 * walker-local payload blocks. The element's pair inputs are in src (dr wrapped,
 * r2, mass, secondary softening/type/zeta and the gated per-pair terms); its payload
 * values are in pl. */
static KOKKOS_INLINE_FUNCTION void
gpu_grav_evaluate_pair(const gpu_grav_walk_ctx_t &ctx, const gpu_grav_member_inputs_t &in, grav_pair_core_acc_t &core, grav_pair_optional_acc_t &pair, gpu_grav_member_optional_sums_t &optional_sums, grav_pair_src_t &src, gpu_grav_src_payload_t &pl, int leaf)
{
    if(!((src.r2 > 0.0) && (src.mass > 0.0))) {return;}
#if defined(RT_USE_GRAVTREE) || defined(COSMIC_RAY_SUBGRID_LEBRON)
#if defined(GRAVITY_SPHERICAL_SYMMETRY) && defined(RT_USE_GRAVTREE)
    const Vec3<double> leaf_dr = src.dr;
#else
    const auto &leaf_dr = src.dr;
#endif
#else
    (void) leaf;
#endif
    /* pair-wise gravity, PM truncation, and the accumulations inside the PM short-range
     * gate, via the shared evaluation (gravtree_force_kernel.h), the single home for the
     * pair physics on both walks */
    grav_pair_result_t res = grav_pair_evaluate_core(in.tgt, src, core, pair);
    const double r = res.r, fac_accel = res.fac_accel;
    (void) r; (void) fac_accel;
#ifdef GIZMO_GPU_EWALD_POT_CORRECTION
    /* Ewald periodic-image potential correction (mirrors forcetree.cc), from dr as the
     * evaluation left it. Pure-tree periodic only; under PMGRID the long-range potential
     * comes from the PM solver.  active is 1 in a healthy run (acquire failure hard-stops
     * the caller); the guard only covers the post-endrun drain. */
    if(ctx.ewald_pot.active) {
        grav_ewald_interp_weights ew = grav_ewald_interp_setup(src.dr[0], src.dr[1], src.dr[2], ctx.ewald_pot.fac_intp);
        core.pot += src.mass * grav_ewald_interp_apply(ctx.ewald_pot.potcorr, ew);
    }
#endif
#ifdef COUNT_MASS_IN_GRAVTREE
    /* counted only for accepted interactions (r2>0, mass>0), mirroring forcetree.cc -- the
     * walk excludes the target's own (r2==0) leaf; gravtree.cc adds it back exactly once. */
    optional_sums.tree_mass += src.mass;
#endif

    /* RT cluster payloads.  Structure mirrors forcetree.cc: OUTSIDE the PM short-range
     * gate, so for an out-of-range source fac_accel is the raw un-truncated value here
     * (used by the TREECOL column estimate, which has no PM-side completion);
     * RT_USE_GRAVTREE computes its own fac_rt from d_stellarlum independently. */
#ifdef RT_USE_TREECOL_FOR_NH
    {
        const double angular_bin_size = 4.0 * M_PI / RT_USE_TREECOL_FOR_NH;
        grav_treecol_accumulate(src.dr, r, fac_accel, pl.gasmass, src.mass, angular_bin_size, optional_sums.treecol_angular_bins);
    }
#endif
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
    if(in.open.ptype == 0) {treecol_pixels_accumulate(optional_sums.treecol_pixel_column, src.dr, r, DMAX(in.tgt.h, src.h_p), pl.dustmass);}
#endif
#ifdef SINK_SEED_FROM_LOCALGAS_TOTALMENCCRITERIA
    /* per-interaction mass accumulation: each visited node contributes its multipole mass when within Rcrit */
    if(r < in.r_for_total_menclosed) {optional_sums.m_enc_in_rcrit += src.mass;}
#endif
#if defined(RT_USE_GRAVTREE) || defined(COSMIC_RAY_SUBGRID_LEBRON)
    if(leaf >= 0) {gpu_grav_load_leaf_emission(ctx, leaf, src.ptype_sec, in, leaf_dr, pl);}
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    grav_cr_lebron_accumulate(in.open.ptype, r, in.open.soft, pl.cr_injection, in.cr_active_gate, ctx.cr_data.t_max_cr, in.tgt.pm, optional_sums.SubGrid_CosmicRayEnergyDensity);
#endif
#ifdef RT_USE_GRAVTREE
    {
        GRAV_NVCXX_GATE int valid_gas_particle_for_rt = in.valid_gas_particle_for_rt;
        if(valid_gas_particle_for_rt)
        {
            /* payload formulas in the shared helper; fac_rt computed there from d_stellarlum
             * (may differ from dr when RT_SEPARATELY_TRACK_LUMPOS; otherwise d_stellarlum == dr) */
            grav_rt_src_t rt_src = {}; rt_src.d_stellarlum = pl.d_stellarlum; rt_src.soft = in.open.soft; rt_src.mass_stellarlum = pl.mass_stellarlum;
#ifdef CHIMES_STELLAR_FLUXES
            rt_src.chimes_mass_stellarlum_G0 = pl.chimes_mass_stellarlum_G0; rt_src.chimes_mass_stellarlum_ion = pl.chimes_mass_stellarlum_ion;
#endif
#ifdef SINK_PHOTONMOMENTUM
            rt_src.mass_sinklumwt_forradfb = pl.mass_sinklumwt_forradfb;
#endif
#if defined(RT_LEBRON) && !defined(RT_USE_GRAVTREE_SAVE_RAD_FLUX)
            rt_src.fac_stellum = in.fac_stellum;
#endif
            grav_rt_accum_t rt_accum = {};
#if defined(RT_USE_GRAVTREE_SAVE_RAD_ENERGY)
            rt_accum.Rad_E_gamma = optional_sums.Rad_E_gamma;
#endif
#ifdef CHIMES_STELLAR_FLUXES
            rt_accum.chimes_flux_G0 = optional_sums.chimes_flux_G0; rt_accum.chimes_flux_ion = optional_sums.chimes_flux_ion;
#endif
#ifdef GALSF_FB_FIRE_RT_LONGRANGE
            rt_accum.incident_flux_uv = &optional_sums.incident_flux_uv; rt_accum.incident_flux_euv = &optional_sums.incident_flux_euv;
#endif
#ifdef SINK_COMPTON_HEATING
            rt_accum.incident_flux_agn = &optional_sums.incident_flux_agn;
#endif
#ifdef RT_OTVET
            rt_accum.RT_ET = optional_sums.RT_ET;
#endif
#if defined(RT_USE_GRAVTREE_SAVE_RAD_FLUX)
            rt_accum.Rad_Flux = optional_sums.Rad_Flux;
#endif
            grav_rt_payload_accumulate(rt_src, rt_accum, core.acc);
        }
    }
#endif /* RT_USE_GRAVTREE */
#ifdef DM_SCALARFIELD_SCREENING
    /* Yukawa-screened scalar-field force on non-gas targets (shared helper;
     * own table gate keyed on the dm-center distance, outside the main PM gate) */
    if(in.open.ptype != 0)
    {
        Vec3<double> d_dm = pl.d_dm;   /* the helper takes the displacement by non-const reference */
        grav_dm_scalarfield_accumulate(d_dm, pl.mass_dm_local, in.open.soft, in.tgt.pm, core.acc);
    }
#endif
}

/* Load a particle leaf for a member through the P_dev adapter. The
 * source's position, velocity and mass are its state at the walk time
 * (gpu_grav_particle_source_at), except where the Hermite predictor replaces the position
 * and velocity; everything else is read as stored. */
static KOKKOS_INLINE_FUNCTION void
gpu_grav_load_leaf(const gpu_grav_walk_ctx_t &ctx, int no, const gpu_grav_member_inputs_t &in,
                   gpu_grav_member_optional_sums_t &optional_sums, grav_pair_src_t &src, gpu_grav_src_payload_t &pl)
{
    struct particle_data *P_dev = ctx.P_dev;
    src.h_p = -1.0; src.ptype_sec = -1; src.zeta_sec = 0.0;   /* unconditional, matching the CPU walk: consumed by the shared pair kernel */
#if defined(SINK_DYNFRICTION_FROMTREE) || defined(COMPUTE_JERK_IN_GRAVTREE)
    src.dv = Vec3<double>{0,0,0};
#endif
#ifdef SINK_DYNFRICTION_FROMTREE
    src.m_j_eff_for_df = 0.0;
#endif
#ifdef GRAVITY_SPHERICAL_SYMMETRY
    src.r_source = 0.0;
#endif

    Vec3<double> src_pos, src_vel;
    double src_mass_val = 0.0;
#if defined(SINGLE_STAR_TIMESTEPPING) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
    double src_max_fb_vel = 0.0;
#endif
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
    double src_dustmass = 0.0;
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    MyFloat src_tidal_prev[6] = {0, 0, 0, 0, 0, 0};
#endif
    bool leaf_pack_used = false;
#ifdef GIZMO_GPU_GRAV_LEAF_PACK_ENABLED
    if(ctx.d_leaf_pack && no < ctx.leaf_pack_count) {
        const gpu_grav_leaf_pack_t lp = ctx.d_leaf_pack[no];
        if(lp._pad0 != 0 && ctx.time_fault) {gpu_grav_note_source_ahead(ctx.time_fault, 0, no, P_dev ? P_dev[no].Ti_current : (ctx.ti + 1));}
        src_pos = Vec3<double>{lp.pos[0], lp.pos[1], lp.pos[2]};
        src_mass_val = lp.mass;
        src.h_p = lp.h_p;
        src.ptype_sec = lp.type;
        src.zeta_sec = lp.zeta_sec;
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
        src_dustmass = lp.dustmass;
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
        for(int kk = 0; kk < 6; kk++) {src_tidal_prev[kk] = lp.tidal_tensorps_prevstep[kk];}
#endif
#ifdef GIZMO_GPU_GRAV_LEAF_PACK_WITH_VEL
        src_vel = Vec3<double>{lp.vel[0], lp.vel[1], lp.vel[2]};
#if defined(SINGLE_STAR_TIMESTEPPING) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
        src_max_fb_vel = lp.max_feedback_vel;
#endif
#else
        src_vel = Vec3<double>{0, 0, 0};
#endif
        leaf_pack_used = true;
    }
#endif
    if(!leaf_pack_used) {
        const gpu_grav_particle_now_t motion = gpu_grav_particle_source_at(P_dev, ctx.CellP_dev, no, ctx.ti, ctx.tables, ctx.time_fault);
        src_pos = motion.pos;
        src_vel = motion.vel;   /* unconditional, mirroring forcetree.cc: the sink-proximity block reads it under SINK_CALC_DISTANCES, which several flags reach without the jerk or dynamical-friction terms */
        src_mass_val = motion.mass;
#ifdef HERMITE_INTEGRATION
        /* On a Hermite pass a source the Hermite integrator owns but is not advancing this
           step is second-order wrong where it stands; evaluate it from its own start-of-step
           state instead. Same helper and same conditions as the host walk, so the two agree
           whichever one a step routes to. Single sources only; nothing is written back. */
        if(hermite_source_needs_prediction(no, P_dev, ctx.hermite.state)) {
            hermite_predict_source_state(no, P_dev, ctx.hermite.state, &ctx.tables, src_pos, src_vel);
        }
#endif
    }
    src.dr = src_pos - in.open.pos;
    gravity_box_nearest_image(src.dr[0], src.dr[1], src.dr[2], -1);
    src.r2 = src.dr.norm_sq();
    src.mass = src_mass_val;
#ifdef DM_SCALARFIELD_SCREENING
    /* per-interaction DM state for this leaf particle (mirrors forcetree.cc) */
    if(in.open.ptype != 0 && P_dev[no].Type == 1) { pl.d_dm = src.dr; pl.mass_dm_local = src.mass; }
    else { pl.d_dm = Vec3<double>{0,0,0}; pl.mass_dm_local = 0; }
#endif
#ifdef GRAVITY_SPHERICAL_SYMMETRY
    src.r_source = grav_spherical_symmetry_r_from_center(src_pos[0],src_pos[1],src_pos[2],in.sph_center[0],in.sph_center[1],in.sph_center[2]);
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    /* the secondary's previous-step tidal tensor (mirrors forcetree.cc) */
    if(leaf_pack_used) {
        for(int kk = 0; kk < 6; kk++) src.j_zeta_tidal_tensorps_prevstep.data[kk] = (double) src_tidal_prev[kk];
    } else {
        SymmetricTensor2<MyFloat> tmp = P_dev[no].tidal_tensorps_prevstep;
        for(int kk = 0; kk < 6; kk++) src.j_zeta_tidal_tensorps_prevstep.data[kk] = (double) tmp.data[kk];
    }
#endif
#if defined(SINK_DYNFRICTION_FROMTREE) || defined(COMPUTE_JERK_IN_GRAVTREE)
    src.dv = src_vel - in.vel;
#endif
#ifdef SINK_DYNFRICTION_FROMTREE
    src.m_j_eff_for_df = src.mass;
#endif
    /* secondary (leaf) softening, loaded unconditionally so a pair whose source softening
     * exceeds the target's gets the symmetrized max(h,h_p) force (mirrors forcetree.cc).
     * ptype_sec/zeta_sec stay gated -- only the adaptive symmetrize-by-averaging path uses them. */
    if(!leaf_pack_used) {
        src.h_p = gpu_force_softening_kernel_radius(P_dev, no);
        src.ptype_sec = P_dev[no].Type;
#if defined(ADAPTIVE_GRAVSOFT_FORGAS)
        if(src.ptype_sec == 0) {src.zeta_sec = gpu_get_ags_zeta(P_dev, no);}
#elif defined(ADAPTIVE_GRAVSOFT_FORALL)
        src.zeta_sec = gpu_get_ags_zeta(P_dev, no);
#endif
#if defined(SINGLE_STAR_TIMESTEPPING) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
        src_max_fb_vel = (double) P_dev[no].MaxFeedbackVel;
#endif
    }
#ifdef STELLAR_DILATION_LOCAL_FRAME
    src.is_stellar_source = (in.open.ptype == 4 && src.ptype_sec == 4) ? 1 : 0;
    if(src.is_stellar_source) {
        src.stellar_velocity = src_vel;
#ifdef BOX_SHEARING
        NGB_SHEARBOX_BOUNDARY_VELCORR_(in.open.pos, src_pos, src.stellar_velocity, -1);
#endif
    }
#endif
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
    pl.gasmass = (src.ptype_sec == 0) ? src.mass : 0.0;
#if defined(SINK_ALPHADISK_ACCRETION) && defined(RT_USE_TREECOL_FOR_NH)
    /* gas at the inner edge of a sink's alpha-disk should not see a hole due to
     * the sink (mirrors forcetree.cc leaf branch + the node-moment kernel). */
    if(src.ptype_sec == 5) {pl.gasmass = (double) P_dev[no].Sink_Mass_Reservoir;}
#endif
#endif
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
    pl.dustmass = (in.open.ptype == 0) ? (leaf_pack_used ? src_dustmass : treecol_pixels_dust_mass_readonly(no, src.mass, P_dev, ctx.CellP_dev)) : 0;
#endif
    /* Sink-distance + single-star timestepping tracking on particle leafs via the
     * shared helper (gravtree_force_kernel.h) -- CPU-walk semantics verbatim. */
#ifdef SINK_CALC_DISTANCES
    if((src.r2 > 0) && (src.mass > 0))
    {
        grav_sink_prox_target_t prox_target = {}; prox_target.ptype = in.open.ptype; prox_target.pmass = in.pmass; prox_target.soft = in.open.soft;
#if defined(SINGLE_STAR_TIMESTEPPING)
        prox_target.vel = in.vel;
#endif
        grav_sink_prox_leaf_src_t prox_src = {}; prox_src.src_type = src.ptype_sec; prox_src.src_mass = src.mass; prox_src.motion.vel = src_vel;   /* the state this interaction was evaluated at, mirroring forcetree.cc, so (dr, vel) stays a consistent pair on a Hermite pass */
#if defined(SPECIAL_POINT_MOTION) || defined(SPECIAL_POINT_WEIGHTED_MOTION)
        prox_src.motion.acc = P_dev[no].Acc_Total_PrevStep;
#endif
#if defined(SINGLE_STAR_TIMESTEPPING) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
        prox_src.motion.max_feedback_vel = src_max_fb_vel;
#endif
        grav_sink_prox_leaf_accumulate(src.r2, src.dr, prox_target, prox_src, optional_sums.sink_prox);
    }
#endif /* SINK_CALC_DISTANCES */

}

/* Load an accepted node for a member through the SoA adapter and evaluate it, given
 * the node's geometry as this member derived it (gpu_grav_node_member_geometry). A
 * tagged real foreign single-particle leaf is consumed with particle-leaf secondary
 * semantics: the node payload supplies mass/h_p and the synthesized RT/sink/CR/tidal
 * terms (singleton-aggregate == particle value); the two leaf-identity fields the
 * moment cannot carry (Type + AGS_zeta) are restored via the shared seam so
 * grav_force_pair applies AGS symmetrization/zeta exactly as on the source's home rank. */
static KOKKOS_INLINE_FUNCTION void
gpu_grav_load_node(const gpu_grav_walk_ctx_t &ctx, const gpu_grav_node_prelude_t &nd, const gpu_grav_member_inputs_t &in,
                   gpu_grav_member_optional_sums_t &optional_sums, grav_pair_src_t &src, gpu_grav_src_payload_t &pl,
                   const Vec3<MyFloat> &s_node, MyFloat mass_node, const Vec3<double> &dr, double r2)
{
    const struct gpu_gravity_tree_soa_t *tree_soa = &ctx.tree_soa;
    const int idx = nd.idx;
    src.dr = dr; src.r2 = r2; src.mass = mass_node;
    src.h_p = nd.msoft_node; src.ptype_sec = -1; src.zeta_sec = 0.0;
#if defined(SINK_DYNFRICTION_FROMTREE) || defined(COMPUTE_JERK_IN_GRAVTREE)
    src.dv = Vec3<double>{0,0,0};
#endif
#ifdef SINK_DYNFRICTION_FROMTREE
    src.m_j_eff_for_df = 0.0;
#endif
#ifdef GRAVITY_SPHERICAL_SYMMETRY
    src.r_source = 0.0;
#endif
    if(nd.fl_tag == 1) {
        grav_apply_foreign_leaf_identity(nd.fl_tag, nd.fl_type, nd.fl_zeta, nd.fl_soft, &src.ptype_sec, &src.zeta_sec, &src.h_p);
    }
#ifdef STELLAR_DILATION_LOCAL_FRAME
    {
        const unsigned int bf = tree_soa->bitflags[idx];
        const bool local_pure_star = !(bf & (1u << BITFLAG_INTERNAL_TOPLEVEL)) &&
            (NODE_TYPE_PRESENCE(bf) == (1u << 4));
        const bool pure_star_node = (src.ptype_sec < 0) &&
            (local_pure_star || (bf & (1u << BITFLAG_PURE_TYPE4_NODE)));
        src.is_stellar_source = (in.open.ptype == 4 && (src.ptype_sec == 4 || pure_star_node)) ? 1 : 0;
        if(src.is_stellar_source) {
            src.stellar_velocity = {(double)nd.motion.vs_[0], (double)nd.motion.vs_[1], (double)nd.motion.vs_[2]};
#ifdef BOX_SHEARING
            NGB_SHEARBOX_BOUNDARY_VELCORR_(in.open.pos, s_node, src.stellar_velocity, -1);
#endif
        }
    }
#endif
#ifdef DM_SCALARFIELD_SCREENING
    /* per-interaction DM state for this accepted node (mirrors forcetree.cc): d_dm uses the
     * DM CoM s_dm, NOT the total CoM (s_node). */
    if(in.open.ptype != 0) {
        pl.d_dm[0] = (double)nd.motion.s_dm_[0] - in.open.pos[0];
        pl.d_dm[1] = (double)nd.motion.s_dm_[1] - in.open.pos[1];
        pl.d_dm[2] = (double)nd.motion.s_dm_[2] - in.open.pos[2];
        pl.mass_dm_local = (double)tree_soa->mass_dm[idx];
    } else { pl.d_dm = Vec3<double>{0,0,0}; pl.mass_dm_local = 0; }
#endif
#ifdef GRAVITY_SPHERICAL_SYMMETRY
    src.r_source = grav_spherical_symmetry_r_from_center(s_node[0],s_node[1],s_node[2],in.sph_center[0],in.sph_center[1],in.sph_center[2]);
#else
    (void) s_node;
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    /* the node's previous-step tidal tensor from the SoA (mirrors forcetree.cc) */
    for(int kk = 0; kk < 6; kk++) {
        src.j_zeta_tidal_tensorps_prevstep.data[kk] = (double) tree_soa->tidal_tensorps[(long)idx * 6 + kk];
    }
#endif
#if defined(SINK_DYNFRICTION_FROMTREE) || defined(COMPUTE_JERK_IN_GRAVTREE)
    src.dv[0] = (double) nd.motion.vs_[0] - in.vel[0];
    src.dv[1] = (double) nd.motion.vs_[1] - in.vel[1];
    src.dv[2] = (double) nd.motion.vs_[2] - in.vel[2];
#endif
#ifdef HERMITE_FOREIGN_SOURCE_TABLE
    int k_gh = -1;   /* owner-side Hermite state of a foreign leaf, when one replaces the snapshot */
    /* A foreign real leaf of a Hermite type, on a Hermite pass: the owner-side state (hermite_ghost_entry)
       in place of the imported snapshot. Mirrors forcetree.cc. */
    if(nd.fl_tag == 1 && ctx.hermite.ghost && ctx.hermite.foreign_leaf_id && nd.fl_slot >= 0
       && (HERMITE_INTEGRATION & (1 << nd.fl_type)) && src.mass > 0)
    {
        k_gh = hermite_ghost_lookup(ctx.hermite.ghost, ctx.hermite.n_ghost, ctx.hermite.foreign_leaf_id[nd.fl_slot]);
        if(k_gh >= 0) {
            src.dr = ctx.hermite.ghost[k_gh].pos - in.open.pos;
            gravity_box_nearest_image(src.dr[0], src.dr[1], src.dr[2], -1);
            src.r2 = src.dr.norm_sq();
#if defined(SINK_DYNFRICTION_FROMTREE) || defined(COMPUTE_JERK_IN_GRAVTREE)
            src.dv = ctx.hermite.ghost[k_gh].vel - in.vel;
#endif
#ifdef STELLAR_DILATION_LOCAL_FRAME
            if(in.open.ptype == 4 && src.ptype_sec == 4) {
                src.stellar_velocity = ctx.hermite.ghost[k_gh].vel;
#ifdef BOX_SHEARING
                NGB_SHEARBOX_BOUNDARY_VELCORR_(in.open.pos, ctx.hermite.ghost[k_gh].pos, src.stellar_velocity, -1);
#endif
            }
#endif
        }
    }
#endif
#ifdef SINK_DYNFRICTION_FROMTREE
    {
        long np = tree_soa->N_part[idx];
        src.m_j_eff_for_df = (np > 0) ? (src.mass / (double)np) : 0.0;
    }
#endif
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
    pl.gasmass = tree_soa->gasmass[idx];
#endif
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
    pl.dustmass = tree_soa->dustmass[idx];
#endif
#ifdef RT_USE_GRAVTREE
    /* Load node stellar luminosity only for valid gas targets (mirrors forcetree.cc; the RT
     * accumulation is gated the same way). */
    {int kf; for(kf=0; kf<N_RT_FREQ_BINS; kf++) {pl.mass_stellarlum[kf]=0.0;}}
    pl.d_stellarlum = {};
#ifdef CHIMES_STELLAR_FLUXES
    {int kc; for(kc=0; kc<CHIMES_LOCAL_UV_NBINS; kc++) {pl.chimes_mass_stellarlum_G0[kc]=0; pl.chimes_mass_stellarlum_ion[kc]=0;}}
#endif
#ifdef SINK_PHOTONMOMENTUM
    pl.mass_sinklumwt_forradfb = 0.0;
#endif
    {
        GRAV_NVCXX_GATE int valid_gas_particle_for_rt = in.valid_gas_particle_for_rt;
        if(valid_gas_particle_for_rt)
        {
            int kf; for(kf=0; kf<N_RT_FREQ_BINS; kf++) {
                pl.mass_stellarlum[kf] = tree_soa->stellar_lum[idx * N_RT_FREQ_BINS + kf];
            }
#ifdef CHIMES_STELLAR_FLUXES
            for(kf=0; kf<CHIMES_LOCAL_UV_NBINS; kf++) {
                pl.chimes_mass_stellarlum_G0[kf] = tree_soa->chimes_stellar_lum_G0[(long)idx * CHIMES_LOCAL_UV_NBINS + kf];
                pl.chimes_mass_stellarlum_ion[kf] = tree_soa->chimes_stellar_lum_ion[(long)idx * CHIMES_LOCAL_UV_NBINS + kf];
            }
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
            pl.d_stellarlum[0] = nd.motion.rt_s_[0] - in.open.pos[0];
            pl.d_stellarlum[1] = nd.motion.rt_s_[1] - in.open.pos[1];
            pl.d_stellarlum[2] = nd.motion.rt_s_[2] - in.open.pos[2];
            gravity_box_nearest_image(pl.d_stellarlum[0], pl.d_stellarlum[1], pl.d_stellarlum[2], -1);
#else
            pl.d_stellarlum = src.dr;
#endif
#ifdef SINK_PHOTONMOMENTUM
            /* node-aggregated sink angle-weighted luminosity (shared formula helper) */
            pl.mass_sinklumwt_forradfb = grav_sink_fb_angleweight((double) tree_soa->sink_lum[idx],
                                                                  (double) tree_soa->sink_lum_grad[idx][0], (double) tree_soa->sink_lum_grad[idx][1], (double) tree_soa->sink_lum_grad[idx][2],
                                                                  pl.d_stellarlum[0], pl.d_stellarlum[1], pl.d_stellarlum[2]);
#endif
        }
    }
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    /* node-aggregated CR injection (mirrors forcetree.cc) */
    pl.cr_injection = (double) tree_soa->cr_injection[idx];
#endif
    /* Node-side sink distance + timestepping accumulators via the shared helper
     * (gravtree_force_kernel.h) -- CPU-walk semantics verbatim. The sink_vel/sink_acc
     * SoA fields are populated from Nodes[] by gpu_pseudo_update + gpu_moment_refresh. */
#ifdef SINK_CALC_DISTANCES
#ifdef SPECIAL_POINT_WEIGHTED_MOTION
    {
        Vec3<double> node_vs = Vec3<double>{(double)nd.motion.vs_[0], (double)nd.motion.vs_[1], (double)nd.motion.vs_[2]};
        grav_sink_prox_node_specialweighted(src.r2, node_vs, in.open.ptype, optional_sums.sink_prox);
    }
#endif
    if(tree_soa->sink_mass[idx] > 0)
    {
        Vec3<double> sink_dr;
#ifdef SINK_NODE_MOTION_TRACKED
        for(int k = 0; k < 3; k++) {sink_dr[k] = nd.motion.sink_pos_[k] - in.open.pos[k];}   /* moves with its sinks: at the walk time */
#else
        for(int k = 0; k < 3; k++) {sink_dr[k] = tree_soa->sink_pos[idx][k] - in.open.pos[k];}   /* not moved between builds */
#endif
#ifdef HERMITE_FOREIGN_SOURCE_TABLE
        if(k_gh >= 0) {sink_dr = ctx.hermite.ghost[k_gh].pos - in.open.pos;}   /* the singleton sink IS the leaf: same state as the force */
#endif
        gravity_box_nearest_image(sink_dr[0], sink_dr[1], sink_dr[2], -1);
        grav_sink_prox_target_t prox_target = {}; prox_target.ptype = in.open.ptype; prox_target.pmass = in.pmass; prox_target.soft = in.open.soft;
#if defined(SINGLE_STAR_TIMESTEPPING)
        prox_target.vel = in.vel;
#endif
        grav_sink_prox_node_src_t prox_src = {}; prox_src.sink_mass = (double) tree_soa->sink_mass[idx];
#if defined(SINGLE_STAR_FIND_BINARIES)
        prox_src.n_sink = (int) tree_soa->N_SINK[idx];
#endif
#if defined(SINGLE_STAR_TIMESTEPPING) || defined(SPECIAL_POINT_MOTION)
        prox_src.motion.vel = Vec3<double>{(double)nd.motion.sink_vel_[0], (double)nd.motion.sink_vel_[1], (double)nd.motion.sink_vel_[2]};
#ifdef HERMITE_FOREIGN_SOURCE_TABLE
        if(k_gh >= 0) {prox_src.motion.vel = ctx.hermite.ghost[k_gh].vel;}
#endif
#endif
#if defined(SPECIAL_POINT_MOTION)
        prox_src.motion.acc = tree_soa->sink_acc[idx];
#endif
#if defined(SINGLE_STAR_TIMESTEPPING) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
        prox_src.motion.max_feedback_vel = tree_soa->MaxFeedbackVel[idx];
#endif
        grav_sink_prox_node_accumulate(src.r2, sink_dr, prox_src, prox_target, optional_sums.sink_prox);
    }
#endif /* SINK_CALC_DISTANCES */

}

/* Write a completed member's outputs to P_dev / CellP_dev (the host scatter loop in
 * gpu_gravtree_walk_primary copies them to P[] / CellP[]) and return the three the
 * caller collects directly. Mirrors forcetree.cc (mode=0). */
static KOKKOS_INLINE_FUNCTION void
gpu_grav_member_finish(const gpu_grav_walk_ctx_t &ctx, const gpu_grav_member_inputs_t &in, const grav_pair_core_acc_t &core, const grav_pair_optional_acc_t &pair, const gpu_grav_member_optional_sums_t &optional, Vec3<double> &acc_out, int &ninter_out, double &pot_out)
{
    struct particle_data *P_dev = ctx.P_dev; const int target = in.target;
#ifdef STELLAR_DILATION_LOCAL_FRAME
    grav_publish_stellar_frame(target, P_dev, in.tgt.h, core, pair);
#endif
#ifdef RT_USE_GRAVTREE
    struct gas_cell_data *CellP_dev = ctx.CellP_dev;
    GRAV_NVCXX_GATE int valid_gas_particle_for_rt = in.valid_gas_particle_for_rt;   /* nvc++ miscompiles raw boolean gates in device code */
#endif
#ifdef RT_USE_TREECOL_FOR_NH
    {int k; for(k=0; k<RT_USE_TREECOL_FOR_NH; k++) {P_dev[target].ColumnDensityBins[k] = optional.treecol_angular_bins[k];}}
#endif
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
    if(in.open.ptype == 0) {for(int kp = 0; kp < TREECOL_PIXELS_N; kp++) {ctx.CellP_dev[target].TreeColDustColumn[kp] = (float) optional.treecol_pixel_column[kp];}}
#endif
#ifdef SINK_SEED_FROM_LOCALGAS_TOTALMENCCRITERIA
    P_dev[target].MencInRcrit = optional.m_enc_in_rcrit;
#endif
#ifdef RT_USE_GRAVTREE
#ifdef RT_OTVET
    if(valid_gas_particle_for_rt) {
        int k; for(k=0; k<N_RT_FREQ_BINS; k++) {CellP_dev[target].ET[k] = optional.RT_ET[k];}
    } else if(in.open.ptype == 0) {
        int k; for(k=0; k<N_RT_FREQ_BINS; k++) {CellP_dev[target].ET[k] = {};}
    }
#endif
#ifdef GALSF_FB_FIRE_RT_LONGRANGE
    if(valid_gas_particle_for_rt) {
        CellP_dev[target].Rad_Flux_UV  = optional.incident_flux_uv;
        CellP_dev[target].Rad_Flux_EUV = optional.incident_flux_euv;
    }
#endif
#ifdef CHIMES_STELLAR_FLUXES
    if(valid_gas_particle_for_rt) {
        int kc; for(kc=0; kc<CHIMES_LOCAL_UV_NBINS; kc++) {
            CellP_dev[target].Chimes_G0[kc]          = optional.chimes_flux_G0[kc];
            CellP_dev[target].Chimes_fluxPhotIon[kc] = optional.chimes_flux_ion[kc];
        }
    }
#endif
#if defined(RT_USE_GRAVTREE_SAVE_RAD_ENERGY)
    if(valid_gas_particle_for_rt) {
        int kf; for(kf=0; kf<N_RT_FREQ_BINS; kf++) {CellP_dev[target].Rad_E_gamma[kf] = optional.Rad_E_gamma[kf];}
    }
#endif
#ifdef SINK_COMPTON_HEATING
    if(valid_gas_particle_for_rt) {
        CellP_dev[target].Rad_Flux_AGN = optional.incident_flux_agn;
    }
#endif
#if defined(RT_USE_GRAVTREE_SAVE_RAD_FLUX)
    if(valid_gas_particle_for_rt) {
        int kf; for(kf=0; kf<N_RT_FREQ_BINS; kf++) {CellP_dev[target].Rad_Flux[kf] = optional.Rad_Flux[kf];}
    }
#endif
#endif /* RT_USE_GRAVTREE */
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    if(in.open.ptype == 0) {ctx.CellP_dev[target].SubGrid_CosmicRayEnergyDensity = optional.SubGrid_CosmicRayEnergyDensity;}
#endif
#ifdef SINK_CALC_DISTANCES
    P_dev[target].Min_Distance_to_Sink = sqrt(optional.sink_prox.Min_Distance_to_Sink2);
    P_dev[target].Min_xyz_to_Sink = optional.sink_prox.Min_xyz_to_Sink;
#ifdef SINGLE_STAR_FIND_BINARIES
    P_dev[target].is_in_a_binary = 0;
    P_dev[target].Min_Sink_OrbitalTime = optional.sink_prox.Min_Sink_OrbitalTime;
    if(optional.sink_prox.Min_Sink_OrbitalTime < MAX_REAL_NUMBER) {
        P_dev[target].is_in_a_binary = 1;
        P_dev[target].comp_Mass = optional.sink_prox.comp_Mass;
        P_dev[target].comp_dx = optional.sink_prox.comp_dx;
        P_dev[target].comp_dv = optional.sink_prox.comp_dv;
    }
#endif
#ifdef SINGLE_STAR_TIMESTEPPING
    P_dev[target].Min_Sink_Approach_Time = sqrt(optional.sink_prox.Min_Sink_Approach_Time);
    P_dev[target].Min_Sink_Freefall_time = sqrt(sqrt(optional.sink_prox.Min_Sink_Freefall_time) / All.G);
#ifdef SINGLE_STAR_FB_TIMESTEPLIMIT
    P_dev[target].Min_Sink_FeedbackTime = sqrt(optional.sink_prox.Min_Sink_FeedbackTime);
#endif
#endif
#endif /* SINK_CALC_DISTANCES */
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
    P_dev[target].tidal_tensorps = pair.tidal_tensorps;
#endif
#ifdef COMPUTE_JERK_IN_GRAVTREE
    P_dev[target].GravJerk = pair.jerk;
#endif
#ifdef COUNT_MASS_IN_GRAVTREE
    P_dev[target].TreeMass = optional.tree_mass;
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    P_dev[target].tidal_zeta = (MyFloat) pair.tidal_zeta;
#endif
#ifdef SPECIAL_POINT_MOTION
    P_dev[target].vel_of_nearest_special = Vec3<MyFloat>{(MyFloat)optional.sink_prox.vel_of_nearest_special[0],
                                                         (MyFloat)optional.sink_prox.vel_of_nearest_special[1],
                                                         (MyFloat)optional.sink_prox.vel_of_nearest_special[2]};
    P_dev[target].acc_of_nearest_special = Vec3<MyFloat>{(MyFloat)optional.sink_prox.acc_of_nearest_special[0],
                                                         (MyFloat)optional.sink_prox.acc_of_nearest_special[1],
                                                         (MyFloat)optional.sink_prox.acc_of_nearest_special[2]};
#ifdef SPECIAL_POINT_WEIGHTED_MOTION
    P_dev[target].weight_sum_for_special_point_smoothing = (MyFloat) optional.sink_prox.weight_sum_for_special_point_smoothing;
#endif
#endif
    acc_out = core.acc;
    ninter_out = core.ninter;
    pot_out = core.pot;
}

/* -------------------------------------------------------------------------
 * gpu_gravtree_walk_one -- the walk for a single target: the units above composed
 * with each accepted element evaluated at encounter.
 *
 * The target's inputs, core sums and payload sums are the walk's own; its pair-optional sums (tidal
 * tensor, jerk, tidal-zeta) live wherever the caller keeps them -- a local in the range launch, the
 * lane's slot of team scratch in the team launch.
 *
 * Returns 1 on success (outputs written), 0 on failure (pseudo-particle hit; host runs the CPU walk
 * for this target), or -1 when max_steps > 0 and the walk exceeded its per-target step cap (nothing
 * written to P_dev/CellP_dev; caller hands the target off to a cooperative team). Every source is
 * read at the walk time without being drifted (the leaf and node loads above). Mirrors force_treeevaluate().
 * ---------------------------------------------------------------------- */
/* Shared DFS traversal loop (single source of truth for both native owner walks and
 * S3 same-node leased walks). Returns 1 on completion, 0 on pseudo/gap, -1 on max_steps. */
static KOKKOS_INLINE_FUNCTION int
gpu_gravtree_walk_loop(const gpu_grav_walk_ctx_t &ctx, const gpu_grav_member_inputs_t &in,
                       grav_pair_core_acc_t &core, grav_pair_optional_acc_t &pair,
                       gpu_grav_member_optional_sums_t &optional, int max_steps,
                       int shortfall_target_id = -1)
{
    const struct gpu_gravity_tree_soa_t *tree_soa = &ctx.tree_soa;
    const int treeBase = ctx.treeBase, treeParticleSlots = ctx.treeParticleSlots;
    const int pseudo_start = treeBase + ctx.maxNodes + ctx.maxForeignNodes;   /* foreign-node range below the pseudos */

    int no = treeBase;   /* root */
    int steps = 0;
    while(no >= 0)
    {
        if(max_steps > 0 && ++steps > max_steps) {return -1;}
        if(no >= treeParticleSlots && no < treeBase) {return 0;} /* gap: malformed tree -- defer; the CPU walk's guard stops loudly */
        if(no < treeParticleSlots) {
            if(gpu_grav_leaf_member_accepts(ctx, no, in.open)) {
                grav_pair_src_t src;
                gpu_grav_src_payload_t pl;
                gpu_grav_load_leaf(ctx, no, in, optional, src, pl);
                gpu_grav_evaluate_pair(ctx, in, core, pair, optional, src, pl, no);
            }
            no = tree_soa->nextnode_aux[no];
            continue;
        }
        if(no >= pseudo_start) {return 0;} /* pseudo-particle: host replays this target */

        gpu_grav_node_prelude_t nd;
        const gpu_grav_node_step_t step = gpu_grav_node_prelude(ctx, no, nd);
        if(step == GPU_GRAV_NODE_SKIP_TO_SIBLING) {no = nd.sibling; continue;}
        if(step == GPU_GRAV_NODE_DESCEND) {no = nd.nextnode; continue;}
        Vec3<MyFloat> s_node; MyFloat mass_node; Vec3<double> dr; double r2;
        if(!gpu_grav_node_member_geometry(ctx, nd, in.open, s_node, mass_node, dr, r2)) {no = nd.sibling; continue;}
        int note;
        const gravtree_open_t pred = gpu_grav_node_member_decide(ctx, nd, in.open, mass_node, r2, note);
        if(note != GPU_GRAV_NOTE_NONE) {
            if(note == GPU_GRAV_NOTE_TRUNCATED) {
                gpu_grav_record_shortfall_node(no);
                if(shortfall_target_id >= 0) {gpu_grav_record_shortfall_target(shortfall_target_id);}
            }
            gpu_grav_note_commit(1, (note == GPU_GRAV_NOTE_UNSHIPPABLE) ? 1 : 0);
        }
        if(pred == GRAV_SKIP_NODE) {no = nd.sibling; continue;}
        if(pred == GRAV_OPEN_NODE) {no = nd.nextnode; continue;}
        grav_pair_src_t src;
        gpu_grav_src_payload_t pl;
        gpu_grav_load_node(ctx, nd, in, optional, src, pl, s_node, mass_node, dr, r2);
        gpu_grav_evaluate_pair(ctx, in, core, pair, optional, src, pl, -1);
        no = nd.sibling;
    }
    return 1;
}

static KOKKOS_INLINE_FUNCTION int
gpu_gravtree_walk_one(const gpu_grav_walk_ctx_t &ctx, int target, grav_pair_optional_acc_t &pair,
                      Vec3<double> &acc_out, int &ninter_out, double &pot_out, int max_steps = 0)
{
    gpu_grav_member_inputs_t in;
    grav_pair_core_acc_t core;
    gpu_grav_member_optional_sums_t optional;
    grav_pair_core_acc_init(core);
    grav_pair_optional_acc_init(pair);
    gpu_grav_member_optional_sums_init(optional);
    if(!gpu_grav_member_inputs_init(ctx, target, in)) {acc_out = Vec3<double>{0,0,0}; ninter_out = 0; pot_out = 0.0; return 1;}
    const int rc = gpu_gravtree_walk_loop(ctx, in, core, pair, optional, max_steps, target);
    if(rc != 1) {return rc;}
    gpu_grav_member_finish(ctx, in, core, pair, optional, acc_out, ninter_out, pot_out);
    return 1;
}


/* EVERY device walk kernel is launched with its largest workgroup declared to the compiler
 * (Kokkos::LaunchBounds<lanes, 1>).  Undeclared, the backend compiles each kernel for 1024-thread
 * workgroups, which on AMD caps a thread at 128 VGPRs; the walks' live state (target inputs, the sums,
 * the node being decided) is larger than that, so they spilled to scratch memory on every interaction
 * (gfx90a, 16N CAAR build: the flat team walk spilled 133 VGPRs, 268 B/lane).  Declared, a thread may
 * use the whole register file at one wave per SIMD, and the allocator keeps that state in registers.
 * The packet walks' residency is set mostly by their team scratch, not their registers, so for them
 * this costs little or nothing; the flat walks trade occupancy for the spills.  MinBlocks = 1 adds no constraint (on HIP it is
 * the minimum waves per SIMD: 2 or more caps the registers again, and on gfx90a under the FIRE-3 physics
 * 2 measured strictly worse -- the same one wave per SIMD, with spills).  What the kernels compute is
 * unchanged. */
#define GRAV_WALK_LAUNCH_LANES 64
#define GRAV_WALK_MIN_BLOCKS 1
template <int MaxLanes> using GravWalkTeamPolicy = Kokkos::TeamPolicy<Kokkos::LaunchBounds<MaxLanes, GRAV_WALK_MIN_BLOCKS> >;
using GravWalkRangePolicy = Kokkos::RangePolicy<Kokkos::Schedule<Kokkos::Dynamic>, Kokkos::LaunchBounds<GRAV_WALK_LAUNCH_LANES, GRAV_WALK_MIN_BLOCKS> >;

/* The largest team this backend allows a walk functor under its bound, asking for scratch_bytes of
 * level-0 scratch per team (the probe carries the same bound and request as the launch, since both
 * are part of what the backend reports as launchable); 0 when nothing fits (Kokkos 5 on HIP throws). */
/* Cached per (MaxLanes, F, scratch_bytes); called only from the single host dispatch thread. */
template <int MaxLanes, class F>
static int gpu_grav_walk_team_size_max(const F &f, size_t scratch_bytes)
{
    static size_t cached_bytes = (size_t) -1;
    static int cached_val = -1;
    if(cached_val >= 0 && cached_bytes == scratch_bytes) {return cached_val;}
    GravWalkTeamPolicy<MaxLanes> probe(1, 1, 1);
    probe.set_scratch_size(0, Kokkos::PerTeam(scratch_bytes));
    try {
        const int hw = probe.team_size_max(f, Kokkos::ParallelForTag());
        const int res = (hw < MaxLanes) ? hw : MaxLanes;
        cached_bytes = scratch_bytes;
        cached_val = res;
        return res;
    }
    catch(const std::runtime_error &) {return 0;}
}

template <int MaxLanes, class F>
static int gpu_grav_walk_team_launch(const char *tag, int league, int team, size_t scratch_bytes, const F &f,
                                     size_t continuation_bytes = 0, bool fence_after = true)
{
    GravWalkTeamPolicy<MaxLanes> policy(league, team, 1);
    policy.set_scratch_size(0, Kokkos::PerTeam(scratch_bytes));
    if(continuation_bytes) {
        policy.set_scratch_size(1, Kokkos::PerTeam(continuation_bytes));
    }
    try {
        Kokkos::parallel_for(tag, policy, f);
    } catch(const std::exception &) {
        return 1;
    }
    if(fence_after) {
        Kokkos::fence();
        gizmo_gpu_check_last_error(tag, league, -1);
    }
    return 0;
}

#ifdef GRAV_PAIR_HAS_OPTIONAL_ACC
static_assert(!std::is_empty<grav_pair_optional_acc_t>::value, "GRAV_PAIR_HAS_OPTIONAL_ACC must match grav_pair_optional_acc_t");
/* The single-target walk launched as teams: one target per lane, each lane walking the tree on its
 * own exactly as above, with its pair-optional sums (tidal tensor, jerk, tidal-zeta) in its own slot
 * of team scratch rather than in thread-private memory, which on a device spills to scratch once the
 * walk's registers are full.  Only that group goes to the slot: it is the one every pair evaluation
 * updates, and the slots of a team must stay small enough not to cap how many teams are resident.
 * No lane reads another lane's slot, so there is no barrier, fold or atomic; lanes past the last
 * target in the final team simply return. */
#define GRAV_FLAT_TEAM_SIZE GRAV_WALK_LAUNCH_LANES
struct GravFlatTeamWalk {
    gpu_grav_walk_ctx_t ctx;
    const int *d_idx, *d_pos; int num_active; int filter_status; int max_steps;
    Vec3<double> *d_acc; int *d_ninter; double *d_pot; int *d_failed; int *d_strag_count;
    KOKKOS_INLINE_FUNCTION void operator()(const Kokkos::TeamPolicy<>::member_type &team) const
    {
        grav_pair_optional_acc_t *slots = (grav_pair_optional_acc_t *)
            team.team_scratch(0).get_shmem((size_t) team.team_size() * sizeof(grav_pair_optional_acc_t));
        const int k = team.league_rank() * team.team_size() + team.team_rank();
        if(k >= num_active) {return;}
        const int a = d_pos ? d_pos[k] : k;
        if(filter_status && d_failed[a] != filter_status) {return;}
        Vec3<double> acc; int ninter; double pot;
        const int ok = gpu_gravtree_walk_one(ctx, d_idx[a], slots[team.team_rank()], acc, ninter, pot, max_steps);
        if(ok == 1) {
            d_acc[a] = acc; d_ninter[a] = ninter; d_pot[a] = pot; d_failed[a] = 0;
        } else if(ok < 0) {
            d_failed[a] = 2;   /* straggler: exceeded step cap; hand off to cooperative teams */
            if(d_strag_count) {Kokkos::atomic_inc(d_strag_count);}
        } else {
            d_failed[a] = 1;   /* met a pseudo-particle */
        }
    }
};

/* Launch the team form. Returns the team size it ran with, or 0 when this backend cannot hold the
 * team's slots, in which case nothing ran and the caller takes the range launch instead; team_max_out
 * is the largest team the backend allows with those slots either way. */
static int gpu_gravtree_walk_flat_teams(const gpu_grav_walk_ctx_t &ctx, const int *d_idx, const int *d_pos,
                                        int num_active, int filter_status, int max_steps, Vec3<double> *d_acc, int *d_ninter, double *d_pot, int *d_failed,
                                        int *d_strag_count, int &team_max_out)
{
    GravFlatTeamWalk f;
    f.ctx = ctx; f.d_idx = d_idx; f.d_pos = d_pos; f.num_active = num_active; f.filter_status = filter_status; f.max_steps = max_steps;
    f.d_acc = d_acc; f.d_ninter = d_ninter; f.d_pot = d_pot; f.d_failed = d_failed; f.d_strag_count = d_strag_count;
    const int team = GRAV_FLAT_TEAM_SIZE;
    const size_t slot_bytes = (size_t) team * sizeof(grav_pair_optional_acc_t);
    team_max_out = gpu_grav_walk_team_size_max<GRAV_FLAT_TEAM_SIZE>(f, slot_bytes);
    if(team_max_out < team) {return 0;}
    const int league = (num_active + team - 1) / team;
    if(league <= 0) {return team;}
    gpu_grav_walk_team_launch<GRAV_FLAT_TEAM_SIZE>("gravtree_walk_primary_teams", league, team, slot_bytes, f);
    return team;
}
#else
static_assert(std::is_empty<grav_pair_optional_acc_t>::value, "GRAV_PAIR_HAS_OPTIONAL_ACC must match grav_pair_optional_acc_t");
/* The same sums without the pair member: the two must be the same size.  Not the sum of the members'
 * sizes, which an empty optional group (itself one byte, padded) never satisfies. */
struct gpu_grav_member_sums_without_pair_t {grav_pair_core_acc_t core; gpu_grav_member_optional_sums_t optional;};
static_assert(sizeof(gpu_grav_member_sums_t) == sizeof(gpu_grav_member_sums_without_pair_t),
              "an empty pair-optional group must take no space in the member sums (the packet engine sizes its scratch from them)");
#endif


/* -------------------------------------------------------------------------
 * The packet engine: one team of threads walks the tree once for a packet of
 * up to q_dev adjacent targets and evaluates every member's forces.
 *
 * Member m is thread m (m < q_eff). It publishes its opening inputs to team
 * scratch, where the walker reads them. Its full inputs and its sums are held in
 * registers exactly as the single-target walk does, or, under a policy with
 * sums_in_scratch, in team scratch: the inputs published once and read in place by
 * every lane evaluating the member, the sums in each lane's own slot, with the core
 * taken into registers only for one evaluation pass. The traversal is shared: the walker
 * carries one work item -- the next index, the first index NOT in the item, and
 * the members still taking part -- and at every node each member in the item
 * applies its own opening decision. Members that accept or skip a node the packet
 * then descends are absent from that subtree; they re-join through the
 * continuation (sibling, exit, mask) the walker stores when it descends, on its
 * bounded local stack or, when that is full, on the team frontier. Accepted
 * elements go to a bounded record chunk with the mask of the members that
 * accepted them; whenever it fills, and once more when the traversal ends, every
 * member evaluates its own records in append order through the same load and
 * evaluate units as the single-target walk. With one walker the traversal is that
 * walk's depth-first order, so each member's records are the sequence its own
 * walk would have accumulated, in the same order.
 *
 * A packet that meets a pseudo-particle, or a malformed index, or that has no room
 * left for a continuation, fails as a whole: nothing is written for any member. Its
 * members are then walked one at a time by the single-target device walk, which
 * leaves to the host loop exactly the targets that meet the pseudo-particle
 * themselves, as the flat route does. The packet's import notes are held in
 * scratch and counted only when it succeeds.
 *
 * Everything a team holds is in its level-0 scratch, sized for the launch shape
 * in one place (gpu_grav_packet_scratch_plan) so the legality check sees the whole
 * request; nothing here is sized by the configured packet size or by the tree.
 * ---------------------------------------------------------------------- */

#define GRAV_PACKET_Q_DEV_MAX 256               /* members per packet on the device; a larger configured packet size is walked as several packets */
/* Production cooperative row. Both the kernel and the launcher use these dimensions. */
static constexpr int GRAV_COOP_TEAM = 64;
static constexpr int GRAV_COOP_FRONTIER_PER_LANE = 4;
#if defined(KOKKOS_ENABLE_CUDA)
static constexpr int GRAV_COOP_CUDA_FRONTIER_PER_LANE = 8;
#endif
static constexpr int GRAV_COOP_CHUNK = 128;
static constexpr int GRAV_COOP_STEPS = 32;

#define GRAV_PACKET_LOCAL_STACK 16              /* continuations a walker keeps itself; the oldest moves to the frontier when full */

struct gpu_grav_packet_scratch_plan_t {
    size_t open_inputs, member_inputs, lane_sums, frontier, frontier_masks, records, record_masks, local, local_masks, walker_masks, counters, bytes, continuation_bytes, shortfalls;
};

/* The scratch a team needs for one launch shape: q_dev members, team_size threads,
 * a frontier of frontier_cap items, a chunk of chunk_cap records and a per-walker
 * continuation stack local_stack deep.
 *
 * The frontier is the caller's: only several walkers share continuations, so a single-walker
 * team asks for none.  Zero leaves the region empty rather than merely unused -- the scratch
 * request is what team_size_max is asked about, so an unused region is a real cost in
 * occupancy, not just in bytes. */
template <class MaskWord>
static constexpr gpu_grav_packet_scratch_plan_t
gpu_grav_packet_scratch_plan(int q_dev, int mask_words, int team_size, int frontier_cap, int chunk_cap, int local_stack, bool shares_member_state, bool sums_in_scratch, bool compact, int pending_shortfalls = 0)
{
    static_assert(alignof(gpu_grav_member_sums_t) <= 16,
                  "overlaying the post-walk fold buffer at scratch offset 0 requires <= 16-byte alignment");
    gpu_grav_packet_scratch_plan_t p{};
    DevicePacketScratchLayout layout;
    p.open_inputs    = layout.take(compact ? 0 : (size_t) q_dev * sizeof(gpu_grav_open_inputs_t), alignof(gpu_grav_open_inputs_t));
    /* a flavour whose whole team evaluates, or that keeps its sums in scratch, publishes each member's
       full inputs, which every lane working on that member reads.  When sums live in scratch throughout
       the walk (sums_in_scratch), lane_sums needs its own non-overlapping region; when sums stay in
       registers and team scratch is only needed for the final post-walk fold (!sums_in_scratch &&
       shares_member_state), the fold overlays the dead walk scratch at offset 0 using <= team_size/2
       slots, roughly halving dynamic shared memory and raising SM occupancy. */
    p.member_inputs  = layout.take(shares_member_state ? (size_t) q_dev * sizeof(gpu_grav_member_inputs_t) : 0, alignof(gpu_grav_member_inputs_t));
    p.lane_sums      = sums_in_scratch ? layout.take((size_t) team_size * sizeof(gpu_grav_member_sums_t), alignof(gpu_grav_member_sums_t)) : 0;
    p.frontier       = layout.take((size_t) frontier_cap * sizeof(device_packet_item_t), alignof(device_packet_item_t));
    DevicePacketScratchLayout continuations;
    auto &local_layout = compact ? continuations : layout;
    p.frontier_masks = local_layout.take((size_t) frontier_cap * mask_words * sizeof(MaskWord), alignof(MaskWord));
    /* The evaluator derives the leaf tag and node kind from the index. */
    p.records        = layout.take((size_t) chunk_cap * sizeof(int), alignof(int));
    p.record_masks   = layout.take((size_t) chunk_cap * mask_words * sizeof(MaskWord), alignof(MaskWord));
    p.local          = local_layout.take((size_t) team_size * local_stack * sizeof(device_packet_item_t), alignof(device_packet_item_t));
    p.local_masks    = local_layout.take((size_t) team_size * local_stack * mask_words * sizeof(MaskWord), alignof(MaskWord));
    p.walker_masks   = layout.take((size_t) team_size * 3 * mask_words * sizeof(MaskWord), alignof(MaskWord));   /* a walker's item mask + its two scratch masks */
    p.counters       = layout.take(DEVICE_PACKET_COUNTER_SLOTS * sizeof(int), alignof(long long));
    p.shortfalls = continuations.take((size_t) team_size * pending_shortfalls * sizeof(int), alignof(int));
    p.continuation_bytes = continuations.bytes;
    const size_t fold_bytes = (!sums_in_scratch && shares_member_state)
                                  ? ((size_t) (team_size / 2) * sizeof(gpu_grav_member_sums_t))
                                  : 0;
    p.bytes = (layout.bytes > fold_bytes) ? layout.bytes : fold_bytes;
    return p;
}

/* Why a packet gave itself up.  These are NOT interchangeable, which is the whole reason they
 * are counted apart: meeting a pseudo-particle is the design working (the host owns those
 * targets), while running out of room for a continuation is the engine hitting its own budget on
 * a divergent traversal -- correctness is safe either way, but the second is a PERFORMANCE CLIFF
 * in exactly the deep clustered subtrees this engine exists to speed up, and a single total would
 * bury it under the ordinary pseudo replays. A malformed index is a broken tree. */
enum {
    GRAV_PACKET_FAIL_NONE = 0,
    GRAV_PACKET_FAIL_MALFORMED_INDEX,    /* an index in the gap between particle slots and the node base */
    GRAV_PACKET_FAIL_PSEUDO,             /* a pseudo-particle: the host walks every member */
    GRAV_PACKET_FAIL_NO_CONTINUATION,    /* local stack and frontier both full */
    GRAV_PACKET_FAIL_RECORD_UNUSABLE,    /* a record the flush could not reproduce */
    GRAV_PACKET_FAIL_NO_PROGRESS,        /* a round in which no walker advanced and none was waiting on the chunk */
    GRAV_PACKET_FAIL_REASONS
};

/* The gravity walk's own team counters, after the traversal's (mesh/device_packet_walk.h). */
enum {
    GRAV_PACKET_CTR_NOTE_INCOMPLETE = DEVICE_PACKET_CTR_CLIENT_BASE,   /* import-completeness notes, held until success */
    GRAV_PACKET_CTR_NOTE_UNSHIPPABLE,
    GRAV_PACKET_CTR_COUNT
};
static_assert(GRAV_PACKET_CTR_COUNT <= DEVICE_PACKET_COUNTER_SLOTS,
              "the gravity walk's counters must fit the team's counter block");

/* What a walker does when it reaches a node or a leaf: the per-node decision, and what
 * becomes of the elements that decision accepts.
 *
 * The traversal itself -- the (no, exit, mask) work item, the local LIFO and the frontier, the
 * give-up accounting -- is the same whatever is being decided, so it lives in
 * mesh/device_packet_walk.h, written for any tree walk to use, and the flavour is a template
 * parameter of the engine below.  One engine with a flavour parameter rather than one walk per
 * flavour is what stops a second device traversal growing up beside this one with its own copy of
 * the periodic-wrap convention and its own rule for which index classes a walk may follow
 * (mesh/device_tree_walk.h states the same invariant for the neighbour walk).
 *
 * A flavour returns YIELD to stop the walker for this round with its item intact; the engine
 * resumes at the same node afterwards, which is why a decision must be reproducible rather than
 * consumed.  CONTINUE means the walker advances as the traversal says.
 */
enum gpu_grav_packet_step_t {
    GRAV_PACKET_STEP_CONTINUE = 0,
    GRAV_PACKET_STEP_YIELD          /* chunk full, or the packet gave up; the engine returns */
};

/* The masked flavour: every member judges every node for
 * itself, and the elements it accepts are reserved in the record chunk for the member-major
 * flush.  Bitwise per member against the single-target walk at n_walkers = 1. */
struct GravPacketMaskedPolicy {
    /* One thread per member evaluates that member's records; see GravPacketMaskedTeamPolicy for the
       flavour that spreads them over a team wider than the packet. */
    static constexpr bool team_evaluates   = false;
    /* Where a member's inputs and a lane's sums live: in team scratch when the pair group carries the
       tidal tensor and the jerk, whose per-member state otherwise spills from registers to slower
       thread-private memory; in registers otherwise, which measured faster for the smaller state.
       Compile-time, for the layout reason given at GravPacketMaskedTeamPolicy. */
    static constexpr bool sums_in_scratch  = grav_pair_carries_tidal_tensor_and_jerk;
    /* Compile-time so the walker's ring index stays a mask rather than a division. */
    static constexpr int  local_stack      = GRAV_PACKET_LOCAL_STACK;
    /* Members share one traversal and then evaluate its records in parallel, so the packet is
       what makes that sharing worth having: the configured size. */
    static constexpr int  packet_size      = TREE_QUERY_PACKET_SIZE;

    /* Which members take this particle leaf, and the record that the flush evaluates. */
    template <class Engine, class Open, class MaskWord>
    KOKKOS_INLINE_FUNCTION gpu_grav_packet_step_t
    visit_leaf(const Engine &e, int no, const Open *open,
               const MaskWord *mask, MaskWord *accept_mask,
               int *ctr, int *records, MaskWord *rmasks) const
    {
        const int W = e.device_traversal().mask_words;
        device_packet_mask_clear(accept_mask, W);
        for(int m = 0; m < e.device_packet_width(); m++) {
            if(!device_packet_mask_test(mask, m)) {continue;}
            if(gpu_grav_leaf_member_accepts(e.ctx, no, e.open_at(open, m))) {device_packet_mask_set(accept_mask, m);}
        }
        if(!device_packet_mask_any(accept_mask, W)) {return GRAV_PACKET_STEP_CONTINUE;}
        const int r = e.device_traversal().record_reserve(ctr);
        if(r < 0) {return GRAV_PACKET_STEP_YIELD;}   /* chunk full: the flush follows; resume here */
        records[r] = no;
        device_packet_mask_copy(rmasks + (size_t) r * W, accept_mask, W);
        return GRAV_PACKET_STEP_CONTINUE;
    }

    /* Which members accept this node's multipole and which must descend into it, and the record
     * for the accepting ones.  `open_mask` is the engine's: it decides the continuation from it. */
    template <class Engine, class Open, class MaskWord>
    KOKKOS_INLINE_FUNCTION gpu_grav_packet_step_t
    visit_node(const Engine &e, int first, int no, const gpu_grav_node_prelude_t &nd, const Open *open,
               const MaskWord *mask, MaskWord *accept_mask,
               MaskWord *open_mask, int *ctr, int *records,
               MaskWord *rmasks, int &n_note, int &n_unship, int &has_trunc) const
    {
        const int W = e.device_traversal().mask_words;
        device_packet_mask_clear(accept_mask, W); device_packet_mask_clear(open_mask, W);
        n_note = 0; n_unship = 0; has_trunc = 0;
        for(int m = 0; m < e.device_packet_width(); m++) {
            if(!device_packet_mask_test(mask, m)) {continue;}
            Vec3<MyFloat> s_node; MyFloat mass_node; Vec3<double> dr; double r2;
            if(!gpu_grav_node_member_geometry(e.ctx, nd, e.open_at(open, m), s_node, mass_node, dr, r2)) {continue;}   /* a star member is done with a pure-star node */
            int note;
            const gravtree_open_t pred = gpu_grav_node_member_decide(e.ctx, nd, e.open_at(open, m), mass_node, r2, note);
            if(note != GPU_GRAV_NOTE_NONE) {
                n_note++;
                if(note == GPU_GRAV_NOTE_TRUNCATED) {
                    has_trunc = 1;
                    if constexpr (!Engine::is_s3) {
                        gpu_grav_record_shortfall_target(e.d_idx[first + m]);
                    }
                }
                if(note == GPU_GRAV_NOTE_UNSHIPPABLE) {n_unship++;}
            }
            if(pred == GRAV_SKIP_NODE) {continue;}
            if(pred == GRAV_OPEN_NODE) {device_packet_mask_set(open_mask, m); continue;}
            device_packet_mask_set(accept_mask, m);
        }
        if(device_packet_mask_any(accept_mask, W)) {
            const int r = e.device_traversal().record_reserve(ctr);
            if(r < 0) {return GRAV_PACKET_STEP_YIELD;}   /* chunk full: resume at this node after the flush (its decisions are re-made identically) */
            records[r] = no;
            device_packet_mask_copy(rmasks + (size_t) r * W, accept_mask, W);
        }
        return GRAV_PACKET_STEP_CONTINUE;
    }
};

/* The same decisions and records, for a team WIDER than its packet (the cooperative schedule):
 * once the chunk is full every thread evaluates, the team divided into one group of lanes per
 * member, each lane holding a partial sum that is folded into the member's first lane when the
 * packet commits.
 *
 * It is a separate flavour, not a runtime switch, so that each schedule is compiled for the work it
 * actually does: a team of one thread per member never folds (with its sums in scratch it still
 * publishes its inputs and keeps a slot per thread), and the fold's code changes how the compiler lays
 * out the member state for the WHOLE kernel (one kernel serving both schedules ran a quarter slower per call
 * at large N under the FIRE physics). */
struct GravPacketMaskedTeamPolicy : GravPacketMaskedPolicy {
    static constexpr bool team_evaluates = true;
    /* Only a full frontier sends a continuation to this lane's four-entry ring. */
    static constexpr int  local_stack    = 4;
};

/* Single-target cooperative team policy (packet_size = 1): used when flat stragglers are sparse
 * enough that every straggler gets its own full cooperative team without union-bloat across
 * spatially distant compacted stragglers. */
struct GravPacketSingleTeamPolicy : GravPacketMaskedTeamPolicy {
    static constexpr int packet_size = 1;
};

#ifdef GIZMO_GRAV_S3_LEASE_ENABLED
struct GravS3TargetIn {
    gpu_grav_member_inputs_t in;
    int orig_slot;
    int alive;
};

struct GravS3ResultOut {
    grav_pair_core_acc_t core;
    grav_pair_optional_acc_t pair;
    gpu_grav_member_optional_sums_t optional;
    int status; /* 0=ok, 1=pseudo/gap/packet_fail, 2=straggler */
};
static_assert(std::is_trivially_copyable<GravS3TargetIn>::value, "GravS3TargetIn must be trivially copyable");
static_assert(std::is_trivially_copyable<GravS3ResultOut>::value, "GravS3ResultOut must be trivially copyable");
#endif

template <class Policy, bool IsS3 = false>
struct GpuGravPacketWalk {
    using TeamMember = Kokkos::TeamPolicy<>::member_type;
    static constexpr bool is_s3 = IsS3;
    /* Member inputs published to team scratch: needed by a team whose lanes share a member's
       evaluation, and by a policy that keeps its sums out of registers (which also allocates one
       slot of sums per thread; register-sums team policies instead overlay <= team_size/2 post-walk
       fold slots at scratch offset 0). */
    static constexpr bool shares_member_state = Policy::team_evaluates || Policy::sums_in_scratch;
    /* The launch bound: the widest team this flavour is launched with -- a cooperative row's team
       (g_grav_coop_rows), or one thread per member of a packet. */
    static constexpr int launch_lanes = Policy::team_evaluates ? GRAV_WALK_LAUNCH_LANES
                                      : ((Policy::packet_size < GRAV_PACKET_Q_DEV_MAX) ? Policy::packet_size : GRAV_PACKET_Q_DEV_MAX);
    /* Narrow GPU teams that hold lane sums in LDS compact their masks and use
     * level 1 for the frontier's masks, the full-frontier continuation ring and
     * rare LET shortfalls. The frontier indices, record chunk and force fold stay
     * in level 0. Leave room for Kokkos' team-reduction scratch prefix. */
#ifdef GIZMO_GPU_COMPILER
    static constexpr bool gpu_backend = true;
#else
    static constexpr bool gpu_backend = false;
#endif
    static constexpr bool compact = gpu_backend && Policy::team_evaluates
                                    && Policy::packet_size <= 8 && Policy::sums_in_scratch;
    using MaskWord = std::conditional_t<compact, unsigned char, device_packet_mask_word_t>;
    using Open = std::conditional_t<compact, gpu_grav_member_inputs_t, gpu_grav_open_inputs_t>;
    template <int FrontierPerLane>
    static constexpr auto compact_plan_for = gpu_grav_packet_scratch_plan<MaskWord>(
        Policy::packet_size, 1, GRAV_COOP_TEAM, GRAV_COOP_TEAM * FrontierPerLane,
        GRAV_COOP_CHUNK, Policy::local_stack, true, true, true, 0);
    static constexpr auto compact_plan = compact_plan_for<GRAV_COOP_FRONTIER_PER_LANE>;
#if defined(KOKKOS_ENABLE_CUDA)
    static constexpr auto compact_wide_plan = compact_plan_for<GRAV_COOP_CUDA_FRONTIER_PER_LANE>;
#endif


    KOKKOS_INLINE_FUNCTION static const gpu_grav_open_inputs_t &open_at(const Open *inputs, int member)
    {
        if constexpr (compact) {return inputs[member].open;}
        else {return inputs[member];}
    }

    gpu_grav_walk_ctx_t ctx;
    const int *d_idx;   /* candidates in ActiveParticleList order */
    int n_cand, q_dev;
    /* The shared traversal state: walkers, steps per round, frontier and chunk capacities, mask words.
     *
     * n_walkers = 1 is the single-walker traversal: the frontier publishes on the push and pops
     * from its top, which is depth-first order and bitwise against the single-target walk.
     * n_walkers = T is the cooperative traversal -- every thread walks, and an opened subtree is
     * offered to the others through the frontier.  Members are still threads 0..q_eff-1, so a wide
     * team with a narrow packet is a team where most threads only traverse, which is the shape a
     * step with few targets and a deep tree wants.  steps_per_round is a column of the launch table,
     * not a knob. */
    DevicePacketTraversal<Policy::local_stack, MaskWord> traversal;

    KOKKOS_INLINE_FUNCTION int device_packet_width() const
    {
        if constexpr (compact || Policy::packet_size == 1) {return Policy::packet_size;}
        return q_dev;
    }

    KOKKOS_INLINE_FUNCTION DevicePacketTraversal<Policy::local_stack, MaskWord> device_traversal() const
    {
        if constexpr (compact) {
#if defined(KOKKOS_ENABLE_CUDA)
            return {GRAV_COOP_TEAM, GRAV_COOP_STEPS, traversal.frontier_cap, GRAV_COOP_CHUNK, 1};
#else
            return {GRAV_COOP_TEAM, GRAV_COOP_STEPS, GRAV_COOP_TEAM * GRAV_COOP_FRONTIER_PER_LANE, GRAV_COOP_CHUNK, 1};
#endif
        }
        auto trav = traversal;
        if constexpr (launch_lanes <= DEVICE_PACKET_MASK_BITS) {trav.mask_words = 1;}
        return trav;
    }
    struct gpu_grav_packet_scratch_plan_t plan;
    Vec3<double> *d_acc; int *d_ninter; double *d_pot; int *d_failed;
    int *d_fail_by_reason;   /* [GRAV_PACKET_FAIL_REASONS] packets given up, by reason */
#ifdef GIZMO_GRAV_S3_LEASE_ENABLED
    const GravS3TargetIn *s3_targets = nullptr;
    GravS3ResultOut      *s3_results = nullptr;
#endif
    /* The flavour, by value; it carries no state, only the per-node decisions. */
    Policy policy;

    /* One member's evaluation of a recorded element: the leaf through the P_dev adapter,
     * a node re-derived from its index through the same prelude and geometry the walker
     * used (the same statements, so the same values), then the shared evaluation. */
    /* Returns 1 when the element was evaluated, 0 when the record cannot be reproduced.
     *
     * A record's accept mask is built only from members whose prelude reached the decision and
     * whose geometry resolved, so re-deriving here reaches the same two answers -- the node index
     * and the member's inputs are the same, and nothing between the decision and the flush moves
     * them. Both are still tested rather than assumed: the invariant lives seventy lines away in
     * the walker, and the cost of it being wrong is not a skipped contribution but an evaluation
     * on uninitialised geometry. Declining hands the whole packet to the replay chain that
     * already exists for every other reason a packet cannot be completed on the device. */
    KOKKOS_INLINE_FUNCTION int evaluate_record(int no, const gpu_grav_member_inputs_t &in, grav_pair_core_acc_t &core,
                                               grav_pair_optional_acc_t &pair, gpu_grav_member_optional_sums_t &optional_sums) const
    {
        grav_pair_src_t src;
        gpu_grav_src_payload_t pl;
        const int leaf = (no < ctx.treeParticleSlots) ? no : -1;
        if(leaf >= 0) {
            gpu_grav_load_leaf(ctx, no, in, optional_sums, src, pl);
        } else {
            gpu_grav_node_prelude_t nd;
            const gpu_grav_node_step_t step = gpu_grav_node_prelude(ctx, no, nd);
            if(step != GPU_GRAV_NODE_DECIDE) {return 0;}   /* an accepted node is one the prelude handed to the decision */
            Vec3<MyFloat> s_node; MyFloat mass_node; Vec3<double> dr; double r2;
            if(!gpu_grav_node_member_geometry(ctx, nd, in.open, s_node, mass_node, dr, r2)) {return 0;}   /* a member with the bit set is never a star seeing a pure-star node */
            gpu_grav_load_node(ctx, nd, in, optional_sums, src, pl, s_node, mass_node, dr, r2);
        }
        gpu_grav_evaluate_pair(ctx, in, core, pair, optional_sums, src, pl, leaf);
        return 1;
    }

    /* The walker: advance its item until its step budget runs out, the chunk is full, it runs out
     * of work, or the packet fails. All of its state persists across the round boundary and the
     * flush that follows: the item in the caller's variables, the continuations in scratch.
     *
     * Running out of work is not the end of the traversal -- another walker may be about to
     * publish -- so the walker simply comes back idle and the round boundary decides. */
    KOKKOS_INLINE_FUNCTION void walk(int first, int &no, int &exit, MaskWord *mask, int &item_live,
                                     MaskWord *accept_mask, MaskWord *open_mask,
                                     int &local_head, int &local_count,
                                     device_packet_item_t *local, MaskWord *lmasks,
                                     const Open *open,
                                     device_packet_item_t *frontier, MaskWord *fmasks,
                                     int *records, MaskWord *rmasks, int *ctr) const
    {
        const auto trav = device_traversal();
        const int W = trav.mask_words;
        const int treeBase = ctx.treeBase, treeParticleSlots = ctx.treeParticleSlots;
        const int pseudo_start = treeBase + ctx.maxNodes + ctx.maxForeignNodes;
        int budget = trav.steps_per_round, stepped = 0;

        while(1)
        {
            /* the item is complete: resume the newest continuation, else one the frontier has
               published, else come back idle and let the round boundary decide */
            if(!item_live || no == exit) {
                if(trav.next_item(no, exit, mask, item_live, local_head, local_count, local, lmasks, ctr, frontier, fmasks)) {continue;}
                break;
            }
            if(budget <= 0) {break;}   /* back to the round boundary, item intact */
            budget--; stepped++;
            if(no < 0) {item_live = 0; continue;}   /* the single-target walk's end-of-walk sentinel: nothing beyond it */
            if(no >= treeParticleSlots && no < treeBase) {trav.fail(ctr, GRAV_PACKET_FAIL_MALFORMED_INDEX); break;}   /* gap: malformed tree; the host walk stops loudly */
            if(no < treeParticleSlots) /* particle leaf: per member, the star-star pass */
            {
                if(policy.visit_leaf(*this, no, open, mask, accept_mask, ctr, records, rmasks) == GRAV_PACKET_STEP_YIELD) {break;}
                no = ctx.tree_soa.nextnode_aux[no];
                continue;
            }
            if(no >= pseudo_start) {trav.fail(ctr, GRAV_PACKET_FAIL_PSEUDO); break;}   /* pseudo-particle: the host walks every member */

            gpu_grav_node_prelude_t nd;
            const gpu_grav_node_step_t step = gpu_grav_node_prelude(ctx, no, nd);
            if(step == GPU_GRAV_NODE_SKIP_TO_SIBLING) {no = nd.sibling; continue;}
            if(step == GPU_GRAV_NODE_DESCEND) {no = nd.nextnode; continue;}

            /* the flavour judges the node and records what it accepts; the engine owns only
               what the resulting open mask means for the traversal */
            int n_note = 0, n_unship = 0, has_trunc = 0;
            if(policy.visit_node(*this, first, no, nd, open, mask, accept_mask, open_mask, ctr, records, rmasks,
                                 n_note, n_unship, has_trunc) == GRAV_PACKET_STEP_YIELD) {break;}
            if(n_note)   {trav.ctr_add(&ctr[GRAV_PACKET_CTR_NOTE_INCOMPLETE], n_note);}
            if(n_unship) {trav.ctr_add(&ctr[GRAV_PACKET_CTR_NOTE_UNSHIPPABLE], n_unship);}
            /* Shortfall node ids carry pure set semantics (idempotent deduplicated repair
             * targets across failed packets and replays); record directly into the global
             * hash table so >8 distinct shortfalls in one walker never force a false overflow. */
            if(has_trunc) {gpu_grav_record_shortfall_node(no);}
            if(!device_packet_mask_any(open_mask, W)) {no = nd.sibling; continue;}
            /* the packet descends for the openers; the others re-join at the node's sibling */
            if(!trav.descend(nd.nextnode, nd.sibling, no, exit, mask, open_mask, local_head, local_count, local, lmasks,
                             ctr, frontier, fmasks, GRAV_PACKET_FAIL_NO_CONTINUATION)) {break;}
        }
        if(stepped) {trav.ctr_add(&ctr[DEVICE_PACKET_CTR_STEPPED], stepped);}
    }

    KOKKOS_INLINE_FUNCTION void operator()(const TeamMember &team) const
    {
        const auto trav = device_traversal();
        const int W = trav.mask_words;
        const int width = device_packet_width();
        const int p = team.league_rank();
        const int first = p * width;
        const int q_eff = (n_cand - first < width) ? (n_cand - first) : width;
        const int t = team.team_rank();
#if defined(KOKKOS_ENABLE_CUDA)
        const auto plan = compact ?
            (trav.frontier_cap == GRAV_COOP_TEAM * GRAV_COOP_CUDA_FRONTIER_PER_LANE
                ? compact_wide_plan : compact_plan) : this->plan;
#else
        const auto plan = compact ? compact_plan : this->plan;
#endif
        char *scratch = (char *) team.team_scratch(0).get_shmem(plan.bytes);
        auto *member_inputs = (gpu_grav_member_inputs_t *) (scratch + plan.member_inputs);
        Open *open = (Open *) (scratch + (compact ? plan.member_inputs : plan.open_inputs));
        char *local_scratch = scratch;
        if constexpr (compact) {
            local_scratch = (char *) team.team_scratch(1).get_shmem(plan.continuation_bytes);
        }
        device_packet_item_t      *frontier = (device_packet_item_t *)      (scratch + plan.frontier);
        MaskWord *fmasks   = (MaskWord *) (local_scratch + plan.frontier_masks);
        int                       *records  = (int *)        (scratch + plan.records);
        MaskWord *rmasks   = (MaskWord *) (scratch + plan.record_masks);
        device_packet_item_t      *local    = (device_packet_item_t *)      (local_scratch + plan.local) + (size_t) t * Policy::local_stack;
        MaskWord *lmasks   = (MaskWord *) (local_scratch + plan.local_masks) + (size_t) t * Policy::local_stack * W;
        MaskWord *wmasks   = (MaskWord *) (scratch + plan.walker_masks) + (size_t) t * 3 * W;
        int                       *ctr      = (int *)                       (scratch + plan.counters);

        /* the member this thread owns, if any; every thread publishes an entry so the
           walker's loop over width members reads only initialised inputs */
        [[maybe_unused]] gpu_grav_member_inputs_t in;     /* used only when the sums are held in registers */
        [[maybe_unused]] gpu_grav_member_sums_t sums;     /* used only when the sums are held in registers */
        const int have_member = (t < q_eff);
        /* The lanes that EVALUATE a member are not the lanes that traverse.  In the flavour whose team
         * evaluates, every thread walks and, once the chunk is full, every thread also evaluates,
         * striping `q_eff` consecutive lanes across the same record (`member = t % q_eff`,
         * `sub_lane = t / q_eff`) so lanes evaluating the same record share cache lines and control
         * flow (with wavefront/warp broadcast when `q_eff <= warp_size`), while `sub_lane == 0` stays
         * on threads `0..q_eff-1` for commit.  Otherwise lanes == 1: one thread per member. */
        const int lanes    = (Policy::team_evaluates && q_eff > 0) ? (team.team_size() / q_eff) : 1;
        const int serves   = (q_eff > 0 && t < lanes * q_eff) ? 1 : 0;
        const int member   = serves ? (t % q_eff) : 0;   /* which member this thread evaluates for */
        const int sub_lane = serves ? (t / q_eff) : 0;   /* record-group index within each member */
        if(have_member) {
#ifdef GIZMO_GRAV_S3_LEASE_ENABLED
            if constexpr (IsS3) {
                const GravS3TargetIn &src_t = s3_targets[first + t];
                static_assert(shares_member_state, "leased cooperative walks publish member inputs");
                auto &dst = member_inputs[t];
                dst = src_t.in;
                if(!src_t.alive) {dst.open.alive = 0;}
#ifdef PMGRID
                dst.tgt.pm.shortrange_tab = ctx.pm.shortrange_tab;
#ifdef EVALPOTENTIAL
                dst.tgt.pm.shortrange_pot_tab = ctx.pm.shortrange_pot_tab;
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
                dst.tgt.pm.shortrange_tidal_tab = ctx.pm.shortrange_tidal_tab;
#endif
#endif
                if constexpr (!compact) {open[t] = dst.open;}
            } else
#endif
            if constexpr (shares_member_state) {   /* published, for every lane working on this member */
                (void) gpu_grav_member_inputs_init(ctx, d_idx[first + t], member_inputs[t]);
                if constexpr (!compact) {open[t] = member_inputs[t].open;}
            } else {               /* this thread is the member's only lane */
                (void) gpu_grav_member_inputs_init(ctx, d_idx[first + t], in);
                open[t] = in.open;
            }
        } else if(t < width) {
            if constexpr (compact) {open[t].open.alive = 0;}
            else {open[t].alive = 0;}
        }
        /* Kept in scratch, a lane's sums start at the identity before the barrier below and so before
           anything is evaluated; a lane that then evaluates nothing still holds the identity, which is
           what the fold takes in from it.  The fold reads only the lanes of a member. */
        if constexpr (Policy::sums_in_scratch) {
            if(serves) {gpu_grav_member_sums_init(((gpu_grav_member_sums_t *) (scratch + plan.lane_sums))[t]);}
        }
        if(t == 0) {for(int c = 0; c < GRAV_PACKET_CTR_COUNT; c++) {ctr[c] = 0;}}
        team.team_barrier();
        /* otherwise every thread holds a partial sum, at the identity until it evaluates something,
           and a thread that evaluates holds its member's inputs */
        if constexpr (!Policy::sums_in_scratch) {
            gpu_grav_member_sums_init(sums);
            if constexpr (Policy::team_evaluates) {
                if(serves) {in = ((const gpu_grav_member_inputs_t *) (scratch + plan.member_inputs))[member];}
            }
        }

        /* Every thread below n_walkers traverses; the root item starts with one of them and the
         * rest join as subtrees are offered. Members are threads below q_eff, so a team wider than
         * the packet is a team whose extra threads only ever walk -- which is the point when a
         * rank has few targets and a deep tree. */
        const int is_walker = (t < trav.n_walkers);
        int no = ctx.treeBase, exit = -1;
        MaskWord *mask = wmasks, *accept_mask = wmasks + W, *open_mask = wmasks + 2 * W; device_packet_mask_clear(mask, W);
        for(int m = 0; m < width; m++) {if(open_at(open, m).alive) {device_packet_mask_set(mask, m);}}
        int item_live = (t == 0) ? device_packet_mask_any(mask, W) : 0;   /* a packet of massless targets walks nothing */
        int local_head = 0, local_count = 0;

        while(1)
        {
            if(is_walker) {
                walk(first, no, exit, mask, item_live, accept_mask, open_mask, local_head, local_count, local, lmasks, open, frontier, fmasks, records, rmasks, ctr);
                if(item_live || local_count > 0) {trav.ctr_add(&ctr[DEVICE_PACKET_CTR_WORKING], 1);}
            }
            /* the round boundary: the team meets, the frontier is compacted, the done verdict taken */
            const int chunk_full = trav.round_boundary(team, ctr, frontier, fmasks, GRAV_PACKET_FAIL_NO_PROGRESS);
            if(chunk_full < 0) {break;}   /* the packet gave up */

            /* the chunk is full, or the traversal has finished: every member evaluates its records */
            const bool done = ctr[DEVICE_PACKET_CTR_DONE];
            /* The traversal boundary already synchronized the verdict. Between
             * flushes there is no record buffer to reset, and the next boundary
             * cannot change DONE until all walkers reach it. */
            if(!chunk_full && !done) {continue;}
            if(ctr[DEVICE_PACKET_CTR_RECORDS] > 0) {
                /* the member's lanes take its records in turn: lane k of the member takes
                   records k, k + lanes, k + 2*lanes, ... that carry the member's bit */
                /* A record this member cannot reproduce fails the whole packet, exactly as a
                   pseudo-particle does: nothing this team computed is committed, and the
                   replay walks every member again. */
                if constexpr (Policy::sums_in_scratch) {
                    /* inputs read in place; the core taken from the lane's slot for this pass only and
                       put back before the barrier below, the optional groups added to in the slot */
                    const gpu_grav_member_inputs_t &in_shared = ((const gpu_grav_member_inputs_t *) (scratch + plan.member_inputs))[member];
                    if(serves && in_shared.open.alive) {
                        gpu_grav_member_sums_t &slot = ((gpu_grav_member_sums_t *) (scratch + plan.lane_sums))[t];
                        grav_pair_core_acc_t core = slot.core;
                        const int n_rec = ctr[DEVICE_PACKET_CTR_RECORDS];
                        for(int r = sub_lane; r < n_rec; r += lanes) {
                            if(!device_packet_mask_test(rmasks + (size_t) r * W, member)) {continue;}
                            if(!evaluate_record(records[r], in_shared, core, slot.pair, slot.optional)) {trav.fail(ctr, GRAV_PACKET_FAIL_RECORD_UNUSABLE); break;}
                        }
                        slot.core = core;
                    }
                } else {
                    if(serves && in.open.alive) {
                        const int n_rec = ctr[DEVICE_PACKET_CTR_RECORDS];
                        for(int r = sub_lane; r < n_rec; r += lanes) {
                            if(!device_packet_mask_test(rmasks + (size_t) r * W, member)) {continue;}
                            if(!evaluate_record(records[r], in, sums.core, sums.pair, sums.optional)) {trav.fail(ctr, GRAV_PACKET_FAIL_RECORD_UNUSABLE); break;}
                        }
                    }
                }
                team.team_barrier();
                if(t == 0) {ctr[DEVICE_PACKET_CTR_RECORDS] = 0;}
                team.team_barrier();
            }
            /* trav.round_boundary() and the flush block above both end with team_barrier(),
             * so ctr[FAILED], ctr[DONE], and ctr[RECORDS] are already published to all lanes.
             * The trailing barrier is the required WAR guard before any lane re-enters walk()
             * and writes ctr[FAILED] / ctr[RECORDS] for the next round. */
            if(ctr[DEVICE_PACKET_CTR_FAILED]) {break;}
            if(done) {break;}
            team.team_barrier();
        }

        /* commit, or discard everything */
        if(ctr[DEVICE_PACKET_CTR_FAILED]) {
            /* Once per packet, not per member: the leader owns the tally, so the count is packets
             * given up rather than targets replayed, which is the quantity the budget question
             * asks.  d_failed is the replay's channel and is rewritten by it, so the reason needs
             * this one of its own. */
            if(t == 0 && d_fail_by_reason) {
                const int r = ctr[DEVICE_PACKET_CTR_FAIL_REASON];
                Kokkos::atomic_fetch_add(&d_fail_by_reason[(r > 0 && r < GRAV_PACKET_FAIL_REASONS) ? r : 0], 1);
            }
#ifdef GIZMO_GRAV_S3_LEASE_ENABLED
            if constexpr (IsS3) {
                if(have_member) {s3_results[first + t].status = 1;}
            } else
#endif
            if(have_member && d_failed) {d_failed[first + t] = 1;}
            return;
        }
        /* Commit import notes while ctr is still live; the post-walk fold below may overlay scratch. */
        if(t == 0) {gpu_grav_note_commit(ctr[GRAV_PACKET_CTR_NOTE_INCOMPLETE], ctr[GRAV_PACKET_CTR_NOTE_UNSHIPPABLE]);}
        /* Fold each member's partial sums into its first lane.  `lanes` is the same on every thread
           of the team, so the whole team takes this branch together or not at all. */
        if constexpr (Policy::team_evaluates) {
            if(lanes > 1) {
                if constexpr (Policy::sums_in_scratch) {
                    /* straight from the slots, with no barrier first: the loop above left through a
                       barrier every thread reached after the last pass, and every slot write -- the
                       initialisation, the pair and optional sums added during a pass, and each pass's
                       core store -- came before one of its barriers */
                    gpu_grav_member_sums_t *lane_sums = (gpu_grav_member_sums_t *) (scratch + plan.lane_sums);
                    const int ptype = serves ? ((const gpu_grav_member_inputs_t *) (scratch + plan.member_inputs))[member].open.ptype : 0;
                    /* Adjacent-pair ascending fold so every combine(left, right) has all lanes in
                     * left < all lanes in right (exact left-most tie-breaking matching register path). */
                    for(int stride = 1; stride < lanes; stride <<= 1) {
                        const int span = stride << 1;
                        if(serves && (sub_lane & (span - 1)) == 0 && (sub_lane + stride) < lanes) {
                            gpu_grav_member_sums_combine(lane_sums[t], lane_sums[t + stride * q_eff], ptype);
                        }
                        team.team_barrier();
                    }
                } else {
                    /* All walk scratch (including ctr, read above) is dead once every thread passes
                       this barrier; fold in O(log2(lanes)) steps using <= team_size/2 overlaid slots
                       in ascending adjacent-pair order so every combine(left, right) has all lanes in
                       left < all lanes in right (preserving exact left-most tie-breaking). */
                    team.team_barrier();
                    gpu_grav_member_sums_t *partials = (gpu_grav_member_sums_t *) (scratch + plan.lane_sums);
                    const int half_stride = lanes / 2;
                    for(int stride = 1; stride < lanes; stride <<= 1) {
                        const int span = stride << 1;
                        if(serves && (sub_lane & (span - 1)) == stride) {
                            partials[(size_t) member * half_stride + (sub_lane / span)] = sums;
                        }
                        team.team_barrier();
                        if(serves && (sub_lane & (span - 1)) == 0 && (sub_lane + stride) < lanes) {
                            gpu_grav_member_sums_combine(sums, partials[(size_t) member * half_stride + (sub_lane / span)], in.open.ptype);
                        }
                        team.team_barrier();
                    }
                }
            }
        }
        if(serves && sub_lane == 0) {
#ifdef GIZMO_GRAV_S3_LEASE_ENABLED
            if constexpr (IsS3) {
                GravS3ResultOut &res = s3_results[first + member];
                if constexpr (Policy::sums_in_scratch) {
                    gpu_grav_member_sums_t &slot = ((gpu_grav_member_sums_t *) (scratch + plan.lane_sums))[t];
                    res.core = slot.core; res.pair = slot.pair; res.optional = slot.optional;
                } else {
                    res.core = sums.core; res.pair = sums.pair; res.optional = sums.optional;
                }
                res.status = 0;
            } else
#endif
            {
                Vec3<double> acc = Vec3<double>{0,0,0}; int ninter = 0; double pot = 0.0;
                if constexpr (Policy::sums_in_scratch) {
                    const gpu_grav_member_inputs_t &in_shared = ((const gpu_grav_member_inputs_t *) (scratch + plan.member_inputs))[member];
                    gpu_grav_member_sums_t &slot = ((gpu_grav_member_sums_t *) (scratch + plan.lane_sums))[t];
                    if(in_shared.open.alive) {gpu_grav_member_finish(ctx, in_shared, slot.core, slot.pair, slot.optional, acc, ninter, pot);}
                } else {
                    if(in.open.alive) {gpu_grav_member_finish(ctx, in, sums.core, sums.pair, sums.optional, acc, ninter, pot);}
                }
                d_acc[first + member] = acc; d_ninter[first + member] = ninter; d_pot[first + member] = pot; d_failed[first + member] = 0;
            }
        }
    }
};

/* The shape the last primary walk on this rank used, in full, so a pricing arm records what it
 * measured rather than what it asked for. */
static struct gpu_grav_packet_shape_t g_packet_shape = {GRAV_PACKET_MODE_NONE, 0, 0, 0, 0, 0, 0, -1, -1, 0, -1, 0};

/* gravity_tree() writes it into the per-call timings record, so a run's readout says what was
 * measured -- including the table row, which is how a backend that could not launch the requested
 * shape is seen instead of silently changing the experiment. */
extern "C" void gpu_gravtree_packet_shape(struct gpu_grav_packet_shape_t *out) {*out = g_packet_shape;}

/* Packets given up on the last primary walk, by reason, alongside the shape: a cliff shows up as
 * a NO_CONTINUATION count that grows while the shape stays put, which a total could not show. */
/* The public slot count and the engine's reason list must not drift apart: the report indexes
 * slots by hand, so a new reason added without widening the header would be counted and never
 * printed. */
static_assert(GRAV_PACKET_FAIL_REASONS == GRAV_PACKET_FAIL_REASON_SLOTS,
              "gpu_gravtree.h's GRAV_PACKET_FAIL_REASON_SLOTS must match the engine's reason count");
static long long g_packet_fail[GRAV_PACKET_FAIL_REASONS] = {0};
extern "C" void gpu_gravtree_packet_failures(long long *out, int n)
{
    for(int r = 0; r < n; r++) {out[r] = (r < GRAV_PACKET_FAIL_REASONS) ? g_packet_fail[r] : 0;}
}
extern "C" int gpu_gravtree_packet_failure_reasons(void) {return GRAV_PACKET_FAIL_REASONS;}

/* Host: choose the launch shape and run the packet engine over the candidates.
 * Returns 0 on success (outputs and d_failed filled per candidate), 1 if no legal shape exists
 * for this build, in which case the caller uses the single-target walk.
 *
 * Only the shape decides the scratch: the frontier exists only for several walkers, and the
 * team-evaluation regions only for the team flavour -- the scratch request is what the legality
 * bound reads, so a region left in "because it is unused anyway" would still cost occupancy.
 *
 * The team is NOT the packet width: it is the row's, and the members are the configured packet
 * size when that is narrower, a configured size above the team being walked as several packets of
 * team-many. That ceiling is deliberate -- every member owns a thread, so no thread carries
 * several complete target states across rounds -- and it does mean a row chosen for occupancy
 * caps how many targets can share one traversal, which is why both numbers are reported. */
/* HOW THE DEVICE SPREADS ITS LANES OVER THIS CALL'S TARGETS.
 *
 * ⛔ This decides NOTHING about whether the device is used. That decision is made upstream from
 * the rank's active count, exactly as it always has been, and nothing here is consulted for it or
 * may change it. Every path below ends on the device; none of them can route work to the host.
 *
 * The question here is only which device schedule fits the call:
 *
 *   A WHOLE TEAM PER TARGET IS AFFORDABLE -- the cooperative schedule. Giving each of a handful of
 *     targets one lane leaves almost the whole device idle while those few lanes each grind down a
 *     long serial traversal, which is the defect the cooperative walk exists to remove. So each
 *     target gets a TEAM, and that team's lanes share its descent.
 *
 *   OTHERWISE -- the ordinary schedule. Each lane takes a target and walks it alone, covering
 *     several targets in turn when there are more targets than lanes.
 *
 * The key is structural -- lanes the machine has, against targets THIS RANK must walk -- not a
 * tuned target count, so the same code chooses on a laptop thread pool and on a GPU three orders
 * of magnitude wider:
 *
 *     cooperative  iff  GRAV_COOP_MAX_LANES_PER_TARGET * ceil(n_targets / q_dev) <= GRAV_COOP_MAX_WAVES * lane_count
 *     team              = GRAV_COOP_MAX_LANES_PER_TARGET (=64), q_dev = min(TREE_QUERY_PACKET_SIZE, team, GRAV_PACKET_Q_DEV_MAX) targets per packet team
 *
 * The ordinary schedule is one independent pointer-chasing walk per lane, so a wavefront's lanes
 * diverge across unrelated paths, and with fewer targets than lanes a call lasts as long as its
 * slowest target's walk. Where that is the case the masked packet schedule below, several targets
 * sharing ONE traversal, is faster; once a rank's targets reach about half the device's lanes the
 * independent walks keep the device busy and the ordinary schedule is the faster one, so dense
 * calls take it from there (gpu_grav_dense_walks_flat).
 *
 * ⛔ Capacity exhaustion inside a cooperative team is a RARE, COUNTED safety valve and must never
 * be how an ordinary call gets handled: a packet that gives up is re-walked by the device
 * single-target walk, which is the ordinary schedule, so correctness is safe and the cost is the
 * traversal it threw away. The production schedules are therefore required to show zero
 * give-ups; a deliberately undersized capacity is a gate-only positive control. */
enum gpu_grav_sched_mode_t {
    GRAV_SCHED_FLAT = 0,      /* one lane per target, the target's own serial walk: the fallback, and the replay of a packet that gives up */
    GRAV_SCHED_PACKET,        /* one walker per team, members sharing its traversal: the dense schedule */
    GRAV_SCHED_COOPERATIVE    /* one target per team, the team's lanes sharing that target's traversal */
};

/* A schedule is the WHOLE shape, because its pieces are not independent: a wide team is what gives
 * a target with few companions more than one traversing lane, but it also multiplies the
 * per-walker continuation storage, and that scratch is paid for in teams resident per compute
 * unit. The capacities below are a starting bracket, not a measurement -- the B3 pricing campaign
 * sets them, and reads `steps_per_round` (how long a walker runs before what it published becomes
 * visible to an idle one) over {16, 32, 64, 128}. */
struct gpu_grav_sched_row_t {
    enum gpu_grav_sched_mode_t mode;
    int team;              /* threads in the team */
    int n_walkers;         /* of those, how many traverse */
    int frontier_mul;      /* frontier items per walker */
    int chunk;             /* records held between flushes */
    int steps_per_round;
};

/* The cooperative schedules, widest first.
 *
 * ⛔ ONLY THE FIRST ROW IS SELECTED IN PRODUCTION, and deliberately so: a partially wide team is
 * the shape that was MEASURED TO LOSE. On a 128-rank clustered zoom at the stock routing
 * threshold, ranks taking the device route hold ~1e4 targets against ~2e5 lanes -- about 20 lanes
 * per target, so a team of ~16 -- and on the six steps where that happened the imbalance row cost
 * 101.8 s where the same steps without it cost 2-4 s apiece. Cooperation there buys a little
 * traversal sharing on a device that was already fed, pays the barrier and frontier for it, and
 * gives up the packet sharing (q_dev drops to 1) into the bargain; and because the schedule is
 * chosen per rank, only the handful of ranks that qualify slow down, so the whole of it lands in
 * the imbalance row while the other hundred ranks wait.
 *
 * The narrower rows therefore stay here as the shape a MEASURED dispatch table would fill in, and
 * as the only way to exercise cooperation on a host backend whose lane count is its thread count.
 * They are not reachable from the production criterion, and a team the backend cannot launch falls
 * to GRAV_SCHED_FLAT -- still on the device -- rather than quietly narrowing, which would answer a
 * pricing arm with a shape nobody chose. */
static constexpr struct gpu_grav_sched_row_t g_grav_coop_rows[] = {
    {GRAV_SCHED_COOPERATIVE, GRAV_COOP_TEAM, GRAV_COOP_TEAM, GRAV_COOP_FRONTIER_PER_LANE, GRAV_COOP_CHUNK, GRAV_COOP_STEPS},
    {GRAV_SCHED_COOPERATIVE, 32, 32, 4, 256, 64},
    {GRAV_SCHED_COOPERATIVE, 16, 16, 4, 256, 64},
    {GRAV_SCHED_COOPERATIVE,  8,  8, 4, 256, 64},
    {GRAV_SCHED_COOPERATIVE,  4,  4, 4, 256, 64},
    {GRAV_SCHED_COOPERATIVE,  2,  2, 4, 256, 64},
};
static const int g_grav_coop_n_rows = (int) (sizeof(g_grav_coop_rows) / sizeof(g_grav_coop_rows[0]));
static_assert(g_grav_coop_rows[0].team <= GRAV_WALK_LAUNCH_LANES,
              "a cooperative team wider than the walk launch bound could not be launched");

/* The most lanes worth putting on one target's traversal. Beyond some width the walkers spend
 * more of the round waiting at the barrier and contending for the frontier than they save on the
 * descent, and the shared frontier has to hold a continuation for every one of them. Internal,
 * and the pricing campaign's to set. */
#define GRAV_COOP_MAX_LANES_PER_TARGET 64

/* A DENSE call -- one where the device cannot give every target a whole team -- stays on a
 * packet schedule while the rank's targets are fewer than about half the device's lanes:
 * TREE_QUERY_PACKET_SIZE neighbouring targets share one traversal, each still judging every node
 * for itself. On host backends (or as the fallback if a team launch is refused on GPU), that
 * uses T=Q masked packets, which was 27-45% faster than independent per-lane walks at 1e2-1e4
 * targets a rank on a 128-rank zoom. On GPU backends, using T=64 full-wavefront cooperative teams
 * serving Q=8 packets across the entire sub-flat range eliminates the narrow 8-lane masked-packet
 * dead zone and beat T=8 masked packets on 128-rank FIRE zoom (MI250X: treewalk -4.28 s, -28.3%
 * in [0.1,0.3), -22.8% in [0.03,0.1), treeimbal -2.45 s) while preserving Q=8 packet sharing
 * (unlike the older q_dev=1 partially wide T=16 loss noted above).
 *
 * At or above half the lanes the call takes the single-target walk instead. Independent per-lane
 * walks then already keep the device busy, so sharing a traversal stops paying for its bookkeeping:
 * on a 128-rank FIRE zoom (MI250X) the single-target walk was 25-30% faster on fully active calls and
 * level with packets just below the threshold, where a call's time is set by its slowest target's
 * walk rather than by the number of targets. The single-target walk is also the schedule when a
 * packet row cannot be launched, and the replay for a packet that gives up. */
static int gpu_grav_dense_walks_flat(int n_cand)
{
    return device_packet_lanes_saturated(n_cand, 2, gizmo_gpu_lane_count());
}

/* The cooperative row this call takes, or -1 for the ordinary schedule.
 *
 * ⛔ The ratio is this RANK's, from its own target count, because the schedule is this rank's. A
 * global active count divided by the rank count is not this quantity and must not be substituted
 * for it: the ranks are precisely what is inhomogeneous here.
 *
 * On GPU backends, engage full-wavefront cooperative teams (row 0, T=64) across the sub-flat
 * range (!gpu_grav_dense_walks_flat) AND up to GRAV_COOP_MAX_WAVES waves so collapsed-core hot
 * ranks stay in cooperative mode without under-filled masked-packet dead zones or wasted flat
 * steps. On host backends, engage cooperation only when the host thread pool can assign a full
 * team per packet. */
static constexpr int GRAV_COOP_MAX_WAVES = 3;
static int gpu_grav_coop_packet_width(int team_width)
{
    int q = TREE_QUERY_PACKET_SIZE;
    if(q > GRAV_PACKET_Q_DEV_MAX) {q = GRAV_PACKET_Q_DEV_MAX;}
    if(team_width > 0 && q > team_width) {q = team_width;}
    return (q > 0) ? q : 1;
}
static int gpu_grav_coop_first_row(int n_cand)
{
    if(n_cand <= 0) {return -1;}
    const int q_dev = gpu_grav_coop_packet_width(g_grav_coop_rows[0].team);
    const int n_packets = (q_dev > 1) ? ((n_cand + q_dev - 1) / q_dev) : n_cand;
    if(!gizmo_gpu_default_space_is_host()) {
        if(!gpu_grav_dense_walks_flat(n_cand)) {return 0;}
        const long long budget_lanes = (long long) GRAV_COOP_MAX_WAVES * (long long) gizmo_gpu_lane_count();
        if(budget_lanes / (long long) n_packets >= (long long) GRAV_COOP_MAX_LANES_PER_TARGET) {return 0;}
        return -1;
    }
    if(gizmo_gpu_lane_count() / n_packets < GRAV_COOP_MAX_LANES_PER_TARGET) {return -1;}
    return 0;
}

/* Run one schedule row, or report that the backend cannot launch it.
 *
 * Returns 0 on success, 1 when this row is not launchable here -- which is a statement about the
 * row and the backend only. What the caller does about it (the next named row, then the ordinary
 * device schedule) is the caller's, and in no case is it to send work to the host. */
template <class Policy, bool IsS3 = false>
static int gpu_grav_packet_launch_row(GpuGravPacketWalk<Policy, IsS3> &f, const struct gpu_grav_sched_row_t &r,
                                      int row_requested, int row_effective, const char *kernel_name,
                                      struct gpu_grav_packet_shape_t *shape_out, bool fence_after = true)
{
    {
        int team = r.team;
        if(team > GRAV_PACKET_Q_DEV_MAX) {team = GRAV_PACKET_Q_DEV_MAX;}
        /* Members per packet: the configured packet size, or the team when that is narrower
         * (78b.1), for EVERY evaluating schedule including the cooperative one.
         *
         * The cooperative schedule is a team of walkers on a packet, not on a single target. Both
         * levels are wanted and they compose: the members share ONE traversal of the tree and then
         * evaluate its records in parallel, while the team's threads share the descent that
         * traversal makes. Forcing one member here -- which this did -- discards the first level
         * entirely, so the tree was walked once per target rather than once per packet and the
         * flush ran on a single lane of the team. */
        f.q_dev = (Policy::packet_size < team) ? Policy::packet_size : team;
        f.traversal.n_walkers = (r.n_walkers < team) ? r.n_walkers : team;
        f.traversal.steps_per_round = r.steps_per_round;
        f.traversal.frontier_cap = (f.traversal.n_walkers > 1)
                                  ? ((r.frontier_mul * team > 16) ? r.frontier_mul * team : 16) : 0;
        f.traversal.chunk_cap    = r.chunk;
        f.traversal.mask_words   = device_packet_mask_words(f.q_dev);
        using Walk = GpuGravPacketWalk<Policy, IsS3>;
        if constexpr (Walk::compact) {
            if(row_effective != 0 || team != GRAV_COOP_TEAM) {return 1;}
            if(r.frontier_mul == GRAV_COOP_FRONTIER_PER_LANE) {f.plan = Walk::compact_plan;}
#if defined(KOKKOS_ENABLE_CUDA)
            else if(r.frontier_mul == GRAV_COOP_CUDA_FRONTIER_PER_LANE) {f.plan = Walk::compact_wide_plan;}
#endif
            else {return 1;}
        } else {
            f.plan = gpu_grav_packet_scratch_plan<typename Walk::MaskWord>(
                f.q_dev, f.traversal.mask_words, team, f.traversal.frontier_cap, f.traversal.chunk_cap,
                Policy::local_stack, Walk::shares_member_state, Policy::sums_in_scratch, false);
        }
        constexpr int max_lanes = GpuGravPacketWalk<Policy, IsS3>::launch_lanes;
        if(gpu_grav_walk_team_size_max<max_lanes>(f, f.plan.bytes) < team) {return 1;}   /* this row does not fit this backend */
        const int league = (f.n_cand + f.q_dev - 1) / f.q_dev;
        if(gpu_grav_walk_team_launch<max_lanes>(kernel_name, league, team, f.plan.bytes, f, f.plan.continuation_bytes, fence_after) != 0) {return 1;}
        if(shape_out) {
            shape_out->mode = (int) r.mode;
            shape_out->team = team; shape_out->q_dev = f.q_dev;
            shape_out->n_walkers = f.traversal.n_walkers; shape_out->frontier = f.traversal.frontier_cap;
            shape_out->chunk = f.traversal.chunk_cap; shape_out->steps_per_round = f.traversal.steps_per_round;
            shape_out->row_requested = row_requested; shape_out->row_effective = row_effective;
            shape_out->scratch_bytes = (long long) f.plan.bytes;
        }
        return 0;
    }
}

/* Choose and run a device schedule for this call's targets.
 *
 * Returns 0 when the engine ran and filled the outputs, 1 when the call should take the ORDINARY
 * device schedule -- the single-target walk the caller already has. ⛔ A 1 here never means "use
 * the host": the host/device decision was taken before this function was reached and is not
 * revisited by it. */
template <class Policy, bool IsS3 = false>
static int gpu_grav_packet_launch(GpuGravPacketWalk<Policy, IsS3> &f, const char *kernel_name,
                                  struct gpu_grav_packet_shape_t *shape_out, bool fence_after = true)
{
    if constexpr (Policy::team_evaluates) {
        /* The cooperative row keeps its full team on every backend. CUDA can
         * try a wider frontier at the same team width before its ordinary row. */
        const int first_row = gpu_grav_coop_first_row(f.n_cand);
        if(first_row < 0) {return 1;}
#if defined(KOKKOS_ENABLE_CUDA)
        /* The wider CUDA row avoids repeating dense-subtree walks after a full
         * continuation frontier. Keep the narrow row for devices that cannot launch it. */
        if(first_row == 0 && !gizmo_gpu_default_space_is_host()) {
            auto wide_row = g_grav_coop_rows[0];
            wide_row.frontier_mul = GRAV_COOP_CUDA_FRONTIER_PER_LANE;
            if(gpu_grav_packet_launch_row(f, wide_row, first_row, first_row, kernel_name, shape_out, fence_after) == 0) {
                return 0;
            }
        }
#endif
        return gpu_grav_packet_launch_row(f, g_grav_coop_rows[first_row], first_row, first_row,
                                          kernel_name, shape_out, fence_after);
    } else {
        /* Not enough lanes for a whole team per target, but fewer targets than half the lanes:
         * MASKED PACKETS, where TREE_QUERY_PACKET_SIZE targets adjacent in the active list, and
         * therefore adjacent in space, share ONE traversal while each still judges every node for
         * itself.  One independent traversal per lane instead has every lane chasing its own
         * pointer chain, so a wavefront's lanes diverge across unrelated paths and the node loads
         * they have in common are never shared.  From half the lanes up the call returns to the
         * ordinary schedule (gpu_grav_dense_walks_flat). */
        if(Policy::packet_size > 1 && !gpu_grav_dense_walks_flat(f.n_cand)) {
            const int t = (Policy::packet_size < GRAV_PACKET_Q_DEV_MAX) ? Policy::packet_size
                                                                        : GRAV_PACKET_Q_DEV_MAX;
            const struct gpu_grav_sched_row_t dense = {GRAV_SCHED_PACKET, t, 1, 0, 256, 64};
            return gpu_grav_packet_launch_row(f, dense, -1, -1, kernel_name, shape_out, fence_after);
        }
        return 1;
    }
}

template <class Policy>
static int gpu_gravtree_walk_packets_as(const gpu_grav_walk_ctx_t &ctx, const int *d_idx, int n_cand,
                                        Vec3<double> *d_acc, int *d_ninter, double *d_pot, int *d_failed,
                                        int *d_fail_by_reason, const char *kernel_name, bool fence_after = true)
{
    GpuGravPacketWalk<Policy> f;
    f.ctx = ctx; f.d_idx = d_idx; f.n_cand = n_cand;
    f.d_acc = d_acc; f.d_ninter = d_ninter; f.d_pot = d_pot; f.d_failed = d_failed;
    f.d_fail_by_reason = d_fail_by_reason;
    return gpu_grav_packet_launch(f, kernel_name, &g_packet_shape, fence_after);
}

/* -------------------------------------------------------------------------
 * Adaptive-Backpressure Parallel Stack-Frontier single-target gravity walk
 * (GpuGravPbfsWalk<TeamSize>):
 *
 * For sparse-to-moderate active counts (n_cand <= single_team_limit), each
 * active target gets a full 256-lane (4-SIMD on MI250X, 8-warp on CUDA; with
 * automatic probe fallback to 128/64) cooperative team. Instead of chasing
 * sibling chains with one continuation per open (which left ~62/64 lanes idle
 * in the older cooperative schedule), every opened node expands ALL of its
 * direct children along [nd.nextnode .. nd.sibling) onto a LIFO stack frontier
 * using deterministic LDS prefix-scans (zero atomic slot-ordering noise),
 * adaptive pop-width throttling with a guaranteed 64-level DFS reserve,
 * pre-write record flushes, bounded hop/iter caps, strict uniform team-barrier
 * control flow, and transactional failure semantics (zero writes to P_dev,
 * CellP_dev, d_acc, import notes, or shortfalls on any capacity/pseudo/malformed
 * failure -> existing flat/host replay chain).
 * ---------------------------------------------------------------------- */
/* Compact LDS profile (<= 32 KiB -> 2 WG/CU on MI250X) for builds whose member sums fit in
 * <= 256 VGPRs (e.g. CAAR: vgpr=184, agpr=0); keep full 6144/2048 headroom on heavy tidal/RT
 * builds already register-limited to 1 WG/CU (e.g. M13 FIRE-3: vgpr+agpr=484). */
static constexpr bool GRAV_PBFS_COMPACT_LDS =
    (!grav_pair_carries_tidal_tensor_and_jerk && sizeof(gpu_grav_member_sums_t) <= 192u);
static constexpr int GRAV_PBFS_SCAP         = GRAV_PBFS_COMPACT_LDS ? 4096 : 6144;
static constexpr int GRAV_PBFS_DFS_RESERVE  = 64;   /* guaranteed 1-wide DFS headroom (64 * 7 = 448 slots) */
static constexpr int GRAV_PBFS_RCAP         = GRAV_PBFS_COMPACT_LDS ? 1536 : 2048;
static constexpr int GRAV_PBFS_FLUSH_THRESH = GRAV_PBFS_COMPACT_LDS ? 768  : 1024;
static constexpr int GRAV_PBFS_MAX_HOPS     = 1024;
static constexpr int GRAV_PBFS_MAX_ITERS    = 65536;
static constexpr int GRAV_PBFS_SPLIT_MAX_SLOTS = 128;
static constexpr int GRAV_PBFS_SPLIT_MAX_CANDS = 64;
static constexpr int GRAV_PBFS_SPLIT_MAX_PREFIX_TILES = 6;
static constexpr int GRAV_PBFS_WS_POOL_CAP       = 16384;
static constexpr int GRAV_PBFS_WS_DONATE_MIN     = 32;
static constexpr int GRAV_PBFS_WS_DONATE_MAX     = 64;
static constexpr int GRAV_PBFS_WS_STEAL_MAX      = 64;
static constexpr int GRAV_PBFS_WS_BACKLOG_CAP    = 512;
static constexpr int GRAV_PBFS_WS_MAX_IDLE_POLLS = 16384;

/* Two-cacheline per-particle work-stealing metadata: tail/head live on line 0,
 * idle_state/failed live on line 1 to prevent false sharing during idle polling.
 * idle_state packs live waiters in [0..15] and permanently retired WGs in [16..31]. */
struct alignas(64) gpu_grav_pbfs_ws_meta_t {
    int tail;
    int head;
    int _pad0[14];
    alignas(64) int idle_state;
    int failed;
    int _pad1[14];
};
static_assert(sizeof(gpu_grav_pbfs_ws_meta_t) == 128, "gpu_grav_pbfs_ws_meta_t must span two 64-byte cachelines");

KOKKOS_INLINE_FUNCTION static int grav_pbfs_ws_load_relaxed(const int *ptr)
{
    return Kokkos::atomic_load(const_cast<int *>(ptr));
}
KOKKOS_INLINE_FUNCTION static int grav_pbfs_ws_load_acquire(const int *ptr)
{
    const int v = Kokkos::atomic_load(const_cast<int *>(ptr));
    Kokkos::memory_fence();
    return v;
}
KOKKOS_INLINE_FUNCTION static void grav_pbfs_ws_store_release(int *ptr, int val)
{
    Kokkos::memory_fence();
    Kokkos::atomic_store(ptr, val);
}
KOKKOS_INLINE_FUNCTION static int grav_pbfs_ws_fetch_add_acqrel(int *ptr, int val)
{
    Kokkos::memory_fence();
    const int old = Kokkos::atomic_fetch_add(ptr, val);
    Kokkos::memory_fence();
    return old;
}
KOKKOS_INLINE_FUNCTION static int grav_pbfs_ws_cas_acqrel(int *ptr, int expected, int desired)
{
    Kokkos::memory_fence();
    const int old = Kokkos::atomic_compare_exchange(ptr, expected, desired);
    Kokkos::memory_fence();
    return old;
}

struct gpu_grav_pbfs_split_slot_t {
    gpu_grav_member_sums_t sums;
    int fail;
    int fail_reason;
    int broken;
    int note_inc;
    int note_unship;
};

static gpu_grav_pbfs_split_slot_t *g_pbfs_split_slots  = nullptr;
static int                        *g_pbfs_split_arrive = nullptr;
static int                        *g_pbfs_ws_pool      = nullptr;
static gpu_grav_pbfs_ws_meta_t    *g_pbfs_ws_meta      = nullptr;
static bool                        g_pbfs_split_arrive_dirty = false;
static bool                        g_pbfs_ws_dirty           = false;

static void gpu_grav_pbfs_split_release(void)
{
    if(g_pbfs_split_slots || g_pbfs_split_arrive || g_pbfs_ws_pool || g_pbfs_ws_meta) {
        Kokkos::fence("grav_pbfs_split_release");
        if(g_pbfs_split_slots)  {gizmo_gpu_free_device_unfenced(g_pbfs_split_slots);  g_pbfs_split_slots = nullptr;}
        if(g_pbfs_split_arrive) {gizmo_gpu_free_device_unfenced(g_pbfs_split_arrive); g_pbfs_split_arrive = nullptr;}
        if(g_pbfs_ws_pool)      {gizmo_gpu_free_device_unfenced(g_pbfs_ws_pool);      g_pbfs_ws_pool = nullptr;}
        if(g_pbfs_ws_meta)      {gizmo_gpu_free_device_unfenced(g_pbfs_ws_meta);      g_pbfs_ws_meta = nullptr;}
    }
    g_pbfs_split_arrive_dirty = false;
    g_pbfs_ws_dirty = false;
}

static int gpu_grav_pbfs_device_mp_count(void)
{
    static int cached_mp = 0;
    if(cached_mp > 0) {return cached_mp;}
    int mp = 0;
#if defined(KOKKOS_ENABLE_HIP)
    int dev = 0;
    if(hipGetDevice(&dev) == hipSuccess) {
        if(hipDeviceGetAttribute(&mp, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess) {mp = 0;}
    }
#elif defined(KOKKOS_ENABLE_CUDA)
    int dev = 0;
    if(cudaGetDevice(&dev) == cudaSuccess) {
        if(cudaDeviceGetAttribute(&mp, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {mp = 0;}
    }
#endif
    if(mp <= 0) {mp = 110;} /* MI250X GCD fallback if device attribute query is unavailable */
    cached_mp = mp;
    return cached_mp;
}

static int gpu_grav_pbfs_choose_split_k(int n_cand)
{
    if(gizmo_gpu_default_space_is_host() || n_cand <= 0 || n_cand > GRAV_PBFS_SPLIT_MAX_CANDS) {return 1;}
    const int mp = gpu_grav_pbfs_device_mp_count();
    const int target_wgs = (mp < GRAV_PBFS_SPLIT_MAX_SLOTS) ? mp : GRAV_PBFS_SPLIT_MAX_SLOTS;
    for(int k = 32; k >= 2; k >>= 1) {
        if(n_cand * k <= target_wgs) {return k;}
    }
    return 1;
}

static bool gpu_grav_pbfs_split_ensure(void)
{
    if(!g_pbfs_split_slots || !g_pbfs_split_arrive) {
        const size_t slot_bytes   = (size_t) GRAV_PBFS_SPLIT_MAX_SLOTS * sizeof(gpu_grav_pbfs_split_slot_t);
        const size_t arrive_bytes = (size_t) GRAV_PBFS_SPLIT_MAX_CANDS * sizeof(int);
        if(!gizmo_device_has_room(slot_bytes + arrive_bytes, 0.25)) {return false;}
        if(!g_pbfs_split_slots) {
            g_pbfs_split_slots = (gpu_grav_pbfs_split_slot_t *) gizmo_gpu_alloc_device(slot_bytes, "grav_pbfs_split_slots");
            if(!g_pbfs_split_slots) {return false;}
        }
        if(!g_pbfs_split_arrive) {
            g_pbfs_split_arrive = (int *) gizmo_gpu_alloc_device(arrive_bytes, "grav_pbfs_split_arrive");
            if(!g_pbfs_split_arrive) {return false;}
            g_pbfs_split_arrive_dirty = true;
        }
    }
    if(g_pbfs_split_arrive_dirty) {
        try {
            using ArriveView = Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryUnmanaged>;
            Kokkos::deep_copy(Kokkos::DefaultExecutionSpace(), ArriveView(g_pbfs_split_arrive, (size_t) GRAV_PBFS_SPLIT_MAX_CANDS), 0);
        } catch(const std::exception &) {
            return false;
        }
        g_pbfs_split_arrive_dirty = false;
    }
    return true;
}

static bool gpu_grav_pbfs_ws_ensure(void)
{
    if(!g_pbfs_ws_pool || !g_pbfs_ws_meta) {
        const size_t pool_bytes = (size_t) GRAV_PBFS_SPLIT_MAX_CANDS * (size_t) GRAV_PBFS_WS_POOL_CAP * sizeof(int);
        const size_t meta_bytes = (size_t) GRAV_PBFS_SPLIT_MAX_CANDS * sizeof(gpu_grav_pbfs_ws_meta_t);
        if(!gizmo_device_has_room(pool_bytes + meta_bytes, 0.25)) {return false;}
        if(!g_pbfs_ws_pool) {
            g_pbfs_ws_pool = (int *) gizmo_gpu_alloc_device(pool_bytes, "grav_pbfs_ws_pool");
            if(!g_pbfs_ws_pool) {return false;}
            g_pbfs_ws_dirty = true;
        }
        if(!g_pbfs_ws_meta) {
            g_pbfs_ws_meta = (gpu_grav_pbfs_ws_meta_t *) gizmo_gpu_alloc_device(meta_bytes, "grav_pbfs_ws_meta");
            if(!g_pbfs_ws_meta) {return false;}
            g_pbfs_ws_dirty = true;
        }
    }
    if(g_pbfs_ws_dirty) {
        try {
            const Kokkos::DefaultExecutionSpace exec;
            const size_t pool_n = (size_t) GRAV_PBFS_SPLIT_MAX_CANDS * (size_t) GRAV_PBFS_WS_POOL_CAP;
            using PoolView = Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryUnmanaged>;
            using MetaByteView = Kokkos::View<unsigned char *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryUnmanaged>;
            Kokkos::deep_copy(exec, PoolView(g_pbfs_ws_pool, pool_n), -1);
            Kokkos::deep_copy(exec, MetaByteView((unsigned char *) g_pbfs_ws_meta,
                                                 (size_t) GRAV_PBFS_SPLIT_MAX_CANDS * sizeof(gpu_grav_pbfs_ws_meta_t)),
                              (unsigned char) 0);
        } catch(const std::exception &) {
            return false;
        }
        g_pbfs_ws_dirty = false;
    }
    return true;
}

enum {
    GRAV_PBFS_CTR_FAIL = 0,
    GRAV_PBFS_CTR_FAIL_REASON,
    GRAV_PBFS_CTR_BROKEN,
    GRAV_PBFS_CTR_NOTE_INC,
    GRAV_PBFS_CTR_NOTE_UNSHIP,
    GRAV_PBFS_CTR_COUNT
};

struct gpu_grav_pbfs_scratch_plan_t {
    size_t stack, rec, scan_rec, scan_nxt, ctr, m_in, ws_bcast, bytes;
};

template <int TeamSize, bool UseWs = false>
static constexpr gpu_grav_pbfs_scratch_plan_t gpu_grav_pbfs_scratch_plan(void)
{
    static_assert(TeamSize >= 64 && (TeamSize % 64) == 0 && TeamSize <= 256,
                  "GpuGravPbfsWalk requires TeamSize in {64, 128, 256}");
    static_assert(alignof(gpu_grav_member_sums_t) <= 16,
                  "overlaying the post-walk fold buffer at scratch offset 0 requires <= 16-byte alignment");
    gpu_grav_pbfs_scratch_plan_t p{};
    DevicePacketScratchLayout layout;
    p.stack    = layout.take((size_t) GRAV_PBFS_SCAP * sizeof(int), alignof(int));
    p.rec      = layout.take((size_t) GRAV_PBFS_RCAP * sizeof(int), alignof(int));
    p.scan_rec = layout.take((size_t) TeamSize * sizeof(int), alignof(int));
    p.scan_nxt = layout.take((size_t) TeamSize * sizeof(int), alignof(int));
    p.ctr      = layout.take((size_t) GRAV_PBFS_CTR_COUNT * sizeof(int), alignof(int));
    p.m_in     = layout.take(sizeof(gpu_grav_member_inputs_t), alignof(gpu_grav_member_inputs_t));
    const size_t fold_bytes = 32ULL * sizeof(gpu_grav_member_sums_t);
    size_t base_bytes = (layout.bytes > fold_bytes) ? layout.bytes : fold_bytes;
    if constexpr (UseWs) {
        /* Placed past both layout.bytes and fold_bytes so ws_bcast[0..3] never overlaps
         * partials[0..31], m_in, or CPU scan_nxt across the entire walk and final fold. */
        base_bytes = (base_bytes + alignof(int) - 1) & ~(alignof(int) - 1);
        p.ws_bcast = base_bytes;
        base_bytes += 4ULL * sizeof(int);
    } else {
        p.ws_bcast = 0;
    }
    p.bytes = base_bytes;
    return p;
}

template <int TeamSize, bool MultiWg = false, bool IsS3 = false>
struct GpuGravPbfsWalk {
    using TeamMember = Kokkos::TeamPolicy<>::member_type;
    static constexpr bool kUseWs = (MultiWg && TeamSize == 256);
    static constexpr gpu_grav_pbfs_scratch_plan_t plan = gpu_grav_pbfs_scratch_plan<TeamSize, kUseWs>();
    enum : size_t {
        kPlanBytes   = plan.bytes,
        kPlanStack   = plan.stack,
        kPlanRec     = plan.rec,
        kPlanScanRec = plan.scan_rec,
        kPlanScanNxt = plan.scan_nxt,
        kPlanCtr     = plan.ctr,
        kPlanMIn     = plan.m_in,
        kPlanWsBcast = plan.ws_bcast
    };

    gpu_grav_walk_ctx_t ctx;
    const int *d_idx;
    int n_cand;
    Vec3<double> *d_acc;
    int *d_ninter;
    double *d_pot;
    int *d_failed;
    int *d_fail_by_reason;
    int split_k;
    gpu_grav_pbfs_split_slot_t *d_split_slots;
    int *d_split_arrive;
    int *d_ws_pool = nullptr;
    gpu_grav_pbfs_ws_meta_t *d_ws_meta = nullptr;
#ifdef GIZMO_GRAV_S3_LEASE_ENABLED
    const GravS3TargetIn *s3_targets = nullptr;
    GravS3ResultOut *s3_results = nullptr;
#endif

    KOKKOS_INLINE_FUNCTION static void latch_fail(int *ctr, int reason, int broken = 0)
    {
        if(broken) {Kokkos::atomic_store(&ctr[GRAV_PBFS_CTR_BROKEN], 1);}
        if(Kokkos::atomic_compare_exchange(&ctr[GRAV_PBFS_CTR_FAIL], 0, 1) == 0) {
            ctr[GRAV_PBFS_CTR_FAIL_REASON] = reason;
        }
    }

    KOKKOS_INLINE_FUNCTION int commit_split_meta(int p) const
    {
        int any_fail = 0, any_broken = 0, first_reason = 0;
        for(int gg = 0; gg < split_k; ++gg) {
            const gpu_grav_pbfs_split_slot_t &sgg = d_split_slots[p * split_k + gg];
            if(sgg.fail) {
                if(!any_fail) {first_reason = sgg.fail_reason;}
                any_fail = 1;
                if(sgg.broken) {any_broken = 1;}
            }
        }
        if(any_fail) {
            if(d_fail_by_reason) {
                const int r = (first_reason > 0 && first_reason < GRAV_PACKET_FAIL_REASONS) ? first_reason : 0;
                Kokkos::atomic_fetch_add(&d_fail_by_reason[r], 1);
            }
            if(d_failed) {d_failed[p] = any_broken ? 4 : 1;}
            return 1;
        }
        int tot_inc = 0, tot_unship = 0;
        for(int gg = 0; gg < split_k; ++gg) {
            const gpu_grav_pbfs_split_slot_t &sgg = d_split_slots[p * split_k + gg];
            tot_inc    += sgg.note_inc;
            tot_unship += sgg.note_unship;
        }
        gpu_grav_note_commit(tot_inc, tot_unship);
        return 0;
    }

    KOKKOS_INLINE_FUNCTION int evaluate_record(int no, const gpu_grav_member_inputs_t &in,
                                               gpu_grav_member_sums_t &sums) const
    {
        grav_pair_src_t src;
        gpu_grav_src_payload_t pl;
        const int leaf = (no < ctx.treeParticleSlots) ? no : -1;
        if(leaf >= 0) {
            gpu_grav_load_leaf(ctx, no, in, sums.optional, src, pl);
        } else {
            gpu_grav_node_prelude_t nd;
            const gpu_grav_node_step_t step = gpu_grav_node_prelude<false>(ctx, no, nd);
            if(step != GPU_GRAV_NODE_DECIDE) {return 0;}
            Vec3<MyFloat> s_node; MyFloat mass_node; Vec3<double> dr; double r2;
            if(!gpu_grav_node_member_geometry(ctx, nd, in.open, s_node, mass_node, dr, r2)) {return 0;}
            gpu_grav_load_node(ctx, nd, in, sums.optional, src, pl, s_node, mass_node, dr, r2);
        }
        gpu_grav_evaluate_pair(ctx, in, sums.core, sums.pair, sums.optional, src, pl, leaf);
        return 1;
    }

    KOKKOS_INLINE_FUNCTION void operator()(const TeamMember &team) const
    {
        const int lr = team.league_rank();
        const int p  = MultiWg ? (lr / split_k) : lr;
        const int g  = MultiWg ? (lr % split_k) : 0;
        const int t  = team.team_rank();
        if(p >= n_cand) {return;}

        char *scratch = (char *) team.team_scratch(0).get_shmem(kPlanBytes);
        int *stack    = (int *) (scratch + kPlanStack);
        int *rec      = (int *) (scratch + kPlanRec);
        int *scan_rec = (int *) (scratch + kPlanScanRec);
        int *scan_nxt = (int *) (scratch + kPlanScanNxt);
        int *ctr      = (int *) (scratch + kPlanCtr);
        gpu_grav_member_inputs_t *m_in = (gpu_grav_member_inputs_t *) (scratch + kPlanMIn);
        int *ws_bcast = kUseWs ? (int *) (scratch + kPlanWsBcast) : nullptr;

        if(t == 0) {
#ifdef GIZMO_GRAV_S3_LEASE_ENABLED
            if constexpr (IsS3) {
                const GravS3TargetIn tgt = s3_targets[p];
                *m_in = tgt.in;
                m_in->open.alive = tgt.alive;
#ifdef PMGRID
                m_in->tgt.pm.shortrange_tab = ctx.pm.shortrange_tab;
#ifdef EVALPOTENTIAL
                m_in->tgt.pm.shortrange_pot_tab = ctx.pm.shortrange_pot_tab;
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
                m_in->tgt.pm.shortrange_tidal_tab = ctx.pm.shortrange_tidal_tab;
#endif
#endif
            } else
#endif
            {
                (void) gpu_grav_member_inputs_init(ctx, d_idx[p], *m_in);
            }
            stack[0] = ctx.treeBase;
            for(int c = 0; c < GRAV_PBFS_CTR_COUNT; ++c) {ctr[c] = 0;}
        }
        team.team_barrier();

        /* Keep member inputs in LDS throughout the walk (uniform broadcast across all TeamSize
         * lanes) to avoid ~64 VGPRs/lane of register pressure; only snapshot ptype for post-overlay fold. */
        const gpu_grav_member_inputs_t &in = *m_in;
        if(!in.open.alive) {
            if((!MultiWg || g == 0) && t == 0) {
#ifdef GIZMO_GRAV_S3_LEASE_ENABLED
                if constexpr (IsS3) {
                    GravS3ResultOut res{};
                    res.status = 0;
                    s3_results[p] = res;
                } else
#endif
                {
                    d_acc[p] = Vec3<double>{0, 0, 0};
                    d_ninter[p] = 0;
                    d_pot[p] = 0.0;
                    d_failed[p] = 0;
                }
            }
            return;
        }
        const int tgt_ptype = in.open.ptype;
        const bool is_star_tgt = (tgt_ptype == 5);

        gpu_grav_member_sums_t sums;
        gpu_grav_member_sums_init(sums);

        const struct gpu_gravity_tree_soa_t *soa = &ctx.tree_soa;
        const int treeBase = ctx.treeBase;
        const int treeParticleSlots = ctx.treeParticleSlots;
        const int pseudo_start = treeBase + ctx.maxNodes + ctx.maxForeignNodes;
        const int nnodes_cap = ctx.maxNodes + ctx.maxForeignNodes;
        const int nn_aux_cap = soa->nextnode_aux_size;

        /* Unified single-call-site adaptive-backpressure parallel stack-frontier state machine:
         * - Evaluates up to TeamSize nodes from the top of `stack[]` in parallel (full 256-lane
         *   saturation while `top <= SCAP - 8*TeamSize`), smoothly throttling pop width down to
         *   64 -> 8 -> 1 under deep/wide trees so octree stack usage stays bounded O(depth) with
         *   ZERO capacity overflows (`nocont == 0`).
         * - Wavefront-butterfly prefix scan + ballot reduces normal tiles from 20 -> 2 team barriers.
         * - Keeps evaluate_record() at a single call site (0 VGPR spills on gfx90a). */
        int bot = 0;
        int top = 1;
        int rec_n = 0;
        int failed = 0;
        int iters = 0;
        int n_pop = 0;
        bool write_pending = false;
        int prefix_tiles = 0;
        bool split_done = !MultiWg;
        const int split_target = MultiWg
            ? (((split_k * 4) < (GRAV_PBFS_SCAP / 2)) ? (split_k * 4) : (GRAV_PBFS_SCAP / 2))
            : 0;
        int my_action = 0, my_no = -1, my_next = -1, my_sib = -1;
        int rec_off = 0, nxt_off = 0, tile_rec_tot = 0, tile_nxt_tot = 0;
        int ws_donate_advisory = 0;
        int *const ws_pool = kUseWs && d_ws_pool ? (d_ws_pool + (size_t) p * (size_t) GRAV_PBFS_WS_POOL_CAP) : nullptr;
        gpu_grav_pbfs_ws_meta_t *const ws_meta = kUseWs && d_ws_meta ? (d_ws_meta + p) : nullptr;
        const bool ws_active = kUseWs && (ws_pool != nullptr) && (ws_meta != nullptr);

        while(!failed) {
            bool do_flush_now = false;
            bool done_after_flush = false;

            if(!write_pending) {
                if constexpr (kUseWs) {
                    if(ws_active && split_done && top == bot) {
                        bot = 0;
                        top = 0;
                        /* Immediate steal attempt while holding a working token. */
                        if(t == 0) {
                            int st_pos = 0, st_cnt = 0;
                            if(grav_pbfs_ws_load_acquire(&ws_meta->failed) != 0) {
                                st_cnt = -1;
                            } else {
                                const int t1 = grav_pbfs_ws_load_acquire(&ws_meta->tail);
                                const int h1 = grav_pbfs_ws_load_acquire(&ws_meta->head);
                                if(h1 < t1) {
                                    const int avail = t1 - h1;
                                    int want = avail / split_k;
                                    if(want < 1) {want = 1;}
                                    if(want > GRAV_PBFS_WS_STEAL_MAX) {want = GRAV_PBFS_WS_STEAL_MAX;}
                                    if(want > avail) {want = avail;}
                                    if(grav_pbfs_ws_cas_acqrel(&ws_meta->head, h1, h1 + want) == h1) {
                                        st_pos = h1;
                                        st_cnt = want;
                                    }
                                }
                            }
                            ws_bcast[1] = st_pos;
                            ws_bcast[2] = st_cnt;
                        }
                        team.team_barrier();
                        const int st_cnt = ws_bcast[2];
                        if(st_cnt < 0) {
                            /* A peer WG already latched a walk failure; abort cleanly without altering first_reason. */
                            break;
                        } else if(st_cnt > 0) {
                            const int st_pos = ws_bcast[1];
                            if(t < st_cnt) {
                                int nd;
                                do {nd = Kokkos::atomic_load(&ws_pool[st_pos + t]);} while(nd < 0);
                                stack[t] = nd;
                            }
                            bot = 0;
                            top = st_cnt;
                            team.team_barrier();
                        } else if(rec_n > 0) {
                            /* Flush accumulated records before entering idle wait. */
                            do_flush_now = true;
                            done_after_flush = false;
                        } else {
                            /* Barrier ensures all lanes finished reading ws_bcast[2] from the immediate-steal
                             * check before lane 0 overwrites ws_bcast[1..2] after idle polling. */
                            team.team_barrier();
                            /* Pool empty and rec_n == 0: wait for donated work, quiescence, or safety timeout. */
                            if(t == 0) {
                                grav_pbfs_ws_fetch_add_acqrel(&ws_meta->idle_state, 1);
                                int last_tail = grav_pbfs_ws_load_acquire(&ws_meta->tail);
                                int idle_polls = 0;
                                int got_pos = 0, got_cnt = 0;
                                while(true) {
                                    if(grav_pbfs_ws_load_acquire(&ws_meta->failed) != 0) {
                                        got_cnt = -1;
                                        break;
                                    }
                                    const int t1 = grav_pbfs_ws_load_acquire(&ws_meta->tail);
                                    const int h1 = grav_pbfs_ws_load_acquire(&ws_meta->head);
                                    if(t1 != last_tail) {
                                        last_tail = t1;
                                        idle_polls = 0;
                                    }
                                    if(h1 < t1) {
                                        /* Reacquire working token BEFORE claiming head so no observer sees quiescence while we claim. */
                                        grav_pbfs_ws_fetch_add_acqrel(&ws_meta->idle_state, -1);
                                        const int avail = t1 - h1;
                                        int want = avail / split_k;
                                        if(want < 1) {want = 1;}
                                        if(want > GRAV_PBFS_WS_STEAL_MAX) {want = GRAV_PBFS_WS_STEAL_MAX;}
                                        if(want > avail) {want = avail;}
                                        if(grav_pbfs_ws_cas_acqrel(&ws_meta->head, h1, h1 + want) == h1) {
                                            got_pos = h1;
                                            got_cnt = want;
                                            break;
                                        }
                                        grav_pbfs_ws_fetch_add_acqrel(&ws_meta->idle_state, 1);
                                        continue;
                                    }
                                    const int st = grav_pbfs_ws_load_acquire(&ws_meta->idle_state);
                                    const int quiesc = (st & 0xFFFF) + (st >> 16);
                                    if(quiesc >= split_k) {
                                        const int t2 = grav_pbfs_ws_load_acquire(&ws_meta->tail);
                                        if(t2 == t1) {
                                            got_cnt = -1;
                                            break;
                                        }
                                    }
                                    if(++idle_polls >= GRAV_PBFS_WS_MAX_IDLE_POLLS) {
                                        /* Atomically move from live waiter to permanently retired so working peers stop donating for us. */
                                        grav_pbfs_ws_fetch_add_acqrel(&ws_meta->idle_state, (1 << 16) - 1);
                                        got_cnt = -1;
                                        break;
                                    }
                                }
                                ws_bcast[1] = got_pos;
                                ws_bcast[2] = got_cnt;
                            }
                            team.team_barrier();
                            const int got_cnt = ws_bcast[2];
                            if(got_cnt < 0) {
                                break;
                            }
                            const int got_pos = ws_bcast[1];
                            if(t < got_cnt) {
                                int nd;
                                do {nd = Kokkos::atomic_load(&ws_pool[got_pos + t]);} while(nd < 0);
                                stack[t] = nd;
                            }
                            bot = 0;
                            top = got_cnt;
                            team.team_barrier();
                        }
                    }
                }
                if(!do_flush_now) {
                    const int live_chk = kUseWs ? (top - bot) : top;
                    if(live_chk == 0) {
                        if(rec_n > 0) {
                            do_flush_now = true;
                            done_after_flush = true;
                        } else {
                            break;
                        }
                    } else if(++iters > GRAV_PBFS_MAX_ITERS) {
                        if(t == 0) {latch_fail(ctr, GRAV_PACKET_FAIL_NO_CONTINUATION, /*broken=*/1);}
                        failed = 1;
                        break;
                    }
                }

                if(!do_flush_now) {
                    /* Reserve 7*DFS_RESERVE slots exclusively for 1-wide DFS descent so wide
                     * expansions never starve deep cores; clamp pop width smoothly in [1, TeamSize]. */
                    const int live_avail = kUseWs ? (top - bot) : top;
                    const int free_for_wide = GRAV_PBFS_SCAP - top - 7 * GRAV_PBFS_DFS_RESERVE;
                    int pop_limit = (free_for_wide > 0) ? (free_for_wide / 7) : 1;
                    if(pop_limit < 1) {pop_limit = 1;}
                    if(pop_limit > TeamSize) {pop_limit = TeamSize;}
                    n_pop = (live_avail < pop_limit) ? live_avail : pop_limit;
                    const int pop_base = top - n_pop;
                    if constexpr (kUseWs) {
                        /* Advisory donation check piggybacked onto the scan barrier below (zero extra barrier). */
                        if(t == 0) {
                            int adv = 0;
                            if(ws_active && split_done && (iters & 1) == 0) {
                                const int st = grav_pbfs_ws_load_relaxed(&ws_meta->idle_state);
                                const int waiters = st & 0xFFFF;
                                if(waiters > 0) {
                                    const int cur_t = grav_pbfs_ws_load_relaxed(&ws_meta->tail);
                                    const int cur_h = grav_pbfs_ws_load_relaxed(&ws_meta->head);
                                    const int lim = (waiters * GRAV_PBFS_WS_DONATE_MAX < GRAV_PBFS_WS_BACKLOG_CAP)
                                        ? (waiters * GRAV_PBFS_WS_DONATE_MAX) : GRAV_PBFS_WS_BACKLOG_CAP;
                                    if((cur_t - cur_h) < lim && cur_t < GRAV_PBFS_WS_POOL_CAP) {adv = 1;}
                                }
                            }
                            ws_bcast[0] = adv;
                        }
                    }

                    int my_rec = 0, my_nxt = 0;
                    int my_fail = 0;
                    my_action = 0; my_no = -1; my_next = -1; my_sib = -1;
                    if(t < n_pop) {
                        const int no = stack[pop_base + t];
                        if(no < 0 || (no >= treeParticleSlots && no < treeBase)) {
                            latch_fail(ctr, GRAV_PACKET_FAIL_MALFORMED_INDEX, /*broken=*/1);
                            my_fail = 1;
                        } else if(no >= pseudo_start) {
                            latch_fail(ctr, GRAV_PACKET_FAIL_PSEUDO);
                            my_fail = 1;
                        } else if(no < treeParticleSlots) {
                            if(gpu_grav_leaf_member_accepts(ctx, no, in.open)) {
                                my_action = 1; my_no = no; my_rec = 1;
                            }
                        } else {
                            const int idx = no - treeBase;
                            if(idx < 0 || idx >= nnodes_cap) {
                                latch_fail(ctr, GRAV_PACKET_FAIL_MALFORMED_INDEX, /*broken=*/1);
                                my_fail = 1;
                            } else {
                                gpu_grav_node_prelude_t nd;
                                const gpu_grav_node_step_t st = gpu_grav_node_prelude<true>(ctx, no, nd, is_star_tgt);
                                bool do_open = false;
                                if(st == GPU_GRAV_NODE_DESCEND) {
                                    do_open = true;
                                } else if(st == GPU_GRAV_NODE_DECIDE) {
                                    Vec3<MyFloat> s_n; MyFloat m_n; Vec3<double> dr; double r2;
                                    if(gpu_grav_node_member_geometry(ctx, nd, in.open, s_n, m_n, dr, r2)) {
                                        int note = GPU_GRAV_NOTE_NONE;
                                        const gravtree_open_t pred = gpu_grav_node_member_decide(ctx, nd, in.open, m_n, r2, note);
                                        if(note != GPU_GRAV_NOTE_NONE) {
                                            Kokkos::atomic_inc(&ctr[GRAV_PBFS_CTR_NOTE_INC]);
                                            if(note == GPU_GRAV_NOTE_UNSHIPPABLE) {Kokkos::atomic_inc(&ctr[GRAV_PBFS_CTR_NOTE_UNSHIP]);}
                                            if(note == GPU_GRAV_NOTE_TRUNCATED && (!MultiWg || split_done || g == 0)) {
                                                /* Shortfall ids are pure idempotent repair set members. */
                                                gpu_grav_record_shortfall_node(no);
                                                if constexpr (!IsS3) {
                                                    gpu_grav_record_shortfall_target(d_idx[p]);
                                                }
                                            }
                                        }
                                        if(pred == GRAV_OPEN_NODE) {
                                            do_open = true;
                                        } else if(pred == GRAV_ACCEPT_MULTIPOLE) {
                                            my_action = 1; my_no = no; my_rec = 1;
                                        }
                                    }
                                }
                                if(do_open) {
                                    int c = nd.nextnode;
                                    int hops = 0;
                                    bool chain_ok = true;
                                    /* Threaded child-chain traversal: check index equality c == nd.sibling FIRST. */
                                    while(c != nd.sibling) {
                                        if(++hops > GRAV_PBFS_MAX_HOPS) {
                                            latch_fail(ctr, GRAV_PACKET_FAIL_NO_CONTINUATION, /*broken=*/1);
                                            my_fail = 1; chain_ok = false; break;
                                        }
                                        if(c < 0 || (c >= treeParticleSlots && c < treeBase)) {
                                            latch_fail(ctr, GRAV_PACKET_FAIL_MALFORMED_INDEX, /*broken=*/1);
                                            my_fail = 1; chain_ok = false; break;
                                        }
                                        if(c >= pseudo_start) {
                                            latch_fail(ctr, GRAV_PACKET_FAIL_PSEUDO);
                                            my_fail = 1; chain_ok = false; break;
                                        }
                                        if(c < treeParticleSlots) {
                                            if(c >= nn_aux_cap) {
                                                latch_fail(ctr, GRAV_PACKET_FAIL_MALFORMED_INDEX, /*broken=*/1);
                                                my_fail = 1; chain_ok = false; break;
                                            }
                                            if(gpu_grav_leaf_member_accepts(ctx, c, in.open)) {my_rec++;}
                                            c = soa->nextnode_aux[c];
                                        } else {
                                            const int cidx = c - treeBase;
                                            if(cidx < 0 || cidx >= nnodes_cap) {
                                                latch_fail(ctr, GRAV_PACKET_FAIL_MALFORMED_INDEX, /*broken=*/1);
                                                my_fail = 1; chain_ok = false; break;
                                            }
                                            my_nxt++;
                                            c = soa->sibling[cidx];
                                        }
                                    }
                                    if(chain_ok && (my_rec > 0 || my_nxt > 0)) {
                                        my_action = 2; my_next = nd.nextnode; my_sib = nd.sibling;
                                    }
                                }
                            }
                        }
                    }

#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
                    {
                        const int kWarp  = warpSize;
                        const int kWaves = TeamSize / kWarp;
                        const int lane = t & (kWarp - 1);
                        const int wid  = t / kWarp;
                        int wr = my_rec;
                        int wn = my_nxt;
                        for(int off = 1; off < kWarp; off <<= 1) {
#if defined(__HIP_DEVICE_COMPILE__)
                            const int pr = __shfl_up(wr, off);
                            const int pn = __shfl_up(wn, off);
#else
                            const int pr = __shfl_up_sync(0xffffffffu, wr, off);
                            const int pn = __shfl_up_sync(0xffffffffu, wn, off);
#endif
                            if(lane >= off) {wr += pr; wn += pn;}
                        }
#if defined(__HIP_DEVICE_COMPILE__)
                        const bool w_fail = (__ballot(my_fail != 0) != 0ULL);
#else
                        const bool w_fail = (__ballot_sync(0xffffffffu, my_fail != 0) != 0u);
#endif
                        if(lane == kWarp - 1) {
                            scan_rec[wid] = wr;
                            scan_nxt[wid] = wn;
                            scan_nxt[kWaves + wid] = w_fail ? 1 : 0;
                        }
                        team.team_barrier();
                        int base_r = 0, base_n = 0, tot_r = 0, tot_n = 0, flg_or = 0;
                        for(int w = 0; w < kWaves; ++w) {
                            const int sr = scan_rec[w];
                            const int sn = scan_nxt[w];
                            flg_or |= scan_nxt[kWaves + w];
                            if(w < wid) {base_r += sr; base_n += sn;}
                            tot_r += sr;
                            tot_n += sn;
                        }
                        failed = (flg_or & 1);
                        tile_rec_tot = tot_r;
                        tile_nxt_tot = tot_n;
                        rec_off = base_r + wr - my_rec;
                        nxt_off = base_n + wn - my_nxt;
                        if(failed) {break;}
                    }
#else
                    scan_rec[t] = my_rec;
                    scan_nxt[t] = my_nxt;
                    team.team_barrier();
                    failed = ctr[GRAV_PBFS_CTR_FAIL];
                    team.team_barrier();
                    if(failed) {break;}

                    /* Deterministic inclusive prefix scan across all TeamSize lanes in LDS. */
                    for(int off = 1; off < TeamSize; off <<= 1) {
                        const int vr = (t >= off) ? scan_rec[t - off] : 0;
                        const int vn = (t >= off) ? scan_nxt[t - off] : 0;
                        team.team_barrier();
                        if(t >= off) {scan_rec[t] += vr; scan_nxt[t] += vn;}
                        team.team_barrier();
                    }
                    tile_rec_tot = scan_rec[TeamSize - 1];
                    tile_nxt_tot = scan_nxt[TeamSize - 1];
                    rec_off = (t > 0) ? scan_rec[t - 1] : 0;
                    nxt_off = (t > 0) ? scan_nxt[t - 1] : 0;
                    team.team_barrier();
#endif

                    /* Uniform capacity gate BEFORE writing anything to stack[] or rec[].
                     * All lanes evaluate identical registers (top, n_pop, tile_*_tot). */
                    if constexpr (kUseWs) {ws_donate_advisory = ws_bcast[0];}
                    if((top - n_pop) + tile_nxt_tot > GRAV_PBFS_SCAP || tile_rec_tot > GRAV_PBFS_RCAP) {
                        if(t == 0) {latch_fail(ctr, GRAV_PACKET_FAIL_NO_CONTINUATION);}
                        failed = 1;
                        break;
                    }

                    if(rec_n + tile_rec_tot > GRAV_PBFS_RCAP) {
                        /* Pre-write flush: flush existing rec[0..rec_n) first, then write this tile on next iteration. */
                        write_pending = true;
                        do_flush_now = true;
                    }
                }
            }

            if(!do_flush_now) {
                /* Deterministic write at exact scan offsets (zero atomics).
                 * All lanes have already passed team barriers since reading stack[top - n_pop .. top). */
                const int new_base = top - n_pop;
                if(my_action == 1) {
                    if(!MultiWg || split_done || g == 0) {rec[rec_n + rec_off] = my_no;}
                } else if(my_action == 2) {
                    int wr = rec_n + rec_off;
                    int wn = new_base + nxt_off;
                    int c = my_next;
                    while(c != my_sib) {
                        if(c < treeParticleSlots) {
                            if(gpu_grav_leaf_member_accepts(ctx, c, in.open)) {
                                if(!MultiWg || split_done || g == 0) {rec[wr++] = c;}
                            }
                            c = soa->nextnode_aux[c];
                        } else {
                            stack[wn++] = c;
                            c = soa->sibling[c - treeBase];
                        }
                    }
                }
                if(!MultiWg || split_done || g == 0) {rec_n += tile_rec_tot;}
                top = new_base + tile_nxt_tot;
                write_pending = false;
                team.team_barrier();

                if constexpr (MultiWg) {
                    if(!split_done) {
                        ++prefix_tiles;
                        if(top > 0 && (top >= split_target || prefix_tiles >= GRAV_PBFS_SPLIT_MAX_PREFIX_TILES)) {
                            if(t == 0) {
                                int dst = 0;
                                for(int idx = g; idx < top; idx += split_k) {
                                    stack[dst++] = stack[idx];
                                }
                                if(g > 0) {
                                    ctr[GRAV_PBFS_CTR_NOTE_INC] = 0;
                                    ctr[GRAV_PBFS_CTR_NOTE_UNSHIP] = 0;
                                }
                            }
                            top = (top > g) ? ((top - 1 - g) / split_k + 1) : 0;
                            if(g > 0) {rec_n = 0;}
                            split_done = true;
                            team.team_barrier();
                        }
                    }
                }

                if constexpr (kUseWs) {
                    /* Runs strictly after post-write barrier with !write_pending so stack[bot..top) is fully committed. */
                    if(ws_active && split_done) {
                        if(top == bot) {
                            bot = 0;
                            top = 0;
                        } else {
                            const int live_now = top - bot;
                            if(ws_donate_advisory && live_now >= GRAV_PBFS_WS_DONATE_MIN) {
                                if(t == 0) {
                                    int d_pos = 0, d_cnt = 0;
                                    const int st = grav_pbfs_ws_load_acquire(&ws_meta->idle_state);
                                    const int waiters = st & 0xFFFF;
                                    if(waiters > 0) {
                                        const int cur_t = grav_pbfs_ws_load_acquire(&ws_meta->tail);
                                        const int cur_h = grav_pbfs_ws_load_acquire(&ws_meta->head);
                                        const int lim = (waiters * GRAV_PBFS_WS_DONATE_MAX < GRAV_PBFS_WS_BACKLOG_CAP)
                                            ? (waiters * GRAV_PBFS_WS_DONATE_MAX) : GRAV_PBFS_WS_BACKLOG_CAP;
                                        if((cur_t - cur_h) < lim) {
                                            int want = live_now >> 1;
                                            if(want > GRAV_PBFS_WS_DONATE_MAX) {want = GRAV_PBFS_WS_DONATE_MAX;}
                                            if(want > 0 && cur_t + want <= GRAV_PBFS_WS_POOL_CAP) {
                                                if(grav_pbfs_ws_cas_acqrel(&ws_meta->tail, cur_t, cur_t + want) == cur_t) {
                                                    d_pos = cur_t;
                                                    d_cnt = want;
                                                }
                                            }
                                        }
                                    }
                                    ws_bcast[1] = d_pos;
                                    ws_bcast[2] = d_cnt;
                                }
                                team.team_barrier();
                                const int d_cnt = ws_bcast[2];
                                if(d_cnt > 0) {
                                    const int d_pos = ws_bcast[1];
                                    if(t < d_cnt) {
                                        Kokkos::atomic_store(&ws_pool[d_pos + t], stack[bot + t]);
                                    }
                                    Kokkos::memory_fence();
                                    bot += d_cnt;
                                    team.team_barrier();
                                }
                                /* When d_cnt == 0, live_now >= GRAV_PBFS_WS_DONATE_MIN > 0, so the next loop
                                 * iteration skips top == bot and passes a flush/scan barrier before reusing ws_bcast[1..2]. */
                            }
                            if(bot > 0 && (GRAV_PBFS_SCAP - top) < 7 * (GRAV_PBFS_DFS_RESERVE + TeamSize)) {
                                const int live_c = top - bot;
                                for(int off = 0; off < live_c; off += TeamSize) {
                                    const int v = (off + t < live_c) ? stack[bot + off + t] : 0;
                                    team.team_barrier();
                                    if(off + t < live_c) {stack[off + t] = v;}
                                    team.team_barrier();
                                }
                                top = live_c;
                                bot = 0;
                            }
                        }
                    }
                }

                if(rec_n >= GRAV_PBFS_FLUSH_THRESH) {do_flush_now = true;}
            }

            if(do_flush_now) {
                /* Single evaluate_record() call site for the entire kernel! */
                for(int r = t; r < rec_n; r += TeamSize) {
                    if(!evaluate_record(rec[r], in, sums)) {
                        latch_fail(ctr, GRAV_PACKET_FAIL_RECORD_UNUSABLE);
                        break;
                    }
                }
                team.team_barrier();
                failed = ctr[GRAV_PBFS_CTR_FAIL];
                team.team_barrier();
                rec_n = 0;
                if(failed || done_after_flush) {break;}
            }
        }

        if constexpr (kUseWs) {
            if(failed && ws_active && t == 0) {
                grav_pbfs_ws_store_release(&ws_meta->failed, 1);
            }
        }

        /* Transactional commit of import notes & shortfalls BEFORE overlaying LDS for fold.
         * m_in lives at plan.m_in (>= 32*sizeof(gpu_grav_member_sums_t)), completely disjoint
         * from the 32-slot fold overlay at offset 0 -> zero per-lane finish_in register copy. */
        static_assert(kPlanMIn >= 32ULL * sizeof(gpu_grav_member_sums_t),
                      "GpuGravPbfsWalk: post-walk fold overlay must remain disjoint from m_in");

        if constexpr (!MultiWg) {
            if(failed) {
                if(t == 0) {
                    if(d_fail_by_reason) {
                        const int r = ctr[GRAV_PBFS_CTR_FAIL_REASON];
                        Kokkos::atomic_fetch_add(&d_fail_by_reason[(r > 0 && r < GRAV_PACKET_FAIL_REASONS) ? r : 0], 1);
                    }
#ifdef GIZMO_GRAV_S3_LEASE_ENABLED
                    if constexpr (IsS3) {
                        /* status 2 = broken/malformed tree (host fallback only; never replay via unlimited flat DFS);
                         * status 1 = recoverable helper failure (donor replays via flat pass). */
                        s3_results[p].status = ctr[GRAV_PBFS_CTR_BROKEN] ? 2 : 1;
                    } else
#endif
                    if(d_failed) {d_failed[p] = ctr[GRAV_PBFS_CTR_BROKEN] ? 4 : 1;}
                }
                return;
            }
            if(t == 0) {
                gpu_grav_note_commit(ctr[GRAV_PBFS_CTR_NOTE_INC], ctr[GRAV_PBFS_CTR_NOTE_UNSHIP]);
            }
            team.team_barrier();
        } else {
            /* Copy ctr metadata out of LDS BEFORE overlaying partials at offset 0. */
            if(t == 0) {
                gpu_grav_pbfs_split_slot_t &sl = d_split_slots[p * split_k + g];
                if(failed) {
                    sl.fail        = 1;
                    sl.fail_reason = ctr[GRAV_PBFS_CTR_FAIL_REASON];
                    sl.broken      = ctr[GRAV_PBFS_CTR_BROKEN];
                    sl.note_inc    = 0;
                    sl.note_unship = 0;
                } else {
                    sl.fail        = 0;
                    sl.fail_reason = 0;
                    sl.broken      = 0;
                    if(g > 0 && !split_done) {
                        sl.note_inc    = 0;
                        sl.note_unship = 0;
                    } else {
                        sl.note_inc    = ctr[GRAV_PBFS_CTR_NOTE_INC];
                        sl.note_unship = ctr[GRAV_PBFS_CTR_NOTE_UNSHIP];
                    }
                }
            }
            team.team_barrier();
        }

        /* Deterministic ascending adjacent-pair fold overlaid at LDS offset 0 using 32 slots,
         * unified into a single loop so gpu_grav_member_sums_combine is inlined ONCE. */
        gpu_grav_member_sums_t *partials = (gpu_grav_member_sums_t *) scratch;
        if(!failed) {
            constexpr int kGroups = TeamSize / 64;
            const int my_grp = t >> 6;
            const int my_sub = t & 63;
            for(int phase = 0; phase <= kGroups; ++phase) {
                const bool is_leader_phase = (phase == kGroups);
                const int lim = is_leader_phase ? kGroups : 64;
                const int idx_in_phase = is_leader_phase ? my_grp : my_sub;
                const bool active = is_leader_phase ? (my_sub == 0) : (my_grp == phase);
                for(int stride = 1; stride < lim; stride <<= 1) {
                    const int span = stride << 1;
                    if(active && (idx_in_phase & (span - 1)) == stride) {
                        partials[idx_in_phase / span] = sums;
                    }
                    team.team_barrier();
                    if(active && (idx_in_phase & (span - 1)) == 0 && (idx_in_phase + stride) < lim) {
                        gpu_grav_member_sums_combine(sums, partials[idx_in_phase / span], tgt_ptype);
                    }
                    team.team_barrier();
                }
            }
        }

        if constexpr (!MultiWg) {
            if(t == 0) {
#ifdef GIZMO_GRAV_S3_LEASE_ENABLED
                if constexpr (IsS3) {
                    GravS3ResultOut &res = s3_results[p];
                    res.core = sums.core;
                    res.pair = sums.pair;
                    res.optional = sums.optional;
                    res.status = 0;
                } else
#endif
                {
                    Vec3<double> acc = Vec3<double>{0, 0, 0};
                    int ninter = 0;
                    double pot = 0.0;
                    gpu_grav_member_finish(ctx, *m_in, sums.core, sums.pair, sums.optional, acc, ninter, pot);
                    d_acc[p] = acc;
                    d_ninter[p] = ninter;
                    d_pot[p] = pot;
                    d_failed[p] = 0;
                }
            }
        } else if constexpr (kUseWs) {
            if(t == 0) {
                if(!failed) {
                    d_split_slots[p * split_k + g].sums = sums;
                }
                /* Release-acquire inter-WG handoff: flush slot/pool writes before atomic arrive;
                 * last-arriving lane 0 acquires peer writes immediately after observing final arrival
                 * and broadcasts is_last + used_tail before the team barrier. */
                Kokkos::memory_fence();
                const int arrived = Kokkos::atomic_fetch_add(&d_split_arrive[p], 1);
                const int is_last = (arrived == split_k - 1) ? 1 : 0;
                int used_tail = 0;
                if(is_last) {
                    Kokkos::memory_fence();
                    if(ws_active) {
                        used_tail = ws_meta->tail;
                        if(used_tail > GRAV_PBFS_WS_POOL_CAP) {used_tail = GRAV_PBFS_WS_POOL_CAP;}
                    }
                }
                ws_bcast[1] = used_tail;
                ws_bcast[3] = is_last;
            }
            team.team_barrier();
            if(!ws_bcast[3]) {return;}
            /* Ensure every lane's local cache observes all peer slot/pool stores prior to reading/resetting. */
            Kokkos::memory_fence();
            if(ws_active) {
                const int used_tail = ws_bcast[1];
                for(int k = t; k < used_tail; k += TeamSize) {ws_pool[k] = -1;}
                team.team_barrier();
            }
            /* Use ws_bcast[0] (disjoint from ws_bcast[3] used for is_last) to broadcast failure status. */
            if(t == 0) {
                const int any_fail = commit_split_meta(p);
                if(any_fail) {
                    if(ws_active) {
                        ws_meta->tail = 0;
                        ws_meta->head = 0;
                        ws_meta->idle_state = 0;
                        ws_meta->failed = 0;
                    }
                    d_split_arrive[p] = 0;
                }
                ws_bcast[0] = any_fail;
            }
            team.team_barrier();
            if(ws_bcast[0]) {return;}
            /* Parallel ascending tree-reduction across split_k <= 32 group sums in LDS partials[0..split_k-1]. */
            if(t < split_k) {
                sums = d_split_slots[p * split_k + t].sums;
            }
            for(int stride = 1; stride < split_k; stride <<= 1) {
                const int span = stride << 1;
                if(t < split_k && (t & (span - 1)) == stride) {
                    partials[t / span] = sums;
                }
                team.team_barrier();
                if(t < split_k && (t & (span - 1)) == 0 && (t + stride) < split_k) {
                    gpu_grav_member_sums_combine(sums, partials[t / span], tgt_ptype);
                }
                team.team_barrier();
            }
            if(t == 0) {
                Vec3<double> acc = Vec3<double>{0, 0, 0};
                int ninter = 0;
                double pot = 0.0;
                gpu_grav_member_finish(ctx, *m_in, sums.core, sums.pair, sums.optional,
                                       acc, ninter, pot);
                d_acc[p] = acc;
                d_ninter[p] = ninter;
                d_pot[p] = pot;
                d_failed[p] = 0;
                if(ws_active) {
                    ws_meta->tail = 0;
                    ws_meta->head = 0;
                    ws_meta->idle_state = 0;
                    ws_meta->failed = 0;
                }
                d_split_arrive[p] = 0;
            }
        } else {
            if(t == 0) {
                if(!failed) {
                    d_split_slots[p * split_k + g].sums = sums;
                }
                /* Release-acquire inter-WG handoff: flush slot writes to L2 before atomic arrive;
                 * last-arriving WG invalidates L1 before folding slots 0..split_k-1 in deterministic order. */
                Kokkos::memory_fence();
                const int arrived = Kokkos::atomic_fetch_add(&d_split_arrive[p], 1);
                if(arrived == split_k - 1) {
                    Kokkos::memory_fence();
                    if(!commit_split_meta(p)) {
                        /* Fold all K group sums in deterministic ascending order into LDS partials[0]
                         * (disjoint from *m_in at kPlanMIn -> zero stack copy of gpu_grav_member_sums_t). */
                        partials[0] = d_split_slots[p * split_k + 0].sums;
                        for(int gg = 1; gg < split_k; ++gg) {
                            gpu_grav_member_sums_combine(partials[0], d_split_slots[p * split_k + gg].sums, tgt_ptype);
                        }
                        Vec3<double> acc = Vec3<double>{0, 0, 0};
                        int ninter = 0;
                        double pot = 0.0;
                        gpu_grav_member_finish(ctx, *m_in, partials[0].core, partials[0].pair, partials[0].optional,
                                               acc, ninter, pot);
                        d_acc[p] = acc;
                        d_ninter[p] = ninter;
                        d_pot[p] = pot;
                        d_failed[p] = 0;
                    }
                    d_split_arrive[p] = 0;
                }
            }
        }
    }
};

template <int TeamSize, bool MultiWg = false>
static int gpu_gravtree_walk_pbfs_as(const gpu_grav_walk_ctx_t &ctx, const int *d_idx, int n_cand,
                                     Vec3<double> *d_acc, int *d_ninter, double *d_pot, int *d_failed,
                                     int *d_fail_by_reason, const char *kernel_name,
                                     struct gpu_grav_packet_shape_t *shape_out, int split_k = 1,
                                     bool fence_after = true)
{
    GpuGravPbfsWalk<TeamSize, MultiWg, false> f;
    f.ctx = ctx; f.d_idx = d_idx; f.n_cand = n_cand;
    f.d_acc = d_acc; f.d_ninter = d_ninter; f.d_pot = d_pot;
    f.d_failed = d_failed; f.d_fail_by_reason = d_fail_by_reason;
    f.split_k = MultiWg ? split_k : 1;
    f.d_split_slots  = MultiWg ? g_pbfs_split_slots  : nullptr;
    f.d_split_arrive = MultiWg ? g_pbfs_split_arrive : nullptr;
    constexpr bool use_ws_pool = (MultiWg && TeamSize == 256);
    if constexpr (use_ws_pool) {
        if(!gpu_grav_pbfs_ws_ensure()) {return 1;}
    }
    f.d_ws_pool      = use_ws_pool ? g_pbfs_ws_pool : nullptr;
    f.d_ws_meta      = use_ws_pool ? g_pbfs_ws_meta : nullptr;
    const size_t sbytes = GpuGravPbfsWalk<TeamSize, MultiWg, false>::plan.bytes;
    if(gpu_grav_walk_team_size_max<TeamSize>(f, sbytes) < TeamSize) {return 1;}
    const int league = MultiWg ? (n_cand * split_k) : n_cand;
    if(gpu_grav_walk_team_launch<TeamSize>(kernel_name, league, TeamSize, sbytes, f, 0, fence_after) != 0) {
        if constexpr (MultiWg) {g_pbfs_split_arrive_dirty = true;}
        if(use_ws_pool) {g_pbfs_ws_dirty = true;}
        return 1;
    }
    if constexpr (MultiWg) {
        /* gpu_grav_walk_team_launch returns 0 even if gizmo_gpu_check_last_error latched a controlled stop;
         * mark arrive/work-stealing state dirty so any subsequent launch re-initializes cleanly. */
        if(gizmo_controlled_stop_local_reason() != NULL) {
            g_pbfs_split_arrive_dirty = true;
            if(use_ws_pool) {g_pbfs_ws_dirty = true;}
        }
    }
    if(shape_out) {
        shape_out->mode = (int) GRAV_SCHED_COOPERATIVE;
        shape_out->team = TeamSize; shape_out->q_dev = 1;
        shape_out->n_walkers = TeamSize * (MultiWg ? split_k : 1); shape_out->frontier = GRAV_PBFS_SCAP;
        shape_out->chunk = GRAV_PBFS_RCAP; shape_out->steps_per_round = 1;
        shape_out->row_requested = 0; shape_out->row_effective = 0;
        shape_out->scratch_bytes = (long long) sbytes;
    }
    return 0;
}

static int gpu_gravtree_walk_pbfs_single_wg(const gpu_grav_walk_ctx_t &ctx, const int *d_idx, int n_cand,
                                            Vec3<double> *d_acc, int *d_ninter, double *d_pot, int *d_failed,
                                            int *d_fail_by_reason, struct gpu_grav_packet_shape_t *shape_out,
                                            bool fence_after = true)
{
    if(gpu_gravtree_walk_pbfs_as<256, false>(ctx, d_idx, n_cand, d_acc, d_ninter, d_pot, d_failed,
                                             d_fail_by_reason, "gravtree_walk_pbfs_256", shape_out, 1, fence_after) == 0) {return 0;}
    if(gpu_gravtree_walk_pbfs_as<128, false>(ctx, d_idx, n_cand, d_acc, d_ninter, d_pot, d_failed,
                                             d_fail_by_reason, "gravtree_walk_pbfs_128", shape_out, 1, fence_after) == 0) {return 0;}
    return gpu_gravtree_walk_pbfs_as<64, false>(ctx, d_idx, n_cand, d_acc, d_ninter, d_pot, d_failed,
                                                d_fail_by_reason, "gravtree_walk_pbfs_64", shape_out, 1, fence_after);
}

static int gpu_gravtree_walk_pbfs(const gpu_grav_walk_ctx_t &ctx, const int *d_idx, int n_cand,
                                  Vec3<double> *d_acc, int *d_ninter, double *d_pot, int *d_failed,
                                  int *d_fail_by_reason, bool fence_after = true)
{
    const int split_k = gpu_grav_pbfs_choose_split_k(n_cand);
    if(split_k > 1 && gpu_grav_pbfs_split_ensure()) {
        if(gpu_gravtree_walk_pbfs_as<256, true>(ctx, d_idx, n_cand, d_acc, d_ninter, d_pot, d_failed,
                                                d_fail_by_reason, "gravtree_walk_pbfs_mwg_256",
                                                &g_packet_shape, split_k, fence_after) == 0) {return 0;}
        if((!g_pbfs_split_arrive_dirty || gpu_grav_pbfs_split_ensure()) &&
           gpu_gravtree_walk_pbfs_as<128, true>(ctx, d_idx, n_cand, d_acc, d_ninter, d_pot, d_failed,
                                                d_fail_by_reason, "gravtree_walk_pbfs_mwg_128",
                                                &g_packet_shape, split_k, fence_after) == 0) {return 0;}
    }
    return gpu_gravtree_walk_pbfs_single_wg(ctx, d_idx, n_cand, d_acc, d_ninter, d_pot, d_failed,
                                            d_fail_by_reason, &g_packet_shape, fence_after);
}

/* Single source of truth for single-target PBFS eligibility (shared by primary and S3
 * donor/helper walk mode selection). On HIP, partial-step sparse active lists up to two
 * lane-waves (clamped at 8192) suffer Q=8 packet bounding-box bloat and lower wave
 * occupancy under T=64 GravPacketMaskedTeamPolicy, so keep them on single-target PBFS. */
static inline bool gpu_grav_use_pbfs_for_count(int n_cand)
{
    if(gizmo_gpu_default_space_is_host() || n_cand <= 0) {return false;}
#if defined(KOKKOS_ENABLE_HIP)
    constexpr int pbfs_cap = 8192;
    constexpr long long pbfs_wave_mult = 2LL;
#else
    constexpr int pbfs_cap = 256;
    constexpr long long pbfs_wave_mult = 1LL;
#endif
    return (n_cand <= pbfs_cap) &&
           ((long long) n_cand * GRAV_COOP_MAX_LANES_PER_TARGET <= pbfs_wave_mult * gizmo_gpu_lane_count());
}

/* Where every target can be given a whole team, the team evaluates each member's records over
 * several lanes; elsewhere each member has one thread.  The two are separate kernels so that each
 * is compiled for the evaluation it does (GravPacketMaskedTeamPolicy says why). */
static int gpu_gravtree_walk_packets(const gpu_grav_walk_ctx_t &ctx, const int *d_idx, int n_cand,
                                     Vec3<double> *d_acc, int *d_ninter, double *d_pot, int *d_failed,
                                     int *d_fail_by_reason, bool fence_after = true)
{
    if(gpu_grav_coop_first_row(n_cand) >= 0) {
        if(gpu_grav_use_pbfs_for_count(n_cand)) {
            if(gpu_gravtree_walk_pbfs(ctx, d_idx, n_cand, d_acc, d_ninter, d_pot, d_failed,
                                      d_fail_by_reason, fence_after) == 0) {
                return 0;
            }
            if(n_cand <= 1024 &&
               (long long) n_cand * GRAV_COOP_MAX_LANES_PER_TARGET <= gizmo_gpu_lane_count() &&
               gpu_gravtree_walk_packets_as<GravPacketSingleTeamPolicy>(ctx, d_idx, n_cand, d_acc, d_ninter, d_pot, d_failed,
                                                                        d_fail_by_reason, "gravtree_walk_packets_single", fence_after) == 0) {
                return 0;
            }
        }
        if(gpu_gravtree_walk_packets_as<GravPacketMaskedTeamPolicy>(ctx, d_idx, n_cand, d_acc, d_ninter, d_pot, d_failed,
                                                                    d_fail_by_reason, "gravtree_walk_packets_team", fence_after) == 0) {
            return 0;
        }
    }
    return gpu_gravtree_walk_packets_as<GravPacketMaskedPolicy>(ctx, d_idx, n_cand, d_acc, d_ninter, d_pot, d_failed,
                                                                d_fail_by_reason, "gravtree_walk_packets", fence_after);
}

#ifdef PMGRID
/* SharedSpace mirrors of the PM short-range lookup tables. Seeded once and kept
 * for the run: force_treeallocate() rebuilds the host tables from
 * u = 3.0/NTAB*(i+0.5) via erfc/exp, a pure function of the table index, so
 * every rebuild writes identical values and the device copy never goes stale.
 * Same acquire-once shape as gpu_ewald_tables_acquire() below. */
static float *g_d_shortrange_tab       = NULL;
static float *g_d_shortrange_pot_tab   = NULL;
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
static float *g_d_shortrange_tidal_tab = NULL;
#endif
static int    g_shortrange_tables_ready = 0;

static int gpu_shortrange_tables_acquire(void)
{
    if(g_shortrange_tables_ready) return 0;
    const size_t sz = GIZMO_GPU_GRAVTREE_NTAB * sizeof(float);
    g_d_shortrange_tab = (float *) gizmo_gpu_alloc_shared(sz, "gravity_walk");
    g_d_shortrange_pot_tab = (float *) gizmo_gpu_alloc_shared(sz, "gravity_walk");
    if(!g_d_shortrange_tab || !g_d_shortrange_pot_tab) {
        printf("gpu_shortrange_tables_acquire: shortrange table alloc failed\n");
        endrun(913205);
        return 1;   /* soft bad-stop: caller drains without walking */
    }
    memcpy(g_d_shortrange_tab,     shortrange_table,           sz);
    memcpy(g_d_shortrange_pot_tab, shortrange_table_potential, sz);
    gizmo_gpu_place_shared(g_d_shortrange_tab,     sz, GPU_TREE_STORAGE_PLACEMENT, "grav_shortrange_tab");
    gizmo_gpu_place_shared(g_d_shortrange_pot_tab, sz, GPU_TREE_STORAGE_PLACEMENT, "grav_shortrange_pot_tab");
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
    g_d_shortrange_tidal_tab = (float *) gizmo_gpu_alloc_shared(sz, "gravity_walk");
    if(!g_d_shortrange_tidal_tab) {
        printf("gpu_shortrange_tables_acquire: shortrange tidal table alloc failed\n");
        endrun(913206);
        return 1;
    }
    memcpy(g_d_shortrange_tidal_tab, shortrange_table_tidal, sz);
    gizmo_gpu_place_shared(g_d_shortrange_tidal_tab, sz, GPU_TREE_STORAGE_PLACEMENT, "grav_shortrange_tidal_tab");
#endif
    g_shortrange_tables_ready = 1;
    return 0;
}
#endif

/* Fused per-call scratch for the gravity walks.
 *
 * Both walks need several per-target arrays for the duration of one call.
 * Allocated separately, each array costs its own device allocation, free and
 * page advice on every call; carved from one block they cost a single set.
 * The lifetime is unchanged: the block is acquired at the top of the walk and
 * released before it returns.
 *
 * This plan is the only place the sizes and offsets are computed, so the
 * allocation size and the carved pointers cannot drift apart. Each offset is
 * aligned explicitly for its element type rather than relying on the field
 * order. `with_potential_and_interactions` selects the primary walk's full
 * set; the Ewald correction walk needs only the target index, the failure
 * flag and the acceleration. */
/* Offset value for a member this plan does not carry. */
#define GRAV_WALK_SCRATCH_ABSENT ((size_t) -1)

struct grav_walk_scratch_plan
{
    size_t bytes;
    size_t acc, pot, idx, failed, ninter;
    size_t fail_by_reason;   /* [GRAV_PACKET_FAIL_REASONS], written by the engine's team leaders */
    size_t strag_count;      /* [1] int: flat-walk targets that hit the per-target step cap */
    size_t time_fault;       /* [1] gpu_grav_time_fault_t: sources found ahead of the walk time */
};

static inline size_t grav_walk_scratch_align(size_t offset, size_t alignment)
{
    return ((offset + alignment - 1) / alignment) * alignment;
}

static struct grav_walk_scratch_plan
grav_walk_scratch_plan_for(int num_targets, int with_potential_and_interactions)
{
    struct grav_walk_scratch_plan plan;
    const size_t n = (size_t) num_targets;
    size_t offset = 0;

    offset = grav_walk_scratch_align(offset, alignof(Vec3<double>));
    plan.acc = offset;  offset += n * sizeof(Vec3<double>);

    /* Poison, not 0: zero is the valid offset of `acc`, so an absent member
     * carved by mistake would alias the acceleration array silently. */
    plan.pot = plan.ninter = GRAV_WALK_SCRATCH_ABSENT;
    if(with_potential_and_interactions) {
        offset = grav_walk_scratch_align(offset, alignof(double));
        plan.pot = offset;  offset += n * sizeof(double);
    }
    offset = grav_walk_scratch_align(offset, alignof(int));
    plan.idx = offset;  offset += n * sizeof(int);
    offset = grav_walk_scratch_align(offset, alignof(int));
    plan.failed = offset;  offset += n * sizeof(int);
    if(with_potential_and_interactions) {
        offset = grav_walk_scratch_align(offset, alignof(int));
        plan.ninter = offset;  offset += n * sizeof(int);
    }
    /* Not per target: one tally for the whole launch, carved from the same block so it needs no
     * allocation of its own and is host-readable the moment the kernel has been waited on. */
    offset = grav_walk_scratch_align(offset, alignof(int));
    plan.fail_by_reason = offset;  offset += (size_t) GRAV_PACKET_FAIL_REASONS * sizeof(int);
    offset = grav_walk_scratch_align(offset, alignof(int));
    plan.strag_count = offset;     offset += sizeof(int);
    offset = grav_walk_scratch_align(offset, alignof(struct gpu_grav_time_fault_t));
    plan.time_fault = offset;  offset += sizeof(struct gpu_grav_time_fault_t);
    plan.bytes = offset;
    return plan;
}

/* Flat-walk straggler step cap: targets exceeding this many tree-loop steps (~10x normal Step-0
 * interaction work) abort cleanly before gpu_grav_member_finish() and are handed off to 64-thread
 * cooperative teams so a handful of collapsed-core targets cannot stall an entire rank in flat mode. */
static constexpr int GRAV_FLAT_STRAGGLER_STEP_CAP = 8192;

/* Run one flat single-target walk pass (team-scratch form when GRAV_PAIR_HAS_OPTIONAL_ACC is set on
 * a GPU backend, otherwise RangePolicy). filter_status == 0 runs all candidates; > 0 runs only
 * candidates with d_failed[a] == filter_status. max_steps > 0 enables straggler handoff. */
static void gpu_gravtree_run_flat_pass(const gpu_grav_walk_ctx_t &ctx, const int *d_idx, const int *d_pos,
                                       int num_active, int filter_status, int max_steps,
                                       Vec3<double> *d_acc, int *d_ninter, double *d_pot, int *d_failed,
                                       int *d_strag_count,
                                       int *flat_team_out, int *flat_team_max_out, long long *flat_team_scratch_out)
{
    int flat_team = 0, flat_team_max = -1; long long flat_team_scratch = 0;
#ifdef GRAV_PAIR_HAS_OPTIONAL_ACC
    if(!gizmo_gpu_default_space_is_host()) {
        flat_team = gpu_gravtree_walk_flat_teams(ctx, d_idx, d_pos, num_active, filter_status, max_steps,
                                                 d_acc, d_ninter, d_pot, d_failed, d_strag_count, flat_team_max);
        flat_team_scratch = (long long) GRAV_FLAT_TEAM_SIZE * (long long) sizeof(grav_pair_optional_acc_t);
    }
#endif
    if(flat_team_out)         {*flat_team_out = flat_team;}
    if(flat_team_max_out)     {*flat_team_max_out = flat_team_max;}
    if(flat_team_scratch_out) {*flat_team_scratch_out = flat_team_scratch;}
    if(flat_team == 0) {
        /* Dynamic schedule, one target per iteration: per-target walk cost varies by orders of magnitude between dense and
           sparse regions (more so for the targets left after the packet walk), so on the OpenMP backend a static split of
           Peano-ordered targets leaves most threads waiting on the ones holding dense blocks. Chunk 1 also keeps every thread
           busy at small num_active, and is what nvc++ builds get whatever chunk is set (Kokkos omits the chunk from the
           pragma there). The CUDA and HIP backends ignore both the schedule and the chunk. */
        GravWalkRangePolicy walk_policy(0, num_active, Kokkos::ChunkSize(1));
        Kokkos::parallel_for("gravtree_walk_primary", walk_policy, KOKKOS_LAMBDA(int k) {
            const int a = d_pos ? d_pos[k] : k;
            if(filter_status && d_failed[a] != filter_status) {return;}
            const int target = d_idx[a];
            Vec3<double> acc;
            int ninter;
            double pot;
            grav_pair_optional_acc_t pair;
            const int ok = gpu_gravtree_walk_one(ctx, target, pair, acc, ninter, pot, max_steps);
            if(ok == 1) {
                d_acc[a] = acc;
                d_ninter[a] = ninter;
                d_pot[a] = pot;
                d_failed[a] = 0;
            } else if(ok < 0) {
                d_failed[a] = 2;   /* straggler: exceeded step cap; hand off to cooperative teams */
                if(d_strag_count) {Kokkos::atomic_inc(d_strag_count);}
            } else {
                d_failed[a] = 1;   /* met a pseudo-particle */
            }
        });
        Kokkos::fence();
        gizmo_gpu_check_last_error("gravtree_walk_primary", num_active);
    }
}

/* ============================================================================
 * OTH-08 S3: Same-Node GPU Gravity Work Leases (HIP / CUDA IPC, Zero Migration)
 *
 * On imbalanced gravity calls (max_act >= 4096 && max_act > 1.35 * node_mean),
 * heavily loaded donor ranks lease disjoint contiguous tail slices of their
 * native flat walk to light/idle sibling GCDs on the same node via 2 persistent
 * raw-device (gizmo_gpu_alloc_mpi_direct) IPC slabs:
 *   - Handle 0 (tree_buf): [SlabA | SlabB | SlabC | Nextnode | leaf_pack]
 *   - Handle 1 (io_buf):   [GravS3TargetIn[n_leased] | GravS3ResultOut[n_leased]]
 * Helpers execute the exact same gpu_gravtree_walk_loop() on donor's tree/LET/
 * leaf_pack, copy compact results back to donor's io_buf, and donor commits in
 * native order via gpu_grav_member_finish() + native straggler/host replay.
 * ========================================================================== */
#ifdef GIZMO_GRAV_S3_LEASE_ENABLED

#if defined(__HIPCC__) && defined(KOKKOS_ENABLE_HIP)
using GravIpcHandle_t = hipIpcMemHandle_t;
static inline bool grav_ipc_get_handle(GravIpcHandle_t *h, void *ptr)
{
    if(hipIpcGetMemHandle(h, ptr) == hipSuccess) {return true;}
    (void) hipGetLastError();
    return false;
}
static inline bool grav_ipc_open_handle(void **out, const GravIpcHandle_t &h)
{
    if(hipIpcOpenMemHandle(out, h, hipIpcMemLazyEnablePeerAccess) == hipSuccess && *out != nullptr) {return true;}
    (void) hipGetLastError();
    *out = nullptr;
    return false;
}
static inline void *grav_s3_alloc_raw_ipc(size_t bytes, const char *label)
{
    return gizmo_gpu_alloc_mpi_direct(bytes, label);
}
static inline void grav_s3_free_raw_ipc(void *ptr)
{
    if(ptr) {gizmo_gpu_free_mpi_direct(ptr);}
}
static inline bool grav_ipc_close_handle(void *ptr)
{
    if(!ptr) {return true;}
    if(hipIpcCloseMemHandle(ptr) == hipSuccess) {return true;}
    (void) hipGetLastError();
    return false;
}
#elif defined(__CUDACC__) && defined(KOKKOS_ENABLE_CUDA)
using GravIpcHandle_t = cudaIpcMemHandle_t;
static inline void *grav_s3_alloc_raw_ipc(size_t bytes, const char * /*label*/)
{
    void *p = nullptr;
    if(cudaMalloc(&p, bytes) == cudaSuccess) {return p;}
    (void) cudaGetLastError();
    return nullptr;
}
static inline void grav_s3_free_raw_ipc(void *ptr)
{
    if(ptr && cudaFree(ptr) != cudaSuccess) {(void) cudaGetLastError();}
}
static inline bool grav_ipc_get_handle(GravIpcHandle_t *h, void *ptr)
{
    if(cudaIpcGetMemHandle(h, ptr) == cudaSuccess) {return true;}
    (void) cudaGetLastError();
    return false;
}
static inline bool grav_ipc_open_handle(void **out, const GravIpcHandle_t &h)
{
    if(cudaIpcOpenMemHandle(out, h, cudaIpcMemLazyEnablePeerAccess) == cudaSuccess && *out != nullptr) {return true;}
    (void) cudaGetLastError();
    *out = nullptr;
    return false;
}
static inline bool grav_ipc_close_handle(void *ptr)
{
    if(!ptr) {return true;}
    if(cudaIpcCloseMemHandle(ptr) == cudaSuccess) {return true;}
    (void) cudaGetLastError();
    return false;
}
#endif

static constexpr int       GRAV_S3_MAX_NODE_RANKS = 32;
static constexpr int       GRAV_S3_MAX_IPC_SLOTS  = 7; /* 0=tree/aux, 1=io, 2=walk, 3=build, 4=foreign, 5=leaf_pack, 6=src_slab */
static constexpr int       GRAV_S3_MAX_HELPERS_PER_DONOR = 4; /* avoid XGMI/HBM pileups on donor raw-IPC slabs */
static constexpr int       GRAV_S3_MIN_DONOR_ACT  = 128;
static constexpr int       GRAV_S3_MIN_SLICE_ACT  = 32;
static constexpr long long GRAV_S3_MIN_DONOR_WORK = 1500000LL; /* uncalibrated/cold staging floor */
static constexpr long long GRAV_S3_MIN_DONOR_WORK_WARM = 80000LL; /* warm or calibrated direct-IPC floor */
static constexpr long long GRAV_S3_MIN_EXCESS_WORK = 800000LL; /* uncalibrated/cold staging excess */
static constexpr long long GRAV_S3_MIN_EXCESS_WORK_WARM = 40000LL; /* warm or calibrated direct-IPC excess */
static constexpr long long GRAV_S3_MIN_SLICE_WORK = 350000LL;  /* uncalibrated/cold staging slice */
static constexpr long long GRAV_S3_MIN_SLICE_WORK_WARM = 25000LL; /* warm or calibrated direct-IPC slice */
static constexpr int       GRAV_S3_TAG_READY      = 7101;
static constexpr int       GRAV_S3_TAG_DONE       = 7102;

struct GravS3SlicePlanPin {
    int       ok;
    int       kept_n;
    int       assigned;
    int       _pad;
    long long kept_work;
    int       slice_offset[GRAV_S3_MAX_NODE_RANKS];
    int       slice_len[GRAV_S3_MAX_NODE_RANKS];
};

struct GravS3SliceCapTable {
    int       n_helpers;
    long long planned_total_lease_work;
    long long cap_work[GRAV_S3_MAX_NODE_RANKS];
};

struct GravS3OfferMsg {
    long long est_work;
    long long min_donor_work;
    long long min_excess_work;
    long long min_slice_work;
    int       n_active;
    int       eligible;
    int       can_donor;
    int       warm_predicted;
    int       has_retired;
    int       close_failed;
    double    prep_work;    /* estimated prep duration in owner work units (prefetch + fixed + bytes/BW) */
    double    result_work;  /* measured commit duration in owner work units */
    double    helper_eff;   /* bit-identical EWMA XGMI helper throughput ratio carried from donor */
    double    sec_per_work; /* rank EWMA walk seconds per work unit (0 if uncalibrated) */
    uint64_t  live_gen[GRAV_S3_MAX_IPC_SLOTS]; /* 0=aux, 1=io, 2=walk, 3=build, 4=foreign, 5=leaf_pack, 6=src_slab */
};

struct GravS3ReadyMsg {
    int             ok;
    int             direct_ipc;    /* 1: slots 2..6 are direct zero-copy raw-IPC slabs; 0: packed in slot 0 */
    int             donor_node_rank;
    int             slice_offset;  /* offset in io_buf [0..n_leased) */
    int             slice_len;
    int             max_steps;
    int             walk_mode;     /* 0=flat, 1=coop single-team, 2=coop masked-team (matches unleased full-rank schedule) */
    int             treeBase;
    int             treeParticleSlots;
    int             maxNodes;
    int             maxForeignNodes;
    int             nnodes;
    int             suns_cap;
    int             foreign_cap;
    int             leaf_pack_count;
    int             is_first_step;
    integertime     ti;
    double          pm_rcut;
    double          pm_rcut2;
    double          pm_asmthfac;
    size_t          off_walk;
    size_t          off_build;
    size_t          off_foreign;
    size_t          off_node_nextnode;
    size_t          off_nextnode;
    size_t          off_leaf_pack;
#ifdef RT_USE_GRAVTREE
    size_t          off_rt_lum;
#ifdef CHIMES_STELLAR_FLUXES
    size_t          off_rt_g0;
    size_t          off_rt_ion;
#endif
#endif
#ifdef SINK_PHOTONMOMENTUM
    size_t          off_bh_lum;
    size_t          off_bh_angle;
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    size_t          off_cr_inject;
    double          cr_t_max_cr;
#endif
    size_t          off_io_results;
    uint64_t        gen[GRAV_S3_MAX_IPC_SLOTS];
    GravIpcHandle_t handles[GRAV_S3_MAX_IPC_SLOTS];
};

struct GravS3DoneMsg {
    int ok;
    int n_strag;
    int had_fault_or_shortfall;
    int _pad;
    double help_s;
};

enum GravS3Role { S3_ROLE_NONE = 0, S3_ROLE_DONOR = 1, S3_ROLE_HELPER = 2 };

struct GravS3PeerCacheEntry {
    void    *ptr[GRAV_S3_MAX_IPC_SLOTS];
    uint64_t gen[GRAV_S3_MAX_IPC_SLOTS];
};

struct GravS3DonorHelperSlot {
    int       helper_node_rank;
    long long planned_cap_work;
    int       slice_offset;
    int       slice_len;
};

struct GravS3TreeCacheStamp {
    bool        valid;
    long        treebuild_gen;
    uint64_t    foreign_mut_gen;
    uint64_t    local_static_mut_gen;
    uint64_t    nextnode_mut_gen;
    uint64_t    tree_buf_gen;
    const void *walk_slab;
    const void *foreign_slab;
    const void *tree_buf;
    int         nnodes;
    int         suns_cap;
    int         foreign_cap;
    int         max_nodes;
    int         n_local_copied;
    int         n_foreign_copied;
    int         tree_particle_slots;
    size_t      off_walk;
    size_t      off_foreign;
    size_t      off_node_nextnode;
    size_t      off_nextnode;
};

struct GravS3State {
    GravS3Role role;
    int        ready_sent;
    int        assigned_donor;
    int        n_helpers;
    long long  planned_total_lease_work;
    GravS3DonorHelperSlot helpers[GRAV_S3_MAX_NODE_RANKS];

    /* In-flight donor state between donor_launch() and donor_collect() */
    GravS3ReadyMsg active_ready_msgs[GRAV_S3_MAX_NODE_RANKS];
    GravS3DoneMsg  active_done_msgs[GRAV_S3_MAX_NODE_RANKS];
    MPI_Request    active_send_reqs[GRAV_S3_MAX_NODE_RANKS];
    MPI_Request    active_recv_reqs[GRAV_S3_MAX_NODE_RANKS];
    int            active_n_recv;
    int            active_assigned;
    int            active_walk_mode;
    int            active_warm_predicted;
    int            active_direct_ipc;
    unsigned int   active_prefetched_mask;
    int            active_forced_lp;
    int            active_forced_lp_npart;
    int            active_dev_sliced;
    size_t         active_off_io_results;
    size_t         active_copied_bytes;
    long long      active_kept_work;
    long long      last_dev_est_work;
    int            last_dev_est_act;
    const int     *last_dev_est_d_idx;
    double         active_prep_s;
    double         active_alloc_s;
    double         active_prefetch_s;
    double         active_copy_s;
    double         active_copy_t0;
    double         active_forced_lp_t0;
    double         active_ready_at;
    double         prep_work;
    double         prefetch_work;
    double         copy_work_per_byte;
    int            consec_cost_declines;
    double         forced_lp_work_per_part;
    double         prep_fixed_work;
    double         result_work;
    double         helper_eff;
    double         local_sec_per_work;

    /* Persistent donor raw-device IPC slabs (slot 0 = tree/aux_buf, slot 1 = io_buf) */
    char    *tree_buf;      size_t tree_cap;
    char    *io_buf;        size_t io_cap;
    long long *wpref_dev;   size_t wpref_cap;
    GravS3SlicePlanPin *slice_dev;
    GravS3SlicePlanPin *slice_pin;
    uint64_t local_gen[2];
    int      exported[2];
    GravIpcHandle_t cached_handle[GRAV_S3_MAX_IPC_SLOTS];
    int      cached_handle_valid[GRAV_S3_MAX_IPC_SLOTS];
    const void *cached_ext_ptr[GRAV_S3_MAX_IPC_SLOTS];
    uint64_t    cached_ext_gen[GRAV_S3_MAX_IPC_SLOTS];
    GravS3TreeCacheStamp tree_cache_stamp;

    /* Persistent helper local result scratch + small status counters */
    GravS3ResultOut             *helper_res_dev;   size_t helper_res_cap;
    int                         *helper_strag_dev;
    struct gpu_grav_time_fault_t *helper_tf_dev;

    /* Retired exported buffers awaiting peer hipIpcCloseMemHandle */
    std::vector<void *> retired_ptrs;
    int                 close_failed_sticky;

    /* Helper peer IPC handle cache indexed by donor_node_rank */
    GravS3PeerCacheEntry peer_cache[GRAV_S3_MAX_NODE_RANKS];

    /* Window telemetry */
    unsigned long long win_leased_calls;
    unsigned long long win_slices;
    unsigned long long win_leased_targets;
    unsigned long long win_fallbacks;
    unsigned long long win_declined_offers;
    unsigned long long win_warm_hits;
    unsigned long long win_local_warm_hits;
    unsigned long long win_cold_copies;
    unsigned long long win_underpriced_reallocs;
    double             win_donor_prep_s;
    double             win_prep_alloc_s;
    double             win_prep_prefetch_s;
    double             win_prep_copy_s;
    double             win_warm_copy_s;
    double             win_helper_walk_s;
    double             win_donor_wait_s;
};

static GravS3State g_s3 = {};

static inline long long grav_s3_particle_work(int p)
{
    if(!gravity_last_ninter_is_enabled()) {return 100LL;}
    const unsigned int known = gravity_last_ninter_get(p);
    if(known > 0u) {return (long long) known;}
    const int tb = P[p].TimeBin;
    const long long imp = (tb >= 0 && tb < TIMEBINS && g_last_mean_ia_by_bin[tb] > 0)
                              ? g_last_mean_ia_by_bin[tb]
                              : g_last_max_known_mean_ia;
    return (imp > 0LL) ? imp : 100LL;
}

/* Vectorized GPU-CU copy kernel: reads HBM-resident SharedSpace (hipMallocManaged) at
 * full device HBM bandwidth (~1.2 TB/s on MI250X) instead of ROCm's hipMemcpyDefault
 * UVM coherent/SDMA fallback (~2 GB/s). Uses memcpy for strict-aliasing compliance;
 * compiles to identical 64-bit / 32-bit loads/stores on HIP and CUDA. */
static void grav_s3_copy_gpu_bytes(const Kokkos::DefaultExecutionSpace &exec,
                                   void *dst, const void *src, size_t bytes, const char *label)
{
    if(bytes == 0 || !dst || !src) {return;}
    unsigned char *d_base = (unsigned char *) dst;
    const unsigned char *s_base = (const unsigned char *) src;
    const uintptr_t align_bits = ((uintptr_t) dst) | ((uintptr_t) src);
    if((align_bits & 7ULL) == 0ULL) {
        const size_t n8 = bytes >> 3;
        if(n8 > 0) {
            Kokkos::parallel_for(label, Kokkos::RangePolicy<Kokkos::IndexType<size_t>>(exec, 0, n8),
                KOKKOS_LAMBDA(const size_t i) {
                    uint64_t v;
                    memcpy(&v, s_base + (i << 3), sizeof(v));
                    memcpy(d_base + (i << 3), &v, sizeof(v));
                });
        }
        const size_t rem = bytes & 7ULL;
        if(rem > 0) {
            const size_t off = n8 << 3;
            Kokkos::parallel_for("grav_s3_copy_tail", Kokkos::RangePolicy<Kokkos::IndexType<size_t>>(exec, 0, rem),
                KOKKOS_LAMBDA(const size_t i) { d_base[off + i] = s_base[off + i]; });
        }
    } else if((align_bits & 3ULL) == 0ULL) {
        const size_t n4 = bytes >> 2;
        if(n4 > 0) {
            Kokkos::parallel_for(label, Kokkos::RangePolicy<Kokkos::IndexType<size_t>>(exec, 0, n4),
                KOKKOS_LAMBDA(const size_t i) {
                    uint32_t v;
                    memcpy(&v, s_base + (i << 2), sizeof(v));
                    memcpy(d_base + (i << 2), &v, sizeof(v));
                });
        }
        const size_t rem = bytes & 3ULL;
        if(rem > 0) {
            const size_t off = n4 << 2;
            Kokkos::parallel_for("grav_s3_copy_tail", Kokkos::RangePolicy<Kokkos::IndexType<size_t>>(exec, 0, rem),
                KOKKOS_LAMBDA(const size_t i) { d_base[off + i] = s_base[off + i]; });
        }
    } else {
        Kokkos::parallel_for(label, Kokkos::RangePolicy<Kokkos::IndexType<size_t>>(exec, 0, bytes),
            KOKKOS_LAMBDA(const size_t i) { d_base[i] = s_base[i]; });
    }
}

static inline size_t grav_s3_align256(size_t v)
{
    return (v + 255ULL) & ~255ULL;
}

static inline void grav_s3_invalidate_tree_cache(void)
{
    g_s3.tree_cache_stamp = {};
}

static constexpr int GRAV_S3_MAX_COPY_SEGS = 64;
static constexpr int GRAV_S3_MAX_WALK_SPANS = 40;

struct GravS3CopySeg {
    unsigned char       *dst;
    const unsigned char *src;
    size_t               bytes;
    size_t               word_end;
};

struct GravS3CopySegBatch {
    GravS3CopySeg segs[GRAV_S3_MAX_COPY_SEGS];
    int           nsegs;
    size_t        total_words;
    size_t        total_bytes;

    void reset() {nsegs = 0; total_words = 0;}

    void flush(const Kokkos::DefaultExecutionSpace &exec)
    {
        if(nsegs <= 0 || total_words == 0) {reset(); return;}
        const GravS3CopySegBatch batch = *this;
        Kokkos::parallel_for("grav_s3_copy_segments",
            Kokkos::RangePolicy<Kokkos::IndexType<size_t>>(exec, 0, batch.total_words),
            KOKKOS_LAMBDA(const size_t w) {
                int lo = 0, hi = batch.nsegs - 1;
                while(lo < hi) {
                    const int mid = (lo + hi) >> 1;
                    if(w < batch.segs[mid].word_end) {hi = mid;} else {lo = mid + 1;}
                }
                const auto &seg = batch.segs[lo];
                const size_t w0 = (lo > 0) ? batch.segs[lo - 1].word_end : 0ULL;
                const size_t off = (w - w0) << 3;
                if(off + 8ULL <= seg.bytes) {
                    uint64_t v;
                    memcpy(&v, seg.src + off, sizeof(v));
                    memcpy(seg.dst + off, &v, sizeof(v));
                } else {
                    const size_t rem = seg.bytes - off;
                    for(size_t b = 0; b < rem; ++b) {seg.dst[off + b] = seg.src[off + b];}
                }
            });
        reset();
    }

    void add(const Kokkos::DefaultExecutionSpace &exec, void *dst, const void *src, size_t bytes)
    {
        if(bytes == 0 || !dst || !src) {return;}
        if(nsegs >= GRAV_S3_MAX_COPY_SEGS) {flush(exec);}
        const size_t words = (bytes + 7ULL) >> 3;
        total_words += words;
        total_bytes += bytes;
        segs[nsegs++] = {static_cast<unsigned char *>(dst),
                         static_cast<const unsigned char *>(src),
                         bytes,
                         total_words};
    }
};

static inline void grav_s3_compute_live_node_counts(const struct gpu_gravity_tree_slab_desc_t &desc,
                                                    int max_nodes_in,
                                                    int *n_local_out, int *n_foreign_out)
{
    const int n_local = IMIN(IMAX(Numnodestree, 0), IMIN(desc.nnodes, IMAX(desc.suns_cap - 1, 0)));
    int n_foreign = 0;
    if(Numforeignnodes > 0 && max_nodes_in >= 0 && max_nodes_in < desc.nnodes) {
        n_foreign = IMIN(Numforeignnodes, IMIN(desc.foreign_cap, desc.nnodes - max_nodes_in));
    }
    *n_local_out = n_local;
    *n_foreign_out = n_foreign;
}

struct GravS3CacheMatch {
    bool local_warm;
    bool foreign_warm;
    bool nextnode_warm;
};

static inline GravS3CacheMatch grav_s3_tree_cache_match(const struct gpu_gravity_tree_slab_desc_t &desc,
                                                        int max_nodes_in, int n_local, int n_foreign,
                                                        int tree_particle_slots,
                                                        size_t off_walk, size_t off_foreign,
                                                        size_t off_node_nextnode, size_t off_nextnode)
{
    GravS3CacheMatch m{false, false, false};
    const auto &st = g_s3.tree_cache_stamp;
    if(!st.valid || g_s3.tree_buf == nullptr) {return m;}
    const bool tgen_ok = (st.treebuild_gen == force_treebuild_generation());
    const bool lmut_ok = (st.local_static_mut_gen == gpu_tree_local_static_mutation_generation());
    const bool buf_ok  = (st.tree_buf == g_s3.tree_buf
                       && st.tree_buf_gen == g_s3.local_gen[0]
                       && st.nnodes == desc.nnodes
                       && st.tree_particle_slots == tree_particle_slots);
    /* Decouple nextnode_warm from local_static_mut_gen so Nextnode + node_nextnode stay warm
     * across moment refreshes and zero-churn tree refits whenever walk links did not change. */
    m.nextnode_warm = tgen_ok && buf_ok
                   && (st.nextnode_mut_gen == gpu_tree_nextnode_mutation_generation())
                   && (st.off_node_nextnode == off_node_nextnode)
                   && (st.off_nextnode == off_nextnode);
    const bool layout_ok = buf_ok
                         && st.walk_slab == desc.walk_slab
                         && st.suns_cap == desc.suns_cap
                         && st.max_nodes == max_nodes_in
                         && st.n_local_copied == n_local
                         && st.off_walk == off_walk;
    m.local_warm = tgen_ok && lmut_ok && layout_ok;
    const bool fmut_ok = (st.foreign_mut_gen == gpu_tree_foreign_mutation_generation());
    const bool flayout_ok = (st.foreign_slab == desc.foreign_slab
                          && st.foreign_cap == desc.foreign_cap
                          && st.n_foreign_copied == n_foreign
                          && st.off_foreign == off_foreign);
    m.foreign_warm = m.local_warm && fmut_ok && flayout_ok;
    return m;
}

static size_t grav_s3_estimate_copy_bytes(const struct gpu_gravity_tree_slab_desc_t &desc,
                                          int n_local, int n_foreign,
                                          int tree_particle_slots, int leaf_pack_count,
                                          const GravS3CacheMatch &cm, int topleaf_patch_hi)
{
    struct gpu_gravity_tree_walk_field_span_t spans[GRAV_S3_MAX_WALK_SPANS];
    const int nspans = gpu_gravity_tree_walk_hot_field_spans(
        desc.nnodes, desc.suns_cap, desc.foreign_cap, spans, GRAV_S3_MAX_WALK_SPANS);
    size_t bytes = 0;
    if(nspans > 0 && nspans <= GRAV_S3_MAX_WALK_SPANS) {
        for(int s = 0; s < nspans; ++s) {
            if(n_local > 0 && (!cm.local_warm || spans[s].is_drift_mutable)) {
                bytes += (size_t) n_local * spans[s].elem_bytes;
            }
            if(n_foreign > 0 && (!cm.foreign_warm || spans[s].is_drift_mutable)) {
                bytes += (size_t) n_foreign * spans[s].elem_bytes;
            }
        }
        if(cm.local_warm && !cm.foreign_warm && topleaf_patch_hi >= 0 && n_local > 0) {
            const int n_top = IMIN(topleaf_patch_hi + 1, n_local);
            bytes += (size_t) n_top * sizeof(int);
        }
    } else {
        bytes += desc.walk_hot_bytes;
    }
    if(!cm.foreign_warm && desc.foreign_bytes > 0) {bytes += desc.foreign_bytes;}
    if(!cm.nextnode_warm && tree_particle_slots > 0) {bytes += (size_t) tree_particle_slots * sizeof(int);}
    if(leaf_pack_count > 0) {
        bytes += (size_t) leaf_pack_count * sizeof(gpu_grav_leaf_pack_t);
#ifdef RT_USE_GRAVTREE
        bytes += (size_t) leaf_pack_count * (size_t) N_RT_FREQ_BINS * sizeof(MyFloat);
#ifdef CHIMES_STELLAR_FLUXES
        bytes += 2ULL * (size_t) leaf_pack_count * (size_t) CHIMES_LOCAL_UV_NBINS * sizeof(double);
#endif
#endif
#ifdef SINK_PHOTONMOMENTUM
        bytes += (size_t) leaf_pack_count * (sizeof(MyFloat) + sizeof(Vec3<MyFloat>));
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
        bytes += (size_t) leaf_pack_count * sizeof(MyFloat);
#endif
    }
    return bytes;
}

static bool grav_s3_is_current_donor(void)
{
    return g_s3.role == S3_ROLE_DONOR;
}

static bool grav_s3_close_peer_slot(int peer, int slot)
{
    if(peer >= 0 && peer < GRAV_S3_MAX_NODE_RANKS && g_s3.peer_cache[peer].ptr[slot]) {
        const bool ok = grav_ipc_close_handle(g_s3.peer_cache[peer].ptr[slot]);
        if(!ok) {g_s3.close_failed_sticky = 1;}
        g_s3.peer_cache[peer].ptr[slot] = nullptr;
        g_s3.peer_cache[peer].gen[slot] = 0;
        return ok;
    }
    return true;
}

static bool grav_s3_close_all_peers(void)
{
    bool ok = true;
    for(int p = 0; p < GRAV_S3_MAX_NODE_RANKS; p++) {
        for(int s = 0; s < GRAV_S3_MAX_IPC_SLOTS; s++) {
            ok &= grav_s3_close_peer_slot(p, s);
        }
    }
    return ok;
}

extern "C" void gpu_gravtree_s3_retire_external_ipc_ptr(void *ptr)
{
    if(!ptr) {return;}
    for(int s = 2; s < GRAV_S3_MAX_IPC_SLOTS; ++s) {
        if(g_s3.cached_ext_ptr[s] == ptr) {
            g_s3.cached_handle_valid[s] = 0;
            g_s3.cached_ext_ptr[s] = nullptr;
            g_s3.cached_ext_gen[s] = 0;
        }
    }
    try {
        g_s3.retired_ptrs.push_back(ptr);
    } catch(...) {
        /* Fail-safe: do not free while peers may hold open handles; leak until process exit. */
    }
}

static bool grav_s3_get_external_handle(int slot, const void *ptr, uint64_t gen, GravIpcHandle_t *out)
{
    if(slot < 2 || slot >= GRAV_S3_MAX_IPC_SLOTS || !ptr || gen == 0) {return false;}
    if(!g_s3.cached_handle_valid[slot] || g_s3.cached_ext_ptr[slot] != ptr || g_s3.cached_ext_gen[slot] != gen) {
        if(!grav_ipc_get_handle(&g_s3.cached_handle[slot], const_cast<void *>(ptr))) {return false;}
        g_s3.cached_handle_valid[slot] = 1;
        g_s3.cached_ext_ptr[slot] = ptr;
        g_s3.cached_ext_gen[slot] = gen;
    }
    *out = g_s3.cached_handle[slot];
    return true;
}

static bool grav_s3_ensure_donor_slab(int slot, size_t need_bytes, const char *label)
{
    char *&buf = (slot == 0) ? g_s3.tree_buf : g_s3.io_buf;
    size_t &cap = (slot == 0) ? g_s3.tree_cap : g_s3.io_cap;
    if(buf && cap >= need_bytes) {return gizmo_gpu_let_hbm_fits(0);}
    size_t want = need_bytes + (need_bytes >> 2);
    if(want < need_bytes) {want = need_bytes;}
    if(!gizmo_device_has_room(want, 0.70) || !gizmo_gpu_let_hbm_fits(want)) {
        want = need_bytes;
        if(!gizmo_device_has_room(want, 0.70) || !gizmo_gpu_let_hbm_fits(want)) {return false;}
    }
    if(buf && g_s3.exported[slot]) {
        try { g_s3.retired_ptrs.reserve(g_s3.retired_ptrs.size() + 1); }
        catch(...) {return false;}
    }
    char *fresh = (char *) grav_s3_alloc_raw_ipc(want, label);
    if(!fresh && want != need_bytes) {
        want = need_bytes;
        fresh = (char *) grav_s3_alloc_raw_ipc(want, label);
    }
    if(!fresh) {return false;}
    if(buf) {
        if(g_s3.exported[slot]) {
            g_s3.retired_ptrs.push_back(buf);
        } else {
            Kokkos::fence("grav_s3_donor_slab_free");
            grav_s3_free_raw_ipc(buf);
        }
    }
    buf = fresh;
    cap = want;
    g_s3.local_gen[slot]++;
    g_s3.exported[slot] = 0;
    g_s3.cached_handle_valid[slot] = 0;
    if(slot == 0) {grav_s3_invalidate_tree_cache();}
    return true;
}

static int grav_s3_trim_if_idle(void)
{
    if(g_s3.role != S3_ROLE_NONE) {return 0;}
    int trimmed = 0;
    if(g_s3.helper_res_dev) {
        Kokkos::fence("grav_s3_helper_res_trim");
        gizmo_gpu_free_device_unfenced(g_s3.helper_res_dev);
        g_s3.helper_res_dev = nullptr;
        g_s3.helper_res_cap = 0;
        trimmed = 1;
    }
    if(g_s3.wpref_dev) {
        if(!trimmed) {Kokkos::fence("grav_s3_wpref_trim");}
        gizmo_gpu_free_device_unfenced(g_s3.wpref_dev);
        g_s3.wpref_dev = nullptr;
        g_s3.wpref_cap = 0;
        trimmed = 1;
    }
    for(int slot = 0; slot < 2; slot++) {
        char *&buf = (slot == 0) ? g_s3.tree_buf : g_s3.io_buf;
        size_t &cap = (slot == 0) ? g_s3.tree_cap : g_s3.io_cap;
        if(!buf) {continue;}
        if(!g_s3.exported[slot]) {
            if(!trimmed) {Kokkos::fence("grav_s3_slab_trim");}
            grav_s3_free_raw_ipc(buf);
            buf = nullptr;
            cap = 0;
            g_s3.cached_handle_valid[slot] = 0;
            if(slot == 0) {grav_s3_invalidate_tree_cache();}
            trimmed = 1;
        } else {
            /* Queue exported slab for collective peer-close + free at next s3_node_entry. */
            try {
                g_s3.retired_ptrs.push_back(buf);
                buf = nullptr;
                cap = 0;
                g_s3.local_gen[slot]++;
                g_s3.exported[slot] = 0;
                g_s3.cached_handle_valid[slot] = 0;
                if(slot == 0) {grav_s3_invalidate_tree_cache();}
            } catch(...) {}
        }
    }
    return trimmed;
}

static bool grav_s3_get_donor_handle(int slot, GravIpcHandle_t *out)
{
    void *ptr = (slot == 0) ? (void *) g_s3.tree_buf : (void *) g_s3.io_buf;
    if(!ptr) {return false;}
    if(!g_s3.cached_handle_valid[slot]) {
        if(!grav_ipc_get_handle(&g_s3.cached_handle[slot], ptr)) {return false;}
        g_s3.cached_handle_valid[slot] = 1;
    }
    *out = g_s3.cached_handle[slot];
    return true;
}

static void *grav_s3_open_peer_slot(int peer, int slot, uint64_t gen, const GravIpcHandle_t &h)
{
    if(peer < 0 || peer >= GRAV_S3_MAX_NODE_RANKS || gen == 0) {return nullptr;}
    auto &e = g_s3.peer_cache[peer];
    if(e.ptr[slot] && e.gen[slot] == gen) {return e.ptr[slot];}
    if(e.ptr[slot]) {(void) grav_s3_close_peer_slot(peer, slot);}
    void *mapped = nullptr;
    if(!grav_ipc_open_handle(&mapped, h)) {return nullptr;}
    e.ptr[slot] = mapped;
    e.gen[slot] = gen;
    return mapped;
}

extern "C" void gpu_gravtree_s3_shutdown_release(void)
{
    Kokkos::fence("grav_s3_release_all");
    const bool close_ok = grav_s3_close_all_peers() && !g_s3.close_failed_sticky;
    int mpi_fin = 0;
    MPI_Finalized(&mpi_fin);
    int all_close_ok = close_ok ? 1 : 0;
    if(!mpi_fin && GizmoNodeComm != MPI_COMM_NULL && GizmoRanksThisNode > 1) {
        int loc = close_ok ? 1 : 0;
        MPI_Allreduce(&loc, &all_close_ok, 1, MPI_INT, MPI_MIN, GizmoNodeComm);
    }
    if(all_close_ok) {
        if(g_s3.tree_buf) {grav_s3_free_raw_ipc(g_s3.tree_buf); g_s3.tree_buf = nullptr; g_s3.tree_cap = 0;}
        if(g_s3.io_buf)   {grav_s3_free_raw_ipc(g_s3.io_buf);   g_s3.io_buf   = nullptr; g_s3.io_cap   = 0;}
        for(void *p : g_s3.retired_ptrs) {grav_s3_free_raw_ipc(p);}
        g_s3.retired_ptrs.clear();
    }
    if(g_s3.helper_res_dev)   {gizmo_gpu_free_device_unfenced(g_s3.helper_res_dev);   g_s3.helper_res_dev = nullptr; g_s3.helper_res_cap = 0;}
    if(g_s3.wpref_dev)        {gizmo_gpu_free_device_unfenced(g_s3.wpref_dev);        g_s3.wpref_dev      = nullptr; g_s3.wpref_cap      = 0;}
    if(g_s3.slice_dev)        {gizmo_gpu_free_device_unfenced(g_s3.slice_dev);        g_s3.slice_dev      = nullptr;}
    if(g_s3.slice_pin)        {gizmo_gpu_free_pinned_host(g_s3.slice_pin);            g_s3.slice_pin      = nullptr;}
    if(g_s3.helper_strag_dev) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_s3.helper_strag_dev); g_s3.helper_strag_dev = nullptr;}
    if(g_s3.helper_tf_dev)    {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_s3.helper_tf_dev);    g_s3.helper_tf_dev    = nullptr;}
    g_s3.exported[0] = g_s3.exported[1] = 0;
    g_s3.cached_handle_valid[0] = g_s3.cached_handle_valid[1] = 0;
    grav_s3_invalidate_tree_cache();
}

#ifdef GRAV_PAIR_HAS_OPTIONAL_ACC
struct GravS3LeasedTeamWalk {
    gpu_grav_walk_ctx_t    ctx;
    const GravS3TargetIn  *d_targets;
    GravS3ResultOut       *d_results;
    int                    n_slice;
    int                    max_steps;
    int                   *d_strag_count;
    KOKKOS_INLINE_FUNCTION void operator()(const Kokkos::TeamPolicy<>::member_type &team) const
    {
        grav_pair_optional_acc_t *slots = (grav_pair_optional_acc_t *)
            team.team_scratch(0).get_shmem((size_t) team.team_size() * sizeof(grav_pair_optional_acc_t));
        const int k = team.league_rank() * team.team_size() + team.team_rank();
        if(k >= n_slice) {return;}
        GravS3TargetIn tgt = d_targets[k];
        GravS3ResultOut out{};
        if(!tgt.alive) {
            out.status = 0;
            d_results[k] = out;
            return;
        }
#ifdef PMGRID
        /* Rebind PM lookup table pointers to helper-local tables while preserving donor's per-target scalars. */
        tgt.in.tgt.pm.shortrange_tab = ctx.pm.shortrange_tab;
#ifdef EVALPOTENTIAL
        tgt.in.tgt.pm.shortrange_pot_tab = ctx.pm.shortrange_pot_tab;
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
        tgt.in.tgt.pm.shortrange_tidal_tab = ctx.pm.shortrange_tidal_tab;
#endif
#endif
        grav_pair_core_acc_init(out.core);
        grav_pair_optional_acc_init(slots[team.team_rank()]);
        gpu_grav_member_optional_sums_init(out.optional);
        const int ok = gpu_gravtree_walk_loop(ctx, tgt.in, out.core, slots[team.team_rank()], out.optional, max_steps);
        if(ok == 1) {
            out.pair = slots[team.team_rank()];
            out.status = 0;
        } else if(ok < 0) {
            out.status = 2;
            if(d_strag_count) {Kokkos::atomic_inc(d_strag_count);}
        } else {
            out.status = 1;
        }
        d_results[k] = out;
    }
};
#endif

static bool gpu_gravtree_run_s3_helper_walk(const gpu_grav_walk_ctx_t &peer_ctx,
                                            const GravS3TargetIn *peer_targets,
                                            GravS3ResultOut *local_results,
                                            int n_slice, int max_steps, int *d_strag)
{
    if(n_slice <= 0) {return true;}
    int flat_team = 0;
#ifdef GRAV_PAIR_HAS_OPTIONAL_ACC
    {
        GravS3LeasedTeamWalk f;
        f.ctx = peer_ctx; f.d_targets = peer_targets; f.d_results = local_results;
        f.n_slice = n_slice; f.max_steps = max_steps; f.d_strag_count = d_strag;
        const int team = GRAV_FLAT_TEAM_SIZE;
        const size_t slot_bytes = (size_t) team * sizeof(grav_pair_optional_acc_t);
        const int tmax = gpu_grav_walk_team_size_max<GRAV_FLAT_TEAM_SIZE>(f, slot_bytes);
        if(tmax >= team) {
            const int league = (n_slice + team - 1) / team;
            GravWalkTeamPolicy<GRAV_FLAT_TEAM_SIZE> policy(league, team, 1);
            policy.set_scratch_size(0, Kokkos::PerTeam(slot_bytes));
            Kokkos::parallel_for("gravtree_s3_helper_teams", policy, f);
            flat_team = team;
        }
    }
#endif
    if(flat_team == 0) {
        GravWalkRangePolicy walk_policy(0, n_slice, Kokkos::ChunkSize(1));
        Kokkos::parallel_for("gravtree_s3_helper_range", walk_policy, KOKKOS_LAMBDA(int k) {
            GravS3TargetIn tgt = peer_targets[k];
            GravS3ResultOut out{};
            if(!tgt.alive) {
                out.status = 0;
                local_results[k] = out;
                return;
            }
#ifdef PMGRID
            tgt.in.tgt.pm.shortrange_tab = peer_ctx.pm.shortrange_tab;
#ifdef EVALPOTENTIAL
            tgt.in.tgt.pm.shortrange_pot_tab = peer_ctx.pm.shortrange_pot_tab;
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
            tgt.in.tgt.pm.shortrange_tidal_tab = peer_ctx.pm.shortrange_tidal_tab;
#endif
#endif
            grav_pair_core_acc_init(out.core);
            grav_pair_optional_acc_init(out.pair);
            gpu_grav_member_optional_sums_init(out.optional);
            const int ok = gpu_gravtree_walk_loop(peer_ctx, tgt.in, out.core, out.pair, out.optional, max_steps);
            if(ok == 1) {
                out.status = 0;
            } else if(ok < 0) {
                out.status = 2;
                if(d_strag) {Kokkos::atomic_inc(d_strag);}
            } else {
                out.status = 1;
            }
            local_results[k] = out;
        });
    }
    return true;
}

static void gpu_gravtree_s3_node_entry_ex(const int *idx, const int *d_idx,
                                          const struct particle_data *P_dev, int local_n_active)
{
    g_s3.role = S3_ROLE_NONE;
    g_s3.ready_sent = 0;
    g_s3.assigned_donor = -1;
    g_s3.n_helpers = 0;
    g_s3.planned_total_lease_work = 0;
    g_s3.active_forced_lp = 0;
    g_s3.active_forced_lp_npart = 0;
    g_s3.active_dev_sliced = 0;
    g_s3.active_copy_t0 = 0.0;
    g_s3.active_forced_lp_t0 = 0.0;
    g_s3.last_dev_est_work = 0LL;
    g_s3.last_dev_est_act = 0;
    g_s3.last_dev_est_d_idx = nullptr;

    if(GizmoNodeComm == MPI_COMM_NULL || GizmoRanksThisNode <= 1
       || GizmoRanksThisNode > GRAV_S3_MAX_NODE_RANKS) {return;}
    if(gizmo_gpu_default_space_is_host() != 0) {return;}
    /* The sync-point count is rank-uniform. A globally tiny step cannot supply
     * even one donor. Keep idle exported slabs for the next eligible handshake. */
    if(GlobNumForceUpdate < GRAV_S3_MIN_DONOR_ACT) {return;}
    /* The startup GPU topology is fixed for this node communicator. Fewer
     * than two single-rank GPUs cannot publish an S3 lease. A failed lookup
     * leaves all ranks ineligible for the lifetime of the communicator. */
    if(GizmoNodeSingleRankGpuCount < 2) {return;}

    const int n_node = GizmoRanksThisNode;
    const int my_nr  = GizmoNodeRankOfTask;
    const int elig = (GizmoRanksPerGpu == 1
                      && gizmo_controlled_stop_local_reason() == nullptr
                      && gizmo_gpu_device_has_error() == 0) ? 1 : 0;

    const int act = (local_n_active > 0) ? local_n_active : 0;
    long long my_work = 0LL;
    if(act > 0) {
        if(idx != nullptr) {
            my_work = gravity_walk_estimate_work(idx, act, nullptr);
        } else if(d_idx != nullptr && P_dev != nullptr && elig && act >= GRAV_S3_MIN_DONOR_ACT) {
            try {
                my_work = gravity_walk_estimate_work_device(d_idx, act, P_dev, nullptr);
                g_s3.last_dev_est_work = my_work;
                g_s3.last_dev_est_act = act;
                g_s3.last_dev_est_d_idx = d_idx;
            } catch(...) {
                my_work = 0LL;
            }
        }
        if(my_work <= 0LL) {
            const long long fallback_ia = (g_last_max_known_mean_ia > 0) ? g_last_max_known_mean_ia : 100LL;
            my_work = (long long) act * fallback_ia;
        }
    }

    const bool coherent_dev =
        gizmo_gpu_memory_is_host_coherent() && gizmo_particle_storage_is_device_resident();
    const int lp_min_act = coherent_dev ? 4096 : 257;
    const long long lp_work_mult = coherent_dev ? 16LL : 4LL;
    const bool native_can_lp = (act >= lp_min_act && NumPart > 0
                                && (((long long) act * 64LL >= (long long) NumPart)
                                    || (my_work >= lp_work_mult * (long long) NumPart)));
    const bool will_host = (idx != nullptr && act > 0 && gravity_walk_route_to_host_ex(idx, act) != 0);
    const unsigned int s3_pf_mask_pred = gpu_gravity_tree_slabs_need_s3_prefetch();
    struct gpu_gravity_tree_slab_desc_t offer_desc{};
    const bool have_offer_desc = (gpu_gravity_tree_get_slab_desc(&offer_desc) != 0);
    const bool offer_src_ipc_ok =
#if defined(RT_USE_GRAVTREE) || defined(SINK_PHOTONMOMENTUM) || defined(COSMIC_RAY_SUBGRID_LEBRON)
#if defined(GRAVTREE_SOURCE_DEVICE_TU)
        true;
#else
        false;
#endif
#else
        true;
#endif
    const bool direct_ipc_pred = have_offer_desc && (offer_desc.slabs_are_raw_ipc != 0)
                               && (gpu_gravity_tree_host_aos_stale() != 0)
                               && offer_src_ipc_ok;
    GravS3CacheMatch cm_pred{false, false, false};
    bool will_prefetch = false;
    size_t est_copy_bytes = 0;
    if(elig && !will_host && act >= GRAV_S3_MIN_DONOR_ACT && NumPart > 0 && have_offer_desc) {
        if(direct_ipc_pred) {
            const size_t off_nn_o = 0;
            const size_t off_next_o = grav_s3_align256(offer_desc.node_nextnode_bytes);
            cm_pred = grav_s3_tree_cache_match(offer_desc, MaxNodes, 0, 0,
                                               All.TreeParticleSlots, 0, 0, off_nn_o, off_next_o);
            /* Direct zero-copy IPC never invokes synchronous hipMemPrefetchAsync on the
             * tiny (~5 MiB) nextnode slabs: host-touched nextnode uses async SDMA deep_copy
             * directly into slot 0, so will_prefetch is always false on direct_ipc_pred. */
            will_prefetch = false;
            est_copy_bytes = cm_pred.nextnode_warm ? 0ULL
                           : (offer_desc.node_nextnode_bytes + (size_t) All.TreeParticleSlots * sizeof(int));
        } else {
            const size_t off_walk_o = 0;
            const size_t off_build_o = grav_s3_align256(off_walk_o + offer_desc.walk_bytes);
            const size_t off_foreign_o = grav_s3_align256(off_build_o + offer_desc.build_bytes);
            const size_t off_nn_o = grav_s3_align256(off_foreign_o + offer_desc.foreign_bytes);
            const size_t off_next_o = grav_s3_align256(off_nn_o + offer_desc.node_nextnode_bytes);
            int n_loc_o = 0, n_for_o = 0;
            grav_s3_compute_live_node_counts(offer_desc, MaxNodes, &n_loc_o, &n_for_o);
            const long cur_tgen_o = force_treebuild_generation();
            will_prefetch = ((s3_pf_mask_pred & (GIZMO_TREE_S3_PF_WALK | GIZMO_TREE_S3_PF_FOREIGN)) != 0u);
            cm_pred = grav_s3_tree_cache_match(offer_desc, MaxNodes, n_loc_o, n_for_o,
                                               All.TreeParticleSlots, off_walk_o, off_foreign_o, off_nn_o, off_next_o);
            const int topleaf_hi_o = gpu_tree_topleaf_patch_hi_for_gen(cur_tgen_o);
            const int est_lp = (NumPart < All.TreeParticleSlots) ? NumPart : All.TreeParticleSlots;
            est_copy_bytes = grav_s3_estimate_copy_bytes(offer_desc, n_loc_o, n_for_o,
                                                         All.TreeParticleSlots, est_lp, cm_pred, topleaf_hi_o);
            if(!cm_pred.nextnode_warm) {est_copy_bytes += offer_desc.node_nextnode_bytes;}
        }
    }
    /* Keep uncalibrated/exploratory direct-IPC offers on the conservative cold floors until
     * copy_work_per_byte > 0 prices the ~5 MiB nextnode async SDMA staging inside est_prep_work.
     * Only drop to cold floors for an exploratory probe when the rank would still qualify as a
     * donor there, so consec_cost_declines >= 64 cannot latch medium-N ranks off permanently. */
    const bool explore_candidate = (g_s3.consec_cost_declines >= 64);
    const bool cache_warm        = cm_pred.foreign_warm || (direct_ipc_pred && cm_pred.nextnode_warm);
    const bool calibrated_warm   = direct_ipc_pred && (g_s3.copy_work_per_byte > 0.0);
    const bool base_donor_ok     = (elig && !will_host && NumPart > 0 && act >= GRAV_S3_MIN_DONOR_ACT);
    const bool can_cold          = base_donor_ok && (my_work >= GRAV_S3_MIN_DONOR_WORK);
    const bool can_warm          = base_donor_ok && (my_work >= GRAV_S3_MIN_DONOR_WORK_WARM);
    const bool explore_probe     = explore_candidate && (cache_warm ? can_warm : can_cold);
    const bool warm_predicted    = cache_warm || (calibrated_warm && !explore_probe);
    const long long my_min_donor_work = warm_predicted ? GRAV_S3_MIN_DONOR_WORK_WARM : GRAV_S3_MIN_DONOR_WORK;
    const long long my_min_excess_work = warm_predicted ? GRAV_S3_MIN_EXCESS_WORK_WARM : GRAV_S3_MIN_EXCESS_WORK;
    const long long my_min_slice_work = warm_predicted ? GRAV_S3_MIN_SLICE_WORK_WARM : GRAV_S3_MIN_SLICE_WORK;
    const int can_donor = (base_donor_ok && my_work >= my_min_donor_work) ? 1 : 0;
    double est_prep_work = explore_probe ? 0.0 : (direct_ipc_pred ? g_s3.prep_fixed_work : g_s3.prep_work);
    if(!explore_probe && g_s3.copy_work_per_byte > 0.0) {
        /* Separate once-per-treebuild SharedSpace XNACK prefetch cost from pure HBM D2D copy rate. */
        est_prep_work = (will_prefetch ? g_s3.prefetch_work : 0.0)
                      + g_s3.prep_fixed_work
                      + g_s3.copy_work_per_byte * (double) est_copy_bytes;
    } else if(explore_probe && will_prefetch && g_s3.prefetch_work > 0.0) {
        est_prep_work = g_s3.prefetch_work;
    }
    if(can_donor && !native_can_lp && NumPart > 0) {
        /* Charge O(NumPart) incremental eager source + leaf-pack preparation when S3 forces
         * leaf-pack below the native_can_lp threshold (realistic 0.04 work/part initial default
         * for zero-copy HBM sweep, refined via EWMA from measured forced-prep wall time). */
        const double flp_wpp = (g_s3.forced_lp_work_per_part > 0.0) ? g_s3.forced_lp_work_per_part : 0.04;
        est_prep_work += flp_wpp * (double) NumPart;
    }
    const double cur_heff = (g_s3.helper_eff >= 0.35 && g_s3.helper_eff <= 0.95) ? g_s3.helper_eff : 0.70;
    if(g_gpu_gravity_walk_work >= 50000.0 && g_gpu_gravity_walk_s >= 2.0e-4) {
        const double obs_spw = g_gpu_gravity_walk_s / g_gpu_gravity_walk_work;
        if(obs_spw > 1.0e-12 && obs_spw < 1.0e-3) {
            g_s3.local_sec_per_work = (g_s3.local_sec_per_work > 0.0)
                ? (0.75 * g_s3.local_sec_per_work + 0.25 * obs_spw) : obs_spw;
        }
    }

    GravS3OfferMsg my_offer{};
    my_offer.est_work        = my_work;
    my_offer.min_donor_work  = my_min_donor_work;
    my_offer.min_excess_work = my_min_excess_work;
    my_offer.min_slice_work  = my_min_slice_work;
    my_offer.n_active        = act;
    my_offer.eligible        = elig;
    my_offer.can_donor       = can_donor;
    my_offer.warm_predicted  = warm_predicted ? 1 : 0;
    my_offer.has_retired     = g_s3.retired_ptrs.empty() ? 0 : 1;
    my_offer.close_failed    = g_s3.close_failed_sticky ? 1 : 0;
    my_offer.prep_work       = est_prep_work;
    my_offer.result_work     = g_s3.result_work;
    my_offer.helper_eff      = cur_heff;
    my_offer.sec_per_work    = g_s3.local_sec_per_work;
    my_offer.live_gen[0]     = g_s3.local_gen[0];
    my_offer.live_gen[1]     = g_s3.local_gen[1];
    my_offer.live_gen[2]     = (have_offer_desc && offer_desc.slabs_are_raw_ipc) ? offer_desc.walk_ipc_gen : 0;
    my_offer.live_gen[3]     = (have_offer_desc && offer_desc.slabs_are_raw_ipc) ? offer_desc.build_ipc_gen : 0;
    my_offer.live_gen[4]     = (have_offer_desc && offer_desc.slabs_are_raw_ipc) ? offer_desc.foreign_ipc_gen : 0;
    my_offer.live_gen[5]     = g_grav_leaf_pack_ipc_gen;
#if defined(GRAVTREE_SOURCE_DEVICE_TU) && (defined(RT_USE_GRAVTREE) || defined(SINK_PHOTONMOMENTUM) || defined(COSMIC_RAY_SUBGRID_LEBRON))
    my_offer.live_gen[6]     = g_grav_src_slab_ipc_gen;
#else
    my_offer.live_gen[6]     = 0;
#endif
    g_s3.active_warm_predicted = warm_predicted ? 1 : 0;

    GravS3OfferMsg offers[GRAV_S3_MAX_NODE_RANKS];
    MPI_Allgather(&my_offer, (int) sizeof(GravS3OfferMsg), MPI_BYTE,
                  offers,    (int) sizeof(GravS3OfferMsg), MPI_BYTE, GizmoNodeComm);

    /* Collective reclamation of any retired exported donor slabs after all peers close stale handles. */
    int any_retired = 0;
    int any_close_failed = 0;
    int my_close_ok = g_s3.close_failed_sticky ? 0 : 1;
    for(int r = 0; r < n_node; r++) {
        if(offers[r].has_retired) {any_retired = 1;}
        if(offers[r].close_failed) {any_close_failed = 1;}
        for(int s = 0; s < GRAV_S3_MAX_IPC_SLOTS; s++) {
            if(g_s3.peer_cache[r].ptr[s] && g_s3.peer_cache[r].gen[s] != offers[r].live_gen[s]) {
                if(!grav_s3_close_peer_slot(r, s)) {my_close_ok = 0;}
            }
        }
    }
    if(any_retired) {
        int all_close_ok = 0;
        MPI_Allreduce(&my_close_ok, &all_close_ok, 1, MPI_INT, MPI_MIN, GizmoNodeComm);
        if(!all_close_ok) {any_close_failed = 1;}
        if(all_close_ok && !g_s3.retired_ptrs.empty()) {
            Kokkos::fence("grav_s3_retire_free");
            for(void *p : g_s3.retired_ptrs) {grav_s3_free_raw_ipc(p);}
            g_s3.retired_ptrs.clear();
        }
    }
    /* Once any peer IPC close fails on this node, disable new S3 leases so retired slabs cannot accumulate. */
    if(any_close_failed) {return;}

    long long sum_work = 0LL;
    long long max_donor_work = 0LL;
    int any_can_donor = 0;
    int max_donor_warm = 0;
    int n_elig = 0;
    for(int r = 0; r < n_node; r++) {
        if(!offers[r].eligible) {continue;}
        n_elig++;
        sum_work += offers[r].est_work;
        if(offers[r].can_donor && offers[r].est_work >= offers[r].min_donor_work) {
            any_can_donor = 1;
            if(offers[r].est_work > max_donor_work) {
                max_donor_work = offers[r].est_work;
                max_donor_warm = offers[r].warm_predicted ? 1 : 0;
            } else if(offers[r].est_work == max_donor_work && offers[r].warm_predicted) {
                max_donor_warm = 1;
            }
        }
    }
    if(n_elig < 2 || !any_can_donor) {
        g_s3.win_declined_offers += can_donor;
        return;
    }
    /* Gate: 1.10x when the max donor is foreign-warm or calibrated direct-IPC (est_prep_work
     * prices any ~5 MiB nextnode staging and the makespan planner enforces net gain), keeping
     * 1.35x for cold slab staging or uncalibrated/exploratory direct-IPC offers. */
    const double gate_lhs = max_donor_warm ? 10.0 : 20.0;
    const double gate_rhs = max_donor_warm ? 11.0 : 27.0;
    if(gate_lhs * (double) n_elig * (double) max_donor_work <= gate_rhs * (double) sum_work) {
        g_s3.win_declined_offers += can_donor;
        return;
    }

    long long target_work = (sum_work + n_elig - 1) / n_elig;
    if(target_work < GRAV_S3_MIN_SLICE_WORK_WARM) {target_work = GRAV_S3_MIN_SLICE_WORK_WARM;}

    /* Exact deterministic multi-helper bundle makespan planner on rank-identical offers[].
     * Donors are heavy eligible ranks above target_work + excess_floor (sorted descending);
     * all remaining eligible non-donor ranks are candidate helpers (sorted ascending).
     * Evaluating bundles of 1..m helpers together prevents single-helper greedy myopia where
     * helper #1 alone cannot overcome donor.prep_work + donor.result_work even though leasing
     * to k helpers cuts makespan by 2x-6x. */
    int donors[GRAV_S3_MAX_NODE_RANKS], n_donors = 0;
    int helpers[GRAV_S3_MAX_NODE_RANKS], n_helpers = 0;
    int is_donor[GRAV_S3_MAX_NODE_RANKS] = {};
    int helper_used[GRAV_S3_MAX_NODE_RANKS] = {};

    for(int r = 0; r < n_node; r++) {
        if(!offers[r].eligible) {continue;}
        const long long excess_floor = (offers[r].min_excess_work > 0) ? offers[r].min_excess_work : GRAV_S3_MIN_EXCESS_WORK;
        if(offers[r].can_donor && offers[r].est_work >= target_work + excess_floor) {
            donors[n_donors++] = r;
            is_donor[r] = 1;
        }
    }
    for(int r = 0; r < n_node; r++) {
        if(!offers[r].eligible || is_donor[r]) {continue;}
        helpers[n_helpers++] = r;
    }
    if(n_donors == 0 || n_helpers == 0) {
        g_s3.win_declined_offers += can_donor;
        return;
    }
    if(explore_probe && is_donor[my_nr]) {g_s3.consec_cost_declines = 0;}

    std::sort(donors, donors + n_donors, [&](int a, int b) {
        return (offers[a].est_work != offers[b].est_work) ? (offers[a].est_work > offers[b].est_work) : (a < b);
    });
    std::sort(helpers, helpers + n_helpers, [&](int a, int b) {
        return (offers[a].est_work != offers[b].est_work) ? (offers[a].est_work < offers[b].est_work) : (a < b);
    });

    for(int di = 0; di < n_donors; di++) {
        const int d = donors[di];
        const auto &donor = offers[d];
        const double ready = donor.prep_work;
        const double res_w = donor.result_work;
        const double d_work = (double) donor.est_work;
        const long long excess_floor = (donor.min_excess_work > 0) ? donor.min_excess_work : GRAV_S3_MIN_EXCESS_WORK;
        const long long min_slice = (donor.min_slice_work > 0) ? donor.min_slice_work : GRAV_S3_MIN_SLICE_WORK;

        int avail[GRAV_S3_MAX_NODE_RANKS];
        double avail_a[GRAV_S3_MAX_NODE_RANKS];
        int m = 0;
        for(int hi = 0; hi < n_helpers; hi++) {
            const int h = helpers[hi];
            if(helper_used[h] || offers[h].est_work >= donor.est_work) {continue;}
            /* Convert helper's own walk duration into donor work units using measured per-rank
             * sec_per_work ratio (clamped to [0.5, 2.5]), plus modest commit/fence arrival lag
             * on non-idle helpers so busy/slow helpers get accurately sized slices. */
            double rel_rate = 1.0;
            if(donor.sec_per_work > 0.0 && offers[h].sec_per_work > 0.0) {
                rel_rate = offers[h].sec_per_work / donor.sec_per_work;
                if(rel_rate < 0.5) {rel_rate = 0.5;}
                if(rel_rate > 2.5) {rel_rate = 2.5;}
            }
            const double h_fixed = (offers[h].n_active > 0) ? 20000.0 : 0.0;
            const double h_own_in_donor = (double) offers[h].est_work * rel_rate + h_fixed;
            if(h_own_in_donor >= d_work) {continue;}
            avail[m] = h;
            avail_a[m] = std::max(ready, h_own_in_donor);
            m++;
        }
        if(m == 0) {continue;}
        /* Keep helpers ordered by calibrated arrival time avail_a[] ascending. */
        for(int a = 0; a < m; ++a) {
            for(int b = a + 1; b < m; ++b) {
                if(avail_a[b] < avail_a[a] || (avail_a[b] == avail_a[a] && avail[b] < avail[a])) {
                    std::swap(avail[a], avail[b]);
                    std::swap(avail_a[a], avail_a[b]);
                }
            }
        }
        const int max_k = (m < GRAV_S3_MAX_HELPERS_PER_DONOR) ? m : GRAV_S3_MAX_HELPERS_PER_DONOR;

        int best_k = 0;
        double best_finish = d_work;
        long long best_grants[GRAV_S3_MAX_NODE_RANKS] = {};
        double sum_a = 0.0;
        const double heff = (donor.helper_eff >= 0.35 && donor.helper_eff <= 0.95) ? donor.helper_eff : 0.70;
        for(int k = 1; k <= max_k; k++) {
            sum_a += avail_a[k - 1];
            /* Closed-form equalized makespan T(k): (T - ready) + sum_{j<k} heff*(T - a_j) = donor.est_work. */
            const double T = (d_work + ready + heff * sum_a) / (1.0 + heff * (double) k);
            if(!(T > ready) || !(T > avail_a[k - 1])) {break;}
            long long cur_grants[GRAV_S3_MAX_NODE_RANKS];
            long long sum_grants = 0;
            bool all_ge_min = true;
            for(int j = 0; j < k; j++) {
                const long long g = (long long) (heff * (T - avail_a[j]));
                if(g < min_slice) {all_ge_min = false; break;}
                cur_grants[j] = g;
                sum_grants += g;
            }
            if(!all_ge_min) {break;}
            if(sum_grants > donor.est_work) {
                /* Guard against any floating-point rounding overshoot; integer truncation prevents this. */
                cur_grants[k - 1] -= (sum_grants - donor.est_work);
                sum_grants = donor.est_work;
                if(cur_grants[k - 1] < min_slice) {break;}
            }
            if(sum_grants < excess_floor) {continue;}
            const double kept = (double) (donor.est_work - sum_grants);
            double max_h_fin = ready + kept;
            for(int j = 0; j < k; j++) {
                const double fh = avail_a[j] + (double) cur_grants[j] / heff;
                if(fh > max_h_fin) {max_h_fin = fh;}
            }
            const double fin = max_h_fin + res_w;
            if(fin < best_finish) {
                best_finish = fin;
                best_k = k;
                for(int j = 0; j < k; j++) {best_grants[j] = cur_grants[j];}
            }
        }
        /* Require at least a 5% predicted makespan reduction before committing a bundle. */
        if(best_k > 0 && best_finish < 0.95 * d_work) {
            for(int j = 0; j < best_k; j++) {
                const int h = avail[j];
                helper_used[h] = 1;
                if(my_nr == d) {
                    g_s3.role = S3_ROLE_DONOR;
                    auto &slot = g_s3.helpers[g_s3.n_helpers++];
                    slot.helper_node_rank = h;
                    slot.planned_cap_work = best_grants[j];
                    slot.slice_offset = 0;
                    slot.slice_len = 0;
                    g_s3.planned_total_lease_work += best_grants[j];
                } else if(my_nr == h) {
                    g_s3.role = S3_ROLE_HELPER;
                    g_s3.assigned_donor = d;
                }
            }
        }
    }
    if(can_donor && g_s3.role == S3_ROLE_NONE) {
        g_s3.win_declined_offers++;
        if(g_s3.consec_cost_declines < 1000) {g_s3.consec_cost_declines++;}
    } else if(g_s3.role == S3_ROLE_DONOR) {
        g_s3.consec_cost_declines = 0;
    }
}

extern "C" void gpu_gravtree_s3_node_entry(const int *idx, int local_n_active)
{
    gpu_gravtree_s3_node_entry_ex(idx, nullptr, nullptr, local_n_active);
}

static void grav_s3_send_donor_abort(void)
{
    if(g_s3.role == S3_ROLE_DONOR && !g_s3.ready_sent) {
        GravS3ReadyMsg abort_msg{};
        abort_msg.ok = 0;
        for(int h = 0; h < g_s3.n_helpers; h++) {
            MPI_Send(&abort_msg, (int) sizeof(GravS3ReadyMsg), MPI_BYTE,
                     g_s3.helpers[h].helper_node_rank, GRAV_S3_TAG_READY, GizmoNodeComm);
        }
        g_s3.ready_sent = 1;
    }
}

static int gpu_gravtree_s3_select_walk_mode(int full_num_active)
{
    if(gpu_grav_coop_first_row(full_num_active) >= 0) {
        if(gpu_grav_use_pbfs_for_count(full_num_active)) {
            return 1; /* GpuGravPbfsWalk (single-WG PBFS, matching unleased n_cand > GRAV_PBFS_SPLIT_MAX_CANDS) */
        }
        return 2; /* GravPacketMaskedTeamPolicy */
    }
    return 0; /* flat */
}

static bool gpu_gravtree_s3_donor_launch(const gpu_grav_walk_ctx_t &ctx, const int *idx_host, const int *d_idx,
                                         int num_active, int cap_steps, int *kept_n_out, int *walk_mode_out)
{
    if(kept_n_out) {*kept_n_out = num_active;}
    if(walk_mode_out) {*walk_mode_out = -1;}
    if(g_s3.role != S3_ROLE_DONOR || g_s3.n_helpers <= 0 || g_s3.planned_total_lease_work <= 0LL) {return false;}
    auto decline_early = [&]() -> bool {
        g_s3.win_fallbacks++;
        grav_s3_send_donor_abort();
        return false;
    };
    if(num_active < GRAV_S3_MIN_DONOR_ACT || !ctx.d_leaf_pack || ctx.leaf_pack_count <= 0
       || !ctx.tree_soa.nextnode_aux || ctx.treeParticleSlots <= 0
       || !gpu_gravity_tree_aos_canonical_retired()
       || (ctx.Extnodes == NULL && !ctx.tree_soa.dp)
#if defined(RT_USE_GRAVTREE) || defined(SINK_PHOTONMOMENTUM) || defined(COSMIC_RAY_SUBGRID_LEBRON)
       || ctx.use_lazy_source
#endif
#ifdef RT_USE_GRAVTREE
       || !ctx.rt_data.src_lum
#ifdef CHIMES_STELLAR_FLUXES
       || !ctx.rt_data.src_lum_G0 || !ctx.rt_data.src_lum_ion
#endif
#endif
#ifdef SINK_PHOTONMOMENTUM
       || !ctx.sink_data.bh_lum || !ctx.sink_data.bh_angle
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
       || !ctx.cr_data.cr_inject
#endif
       ) {
        return decline_early();
    }

    struct gpu_gravity_tree_slab_desc_t desc{};
    if(!gpu_gravity_tree_get_slab_desc(&desc)) {return decline_early();}

    const int walk_mode = gpu_gravtree_s3_select_walk_mode(num_active);
    const int q_align = (walk_mode == 2) ? gpu_grav_coop_packet_width(g_grav_coop_rows[0].team) : 1;

    const double t_prep0 = my_second();

    /* Partition [0 .. num_active) by cumulative estimated particle work (or count fallback
     * if idx_host is absent), aligning kept_n and every non-last helper boundary to q_align
     * so packet membership and addition order remain 0-ULP bit-exact. */
    int kept_n = num_active;
    int assigned = 0;
    long long kept_work = 0;
    bool dev_sliced_ok = false;
    if(idx_host != nullptr) {
        static std::vector<long long> w_pref;
        try {
            w_pref.resize((size_t) num_active + 1u);
        } catch(...) {
            return decline_early();
        }
        gravity_last_means_sync_host_if_stale();
        w_pref[0] = 0LL;
        for(int a = 0; a < num_active; a++) {
            w_pref[(size_t) a + 1u] = w_pref[(size_t) a] + grav_s3_particle_work(idx_host[a]);
        }
        const long long total_w = w_pref[(size_t) num_active];
        long long keep_w = total_w - g_s3.planned_total_lease_work;
        if(keep_w < total_w / (g_s3.n_helpers + 1)) {keep_w = total_w / (g_s3.n_helpers + 1);}
        auto it_k = std::lower_bound(w_pref.begin() + 1, w_pref.end(), keep_w);
        kept_n = (int) (it_k - w_pref.begin());
        if(q_align > 1) {kept_n = ((kept_n + q_align - 1) / q_align) * q_align;}
        if(kept_n < GRAV_S3_MIN_SLICE_ACT) {
            kept_n = (q_align > 1) ? (((GRAV_S3_MIN_SLICE_ACT + q_align - 1) / q_align) * q_align) : GRAV_S3_MIN_SLICE_ACT;
        }
        if(kept_n > num_active - GRAV_S3_MIN_SLICE_ACT) {return decline_early();}

        kept_work = w_pref[(size_t) kept_n];
        const long long lease_w = total_w - kept_work;
        if(lease_w <= 0LL) {return decline_early();}
        long long cum_cap = 0LL;
        int cur_pos = kept_n;
        for(int h = 0; h < g_s3.n_helpers; h++) {
            int next_pos = num_active;
            if(h + 1 < g_s3.n_helpers) {
                cum_cap += g_s3.helpers[h].planned_cap_work;
                const long long target_pref = w_pref[(size_t) kept_n]
                    + (long long) (((double) lease_w * (double) cum_cap) / (double) g_s3.planned_total_lease_work);
                auto it = std::lower_bound(w_pref.begin() + cur_pos, w_pref.end(), target_pref);
                next_pos = (int) (it - w_pref.begin());
                if(q_align > 1) {
                    int rel = ((next_pos - cur_pos) / q_align) * q_align;
                    next_pos = cur_pos + rel;
                }
                if(next_pos < cur_pos) {next_pos = cur_pos;}
                if(next_pos > num_active) {next_pos = num_active;}
            }
            const int len = next_pos - cur_pos;
            g_s3.helpers[h].slice_offset = cur_pos - kept_n;
            g_s3.helpers[h].slice_len    = len;
            cur_pos = next_pos;
        }
        assigned = num_active - kept_n;
    } else {
        bool dev_sliced = false;
        if(d_idx != nullptr && ctx.P_dev != nullptr && gravity_last_ninter_is_enabled()) {
            const size_t need_pref = (size_t) num_active + 1u;
            bool buf_ok = (g_s3.wpref_dev != nullptr && g_s3.wpref_cap >= need_pref);
            if(!buf_ok) {
                const size_t want_bytes = need_pref * sizeof(long long);
                if(gizmo_device_has_room(want_bytes, 0.70) && gizmo_gpu_let_hbm_fits(want_bytes)) {
                    long long *fresh = (long long *) gizmo_gpu_alloc_device(want_bytes, "grav_s3_wpref");
                    if(fresh) {
                        if(g_s3.wpref_dev) {
                            Kokkos::DefaultExecutionSpace{}.fence("grav_s3_wpref_grow");
                            gizmo_gpu_free_device_unfenced(g_s3.wpref_dev);
                        }
                        g_s3.wpref_dev = fresh;
                        g_s3.wpref_cap = need_pref;
                        buf_ok = true;
                    }
                }
            }
            if(buf_ok && !g_s3.slice_dev) {
                g_s3.slice_dev = (GravS3SlicePlanPin *) gizmo_gpu_alloc_device(sizeof(GravS3SlicePlanPin), "grav_s3_slice_dev");
            }
            if(buf_ok && !g_s3.slice_pin) {
                g_s3.slice_pin = (GravS3SlicePlanPin *) gizmo_gpu_alloc_pinned_host(sizeof(GravS3SlicePlanPin), "grav_s3_slice_pin");
            }
            if(buf_ok && g_s3.slice_dev && g_s3.slice_pin) {
                try {
                    Kokkos::DefaultExecutionSpace exec;
                    long long *w_pref = g_s3.wpref_dev;
                    const uint64_t *d_ninter = g_last_grav_ninter_shared;
                    const size_t n_ninter = d_ninter ? g_last_grav_ninter_shared_len : 0u;
                    const uint32_t epoch = g_last_grav_ninter_epoch;
                    const GravWorkEstBinMeans *d_means = g_last_means_dev;
                    GravWorkEstBinMeans means{};
                    if(!d_means) {
                        for(int tb = 0; tb < TIMEBINS; tb++) {means.by_bin[tb] = g_last_mean_ia_by_bin[tb];}
                        means.max_known = g_last_max_known_mean_ia;
                    }
                    const struct particle_data *p_dev = ctx.P_dev;
                    Kokkos::parallel_scan("grav_s3_wpref_scan", Kokkos::RangePolicy<>(exec, 0, num_active),
                        KOKKOS_LAMBDA(const int a, long long &acc, const bool final) {
                            if(final && a == 0) {w_pref[0] = 0LL;}
                            const int i = d_idx[a];
                            long long w = 0LL;
                            if(d_ninter && (unsigned) i < n_ninter) {
                                const uint64_t packed = d_ninter[(size_t) i];
                                if((uint32_t) (packed >> 32) == epoch) {
                                    const unsigned int known = (unsigned int) (packed & 0xffffffffULL);
                                    if(known > 0u) {w = (long long) known;}
                                }
                            }
                            if(w <= 0LL) {
                                const int tb = p_dev[i].TimeBin;
                                const long long tb_mean = (tb >= 0 && tb < TIMEBINS) ? (d_means ? d_means->by_bin[tb] : means.by_bin[tb]) : 0LL;
                                const long long imp = (tb_mean > 0) ? tb_mean : (d_means ? d_means->max_known : means.max_known);
                                w = (imp > 0LL) ? imp : 100LL;
                            }
                            acc += w;
                            if(final) {w_pref[a + 1] = acc;}
                        });
                    GravS3SliceCapTable caps{};
                    caps.n_helpers = g_s3.n_helpers;
                    caps.planned_total_lease_work = g_s3.planned_total_lease_work;
                    for(int h = 0; h < g_s3.n_helpers; h++) {caps.cap_work[h] = g_s3.helpers[h].planned_cap_work;}
                    GravS3SlicePlanPin *out_d = g_s3.slice_dev;
                    const int n_act = num_active;
                    const int qa = q_align;
                    Kokkos::parallel_for("grav_s3_slice_cuts", Kokkos::RangePolicy<>(exec, 0, 1),
                        KOKKOS_LAMBDA(const int) {
                            GravS3SlicePlanPin res{};
                            res.ok = 0;
                            const long long total_w = w_pref[n_act];
                            if(total_w <= 0LL || caps.n_helpers <= 0 || caps.planned_total_lease_work <= 0LL) {
                                *out_d = res;
                                return;
                            }
                            long long keep_w = total_w - caps.planned_total_lease_work;
                            const long long min_keep_w = total_w / (caps.n_helpers + 1);
                            if(keep_w < min_keep_w) {keep_w = min_keep_w;}
                            int lo = 1, hi = n_act;
                            while(lo < hi) {
                                const int mid = lo + ((hi - lo) >> 1);
                                if(w_pref[mid] < keep_w) {lo = mid + 1;} else {hi = mid;}
                            }
                            int kn = lo;
                            if(qa > 1) {kn = ((kn + qa - 1) / qa) * qa;}
                            if(kn < GRAV_S3_MIN_SLICE_ACT) {
                                kn = (qa > 1) ? (((GRAV_S3_MIN_SLICE_ACT + qa - 1) / qa) * qa) : GRAV_S3_MIN_SLICE_ACT;
                            }
                            if(kn > n_act - GRAV_S3_MIN_SLICE_ACT) {*out_d = res; return;}
                            const long long kw = w_pref[kn];
                            const long long lease_w = total_w - kw;
                            if(lease_w <= 0LL) {*out_d = res; return;}
                            long long cum_cap = 0LL;
                            int cur_pos = kn;
                            for(int h = 0; h < caps.n_helpers; h++) {
                                int next_pos = n_act;
                                if(h + 1 < caps.n_helpers) {
                                    cum_cap += caps.cap_work[h];
                                    const long long target_pref = kw
                                        + (long long) (((double) lease_w * (double) cum_cap) / (double) caps.planned_total_lease_work);
                                    int slo = cur_pos, shi = n_act;
                                    while(slo < shi) {
                                        const int smid = slo + ((shi - slo) >> 1);
                                        if(w_pref[smid] < target_pref) {slo = smid + 1;} else {shi = smid;}
                                    }
                                    next_pos = slo;
                                    if(qa > 1) {
                                        const int rel = ((next_pos - cur_pos) / qa) * qa;
                                        next_pos = cur_pos + rel;
                                    }
                                    if(next_pos < cur_pos) {next_pos = cur_pos;}
                                    if(next_pos > n_act) {next_pos = n_act;}
                                }
                                res.slice_offset[h] = cur_pos - kn;
                                res.slice_len[h]    = next_pos - cur_pos;
                                cur_pos = next_pos;
                            }
                            res.ok = 1;
                            res.kept_n = kn;
                            res.assigned = n_act - kn;
                            res.kept_work = kw;
                            *out_d = res;
                        });
                    using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
                    Kokkos::deep_copy(exec,
                        Kokkos::View<GravS3SlicePlanPin, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(g_s3.slice_pin),
                        Kokkos::View<const GravS3SlicePlanPin, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(g_s3.slice_dev));
                    exec.fence("grav_s3_slice_plan");
                    if(gizmo_gpu_check_last_error("grav_s3_slice_plan", num_active) == 0) {
                        const GravS3SlicePlanPin &res = *g_s3.slice_pin;
                        if(!res.ok) {return decline_early();}
                        kept_n = res.kept_n;
                        kept_work = res.kept_work;
                        assigned = res.assigned;
                        for(int h = 0; h < g_s3.n_helpers; h++) {
                            g_s3.helpers[h].slice_offset = res.slice_offset[h];
                            g_s3.helpers[h].slice_len    = res.slice_len[h];
                        }
                        dev_sliced = true;
                        dev_sliced_ok = true;
                    }
                } catch(...) {
                    try {Kokkos::DefaultExecutionSpace{}.fence("grav_s3_slice_plan_recover");} catch(...) {}
                    dev_sliced = false;
                }
            }
        }
        if(!dev_sliced) {
        const long long fallback_ia = (g_last_max_known_mean_ia > 0) ? g_last_max_known_mean_ia : 100LL;
        const int max_lease = num_active - GRAV_S3_MIN_SLICE_ACT;
        if(max_lease < GRAV_S3_MIN_SLICE_ACT) {return decline_early();}
        const long long est_lease_n = g_s3.planned_total_lease_work / fallback_ia;
        int n_lease_total = (est_lease_n > max_lease) ? max_lease : (int) est_lease_n;
        kept_n = num_active - n_lease_total;
        if(q_align > 1) {
            kept_n = ((kept_n + q_align - 1) / q_align) * q_align;
            n_lease_total = num_active - kept_n;
        }
        if(kept_n < GRAV_S3_MIN_SLICE_ACT || n_lease_total < GRAV_S3_MIN_SLICE_ACT) {return decline_early();}
        kept_work = (long long) kept_n * fallback_ia;
        for(int h = 0; h < g_s3.n_helpers; h++) {
            int len = (h + 1 == g_s3.n_helpers)
                ? (n_lease_total - assigned)
                : (int) (((double) n_lease_total * (double) g_s3.helpers[h].planned_cap_work) / (double) g_s3.planned_total_lease_work);
            if(h + 1 != g_s3.n_helpers && q_align > 1) {len = (len / q_align) * q_align;}
            if(len < 0) {len = 0;}
            if(assigned + len > n_lease_total) {len = n_lease_total - assigned;}
            g_s3.helpers[h].slice_offset = assigned;
            g_s3.helpers[h].slice_len    = len;
            assigned += len;
        }
        }
    }
    if(assigned < GRAV_S3_MIN_SLICE_ACT) {return decline_early();}

    /* Decide zero-copy direct IPC vs fallback packed tree_buf.
     * Direct IPC exports raw DeviceSpace walk/build/foreign/leaf_pack/src slabs directly (0 copy,
     * 0 prefetch, -200+ MiB/rank HBM), leaving only ~5-6 MiB of node_nextnode + Nextnode in slot 0. */
    bool src_direct_ok = true;
    const void *src_slab_ptr = nullptr;
    uint64_t src_slab_gen = 0;
#if defined(RT_USE_GRAVTREE) || defined(SINK_PHOTONMOMENTUM) || defined(COSMIC_RAY_SUBGRID_LEBRON)
#if defined(GRAVTREE_SOURCE_DEVICE_TU)
    src_direct_ok = (g_grav_src_slab != NULL && g_grav_src_slab_ipc_gen != 0);
#ifdef RT_USE_GRAVTREE
    if(ctx.rt_data.src_lum != g_grav_src_lum) {src_direct_ok = false;}
#ifdef CHIMES_STELLAR_FLUXES
    if(ctx.rt_data.src_lum_G0 != g_grav_src_lum_G0 || ctx.rt_data.src_lum_ion != g_grav_src_lum_ion) {src_direct_ok = false;}
#endif
#endif
#ifdef SINK_PHOTONMOMENTUM
    if(ctx.sink_data.bh_lum != g_grav_bh_lum || ctx.sink_data.bh_angle != g_grav_bh_angle) {src_direct_ok = false;}
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    if(ctx.cr_data.cr_inject != g_grav_cr_inject) {src_direct_ok = false;}
#endif
    if(src_direct_ok) {src_slab_ptr = g_grav_src_slab; src_slab_gen = g_grav_src_slab_ipc_gen;}
#else
    src_direct_ok = false;
#endif
#endif
    const bool direct_ipc = (desc.slabs_are_raw_ipc != 0
                          && ctx.Extnodes == NULL && ctx.tree_soa.dp != NULL
                          && ctx.d_leaf_pack == g_grav_leaf_pack && g_grav_leaf_pack_ipc_gen != 0
                          && src_direct_ok);

    const size_t node_nextnode_bytes = desc.node_nextnode_bytes;
    const size_t nextnode_bytes      = (size_t) ctx.treeParticleSlots * sizeof(int);
    const size_t leaf_pack_bytes     = (size_t) ctx.leaf_pack_count * sizeof(gpu_grav_leaf_pack_t);
    size_t off_walk = 0, off_build = 0, off_foreign = 0, off_node_nextnode = 0, off_nextnode = 0, off_leaf_pack = 0;
#ifdef RT_USE_GRAVTREE
    const size_t rt_lum_bytes = (size_t) ctx.leaf_pack_count * (size_t) N_RT_FREQ_BINS * sizeof(MyFloat);
    size_t off_rt_lum = 0;
#ifdef CHIMES_STELLAR_FLUXES
    const size_t rt_chimes_bytes = (size_t) ctx.leaf_pack_count * (size_t) CHIMES_LOCAL_UV_NBINS * sizeof(double);
    size_t off_rt_g0 = 0, off_rt_ion = 0;
#endif
#endif
#ifdef SINK_PHOTONMOMENTUM
    const size_t bh_lum_bytes   = (size_t) ctx.leaf_pack_count * sizeof(MyFloat);
    const size_t bh_angle_bytes = (size_t) ctx.leaf_pack_count * sizeof(Vec3<MyFloat>);
    size_t off_bh_lum = 0, off_bh_angle = 0;
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    const size_t cr_inj_bytes = (size_t) ctx.leaf_pack_count * sizeof(MyFloat);
    size_t off_cr_inject = 0;
#endif
    size_t tree_need = 0;
    if(direct_ipc) {
        off_node_nextnode = 0;
        off_nextnode      = grav_s3_align256(node_nextnode_bytes);
        tree_need         = grav_s3_align256(off_nextnode + nextnode_bytes);
#if defined(GRAVTREE_SOURCE_DEVICE_TU)
#ifdef RT_USE_GRAVTREE
        off_rt_lum = g_grav_src_off_lum;
#ifdef CHIMES_STELLAR_FLUXES
        off_rt_g0  = g_grav_src_off_g0;
        off_rt_ion = g_grav_src_off_ion;
#endif
#endif
#ifdef SINK_PHOTONMOMENTUM
        off_bh_lum   = g_grav_src_off_bhl;
        off_bh_angle = g_grav_src_off_bha;
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
        off_cr_inject = g_grav_src_off_cr;
#endif
#endif
    } else {
        off_walk          = 0;
        off_build         = grav_s3_align256(off_walk + desc.walk_bytes);
        off_foreign       = grav_s3_align256(off_build + desc.build_bytes);
        off_node_nextnode = grav_s3_align256(off_foreign + desc.foreign_bytes);
        off_nextnode      = grav_s3_align256(off_node_nextnode + node_nextnode_bytes);
        off_leaf_pack     = grav_s3_align256(off_nextnode + nextnode_bytes);
        size_t tree_cur   = grav_s3_align256(off_leaf_pack + leaf_pack_bytes);
#ifdef RT_USE_GRAVTREE
        off_rt_lum = tree_cur;
        tree_cur = grav_s3_align256(off_rt_lum + rt_lum_bytes);
#ifdef CHIMES_STELLAR_FLUXES
        off_rt_g0  = tree_cur;
        tree_cur = grav_s3_align256(off_rt_g0 + rt_chimes_bytes);
        off_rt_ion = tree_cur;
        tree_cur = grav_s3_align256(off_rt_ion + rt_chimes_bytes);
#endif
#endif
#ifdef SINK_PHOTONMOMENTUM
        off_bh_lum   = tree_cur;
        tree_cur = grav_s3_align256(off_bh_lum + bh_lum_bytes);
        off_bh_angle = tree_cur;
        tree_cur = grav_s3_align256(off_bh_angle + bh_angle_bytes);
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
        off_cr_inject = tree_cur;
        tree_cur = grav_s3_align256(off_cr_inject + cr_inj_bytes);
#endif
        tree_need = tree_cur;
    }

    const size_t targets_bytes  = (size_t) assigned * sizeof(GravS3TargetIn);
    const size_t off_io_results = grav_s3_align256(targets_bytes);
    const size_t results_bytes  = (size_t) assigned * sizeof(GravS3ResultOut);
    const size_t io_need        = grav_s3_align256(off_io_results + results_bytes);

    GravIpcHandle_t h_slots[GRAV_S3_MAX_IPC_SLOTS]{};
    uint64_t        h_gens[GRAV_S3_MAX_IPC_SLOTS]{};
    GravS3TargetIn *d_targets = nullptr;

    bool prep_ok = false;
    GravS3CacheMatch cm{false, false, false};
    unsigned int prefetched_mask = 0u;
    size_t copied_bytes = 0;
    double alloc_dt = 0.0;
    double prefetch_dt = 0.0;
    double copy_dt = 0.0;
    double copy_t0_recorded = 0.0;
    int n_local_live = 0, n_foreign_live = 0;
    grav_s3_compute_live_node_counts(desc, ctx.maxNodes, &n_local_live, &n_foreign_live);
    try {
        const double t_alloc0 = my_second();
        bool slabs_ok = grav_s3_ensure_donor_slab(0, tree_need, "grav_s3_tree_slab")
                     && grav_s3_ensure_donor_slab(1, io_need, "grav_s3_io_slab")
                     && grav_s3_get_donor_handle(0, &h_slots[0])
                     && grav_s3_get_donor_handle(1, &h_slots[1]);
        h_gens[0] = g_s3.local_gen[0];
        h_gens[1] = g_s3.local_gen[1];
        if(slabs_ok && direct_ipc) {
            slabs_ok = grav_s3_get_external_handle(2, desc.walk_slab, desc.walk_ipc_gen, &h_slots[2])
                    && grav_s3_get_external_handle(3, desc.build_slab, desc.build_ipc_gen, &h_slots[3])
                    && (desc.foreign_cap == 0 || grav_s3_get_external_handle(4, desc.foreign_slab, desc.foreign_ipc_gen, &h_slots[4]))
                    && grav_s3_get_external_handle(5, g_grav_leaf_pack, g_grav_leaf_pack_ipc_gen, &h_slots[5])
                    && (src_slab_ptr == nullptr || grav_s3_get_external_handle(6, src_slab_ptr, src_slab_gen, &h_slots[6]));
            if(slabs_ok) {
                h_gens[2] = desc.walk_ipc_gen;
                h_gens[3] = desc.build_ipc_gen;
                h_gens[4] = (desc.foreign_cap > 0) ? desc.foreign_ipc_gen : 0;
                h_gens[5] = g_grav_leaf_pack_ipc_gen;
                h_gens[6] = src_slab_gen;
                gpu_gravity_tree_mark_slab_ipc_exported(0);
                gpu_gravity_tree_mark_slab_ipc_exported(1);
                if(desc.foreign_cap > 0) {gpu_gravity_tree_mark_slab_ipc_exported(2);}
                g_grav_leaf_pack_ipc_exported = 1;
#if defined(GRAVTREE_SOURCE_DEVICE_TU) && (defined(RT_USE_GRAVTREE) || defined(SINK_PHOTONMOMENTUM) || defined(COSMIC_RAY_SUBGRID_LEBRON))
                if(src_slab_ptr != nullptr) {g_grav_src_slab_ipc_exported = 1;}
#endif
            }
        }
        alloc_dt = timediff(t_alloc0, my_second());
        if(slabs_ok) {
            d_targets = (GravS3TargetIn *) g_s3.io_buf;
            Kokkos::DefaultExecutionSpace exec;
            const long cur_tree_gen = force_treebuild_generation();
            cm = grav_s3_tree_cache_match(desc, ctx.maxNodes,
                                          direct_ipc ? 0 : n_local_live,
                                          direct_ipc ? 0 : n_foreign_live,
                                          ctx.treeParticleSlots,
                                          off_walk, off_foreign, off_node_nextnode, off_nextnode);
            if(direct_ipc) {
                /* Direct zero-copy IPC: walk/build/foreign/leaf_pack/src are always live in HBM.
                 * Copy only the tiny (~5 MiB) SharedSpace node_nextnode + Nextnode slabs into
                 * raw-IPC slot 0. When host-touched, use async SDMA Kokkos::deep_copy directly
                 * instead of synchronous ~2 ms hipMemPrefetchAsync page-table migration; once
                 * copied into slot 0, cm.nextnode_warm stays true for the whole tree generation. */
                cm.local_warm = true;
                cm.foreign_warm = cm.nextnode_warm;
                if(!cm.nextnode_warm) {grav_s3_invalidate_tree_cache();}
                if(!cm.nextnode_warm) {
                    const bool nextnode_host_touched =
                        (gpu_gravity_tree_slabs_need_s3_prefetch() & GIZMO_TREE_S3_PF_NEXTNODE) != 0u;
                    bool nextnode_migrated = !nextnode_host_touched;
                    if(nextnode_host_touched) {
                        const double t_pf0 = my_second();
                        void *pf_ptrs[2];
                        size_t pf_lens[2];
                        int npf = 0;
                        if(desc.node_nextnode_slab && node_nextnode_bytes > 0) {
                            pf_ptrs[npf] = const_cast<void *>((const void *) desc.node_nextnode_slab);
                            pf_lens[npf++] = node_nextnode_bytes;
                        }
                        if(ctx.tree_soa.nextnode_aux && nextnode_bytes > 0) {
                            pf_ptrs[npf] = const_cast<void *>((const void *) ctx.tree_soa.nextnode_aux);
                            pf_lens[npf++] = nextnode_bytes;
                        }
                        if(npf > 0) {
                            const unsigned int ok_idx = gizmo_gpu_prefetch_shared_to_device_mask(
                                npf, pf_ptrs, pf_lens, "grav_s3_direct_nextnode");
                            const unsigned int all_bits = (1u << npf) - 1u;
                            if((ok_idx & all_bits) == all_bits) {
                                gpu_gravity_tree_note_slabs_device_migrated(GIZMO_TREE_S3_PF_NEXTNODE);
                                prefetched_mask |= GIZMO_TREE_S3_PF_NEXTNODE;
                                nextnode_migrated = true;
                            }
                            prefetch_dt = timediff(t_pf0, my_second());
                        }
                    }
                    const bool use_hbm_kernel = nextnode_migrated;
                    const double t_copy0 = my_second();
                    copy_t0_recorded = t_copy0;
                    if(!use_hbm_kernel) {
                        using DevBytes = Kokkos::View<char *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
                        using ShdBytes = Kokkos::View<const char *, GIZMO_KOKKOS_SHARED_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
                        copied_bytes = 0;
                        if(desc.node_nextnode_slab && node_nextnode_bytes > 0) {
                            Kokkos::deep_copy(exec,
                                DevBytes(g_s3.tree_buf + off_node_nextnode, node_nextnode_bytes),
                                ShdBytes(reinterpret_cast<const char *>(desc.node_nextnode_slab), node_nextnode_bytes));
                            copied_bytes += node_nextnode_bytes;
                        }
                        if(ctx.tree_soa.nextnode_aux && nextnode_bytes > 0) {
                            Kokkos::deep_copy(exec,
                                DevBytes(g_s3.tree_buf + off_nextnode, nextnode_bytes),
                                ShdBytes(reinterpret_cast<const char *>(ctx.tree_soa.nextnode_aux), nextnode_bytes));
                            copied_bytes += nextnode_bytes;
                        }
                    } else {
                        GravS3CopySegBatch segs{};
                        segs.add(exec, g_s3.tree_buf + off_node_nextnode, desc.node_nextnode_slab, node_nextnode_bytes);
                        segs.add(exec, g_s3.tree_buf + off_nextnode, ctx.tree_soa.nextnode_aux, nextnode_bytes);
                        copied_bytes = segs.total_bytes;
                        segs.flush(exec);
                    }
                } else {
                    copy_t0_recorded = my_second();
                }
                prep_ok = true;
            } else {
            const int topleaf_hi = gpu_tree_topleaf_patch_hi_for_gen(cur_tree_gen);
            if(g_s3.active_warm_predicted && !cm.local_warm) {g_s3.win_underpriced_reallocs++;}
            if(!cm.foreign_warm || !cm.nextnode_warm) {grav_s3_invalidate_tree_cache();}
            const unsigned int pf_mask = gpu_gravity_tree_slabs_need_s3_prefetch();
            if(pf_mask != 0u) {
                const double t_pf0 = my_second();
                void *pf_ptrs[4];
                size_t pf_lens[4];
                unsigned int pf_bits[4];
                int npf = 0;
                if((pf_mask & GIZMO_TREE_S3_PF_WALK) && desc.walk_slab && desc.walk_hot_bytes > 0) {
                    pf_ptrs[npf] = const_cast<void *>(desc.walk_slab);
                    pf_lens[npf] = desc.walk_hot_bytes;
                    pf_bits[npf++] = GIZMO_TREE_S3_PF_WALK;
                }
                if((pf_mask & GIZMO_TREE_S3_PF_FOREIGN) && desc.foreign_slab && desc.foreign_bytes > 0) {
                    pf_ptrs[npf] = const_cast<void *>(desc.foreign_slab);
                    pf_lens[npf] = desc.foreign_bytes;
                    pf_bits[npf++] = GIZMO_TREE_S3_PF_FOREIGN;
                }
                if((pf_mask & GIZMO_TREE_S3_PF_NEXTNODE) && ctx.tree_soa.nextnode_aux && nextnode_bytes > 0) {
                    pf_ptrs[npf] = const_cast<void *>((const void *) ctx.tree_soa.nextnode_aux);
                    pf_lens[npf] = nextnode_bytes;
                    pf_bits[npf++] = GIZMO_TREE_S3_PF_NEXTNODE;
                }
                if((pf_mask & GIZMO_TREE_S3_PF_NEXTNODE) && desc.node_nextnode_slab && node_nextnode_bytes > 0) {
                    pf_ptrs[npf] = const_cast<void *>((const void *) desc.node_nextnode_slab);
                    pf_lens[npf] = node_nextnode_bytes;
                    pf_bits[npf++] = GIZMO_TREE_S3_PF_NEXTNODE;
                }
                if(npf > 0) {
                    const unsigned int ok_idx = gizmo_gpu_prefetch_shared_to_device_mask(
                        npf, pf_ptrs, pf_lens, "grav_s3_tree_slabs");
                    unsigned int migrated_bits = 0u;
                    for(int i = 0; i < npf; ++i) {
                        if(ok_idx & (1u << i)) {migrated_bits |= pf_bits[i];}
                    }
                    if(migrated_bits != 0u) {
                        gpu_gravity_tree_note_slabs_device_migrated(migrated_bits);
                    }
                    prefetch_dt = timediff(t_pf0, my_second());
                    prefetched_mask = migrated_bits;
                }
            }
            const double t_copy0 = my_second();
            copy_t0_recorded = t_copy0;
            GravS3CopySegBatch segs{};
            struct gpu_gravity_tree_walk_field_span_t spans[GRAV_S3_MAX_WALK_SPANS];
            const int nspans = gpu_gravity_tree_walk_hot_field_spans(
                desc.nnodes, desc.suns_cap, desc.foreign_cap, spans, GRAV_S3_MAX_WALK_SPANS);
            if(nspans > 0 && nspans <= GRAV_S3_MAX_WALK_SPANS) {
                const unsigned char *w_src = static_cast<const unsigned char *>(desc.walk_slab);
                unsigned char *w_dst = reinterpret_cast<unsigned char *>(g_s3.tree_buf + off_walk);
                for(int s = 0; s < nspans; ++s) {
                    const size_t base_off = spans[s].byte_offset;
                    const size_t eb = spans[s].elem_bytes;
                    if(n_local_live > 0 && (!cm.local_warm || spans[s].is_drift_mutable)) {
                        segs.add(exec, w_dst + base_off, w_src + base_off, (size_t) n_local_live * eb);
                    }
                    if(n_foreign_live > 0 && (!cm.foreign_warm || spans[s].is_drift_mutable)) {
                        const size_t f_off = base_off + (size_t) ctx.maxNodes * eb;
                        segs.add(exec, w_dst + f_off, w_src + f_off, (size_t) n_foreign_live * eb);
                    }
                }
            } else {
                cm = {false, false, false};
                grav_s3_invalidate_tree_cache();
                segs.add(exec, g_s3.tree_buf + off_walk, desc.walk_slab, desc.walk_hot_bytes);
            }
            if(!cm.foreign_warm && desc.foreign_bytes > 0) {
                segs.add(exec, g_s3.tree_buf + off_foreign, desc.foreign_slab, desc.foreign_bytes);
            }
            if(!cm.nextnode_warm || (!cm.foreign_warm && topleaf_hi >= 0)) {
                segs.add(exec, g_s3.tree_buf + off_node_nextnode, desc.node_nextnode_slab, node_nextnode_bytes);
            }
            if(!cm.nextnode_warm) {
                segs.add(exec, g_s3.tree_buf + off_nextnode, ctx.tree_soa.nextnode_aux, nextnode_bytes);
            }
            segs.add(exec, g_s3.tree_buf + off_leaf_pack, ctx.d_leaf_pack, leaf_pack_bytes);
#ifdef RT_USE_GRAVTREE
            segs.add(exec, g_s3.tree_buf + off_rt_lum, ctx.rt_data.src_lum, rt_lum_bytes);
#ifdef CHIMES_STELLAR_FLUXES
            segs.add(exec, g_s3.tree_buf + off_rt_g0,  ctx.rt_data.src_lum_G0,  rt_chimes_bytes);
            segs.add(exec, g_s3.tree_buf + off_rt_ion, ctx.rt_data.src_lum_ion, rt_chimes_bytes);
#endif
#endif
#ifdef SINK_PHOTONMOMENTUM
            segs.add(exec, g_s3.tree_buf + off_bh_lum,   ctx.sink_data.bh_lum,   bh_lum_bytes);
            segs.add(exec, g_s3.tree_buf + off_bh_angle, ctx.sink_data.bh_angle, bh_angle_bytes);
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
            segs.add(exec, g_s3.tree_buf + off_cr_inject, ctx.cr_data.cr_inject, cr_inj_bytes);
#endif
            copied_bytes = segs.total_bytes;
            segs.flush(exec);

            /* Mirror pending kicks for kicked local nodes into donor_s3_soa.dp (SlabB) from
             * ctx.Extnodes (if host AoS was materialized) or ctx.tree_soa.dp (if AoS is retired). */
            struct gpu_gravity_tree_soa_t donor_s3_soa{};
            if(!gpu_gravity_tree_rebind_soa(desc.nnodes, desc.suns_cap, desc.foreign_cap,
                                            g_s3.tree_buf + off_walk,
                                            g_s3.tree_buf + off_build,
                                            (desc.foreign_cap > 0) ? (g_s3.tree_buf + off_foreign) : nullptr,
                                            (int *) (g_s3.tree_buf + off_node_nextnode),
                                            (int *) (g_s3.tree_buf + off_nextnode),
                                            &donor_s3_soa)
               || !donor_s3_soa.dp) {
                prep_ok = false;
            } else {
                donor_s3_soa.nextnode_aux_size = ctx.treeParticleSlots;
                prep_ok = true;
                const int n_local_ext = IMIN(Numnodestree, IMIN(desc.nnodes, desc.suns_cap - 1));
                const struct extNODE *ext_src = ctx.Extnodes;
                const int tb = ctx.treeBase;
                const unsigned int *bf = donor_s3_soa.bitflags;
                Vec3<MyDouble> *dp_dst = donor_s3_soa.dp;
                const Vec3<MyDouble> *dp_src = ctx.tree_soa.dp;
#ifdef RT_SEPARATELY_TRACK_LUMPOS
                Vec3<MyDouble> *rt_dp_dst = donor_s3_soa.rt_dp;
                const Vec3<MyDouble> *rt_dp_src = ctx.tree_soa.rt_dp;
#endif
#ifdef DM_SCALARFIELD_SCREENING
                Vec3<MyDouble> *dp_dm_dst = donor_s3_soa.dp_dm;
                const Vec3<MyDouble> *dp_dm_src = ctx.tree_soa.dp_dm;
#endif
#ifdef SINK_NODE_MOTION_TRACKED
                Vec3<MyDouble> *sink_dp_dst = donor_s3_soa.sink_dp;
                const Vec3<MyDouble> *sink_dp_src = ctx.tree_soa.sink_dp;
#endif
                if(n_local_ext > 0) {
                    Kokkos::parallel_for("grav_s3_copy_kicked_dp", Kokkos::RangePolicy<>(exec, 0, n_local_ext),
                        KOKKOS_LAMBDA(const int idx) {
                            if(bf[idx] & (1u << BITFLAG_NODEHASBEENKICKED)) {
                                if(ext_src != NULL) {
                                    const int no = tb + idx;
                                    for(int j = 0; j < 3; j++) {dp_dst[idx][j] = (MyDouble) ext_src[no].dp[j];}
#ifdef RT_SEPARATELY_TRACK_LUMPOS
                                    for(int j = 0; j < 3; j++) {rt_dp_dst[idx][j] = (MyDouble) ext_src[no].rt_source_lum_dp[j];}
#endif
#ifdef DM_SCALARFIELD_SCREENING
                                    for(int j = 0; j < 3; j++) {dp_dm_dst[idx][j] = (MyDouble) ext_src[no].dp_dm[j];}
#endif
#ifdef SINK_NODE_MOTION_TRACKED
                                    for(int j = 0; j < 3; j++) {sink_dp_dst[idx][j] = (MyDouble) ext_src[no].sink_dp[j];}
#endif
                                } else {
                                    dp_dst[idx] = dp_src[idx];
#ifdef RT_SEPARATELY_TRACK_LUMPOS
                                    rt_dp_dst[idx] = rt_dp_src[idx];
#endif
#ifdef DM_SCALARFIELD_SCREENING
                                    dp_dm_dst[idx] = dp_dm_src[idx];
#endif
#ifdef SINK_NODE_MOTION_TRACKED
                                    sink_dp_dst[idx] = sink_dp_src[idx];
#endif
                                }
                            }
                        });
                }
            }
            } /* !direct_ipc */
            if(prep_ok) {
                const gpu_grav_walk_ctx_t kctx = ctx;
                Kokkos::parallel_for("grav_s3_pack_targets", Kokkos::RangePolicy<>(exec, 0, assigned),
                    KOKKOS_LAMBDA(const int m) {
                        const int a = kept_n + m;
                        GravS3TargetIn out{};
                        out.orig_slot = a;
                        out.alive = gpu_grav_member_inputs_init(kctx, d_idx[a], out.in);
                        d_targets[m] = out;
                    });
                exec.fence("grav_s3_donor_ready");
                if(gizmo_gpu_check_last_error("grav_s3_pack_targets", assigned)
                   || gizmo_controlled_stop_local_reason() != nullptr) {
                    prep_ok = false;
                }
            } else {
                exec.fence("grav_s3_donor_prep_abort");
            }
            copy_dt = (direct_ipc && cm.nextnode_warm) ? 0.0 : timediff(copy_t0_recorded, my_second());
        }
    } catch(...) {
        try { Kokkos::fence("grav_s3_pack_recover"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003, "gpu_gravtree_s3_donor_launch: prep recovery fence failed",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
        prep_ok = false;
    }
    g_s3.win_prep_alloc_s    += alloc_dt;
    g_s3.win_prep_prefetch_s += prefetch_dt;
    g_s3.win_prep_copy_s     += copy_dt;
    if(!prep_ok) {
        if(!cm.foreign_warm || !cm.nextnode_warm) {grav_s3_invalidate_tree_cache();}
        return decline_early();
    }
    if(cm.foreign_warm) {
        g_s3.win_warm_hits++;
        g_s3.win_warm_copy_s += copy_dt;
    } else if(cm.local_warm) {
        g_s3.win_local_warm_hits++;
        g_s3.win_warm_copy_s += copy_dt;
    } else {
        g_s3.win_cold_copies++;
    }
    if(!cm.foreign_warm || !cm.nextnode_warm) {
        g_s3.tree_cache_stamp = {
            true,
            force_treebuild_generation(),
            gpu_tree_foreign_mutation_generation(),
            gpu_tree_local_static_mutation_generation(),
            gpu_tree_nextnode_mutation_generation(),
            g_s3.local_gen[0],
            desc.walk_slab,
            desc.foreign_slab,
            g_s3.tree_buf,
            desc.nnodes,
            desc.suns_cap,
            desc.foreign_cap,
            ctx.maxNodes,
            direct_ipc ? 0 : n_local_live,
            direct_ipc ? 0 : n_foreign_live,
            ctx.treeParticleSlots,
            off_walk,
            off_foreign,
            off_node_nextnode,
            off_nextnode
        };
    }
    g_s3.active_copied_bytes = copied_bytes;
    g_s3.active_direct_ipc = direct_ipc ? 1 : 0;
    g_s3.active_prefetched_mask = prefetched_mask;
    g_s3.active_dev_sliced = dev_sliced_ok ? 1 : 0;
    g_s3.active_alloc_s = alloc_dt;
    g_s3.active_prefetch_s = prefetch_dt;
    g_s3.active_copy_s = copy_dt;
    g_s3.active_copy_t0 = copy_t0_recorded;

    /* Post READY(ok=1) to all assigned helpers and pre-post DONE receives. */
    g_s3.active_n_recv = 0;
    g_s3.active_assigned = assigned;
    g_s3.active_walk_mode = walk_mode;
    g_s3.active_off_io_results = off_io_results;

    for(int h = 0; h < g_s3.n_helpers; h++) {
        GravS3ReadyMsg &m = g_s3.active_ready_msgs[h];
        memset(&m, 0, sizeof(m));
        m.ok                = (g_s3.helpers[h].slice_len > 0) ? 1 : 0;
        m.direct_ipc        = direct_ipc ? 1 : 0;
        m.donor_node_rank   = GizmoNodeRankOfTask;
        m.slice_offset      = g_s3.helpers[h].slice_offset;
        m.slice_len         = g_s3.helpers[h].slice_len;
        m.max_steps         = cap_steps;
        m.walk_mode         = walk_mode;
        m.treeBase          = ctx.treeBase;
        m.treeParticleSlots = ctx.treeParticleSlots;
        m.maxNodes          = ctx.maxNodes;
        m.maxForeignNodes   = ctx.maxForeignNodes;
        m.nnodes            = desc.nnodes;
        m.suns_cap          = desc.suns_cap;
        m.foreign_cap       = desc.foreign_cap;
        m.leaf_pack_count   = ctx.leaf_pack_count;
#ifdef GRAVITY_HYBRID_OPENING_CRIT
        m.is_first_step     = ctx.is_first_step;
#endif
        m.ti                = ctx.ti;
#ifdef PMGRID
        m.pm_rcut           = ctx.pm.rcut;
        m.pm_rcut2          = ctx.pm.rcut2;
        m.pm_asmthfac       = ctx.pm.asmthfac;
#endif
        m.off_walk          = off_walk;
        m.off_build         = off_build;
        m.off_foreign       = off_foreign;
        m.off_node_nextnode = off_node_nextnode;
        m.off_nextnode      = off_nextnode;
        m.off_leaf_pack     = off_leaf_pack;
#ifdef RT_USE_GRAVTREE
        m.off_rt_lum        = off_rt_lum;
#ifdef CHIMES_STELLAR_FLUXES
        m.off_rt_g0         = off_rt_g0;
        m.off_rt_ion        = off_rt_ion;
#endif
#endif
#ifdef SINK_PHOTONMOMENTUM
        m.off_bh_lum        = off_bh_lum;
        m.off_bh_angle      = off_bh_angle;
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
        m.off_cr_inject     = off_cr_inject;
        m.cr_t_max_cr       = ctx.cr_data.t_max_cr;
#endif
        m.off_io_results    = off_io_results;
        for(int s = 0; s < GRAV_S3_MAX_IPC_SLOTS; ++s) {
            m.gen[s]     = h_gens[s];
            m.handles[s] = h_slots[s];
        }

        MPI_Isend(&m, (int) sizeof(GravS3ReadyMsg), MPI_BYTE,
                  g_s3.helpers[h].helper_node_rank, GRAV_S3_TAG_READY, GizmoNodeComm, &g_s3.active_send_reqs[h]);
        if(m.ok) {
            g_s3.exported[0] = 1;
            g_s3.exported[1] = 1;
            if(direct_ipc) {
                gpu_gravity_tree_mark_slab_ipc_exported(0);
                gpu_gravity_tree_mark_slab_ipc_exported(1);
                if(desc.foreign_cap > 0) {gpu_gravity_tree_mark_slab_ipc_exported(2);}
                g_grav_leaf_pack_ipc_exported = 1;
#if defined(GRAVTREE_SOURCE_DEVICE_TU) && (defined(RT_USE_GRAVTREE) || defined(SINK_PHOTONMOMENTUM) || defined(COSMIC_RAY_SUBGRID_LEBRON))
                if(src_slab_ptr != nullptr) {g_grav_src_slab_ipc_exported = 1;}
#endif
            }
            MPI_Irecv(&g_s3.active_done_msgs[h], (int) sizeof(GravS3DoneMsg), MPI_BYTE,
                      g_s3.helpers[h].helper_node_rank, GRAV_S3_TAG_DONE, GizmoNodeComm,
                      &g_s3.active_recv_reqs[g_s3.active_n_recv++]);
        }
    }
    g_s3.ready_sent = 1;
    g_s3.active_kept_work = kept_work;
    g_s3.active_ready_at = my_second();
    g_s3.active_prep_s = timediff(t_prep0, g_s3.active_ready_at);
    g_s3.win_donor_prep_s += g_s3.active_prep_s;
    if(kept_n_out) {*kept_n_out = kept_n;}
    if(walk_mode_out) {*walk_mode_out = walk_mode;}
    return true;
}

static void gpu_grav_mark_failed_range(int *d_failed, int begin, int end, int val, bool is_device_only)
{
    if(!d_failed || begin >= end) {return;}
    const int n = end - begin;
    if(is_device_only) {
        try {
            Kokkos::parallel_for("grav_mark_failed_range", Kokkos::RangePolicy<>(0, n),
                KOKKOS_LAMBDA(const int k) { d_failed[begin + k] = val; });
            Kokkos::fence("grav_mark_failed_range");
        } catch(...) {}
    } else {
        for(int a = begin; a < end; a++) {d_failed[a] = val;}
    }
}

static void gpu_gravtree_s3_donor_collect(const gpu_grav_walk_ctx_t &ctx, const int *d_idx, int num_active,
                                          int kept_n, bool donor_walk_threw, bool scratch_is_device_only,
                                          Vec3<double> *d_acc, int *d_ninter, double *d_pot, int *d_failed,
                                          int *d_fail_by_reason)
{
    const double t_wait0 = my_second();
    MPI_Waitall(g_s3.n_helpers, g_s3.active_send_reqs, MPI_STATUSES_IGNORE);
    if(g_s3.active_n_recv > 0) {
        MPI_Waitall(g_s3.active_n_recv, g_s3.active_recv_reqs, MPI_STATUSES_IGNORE);
    }
    g_s3.win_donor_wait_s += timediff(t_wait0, my_second());

    if(donor_walk_threw) {
        try { Kokkos::fence("grav_s3_donor_walk_recover"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003, "gpu_gravtree_s3_donor_collect: recovery fence failed",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
        gpu_grav_mark_failed_range(d_failed, 0, num_active, 1, scratch_is_device_only);
        gizmo_request_controlled_stop(90009001, "gpu_gravtree_s3_donor_collect: donor kept walk threw",
                                      __FILE__, __LINE__, __FUNCTION__);
        return;
    }

    const double t_commit0 = my_second();
    auto *d_targets = (GravS3TargetIn *) g_s3.io_buf;
    auto *d_results = (GravS3ResultOut *) (g_s3.io_buf + g_s3.active_off_io_results);

    /* Commit completed helper slices and replay any failed/declined/packet-giveup targets natively
     * (preserving cooperative packet schedule and addition order on helper declines). */
    int total_replay = 0;
    int had_decline = 0;
    int accepted_helpers = 0;
    int accepted_targets = 0;
    try {
        for(int h = 0; h < g_s3.n_helpers; h++) {
            const int off = g_s3.helpers[h].slice_offset;
            const int len = g_s3.helpers[h].slice_len;
            if(len <= 0) {continue;}
            if(g_s3.active_done_msgs[h].ok && !g_s3.active_done_msgs[h].had_fault_or_shortfall) {
                accepted_helpers++;
                accepted_targets += len;
                const gpu_grav_walk_ctx_t kctx = ctx;
                int n_slice_replay = 0;
                Kokkos::parallel_reduce("grav_s3_commit_leased", Kokkos::RangePolicy<>(0, len),
                    KOKKOS_LAMBDA(const int k, int &nrep) {
                        const int m = off + k;
                        const GravS3TargetIn tgt = d_targets[m];
                        const int a = tgt.orig_slot;
                        const GravS3ResultOut res = d_results[m];
                        if(res.status == 0) {
                            if(!tgt.alive) {
                                d_acc[a] = Vec3<double>{0, 0, 0};
                                d_ninter[a] = 0;
                                d_pot[a] = 0.0;
                            } else {
                                gpu_grav_member_finish(kctx, tgt.in, res.core, res.pair, res.optional,
                                                       d_acc[a], d_ninter[a], d_pot[a]);
                            }
                            d_failed[a] = 0;
                        } else if(res.status == 2) {
                            /* Broken/malformed tree detected by helper PBFS: leave for host fallback (status 6),
                             * never select for unlimited donor flat DFS (filter_status == 4). */
                            d_failed[a] = 6;
                        } else {
                            d_failed[a] = 4;
                            nrep++;
                        }
                    }, n_slice_replay);
                total_replay += n_slice_replay;
            } else {
                had_decline = 1;
                g_s3.win_fallbacks++;
                const int begin_a = kept_n + off;
                int coop_rc = 1;
                if(g_s3.active_walk_mode == 1) {
                    coop_rc = gpu_gravtree_walk_pbfs_single_wg(ctx, d_idx + begin_a, len,
                                                               d_acc + begin_a, d_ninter + begin_a, d_pot + begin_a,
                                                               d_failed + begin_a, d_fail_by_reason, nullptr, true);
                    if(coop_rc != 0) {
                        GpuGravPacketWalk<GravPacketSingleTeamPolicy> f;
                        f.ctx = ctx; f.d_idx = d_idx + begin_a; f.n_cand = len;
                        f.d_acc = d_acc + begin_a; f.d_ninter = d_ninter + begin_a; f.d_pot = d_pot + begin_a;
                        f.d_failed = d_failed + begin_a; f.d_fail_by_reason = d_fail_by_reason;
                        coop_rc = gpu_grav_packet_launch_row(f, g_grav_coop_rows[0], 0, 0,
                                                             "grav_s3_decline_packets_single", nullptr);
                    }
                } else if(g_s3.active_walk_mode == 2) {
                    GpuGravPacketWalk<GravPacketMaskedTeamPolicy> f;
                    f.ctx = ctx; f.d_idx = d_idx + begin_a; f.n_cand = len;
                    f.d_acc = d_acc + begin_a; f.d_ninter = d_ninter + begin_a; f.d_pot = d_pot + begin_a;
                    f.d_failed = d_failed + begin_a; f.d_fail_by_reason = d_fail_by_reason;
                    coop_rc = gpu_grav_packet_launch_row(f, g_grav_coop_rows[0], 0, 0,
                                                         "grav_s3_decline_packets_team", nullptr);
                }
                if(coop_rc == 0) {
                    int n_pkt_fail = 0;
                    Kokkos::parallel_reduce("grav_s3_decline_pkt_scan", Kokkos::RangePolicy<>(0, len),
                        KOKKOS_LAMBDA(const int k, int &nf) {
                            if(d_failed[begin_a + k] == 1) {
                                d_failed[begin_a + k] = 4;
                                nf++;
                            }
                        }, n_pkt_fail);
                    total_replay += n_pkt_fail;
                } else {
                    total_replay += len;
                    Kokkos::parallel_for("grav_s3_mark_fallback", Kokkos::RangePolicy<>(0, len),
                        KOKKOS_LAMBDA(const int k) {
                            d_failed[begin_a + k] = 4;
                        });
                }
            }
        }
        Kokkos::fence("grav_s3_commit_done");
        gizmo_gpu_check_last_error("grav_s3_commit_leased", g_s3.active_assigned);
        if(total_replay > 0) {
            gpu_gravtree_run_flat_pass(ctx, d_idx, NULL, num_active, /*filter_status=*/4, /*max_steps=*/0,
                                       d_acc, d_ninter, d_pot, d_failed, NULL, NULL, NULL, NULL);
        }
    } catch(...) {
        try { Kokkos::fence("grav_s3_commit_recover"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003, "gpu_gravtree_s3_donor_collect: commit recovery fence failed",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
        gpu_grav_mark_failed_range(d_failed, kept_n, num_active, 1, scratch_is_device_only);
        gizmo_request_controlled_stop(90009001, "gpu_gravtree_s3_donor_collect: commit/replay threw",
                                      __FILE__, __LINE__, __FUNCTION__);
        return;
    }

    if(accepted_helpers > 0) {
        const double kept_s = timediff(g_s3.active_ready_at, t_wait0);
        if(total_replay == 0 && !had_decline && kept_s > 0.0 && g_s3.active_kept_work > 0) {
            const double rate = g_s3.active_kept_work / kept_s;
            const double prep_work = rate * g_s3.active_prep_s;
            const double result_work = rate * timediff(t_commit0, my_second());
            const bool copy_is_pure = (!g_s3.active_forced_lp || g_s3.active_dev_sliced);
            /* Self-healing unprefetched XNACK fault detector: only fire for non-direct bulk slab
             * copies (>50 MiB class). On direct_ipc, copied_bytes is only ~5 MiB of nextnode while
             * active_copy_s spans grav_s3_pack_targets + prior default-stream GPU work through
             * grav_s3_donor_ready, so <5 GB/s over 15 ms false-latches GIZMO_TREE_S3_PF_NEXTNODE. */
            const bool unprefetched_xnack_spike =
                (!g_s3.active_direct_ipc
                 && copy_is_pure && (g_s3.active_prefetched_mask & GIZMO_TREE_S3_PF_WALK) == 0u
                 && g_s3.active_copy_s > 0.015
                 && g_s3.active_copied_bytes > 0
                 && ((double) g_s3.active_copied_bytes / g_s3.active_copy_s) < 5.0e9);
            if(unprefetched_xnack_spike) {
                gpu_gravity_tree_note_slabs_host_touched(GIZMO_TREE_S3_PF_ALL);
            }
            /* Smooth isolated queue or allocator delays without adding a calibration pass.
             * Avoid updating g_s3.prep_work when forced_lp ran or on an unprefetched XNACK spike
             * so est_prep_work never double-counts forced-LP or absorbs a page-fault outlier. */
            if(!g_s3.active_forced_lp && !unprefetched_xnack_spike) {
                g_s3.prep_work = (g_s3.prep_work > 0.0) ? (0.75 * g_s3.prep_work + 0.25 * prep_work) : prep_work;
            }
            g_s3.result_work = (g_s3.result_work > 0.0) ? (0.75 * g_s3.result_work + 0.25 * result_work) : result_work;
            if((g_s3.active_prefetched_mask & GIZMO_TREE_S3_PF_ALL) != 0u
               && g_s3.active_prefetch_s > 0.0) {
                const double pf_w = rate * g_s3.active_prefetch_s;
                g_s3.prefetch_work = (g_s3.prefetch_work > 0.0)
                    ? (0.75 * g_s3.prefetch_work + 0.25 * pf_w) : pf_w;
            }
            if(copy_is_pure && !unprefetched_xnack_spike && g_s3.active_copied_bytes > 0 && g_s3.active_copy_s > 0.0) {
                const double wpb = (rate * g_s3.active_copy_s) / (double) g_s3.active_copied_bytes;
                const double non_fixed = g_s3.active_copy_s + g_s3.active_prefetch_s;
                const double fixed_s = (g_s3.active_prep_s > non_fixed) ? (g_s3.active_prep_s - non_fixed) : 0.0;
                const double fixed_w = rate * fixed_s;
                g_s3.copy_work_per_byte = (g_s3.copy_work_per_byte > 0.0)
                    ? (0.75 * g_s3.copy_work_per_byte + 0.25 * wpb) : wpb;
                if(!g_s3.active_forced_lp) {
                    g_s3.prep_fixed_work = (g_s3.prep_fixed_work > 0.0)
                        ? (0.75 * g_s3.prep_fixed_work + 0.25 * fixed_w) : fixed_w;
                }
            }
            if(!unprefetched_xnack_spike && g_s3.active_forced_lp && g_s3.active_forced_lp_npart > 0 && g_s3.active_forced_lp_t0 > 0.0) {
                /* Measure full incremental forced eager source + leaf-pack cost separately from slab D2D copy.
                 * When dev_sliced fenced before t_copy0, active_copy_t0 already marks eager-prep completion. */
                double flp_s = 0.0;
                if(g_s3.active_dev_sliced && g_s3.active_copy_t0 > g_s3.active_forced_lp_t0) {
                    flp_s = timediff(g_s3.active_forced_lp_t0, g_s3.active_copy_t0)
                          - g_s3.active_alloc_s - g_s3.active_prefetch_s;
                } else if(g_s3.copy_work_per_byte > 0.0 && rate > 0.0) {
                    const double total_forced_s = timediff(g_s3.active_forced_lp_t0, g_s3.active_ready_at);
                    const double est_copy_s = (g_s3.copy_work_per_byte * (double) g_s3.active_copied_bytes) / rate;
                    flp_s = total_forced_s - g_s3.active_alloc_s - g_s3.active_prefetch_s - est_copy_s;
                }
                if(flp_s > 0.0) {
                    const double flp_wpp = (rate * flp_s) / (double) g_s3.active_forced_lp_npart;
                    g_s3.forced_lp_work_per_part = (g_s3.forced_lp_work_per_part > 0.0)
                        ? (0.75 * g_s3.forced_lp_work_per_part + 0.25 * flp_wpp) : flp_wpp;
                }
            }
            /* Calibrate XGMI helper_eff from measured helper walk time vs donor local rate. */
            if(!unprefetched_xnack_spike && rate > 0.0) {
                double sum_eff = 0.0;
                int n_eff = 0;
                for(int h = 0; h < g_s3.n_helpers; ++h) {
                    if(g_s3.helpers[h].slice_len > 0 && g_s3.helpers[h].planned_cap_work > 0
                       && g_s3.active_done_msgs[h].ok && !g_s3.active_done_msgs[h].had_fault_or_shortfall
                       && g_s3.active_done_msgs[h].help_s > 1.0e-5) {
                        const double h_rate = (double) g_s3.helpers[h].planned_cap_work / g_s3.active_done_msgs[h].help_s;
                        double eff = h_rate / rate;
                        if(eff < 0.35) {eff = 0.35;}
                        if(eff > 0.95) {eff = 0.95;}
                        sum_eff += eff;
                        n_eff++;
                    }
                }
                if(n_eff > 0) {
                    const double obs_eff = sum_eff / (double) n_eff;
                    const double prev_eff = (g_s3.helper_eff >= 0.35 && g_s3.helper_eff <= 0.95) ? g_s3.helper_eff : 0.70;
                    g_s3.helper_eff = 0.75 * prev_eff + 0.25 * obs_eff;
                }
            }
        }
        g_s3.win_leased_calls++;
        g_s3.win_slices += (unsigned long long) accepted_helpers;
        g_s3.win_leased_targets += (unsigned long long) accepted_targets;
    }
}

template <int TeamSize>
static int gpu_gravtree_s3_walk_pbfs_as(const gpu_grav_walk_ctx_t &ctx, const GravS3TargetIn *peer_targets,
                                        GravS3ResultOut *helper_res, int slice_len, const char *kernel_name)
{
    GpuGravPbfsWalk<TeamSize, false, true> f;
    f.ctx = ctx; f.d_idx = nullptr; f.n_cand = slice_len;
    f.d_acc = nullptr; f.d_ninter = nullptr; f.d_pot = nullptr;
    f.d_failed = nullptr; f.d_fail_by_reason = nullptr;
    f.split_k = 1; f.d_split_slots = nullptr; f.d_split_arrive = nullptr;
    f.s3_targets = peer_targets; f.s3_results = helper_res;
    const size_t sbytes = GpuGravPbfsWalk<TeamSize, false, true>::plan.bytes;
    if(gpu_grav_walk_team_size_max<TeamSize>(f, sbytes) < TeamSize) {return 1;}
    return gpu_grav_walk_team_launch<TeamSize>(kernel_name, slice_len, TeamSize, sbytes, f, 0, /*fence_after=*/false);
}

static int gpu_gravtree_s3_walk_packets(const gpu_grav_walk_ctx_t &ctx, const GravS3TargetIn *peer_targets,
                                        GravS3ResultOut *helper_res, int slice_len, int walk_mode)
{
    if(walk_mode == 1) {
        if(gpu_gravtree_s3_walk_pbfs_as<256>(ctx, peer_targets, helper_res, slice_len, "grav_s3_helper_pbfs_256") == 0) {return 0;}
        if(gpu_gravtree_s3_walk_pbfs_as<128>(ctx, peer_targets, helper_res, slice_len, "grav_s3_helper_pbfs_128") == 0) {return 0;}
        return gpu_gravtree_s3_walk_pbfs_as<64>(ctx, peer_targets, helper_res, slice_len, "grav_s3_helper_pbfs_64");
    }
    if(walk_mode == 2) {
        GpuGravPacketWalk<GravPacketMaskedTeamPolicy, true> f;
        f.ctx = ctx; f.d_idx = nullptr; f.n_cand = slice_len;
        f.d_acc = nullptr; f.d_ninter = nullptr; f.d_pot = nullptr;
        f.d_failed = nullptr; f.d_fail_by_reason = nullptr;
        f.s3_targets = peer_targets; f.s3_results = helper_res;
        return gpu_grav_packet_launch_row(f, g_grav_coop_rows[0], 0, 0, "grav_s3_helper_packets_team", nullptr, /*fence_after=*/false);
    }
    return 1;
}

extern "C" void gpu_gravtree_s3_node_finish(void)
{
    if(g_s3.role == S3_ROLE_DONOR && !g_s3.ready_sent) {
        grav_s3_send_donor_abort();
    } else if(g_s3.role == S3_ROLE_HELPER && g_s3.assigned_donor >= 0) {
        GravS3ReadyMsg msg{};
        MPI_Recv(&msg, (int) sizeof(GravS3ReadyMsg), MPI_BYTE,
                 g_s3.assigned_donor, GRAV_S3_TAG_READY, GizmoNodeComm, MPI_STATUS_IGNORE);
        if(msg.ok && msg.slice_len > 0) {
            const double t_help0 = my_second();
            GravS3DoneMsg done{};
            done.ok = 0;

            /* Decline helper execution gracefully if helper hit a stop/error during its own walk or lacks pre-initialized tables/headroom. */
            try {
            const bool tables_prewarmed = true
#ifdef PMGRID
                && (g_d_shortrange_tab != nullptr)
#endif
#ifdef GIZMO_GPU_EWALD_POT_CORRECTION
                && gpu_ewald_pot_table_is_ready()
#endif
                ;
            /* Cover status allocations and the backend's level-1 team pool. */
            constexpr size_t helper_headroom = 64ULL << 20;
            const bool helper_healthy = (tables_prewarmed
                                         && gizmo_controlled_stop_local_reason() == nullptr
                                         && gizmo_gpu_device_has_error() == 0
                                         && gizmo_gpu_let_hbm_fits(helper_headroom)
                                         && gizmo_device_has_room(helper_headroom, 0.5));
            if(helper_healthy) {
            void *peer_tree_raw = grav_s3_open_peer_slot(msg.donor_node_rank, 0, msg.gen[0], msg.handles[0]);
            void *peer_io_raw   = grav_s3_open_peer_slot(msg.donor_node_rank, 1, msg.gen[1], msg.handles[1]);
            void *peer_walk_ptr = nullptr;
            void *peer_build_ptr = nullptr;
            void *peer_foreign_ptr = nullptr;
            void *peer_lp_ptr = nullptr;
            void *peer_src_ptr = nullptr;
            bool handles_ok = (peer_tree_raw != nullptr && peer_io_raw != nullptr);
            if(handles_ok && msg.direct_ipc) {
                peer_walk_ptr    = grav_s3_open_peer_slot(msg.donor_node_rank, 2, msg.gen[2], msg.handles[2]);
                peer_build_ptr   = grav_s3_open_peer_slot(msg.donor_node_rank, 3, msg.gen[3], msg.handles[3]);
                peer_foreign_ptr = (msg.foreign_cap > 0)
                                 ? grav_s3_open_peer_slot(msg.donor_node_rank, 4, msg.gen[4], msg.handles[4]) : nullptr;
                peer_lp_ptr      = grav_s3_open_peer_slot(msg.donor_node_rank, 5, msg.gen[5], msg.handles[5]);
                peer_src_ptr     = (msg.gen[6] != 0)
                                 ? grav_s3_open_peer_slot(msg.donor_node_rank, 6, msg.gen[6], msg.handles[6]) : nullptr;
                handles_ok = (peer_walk_ptr != nullptr && peer_build_ptr != nullptr && peer_lp_ptr != nullptr
                           && (msg.foreign_cap == 0 || peer_foreign_ptr != nullptr)
                           && (msg.gen[6] == 0 || peer_src_ptr != nullptr));
            } else if(handles_ok) {
                peer_walk_ptr    = (char *) peer_tree_raw + msg.off_walk;
                peer_build_ptr   = (char *) peer_tree_raw + msg.off_build;
                peer_foreign_ptr = (msg.foreign_cap > 0) ? ((char *) peer_tree_raw + msg.off_foreign) : nullptr;
                peer_lp_ptr      = (char *) peer_tree_raw + msg.off_leaf_pack;
                peer_src_ptr     = peer_tree_raw;
            }
            struct gpu_gravity_tree_soa_t peer_soa{};
            const bool soa_ok = handles_ok
                && gpu_gravity_tree_rebind_soa(
                    msg.nnodes, msg.suns_cap, msg.foreign_cap,
                    peer_walk_ptr,
                    peer_build_ptr,
                    peer_foreign_ptr,
                    (int *) ((char *) peer_tree_raw + msg.off_node_nextnode),
                    (int *) ((char *) peer_tree_raw + msg.off_nextnode),
                    &peer_soa);
            if(soa_ok) {peer_soa.nextnode_aux_size = msg.treeParticleSlots;}

            struct DriftKickTableView tables_snap{};
            const bool tables_ok = soa_ok && (drift_kick_table_mirror_refresh(&tu_drift_kick_table_dev, &tables_snap, /*stop_on_oom=*/false) == 0);
#ifdef PMGRID
            const bool pm_ok = tables_ok && (gpu_shortrange_tables_acquire() == 0);
#else
            const bool pm_ok = tables_ok;
#endif
            struct gpu_ewald_pot_data_t ewald_snap{};
            ewald_snap.potcorr = nullptr; ewald_snap.fac_intp = 0.0; ewald_snap.active = 0;
#ifdef GIZMO_GPU_EWALD_POT_CORRECTION
            const bool ewald_ok = pm_ok && (gpu_ewald_acquire_pot_data(&ewald_snap) == 0);
#else
            const bool ewald_ok = pm_ok;
#endif
            /* Ensure helper-local result buffer + counters. */
            bool buf_ok = ewald_ok;
            if(buf_ok && ((size_t) msg.slice_len > g_s3.helper_res_cap || !g_s3.helper_res_dev)) {
                size_t want_n = (size_t) msg.slice_len + ((size_t) msg.slice_len >> 2);
                size_t want_b = want_n * sizeof(GravS3ResultOut);
                if(!gizmo_device_has_room(want_b, 0.70) || !gizmo_gpu_let_hbm_fits(want_b + helper_headroom)) {
                    want_n = (size_t) msg.slice_len;
                    want_b = want_n * sizeof(GravS3ResultOut);
                }
                if(gizmo_device_has_room(want_b, 0.70) && gizmo_gpu_let_hbm_fits(want_b + helper_headroom)) {
                    if(g_s3.helper_res_dev) {
                        Kokkos::fence("grav_s3_helper_res_grow");
                        gizmo_gpu_free_device_unfenced(g_s3.helper_res_dev);
                        g_s3.helper_res_dev = nullptr;
                        g_s3.helper_res_cap = 0;
                    }
                    g_s3.helper_res_dev = (GravS3ResultOut *) gizmo_gpu_alloc_device(want_b, "grav_s3_helper_res");
                    if(g_s3.helper_res_dev) {g_s3.helper_res_cap = want_n;}
                }
                if(!g_s3.helper_res_dev || g_s3.helper_res_cap < (size_t) msg.slice_len) {buf_ok = false;}
            }
            if(buf_ok && !g_s3.helper_strag_dev) {
                g_s3.helper_strag_dev = (int *) gizmo_gpu_alloc_shared(sizeof(int), "grav_s3_helper_strag");
                if(!g_s3.helper_strag_dev) {buf_ok = false;}
            }
            if(buf_ok && !g_s3.helper_tf_dev) {
                g_s3.helper_tf_dev = (struct gpu_grav_time_fault_t *) gizmo_gpu_alloc_shared(sizeof(struct gpu_grav_time_fault_t), "grav_s3_helper_tf");
                if(!g_s3.helper_tf_dev) {buf_ok = false;}
            }

            if(buf_ok) {
                /* Reset helper shortfall counters (helper's own walk already flushed its shortfalls). */
                gpu_grav_reset_shortfall_nodes();
                g_s3.helper_strag_dev[0] = 0;
                memset(g_s3.helper_tf_dev, 0, sizeof(struct gpu_grav_time_fault_t));

                gpu_grav_walk_ctx_t peer_ctx{};
                peer_ctx.treeBase          = msg.treeBase;
                peer_ctx.treeParticleSlots = msg.treeParticleSlots;
                peer_ctx.maxNodes          = msg.maxNodes;
                peer_ctx.maxForeignNodes   = msg.maxForeignNodes;
                peer_ctx.P_dev             = nullptr;
                peer_ctx.CellP_dev         = nullptr;
                peer_ctx.ti                = msg.ti;
                peer_ctx.tree_soa          = peer_soa;
                peer_ctx.Extnodes          = nullptr;
                peer_ctx.tables            = tables_snap;
                peer_ctx.time_fault        = g_s3.helper_tf_dev;
#ifdef GRAVITY_HYBRID_OPENING_CRIT
                peer_ctx.is_first_step     = msg.is_first_step;
#endif
#ifdef PMGRID
                peer_ctx.pm.rcut           = msg.pm_rcut;
                peer_ctx.pm.rcut2          = msg.pm_rcut2;
                peer_ctx.pm.asmthfac       = msg.pm_asmthfac;
                peer_ctx.pm.shortrange_tab = g_d_shortrange_tab;
#ifdef EVALPOTENTIAL
                peer_ctx.pm.shortrange_pot_tab = g_d_shortrange_pot_tab;
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
                peer_ctx.pm.shortrange_tidal_tab = g_d_shortrange_tidal_tab;
#endif
#endif
                peer_ctx.use_lazy_source   = false;
                peer_ctx.ewald_pot         = ewald_snap;
                peer_ctx.d_leaf_pack       = (const gpu_grav_leaf_pack_t *) peer_lp_ptr;
                peer_ctx.leaf_pack_count   = msg.leaf_pack_count;
#ifdef RT_USE_GRAVTREE
                peer_ctx.rt_data.src_lum   = (MyFloat *) ((char *) peer_src_ptr + msg.off_rt_lum);
#ifdef CHIMES_STELLAR_FLUXES
                peer_ctx.rt_data.src_lum_G0  = (double *) ((char *) peer_src_ptr + msg.off_rt_g0);
                peer_ctx.rt_data.src_lum_ion = (double *) ((char *) peer_src_ptr + msg.off_rt_ion);
#endif
#endif
#ifdef SINK_PHOTONMOMENTUM
                peer_ctx.sink_data.bh_lum   = (MyFloat *) ((char *) peer_src_ptr + msg.off_bh_lum);
                peer_ctx.sink_data.bh_angle = (Vec3<MyFloat> *) ((char *) peer_src_ptr + msg.off_bh_angle);
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
                peer_ctx.cr_data.cr_inject = (MyFloat *) ((char *) peer_src_ptr + msg.off_cr_inject);
                peer_ctx.cr_data.t_max_cr  = msg.cr_t_max_cr;
#endif

                const auto *peer_targets = (const GravS3TargetIn *) peer_io_raw + msg.slice_offset;
                auto *peer_results = (GravS3ResultOut *) ((char *) peer_io_raw + msg.off_io_results) + msg.slice_offset;

                GIZMO_GPU_ENSURE_ALL_FRESH();
                Kokkos::DefaultExecutionSpace exec;
                bool walk_ok = true;
                int s3_pkt_rc = 1;
                if(msg.walk_mode != 0) {
                    s3_pkt_rc = gpu_gravtree_s3_walk_packets(peer_ctx, peer_targets, g_s3.helper_res_dev,
                                                             msg.slice_len, msg.walk_mode);
                    /* On cooperative launch refusal, decline cleanly (donor replays in exact schedule)
                     * rather than silently switching to flat with a different addition order. */
                    if(s3_pkt_rc != 0) {walk_ok = false;}
                } else {
                    gpu_gravtree_run_s3_helper_walk(peer_ctx, peer_targets, g_s3.helper_res_dev,
                                                    msg.slice_len, msg.max_steps,
                                                    msg.max_steps > 0 ? g_s3.helper_strag_dev : nullptr);
                }
                if(walk_ok && gizmo_controlled_stop_local_reason() == nullptr) {
                    grav_s3_copy_gpu_bytes(exec, peer_results, g_s3.helper_res_dev,
                                           (size_t) msg.slice_len * sizeof(GravS3ResultOut), "grav_s3_helper_copy_res");
                    exec.fence("grav_s3_helper_done");
                    if(gizmo_gpu_check_last_error("grav_s3_helper_walk", msg.slice_len)
                       || gizmo_controlled_stop_local_reason() != nullptr) {walk_ok = false;}
                } else {
                    walk_ok = false;
                }

                const int had_issue = (g_inv_fterm_aggregate != 0 || g_unship_aggregate != 0
                                       || g_s3.helper_tf_dev->n_particles != 0 || g_s3.helper_tf_dev->n_nodes != 0) ? 1 : 0;
                gpu_grav_reset_shortfall_nodes();

                if(walk_ok) {
                    done.ok = 1;
                    done.n_strag = (s3_pkt_rc != 0 && msg.max_steps > 0) ? g_s3.helper_strag_dev[0] : 0;
                    done.had_fault_or_shortfall = had_issue;
                }
            }
            }
            } catch(...) {
                try { Kokkos::fence("grav_s3_helper_recover"); }
                catch(...) {
                    gizmo_fatal_hard_exit_reviewed(90009003, "gpu_gravtree_s3_node_finish: helper recovery fence failed",
                                                  __FILE__, __LINE__, __FUNCTION__);
                }
                done.ok = 0;
            }
            const double help_dt = timediff(t_help0, my_second());
            done.help_s = help_dt;
            g_s3.win_helper_walk_s += help_dt;
            if(done.ok && !done.had_fault_or_shortfall) {
                g_gpu_gravity_walk_s += help_dt;
                g_gpu_gravity_walk_active += msg.slice_len;
            }
            MPI_Send(&done, (int) sizeof(GravS3DoneMsg), MPI_BYTE,
                     g_s3.assigned_donor, GRAV_S3_TAG_DONE, GizmoNodeComm);
        }
    }
    g_s3.role = S3_ROLE_NONE;
    g_s3.ready_sent = 0;
    g_s3.assigned_donor = -1;
    g_s3.n_helpers = 0;
    g_s3.planned_total_lease_work = 0;
}

extern "C" void gpu_gravtree_s3_report_window(long long call_count)
{
    unsigned long long loc_u[9] = {g_s3.win_leased_calls, g_s3.win_slices, g_s3.win_leased_targets,
                                   g_s3.win_fallbacks, g_s3.win_declined_offers,
                                   g_s3.win_warm_hits, g_s3.win_local_warm_hits, g_s3.win_cold_copies,
                                   g_s3.win_underpriced_reallocs};
    unsigned long long glob_u[9] = {};
    double loc_d[7] = {g_s3.win_donor_prep_s, g_s3.win_prep_alloc_s, g_s3.win_prep_prefetch_s,
                       g_s3.win_prep_copy_s, g_s3.win_helper_walk_s, g_s3.win_donor_wait_s, g_s3.win_warm_copy_s};
    double glob_d[7] = {};
    MPI_Allreduce(loc_u, glob_u, 9, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(loc_d, glob_d, 7, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    if(ThisTask == 0 && (glob_u[0] > 0 || glob_u[3] > 0 || glob_u[4] > 0)) {
        printf("..grav_s3 (calls=%lld): donor_calls=%llu slices=%llu leased_targets=%llu fallbacks=%llu declined_offers=%llu warm=%llu(loc=%llu) cold=%llu realloc=%llu | sum_ms prep=%.2f(alloc=%.2f pf=%.2f copy=%.2f warm_copy=%.2f) help=%.2f wait=%.2f\n",
               call_count, glob_u[0], glob_u[1], glob_u[2], glob_u[3], glob_u[4],
               glob_u[5], glob_u[6], glob_u[7], glob_u[8],
               1.0e3 * glob_d[0], 1.0e3 * glob_d[1], 1.0e3 * glob_d[2], 1.0e3 * glob_d[3], 1.0e3 * glob_d[6],
               1.0e3 * glob_d[4], 1.0e3 * glob_d[5]);
        fflush(stdout);
    }
    g_s3.win_leased_calls = g_s3.win_slices = g_s3.win_leased_targets = g_s3.win_fallbacks = g_s3.win_declined_offers = 0;
    g_s3.win_warm_hits = g_s3.win_local_warm_hits = g_s3.win_cold_copies = g_s3.win_underpriced_reallocs = 0;
    g_s3.win_donor_prep_s = g_s3.win_prep_alloc_s = g_s3.win_prep_prefetch_s = g_s3.win_prep_copy_s = g_s3.win_warm_copy_s = g_s3.win_helper_walk_s = g_s3.win_donor_wait_s = 0.0;
}

#else /* !GIZMO_GRAV_S3_LEASE_ENABLED */
static void gpu_gravtree_s3_node_entry_ex(const int *idx, const int *d_idx,
                                          const struct particle_data *P_dev, int local_n_active)
{
    (void) idx; (void) d_idx; (void) P_dev; (void) local_n_active;
}
extern "C" void gpu_gravtree_s3_node_entry(const int *idx, int local_n_active) {(void) idx; (void) local_n_active;}
extern "C" void gpu_gravtree_s3_node_finish(void) {}
extern "C" void gpu_gravtree_s3_report_window(long long call_count) {(void) call_count;}
extern "C" void gpu_gravtree_s3_shutdown_release(void) {}
extern "C" void gpu_gravtree_s3_retire_external_ipc_ptr(void *ptr) {(void) ptr;}
#endif /* GIZMO_GRAV_S3_LEASE_ENABLED */

/* Every device walk predicts nodes from their MIRROR, so the mirror must describe each node's state
 * at that node's own time.  A host lazy drift advances a node and leaves its mirror behind, and
 * claims it; the claims are answered here, before every device walk, whatever else has certified
 * the tree -- O(claims), nothing when there are none.  When the claim record cannot say which nodes
 * they are (it overflowed, or its fail-safe fired) the full mirror refresh answers instead: the only
 * sweep that also rewrites nodes already at this time.  Never expected; reported.  Returns nonzero
 * when not even that succeeded, after requesting the stop: the caller must not walk. */
static int gpu_grav_answer_node_claims(integertime ti, const char *walk)
{
    if(gpu_node_dirty_bring_gravity_current(ti) == 0) {return 0;}
    static int reported_claim_fallback = 0;
    if(!reported_claim_fallback) {
        reported_claim_fallback = 1;
        printf("%s: task %d: the node claim record could not name the host-drifted nodes; refreshing every node mirror instead (reported once)\n", walk, ThisTask);
        fflush(stdout);
    }
    if(gpu_force_drift_nodes_ex(ti, /*refresh_mirrors_already_current=*/1) == 0) {return 0;}
    endrun(929702);
    return 1;
}

bool gpu_gravtree_refresh_active_softening(bool defer_fence)
{
    StepActiveDeviceView active;
    if(!step_borrow_active_device(active)) {return false;}
    if(!active.count) {return true;}
    using namespace particle_arena;
    GIZMO_GPU_ENSURE_ALL_FRESH();
    auto phase = device_begin(fields(FG_HYDRO_PRIM), fields(FG_GEOM), "gravity_active_softening");
    auto *p = phase.p;
    const auto *ids = active.ids;
    int shadow_count = 0;
    HostWalkShadowParticle *shadow = nullptr;
    if constexpr (Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible) {
        shadow = host_walk_shadow_writable_ptr(&shadow_count);
    }
    const bool do_defer = defer_fence && gravtree_discrete_device_storage()
        && shadow == nullptr && active.count < NumPart;
    try {
        Kokkos::parallel_for("gravity_active_softening", active.count, KOKKOS_LAMBDA(int k) {
            const int i = ids[k];
            p[i].ForceSoftening = compute_force_softening_kernel_radius_P(p[i]);
            /* The host walk can use this same field from a current shadow row. */
            if(shadow && i < shadow_count) {shadow[i].Softening = ForceSoftening_KernelRadius_P(i, p);}
        });
        if(!do_defer) {
            Kokkos::DefaultExecutionSpace().fence("gravity_active_softening");
            g_grav_fin_fence_pending = false;
            if(gizmo_gpu_check_last_error("gravity_active_softening", active.count)) {
                host_walk_shadow_invalidate();
            }
        } else {
            g_grav_fin_fence_pending = true;
        }
    } catch(const std::exception &e) {
        host_walk_shadow_invalidate();
        gizmo_request_controlled_stop(90009001, e.what(), __FILE__, __LINE__, __FUNCTION__);
    }
    device_end(phase);
    return true;
}

bool gpu_gravtree_promote_old_acceleration()
{
    if(!gizmo_particle_storage_device_reads_in_place() || gizmo_gpu_default_space_is_host()) {return false;}
    if(!NumPart) {return true;}
    using namespace particle_arena;
    auto phase = device_begin(0, fields(FG_GEOM), "gravity_promote_old_acceleration");
    auto *p = phase.p;
    try {
        gizmo_gpu_kernel_launch("gravity_promote_old_acceleration", NumPart, KOKKOS_LAMBDA(int i) {
            p[i].OldAcc = p[i].OldAcc_LatestWalk;
        });
        Kokkos::DefaultExecutionSpace().fence("gravity_promote_old_acceleration");
        if(gizmo_gpu_check_last_error("gravity_promote_old_acceleration", NumPart)) {
            gizmo_request_controlled_stop(90009001, "gravity promote old acceleration kernel failed", __FILE__, __LINE__, __FUNCTION__);
        }
    } catch(const std::exception &e) {
        gizmo_request_controlled_stop(90009001, e.what(), __FILE__, __LINE__, __FUNCTION__);
    }
    device_end(phase);
    return true;
}

/* Device-side commit summary for gravtree_commit_device() (1-fence walk+commit fast path). */
struct GravCommitSummary {
    int nsucceeded;
    int n_pkt_fail;
    int n_other_fail;
    int has_time_fault;
    long long costtotal_ll;
    KOKKOS_INLINE_FUNCTION void operator+=(const GravCommitSummary &o) {
        nsucceeded += o.nsucceeded;
        n_pkt_fail += o.n_pkt_fail;
        n_other_fail += o.n_other_fail;
        if(o.has_time_fault) {has_time_fault = 1;}
        costtotal_ll += o.costtotal_ll;
    }
};

static inline void gpu_grav_read_fail_by_reason(const int *d_fail_by_reason, bool is_device_only,
                                                long long *g_packet_fail_out, long long *total_out)
{
    int h_fbr[GRAV_PACKET_FAIL_REASONS] = {};
    if(is_device_only) {
        Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryUnmanaged> d_v(d_fail_by_reason, GRAV_PACKET_FAIL_REASONS);
        Kokkos::View<int *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> h_v(h_fbr, GRAV_PACKET_FAIL_REASONS);
        Kokkos::deep_copy(h_v, d_v);
    } else {
        for(int r = 0; r < GRAV_PACKET_FAIL_REASONS; r++) {h_fbr[r] = d_fail_by_reason[r];}
    }
    long long tot = 0;
    for(int r = 0; r < GRAV_PACKET_FAIL_REASONS; r++) {
        g_packet_fail_out[r] = h_fbr[r];
        tot += h_fbr[r];
    }
    if(total_out) {*total_out = tot;}
}

static inline int gpu_grav_read_scalar_int(const int *d_ptr, bool is_device_only)
{
    if(!is_device_only) {return d_ptr[0];}
    int v = 0;
    Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryUnmanaged> d_v(d_ptr, 1);
    Kokkos::View<int *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> h_v(&v, 1);
    Kokkos::deep_copy(h_v, d_v);
    return v;
}

static inline void gpu_grav_read_time_fault(const struct gpu_grav_time_fault_t *d_ptr, bool is_device_only,
                                            struct gpu_grav_time_fault_t *out)
{
    if(!is_device_only) {*out = *d_ptr; return;}
    Kokkos::View<const struct gpu_grav_time_fault_t *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryUnmanaged> d_v(d_ptr, 1);
    Kokkos::View<struct gpu_grav_time_fault_t *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> h_v(out, 1);
    Kokkos::deep_copy(h_v, d_v);
}

static int gpu_gravtree_walk_primary_impl(int *host_candidates_left, const StepActiveDeviceView *active,
                                          int *processed_zeroed, bool is_shortfall_replay)
{
    if(!is_shortfall_replay) {
        g_gpu_gravity_walk_s = 0.0;
        g_gpu_gravity_walk_work = 0.0;
        g_gpu_gravity_walk_active = 0;
    }
    GIZMO_GPU_ENSURE_ALL_FRESH();
    const int num_active_total = active ? active->count : (int) ActiveParticleList.size();
    /* Cleared before any early return, so the shape reported for THIS call is this call's: a
     * host-routed or empty call reports 0/0 rather than whatever the previous device call ran.
     * The give-up tally is cleared with it and for the same reason -- it was cleared only where
     * the engine runs, so a host-routed step re-reported, and re-reduced, the previous device
     * call's counts against gpu_gravtree.h's promise that they read zero on such a call. */
    if(!is_shortfall_replay) {
        struct gpu_grav_packet_shape_t cleared = {GRAV_PACKET_MODE_NONE, 0, 0, 0, 0, 0, 0, -1, -1, 0, -1, 0};
        g_packet_shape = cleared;
        for(int r = 0; r < GRAV_PACKET_FAIL_REASONS; r++) {g_packet_fail[r] = 0;}
        g_grav_host_cand_pos.clear();
    }
    /* How many candidates this walk leaves to the host loop: every active until this walk has
     * selected and taken some. The host loop sizes its per-thread packet workspace from it. */
    if(host_candidates_left) {*host_candidates_left = (num_active_total > 0) ? num_active_total : 0;}
    if(!is_shortfall_replay && Ewald_iter > 0) {return 0;}
    if(is_shortfall_replay && num_active_total <= 0) {
        gpu_grav_reset_shortfall_nodes();
        gpu_grav_reset_shortfall_targets();
        if(host_candidates_left) {*host_candidates_left = 0;}
        return 0;
    }
    if(num_active_total <= 0
       || (!gizmo_gpu_default_space_is_host() && !gizmo_particle_storage_device_reads_in_place())) {
        if(!is_shortfall_replay) {gpu_gravtree_sync_active_ranks_on_gpu(nullptr, 0);}
        return 0;
    }

    /* The CPU walk (forcetree.cc) drifts a particle or a node whose Ti_current is stale at the
     * moment it opens it. This walk drifts nothing: the targets are the active set, drifted here
     * before the routing decision so that the candidacy test and both routes read current
     * targets, and every source it reaches -- particle or node -- is read as it stands at the walk
     * time, predicted there without being written back (gpu_grav_particle_source_at,
     * gpu_grav_node_motion_at). */
    /* Host-side wrapper in the GPU TU must use the out-of-line host accessor
     * `gizmo_host_ti_current()` (defined in core/predict.cc) rather than a
     * bare All.Ti_Current read, so the host-snapshot intent at this call
     * site stays correct even when the device-pass redirect is active. */
    integertime ti_curr_host = gizmo_host_ti_current();
    if(!is_shortfall_replay) {
        move_particles(ti_curr_host); /* drifts the ACTIVE set; every other particle is still at its own Ti_current */
    }
    /* The SoA must exist before anything below reads or repairs the node mirror. */
    gpu_gravity_tree_acquire(MaxNodes + 1, Nodes_base, Extnodes_base);

    int *idx_host = nullptr;
    int *d_idx_res = nullptr;
    int num_active = 0;
    int scratch_rows = 0;
    bool scratch_zeroed_on_device = false;
    bool scratch_is_device_only = false;
    struct GravDevScratchInUseGuard {
        int *flag;
        ~GravDevScratchInUseGuard() { if(flag) {*flag = 0;} }
    } grav_dev_scratch_guard{&tu_grav_walk_dev_scratch_in_use};
    // The ordinary prewalk predicate is positive mass (and resident frozen candidacy under
    // ADAPTIVE_TREEFORCE_UPDATE). Recheck Mass > 0 after drift, since an outflow boundary may
    // have removed some of the published targets. For shortfall subset replay, all ids in `active`
    // already passed frozen candidacy in pass 0 (Claude P0-3) and bypass host routing (Claude P0-2).
    // Under HERMITE_INTEGRATION, restrict resident selection to normal (!HermiteOnlyFlag) passes
    // since HermiteOnlyFlag walks filter via eligible_for_hermite() on the host/general path.
    const bool allow_resident_sel =
#ifdef HERMITE_INTEGRATION
        !HermiteOnlyFlag;
#else
        true;
#endif
    const unsigned char *d_frz_sel = nullptr;
    #ifdef ADAPTIVE_TREEFORCE_UPDATE
    if(allow_resident_sel && active && !is_shortfall_replay) {
        const auto &sel_rcpt = g_gravity_active_receipt;
        if(sel_rcpt.valid_frozen && sel_rcpt.device_frozen && sel_rcpt.matches(*active)
           && sel_rcpt.valid_count >= num_active_total) {
            d_frz_sel = sel_rcpt.device_frozen;
        }
    }
    const bool adaptive_sel_ready = is_shortfall_replay || (d_frz_sel != nullptr);
    #else
    const bool adaptive_sel_ready = true;
    #endif
    if(allow_resident_sel && active && adaptive_sel_ready && (is_shortfall_replay || !gravity_walk_route_to_host(num_active_total))) {
        const auto plan = grav_walk_scratch_plan_for(num_active_total, 1);
        char *storage = nullptr;
        if(gravtree_discrete_device_storage()) {
            storage = gpu_grav_walk_dev_scratch_acquire(plan.bytes);
            if(storage) {
                tu_grav_walk_dev_scratch_in_use = 1;
                scratch_is_device_only = true;
            }
        }
        if(!storage) {
            storage = gpu_grav_walk_scratch_acquire(plan.bytes);
            scratch_is_device_only = false;
        }
        if(storage) {
            int *candidates = reinterpret_cast<int *>(storage + plan.idx);
            const int *ids = active->ids;
            const auto *p = P;
            try {
                Kokkos::parallel_scan("gravtree_select_active_device", num_active_total,
                    KOKKOS_LAMBDA(int k, int &count, bool final) {
                        const int i = ids[k];
                        const bool keep = (p[i].Mass > 0)
                        #ifdef ADAPTIVE_TREEFORCE_UPDATE
                            && (!d_frz_sel || d_frz_sel[k] != 0u)
                        #endif
                            ;
                        if(keep) {
                            if(final) {candidates[count] = i;}
                            ++count;
                        }
                    }, num_active);
                g_grav_fin_fence_pending = false;
                if(!gizmo_gpu_check_last_error("gravtree_select_active_device", num_active_total)) {
                    if(num_active == 0) {
                        if(host_candidates_left) {*host_candidates_left = 0;}
                        if(is_shortfall_replay) {
                            gpu_grav_reset_shortfall_nodes();
                            gpu_grav_reset_shortfall_targets();
                        } else {
                            gpu_gravtree_sync_active_ranks_on_gpu(nullptr, 0);
                        }
                        return 0;
                    }
                    if(is_shortfall_replay || !gravity_walk_route_to_host(num_active)) {
                        int *d_failed_s = reinterpret_cast<int *>(storage + plan.failed);
                        int *d_fbr_s    = reinterpret_cast<int *>(storage + plan.fail_by_reason);
                        int *d_strag_s  = reinterpret_cast<int *>(storage + plan.strag_count);
                        struct gpu_grav_time_fault_t *d_tf_s =
                            reinterpret_cast<struct gpu_grav_time_fault_t *>(storage + plan.time_fault);
                        if(num_active <= 256) {
                            if(!gizmo_gpu_default_space_is_host()) {
                                /* Single-team 256-lane LDS bitonic sort + scratch-metadata init
                                 * on device (d_failed initialized to distinct pending sentinel 5). */
                                using SortPol = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>;
                                using SortScratch = Kokkos::View<int *,
                                    Kokkos::DefaultExecutionSpace::scratch_memory_space,
                                    Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
                                SortPol spol(Kokkos::DefaultExecutionSpace(), 1, 256);
                                spol.set_scratch_size(0, Kokkos::PerTeam(SortScratch::shmem_size(256)));
                                const int n_sort = num_active;
                                Kokkos::parallel_for("gravtree_sort_active_small", spol,
                                    KOKKOS_LAMBDA(const SortPol::member_type &team) {
                                        SortScratch s(team.team_scratch(0), 256);
                                        const int tid = team.team_rank();
                                        if(tid < n_sort) {d_failed_s[tid] = 5;}
                                        if(tid < GRAV_PACKET_FAIL_REASONS) {d_fbr_s[tid] = 0;}
                                        if(tid == 0) {
                                            d_strag_s[0] = 0;
                                            *d_tf_s = gpu_grav_time_fault_t{};
                                        }
                                        if(n_sort > 1) {
                                            s(tid) = (tid < n_sort) ? candidates[tid] : INT_MAX;
                                            team.team_barrier();
                                            for(int k = 2; k <= 256; k <<= 1) {
                                                for(int j = k >> 1; j > 0; j >>= 1) {
                                                    const int ixj = tid ^ j;
                                                    if(ixj > tid) {
                                                        const int a = s(tid), b = s(ixj);
                                                        const bool asc = ((tid & k) == 0);
                                                        if((asc && a > b) || (!asc && a < b)) {
                                                            s(tid) = b; s(ixj) = a;
                                                        }
                                                    }
                                                    team.team_barrier();
                                                }
                                            }
                                            if(tid < n_sort) {candidates[tid] = s(tid);}
                                        }
                                    });
                                scratch_zeroed_on_device = true;
                            } else if(num_active > 1) {
                                std::sort(candidates, candidates + num_active);
                            }
                        } else if(num_active > 256) {
                            if(scratch_is_device_only) {
                                using DevCandidateView = Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE,
                                                                      Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
                                Kokkos::sort(Kokkos::DefaultExecutionSpace(), DevCandidateView(candidates, num_active));
                                const int n_init = num_active;
                                Kokkos::parallel_for("gravtree_init_scratch_dev", Kokkos::RangePolicy<>(0, n_init),
                                    KOKKOS_LAMBDA(const int a) {
                                        d_failed_s[a] = 5;
                                        if(a < GRAV_PACKET_FAIL_REASONS) {d_fbr_s[a] = 0;}
                                        if(a == 0) {
                                            d_strag_s[0] = 0;
                                            *d_tf_s = gpu_grav_time_fault_t{};
                                        }
                                    });
                                scratch_zeroed_on_device = true;
                            } else {
                                using CandidateView = Kokkos::View<int *, GIZMO_KOKKOS_SHARED_SPACE,
                                                                    Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
                                Kokkos::sort(Kokkos::DefaultExecutionSpace(), CandidateView(candidates, num_active));
                                Kokkos::fence("gravtree_sort_active_device");
                            }
                        }
                        const int sort_err = scratch_zeroed_on_device
                            ? gizmo_gpu_check_launch_error("gravtree_sort_active_device", num_active)
                            : gizmo_gpu_check_last_error("gravtree_sort_active_device", num_active);
                        if(!sort_err) {
                            scratch_rows = num_active_total;
                            d_idx_res = candidates;
                        } else {
                            scratch_zeroed_on_device = false;
                            scratch_is_device_only = false;
                            tu_grav_walk_dev_scratch_in_use = 0;
                        }
                    } else {
                        scratch_is_device_only = false;
                        tu_grav_walk_dev_scratch_in_use = 0;
                    }
                } else {
                    scratch_is_device_only = false;
                    tu_grav_walk_dev_scratch_in_use = 0;
                }
            } catch(const std::exception &) {
                scratch_zeroed_on_device = false;
                scratch_is_device_only = false;
                tu_grav_walk_dev_scratch_in_use = 0;
                Kokkos::fence("gravtree_active_selection_recover");
            }
        }
    }
    if(scratch_rows == 0) {
    if(is_shortfall_replay) {
        /* Never fall into host ActiveParticleList selection during subset replay; signal
         * host_candidates_left > 0 so gravtree.cc triggers clean collective full-replay fallback. */
        if(host_candidates_left) {*host_candidates_left = num_active_total;}
        return 0;
    }
    grav_fin_flush_pending_fence("gpu_grav_softening_host_sel");
    scratch_zeroed_on_device = false;
    scratch_is_device_only = false;
    tu_grav_walk_dev_scratch_in_use = 0;
    /* Host/fallback selection reads ActiveParticleList, ProcessedFlag, and host frozen
     * candidacy directly: materialize host snapshots BEFORE any selector/OpenMP loop (P0-1). */
    #ifdef ADAPTIVE_TREEFORCE_UPDATE
    gravity_frozen_require_host();
    #endif
    if(active) {
        step_materialize_active();
        if((int)ActiveParticleList.size() < num_active_total) {
            if(host_candidates_left) {*host_candidates_left = 0;}
            gpu_gravtree_sync_active_ranks_on_gpu(nullptr, 0);
            return 0;
        }
    }
    if(processed_zeroed && !(*processed_zeroed)) {
        const size_t n_clear = ActiveParticleList.size();
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) n_clear))
#endif
        for(size_t ii = 0; ii < n_clear; ii++) {ProcessedFlag[ActiveParticleList[ii]] = 0;}
        *processed_zeroed = 1;
    }
    /* Select the particles this walk will actually cover BEFORE any device work: a step that
     * turns out to walk nothing, or that is small enough to be cheaper on the host, must not pay
     * for it.  The selection reads only particle state (ActiveParticleList, ProcessedFlag and the
     * candidacy predicate), all of which move_particles above has already brought to
     * ti_curr_host. Uses an ordered OpenMP prefix-sum compaction on large active sets so candidate
     * order stays strictly ascending in ActiveParticleList position `a`. */
    idx_host = (int *) mymalloc("gpu_grav_idx", num_active_total * sizeof(int));
    num_active = 0;
    int cand_pos_ok = 0;
    /* Fast HBM-resident GPU candidate pre-filter: avoids host-fabric scans over P[]
     * (and TreeforceCandidateFrozen) on large active sets when P[] lives in device HBM.
     * Invariant: gravtree.cc zeroes ProcessedFlag[ActiveParticleList[a]] immediately before
     * calling gpu_gravtree_walk_primary() at Ewald_iter==0. */
    if(gizmo_particle_storage_is_device_resident()
       && gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, (long long) num_active_total))
    {
        int frozen_n = 0;
        const unsigned char *h_frozen = gravity_treeforce_candidate_frozen_data(&frozen_n);
        const bool have_frozen = (h_frozen != nullptr && frozen_n >= num_active_total);
        const size_t act_b = (size_t) num_active_total * sizeof(int);
        const size_t frz_b = have_frozen ? (size_t) num_active_total * sizeof(unsigned char) : 0u;
        const size_t flg_b = (size_t) num_active_total * sizeof(unsigned char);
        if(gizmo_device_has_room(3u * act_b + frz_b + flg_b + 64u, 0.5)) {
            const auto &receipt = g_gravity_active_receipt;
            StepActiveDeviceView live_active;
            const unsigned char *resident_frozen = have_frozen && receipt.valid_frozen
                && receipt.device_frozen && receipt.valid_count >= num_active_total
                && active && receipt.matches(*active)
                && step_borrow_active_device(live_active) && receipt.matches(live_active)
                ? receipt.device_frozen : nullptr;
            int *d_act_alloc = resident_frozen ? nullptr
                : (int *) gizmo_gpu_alloc_device(act_b, "grav_cand_act");
            const int *d_act = resident_frozen ? live_active.ids : d_act_alloc;
            int *d_out_idx = nullptr;
            int *d_out_pos = nullptr;
            int *d_ccnt = nullptr;
            int *d_coff = nullptr;
            unsigned char *d_keep = d_act ? (unsigned char *) gizmo_gpu_alloc_device(flg_b, "grav_cand_keep") : nullptr;
            unsigned char *d_frz_alloc = (d_keep && frz_b && !resident_frozen)
                ? (unsigned char *) gizmo_gpu_alloc_device(frz_b, "grav_cand_frz") : nullptr;
            const unsigned char *d_frz = resident_frozen ? resident_frozen : d_frz_alloc;
            if(d_keep && (!have_frozen || d_frz)) {
                const Kokkos::DefaultExecutionSpace exec;
                int h_cnt = 0;
                std::vector<int> h_ccnt, h_coff;
                try {
                    GIZMO_GPU_ENSURE_ALL_FRESH();
                    if(d_act_alloc) {
                        Kokkos::deep_copy(exec,
                                          Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_act_alloc, (size_t) num_active_total),
                                          Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(ActiveParticleList.data(), (size_t) num_active_total));
                    }
                    if(d_frz_alloc) {
                        Kokkos::deep_copy(exec,
                                          Kokkos::View<unsigned char*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_frz_alloc, (size_t) num_active_total),
                                          Kokkos::View<const unsigned char*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_frozen, (size_t) num_active_total));
                    }
                    struct particle_data *kp = P;
                    const int k_hermite =
#ifdef HERMITE_INTEGRATION
                        HermiteOnlyFlag ? 1 : 0;
#else
                        0;
#endif
                    const bool k_have_frz = have_frozen;
                    Kokkos::parallel_reduce("gpu_grav_cand_mark", Kokkos::RangePolicy<>(exec, 0, num_active_total),
                                         KOKKOS_LAMBDA(const int a, int &kept) {
                        const int i = d_act[a];
                        unsigned char keep = 1u;
                        if(kp[i].Mass <= 0) {keep = 0u;}
#ifdef HERMITE_INTEGRATION
                        if(keep && k_hermite && !eligible_for_hermite(i, kp)) {keep = 0u;}
#endif
#ifdef ADAPTIVE_TREEFORCE_UPDATE
                        if(keep && k_have_frz && !d_frz[a]) {keep = 0u;}
#else
                        (void) k_have_frz;
#endif
                        d_keep[a] = keep;
                        kept += (int)keep;
                    }, h_cnt);
                    exec.fence("gpu_grav_cand_mark");
                    g_grav_fin_fence_pending = false;
                    if(!gizmo_gpu_check_last_error("gpu_grav_cand_mark", num_active_total, 0)
                       && h_cnt >= 0 && h_cnt <= num_active_total)
                    {
                        bool compact_ok = true;
                        num_active = h_cnt;
                        if(num_active == num_active_total) {
                            memcpy(idx_host, ActiveParticleList.data(), (size_t)num_active * sizeof(int));
                            if(gravity_walk_route_to_host(num_active)) {
                                g_grav_host_cand_pos.resize((size_t)num_active);
                                for(int a = 0; a < num_active; a++) g_grav_host_cand_pos[(size_t)a] = a;
                            }
                        } else if(num_active > 0) {
                            const int chunk = 256;
                            const int n_chunks = (num_active_total + chunk - 1) / chunk;
                            d_ccnt = (int *)gizmo_gpu_alloc_device((size_t)n_chunks * sizeof(int), "grav_cand_ccnt");
                            d_coff = d_ccnt ? (int *)gizmo_gpu_alloc_device((size_t)(n_chunks + 1) * sizeof(int), "grav_cand_coff") : nullptr;
                            d_out_idx = d_coff ? (int *)gizmo_gpu_alloc_device(act_b, "grav_cand_idx") : nullptr;
                            d_out_pos = d_out_idx ? (int *)gizmo_gpu_alloc_device(act_b, "grav_cand_pos") : nullptr;
                            if(!d_out_pos) {
                                num_active = 0; compact_ok = false;
                            } else {
                                Kokkos::parallel_for("gpu_grav_cand_chunk_count", Kokkos::RangePolicy<>(exec, 0, n_chunks), KOKKOS_LAMBDA(const int c) {
                                    int n = 0;
                                    const int lo = c * chunk;
                                    const int hi = (lo + chunk < num_active_total) ? lo + chunk : num_active_total;
                                    for(int a = lo; a < hi; a++) n += (int)d_keep[a];
                                    d_ccnt[c] = n;
                                });
                                h_ccnt.resize((size_t)n_chunks);
                                h_coff.resize((size_t)n_chunks + 1, 0);
                                Kokkos::deep_copy(exec,
                                    Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_ccnt.data(), h_ccnt.size()),
                                    Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_ccnt, h_ccnt.size()));
                                exec.fence("gpu_grav_cand_chunk_counts");
                                for(int c = 0; c < n_chunks; c++) h_coff[(size_t)c + 1] = h_coff[(size_t)c] + h_ccnt[(size_t)c];
                                Kokkos::deep_copy(exec,
                                    Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_coff, h_coff.size()),
                                    Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_coff.data(), h_coff.size()));
                                Kokkos::parallel_for("gpu_grav_cand_chunk_place", Kokkos::RangePolicy<>(exec, 0, n_chunks), KOKKOS_LAMBDA(const int c) {
                                    int w = d_coff[c];
                                    const int lo = c * chunk;
                                    const int hi = (lo + chunk < num_active_total) ? lo + chunk : num_active_total;
                                    for(int a = lo; a < hi; a++) if(d_keep[a]) {d_out_idx[w] = d_act[a]; d_out_pos[w++] = a;}
                                });
                                Kokkos::deep_copy(exec,
                                    Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(idx_host, (size_t)num_active),
                                    Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_out_idx, (size_t)num_active));
                                if(gravity_walk_route_to_host(num_active)) {
                                    g_grav_host_cand_pos.resize((size_t)num_active);
                                    Kokkos::deep_copy(exec,
                                        Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_grav_host_cand_pos.data(), (size_t)num_active),
                                        Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_out_pos, (size_t)num_active));
                                }
                                exec.fence("gpu_grav_cand_chunked");
                                if(gizmo_gpu_check_last_error("gpu_grav_cand_chunked", num_active_total, 0)) {
                                    num_active = 0; compact_ok = false;
                                }
                            }
                        }
                        if(compact_ok) {cand_pos_ok = 1;}
                    }
                } catch(const std::exception &) {
                    try {exec.fence("gpu_grav_cand_err");}
                    catch(...) {gravity_require_recovery_drain();}
                    g_grav_host_cand_pos.clear();
                    num_active = 0;
                    cand_pos_ok = 0;
                }
            }
            if(d_frz_alloc) {gizmo_gpu_free_device(d_frz_alloc);}
            if(d_keep)    {gizmo_gpu_free_device(d_keep);}
            if(d_coff)    {gizmo_gpu_free_device(d_coff);}
            if(d_ccnt)    {gizmo_gpu_free_device(d_ccnt);}
            if(d_out_pos) {gizmo_gpu_free_device(d_out_pos);}
            if(d_out_idx) {gizmo_gpu_free_device(d_out_idx);}
            if(d_act_alloc) {gizmo_gpu_free_device(d_act_alloc);}
        }
    }
#ifdef _OPENMP
    if(!cand_pos_ok) {
        const int use_omp_cand = (num_active_total >= 8192) &&
            gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) num_active_total);
        if(use_omp_cand) {
            cand_pos_ok = 1;
            const int nthr = omp_get_max_threads();
            std::vector<std::vector<int>> thr_pos;
            try {
                thr_pos.resize((size_t) nthr);
                int omp_oom = 0;
                #pragma omp parallel
                {
                    const int tid = omp_get_thread_num();
                    const int nt  = omp_get_num_threads();
                    const int lo  = (int) (((long long) tid * num_active_total) / nt);
                    const int hi  = (int) (((long long) (tid + 1) * num_active_total) / nt);
                    auto &local = thr_pos[(size_t) tid];
                    try {
                        for(int a = lo; a < hi; a++) {
                            const int i = ActiveParticleList[a];
                            if(ProcessedFlag[i]) {continue;}
                            if(!gravity_treewalk_candidate_prewalk(i, a)) {continue;}
                            local.push_back(a);
                        }
                    } catch(const std::bad_alloc &) {
                        #pragma omp atomic write
                        omp_oom = 1;
                    }
                }
                if(omp_oom) {
                    cand_pos_ok = 0;
                } else {
                    std::vector<int> offsets((size_t) nthr + 1, 0);
                    for(int t = 0; t < nthr; t++) {offsets[(size_t) t + 1] = offsets[(size_t) t] + (int) thr_pos[(size_t) t].size();}
                    num_active = offsets[(size_t) nthr];
                    if(num_active > 0) {
                        g_grav_host_cand_pos.resize((size_t) num_active);
                        #pragma omp parallel for schedule(static)
                        for(int t = 0; t < nthr; t++) {
                            const auto &local = thr_pos[(size_t) t];
                            const int base = offsets[(size_t) t];
                            for(size_t k = 0; k < local.size(); k++) {
                                const int a = local[k];
                                g_grav_host_cand_pos[(size_t) (base + (int) k)] = a;
                                idx_host[base + (int) k] = ActiveParticleList[a];
                            }
                        }
                    }
                }
            } catch(const std::bad_alloc &) {
                cand_pos_ok = 0;
            }
        }
    }
#endif
    if(!cand_pos_ok) {
        g_grav_host_cand_pos.clear();
        num_active = 0;
        bool record_pos = true;
        for(int a = 0; a < num_active_total; a++) {
            int i = ActiveParticleList[a];
            if(ProcessedFlag[i]) {continue;}
            /* SSOT pre-walk candidacy (Mass>0 + Hermite eligibility + needs_new_treeforce):
             * the GPU pre-pass must use the same candidate set as the CPU primary walk +
             * finalization, or it leaves a non-candidate's GravAccel fresh-written but raw.
             * ProcessedFlag is intentionally left unset on a candidacy skip here (matches
             * the CPU primary walk: a cached/extrapolated particle is finalized later). */
            if(!gravity_treewalk_candidate_prewalk(i, a)) {continue;}
            idx_host[num_active++] = i;
            if(record_pos) {
                try {g_grav_host_cand_pos.push_back(a);}
                catch(const std::bad_alloc &) {g_grav_host_cand_pos.clear(); record_pos = false;}
            }
        }
    }
    if(host_candidates_left) {*host_candidates_left = num_active;}
    gpu_gravtree_sync_active_ranks_on_gpu(idx_host, num_active);
    if(num_active <= 0) {g_grav_host_cand_pos.clear(); myfree(idx_host); return 0;}

    /* Few enough candidates (and below GravityHostWalkMaxWork heavy-straggler override)
     * that the host walk is the cheaper route. Returning with ProcessedFlag untouched
     * and g_grav_host_cand_pos populated lets gravity_primary_loop walk only these
     * num_active candidates instead of rescanning all of ActiveParticleList. */
    if(gravity_walk_route_to_host_ex(idx_host, num_active)) {
#ifdef GIZMO_GRAV_S3_LEASE_ENABLED
        if(grav_s3_is_current_donor()) {
            g_s3.win_fallbacks++;
            grav_s3_send_donor_abort();
        }
#endif
        if(idx_host) {myfree(idx_host);}
        return 0;
    }
    g_grav_host_cand_pos.clear();

    /* Restore ascending particle-index (= Peano-Hilbert spatial) order for device walks so
     * adjacent GPU warp lanes share tree paths and L1/L2 cache lines without disturbing
     * host OpenMP ActiveParticleList load balance. */
    if(num_active > 1 && gizmo_gpu_default_space_is_host() == 0) {
        bool sorted = true;
        for(int k = 1; k < num_active; k++) {if(idx_host[k] < idx_host[k - 1]) {sorted = false; break;}}
        if(!sorted) {
            const int n_part = NumPart;
            const size_t n_words = (n_part > 0) ? (((size_t) n_part + 63u) >> 6) : 0u;
            bool done = false;
            if(n_words > 0 && (size_t) num_active >= n_words) {
                try {
                    static std::vector<uint64_t> bits;
                    if(bits.size() < n_words) {bits.resize(n_words);}
                    std::fill(bits.begin(), bits.begin() + n_words, 0ULL);
                    bool in_range = true;
                    for(int k = 0; k < num_active; k++) {
                        const int id = idx_host[k];
                        if(id < 0 || id >= n_part) {in_range = false; break;}
                        const uint64_t mask = 1ULL << (id & 63);
                        if(bits[(size_t) id >> 6] & mask) {in_range = false; break;}
                        bits[(size_t) id >> 6] |= mask;
                    }
                    if(in_range) {
                        int out = 0;
                        for(size_t w = 0; w < n_words; w++) {
                            uint64_t m = bits[w];
                            const int base = (int) (w << 6);
                            while(m) {
                                const int b = __builtin_ctzll(m);
                                idx_host[out++] = base + b;
                                m &= (m - 1ULL);
                            }
                        }
                        if(out == num_active) {done = true;}
                    }
                } catch(const std::bad_alloc &) {
                    done = false;
                }
            }
            if(!done) {std::sort(idx_host, idx_host + num_active);}
        }
    }

    } else {
        if(!is_shortfall_replay) {
            gpu_gravtree_sync_active_ranks_on_gpu_ex(nullptr, d_idx_res, P, num_active);
        }
    }
    if(host_candidates_left) {*host_candidates_left = num_active;}

    /* Acquire the arena (P_dev + CellP_dev in SharedSpace) */
    gpu_particles_arena_set_site("gpu_gravtree_walk_primary");
    gpu_particles_arena_acquire(NumPart, P, CellP);
    struct particle_data    *P_dev    = gpu_particles_arena_P();
    struct gas_cell_data    *CellP_dev = gpu_particles_arena_CellP();

    int min_nodes = MaxNodes + 1;
    gpu_gravity_tree_acquire(min_nodes, Nodes_base, Extnodes_base);
    /* soa->nextnode_aux aliases UVM Nextnode[] (set by
     * force_treeallocate); no per-walk memcpy needed. */
    struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    /* CellP is legitimately NULL on a gas-free (DM-only) problem (TotN_gas==0).
     * Every CellP_dev use in this walk + post-walk scatter is gas-gated
     * (device: valid_gas_particle_for_rt / ptype==0; host scatter: Type==0),
     * so a null CellP_dev is safe there. Only require it when gas exists. */
    const bool need_cellp = (All.TotN_gas > 0);   /* host read; bare All.* is safe in GPU-TU host code (all-mirror) */
    if(!P_dev || !soa || (need_cellp && !CellP_dev)) {
        printf("gpu_gravtree_walk_primary: failed to acquire arena or tree SoA\n");
        endrun(913200);
        if(idx_host) {myfree(idx_host);}   /* LIFO mymalloc cleanup before drain */
        return 1;
    }

    int treeBase = All.TreeNodeIndexBase;
    int treeParticleSlots_snap = All.TreeParticleSlots;
    int maxNodes_snap = MaxNodes;
    int maxForeignNodes_snap = MaxForeignNodes;    /* LET */
    const struct gpu_gravity_tree_soa_t soa_snap = *soa;
#ifdef GRAVITY_HYBRID_OPENING_CRIT
    /* host-evaluate the first-step predicate once; captured by value into the device walk */
    int is_first_step_snap = (All.Ti_Current == 0 && RestartFlag != 1);
#endif

#ifdef PMGRID
    double rcut_snap     = All.Rcut[0];
    double rcut2_snap    = rcut_snap * rcut_snap;
    double asmthfac_snap = 0.5 / All.Asmth[0] * (GIZMO_GPU_GRAVTREE_NTAB / 3.0);
    /* shortrange_table is a host global (forcetree.cc); the SharedSpace mirror the
     * kernel reads is seeded once per run, not per call. */
    if(gpu_shortrange_tables_acquire() != 0) {
        if(idx_host) {myfree(idx_host);}
        return 1;
    }
#endif
    /* read-only PM short-range config captured by value into the device walk (empty when
     * !PMGRID; per-target PLACEHIGHRESREGION override happens inside the walk on its copy). */
    grav_pm_shortrange_t pm_snap{};
#ifdef PMGRID
    pm_snap.rcut = rcut_snap; pm_snap.rcut2 = rcut2_snap; pm_snap.asmthfac = asmthfac_snap;
    pm_snap.shortrange_tab = g_d_shortrange_tab;
#ifdef EVALPOTENTIAL
    pm_snap.shortrange_pot_tab = g_d_shortrange_pot_tab;
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
    pm_snap.shortrange_tidal_tab = g_d_shortrange_tidal_tab;
#endif
#endif

    /* Scratch arrays for per-target results, carved from persistent DeviceSpace (discrete HBM
     * resident path) or SharedSpace block. */
    const struct grav_walk_scratch_plan scratch = grav_walk_scratch_plan_for(scratch_rows ? scratch_rows : num_active, 1);
    char *scratch_block = scratch_is_device_only
        ? gpu_grav_walk_dev_scratch_acquire(scratch.bytes)
        : gpu_grav_walk_scratch_acquire(scratch.bytes);
    if(!scratch_block) {
        printf("gpu_gravtree_walk_primary: kokkos_malloc failed\n");
        endrun(913201);
        if(idx_host) {myfree(idx_host);}   /* LIFO mymalloc cleanup before drain */
        return 1;
    }
    int          *d_idx    = (int *)          (scratch_block + scratch.idx);
    int          *d_failed = (int *)          (scratch_block + scratch.failed);
    Vec3<double> *d_acc    = (Vec3<double> *) (scratch_block + scratch.acc);
    int          *d_ninter = (int *)          (scratch_block + scratch.ninter);
    double       *d_pot    = (double *)       (scratch_block + scratch.pot);
    int          *d_fail_by_reason = (int *) (scratch_block + scratch.fail_by_reason);
    int          *d_strag_count    = (int *) (scratch_block + scratch.strag_count);
    struct gpu_grav_time_fault_t *time_fault = (struct gpu_grav_time_fault_t *) (scratch_block + scratch.time_fault);
    if(idx_host) {
        memcpy(d_idx, idx_host, num_active * sizeof(int));
    }
    if(!scratch_zeroed_on_device) {
        if(scratch_is_device_only) {
            const int n_init = num_active;
            Kokkos::parallel_for("gravtree_init_scratch_dev_fb", Kokkos::RangePolicy<>(0, n_init),
                KOKKOS_LAMBDA(const int a) {
                    d_failed[a] = 5;
                    if(a < GRAV_PACKET_FAIL_REASONS) {d_fail_by_reason[a] = 0;}
                    if(a == 0) {
                        d_strag_count[0] = 0;
                        *time_fault = gpu_grav_time_fault_t{};
                    }
                });
        } else {
            for(int a = 0; a < num_active; a++) {d_failed[a] = 5;}
            memset(d_fail_by_reason, 0, GRAV_PACKET_FAIL_REASONS * sizeof(int));
            d_strag_count[0] = 0;
            memset(time_fault, 0, sizeof(struct gpu_grav_time_fault_t));
        }
    }
    for(int r = 0; r < GRAV_PACKET_FAIL_REASONS; r++) {g_packet_fail[r] = 0;}

    /* The tables a prediction reads, refreshed once for the call: every source is read at the walk
     * time from wherever it stands, and the Hermite source prediction shares them. */
    struct DriftKickTableView tables_snap;
    if(drift_kick_table_mirror_refresh(&tu_drift_kick_table_dev, &tables_snap) != 0) {
        if(idx_host) {myfree(idx_host);}   /* soft bad-stop already requested: no launch without the tables a prediction reads */
        return 1;
    }

    gpu_grav_walk_ctx_t ctx{};
    ctx.treeBase = treeBase; ctx.treeParticleSlots = treeParticleSlots_snap;
    ctx.maxNodes = maxNodes_snap; ctx.maxForeignNodes = maxForeignNodes_snap;
    ctx.P_dev = P_dev; ctx.CellP_dev = CellP_dev; ctx.ti = ti_curr_host; ctx.tree_soa = soa_snap;
    /* NULL while the host AoS is retired: the walk then reads pending kicks from the mirror */
    ctx.Extnodes = gpu_gravity_tree_host_aos_stale() ? NULL : Extnodes; ctx.tables = tables_snap; ctx.time_fault = time_fault;
#ifdef GRAVITY_HYBRID_OPENING_CRIT
    ctx.is_first_step = is_first_step_snap;
#endif
    ctx.pm = pm_snap;

    if(gpu_grav_answer_node_claims(ti_curr_host, "gpu_gravtree_walk_primary") != 0) {
        if(idx_host) {myfree(idx_host);}   /* LIFO mymalloc cleanup before drain */
        return 1;   /* soft bad-stop: never walk a mirror that could not be brought up to date; drains at next poll */
    }


    /* Per-particle gravity source inputs (RT luminosity / sink bolometric luminosity /
     * CR injection), evaluated via the shared SSOT helper gravtree_fill_particle_source_
     * inputs(). Two modes, same physics:
     *   EAGER: one host pass over all NumPart fills dense SharedSpace arrays the kernel
     *          reads by particle id.
     *   LAZY:  no dense arrays and no O(NumPart) pass -- the kernel evaluates the same
     *          helper on-device at each local particle-open, so the cost scales with the
     *          active set rather than NumPart.
     * Selected by the active-count threshold below; the result is identical either way. */
    const bool coherent_device_storage =
        gizmo_gpu_memory_is_host_coherent() && gizmo_particle_storage_is_device_resident();
    const int leaf_pack_min_active = coherent_device_storage ? 4096 : 257;
    const long long leaf_pack_work_mult = coherent_device_storage ? 16LL : 4LL;
    bool want_leaf_pack = false;
    if(gizmo_gpu_default_space_is_host() == 0 && num_active >= leaf_pack_min_active && NumPart > 0) {
        if((long long) num_active * 64LL >= (long long) NumPart) {
            want_leaf_pack = true;
        } else if(scratch_is_device_only && !idx_host) {
            if(!gravity_last_ninter_is_enabled() || g_last_grav_ninter_shared != nullptr) {
#ifdef GIZMO_GRAV_S3_LEASE_ENABLED
                const long long est_w = (g_s3.last_dev_est_d_idx == d_idx && g_s3.last_dev_est_act == num_active
                                         && g_s3.last_dev_est_work > 0LL)
                    ? g_s3.last_dev_est_work
                    : gravity_walk_estimate_work_device(d_idx, num_active, P_dev, nullptr);
#else
                const long long est_w = gravity_walk_estimate_work_device(d_idx, num_active, P_dev, nullptr);
#endif
                want_leaf_pack = (est_w >= leaf_pack_work_mult * (long long) NumPart);
            } else {
                std::vector<int> h_idx_est((size_t) num_active);
                Kokkos::deep_copy(
                    Kokkos::View<int *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(h_idx_est.data(), (size_t) num_active),
                    Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryUnmanaged>(d_idx, (size_t) num_active));
                want_leaf_pack = (gravity_walk_estimate_work(h_idx_est.data(), num_active, nullptr)
                                  >= leaf_pack_work_mult * (long long) NumPart);
            }
        } else {
            want_leaf_pack = (gravity_walk_estimate_work(idx_host ? idx_host : d_idx, num_active, nullptr)
                              >= leaf_pack_work_mult * (long long) NumPart);
        }
    }

    bool use_lazy_source = false;
#if defined(GRAVTREE_SOURCE_LAZY_SUPPORTED) && (defined(RT_USE_GRAVTREE) || defined(SINK_PHOTONMOMENTUM) || defined(COSMIC_RAY_SUBGRID_LEBRON))
    /* Use lazy below the leaf-pack active-count floor or on sparse, low-work walks
     * where O(NumPart) prefill does not amortize. On larger walks, eager source arrays
     * avoid repeated per-leaf stellar/sink luminosity evaluations. */
    {
        const double GRAVTREE_SOURCE_LAZY_FRAC = 0.01;
        use_lazy_source = (num_active < leaf_pack_min_active) ||
                          (!want_leaf_pack && ((double)num_active < GRAVTREE_SOURCE_LAZY_FRAC * (double)NumPart));
    }
#endif
#ifdef GIZMO_GRAV_S3_LEASE_ENABLED
    /* If S3 selected this rank as the lone node donor below native_can_lp, force eager
     * leaf-pack + device source construction (priced O(NumPart) in s3_node_entry) so S3
     * helpers can walk the donor's exported slabs; OOM falls back cleanly to decline_early(). */
    if(!is_shortfall_replay && grav_s3_is_current_donor() && (!want_leaf_pack || use_lazy_source)
       && gizmo_gpu_default_space_is_host() == 0 && NumPart > 0) {
        g_s3.active_forced_lp = 1;
        g_s3.active_forced_lp_npart = NumPart;
        g_s3.active_forced_lp_t0 = my_second();
        want_leaf_pack = true;
        use_lazy_source = false;
    }
#endif

    bool using_dev_src_pool = false;
#if defined(GRAVTREE_SOURCE_DEVICE_TU) && (defined(RT_USE_GRAVTREE) || defined(SINK_PHOTONMOMENTUM) || defined(COSMIC_RAY_SUBGRID_LEBRON))
    struct GravSrcInUseGuard {
        int *flag;
        ~GravSrcInUseGuard() { if(flag) {*flag = 0;} }
    } grav_src_guard{&g_grav_src_in_use};
    if(!use_lazy_source && gizmo_gpu_default_space_is_host() == 0 && NumPart > 0) {
        if(grav_src_dev_acquire(NumPart)) {
            g_grav_src_in_use = 1;
            using_dev_src_pool = true;
        } else {
            /* Graceful OOM fallback: evaluate source payload lazily on-device instead of failing. */
            use_lazy_source = true;
        }
    }
#endif

#ifdef RT_USE_GRAVTREE
    MyFloat *d_src_lum = NULL;
#ifdef CHIMES_STELLAR_FLUXES
    double *d_src_lum_G0 = NULL, *d_src_lum_ion = NULL;
#endif
    if(!use_lazy_source) {
#if defined(GRAVTREE_SOURCE_DEVICE_TU)
        if(using_dev_src_pool) {
            d_src_lum = g_grav_src_lum;
#ifdef CHIMES_STELLAR_FLUXES
            d_src_lum_G0  = g_grav_src_lum_G0;
            d_src_lum_ion = g_grav_src_lum_ion;
#endif
        } else
#endif
        {
            long sz = (long)NumPart * N_RT_FREQ_BINS * sizeof(MyFloat);
            d_src_lum = (MyFloat *) gizmo_gpu_alloc_shared(sz, "gravity_walk");
            if(!d_src_lum) {printf("gpu_gravtree_walk_primary: d_src_lum alloc failed\n"); endrun(913202); if(idx_host) {myfree(idx_host);} return 1;}
            memset(d_src_lum, 0, sz);
#ifdef CHIMES_STELLAR_FLUXES
            long szc = (long)NumPart * CHIMES_LOCAL_UV_NBINS * sizeof(double);
            d_src_lum_G0  = (double *) gizmo_gpu_alloc_shared(szc, "gravity_walk");
            d_src_lum_ion = (double *) gizmo_gpu_alloc_shared(szc, "gravity_walk");
            if(!d_src_lum_G0 || !d_src_lum_ion) {printf("gpu_gravtree_walk_primary: CHIMES lum alloc failed\n"); endrun(913203); if(idx_host) {myfree(idx_host);} return 1;}
            memset(d_src_lum_G0,  0, szc);
            memset(d_src_lum_ion, 0, szc);
#endif
        }
    }
#endif /* RT_USE_GRAVTREE */

#ifdef SINK_PHOTONMOMENTUM
    MyFloat       *d_bh_lum   = NULL;
    Vec3<MyFloat> *d_bh_angle = NULL;
    if(!use_lazy_source) {
#if defined(GRAVTREE_SOURCE_DEVICE_TU)
        if(using_dev_src_pool) {
            d_bh_lum   = g_grav_bh_lum;
            d_bh_angle = g_grav_bh_angle;
        } else
#endif
        {
            long sz_lum  = (long)NumPart * sizeof(MyFloat);
            long sz_ang  = (long)NumPart * sizeof(Vec3<MyFloat>);
            d_bh_lum   = (MyFloat *)       gizmo_gpu_alloc_shared(sz_lum, "gravity_walk");
            d_bh_angle = (Vec3<MyFloat> *) gizmo_gpu_alloc_shared(sz_ang, "gravity_walk");
            if(!d_bh_lum || !d_bh_angle) {printf("gpu_gravtree_walk_primary: bh_lum alloc failed\n"); endrun(913210); if(idx_host) {myfree(idx_host);} return 1;}
            memset(d_bh_lum,   0, sz_lum);
            memset(d_bh_angle, 0, sz_ang);
        }
    }
#endif /* SINK_PHOTONMOMENTUM */

#ifdef COSMIC_RAY_SUBGRID_LEBRON
    MyFloat *d_cr_inject = NULL;
    /* per-step CR-age scalar: needed by the walk's CR gate in BOTH modes (cr_active_gate
     * + grav_cr_lebron_accumulate), so it is computed unconditionally, NOT inside the
     * eager-only dense-array block. Lazy skips only the d_cr_inject ARRAY. */
    double   t_max_cr    = 0.0;
    if(All.Time > All.TimeBegin) {
        double t_gyr = evaluate_time_since_t_initial_in_Gyr(All.TimeBegin);
        if(t_gyr > 1.0) {t_gyr = 1.0;}
        t_max_cr = t_gyr / UNIT_TIME_IN_GYR;     /* per-step scalar; computed once, not per-particle */
    }
    if(!use_lazy_source) {
#if defined(GRAVTREE_SOURCE_DEVICE_TU)
        if(using_dev_src_pool) {
            d_cr_inject = g_grav_cr_inject;
        } else
#endif
        {
            long sz = (long)NumPart * sizeof(MyFloat);
            d_cr_inject = (MyFloat *) gizmo_gpu_alloc_shared(sz, "gravity_walk");
            if(!d_cr_inject) {printf("gpu_gravtree_walk_primary: cr_inject alloc failed\n"); endrun(913211); if(idx_host) {myfree(idx_host);} return 1;}
            memset(d_cr_inject, 0, sz);
        }
    }
#endif /* COSMIC_RAY_SUBGRID_LEBRON */

    /* EAGER source payload arrays and compact leaf-pack array: fuse into a single
     * O(NumPart) sweep when both run on device so coherent host-ATS storage pays
     * one NVLink-C2C pass over P_dev[]/CellP_dev[] instead of two. */
#ifdef GIZMO_GPU_GRAV_LEAF_PACK_ENABLED
    struct GravLeafPackInUseGuard {
        int *flag;
        ~GravLeafPackInUseGuard() { if(flag) {*flag = 0;} }
    } grav_leaf_pack_guard{&g_grav_leaf_pack_in_use};
    gpu_grav_leaf_pack_t *d_lp_fused = NULL;
    bool fused_src_and_lp = false;
    if(want_leaf_pack) {
        d_lp_fused = grav_leaf_pack_acquire(NumPart);
        if(d_lp_fused) {g_grav_leaf_pack_in_use = 1;}
    }
#endif
#if defined(RT_USE_GRAVTREE) || defined(SINK_PHOTONMOMENTUM) || defined(COSMIC_RAY_SUBGRID_LEBRON)
    if(!use_lazy_source) {
#if defined(GRAVTREE_SOURCE_DEVICE_TU)
        const int N_src_fill = NumPart;
#ifdef GIZMO_GPU_GRAV_LEAF_PACK_ENABLED
        if(d_lp_fused) {
            const integertime ti_lp = ctx.ti;
            const struct DriftKickTableView tables_lp = ctx.tables;
            Kokkos::parallel_for("grav_fill_sources_and_leaf_pack", Kokkos::RangePolicy<>(0, N_src_fill),
                KOKKOS_LAMBDA(const int p) {
                    struct gravtree_source_inputs_t in;
                    gravtree_fill_particle_source_inputs(p, P_dev, CellP_dev, &in);
#ifdef RT_USE_GRAVTREE
                    if(in.rt_active) {
                        for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {d_src_lum[(long)p * N_RT_FREQ_BINS + kf] = in.src_lum[kf];}
#ifdef CHIMES_STELLAR_FLUXES
                        for(int kf = 0; kf < CHIMES_LOCAL_UV_NBINS; kf++) {
                            d_src_lum_G0[(long)p * CHIMES_LOCAL_UV_NBINS + kf]  = in.src_lum_G0[kf];
                            d_src_lum_ion[(long)p * CHIMES_LOCAL_UV_NBINS + kf] = in.src_lum_ion[kf];
                        }
#endif
                    } else {
                        for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {d_src_lum[(long)p * N_RT_FREQ_BINS + kf] = 0;}
#ifdef CHIMES_STELLAR_FLUXES
                        for(int kf = 0; kf < CHIMES_LOCAL_UV_NBINS; kf++) {
                            d_src_lum_G0[(long)p * CHIMES_LOCAL_UV_NBINS + kf]  = 0;
                            d_src_lum_ion[(long)p * CHIMES_LOCAL_UV_NBINS + kf] = 0;
                        }
#endif
                    }
#endif
#ifdef SINK_PHOTONMOMENTUM
                    if(in.bh_active) {
                        d_bh_lum[p]   = in.bh_lum;
                        d_bh_angle[p] = in.bh_angle;
                    } else {
                        d_bh_lum[p]   = 0;
                        d_bh_angle[p] = Vec3<MyFloat>{0, 0, 0};
                    }
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
                    d_cr_inject[p] = in.cr_inject;
#endif
                    gpu_grav_leaf_pack_t lp{};
                    const gpu_grav_particle_now_t motion = gpu_grav_particle_source_at(P_dev, CellP_dev, p, ti_lp, tables_lp, nullptr);
                    lp.pos[0] = motion.pos[0];
                    lp.pos[1] = motion.pos[1];
                    lp.pos[2] = motion.pos[2];
                    lp.mass   = motion.mass;
                    lp.h_p    = gpu_force_softening_kernel_radius(P_dev, p);
                    lp.type   = P_dev[p].Type;
                    lp._pad0  = (P_dev[p].Ti_current > ti_lp) ? 1 : 0;
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
                    lp.dustmass = treecol_pixels_dust_mass_readonly(p, motion.mass, P_dev, CellP_dev);
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
                    for(int kk = 0; kk < 6; kk++) {lp.tidal_tensorps_prevstep[kk] = P_dev[p].tidal_tensorps_prevstep.data[kk];}
#endif
#if defined(ADAPTIVE_GRAVSOFT_FORGAS)
                    lp.zeta_sec = (lp.type == 0) ? gpu_get_ags_zeta(P_dev, p) : 0.0;
#elif defined(ADAPTIVE_GRAVSOFT_FORALL)
                    lp.zeta_sec = gpu_get_ags_zeta(P_dev, p);
#endif
#ifdef GIZMO_GPU_GRAV_LEAF_PACK_WITH_VEL
                    lp.vel[0] = motion.vel[0];
                    lp.vel[1] = motion.vel[1];
                    lp.vel[2] = motion.vel[2];
#if defined(SINGLE_STAR_TIMESTEPPING) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
                    lp.max_feedback_vel = (double) P_dev[p].MaxFeedbackVel;
#endif
#endif
                    d_lp_fused[p] = lp;
                });
            fused_src_and_lp = true;
        } else
#endif
        Kokkos::parallel_for("grav_fill_sources_eager", Kokkos::RangePolicy<>(0, N_src_fill),
            KOKKOS_LAMBDA(const int p) {
                struct gravtree_source_inputs_t in;
                gravtree_fill_particle_source_inputs(p, P_dev, CellP_dev, &in);
#ifdef RT_USE_GRAVTREE
                if(in.rt_active) {
                    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {d_src_lum[(long)p * N_RT_FREQ_BINS + kf] = in.src_lum[kf];}
#ifdef CHIMES_STELLAR_FLUXES
                    for(int kf = 0; kf < CHIMES_LOCAL_UV_NBINS; kf++) {
                        d_src_lum_G0[(long)p * CHIMES_LOCAL_UV_NBINS + kf]  = in.src_lum_G0[kf];
                        d_src_lum_ion[(long)p * CHIMES_LOCAL_UV_NBINS + kf] = in.src_lum_ion[kf];
                    }
#endif
                } else {
                    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {d_src_lum[(long)p * N_RT_FREQ_BINS + kf] = 0;}
#ifdef CHIMES_STELLAR_FLUXES
                    for(int kf = 0; kf < CHIMES_LOCAL_UV_NBINS; kf++) {
                        d_src_lum_G0[(long)p * CHIMES_LOCAL_UV_NBINS + kf]  = 0;
                        d_src_lum_ion[(long)p * CHIMES_LOCAL_UV_NBINS + kf] = 0;
                    }
#endif
                }
#endif
#ifdef SINK_PHOTONMOMENTUM
                if(in.bh_active) {
                    d_bh_lum[p]   = in.bh_lum;
                    d_bh_angle[p] = in.bh_angle;
                } else {
                    d_bh_lum[p]   = 0;
                    d_bh_angle[p] = Vec3<MyFloat>{0, 0, 0};
                }
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
                d_cr_inject[p] = in.cr_inject;
#endif
            });
#else
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) NumPart))
#endif
        for(int p = 0; p < NumPart; p++) {
            struct gravtree_source_inputs_t in;
            gravtree_fill_particle_source_inputs(p, P, CellP, &in);
#ifdef RT_USE_GRAVTREE
            if(in.rt_active) {
                int kf;
                for(kf = 0; kf < N_RT_FREQ_BINS; kf++) {d_src_lum[(long)p * N_RT_FREQ_BINS + kf] = in.src_lum[kf];}
#ifdef CHIMES_STELLAR_FLUXES
                for(kf = 0; kf < CHIMES_LOCAL_UV_NBINS; kf++) {
                    d_src_lum_G0[(long)p * CHIMES_LOCAL_UV_NBINS + kf]  = in.src_lum_G0[kf];
                    d_src_lum_ion[(long)p * CHIMES_LOCAL_UV_NBINS + kf] = in.src_lum_ion[kf];
                }
#endif
            }
#endif
#ifdef SINK_PHOTONMOMENTUM
            if(in.bh_active) {
                d_bh_lum[p]   = in.bh_lum;
                d_bh_angle[p] = in.bh_angle;
            }
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
            if(in.cr_inject != 0) {d_cr_inject[p] = in.cr_inject;}
#endif
        }
#endif
    }
#endif

#ifdef RT_USE_GRAVTREE
    struct gpu_rt_walk_data_t rt_data_snap;
    rt_data_snap.src_lum = d_src_lum;
#ifdef CHIMES_STELLAR_FLUXES
    rt_data_snap.src_lum_G0  = d_src_lum_G0;
    rt_data_snap.src_lum_ion = d_src_lum_ion;
#endif
#endif /* RT_USE_GRAVTREE */
#ifdef SINK_PHOTONMOMENTUM
    struct gpu_sink_walk_data_t sink_data_snap;
    sink_data_snap.bh_lum   = d_bh_lum;
    sink_data_snap.bh_angle = d_bh_angle;
#endif /* SINK_PHOTONMOMENTUM */
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    struct gpu_cr_walk_data_t cr_data_snap;
    cr_data_snap.cr_inject = d_cr_inject;
    cr_data_snap.t_max_cr  = t_max_cr;
#endif /* COSMIC_RAY_SUBGRID_LEBRON */

    /* Release optional per-call SharedSpace payload buffers (persistent HBM pool is retained
     * and reclaimed via gpu_gravtree_hbm_trim_if_idle / gpu_gravtree_tables_release). */
    auto release_payload_buffers = [&]() {
        if(using_dev_src_pool) {return;}
#ifdef RT_USE_GRAVTREE
#ifdef CHIMES_STELLAR_FLUXES
        if(d_src_lum_ion) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_src_lum_ion); d_src_lum_ion = NULL;}
        if(d_src_lum_G0)  {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_src_lum_G0);  d_src_lum_G0  = NULL;}
#endif
        if(d_src_lum) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_src_lum); d_src_lum = NULL;}
#endif
#ifdef SINK_PHOTONMOMENTUM
        if(d_bh_angle) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_bh_angle); d_bh_angle = NULL;}
        if(d_bh_lum)   {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_bh_lum);   d_bh_lum   = NULL;}
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
        if(d_cr_inject){Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_cr_inject); d_cr_inject = NULL;}
#endif
    };



#ifdef RT_USE_GRAVTREE
    const struct gpu_rt_walk_data_t rt_data_dev = rt_data_snap;
#endif
#ifdef SINK_PHOTONMOMENTUM
    const struct gpu_sink_walk_data_t sink_data_dev = sink_data_snap;
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    const struct gpu_cr_walk_data_t cr_data_dev = cr_data_snap;
#endif

    /* Ewald periodic-image potential correction (pure-tree periodic + EVALPOTENTIAL).
     * Acquire the table once (idempotent). This build requires the correction, so a
     * missing table is a hard stop that aborts the primary walk -- never a silent
     * skip of the term. */
    struct gpu_ewald_pot_data_t ewald_pot_snap;
    ewald_pot_snap.potcorr = NULL; ewald_pot_snap.fac_intp = 0.0; ewald_pot_snap.active = 0;
#ifdef GIZMO_GPU_EWALD_POT_CORRECTION
    if(gpu_ewald_acquire_pot_data(&ewald_pot_snap) != 0) {
        printf("gpu_gravtree_walk_primary: Ewald potential-correction table unavailable; EVALPOTENTIAL periodic build requires it\n");
        endrun(913212);
        release_payload_buffers();
        if(idx_host) {myfree(idx_host);}   /* LIFO mymalloc cleanup; do not launch the walk with the term disabled */
        return 1;
    }
#endif
    const struct gpu_ewald_pot_data_t ewald_pot_dev = ewald_pot_snap;

#ifdef HERMITE_INTEGRATION
    struct gpu_hermite_walk_data_t hermite_dev;
    hermite_dev.state = HermiteWalk;
#ifdef HERMITE_FOREIGN_SOURCE_TABLE
    hermite_dev.ghost = HermiteGhostTab;
    hermite_dev.n_ghost = NHermiteGhost;
    hermite_dev.foreign_leaf_id = ForeignLeafID;
#endif
#endif

    /* Invariant guard: reset the per-walk counter and deduplicated shortfall node/target sets. */
    gpu_grav_reset_shortfall_nodes();
    gpu_grav_reset_shortfall_targets();

    /* The rest of the context: the source payload arrays and the Hermite and Ewald state.  The
     * pointers it holds are SharedSpace / captured-snapshot addresses valid for the launch. */
#ifdef RT_USE_GRAVTREE
    ctx.rt_data = rt_data_dev;
#endif
#ifdef SINK_PHOTONMOMENTUM
    ctx.sink_data = sink_data_dev;
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    ctx.cr_data = cr_data_dev;
#endif
    ctx.use_lazy_source = use_lazy_source;
#ifdef HERMITE_INTEGRATION
    ctx.hermite = hermite_dev;
#endif
    ctx.ewald_pot = ewald_pot_dev;
#ifdef GIZMO_GPU_GRAV_LEAF_PACK_ENABLED
    ctx.d_leaf_pack = NULL;
    ctx.leaf_pack_count = 0;
    if(d_lp_fused) {
        const int n_lp = NumPart;
        if(!fused_src_and_lp) {
            const integertime ti_lp = ctx.ti;
            const struct DriftKickTableView tables_lp = ctx.tables;
            Kokkos::parallel_for("grav_fill_leaf_pack", Kokkos::RangePolicy<>(0, n_lp),
                KOKKOS_LAMBDA(const int p) {
                    gpu_grav_leaf_pack_t lp{};
                    const gpu_grav_particle_now_t motion = gpu_grav_particle_source_at(P_dev, CellP_dev, p, ti_lp, tables_lp, nullptr);
                    lp.pos[0] = motion.pos[0];
                    lp.pos[1] = motion.pos[1];
                    lp.pos[2] = motion.pos[2];
                    lp.mass   = motion.mass;
                    lp.h_p    = gpu_force_softening_kernel_radius(P_dev, p);
                    lp.type   = P_dev[p].Type;
                    lp._pad0  = (P_dev[p].Ti_current > ti_lp) ? 1 : 0; /* deferred to gpu_grav_evaluate_leaf so faults fire only for visited leaves */
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
                    lp.dustmass = treecol_pixels_dust_mass_readonly(p, motion.mass, P_dev, CellP_dev);
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
                    for(int kk = 0; kk < 6; kk++) {lp.tidal_tensorps_prevstep[kk] = P_dev[p].tidal_tensorps_prevstep.data[kk];}
#endif
#if defined(ADAPTIVE_GRAVSOFT_FORGAS)
                    lp.zeta_sec = (lp.type == 0) ? gpu_get_ags_zeta(P_dev, p) : 0.0;
#elif defined(ADAPTIVE_GRAVSOFT_FORALL)
                    lp.zeta_sec = gpu_get_ags_zeta(P_dev, p);
#endif
#ifdef GIZMO_GPU_GRAV_LEAF_PACK_WITH_VEL
                    lp.vel[0] = motion.vel[0];
                    lp.vel[1] = motion.vel[1];
                    lp.vel[2] = motion.vel[2];
#if defined(SINGLE_STAR_TIMESTEPPING) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
                    lp.max_feedback_vel = (double) P_dev[p].MaxFeedbackVel;
#endif
#endif
                    d_lp_fused[p] = lp;
                });
        }
        ctx.d_leaf_pack = d_lp_fused;
        ctx.leaf_pack_count = n_lp;
    }
#endif

    /* Choose the device schedule for this call. The engine takes the call only when this rank has
     * so few targets that giving each one a lane would leave most of the device idle; otherwise
     * this returns nonzero and the ordinary single-target walk below takes every candidate, which
     * is exactly what this code did before the cooperative walk existed.
     *
     * ⛔ Neither branch is a routing decision. The host/device question was settled before this
     * point and is not reopened here: both of these run on the device. */
    const double gpu_walk_start = my_second();
    const bool p_distinct = (P_dev != P);
    const bool cell_distinct = (CellP_dev != CellP);
    const bool ninter_device_ready = (!gravity_last_ninter_is_enabled() || g_last_grav_ninter_shared != nullptr);
    const bool can_device_commit = scratch_is_device_only && !p_distinct && !cell_distinct && ninter_device_ready;

    auto run_device_commit = [&]() -> GravCommitSummary {
        GravCommitSummary sum{0, 0, 0, 0, 0LL};
        if(num_active <= 0) {return sum;}
        struct particle_data *p_dev = P_dev;
        uint64_t *d_last_n = g_last_grav_ninter_shared;
        const size_t n_last_n = d_last_n ? g_last_grav_ninter_shared_len : 0u;
        const uint32_t last_epoch = g_last_grav_ninter_epoch;
        const struct gpu_grav_time_fault_t *tf_ptr = time_fault;
        Kokkos::parallel_reduce("gravtree_commit_device", Kokkos::RangePolicy<>(0, num_active),
            KOKKOS_LAMBDA(const int a, GravCommitSummary &loc) {
                if(a == 0 && tf_ptr && (tf_ptr->n_particles != 0 || tf_ptr->n_nodes != 0)) {
                    loc.has_time_fault = 1;
                }
                const int st = d_failed[a];
                if(st == 0) {
                    const int i = d_idx[a];
                    p_dev[i].GravAccel = d_acc[a];
#ifdef EVALPOTENTIAL
                    p_dev[i].Potential = d_pot[a];
#endif
                    const int ni = d_ninter[a];
                    gravity_record_walk_work_P(p_dev[i], ni);
                    if(d_last_n && (unsigned) i < n_last_n) {
                        d_last_n[(size_t) i] = gravity_last_ninter_pack(last_epoch, ni);
                    }
                    d_failed[a] = -1;
                    loc.nsucceeded++;
                    loc.costtotal_ll += (long long) ni;
                } else if(st == 1) {
                    loc.n_pkt_fail++;
                } else if(st > 0) {
                    loc.n_other_fail++;
                }
            }, sum);
        return sum;
    };

    auto run_failed_packet_replay = [&](int walk_n_rep, int n_fail_hint) {
        int n_fail = n_fail_hint;
        if(n_fail < 0) {
            n_fail = 0;
            if(scratch_is_device_only) {
                Kokkos::parallel_reduce("grav_pkt_fail_count", Kokkos::RangePolicy<>(0, walk_n_rep),
                    KOKKOS_LAMBDA(const int a, int &nf) { if(d_failed[a] == 1) {nf++;} }, n_fail);
            } else {
                for(int a = 0; a < walk_n_rep; a++) { if(d_failed[a] == 1) {n_fail++;} }
            }
        }
        if(n_fail > 0 && (gizmo_gpu_memory_is_host_coherent() || n_fail >= 256)) {
            const struct grav_walk_scratch_plan sp = grav_walk_scratch_plan_for(n_fail, 1);
            const size_t pos_off = grav_walk_scratch_align(sp.bytes, alignof(int));
            const size_t slab_bytes = pos_off + (size_t) n_fail * sizeof(int);
            char *replay_slab = (char *) gizmo_gpu_alloc_shared(slab_bytes, "grav_pkt_replay_slab");
            if(replay_slab) {
                Vec3<double> *s_acc    = (Vec3<double> *) (replay_slab + sp.acc);
                double       *s_pot    = (double *)       (replay_slab + sp.pot);
                int          *s_idx    = (int *)          (replay_slab + sp.idx);
                int          *s_failed = (int *)          (replay_slab + sp.failed);
                int          *s_ninter = (int *)          (replay_slab + sp.ninter);
                int          *s_fbr    = (int *)          (replay_slab + sp.fail_by_reason);
                int          *s_pos    = (int *)          (replay_slab + pos_off);
                int n_compact = 0;
                if(scratch_is_device_only) {
                    Kokkos::parallel_scan("grav_pkt_fail_compact", Kokkos::RangePolicy<>(0, walk_n_rep),
                        KOKKOS_LAMBDA(const int a, int &k, bool final) {
                            if(d_failed[a] == 1) {
                                if(final && k < n_fail) {
                                    s_pos[k] = a;
                                    s_idx[k] = d_idx[a];
                                    s_failed[k] = 5;
                                }
                                k++;
                            }
                        }, n_compact);
                    if(n_compact > n_fail) {n_compact = n_fail;}
                } else {
                    int k = 0;
                    for(int a = 0; a < walk_n_rep && k < n_fail; a++) {
                        if(d_failed[a] == 1) {
                            s_pos[k] = a;
                            s_idx[k] = d_idx[a];
                            s_failed[k] = 5;
                            k++;
                        }
                    }
                    n_compact = k;
                }
                memset(s_fbr, 0, GRAV_PACKET_FAIL_REASONS * sizeof(int));
                int coop_rc = 1;
                if(n_compact > 0) {
                    static const struct gpu_grav_sched_row_t single_wide_row = {GRAV_SCHED_COOPERATIVE, 64, 64, 8, 128, 32};
                    GpuGravPacketWalk<GravPacketSingleTeamPolicy> f;
                    f.ctx = ctx; f.d_idx = s_idx; f.n_cand = n_compact;
                    f.d_acc = s_acc; f.d_ninter = s_ninter; f.d_pot = s_pot;
                    f.d_failed = s_failed; f.d_fail_by_reason = s_fbr;
                    coop_rc = gpu_grav_packet_launch_row(f, single_wide_row, 0, 0,
                                                         "gravtree_pkt_replay_coop_single_wide", nullptr);
                    if(coop_rc != 0) {
                        coop_rc = gpu_grav_packet_launch_row(f, g_grav_coop_rows[0], 0, 0,
                                                             "gravtree_pkt_replay_coop_single", nullptr);
                    }
                }
                int n_still_failed = 0;
                if(coop_rc == 0) {
                    Kokkos::parallel_reduce("grav_pkt_replay_scatter", Kokkos::RangePolicy<>(0, n_compact),
                        KOKKOS_LAMBDA(const int idx_s, int &nrem) {
                            const int a = s_pos[idx_s];
                            if(s_failed[idx_s] == 0) {
                                d_acc[a] = s_acc[idx_s];
                                d_ninter[a] = s_ninter[idx_s];
                                d_pot[a] = s_pot[idx_s];
                                d_failed[a] = 0;
                            } else {
                                d_failed[a] = 3;   /* Q=1 give-up (e.g. pseudo): replay once via unlimited flat */
                                nrem++;
                            }
                        }, n_still_failed);
                    gizmo_gpu_check_last_error("grav_pkt_replay_scatter", n_compact);
                } else if(n_compact > 0) {
                    Kokkos::parallel_for("grav_pkt_replay_mark_flat", Kokkos::RangePolicy<>(0, n_compact),
                        KOKKOS_LAMBDA(const int idx_s) {
                            d_failed[s_pos[idx_s]] = 3;
                        });
                    Kokkos::fence("grav_pkt_replay_mark_flat");
                    n_still_failed = n_compact;
                }
                if(n_still_failed > 0) {
                    gpu_gravtree_run_flat_pass(ctx, d_idx, s_pos, n_compact, /*filter_status=*/3, /*max_steps=*/0,
                                               d_acc, d_ninter, d_pot, d_failed, NULL, NULL, NULL, NULL);
                }
                Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(replay_slab);
            } else {
                gpu_gravtree_run_flat_pass(ctx, d_idx, NULL, walk_n_rep, /*filter_status=*/1, /*max_steps=*/0,
                                           d_acc, d_ninter, d_pot, d_failed, NULL, NULL, NULL, NULL);
            }
        } else if(n_fail > 0) {
            gpu_gravtree_run_flat_pass(ctx, d_idx, NULL, walk_n_rep, /*filter_status=*/1, /*max_steps=*/0,
                                       d_acc, d_ninter, d_pot, d_failed, NULL, NULL, NULL, NULL);
        }
    };

    int s3_kept_n = num_active;
    int s3_walk_mode = -1;
    bool s3_donor_active = false;
#ifdef GIZMO_GRAV_S3_LEASE_ENABLED
    if(!is_shortfall_replay && grav_s3_is_current_donor()) {
        const int s3_cap_steps = (!gizmo_gpu_default_space_is_host()) ? GRAV_FLAT_STRAGGLER_STEP_CAP : 0;
        s3_donor_active = gpu_gravtree_s3_donor_launch(ctx, idx_host, d_idx, num_active, s3_cap_steps, &s3_kept_n, &s3_walk_mode);
    }
#endif
    const int walk_n = s3_donor_active ? s3_kept_n : num_active;
    bool s3_donor_threw = false;
    bool fast_commit_done = false;
    int nsucceeded = 0;
    long long costtotal_added_ll = 0;
    int dev_has_time_fault = 0;
    try {
    int walked_as_packets = 0;
    if(s3_donor_active) {
        if(s3_walk_mode == 1) {
            walked_as_packets = (gpu_gravtree_walk_pbfs_single_wg(ctx, d_idx, walk_n, d_acc, d_ninter, d_pot,
                                                                  d_failed, d_fail_by_reason, &g_packet_shape, true) == 0);
            if(!walked_as_packets) {
                GpuGravPacketWalk<GravPacketSingleTeamPolicy> f;
                f.ctx = ctx; f.d_idx = d_idx; f.n_cand = walk_n;
                f.d_acc = d_acc; f.d_ninter = d_ninter; f.d_pot = d_pot;
                f.d_failed = d_failed; f.d_fail_by_reason = d_fail_by_reason;
                walked_as_packets = (gpu_grav_packet_launch_row(f, g_grav_coop_rows[0], 0, 0,
                                                                "gravtree_walk_packets_single", &g_packet_shape) == 0);
            }
        } else if(s3_walk_mode == 2) {
            GpuGravPacketWalk<GravPacketMaskedTeamPolicy> f;
            f.ctx = ctx; f.d_idx = d_idx; f.n_cand = walk_n;
            f.d_acc = d_acc; f.d_ninter = d_ninter; f.d_pot = d_pot;
            f.d_failed = d_failed; f.d_fail_by_reason = d_fail_by_reason;
            walked_as_packets = (gpu_grav_packet_launch_row(f, g_grav_coop_rows[0], 0, 0,
                                                            "gravtree_walk_packets_team", &g_packet_shape) == 0);
        } else {
            walked_as_packets = 0;
        }
    } else if(can_device_commit) {
        /* 1-fence fast path: launch packet/PBFS walk unfenced and immediately enqueue
         * gravtree_commit_device() on the same stream so ordinary steps pay 1 fence total. */
        walked_as_packets = (gpu_gravtree_walk_packets(ctx, d_idx, walk_n, d_acc, d_ninter, d_pot, d_failed,
                                                       d_fail_by_reason, /*fence_after=*/false) == 0);
        if(walked_as_packets) {
            const GravCommitSummary sum = run_device_commit();
            const int wc_err = gizmo_gpu_check_last_error("gravtree_walk_and_commit", num_active);
            if(wc_err != 0 || gizmo_controlled_stop_local_reason() != NULL) {
                g_pbfs_split_arrive_dirty = true;
                nsucceeded = 0;
                costtotal_added_ll = 0;
                dev_has_time_fault = 0;
                fast_commit_done = true;
            } else {
                nsucceeded = sum.nsucceeded;
                costtotal_added_ll = sum.costtotal_ll;
                dev_has_time_fault = sum.has_time_fault;
                fast_commit_done = true;
                if(sum.n_pkt_fail > 0 || sum.n_other_fail > 0) {
                    long long pkt_fail_tot = 0;
                    gpu_grav_read_fail_by_reason(d_fail_by_reason, scratch_is_device_only, g_packet_fail, &pkt_fail_tot);
                    if(sum.n_pkt_fail > 0) {
                        run_failed_packet_replay(walk_n, sum.n_pkt_fail);
                        const GravCommitSummary sum2 = run_device_commit();
                        const int rc_err = gizmo_gpu_check_last_error("gravtree_replay_commit", num_active);
                        if(rc_err != 0 || gizmo_controlled_stop_local_reason() != NULL) {
                            g_pbfs_split_arrive_dirty = true;
                        } else {
                            nsucceeded += sum2.nsucceeded;
                            costtotal_added_ll += sum2.costtotal_ll;
                            if(sum2.has_time_fault) {dev_has_time_fault = 1;}
                        }
                    }
                }
            }
        }
    } else {
        walked_as_packets = (gpu_gravtree_walk_packets(ctx, d_idx, walk_n, d_acc, d_ninter, d_pot, d_failed,
                                                       d_fail_by_reason) == 0);
    }
    if(!fast_commit_done) {
    long long packet_failures = 0;
    if(walked_as_packets) {
        /* The launcher has waited on the kernel, so the tally is complete. */
        gpu_grav_read_fail_by_reason(d_fail_by_reason, scratch_is_device_only, g_packet_fail, &packet_failures);
    } else {
        /* Say so in the artifact rather than leaving the record empty: "the ordinary schedule ran"
           and "no device walk ran" are different facts and a pricing arm has to tell them apart. */
        g_packet_shape.mode = GRAV_PACKET_MODE_FLAT;
    }
    /* The single-target walk: every candidate when the engine did not run, otherwise only the
     * members of packets that failed. A packet fails as a whole when any member meets a
     * pseudo-particle, so its other members are walked here exactly as the flat route would
     * have walked them, and only a target that meets the pseudo-particle itself is left to the
     * host loop -- the same targets the flat route leaves it.
     *
     * When running the flat route directly on a GPU backend, cap per-target tree steps at
     * GRAV_FLAT_STRAGGLER_STEP_CAP so dense collapsed-core stragglers exit cleanly before
     * gpu_grav_member_finish() and are completed by 64-thread cooperative teams (q_dev=1 when
     * sparse enough that every straggler gets its own full team; q_dev=8 when densely clustered).
     * Any straggler whose cooperative packet gives up (or if scratch/team launch declines) is
     * replayed once by an unlimited flat pass, preserving exact completion and host-fallback semantics. */
    if(!walked_as_packets || packet_failures > 0) {
        if(walked_as_packets && packet_failures > 0 && !gizmo_gpu_default_space_is_host()) {
            run_failed_packet_replay(walk_n, -1);
        } else {
        const int filter_status = walked_as_packets ? 1 : 0;
        const int cap_steps = (!walked_as_packets && !gizmo_gpu_default_space_is_host())
                                  ? GRAV_FLAT_STRAGGLER_STEP_CAP : 0;
        int flat_team = 0, flat_team_max = -1; long long flat_team_scratch = 0;
        gpu_gravtree_run_flat_pass(ctx, d_idx, NULL, walk_n, filter_status, cap_steps,
                                   d_acc, d_ninter, d_pot, d_failed,
                                   cap_steps > 0 ? d_strag_count : NULL,
                                   &flat_team, &flat_team_max, &flat_team_scratch);
        if(!walked_as_packets) {
            g_packet_shape.team = flat_team;
            g_packet_shape.team_max = flat_team_max;
            g_packet_shape.scratch_bytes = flat_team_scratch;
        }
        const int n_strag = (cap_steps > 0) ? gpu_grav_read_scalar_int(d_strag_count, scratch_is_device_only) : 0;
        if(n_strag > 0) {
            g_packet_shape.stragglers = n_strag;
            /* Carve one contiguous cached SharedSpace slab for straggler compaction + cooperative walk. */
            const struct grav_walk_scratch_plan sp = grav_walk_scratch_plan_for(n_strag, 1);
            const size_t pos_off = grav_walk_scratch_align(sp.bytes, alignof(int));
            const size_t slab_bytes = pos_off + (size_t) n_strag * sizeof(int);
            char *strag_slab = (char *) gizmo_gpu_alloc_shared(slab_bytes, "grav_straggler_slab");
            if(strag_slab) {
                Vec3<double> *s_acc    = (Vec3<double> *) (strag_slab + sp.acc);
                double       *s_pot    = (double *)       (strag_slab + sp.pot);
                int          *s_idx    = (int *)          (strag_slab + sp.idx);
                int          *s_failed = (int *)          (strag_slab + sp.failed);
                int          *s_ninter = (int *)          (strag_slab + sp.ninter);
                int          *s_fbr    = (int *)          (strag_slab + sp.fail_by_reason);
                int          *s_pos    = (int *)          (strag_slab + pos_off);
                int n_compact = 0;
                if(scratch_is_device_only) {
                    Kokkos::parallel_scan("grav_straggler_compact", Kokkos::RangePolicy<>(0, walk_n),
                        KOKKOS_LAMBDA(const int a, int &k, bool final) {
                            if(d_failed[a] == 2) {
                                if(final && k < n_strag) {
                                    s_pos[k] = a;
                                    s_idx[k] = d_idx[a];
                                    s_failed[k] = 5;
                                }
                                k++;
                            }
                        }, n_compact);
                    if(n_compact > n_strag) {n_compact = n_strag;}
                } else {
                    int k = 0;
                    for(int a = 0; a < walk_n && k < n_strag; a++) {
                        if(d_failed[a] == 2) {
                            s_pos[k] = a;
                            s_idx[k] = d_idx[a];
                            s_failed[k] = 5;
                            k++;
                        }
                    }
                    n_compact = k;
                }
                memset(s_fbr, 0, GRAV_PACKET_FAIL_REASONS * sizeof(int));
                int coop_rc = 1;
                if(n_compact > 0) {
                    const bool single_per_team =
                        ((long long) n_compact * (long long) GRAV_COOP_MAX_LANES_PER_TARGET <= (long long) gizmo_gpu_lane_count());
                    if(single_per_team) {
                        GpuGravPacketWalk<GravPacketSingleTeamPolicy> f;
                        f.ctx = ctx; f.d_idx = s_idx; f.n_cand = n_compact;
                        f.d_acc = s_acc; f.d_ninter = s_ninter; f.d_pot = s_pot;
                        f.d_failed = s_failed; f.d_fail_by_reason = s_fbr;
                        coop_rc = gpu_grav_packet_launch_row(f, g_grav_coop_rows[0], 0, 0,
                                                             "gravtree_straggler_coop_single", nullptr);
                    } else {
                        GpuGravPacketWalk<GravPacketMaskedTeamPolicy> f;
                        f.ctx = ctx; f.d_idx = s_idx; f.n_cand = n_compact;
                        f.d_acc = s_acc; f.d_ninter = s_ninter; f.d_pot = s_pot;
                        f.d_failed = s_failed; f.d_fail_by_reason = s_fbr;
                        coop_rc = gpu_grav_packet_launch_row(f, g_grav_coop_rows[0], 0, 0,
                                                             "gravtree_straggler_coop_packet", nullptr);
                    }
                }
                int n_coop_failed = 0;
                if(coop_rc == 0) {
                    for(int r = 0; r < GRAV_PACKET_FAIL_REASONS; r++) {g_packet_fail[r] += (long long) s_fbr[r];}
                    Kokkos::parallel_reduce("grav_straggler_scatter", Kokkos::RangePolicy<>(0, n_compact),
                        KOKKOS_LAMBDA(const int idx_s, int &nfail) {
                            const int a = s_pos[idx_s];
                            if(s_failed[idx_s] == 0) {
                                d_acc[a] = s_acc[idx_s];
                                d_ninter[a] = s_ninter[idx_s];
                                d_pot[a] = s_pot[idx_s];
                                d_failed[a] = 0;
                            } else {
                                d_failed[a] = 3;   /* cooperative give-up: replay once via unlimited flat */
                                nfail++;
                            }
                        }, n_coop_failed);
                    gizmo_gpu_check_last_error("grav_straggler_scatter", n_compact);
                } else if(n_compact > 0) {
                    Kokkos::parallel_for("grav_straggler_mark_replay", Kokkos::RangePolicy<>(0, n_compact),
                        KOKKOS_LAMBDA(const int idx_s) {
                            d_failed[s_pos[idx_s]] = 3;
                        });
                    Kokkos::fence("grav_straggler_mark_replay");
                    n_coop_failed = n_compact;
                }
                if(n_coop_failed > 0) {
                    gpu_gravtree_run_flat_pass(ctx, d_idx, s_pos, n_compact, /*filter_status=*/3, /*max_steps=*/0,
                                               d_acc, d_ninter, d_pot, d_failed, NULL, NULL, NULL, NULL);
                }
                Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(strag_slab);
            } else {
                int n_coop_failed = 0;
                Kokkos::parallel_reduce("grav_straggler_oom_replay", Kokkos::RangePolicy<>(0, walk_n),
                    KOKKOS_LAMBDA(const int a, int &nfail) {
                        if(d_failed[a] == 2) {d_failed[a] = 3; nfail++;}
                    }, n_coop_failed);
                gizmo_gpu_check_last_error("grav_straggler_oom_replay", walk_n);
                if(n_coop_failed > 0) {
                    gpu_gravtree_run_flat_pass(ctx, d_idx, NULL, walk_n, /*filter_status=*/3, /*max_steps=*/0,
                                               d_acc, d_ninter, d_pot, d_failed, NULL, NULL, NULL, NULL);
                }
            }
        }
        }
    }
    }
    } catch(...) {
        if(s3_donor_active) {
            s3_donor_threw = true;
        } else {
            throw;
        }
    }
#ifdef GIZMO_GRAV_S3_LEASE_ENABLED
    if(s3_donor_active) {
        gpu_gravtree_s3_donor_collect(ctx, d_idx, num_active, s3_kept_n, s3_donor_threw, scratch_is_device_only,
                                      d_acc, d_ninter, d_pot, d_failed, d_fail_by_reason);
    }
#endif
    if(can_device_commit && !fast_commit_done) {
        const GravCommitSummary sum = run_device_commit();
        gizmo_gpu_check_last_error("gravtree_commit_device", num_active);
        nsucceeded = sum.nsucceeded;
        costtotal_added_ll = sum.costtotal_ll;
        dev_has_time_fault = sum.has_time_fault;
        fast_commit_done = true;
    }
    if(is_shortfall_replay) {
        g_gpu_gravity_walk_s += timediff(gpu_walk_start, my_second());
    } else {
        g_gpu_gravity_walk_s = timediff(gpu_walk_start, my_second());
        g_gpu_gravity_walk_active = num_active;
    }
#ifdef GIZMO_GPU_GRAV_LEAF_PACK_ENABLED
    g_grav_leaf_pack_in_use = 0;
#endif
    if(fast_commit_done) {
        if(dev_has_time_fault) {
            struct gpu_grav_time_fault_t h_tf{};
            gpu_grav_read_time_fault(time_fault, scratch_is_device_only, &h_tf);
            gpu_grav_report_time_fault("gpu_gravtree_walk_primary", &h_tf, ti_curr_host, 913213);
        }
    } else {
        struct gpu_grav_time_fault_t h_tf{};
        gpu_grav_read_time_fault(time_fault, scratch_is_device_only, &h_tf);
        gpu_grav_report_time_fault("gpu_gravtree_walk_primary", &h_tf, ti_curr_host, 913213);
    }
    /* Import-completeness record.  A foreign node the sender shipped as a childless multipole, which
     * this walk's predicate now wants to descend, means the import no longer covers what the walk
     * asks of it.  Counted in the kernel and folded into the shared ledger here; gravity_tree()
     * reduces it across ranks and decides collectively whether to rebuild and redo, or stop. */
    gpu_grav_flush_shortfall_nodes();

    /* Commit each successful target once. The active list contains distinct
     * particle indices, so result fields and interaction history are disjoint. */
    if(fast_commit_done) {
        if(nsucceeded < num_active) {
            /* Rare host fallback (e.g. pseudo-particle): sync ProcessedFlag in fixed bounded chunks
             * (zero large heap allocations during fallback). */
            constexpr int kSyncChunk = 4096;
            int h_idx[kSyncChunk];
            int h_failed[kSyncChunk];
            for(int base_a = 0; base_a < num_active; base_a += kSyncChunk) {
                const int n_ch = ((num_active - base_a) < kSyncChunk) ? (num_active - base_a) : kSyncChunk;
                Kokkos::deep_copy(
                    Kokkos::View<int *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(h_idx, (size_t) n_ch),
                    Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryUnmanaged>(d_idx + base_a, (size_t) n_ch));
                Kokkos::deep_copy(
                    Kokkos::View<int *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(h_failed, (size_t) n_ch),
                    Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryUnmanaged>(d_failed + base_a, (size_t) n_ch));
                for(int k = 0; k < n_ch; k++) {
                    ProcessedFlag[h_idx[k]] = (h_failed[k] == -1) ? 1 : 0;
                }
            }
        }
    } else {
        auto commit_host_slice = [&](const int *c_idx, const int *c_failed, const Vec3<double> *c_acc,
                                     const int *c_ninter, const double *c_pot, int n_slice) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:nsucceeded,costtotal_added_ll) \
    if(!gizmo_particle_storage_is_device_resident() && gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, n_slice))
#endif
            for(int a = 0; a < n_slice; a++) {
                int i = c_idx[a];
                if(c_failed[a] == 0) {
                    P[i].GravAccel = c_acc[a];
#ifdef EVALPOTENTIAL
                    P[i].Potential = c_pot[a];
#endif

                    /* RT/aux scatter-back: copy outputs written into non-aliasing device mirrors
                     * back to host P[]/CellP[]. Checked independently for P_dev and CellP_dev. */
                    if(p_distinct) {
#ifdef RT_USE_TREECOL_FOR_NH
                        {int k; for(k=0; k<RT_USE_TREECOL_FOR_NH; k++) {P[i].ColumnDensityBins[k] = P_dev[i].ColumnDensityBins[k];}}
#endif
#ifdef SINK_SEED_FROM_LOCALGAS_TOTALMENCCRITERIA
                        P[i].MencInRcrit = P_dev[i].MencInRcrit;
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
                        P[i].tidal_tensorps = P_dev[i].tidal_tensorps;
#endif
#ifdef COMPUTE_JERK_IN_GRAVTREE
                        P[i].GravJerk = P_dev[i].GravJerk;
#endif
#ifdef COUNT_MASS_IN_GRAVTREE
                        P[i].TreeMass = P_dev[i].TreeMass;
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
                        P[i].tidal_zeta = P_dev[i].tidal_zeta;
#endif
#ifdef SPECIAL_POINT_MOTION
                        P[i].vel_of_nearest_special = P_dev[i].vel_of_nearest_special;
                        P[i].acc_of_nearest_special = P_dev[i].acc_of_nearest_special;
#ifdef SPECIAL_POINT_WEIGHTED_MOTION
                        P[i].weight_sum_for_special_point_smoothing = P_dev[i].weight_sum_for_special_point_smoothing;
#endif
#endif
#ifdef STELLAR_DILATION_LOCAL_FRAME
                        if(P[i].Type == 4) {
                            P[i].vel_of_nearest_special = P_dev[i].vel_of_nearest_special;
                            P[i].acc_of_nearest_special = P_dev[i].acc_of_nearest_special;
                            P[i].StellarDilationCandidate = P_dev[i].StellarDilationCandidate;
                            P[i].StellarDilationRadius = P_dev[i].StellarDilationRadius;
                            P[i].StellarDilationCharAccel = P_dev[i].StellarDilationCharAccel;
                            P[i].StellarDilationBoundWeight = P_dev[i].StellarDilationBoundWeight;
                        }
#endif
#ifdef SINK_CALC_DISTANCES
                        P[i].Min_Distance_to_Sink = P_dev[i].Min_Distance_to_Sink;
                        P[i].Min_xyz_to_Sink      = P_dev[i].Min_xyz_to_Sink;
#ifdef SINGLE_STAR_FIND_BINARIES
                        P[i].is_in_a_binary       = P_dev[i].is_in_a_binary;
                        P[i].Min_Sink_OrbitalTime = P_dev[i].Min_Sink_OrbitalTime;
                        if(P[i].is_in_a_binary) {
                            P[i].comp_Mass = P_dev[i].comp_Mass;
                            P[i].comp_dx   = P_dev[i].comp_dx;
                            P[i].comp_dv   = P_dev[i].comp_dv;
                        }
#endif
#ifdef SINGLE_STAR_TIMESTEPPING
                        P[i].Min_Sink_Approach_Time = P_dev[i].Min_Sink_Approach_Time;
                        P[i].Min_Sink_Freefall_time = P_dev[i].Min_Sink_Freefall_time;
#ifdef SINGLE_STAR_FB_TIMESTEPLIMIT
                        P[i].Min_Sink_FeedbackTime  = P_dev[i].Min_Sink_FeedbackTime;
#endif
#endif
#endif /* SINK_CALC_DISTANCES */
                    }
                    if(cell_distinct) {
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
                        if(P[i].Type == 0) {for(int kp = 0; kp < TREECOL_PIXELS_N; kp++) {CellP[i].TreeColDustColumn[kp] = CellP_dev[i].TreeColDustColumn[kp];}}
#endif
#ifdef RT_USE_GRAVTREE
#ifdef RT_OTVET
                        if(P[i].Type == 0) {
                            int k; for(k=0; k<N_RT_FREQ_BINS; k++) {CellP[i].ET[k] = CellP_dev[i].ET[k];}
                        }
#endif
#ifdef GALSF_FB_FIRE_RT_LONGRANGE
                        if(P[i].Type == 0 && P[i].Mass > 0) {
                            CellP[i].Rad_Flux_UV  = CellP_dev[i].Rad_Flux_UV;
                            CellP[i].Rad_Flux_EUV = CellP_dev[i].Rad_Flux_EUV;
                        }
#endif
#ifdef CHIMES_STELLAR_FLUXES
                        if(P[i].Type == 0 && P[i].Mass > 0) {
                            int kc; for(kc=0; kc<CHIMES_LOCAL_UV_NBINS; kc++) {
                                CellP[i].Chimes_G0[kc]          = CellP_dev[i].Chimes_G0[kc];
                                CellP[i].Chimes_fluxPhotIon[kc]  = CellP_dev[i].Chimes_fluxPhotIon[kc];
                            }
                        }
#endif
#if defined(RT_USE_GRAVTREE_SAVE_RAD_ENERGY)
                        if(P[i].Type == 0 && P[i].Mass > 0) {
                            int kf; for(kf=0; kf<N_RT_FREQ_BINS; kf++) {CellP[i].Rad_E_gamma[kf] = CellP_dev[i].Rad_E_gamma[kf];}
                        }
#endif
#if defined(RT_USE_GRAVTREE_SAVE_RAD_FLUX)
                        if(P[i].Type == 0 && P[i].Mass > 0) {
                            int kf; for(kf=0; kf<N_RT_FREQ_BINS; kf++) {CellP[i].Rad_Flux[kf] = CellP_dev[i].Rad_Flux[kf];}
                        }
#endif
#ifdef SINK_COMPTON_HEATING
                        if(P[i].Type == 0 && P[i].Mass > 0) {
                            CellP[i].Rad_Flux_AGN = CellP_dev[i].Rad_Flux_AGN;
                        }
#endif
#endif /* RT_USE_GRAVTREE */
#ifdef COSMIC_RAY_SUBGRID_LEBRON
                        if(P[i].Type == 0 && P[i].Mass > 0) {
                            CellP[i].SubGrid_CosmicRayEnergyDensity = CellP_dev[i].SubGrid_CosmicRayEnergyDensity;
                        }
#endif
                    }

                    ProcessedFlag[i] = 1;
                    costtotal_added_ll += (long long) c_ninter[a];
                    gravity_record_walk_work(i, c_ninter[a]);
                    gravity_last_ninter_record(i, c_ninter[a]);

                    nsucceeded++;
                } else {
                    ProcessedFlag[i] = 0;
                }
            }
        };

        if(scratch_is_device_only) {
            /* Stage DeviceSpace scratch to host in fixed bounded chunks (zero heap OOM risk). */
            constexpr int kStageChunk = 2048;
            int h_idx_ch[kStageChunk];
            int h_failed_ch[kStageChunk];
            Vec3<double> h_acc_ch[kStageChunk];
            int h_ninter_ch[kStageChunk];
            double h_pot_ch[kStageChunk];
            for(int base_a = 0; base_a < num_active; base_a += kStageChunk) {
                const int n_ch = ((num_active - base_a) < kStageChunk) ? (num_active - base_a) : kStageChunk;
                Kokkos::deep_copy(Kokkos::View<int *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(h_idx_ch, (size_t) n_ch),
                                  Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryUnmanaged>(d_idx + base_a, (size_t) n_ch));
                Kokkos::deep_copy(Kokkos::View<int *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(h_failed_ch, (size_t) n_ch),
                                  Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryUnmanaged>(d_failed + base_a, (size_t) n_ch));
                Kokkos::deep_copy(Kokkos::View<Vec3<double> *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(h_acc_ch, (size_t) n_ch),
                                  Kokkos::View<const Vec3<double> *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryUnmanaged>(d_acc + base_a, (size_t) n_ch));
                Kokkos::deep_copy(Kokkos::View<int *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(h_ninter_ch, (size_t) n_ch),
                                  Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryUnmanaged>(d_ninter + base_a, (size_t) n_ch));
                Kokkos::deep_copy(Kokkos::View<double *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(h_pot_ch, (size_t) n_ch),
                                  Kokkos::View<const double *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryUnmanaged>(d_pot + base_a, (size_t) n_ch));
                commit_host_slice(h_idx_ch, h_failed_ch, h_acc_ch, h_ninter_ch, h_pot_ch, n_ch);
            }
        } else {
            commit_host_slice(d_idx, d_failed, d_acc, d_ninter, d_pot, num_active);
        }
    }
    Costtotal += (double)costtotal_added_ll;
    if(is_shortfall_replay) {
        g_gpu_gravity_walk_work += (double)costtotal_added_ll;
    } else {
        g_gpu_gravity_walk_work = (double)costtotal_added_ll;
    }

    /* mark_clean (not invalidate): the per-active-i
     * P_dev[i]=P[i] mirror in the scatter loop above keeps arena coherent
     * for the touched indices; untouched i's were unchanged from acquire-time
     * (kernel output went to d_* buffers, not arena). Verified safe with
     * GIZMO_GPU_ARENA_DEBUG=1. */
    gpu_particles_arena_mark_clean_after_scatter("gpu_gravtree_walk_primary");
    /* No SoA invalidate: the walk wrote nothing to the tree, and the next force_treebuild fully
     * repopulates the SoA via the build pipeline. */

    release_payload_buffers();
    if(idx_host) {myfree(idx_host);}

    if(host_candidates_left) {*host_candidates_left = num_active - nsucceeded;}
    return nsucceeded;
}

extern "C" int gpu_gravtree_walk_primary(int *host_candidates_left, const StepActiveDeviceView *active,
                                         int *processed_zeroed)
{
    return gpu_gravtree_walk_primary_impl(host_candidates_left, active, processed_zeroed, false);
}

bool gpu_gravtree_shortfall_replay_ready(int *n_targets_out)
{
    if(n_targets_out) {*n_targets_out = 0;}
    if(gizmo_gpu_default_space_is_host() || !gizmo_particle_storage_is_device_resident()
       || !gravtree_discrete_device_storage()) {return false;}
    const long long local_inc = gravity_incomplete_import_count();
    const int n_sf = g_shortfall_target_count;
    if(n_sf < 0 || n_sf > GPU_GRAV_SHORTFALL_TARGET_CAP) {return false;}
    /* Permanent fail-closed invariant: never skip subset replay on a rank that observed any shortfall. */
    if((local_inc > 0 || g_shortfall_count > 0) && n_sf == 0) {return false;}
    if(n_sf == 0) {return true;}
    const auto &r = g_gravity_active_receipt;
    if(r.gen == 0 || !r.active.ids || r.active.count <= 0
       || !r.valid_work || !r.valid_bin || !r.device_work || !r.device_bin
       || r.valid_count < r.active.count) {return false;}
#if defined(ADAPTIVE_TREEFORCE_UPDATE) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
    if(!r.valid_fb || !r.device_fb) {return false;}
#endif
#ifdef STELLAR_DILATION_LOCAL_FRAME
    if(!r.valid_st || !r.device_sr || !r.device_sc) {return false;}
#endif
    /* Pre-allocate persistent subset replay buffers BEFORE the collective vote so OOM
     * triggers a clean collective fallback rather than a post-vote abort. */
    if(!g_sf_replay_ids_d) {
        const size_t bytes = (size_t) GPU_GRAV_SHORTFALL_TARGET_CAP * sizeof(int);
        if(!gizmo_device_has_room(bytes + 64u, 0.70)) {return false;}
        g_sf_replay_ids_d = (int *) gizmo_gpu_alloc_device(bytes, "grav_sf_replay_ids");
        if(!g_sf_replay_ids_d) {return false;}
    }
    if(!g_sf_replay_cnt_d) {
        if(!gizmo_device_has_room(64u, 0.70)) {return false;}
        g_sf_replay_cnt_d = (int *) gizmo_gpu_alloc_device(sizeof(int), "grav_sf_replay_cnt");
        if(!g_sf_replay_cnt_d) {return false;}
    }
    if(n_targets_out) {*n_targets_out = n_sf;}
    return true;
}

bool gpu_gravtree_prepare_shortfall_replay(StepActiveDeviceView *sf_view_out, double *costtotal_delta_out)
{
    if(costtotal_delta_out) {*costtotal_delta_out = 0.0;}
    if(!sf_view_out) {return false;}
    *sf_view_out = StepActiveDeviceView{};
    int n_sf = 0;
    if(!gpu_gravtree_shortfall_replay_ready(&n_sf)) {return false;}
    if(n_sf == 0) {
        sf_view_out->residency = StepActiveResidency::DiscreteDevice;
        return true;
    }
    const auto &r = g_gravity_active_receipt;
    const int n_act = r.active.count;
    const int *d_act = r.active.ids;
    const float *d_wrk = r.device_work;
    const signed char *d_bin = r.device_bin;
#if defined(ADAPTIVE_TREEFORCE_UPDATE) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
    const MyFloat *d_fb = r.device_fb;
#endif
#ifdef STELLAR_DILATION_LOCAL_FRAME
    const MyFloat *d_sr = r.device_sr;
    const MyFloat *d_sc = r.device_sc;
#endif
    int *d_out_ids = g_sf_replay_ids_d;
    int *d_out_cnt = g_sf_replay_cnt_d;
    struct particle_data *kp = P;
    const Kokkos::DefaultExecutionSpace exec;
    double removed_work = 0.0;
    int h_out_cnt = 0;
    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        Kokkos::deep_copy(exec,
                          Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_out_cnt, 1),
                          0);
        Kokkos::parallel_reduce("grav_sf_restore_and_compact",
                                Kokkos::RangePolicy<>(exec, 0, n_act),
                                KOKKOS_LAMBDA(const int ii, double &loc_removed) {
            const int i = d_act[ii];
            if(!gpu_grav_shortfall_target_contains(i)) {return;}
            const double prev_w = (double) d_wrk[ii];
            const double cur_w  = (double) kp[i].GravWork;
            loc_removed += (cur_w - prev_w);
            kp[i].GravWork = d_wrk[ii];
            kp[i].MinGravWorkBin = d_bin[ii];
#if defined(ADAPTIVE_TREEFORCE_UPDATE) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
            kp[i].Min_Sink_FeedbackTime = d_fb[ii];
#endif
#ifdef STELLAR_DILATION_LOCAL_FRAME
            kp[i].StellarDilationRadius = d_sr[ii];
            kp[i].StellarDilationCandidate = d_sc[ii];
#endif
            const int slot = Kokkos::atomic_fetch_add(d_out_cnt, 1);
            if(slot < GPU_GRAV_SHORTFALL_TARGET_CAP) {d_out_ids[slot] = i;}
        }, removed_work);
        Kokkos::deep_copy(exec,
                          Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(&h_out_cnt, 1),
                          Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_out_cnt, 1));
        exec.fence("grav_sf_restore_and_compact");
        if(gizmo_gpu_check_last_error("grav_sf_restore_and_compact", n_act)
           || h_out_cnt != n_sf) {
            return false;
        }
        /* Clear ProcessedFlag for ONLY the replayed targets so host state stays coherent. */
        if(ProcessedFlag) {
            std::vector<int> h_ids((size_t) h_out_cnt);
            Kokkos::deep_copy(exec,
                              Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_ids.data(), (size_t) h_out_cnt),
                              Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_out_ids, (size_t) h_out_cnt));
            exec.fence("grav_sf_clear_pflag");
            if(gizmo_gpu_check_last_error("grav_sf_clear_pflag", h_out_cnt)) {return false;}
            for(int k = 0; k < h_out_cnt; k++) {ProcessedFlag[h_ids[(size_t) k]] = 0;}
        }
    } catch(const std::exception &) {
        try {exec.fence("grav_sf_restore_err");}
        catch(...) {gravity_require_recovery_drain();}
        return false;
    }
    g_shortfall_targets_dirty = true;
    sf_view_out->ids = d_out_ids;
    sf_view_out->count = h_out_cnt;
    sf_view_out->layout = r.active.layout;
    sf_view_out->time = r.active.time;
    sf_view_out->step = r.active.step;
    sf_view_out->residency = StepActiveResidency::DiscreteDevice;
    if(costtotal_delta_out) {*costtotal_delta_out = removed_work;}
    return true;
}

int gpu_gravtree_walk_shortfall_subset(int *host_candidates_left, const StepActiveDeviceView *subset)
{
    return gpu_gravtree_walk_primary_impl(host_candidates_left, subset, nullptr, true);
}



/* ========================================================================= *
 * GPU Ewald-correction walk (pure-tree periodic gravity).                   *
 *                                                                            *
 * Mirrors force_treeevaluate_ewald_correction() mode=0 (forcetree.cc:2631).  *
 * Runs as a second pass over active targets when Ewald_iter==1, after the    *
 * primary walk has completed its Ewald_iter==0 pass. Adds the periodic-image *
 * correction to P[target].GravAccel via trilinear interpolation of the Ewald *
 * lookup tables (fcorrx/y/z), with the same opening criteria and            *
 * nearest-image wrapping as the CPU walk. No optional payloads (monopole     *
 * only), no softening kernel.                                                *
 * ========================================================================= */
#if defined(BOX_PERIODIC) && !defined(GRAVITY_NOT_PERIODIC)

/* SharedSpace mirrors of the four Ewald correction tables. Seeded once from
 * the CPU-side static tables in forcetree.cc via gizmo_get_ewald_tables().
 * Flat layout: index [i*(EN+1)^2 + j*(EN+1) + k] with EN = GIZMO_EWALD_EN. */
static MyFloat *g_d_fcorrx   = NULL;
static MyFloat *g_d_fcorry   = NULL;
static MyFloat *g_d_fcorrz   = NULL;
static MyFloat *g_d_potcorr  = NULL;
static double   g_ewald_fac_intp = 0.0;
static int      g_ewald_tables_ready = 0;

static int gpu_ewald_tables_acquire(void)
{
    if(g_ewald_tables_ready) return 0;
    const MyFloat *fx, *fy, *fz, *fp;
    double fi;
    gizmo_get_ewald_tables(&fx, &fy, &fz, &fp, &fi);
    long n  = (long)(GIZMO_EWALD_EN + 1) * (GIZMO_EWALD_EN + 1) * (GIZMO_EWALD_EN + 1);
    long sz = n * sizeof(MyFloat);
    g_d_fcorrx  = (MyFloat *) gizmo_gpu_alloc_shared(sz, "gravity_walk");
    g_d_fcorry  = (MyFloat *) gizmo_gpu_alloc_shared(sz, "gravity_walk");
    g_d_fcorrz  = (MyFloat *) gizmo_gpu_alloc_shared(sz, "gravity_walk");
    g_d_potcorr = (MyFloat *) gizmo_gpu_alloc_shared(sz, "gravity_walk");
    if(!g_d_fcorrx || !g_d_fcorry || !g_d_fcorrz || !g_d_potcorr) {
        printf("gpu_ewald_tables_acquire: kokkos_malloc failed\n");
        endrun(914101);
        return 1;   /* soft bad-stop: caller skips the Ewald walk on not-ready tables */
    }
    memcpy(g_d_fcorrx,  fx, sz);
    memcpy(g_d_fcorry,  fy, sz);
    memcpy(g_d_fcorrz,  fz, sz);
    memcpy(g_d_potcorr, fp, sz);
    gizmo_gpu_place_shared(g_d_fcorrx,  sz, GPU_TREE_STORAGE_PLACEMENT, "grav_ewald_fcorrx");
    gizmo_gpu_place_shared(g_d_fcorry,  sz, GPU_TREE_STORAGE_PLACEMENT, "grav_ewald_fcorry");
    gizmo_gpu_place_shared(g_d_fcorrz,  sz, GPU_TREE_STORAGE_PLACEMENT, "grav_ewald_fcorrz");
    gizmo_gpu_place_shared(g_d_potcorr, sz, GPU_TREE_STORAGE_PLACEMENT, "grav_ewald_potcorr");
    g_ewald_fac_intp = fi;
    g_ewald_tables_ready = 1;
    return 0;
}

#ifdef GIZMO_GPU_EWALD_POT_CORRECTION
static bool gpu_ewald_pot_table_is_ready(void)
{
    return (g_d_potcorr != NULL);
}

static int gpu_ewald_acquire_pot_data(struct gpu_ewald_pot_data_t *out)
{
    out->potcorr = NULL; out->fac_intp = 0.0; out->active = 0;
    if(gpu_ewald_tables_acquire() != 0) return 1;   /* table acquire failed; caller hard-stops */
    out->potcorr  = g_d_potcorr;
    out->fac_intp = g_ewald_fac_intp;
    out->active   = 1;
    return 0;
}
#endif

/* Device-side Ewald walk for a single target. Returns 1 on success (acc
 * written), 0 if a pseudo-particle was encountered (defer to CPU). Every source
 * is read at the walk time without being drifted, through the same two readers
 * as the primary walk (position and mass only: the correction needs no more). */
static KOKKOS_INLINE_FUNCTION int
gpu_ewald_walk_one(int target,
                   int treeBase, int treeParticleSlots, int maxNodes, int maxForeignNodes,    /* LET */
                   struct particle_data *P_dev, struct gas_cell_data *CellP_dev, integertime ti,
                   const struct gpu_gravity_tree_soa_t *tree_soa, const struct extNODE *ext_nodes,
                   const struct DriftKickTableView &tables, struct gpu_grav_time_fault_t *time_fault,
#ifdef GRAVITY_HYBRID_OPENING_CRIT
                   int is_first_step,   /* hybrid opening: relative criterion applies only after step 0 */
#endif
                   const MyFloat *fcorrx, const MyFloat *fcorry, const MyFloat *fcorrz,
                   double fac_intp, double boxsize, double boxhalf,
                   double errtoltheta, double errtolforceacc,
                   Vec3<double> &acc_out)
{
    Vec3<double> pos = P_dev[target].Pos;
    double aold = errtolforceacc * P_dev[target].OldAcc;
    Vec3<double> acc = {0.0, 0.0, 0.0};

    int no = treeBase; /* root node */
    while(no >= 0)
    {
        double mass = 0.0, len_node = 0.0;
        Vec3<double> dr = {0.0, 0.0, 0.0};
        int is_leaf = 0;
        int idx = 0;
        /* What the imported tree allows this walk to do with the node; set once per node, above every
         * branch that could descend it, exactly as the primary walk does (see let_data.h).  Particle
         * leaves never reach the branches that read it, so a local node is the right default. */
        grav_node_kind_t node_kind = GRAV_NODE_LOCAL;
        if(no >= treeParticleSlots && no < treeBase) {return 0;} /* gap: malformed tree -- defer; the CPU Ewald walk's guard stops loudly */
        if(no < treeParticleSlots) /* particle leaf */
        {
            const gpu_grav_particle_now_t motion = gpu_grav_particle_source_at(P_dev, CellP_dev, no, ti, tables, time_fault);
            dr[0] = motion.pos[0] - pos[0];
            dr[1] = motion.pos[1] - pos[1];
            dr[2] = motion.pos[2] - pos[2];
            mass  = motion.mass;
            is_leaf = 1;
        }
        else if(no >= treeBase + maxNodes + maxForeignNodes) /* pseudo-particle — defer to CPU (foreign-node range below) */
        {
            return 0;
        }
        else /* internal node */
        {
            idx = no - treeBase;
            /* The wire tag is the authority on whether this node's children were shipped.  Read it
             * before either descent below.  Only the tag is needed: the Ewald correction depends on
             * mass and separation alone, so a foreign leaf carries no identity to restore. */
            {
                int in_foreign_n = (no >= treeBase + maxNodes);
                int fl_tag = 0;
                if(in_foreign_n && tree_soa->foreign_leaf_tag) {
                    int fs = idx - maxNodes;
                    if(fs >= 0 && fs < tree_soa->foreign_leaf_cap) {fl_tag = tree_soa->foreign_leaf_tag[fs];}
                }
                node_kind = grav_classify_node(in_foreign_n, fl_tag, tree_soa->nextnode[idx], tree_soa->bitflags[idx]);
            }
            /* skip single-particle node (open it to its daughter chain).  A terminal foreign node
             * holds one particle whose multipole is that particle exactly, and its nextnode is the
             * continuation past the subtree, so use it where it stands instead. */
            if(!(tree_soa->bitflags[idx] & (1 << BITFLAG_MULTIPLEPARTICLES))) {
                if(node_kind == GRAV_NODE_LOCAL || node_kind == GRAV_NODE_FOREIGN_OPENABLE) {
                    no = tree_soa->nextnode[idx];
                    continue;
                }
            }
            node_motion_prediction motion;
            if(gpu_grav_node_motion_at(*tree_soa, ext_nodes, idx, no, ti, tables, motion)) {
                gpu_grav_note_source_ahead(time_fault, 1, no, tree_soa->node_ti[idx]);
            }
            mass  = tree_soa->mass[idx];
            dr[0] = motion.s_[0] - pos[0];
            dr[1] = motion.s_[1] - pos[1];
            dr[2] = motion.s_[2] - pos[2];
            len_node = motion.len_;   /* the geometric centre does not move between builds; the length is widened */
        }

        /* nearest-image wrap on the displacement (shared SSOT helper) */
        gravity_box_nearest_image(dr[0], dr[1], dr[2], -1);

        if(is_leaf) {
            no = tree_soa->nextnode_aux[no];
        } else {
            /* Opening check + periodic-boundary skip (mirrors forcetree.cc:2769-2842) */
            double r2  = dr[0]*dr[0] + dr[1]*dr[1] + dr[2]*dr[2];
            if(r2 <= 0) r2 = 1e-300;
            double len = len_node;
            int openflag = 0;
            if(errtoltheta) {
                if(len * len > r2 * errtoltheta * errtoltheta) openflag = 1;
            }
#ifndef GRAVITY_HYBRID_OPENING_CRIT
            else {
#else
            /* hybrid: relative criterion only after step 0 (mirrors forcetree.cc:3489-3493) */
            if(!is_first_step) {
#endif
                if(mass * len * len > r2 * r2 * aold) {
                    openflag = 1;
                } else {
                    double ad0 = tree_soa->center[idx][0] - pos[0], ad1 = tree_soa->center[idx][1] - pos[1], ad2 = tree_soa->center[idx][2] - pos[2];
                    double adx = gravity_box_long_abs_x(ad0, ad1, ad2, -1);
                    double ady = gravity_box_long_abs_y(ad0, ad1, ad2, -1);
                    double adz = gravity_box_long_abs_z(ad0, ad1, ad2, -1);
                    if(adx < 0.60*len && ady < 0.60*len && adz < 0.60*len) openflag = 1;
                }
            }
            if(openflag) {
                /* The multipole may still stand in for the whole node, but only if the node lies
                 * wholly on one side of every periodic boundary -- otherwise its daughters map to
                 * different nearest images -- and only if it is small compared with the box. */
                int must_refine = 0;
                for(int kdim = 0; kdim < 3 && !must_refine; kdim++) {
                    double uk = tree_soa->center[idx][kdim] - pos[kdim];
                    if(uk >  boxhalf) {uk -= boxsize;} else if(uk < -boxhalf) {uk += boxsize;}
                    if(((uk < 0) ? -uk : uk) > 0.5*(boxsize - len)) { must_refine = 1; }
                }
                if(!must_refine && len > 0.20 * boxsize) { must_refine = 1; }  /* cell too large */
                if(must_refine) {
                    /* Only a node shipped with its children can be resolved below.  A foreign leaf is
                     * a single particle, so refining it would change nothing.  A truncated aggregate
                     * is neither: counted on device, reported once by the host after the walk. */
                    if(!grav_node_is_terminal(node_kind)) { no = tree_soa->nextnode[idx]; continue; }
                    if(node_kind == GRAV_NODE_FOREIGN_TRUNCATED || node_kind == GRAV_NODE_FOREIGN_UNSHIPPABLE) {
                        Kokkos::atomic_add(&g_inv_fterm_aggregate, 1LL);
                        if(node_kind == GRAV_NODE_FOREIGN_TRUNCATED) {gpu_grav_record_shortfall_node(no);}
                        if(node_kind == GRAV_NODE_FOREIGN_UNSHIPPABLE) {Kokkos::atomic_add(&g_unship_aggregate, 1LL);}
                    }
                }
            }
            no = tree_soa->sibling[idx];
        }

        /* Trilinear interp of the Ewald force octant tables via the shared SSOT helper
         * (gravtree_ewald.h): weights from |dr| once, applied to all three tables; the
         * odd-force per-component signs stay here. */
        double signx = (dr[0] < 0) ? +1.0 : -1.0;
        double signy = (dr[1] < 0) ? +1.0 : -1.0;
        double signz = (dr[2] < 0) ? +1.0 : -1.0;
        grav_ewald_interp_weights ew = grav_ewald_interp_setup(dr[0], dr[1], dr[2], fac_intp);
        acc[0] += mass * signx * grav_ewald_interp_apply(fcorrx, ew);
        acc[1] += mass * signy * grav_ewald_interp_apply(fcorry, ew);
        acc[2] += mass * signz * grav_ewald_interp_apply(fcorrz, ew);
    }

    acc_out = acc;
    return 1;
}

extern "C" int gpu_ewald_walk_primary(void)
{
    GIZMO_GPU_ENSURE_ALL_FRESH();
    if(Ewald_iter == 0) {return 0;}
#ifdef PMGRID
    return 0; /* Ewald walk not needed under TreePM (gravtree.cc:734 gate) */
#else
    gravity_frozen_require_host();
    int num_active_total = (int) ActiveParticleList.size();
    if(num_active_total <= 0) {return 0;}

    const integertime ti_curr_host = gizmo_host_ti_current();

    /* Re-acquire the tree SoA (cache-hit).  soa->nextnode_aux aliases UVM Nextnode[]; no per-walk
     * memcpy.  Sources are read at the walk time, as in the primary walk, so this pass runs whichever
     * route the primary took. */
    int min_nodes = MaxNodes + 1;
    gpu_gravity_tree_acquire(min_nodes, Nodes_base, Extnodes_base);
    const struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    if(!soa) {return 0;}

    gpu_particles_arena_set_site("gpu_gravtree_walk_ewald");
    gpu_particles_arena_acquire(NumPart, P, CellP);
    struct particle_data *P_dev = gpu_particles_arena_P();
    struct gas_cell_data *CellP_dev = gpu_particles_arena_CellP();   /* NULL on a gas-free problem; read only for a gas source */
    if(!P_dev || ((All.TotN_gas > 0) && !CellP_dev)) {return 0;}

    if(gpu_ewald_tables_acquire() != 0) {return 1;}   /* soft bad-stop: tables not ready, skip walk (idx_host not yet alloc'd); drains at next poll */

    int *idx_host = (int *) mymalloc("gpu_ewald_idx", num_active_total * sizeof(int));
    int num_active = 0;
    for(int a = 0; a < num_active_total; a++) {
        int i = ActiveParticleList[a];
        if(ProcessedFlag[i]) continue;
        /* SSOT pre-walk candidacy (Mass>0 + Hermite eligibility + needs_new_treeforce):
         * parity with the CPU primary loop + finalization (see primary walk). */
        if(!gravity_treewalk_candidate_prewalk(i, a)) continue;
        idx_host[num_active++] = i;
    }
    if(num_active == 0) { myfree(idx_host); return 0; }

    if(gpu_grav_answer_node_claims(ti_curr_host, "gpu_ewald_walk_primary") != 0) {myfree(idx_host); return 1;}
    struct DriftKickTableView tables_snap;
    if(drift_kick_table_mirror_refresh(&tu_drift_kick_table_dev, &tables_snap) != 0) {myfree(idx_host); return 1;}   /* soft bad-stop already requested */

    const struct grav_walk_scratch_plan scratch = grav_walk_scratch_plan_for(num_active, 0);
    char *scratch_block = gpu_grav_walk_scratch_acquire(scratch.bytes);
    if(!scratch_block) {printf("gpu_ewald_walk_primary: kokkos_malloc failed\n"); endrun(914102); myfree(idx_host); return 1;}
    struct gpu_grav_time_fault_t *time_fault = (struct gpu_grav_time_fault_t *) (scratch_block + scratch.time_fault);
    memset(time_fault, 0, sizeof(struct gpu_grav_time_fault_t));
    const struct extNODE *Extnodes_snap = gpu_gravity_tree_host_aos_stale() ? NULL : Extnodes;   /* NULL: pending kicks live in the mirror */
    int          *d_idx    = (int *)          (scratch_block + scratch.idx);
    int          *d_failed = (int *)          (scratch_block + scratch.failed);
    Vec3<double> *d_acc    = (Vec3<double> *) (scratch_block + scratch.acc);
    memcpy(d_idx, idx_host, num_active * sizeof(int));
    memset(d_failed, 0, num_active * sizeof(int));

    /* snapshot scalars */
    const int treeBase            = All.TreeNodeIndexBase;
    const int treeParticleSlots_snap = All.TreeParticleSlots;
    const int maxNodes_snap      = MaxNodes;
    const int maxForeignNodes_sn = MaxForeignNodes;    /* LET */
    const double boxsize     = All.BoxSize;
    const double boxhalf     = 0.5 * All.BoxSize;
    const double fac_intp    = g_ewald_fac_intp;
    const double errtoltheta = All.ErrTolTheta;
    const double errtolforceacc = All.ErrTolForceAcc;
    const MyFloat *fcorrx_dev = g_d_fcorrx;
    const MyFloat *fcorry_dev = g_d_fcorry;
    const MyFloat *fcorrz_dev = g_d_fcorrz;
    const struct gpu_gravity_tree_soa_t soa_snap = *soa;
#ifdef GRAVITY_HYBRID_OPENING_CRIT
    /* host-evaluate the first-step predicate once; captured by value into the device walk */
    const int is_first_step_snap = (All.Ti_Current == 0 && RestartFlag != 1);
#endif

    /* Import-completeness guard: reset the per-walk counter (see the primary walk). */
    gpu_grav_reset_shortfall_nodes();

    Kokkos::RangePolicy<Kokkos::Schedule<Kokkos::Dynamic>, Kokkos::IndexType<int>> ewald_policy(0, num_active, Kokkos::ChunkSize(1));   /* as the tree walk: uneven per-target cost */
    Kokkos::parallel_for("gpu_ewald_walk_primary", ewald_policy, KOKKOS_LAMBDA(int a) {
        int target = d_idx[a];
        Vec3<double> acc;
        int ok = gpu_ewald_walk_one(target, treeBase, treeParticleSlots_snap, maxNodes_snap, maxForeignNodes_sn,
                                     P_dev, CellP_dev, ti_curr_host, &soa_snap, Extnodes_snap, tables_snap, time_fault,
#ifdef GRAVITY_HYBRID_OPENING_CRIT
                                     is_first_step_snap,
#endif
                                     fcorrx_dev, fcorry_dev, fcorrz_dev,
                                     fac_intp, boxsize, boxhalf,
                                     errtoltheta, errtolforceacc,
                                     acc);
        if(ok == 1) {d_acc[a] = acc; d_failed[a] = 0;}
        else        {d_failed[a] = 1;}   /* met a pseudo-particle */
    });
    Kokkos::fence();
    gizmo_gpu_check_last_error("gpu_ewald_walk_primary", num_active);
    gpu_grav_report_time_fault("gpu_ewald_walk_primary", time_fault, ti_curr_host, 914103);
    /* Import-completeness record, same contract and same ledger as the primary walk: a foreign node
     * the sender shipped as a childless multipole, which this walk has to resolve below, means the
     * import no longer covers what the walk asks of it. */
    gpu_grav_flush_shortfall_nodes();

    int nsucceeded = 0;
    for(int a = 0; a < num_active; a++) {
        if(!d_failed[a]) {
            int target = idx_host[a];
            P[target].GravAccel[0] += d_acc[a][0];
            P[target].GravAccel[1] += d_acc[a][1];
            P[target].GravAccel[2] += d_acc[a][2];
            ProcessedFlag[target] = 1;
            nsucceeded++;
        }
    }

    myfree(idx_host);
    return nsucceeded;
#endif /* !PMGRID */
}

#else /* !(BOX_PERIODIC && !GRAVITY_NOT_PERIODIC) */

extern "C" int gpu_ewald_walk_primary(void) {return 0;}

#endif

/* =========================================================================
 * HBM-resident gravity bookkeeping & finalization kernels
 * ========================================================================= */
extern "C" int gpu_refresh_old_acc(void)
{
    const int n = NumPart;
    if(n <= 0) {return 1;}
    if(!P || !gizmo_particle_storage_is_device_resident()
       || !gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, (long long) n)) {return 0;}
    const Kokkos::DefaultExecutionSpace exec;
    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        struct particle_data *kp = P;
        Kokkos::parallel_for("gpu_refresh_old_acc", Kokkos::RangePolicy<>(exec, 0, n),
                             KOKKOS_LAMBDA(const int i) {
            kp[i].OldAcc = kp[i].OldAcc_LatestWalk;
        });
        exec.fence("gpu_refresh_old_acc");
        return gizmo_gpu_check_last_error("gpu_refresh_old_acc", n, 0) == 0 ? 1 : 0;
    } catch(const std::exception &) {
        try {exec.fence("gpu_refresh_old_acc_err");} catch(...) {}
        return 0;
    }
}

extern "C" int gpu_gravtree_prewalk_init_resident(int n_active, int hermite_only,
                                                  int want_frz_i, int want_wrk_i, int want_fb_i, int want_st_i)
{
    if(n_active <= 0) {return 1;}
    if(!P || hermite_only) {return 0;}
    StepActiveDeviceView active_view;
    if(!step_borrow_active_device(active_view) || active_view.count != n_active || !active_view.ids) {return 0;}
    if(!gizmo_particle_storage_is_device_resident() || !gravtree_discrete_device_storage()) {return 0;}
    auto &receipt = g_gravity_active_receipt;
    if(!receipt.matches(active_view)) {return 0;}

    const bool want_frz = (want_frz_i != 0);
    const bool want_wrk = (want_wrk_i != 0);
    const bool want_fb  = (want_fb_i  != 0);
    const bool want_st  = (want_st_i  != 0);
    const size_t n = (size_t) n_active;

    /* Ensure persistent slabs (draining frozen_user_event inside device_frozen acquire — P1-5).
     * Pin the receipt during slab checks so an internal HBM trim cannot clear our own active view. */
    receipt.pinned = true;
    bool slabs_ok = true;
    if(want_frz && !grav_receipt_ensure_slab(receipt.device_frozen, receipt.frozen_cap, n, "grav_pre_frz", /*is_frozen=*/true)) {slabs_ok = false;}
    if(slabs_ok && want_wrk && !grav_receipt_ensure_slab(receipt.device_work, receipt.work_cap, n, "grav_pre_wrk")) {slabs_ok = false;}
    if(slabs_ok && want_wrk && !grav_receipt_ensure_slab(receipt.device_bin, receipt.bin_cap, n, "grav_pre_bin")) {slabs_ok = false;}
    if(slabs_ok && want_fb  && !grav_receipt_ensure_slab(receipt.device_fb, receipt.fb_cap, n, "grav_pre_fb")) {slabs_ok = false;}
    if(slabs_ok && want_st  && !grav_receipt_ensure_slab(receipt.device_sr, receipt.sr_cap, n, "grav_pre_sr")) {slabs_ok = false;}
    if(slabs_ok && want_st  && !grav_receipt_ensure_slab(receipt.device_sc, receipt.sc_cap, n, "grav_pre_sc")) {slabs_ok = false;}
    if(!slabs_ok) {
        receipt.pinned = false;
        return 0;
    }

    const int *d_act = active_view.ids;
    unsigned char *d_frz = want_frz ? receipt.device_frozen : nullptr;
    float *d_wrk = want_wrk ? receipt.device_work : nullptr;
    signed char *d_bin = want_wrk ? receipt.device_bin : nullptr;
    MyFloat *d_fb = want_fb ? receipt.device_fb : nullptr;
    MyFloat *d_sr = want_st ? receipt.device_sr : nullptr;
    MyFloat *d_sc = want_st ? receipt.device_sc : nullptr;

    const Kokkos::DefaultExecutionSpace exec;
    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        struct particle_data *kp = P;
        Kokkos::parallel_for("gpu_gravtree_prewalk_init_resident", Kokkos::RangePolicy<>(exec, 0, n_active),
                             KOKKOS_LAMBDA(const int ii) {
            const int i = d_act[ii];
            if(want_wrk) {
                d_wrk[ii] = kp[i].GravWork;
                d_bin[ii] = kp[i].MinGravWorkBin;
            }
#ifdef ADAPTIVE_TREEFORCE_UPDATE
            if(want_frz) {
                unsigned char need = 0u;
#ifdef STELLAR_DILATION_LOCAL_FRAME
                if(kp[i].Type == 4
#ifdef HERMITE_INTEGRATION
                   && !eligible_for_hermite(i, kp)
#endif
                   && (timestep_dilation_factor(i, kp) < 1. || kp[i].StellarDilationCandidate < 1.)) {need = 1u;}
#endif
#ifdef SINGLE_STAR_SINK_DYNAMICS
                if(!need && kp[i].Type == 5) {need = 1u;}
#endif
                if(!need && kp[i].time_since_last_treeforce >= kp[i].tdyn_step_for_treeforce * ADAPTIVE_TREEFORCE_UPDATE) {need = 1u;}
#ifdef SINGLE_STAR_FB_TIMESTEPLIMIT
                else if(!need && kp[i].Type == 0 && kp[i].time_since_last_treeforce >= kp[i].Min_Sink_FeedbackTime) {need = 1u;}
#endif
                d_frz[ii] = need;
            }
#if defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
            if(want_fb) {d_fb[ii] = kp[i].Min_Sink_FeedbackTime;}
#endif
#endif
#ifdef STELLAR_DILATION_LOCAL_FRAME
            if(want_st) {
                d_sr[ii] = kp[i].StellarDilationRadius;
                d_sc[ii] = kp[i].StellarDilationCandidate;
            }
#endif
        });
        /* Zero D2H copies and zero fence: stream-ordered directly ahead of move_particles and
         * gravtree_select_active_device on Kokkos::DefaultExecutionSpace. */
        receipt.valid_count = n_active;
        if(want_frz) {receipt.valid_frozen = true; receipt.device_only_frozen = true;}
        if(want_wrk) {receipt.valid_work = true; receipt.valid_bin = true;}
        if(want_fb)  {receipt.valid_fb = true;}
        if(want_st)  {receipt.valid_st = true;}
        receipt.pinned = false;
        return 1;
    } catch(const std::exception &) {
        try {exec.fence("gpu_gravtree_prewalk_init_resident_err");}
        catch(...) {gravity_require_recovery_drain();}
        receipt.pinned = false;
        return 0;
    }
}

extern "C" int gpu_gravtree_prewalk_init(const int *active_list, int n_active, int hermite_only,
                                         unsigned char *frozen_cand_out,
                                         float *grav_work_out, signed char *grav_work_bin_out,
                                         MyFloat *feedback_time_out,
                                         MyFloat *stellar_r_out, MyFloat *stellar_cand_out)
{
    auto &receipt = g_gravity_active_receipt;
    if(n_active <= 0) {return 1;}
    if(!P) {return 0;}
    StepActiveDeviceView active_view;
    const bool borrowed_ids = (active_list == nullptr) && step_borrow_active_device(active_view)
        && active_view.count == n_active && active_view.ids != nullptr;
    if(!borrowed_ids && !active_list) {return 0;}
    if(!gizmo_particle_storage_is_device_resident()
       || (!(borrowed_ids && gravtree_discrete_device_storage())
           && !gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, (long long) n_active))) {return 0;}

    const bool want_frz = (frozen_cand_out != nullptr);
    const bool want_wrk = (grav_work_out != nullptr && grav_work_bin_out != nullptr);
    const bool want_fb  = (feedback_time_out != nullptr);
    const bool want_st  = (stellar_r_out != nullptr && stellar_cand_out != nullptr);
    const size_t n = (size_t) n_active;
    const bool store_in_receipt = borrowed_ids && !hermite_only && receipt.matches(active_view);

    int *d_act_alloc = nullptr;
    unsigned char *d_frz_tmp = nullptr;
    float *d_wrk_tmp = nullptr;
    signed char *d_bin_tmp = nullptr;
    MyFloat *d_fb_tmp = nullptr;
    MyFloat *d_sr_tmp = nullptr;
    MyFloat *d_sc_tmp = nullptr;

    const int *d_act = borrowed_ids ? active_view.ids : nullptr;
    unsigned char *d_frz = nullptr;
    float *d_wrk = nullptr;
    signed char *d_bin = nullptr;
    MyFloat *d_fb = nullptr;
    MyFloat *d_sr = nullptr;
    MyFloat *d_sc = nullptr;

    bool alloc_ok = true;
    if(!borrowed_ids) {
        if(!gizmo_device_has_room(n * sizeof(int) + 64u, 0.5)) {alloc_ok = false;}
        else {d_act_alloc = (int *) gizmo_gpu_alloc_device(n * sizeof(int), "grav_pre_act"); d_act = d_act_alloc; if(!d_act) {alloc_ok = false;}}
    }
    if(alloc_ok && store_in_receipt) {
        if(want_frz) {alloc_ok = grav_receipt_ensure_slab(receipt.device_frozen, receipt.frozen_cap, n, "grav_pre_frz", /*is_frozen=*/true); d_frz = receipt.device_frozen;}
        if(alloc_ok && want_wrk) {alloc_ok = grav_receipt_ensure_slab(receipt.device_work, receipt.work_cap, n, "grav_pre_wrk"); d_wrk = receipt.device_work;}
        if(alloc_ok && want_wrk) {alloc_ok = grav_receipt_ensure_slab(receipt.device_bin, receipt.bin_cap, n, "grav_pre_bin"); d_bin = receipt.device_bin;}
        if(alloc_ok && want_fb)  {alloc_ok = grav_receipt_ensure_slab(receipt.device_fb, receipt.fb_cap, n, "grav_pre_fb"); d_fb = receipt.device_fb;}
        if(alloc_ok && want_st)  {alloc_ok = grav_receipt_ensure_slab(receipt.device_sr, receipt.sr_cap, n, "grav_pre_sr"); d_sr = receipt.device_sr;}
        if(alloc_ok && want_st)  {alloc_ok = grav_receipt_ensure_slab(receipt.device_sc, receipt.sc_cap, n, "grav_pre_sc"); d_sc = receipt.device_sc;}
    } else if(alloc_ok) {
        const size_t need_b = n * ((want_frz ? sizeof(unsigned char) : 0u)
                                   + (want_wrk ? (sizeof(float) + sizeof(signed char)) : 0u)
                                   + (want_fb ? sizeof(MyFloat) : 0u)
                                   + (want_st ? (2u * sizeof(MyFloat)) : 0u)) + 64u;
        if(!gizmo_device_has_room(need_b, 0.5)) {alloc_ok = false;}
        if(alloc_ok && want_frz) {d_frz_tmp = (unsigned char *) gizmo_gpu_alloc_device(n * sizeof(unsigned char), "grav_pre_frz"); d_frz = d_frz_tmp; if(!d_frz) {alloc_ok = false;}}
        if(alloc_ok && want_wrk) {d_wrk_tmp = (float *) gizmo_gpu_alloc_device(n * sizeof(float), "grav_pre_wrk"); d_wrk = d_wrk_tmp; if(!d_wrk) {alloc_ok = false;}}
        if(alloc_ok && want_wrk) {d_bin_tmp = (signed char *) gizmo_gpu_alloc_device(n * sizeof(signed char), "grav_pre_bin"); d_bin = d_bin_tmp; if(!d_bin) {alloc_ok = false;}}
        if(alloc_ok && want_fb)  {d_fb_tmp  = (MyFloat *) gizmo_gpu_alloc_device(n * sizeof(MyFloat), "grav_pre_fb"); d_fb = d_fb_tmp; if(!d_fb) {alloc_ok = false;}}
        if(alloc_ok && want_st)  {d_sr_tmp  = (MyFloat *) gizmo_gpu_alloc_device(n * sizeof(MyFloat), "grav_pre_sr"); d_sr = d_sr_tmp; if(!d_sr) {alloc_ok = false;}}
        if(alloc_ok && want_st)  {d_sc_tmp  = (MyFloat *) gizmo_gpu_alloc_device(n * sizeof(MyFloat), "grav_pre_sc"); d_sc = d_sc_tmp; if(!d_sc) {alloc_ok = false;}}
    }

    int ok = 0;
    if(alloc_ok) {
        const Kokkos::DefaultExecutionSpace exec;
        try {
            GIZMO_GPU_ENSURE_ALL_FRESH();
            if(d_act_alloc) {
                Kokkos::deep_copy(exec,
                                  Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_act_alloc, n),
                                  Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(active_list, n));
            }
            struct particle_data *kp = P;
            Kokkos::parallel_for("gpu_gravtree_prewalk_init", Kokkos::RangePolicy<>(exec, 0, n_active),
                                 KOKKOS_LAMBDA(const int ii) {
                const int i = d_act[ii];
                if(want_wrk) {
                    d_wrk[ii] = kp[i].GravWork;
                    d_bin[ii] = kp[i].MinGravWorkBin;
                }
#ifdef ADAPTIVE_TREEFORCE_UPDATE
                if(want_frz) {
                    unsigned char need = 0u;
#ifdef STELLAR_DILATION_LOCAL_FRAME
                    if(kp[i].Type == 4
#ifdef HERMITE_INTEGRATION
                       && !eligible_for_hermite(i, kp)
#endif
                       && (timestep_dilation_factor(i, kp) < 1. || kp[i].StellarDilationCandidate < 1.)) {need = 1u;}
#endif
#ifdef SINGLE_STAR_SINK_DYNAMICS
                    if(!need && kp[i].Type == 5) {need = 1u;}
#endif
                    if(!need && kp[i].time_since_last_treeforce >= kp[i].tdyn_step_for_treeforce * ADAPTIVE_TREEFORCE_UPDATE) {need = 1u;}
#ifdef SINGLE_STAR_FB_TIMESTEPLIMIT
                    else if(!need && kp[i].Type == 0 && kp[i].time_since_last_treeforce >= kp[i].Min_Sink_FeedbackTime) {need = 1u;}
#endif
                    d_frz[ii] = need;
                }
#if defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
                if(want_fb) {d_fb[ii] = kp[i].Min_Sink_FeedbackTime;}
#endif
#endif
#ifdef STELLAR_DILATION_LOCAL_FRAME
                if(want_st) {
                    d_sr[ii] = kp[i].StellarDilationRadius;
                    d_sc[ii] = kp[i].StellarDilationCandidate;
                }
#endif
            });
            if(want_frz) {
                Kokkos::deep_copy(exec,
                                  Kokkos::View<unsigned char*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(frozen_cand_out, n),
                                  Kokkos::View<const unsigned char*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_frz, n));
            }
            if(want_wrk) {
                Kokkos::deep_copy(exec,
                                  Kokkos::View<float*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(grav_work_out, n),
                                  Kokkos::View<const float*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_wrk, n));
                Kokkos::deep_copy(exec,
                                  Kokkos::View<signed char*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(grav_work_bin_out, n),
                                  Kokkos::View<const signed char*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_bin, n));
            }
            if(want_fb) {
                Kokkos::deep_copy(exec,
                                  Kokkos::View<MyFloat*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(feedback_time_out, n),
                                  Kokkos::View<const MyFloat*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_fb, n));
            }
            if(want_st) {
                Kokkos::deep_copy(exec,
                                  Kokkos::View<MyFloat*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(stellar_r_out, n),
                                  Kokkos::View<const MyFloat*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_sr, n));
                Kokkos::deep_copy(exec,
                                  Kokkos::View<MyFloat*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(stellar_cand_out, n),
                                  Kokkos::View<const MyFloat*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_sc, n));
            }
            exec.fence("gpu_gravtree_prewalk_init");
            if(!gizmo_gpu_check_last_error("gpu_gravtree_prewalk_init", n_active, 0)) {ok = 1;}
        } catch(const std::exception &) {
            try {exec.fence("gpu_gravtree_prewalk_init_err");}
            catch(...) {gravity_require_recovery_drain();}
            ok = 0;
        }
    }
    if(d_sc_tmp)  {gizmo_gpu_free_device_unfenced(d_sc_tmp);}
    if(d_sr_tmp)  {gizmo_gpu_free_device_unfenced(d_sr_tmp);}
    if(d_fb_tmp)  {gizmo_gpu_free_device_unfenced(d_fb_tmp);}
    if(d_bin_tmp) {gizmo_gpu_free_device_unfenced(d_bin_tmp);}
    if(d_wrk_tmp) {gizmo_gpu_free_device_unfenced(d_wrk_tmp);}
    if(d_frz_tmp) {gizmo_gpu_free_device_unfenced(d_frz_tmp);}
    if(d_act_alloc) {gizmo_gpu_free_device_unfenced(d_act_alloc);}
    if(ok && store_in_receipt) {
        receipt.valid_count = n_active;
        if(want_frz) {receipt.valid_frozen = true; receipt.device_only_frozen = false;}
        if(want_wrk) {receipt.valid_work = true; receipt.valid_bin = true;}
        if(want_fb)  {receipt.valid_fb = true;}
        if(want_st)  {receipt.valid_st = true;}
    }
    return ok;
}

extern "C" int gpu_gravtree_finalize_ex(const int *active_list, int n_active, int hermite_only,
                                        int update_old_acc, const unsigned char *frozen_cand,
                                        int *binary_replay_ii_out, int binary_replay_cap,
                                        int *n_binary_replay_out, int defer_fence)
{
    if(n_binary_replay_out) {*n_binary_replay_out = 0;}
#if defined(SELFGRAVITY_OFF) || defined(COUNT_MASS_IN_GRAVTREE) || defined(SPECIAL_POINT_WEIGHTED_MOTION) \
    || (defined(COSMIC_RAY_SUBGRID_LEBRON) && !defined(GRAVTREE_SOURCE_LAZY_SUPPORTED))
    (void) active_list; (void) n_active; (void) hermite_only; (void) update_old_acc;
    (void) frozen_cand; (void) binary_replay_ii_out; (void) binary_replay_cap; (void) defer_fence;
    return 0;
#else
    if(n_active <= 0) {return 1;}
    if(!P) {return 0;}
    StepActiveDeviceView active_view;
    const bool borrowed_ids = (active_list == nullptr) && step_borrow_active_device(active_view)
        && active_view.count == n_active && active_view.ids != nullptr;
    if(!borrowed_ids && !active_list) {return 0;}
    if(!gizmo_particle_storage_is_device_resident()
       || (!(borrowed_ids && gravtree_discrete_device_storage())
           && !gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, (long long) n_active))) {return 0;}
#if (SINGLE_STAR_TIMESTEPPING > 0)
    if(!binary_replay_ii_out || binary_replay_cap <= 0 || !n_binary_replay_out) {return 0;}
#else
    (void) binary_replay_ii_out; (void) binary_replay_cap;
#endif
    const auto &receipt = g_gravity_active_receipt;
    const unsigned char *resident_frozen = (!hermite_only && borrowed_ids && receipt.matches(active_view)
        && receipt.valid_frozen && receipt.device_frozen && receipt.valid_count >= n_active)
        ? receipt.device_frozen : nullptr;
#ifdef ADAPTIVE_TREEFORCE_UPDATE
    /* P0-4 fail-closed guard: never run finalize without a verified frozen candidacy source! */
    if(!resident_frozen && !frozen_cand) {return 0;}
#endif
    const bool have_frz = (resident_frozen != nullptr || frozen_cand != nullptr);
    const size_t n = (size_t) n_active;
    const size_t need_b = (borrowed_ids ? 0u : n * sizeof(int))
        + ((have_frz && !resident_frozen) ? n * sizeof(unsigned char) : 0u)
#if (SINGLE_STAR_TIMESTEPPING > 0)
        + (((size_t) binary_replay_cap > g_grav_fin_d_bin_cap || !g_grav_fin_d_bin_cnt)
           ? (size_t) (binary_replay_cap + 1) * sizeof(int) : 0u)
#endif
        + 64u;
    if(need_b > 64u && !gizmo_device_has_room(need_b, 0.5)) {return 0;}

    int *d_act_alloc = borrowed_ids ? nullptr : (int *) gizmo_gpu_alloc_device(n * sizeof(int), "grav_fin_act");
    const int *d_act = borrowed_ids ? active_view.ids : d_act_alloc;
    unsigned char *d_frz_alloc = (d_act && have_frz && !resident_frozen)
        ? (unsigned char *) gizmo_gpu_alloc_device(n * sizeof(unsigned char), "grav_fin_frz") : nullptr;
    const unsigned char *d_frz = resident_frozen ? resident_frozen : d_frz_alloc;
#if (SINGLE_STAR_TIMESTEPPING > 0)
    if(d_act && (!have_frz || d_frz)) {
        if(!g_grav_fin_d_bin_ii || g_grav_fin_d_bin_cap < (size_t) binary_replay_cap) {
            int *fresh = (int *) gizmo_gpu_alloc_device((size_t) binary_replay_cap * sizeof(int), "grav_fin_bin");
            if(fresh) {
                if(g_grav_fin_d_bin_ii) {gizmo_gpu_free_device(g_grav_fin_d_bin_ii);}
                g_grav_fin_d_bin_ii = fresh;
                g_grav_fin_d_bin_cap = (size_t) binary_replay_cap;
            }
        }
        if(!g_grav_fin_d_bin_cnt) {
            g_grav_fin_d_bin_cnt = (int *) gizmo_gpu_alloc_device(sizeof(int), "grav_fin_bcnt");
        }
    }
    int *d_bin_ii = (g_grav_fin_d_bin_cap >= (size_t) binary_replay_cap) ? g_grav_fin_d_bin_ii : nullptr;
    int *d_bin_cnt = d_bin_ii ? g_grav_fin_d_bin_cnt : nullptr;
    const bool alloc_ok = (d_act != nullptr) && (!have_frz || d_frz != nullptr) && (d_bin_cnt != nullptr);
#else
    const bool alloc_ok = (d_act != nullptr) && (!have_frz || d_frz != nullptr);
#endif
    const bool do_defer = (defer_fence != 0) && !d_act_alloc && !d_frz_alloc;
    int ok = 0;
    bool finalize_attempted = false;
    if(alloc_ok) {
        const Kokkos::DefaultExecutionSpace exec;
#if (SINGLE_STAR_TIMESTEPPING > 0)
        int h_bin_cnt = 0;
#endif
        const particle_arena::FieldMask fin_writes =
            particle_arena::fields(particle_arena::FG_GEOM)
            | particle_arena::fields(particle_arena::FG_TIDAL)
            | particle_arena::fields(particle_arena::FG_RT);
        particle_arena::DevicePhase fin_phase =
            particle_arena::device_begin(fin_writes, fin_writes, "gpu_gravtree_finalize");
        try {
            GIZMO_GPU_ENSURE_ALL_FRESH();
            if(d_act_alloc) {
                Kokkos::deep_copy(exec,
                                  Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_act_alloc, n),
                                  Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(active_list, n));
            }
            if(d_frz_alloc) {
                Kokkos::deep_copy(exec,
                                  Kokkos::View<unsigned char*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_frz_alloc, n),
                                  Kokkos::View<const unsigned char*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(frozen_cand, n));
            }
#if (SINGLE_STAR_TIMESTEPPING > 0)
            Kokkos::deep_copy(exec,
                              Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_bin_cnt, 1),
                              0);
#endif
            struct particle_data *kp = P;
            struct gas_cell_data *kc = CellP;
            const int k_hermite = hermite_only;
            const int k_upd_old = update_old_acc;
            const bool k_have_frz = have_frz;
#if (SINGLE_STAR_TIMESTEPPING > 0)
            const int k_bin_cap = binary_replay_cap;
#endif
            finalize_attempted = true;
            Kokkos::parallel_for("gpu_gravtree_finalize", Kokkos::RangePolicy<>(exec, 0, n_active),
                                 KOKKOS_LAMBDA(const int ii) {
                const int i = d_act[ii];
#ifdef HERMITE_INTEGRATION
                if(k_hermite && !eligible_for_hermite(i, kp)) {return;}
#else
                (void) k_hermite;
#endif
#if (SINGLE_STAR_TIMESTEPPING > 0)
                if(kp[i].Type == 5 && kp[i].is_in_a_binary == 1) {
                    const int slot = Kokkos::atomic_fetch_add(d_bin_cnt, 1);
                    if(slot < k_bin_cap) {d_bin_ii[slot] = ii;}
                    return;
                }
#endif
#ifdef ADAPTIVE_TREEFORCE_UPDATE
                const double dt = get_particle_timestep_in_physical(i, kp);
                if(k_have_frz && !d_frz[ii]) {
#ifdef HERMITE_INTEGRATION
                    if(k_hermite) {return;}
#endif
#ifdef GRAVACCEL_RETAINED_ON_SKIPPED_WALK
                    kp[i].GravAccel_Retained += kp[i].GravJerk * (dt * All.cf_a2inv);
                    kp[i].GravAccel = kp[i].GravAccel_Retained;
#else
                    kp[i].GravAccel += kp[i].GravJerk * (dt * All.cf_a2inv);
#endif
                    kp[i].time_since_last_treeforce += dt;
                    return;
                } else {
                    kp[i].time_since_last_treeforce = dt;
                }
#else
                (void) k_have_frz;
#endif
                kp[i].GravAccel *= All.G;
#ifdef STELLAR_DILATION_LOCAL_FRAME
                if(kp[i].Type == 4) {kp[i].acc_of_nearest_special *= All.G;}
#endif
#if (SINGLE_STAR_TIMESTEPPING > 0)
                kp[i].COM_GravAccel *= All.G;
#endif
#ifdef EVALPOTENTIAL
                kp[i].Potential *= All.G;
#ifdef BOX_PERIODIC
                if(All.ComovingIntegrationOn) {
                    kp[i].Potential -= All.G * 2.8372975 * pow(kp[i].Mass, 2.0 / 3)
                        * pow(All.OmegaMatter * 3 * All.Hubble_H0_CodeUnits * All.Hubble_H0_CodeUnits / (8 * M_PI * All.G), 1.0 / 3);
                } else if(All.OmegaLambda > 0) {
                    kp[i].Potential -= 0.5 * All.OmegaLambda * All.Hubble_H0_CodeUnits * All.Hubble_H0_CodeUnits * (kp[i].Pos.norm_sq());
                }
#endif
#ifdef PMGRID
                kp[i].Potential += kp[i].PM_Potential;
#endif
#endif
                if(k_upd_old) {
                    auto accel_for_opening = kp[i].GravAccel;
#ifdef PMGRID
                    accel_for_opening += kp[i].GravPM;
#endif
                    kp[i].OldAcc_LatestWalk = accel_for_opening.norm() / All.G;
                }
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
                kp[i].tidal_tensorps *= All.G;
#ifdef COMPUTE_JERK_IN_GRAVTREE
                kp[i].GravJerk *= All.G;
#endif
#if defined(PMGRID) && !defined(ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION)
                kp[i].tidal_tensorps += kp[i].tidal_tensorpsPM;
#endif
#endif
#if defined(RT_OTVET)
                if(kp[i].Type == 0) {
                    for(int k_freq = 0; k_freq < N_RT_FREQ_BINS; k_freq++) {
                        const double trace = kc[i].ET[k_freq].trace();
                        if(!(trace != trace) && (trace > 0)) {kc[i].ET[k_freq] /= trace;}
                        else {kc[i].ET[k_freq].set_isotropic(1. / 3.);}
                    }
                }
#endif
#if defined(RT_USE_GRAVTREE_SAVE_RAD_ENERGY)
                if(kp[i].Type == 0) {
                    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                        kc[i].Rad_E_gamma[kf] *= kp[i].Mass / (kc[i].Density * All.cf_a3inv * C_LIGHT_CODE_REDUCED);
                    }
                }
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
                if(kp[i].Type == 0) {kc[i].SubGrid_CosmicRayEnergyDensity *= cr_get_source_shieldfac(i, kp, kc);}
#endif
#if defined(RT_USE_GRAVTREE_SAVE_RAD_FLUX)
                if(kp[i].Type == 0) {
                    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                        kc[i].Rad_Flux[kf] *= kp[i].Mass / (kc[i].Density * All.cf_a3inv);
                    }
                }
#if !defined(RT_DISABLE_RAD_PRESSURE)
                if((kp[i].Type == 0) && (kp[i].Mass > 0)
#ifdef HYDRO_MULTIFLUID_DM
                   && (kp[i].FluidType != FLUID_DM)
#endif
                  )
                {
                    const double vol_inv = kc[i].Density * All.cf_a3inv / kp[i].Mass;
                    const double h_i = kp[i].Get_Particle_Size() * All.cf_atime;
                    const double sigma_eff_i = kp[i].Mass / (h_i * h_i);
                    Vec3<double> radacc = {};
                    for(int kfreq = 0; kfreq < N_RT_FREQ_BINS; kfreq++) {
                        double f_slab = 1.0, erad_i = 0.0;
                        const double kappa_rad = rt_kappa(i, kfreq, kp, kc);
                        const double tau_eff = kappa_rad * sigma_eff_i;
                        if(tau_eff > 1.e-4) {f_slab = (1. - exp(-tau_eff)) / tau_eff;}
                        double acc_norm = kappa_rad * f_slab / C_LIGHT_CODE_REDUCED;
#if defined(RT_LEBRON)
                        acc_norm *= All.PhotonMomentum_Coupled_Fraction;
#endif
#if defined(RT_USE_GRAVTREE_SAVE_RAD_ENERGY)
                        erad_i = kc[i].Rad_E_gamma_Pred[kfreq] * vol_inv;
#endif
                        const Vec3<double> flux_i = kc[i].Rad_Flux_Pred[kfreq] * vol_inv;
                        const Vec3<double> vel_i = kc[i].VelPred * (1.0 / All.cf_atime);
                        const double flux_mag2 = flux_i.norm_sq() + MIN_REAL_NUMBER;
                        const double vdotflux = dot(vel_i, flux_i);
                        const Vec3<double> vdot_h = (vel_i + flux_i * (vdotflux / flux_mag2)) * erad_i;
                        radacc += (flux_i - vdot_h) * acc_norm;
                    }
#if defined(RT_RAD_PRESSURE_OUTPUT)
                    kc[i].Rad_Accel = radacc;
#else
                    kp[i].GravAccel += radacc * (1.0 / All.cf_a2inv);
#endif
                }
#endif
#endif
#ifdef RT_USE_TREECOL_FOR_NH
                {
                    double attenuation = 0.0, minimum_column = MAX_REAL_NUMBER;
                    const double kappa_photoelectric = 500. * DMAX(1e-4, (kp[i].Metallicity[0] / All.SolarAbundances[0]) * return_dust_to_metals_ratio_vs_solar(i, 0, kp, kc));
                    for(int kbin = 0; kbin < RT_USE_TREECOL_FOR_NH; kbin++) {
                        attenuation += exp(DMAX(-kp[i].ColumnDensityBins[kbin] * UNIT_SURFDEN_IN_CGS * kappa_photoelectric, -100));
                        minimum_column = DMIN(minimum_column, kp[i].ColumnDensityBins[kbin]);
                    }
                    kp[i].SigmaEff = -log(attenuation / RT_USE_TREECOL_FOR_NH) / (kappa_photoelectric * UNIT_SURFDEN_IN_CGS);
                    if(kp[i].SigmaEff < minimum_column) {kp[i].SigmaEff = minimum_column;}
                }
#endif
#if !defined(BOX_PERIODIC) && !defined(PMGRID)
                if(All.ComovingIntegrationOn) {kp[i].GravAccel += kp[i].Pos * (0.5 * All.OmegaMatter * All.Hubble_H0_CodeUnits * All.Hubble_H0_CodeUnits);}
                if(All.ComovingIntegrationOn == 0) {kp[i].GravAccel += kp[i].Pos * (All.OmegaLambda * All.Hubble_H0_CodeUnits * All.Hubble_H0_CodeUnits);}
#ifdef EVALPOTENTIAL
                if(All.ComovingIntegrationOn) {kp[i].Potential -= 0.5 * All.OmegaMatter * All.Hubble_H0_CodeUnits * All.Hubble_H0_CodeUnits * kp[i].Pos.norm_sq();}
#endif
#endif
            });
#if (SINGLE_STAR_TIMESTEPPING > 0)
            Kokkos::deep_copy(exec,
                              Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(&h_bin_cnt, 1),
                              Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_bin_cnt, 1));
            exec.fence("gpu_gravtree_finalize_bcnt");
            if(!gizmo_gpu_check_last_error("gpu_gravtree_finalize", n_active, 0)) {
                if(h_bin_cnt > 0 && h_bin_cnt <= binary_replay_cap) {
                    Kokkos::deep_copy(exec,
                                      Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(binary_replay_ii_out, (size_t) h_bin_cnt),
                                      Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_bin_ii, (size_t) h_bin_cnt));
                    exec.fence("gpu_gravtree_finalize_bin");
                    *n_binary_replay_out = h_bin_cnt;
                    ok = 1;
                } else if(h_bin_cnt == 0) {
                    *n_binary_replay_out = 0;
                    ok = 1;
                } else {
                    /* Overflow: binary sinks > binary_replay_cap; signal host to replay all Type==5 binaries. */
                    *n_binary_replay_out = -1;
                    ok = 1;
                }
            }
#else
            if(!do_defer) {
                exec.fence("gpu_gravtree_finalize");
                g_grav_fin_fence_pending = false;
                if(!gizmo_gpu_check_last_error("gpu_gravtree_finalize", n_active, 0)) {ok = 1;}
            } else {
                g_grav_fin_fence_pending = true;
                ok = 1;
            }
#endif
        } catch(const std::exception &) {
            if(!finalize_attempted) {
                try {exec.fence("gpu_gravtree_finalize_err");}
                catch(...) {gravity_require_recovery_drain();}
            }
            ok = 0;
        }
        if(finalize_attempted) {particle_arena::device_end(fin_phase);}
        else {particle_arena::device_cancel(fin_phase);}
        if(!ok && finalize_attempted) {
            /* Gravity has readers before the next collective stop poll. */
            gizmo_fatal_hard_exit_reviewed(90009001, "gravity finalization failed after submitting particle writes",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
    }
    if(d_frz_alloc) {gizmo_gpu_free_device_unfenced(d_frz_alloc);}
    if(d_act_alloc) {gizmo_gpu_free_device_unfenced(d_act_alloc);}
    return ok;
#endif
}

extern "C" int gpu_gravtree_finalize(const int *active_list, int n_active, int hermite_only,
                                     int update_old_acc, const unsigned char *frozen_cand,
                                     int *binary_replay_ii_out, int binary_replay_cap,
                                     int *n_binary_replay_out)
{
    return gpu_gravtree_finalize_ex(active_list, n_active, hermite_only, update_old_acc, frozen_cand,
                                    binary_replay_ii_out, binary_replay_cap, n_binary_replay_out, 0);
}

#ifdef STELLAR_DILATION_LOCAL_FRAME
bool gpu_gravtree_compute_stellar_dilation_candidate(void)
{
#ifndef HAVE_KOKKOS
    return false;
#else
    if(gizmo_gpu_default_space_is_host() || !gizmo_particle_storage_device_reads_in_place()) {return false;}
#ifdef HERMITE_INTEGRATION
    if(HermiteOnlyFlag) {return false;}
#endif
    StepActiveDeviceView active;
    if(!step_borrow_active_device(active)) {return false;}
    if(active.count <= 0) {return true;}
    if(!active.ids) {return false;}
    const unsigned char *d_frozen = nullptr;
#ifdef ADAPTIVE_TREEFORCE_UPDATE
    int frz_n = 0;
    d_frozen = gpu_gravtree_borrow_frozen_device(active, &frz_n);
    if(!d_frozen || frz_n < active.count) {return false;}
#endif
    grav_fin_flush_pending_fence("grav_stellar_dilation_pre");
    using namespace particle_arena;
    GIZMO_GPU_ENSURE_ALL_FRESH();
    auto phase = device_begin(fields(FG_GEOM), fields(FG_GEOM), "grav_stellar_dilation");
    auto *p = phase.p;
    const int *ids = active.ids;
    const Kokkos::DefaultExecutionSpace exec;
    bool launched = false;
    bool ok = false;
    try {
        launched = true;
        Kokkos::parallel_for("grav_stellar_dilation", Kokkos::RangePolicy<>(exec, 0, active.count),
            KOKKOS_LAMBDA(const int ii) {
                const int i = ids[ii];
                if(p[i].Type != 4 || p[i].Mass <= 0) {return;}
#ifdef ADAPTIVE_TREEFORCE_UPDATE
                if(!d_frozen[ii]) {return;}
#endif
                const double b = (double)p[i].StellarDilationBoundWeight;
                const double a_char = (double)p[i].StellarDilationCharAccel;
                if(b > 0. && a_char > 0.) {
                    Vec3<double> a_ext_vec = p[i].GravAccel - p[i].acc_of_nearest_special;
#ifdef PMGRID
                    a_ext_vec += p[i].GravPM;
#endif
                    const double a_ext = a_ext_vec.norm();
                    const double f_raw = DMAX(0.25, sqrt(a_ext / (a_ext + a_char)));
                    p[i].StellarDilationCandidate = (MyFloat)(1.0 - b * (1.0 - f_raw));
                } else {
                    p[i].StellarDilationCandidate = 1;
                }
            });
#ifdef ADAPTIVE_TREEFORCE_UPDATE
        gpu_gravtree_note_frozen_device_use();
#endif
        exec.fence("grav_stellar_dilation");
        ok = !gizmo_gpu_check_last_error("grav_stellar_dilation", active.count);
    } catch(const std::exception &) {
        try {exec.fence("grav_stellar_dilation_err");}
        catch(...) {gravity_require_recovery_drain();}
        ok = false;
    }
    device_end(phase);
    if(!ok && launched) {
        gizmo_fatal_hard_exit_reviewed(90009001,
            "gpu_gravtree_compute_stellar_dilation_candidate failed after submitting writes",
            __FILE__, __LINE__, __FUNCTION__);
    }
    return ok;
#endif
}
#endif


